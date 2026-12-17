# -*- coding: utf-8 -*-
"""stdlib HTTP 服务：healthz / generate / stream(SSE) / metrics / batch。

零第三方依赖，ThreadingHTTPServer + SIGTERM 优雅排空，适配 k8s
liveness/readiness/startup 探针与 Prometheus 抓取。
"""
from __future__ import annotations
import json, signal, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from . import observability, guard as guard_mod, session as session_mod

VERSION = "1.0.0"


class CharTokenizer:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_vocab(cls, obj, V: int) -> "CharTokenizer":
        """兼容 {"stoi": {...}} / {"itos": [...]} / list / 纯映射四种格式。"""
        if isinstance(obj, dict) and "stoi" in obj:
            st = obj["stoi"]
            n = max([int(i) for i in st.values() if isinstance(i, int)] or [0]) + 1
            itos = [""] * n
            for c, i in st.items():
                if isinstance(i, int) and 0 <= i < n: itos[i] = c
        elif isinstance(obj, dict) and "itos" in obj: itos = list(obj["itos"])
        elif isinstance(obj, list): itos = list(obj)
        else: itos = list(obj.keys())
        itos = list(itos) + [""] * max(0, V - len(itos))
        return cls(itos[:V])

    def encode(self, text: str):
        cap = len(self.itos) - 1
        return [min(self.stoi.get(c, 0), cap) for c in text]

    def decode(self, ids):
        return "".join(self.itos[i] if 0 <= i < len(self.itos) else "" for i in ids)


class Service:
    def __init__(self, engine, tokenizer, cfg, guard, metrics, scheduler,
                 logger=None, backend_info: str = "cpu-numpy", sessions=None):
        self.engine, self.tok, self.cfg = engine, tokenizer, cfg
        self.guard, self.m, self.sched = guard, metrics, scheduler
        self.log = logger or observability.get_logger("simplcore.serve")
        self.backend = backend_info
        self.sessions = sessions or session_mod.SessionStore(
            engine, cfg.session_max, cfg.session_ttl_s)
        # 启动自检：一次真实前向，有限值 + 状态字节契约；失败则不 ready
        try:
            import numpy as np
            probe = np.zeros((1, 2), dtype=np.int64)
            out = self.engine.forward(probe)
            self.selftest = bool(np.isfinite(out).all()) and                 self.engine.state_bytes() > 0
        except Exception as e:
            self.log.error("selftest_failed", extra=dict(err=str(e)))
            self.selftest = False
        self.ready = self.selftest
        self.started = time.time()
        self._lock = threading.Lock()

    def health(self) -> Dict[str, Any]:
        with self._lock:
            return dict(status="ok" if self.ready else "draining",
                        version=VERSION, backend=self.backend,
                        vocab=self.engine.V, dim=self.engine.d,
                        layers=self.engine.n_layers,
                        state_bytes=self.engine.state_bytes(),
                        uptime_s=round(time.time() - self.started, 2),
                        selftest=self.selftest,
                        sessions=self.sessions.stats(),
                        scheduler=self.sched.stats())

    def _generate_args(self, body: Dict[str, Any]) -> Dict[str, Any]:
        mn = int(body.get("max_new_tokens", 32))
        return dict(max_new=min(mn, self.cfg.max_new_tokens),
                    temperature=float(body.get("temperature", 1.0)),
                    top_k=int(body.get("top_k", 0)),
                    top_p=float(body.get("top_p", 1.0)),
                    seed=int(body.get("seed", 0)))

    def generate(self, body: Dict[str, Any], trace: str = "",
                 owner: str = "anon") -> Dict[str, Any]:
        prompt = self.guard.check_input(body.get("prompt", ""), trace)
        ids = self.tok.encode(prompt)
        kw = self._generate_args(body)
        sid = body.get("session_id")
        state = self.sessions.get(sid, owner) if sid is not None else None
        r = self.engine.generate(ids, state=state, **kw)
        text = self.guard.check_output(self.tok.decode(r["tokens"]), trace)
        self.m.observe("generated_tokens_total", r["n_new"])
        return dict(text=text, tokens=r["tokens"], prompt_tokens=r["n_prompt"],
                    generated_tokens=r["n_new"], state_bytes=r["state_bytes"],
                    backend=self.backend, trace=trace,
                    session_id=sid if sid is not None else None,
                    session_steps=(state["layers"][0]["t"] if state else None))

    def stream(self, body: Dict[str, Any], trace: str = "",
               owner: str = "anon"):
        """生成器：逐 token 产出 SSE data 帧（O(1) 状态，不缓存 KV）。"""
        prompt = self.guard.check_input(body.get("prompt", ""), trace)
        ids = self.tok.encode(prompt)
        kw = self._generate_args(body); kw.pop("seed")
        seed = int(body.get("seed", 0))
        sid = body.get("session_id")
        st = (self.sessions.get(sid, owner) if sid is not None
              else self.engine.init_state(1))
        rng = __import__("numpy").random.default_rng(seed)
        lg = self.engine.prefill(ids, st)
        buf = []
        for _ in range(kw["max_new"]):
            nxt = self.engine.sample(lg[0], kw["temperature"], kw["top_k"],
                                     kw["top_p"], rng)
            piece = self.tok.decode([nxt])
            buf.append(piece)
            yield dict(token=nxt, piece=piece, trace=trace)
            lg = self.engine.step([nxt], st)
        filtered = self.guard.check_output("".join(buf), trace)
        yield dict(done=True, text=filtered, trace=trace,
                   state_bytes=self.engine.state_bytes())


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"SimplCore/{VERSION}"

        def log_message(self, fmt, *args): pass   # 结构化日志接管

        def _send(self, code: int, obj: Any, ctype="application/json",
                  extra: Optional[Dict[str, str]] = None):
            data = (json.dumps(obj, ensure_ascii=False) if ctype.startswith("application/json")
                    else str(obj)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items(): self.send_header(k, v)
            self.end_headers()
            try: self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError): pass

        def _trace(self) -> str:
            return (self.headers.get(svc.cfg.trace_header)
                    or observability.new_trace_id())

        def _err(self, code: int, err: str, detail: str = "", trace: str = ""):
            svc.m.inc("errors_total", code=str(code), err=err)
            self._send(code, dict(error=err, detail=detail, trace=trace))

        def do_GET(self):
            p = urlparse(self.path).path
            if p == "/healthz" or p == "/readyz" or p == "/startupz":
                h = svc.health()
                self._send(200 if h["status"] == "ok" else 503, h)
            elif p == "/metrics":
                if not svc.cfg.metrics_enabled: return self._err(404, "not_found")
                self._send(200, svc.m.render(), "text/plain; version=0.0.4")
            elif p == "/v1/status":
                self._send(200, dict(version=VERSION, backend=svc.backend,
                                     guard=svc.guard.status(), vocab=svc.engine.V))
            else: self._err(404, "not_found", p)

        def do_POST(self):
            p = urlparse(self.path).path; tr = self._trace()
            owner = self.headers.get("X-API-Key") or "anon"
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 1 << 20: return self._err(413, "payload_too_large", trace=tr)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception as e:
                return self._err(400, "bad_json", str(e), tr)
            try:
                svc.guard.authenticate(self.headers.get("X-API-Key"))
                if p == "/v1/generate":
                    f = svc.sched.submit(lambda: svc.generate(body, tr, owner), "generate")
                    self._send(200, f.result(timeout=svc.cfg.request_timeout_s),
                               extra={svc.cfg.trace_header: tr})
                elif p == "/v1/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    # SSE 无 Content-Length：HTTP/1.1 keep-alive 客户端（curl/浏览器）
                    # 必须显式收到连接结束，否则会无限等待响应体终止。
                    self.send_header("Connection", "close")
                    self.close_connection = True
                    self.send_header(svc.cfg.trace_header, tr)
                    self.end_headers()
                    try:
                        for ev in svc.stream(body, tr, owner):
                            self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode())
                            self.wfile.flush()
                        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError): pass
                    finally:
                        self.close_connection = True
                elif p == "/v1/batch":
                    prompts = body.get("prompts", [])
                    if not isinstance(prompts, list) or len(prompts) > 32:
                        return self._err(400, "bad_batch", trace=tr)
                    f = svc.sched.submit(
                        lambda: [svc.generate(dict(prompt=q), tr, owner)
                                 for q in prompts],
                        "batch")
                    self._send(200, dict(results=f.result(
                        timeout=svc.cfg.request_timeout_s)),
                        extra={svc.cfg.trace_header: tr})
                elif p == "/v1/session/clear":
                    sid = body.get("session_id")
                    ok = svc.sessions.clear(sid, owner)
                    self._send(200, dict(cleared=ok, session_id=sid,
                                         sessions=svc.sessions.stats()),
                               extra={svc.cfg.trace_header: tr})
                else: self._err(404, "not_found", p, tr)
            except session_mod.SessionError as e:
                self._err(400, e.code, e.detail, tr)
            except guard_mod.GuardRejection as e:
                self._err(400, e.code, e.detail, tr)
            except Exception as e:
                code = 429 if str(e) in ("rate_limited", "overloaded") else 500
                if code == 500: svc.log.error("request_failed", extra=dict(trace=tr, err=str(e)))
                self._err(code, "rate_limited" if code == 429 else "internal_error",
                          str(e)[:200], tr)
    return Handler


def create_server(svc: Service, host: str = "127.0.0.1", port: int = 0):
    httpd = ThreadingHTTPServer((host, port), make_handler(svc))
    httpd.daemon_threads = True
    return httpd


def install_signal_handlers(svc: Service, httpd):
    def shutdown(signum, frame):
        svc.ready = False
        svc.log.info("draining", extra=dict(signal=signum, **svc.sched.drain(wait=True)))
        threading.Thread(target=httpd.shutdown, daemon=True).start()
    for s in (signal.SIGTERM, signal.SIGINT):
        try: signal.signal(s, shutdown)
        except (ValueError, OSError): pass
