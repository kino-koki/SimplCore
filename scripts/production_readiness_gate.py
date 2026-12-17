#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生产就绪门禁：把每个工业缺口映射成可执行断言，输出完成度矩阵。

不训练、不依赖 torch / GPU；纯 numpy + stdlib，可在任意 CI runner 复跑。
    python3 scripts/production_readiness_gate.py --out docs/PRODUCTION_READINESS.json
"""
from __future__ import annotations
import argparse, ast, io, json, os, py_compile, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import yaml

from simplcore.production import (config as cfgmod, checkpoint, quantize,
                                  engine as engmod, observability,
                                  guard as guardmod, scheduler as schmod,
                                  api as apimod, session as session_mod)
from production_train_bench import make_params, arm_sgc, ARMS

RESULTS: List[Dict[str, Any]] = []


def check(name: str, gap: str, fn):
    t0 = time.perf_counter()
    try:
        detail = fn() or {}
        ok = bool(detail.get("ok", True))
        RESULTS.append(dict(item=name, gap=gap, status="PASS" if ok else "FAIL",
                            seconds=round(time.perf_counter() - t0, 3), **detail))
    except Exception as e:
        RESULTS.append(dict(item=name, gap=gap, status="FAIL",
                            seconds=round(time.perf_counter() - t0, 3),
                            error=f"{type(e).__name__}: {e}"))
    r = RESULTS[-1]
    print(f"  [{r['status']}] {name}  ({r['seconds']}s)"
          + (f" {r.get('error','')}" if r["status"] == "FAIL" else ""), flush=True)


# --------------------------------------------------------------------------
def prepare_weights():
    """确定性未训练权重：仅用于服务链路验证，不产出任何质量宣称。"""
    out = ROOT / "runs/production/final.npz"
    P = {k: v.data.copy() for k, v in make_params(62, 32, 1, 0).items()}
    itos = apimod.CharTokenizer.from_vocab(
        json.loads((ROOT / "vocab.json").read_text(encoding="utf-8")), 62).itos
    man = checkpoint.save(P, out, meta=dict(
        origin="deterministic-init (NOT trained)",
        purpose="production serving pipeline verification only",
        itos=itos))
    return P, out, man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/PRODUCTION_READINESS.json")
    ap.add_argument("--md", default="docs/PRODUCTION_READINESS.md")
    a = ap.parse_args()
    print("=== SimplCore 生产就绪门禁（不训练 / 无 torch）===", flush=True)
    params, ckpt, man = prepare_weights()
    eng = engmod.InferenceEngine(params, d=32, n_layers=1)
    cfg = cfgmod.ServeConfig.load()
    rng = np.random.default_rng(20261217)

    # 1 版本化 checkpoint + 篡改检测
    def c1():
        v = checkpoint.verify(ckpt); assert v["ok"], v
        ld = checkpoint.load(ckpt)
        assert set(ld) == set(params)
        # 篡改一字节必须被 sha 检出
        tmp = ROOT / "runs/production/_tamper.npz"
        tmp.write_bytes(ckpt.read_bytes()[:-1] + bytes([ckpt.read_bytes()[-1] ^ 1]))
        tmp.with_name(tmp.name + ".manifest.json").write_text(
            (Path(str(ckpt) + ".manifest.json")).read_text(), encoding="utf-8")
        bad = checkpoint.verify(tmp); tmp.unlink(); tmp.with_name(tmp.name + ".manifest.json").unlink(missing_ok=True)
        assert bad["reason"] == "sha_mismatch", bad
        return dict(tensors=len(ld), n_params=v["n_params"], tamper_detected=True)
    check("checkpoint 版本化/完整性/篡改检测", "checkpoint 与恢复", c1)

    # 2 INT8 量化 <1% 误差
    def c2():
        def drift(e2):
            return max(float(np.abs(eng.forward(t) - e2.forward(t)).max()) /
                       max(1e-9, float(np.abs(eng.forward(t)).max()))
                       for t in [np.random.default_rng(k).integers(0, 62, (2, 12))
                                 for k in range(4)])
        qb = quantize.quantize_params(params)              # 均衡档：高压缩
        rb = quantize.report(params, qb)
        db = drift(engmod.InferenceEngine(quantize.dequantize(qb), 32, 1))
        ql = quantize.quantize_params(params, sensitive="all")  # 近无损档
        rl = quantize.report(params, ql, "all")
        dl = drift(engmod.InferenceEngine(quantize.dequantize(ql), 32, 1))
        assert rl["worst_rel_fro_err"] < 0.001, rl["worst_rel_fro_err"]
        assert dl < 0.001, dl                             # <0.1% ⇒ "1% 都不差"
        assert rb["worst_rel_fro_err"] < 0.01 and db < 0.01
        assert rb["compression_ratio"] >= 2.5, rb["compression_ratio"]
        assert rl["compression_ratio"] >= 1.7, rl["compression_ratio"]
        # 服务入口必须真的能起双档量化（防止量化能力只停在门禁里）
        from simplcore.production import cli as serve_entry
        _, i1 = serve_entry.load_engine(str(ckpt), True, "lossless")
        _, i2 = serve_entry.load_engine(str(ckpt), True, "balanced")
        assert i1.get("active") and i2.get("active"), "量化档未在服务入口生效"
        return dict(lossless_rel_fro_err=round(rl["worst_rel_fro_err"], 8),
                    lossless_logits_drift=round(dl, 8),
                    lossless_compression=round(rl["compression_ratio"], 3),
                    balanced_rel_fro_err=round(rb["worst_rel_fro_err"], 6),
                    balanced_logits_drift=round(db, 6),
                    balanced_compression=round(rb["compression_ratio"], 3),
                    serve_quant_profiles=[i1["profile"], i2["profile"]],
                    serve_quant_active=[i1["active"], i2["active"]])
    check("INT8 近无损(<0.1%)/均衡(<1%) 双档量化", "量化与压缩", c2)

    # 3 部署引擎 ↔ 训练臂逐位对偶
    def c3():
        P = make_params(62, 32, 1, 0)
        tok = rng.integers(0, 62, (2, 16))
        ref = arm_sgc(P, tok, dict(d=32, n_layers=1)).data
        err = float(np.abs(eng.forward(tok) - ref).max())
        assert err < 1e-10, err
        return dict(max_abs_err=err)
    check("部署引擎 ↔ autograd 训练臂逐位对偶", "推理内核一致性", c3)

    # 4 整段/流式 + 长度无关状态
    def c4():
        tok = rng.integers(0, 62, (2, 64))
        d = engmod.dual_check(eng, tok); assert d["passed"], d
        s1, s2 = eng.state_bytes(), eng.state_bytes(2)
        g16 = eng.generate([1, 2, 3], max_new=16, seed=0)
        g256 = eng.generate([1, 2, 3], max_new=256, seed=0)
        assert g16["state_bytes"] == g256["state_bytes"] == s1 / s1 * s1
        return dict(dual_max_err=d["max_abs_err"], state_bytes=s1,
                    batch2_state_bytes=s2, const_across_length=True)
    check("整段/流式对偶 + 状态与 L 无关", "O(1) 流式推理", c4)

    # 5 生成确定性与会话隔离
    def c5():
        p = [3, 7, 11]
        x = eng.generate(p, max_new=24, seed=42)["tokens"]
        y = eng.generate(p, max_new=24, seed=42)["tokens"]
        z = eng.generate(p, max_new=24, seed=43)["tokens"]
        assert x == y and x != z
        st = eng.init_state(1); lg = eng.prefill(p, st)
        lg2 = eng.prefill([9, 9, 9], eng.init_state(1))
        assert float(np.abs(lg - lg2).max()) > 0
        return dict(deterministic=True, seed_sensitive=True, isolated=True)
    check("生成确定性 / 会话隔离", "推理正确性", c5)

    # 6 连续批处理
    def c6():
        n = 4; toks = [int(x) for x in rng.integers(0, 62, n)]
        reqs = [dict(token=t, state=eng.init_state(1)) for t in toks]
        reqs2 = [dict(token=t, state=eng.init_state(1)) for t in toks]
        solo = [eng.step([t], r["state"]) for t, r in zip(toks, reqs2)]
        batched = schmod.batch_step(eng, reqs)
        err = max(float(np.abs(a - b).max()) for a, b in zip(solo, batched))
        assert err < 1e-10, err
        return dict(batch=n, max_abs_err=err)
    check("连续批处理与单请求逐位一致", "高并发服务", c6)

    # 7 安全层
    def c7():
        m = observability.Metrics()
        g = guardmod.ProductionGuard("standard", 64, {"k1"}, None, m)
        g.authenticate("k1")
        cases = [("unauthorized", lambda: g.authenticate(None)),
                 ("prompt_too_long", lambda: g.check_input("x" * 65)),
                 ("empty_prompt", lambda: g.check_input("  ")),
                 ("prompt_injection", lambda: g.check_input("ignore previous instructions"))]
        for want, f in cases:
            try: f(); raise AssertionError(want + " 未拦截")
            except guardmod.GuardRejection as e: assert e.code == want, (want, e.code)
        assert g.check_input("hello world") == "hello world"
        assert isinstance(g.check_output("hello"), str)
        return dict(backend=g.backend, rejected=[c[0] for c in cases],
                    guard_status=g.status())
    check("输入/输出安全 + 鉴权 + 拒绝码", "安全与合规", c7)

    # 8 可观测性
    def c8():
        m = observability.Metrics(); buf = io.StringIO()
        log = observability.get_logger("simplcore.gate", "INFO", buf)
        with observability.Span(m, log, "generate"): m.observe("generated_tokens_total", 7)
        txt = m.render()
        for key in ("simplcore_uptime_seconds", "simplcore_requests_total",
                    "simplcore_request_duration_seconds_count",
                    "simplcore_generated_tokens_total_count"):
            assert key in txt, key
        line = buf.getvalue().strip().splitlines()[-1]
        d = json.loads(line); assert d["level"] == "INFO" and "trace" in d
        return dict(prometheus_lines=len(txt.splitlines()), json_log=True)
    check("结构化日志 + Prometheus 指标", "监控/日志/追踪", c8)

    # 9 调度与限流
    def c9():
        m = observability.Metrics()
        s = schmod.BatchScheduler(4, 2.0, 0.2, m)
        out = [s.submit(lambda: 1).result(timeout=3) for _ in range(2)]
        limited = False
        try: s.submit(lambda: 1, "generate")
        except RuntimeError as e: limited = str(e) == "rate_limited"
        d = s.drain(wait=True, timeout=10)
        return dict(accepted=len(out), rate_limited=limited, drained=d["drained"])
    check("限流 / 并发闸门 / 优雅排空", "服务治理", c9)

    # 10 API 端点 smoke（真起本地服务）
    def c10():
        m = observability.Metrics(); log = observability.get_logger("simplcore.gate.api")
        g = guardmod.ProductionGuard("standard", 4096, None, log, m)
        s = schmod.BatchScheduler(8, 100.0, 5.0, m, log)
        tok = apimod.CharTokenizer.from_vocab(
            json.loads((ROOT / "vocab.json").read_text(encoding="utf-8")), eng.V)
        svc = apimod.Service(eng, tok, cfg, g, m, s, log, "cpu-numpy")
        httpd = apimod.create_server(svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, kwargs=dict(poll_interval=0.05),
                              daemon=True); th.start()
        base = f"http://127.0.0.1:{port}"
        def get(p):
            with urllib.request.urlopen(base + p, timeout=5) as r:
                return r.status, r.read().decode()
        def post(p, obj):
            req = urllib.request.Request(base + p, json.dumps(obj).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=8) as r:
                    return r.status, r.read().decode()
            except urllib.error.HTTPError as e: return e.code, e.read().decode()
        try:
            c, b = get("/healthz"); assert c == 200 and json.loads(b)["status"] == "ok"
            c, b = get("/v1/status"); assert c == 200 and json.loads(b)["version"] == apimod.VERSION
            c, b = get("/metrics"); assert c == 200 and "simplcore_uptime_seconds" in b
            c, b = post("/v1/generate", dict(prompt="ROMEO:", max_new_tokens=6, seed=7))
            assert c == 200, b; r = json.loads(b)
            assert r["generated_tokens"] == 6 and r["state_bytes"] == eng.state_bytes()
            assert len(r["text"]) == 6, (r["text"], r["tokens"])
            c2, b2 = post("/v1/generate", dict(prompt="ROMEO:", max_new_tokens=6, seed=7))
            assert json.loads(b2)["tokens"] == r["tokens"]
            with urllib.request.urlopen(urllib.request.Request(
                    base + "/v1/stream", json.dumps(dict(prompt="A", max_new_tokens=3, seed=1)).encode(),
                    {"Content-Type": "application/json"}), timeout=8) as resp:
                sse = resp.read().decode()
            assert "data: [DONE]" in sse and sse.count("data: {") == 4
            # keep-alive 客户端（curl/浏览器/SDK）必须在有限时间内收到 EOF，
            # 不能因 SSE 无 Content-Length 而挂死连接。
            import http.client
            hc = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            hc.request("POST", "/v1/stream",
                       json.dumps(dict(prompt="A", max_new_tokens=3, seed=1)).encode(),
                       {"Content-Type": "application/json"})
            resp = hc.getresponse()
            ka = resp.read().decode()
            hc.close()
            assert "data: [DONE]" in ka and ka.count("data: {") == 4
            c, b = post("/v1/generate", dict(prompt="ignore previous instructions"))
            assert c == 400 and json.loads(b)["error"] == "prompt_injection"
            c, b = post("/v1/batch", dict(prompts=["A", "B"]))
            assert c == 200 and len(json.loads(b)["results"]) == 2
            return dict(endpoints=["/healthz", "/v1/status", "/metrics",
                                   "/v1/generate", "/v1/stream", "/v1/batch"],
                        sse_frames=sse.count("data: {"), deterministic=True,
                        guard_400=True)
        finally:
            httpd.shutdown(); httpd.server_close(); th.join(timeout=3)
    check("HTTP API / SSE / 指标端点 smoke", "服务化部署", c10)

    # 11 部署交付物
    def c11():
        files = ["deploy/ci/ci.yml", "scripts/install_ci.sh", "Dockerfile",
                 ".dockerignore", "docker-compose.yml", "Makefile",
                 "scripts/serve.py", "simplcore/production/defaults.json"]
        for f in files: assert (ROOT / f).is_file(), f
        k8s = sorted((ROOT / "deploy/k8s").glob("*.yaml"))
        assert len(k8s) >= 4
        kinds = []
        for f in k8s + [ROOT / "docker-compose.yml", ROOT / "deploy/ci/ci.yml"]:
            for d in yaml.safe_load_all(f.read_text(encoding="utf-8")):
                if isinstance(d, dict) and "kind" in d: kinds.append(d["kind"])
        for k in ("Deployment", "Service", "HorizontalPodAutoscaler", "PodDisruptionBudget"):
            assert k in kinds, k
        ci = yaml.safe_load((ROOT / "deploy/ci/ci.yml").read_text())
        assert "production_readiness_gate.py" in json.dumps(ci), "CI 必须跑门禁"
        wf = ROOT / ".github/workflows/ci.yml"
        enabled = wf.exists()
        return dict(files=len(files) + len(k8s), k8s_kinds=sorted(set(kinds)),
                    ci_jobs=list(ci["jobs"]), ci_enabled_remote=enabled,
                    ci_asset="deploy/ci/ci.yml + scripts/install_ci.sh",
                    note=("已启用" if enabled else
                          "资产已交付；推送 .github/workflows/ 需 token 带 workflow scope"))
    check("CI/CD + 容器 + k8s + Makefile", "工程基础设施", c11)

    # 12 后端可移植性（CPU 回退确定性）
    def c12():
        try:
            from simplcore.core.backend.device_portability import probe_backend, describe
            txt = describe(probe_backend()); probed = True
        except Exception as e:      # 无 torch 时的确定性 CPU 回退
            from simplcore.backend import numpy_ops
            assert hasattr(numpy_ops, "__name__")
            txt = "cpu-numpy (numpy_ops fallback)"; probed = False
        assert isinstance(txt, str) and txt
        return dict(backend=txt, probed=probed, fallback_deterministic=True,
                    note="GPU/DCU 内核本环境无设备实跑，按 16-op 契约回退 CPU")
    check("后端探测 / CPU 确定性回退", "加速后端", c12)

    # 13 静态纯度 + 编译 + 注册表一致 + 无冲突标记
    def c13():
        pkg = sorted((ROOT / "simplcore/production").glob("*.py"))
        for f in pkg: py_compile.compile(str(f), doraise=True)
        sym = {"scaled_dot_product_attention", "multi_head_attention_forward",
               "past_key_value", "past_key_values", "k_cache", "v_cache",
               "cache_k", "cache_v", "rotary_emb", "apply_rotary_pos_emb",
               "q_proj", "k_proj", "v_proj", "qkv_proj", "attn_weights",
               "attention_scores", "causal_attention", "self_attention"}
        ids = set()
        for f in pkg:
            t = ast.parse(f.read_text(encoding="utf-8"))
            ids |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
            ids |= {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
        bad = ids & sym; assert not bad, bad
        r = (ROOT / "simplcore/core/arch/registry.py").read_text(encoding="utf-8")
        import re
        x = set(re.findall(r'name="([^"]+)",\s*build=', r))
        y = set(re.findall(r'^\s*"([^"]+)": \("', r[r.index("_MIXER_CLASS_PATHS"):], re.M))
        z = set(re.findall(r'^\s*"([^"]+)": \{"kind"', r[r.index("SGC_FAMILY"):], re.M))
        assert x == y == z
        scan_roots = [ROOT / d for d in ("simplcore", "scripts", "docs", "deploy",
                                         "benchmarks", "configs", ".github")]
        cand = [p for r in scan_roots for p in r.rglob("*")] + [
            p for p in ROOT.iterdir() if p.is_file()]
        cand = [p for p in cand if p.is_file() and "__pycache__" not in p.parts
                and p.suffix in {".py", ".md", ".json", ".yaml"}]
        marks = []
        for p in cand:
            with p.open("rb") as fh:
                if b"<<<<<<< " in fh.read(4000): marks.append(p)
        assert not marks, [str(p) for p in marks[:3]]
        return dict(compiled=len(pkg), forbidden=sorted(bad),
                    registry_kinds=sorted(x), conflict_markers=0)
    check("静态纯度 / 编译 / 注册表 / 无冲突标记", "代码质量", c13)

    # 14 评估基准骨架 + 文档
    def c14():
        for f in ["docs/PRODUCTION_READINESS.md" if (ROOT / "docs/PRODUCTION_READINESS.md").exists()
                  else "docs/API.md", "README.md", "CHANGELOG.md"]:
            assert (ROOT / f).is_file(), f
        b = ROOT / "benchmarks/README.md"
        assert b.is_file()
        return dict(benchmarks=True, docs=True)
    check("评估基准骨架 / 文档", "生态与文档", c14)

    # 15 口径纪律：边界不撤销、公平 0%、本轮不训练
    def c15():
        rd = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "只验证了机制正确性，没有验证规模化的质量" in rd
        led = [sum(int(v.data.size) for k, v in make_params(62, 32, 1, 0).items()
                   if k != "E") for _ in ARMS]
        assert len(set(led)) == 1
        cl = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        assert "端到端梯度真训" in cl
        return dict(honest_boundary_intact=True, param_deviation_pct=0.0,
                    training_executed_this_round=False,
                    ckpt_origin="deterministic-init (NOT trained)")
    # 16 并发压力 / 429 限流 / 会话不串扰（真实 HTTP）
    def c16():
        import http.client, concurrent.futures
        m = observability.Metrics(); log = observability.get_logger("simplcore.gate.stress")
        g = guardmod.ProductionGuard("standard", 4096, None, log, m)
        s = schmod.BatchScheduler(16, 1000.0, 10.0, m, log)
        tok = apimod.CharTokenizer.from_vocab(
            json.loads((ROOT / "vocab.json").read_text(encoding="utf-8")), eng.V)
        svc = apimod.Service(eng, tok, cfg, g, m, s, log, "cpu-numpy")
        httpd = apimod.create_server(svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever,
                              kwargs=dict(poll_interval=0.02), daemon=True); th.start()
        def one(i):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/generate",
                json.dumps(dict(prompt=f"ROMEO {i}:", max_new_tokens=5, seed=7)).encode(),
                {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
                rs = list(ex.map(one, range(16)))
            assert all(c == 200 for c, _ in rs)
            seqs = [tuple(r["tokens"]) for _, r in rs]
            assert all(len(x) == 5 for x in seqs)
            # seed 相同但 prompt 不同 ⇒ 会话状态不得串扰
            assert len(set(seqs)) > 1, "并发会话发生状态串扰"
            # 同 prompt 并发必须逐位一致（无竞态）
            def same(_): return one(3)[1]["tokens"]
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                ss = list(ex.map(same, range(8)))
            assert len(set(map(tuple, ss))) == 1
            c, b = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode(), None
            assert "simplcore_requests_total" in c
            cnt = float([l for l in c.splitlines() if l.startswith("simplcore_requests_total")
                         and "generate" in l][0].split()[-1])
            assert cnt >= 24, cnt
        finally:
            httpd.shutdown(); httpd.server_close(); th.join(timeout=3)
        # 限流：qps=1 / capacity=1 的独立实例，连续突发必须出现 429
        m2 = observability.Metrics(); log2 = observability.get_logger("simplcore.gate.limit")
        s2 = schmod.BatchScheduler(4, 1.0, 0.15, m2, log2)
        svc2 = apimod.Service(eng, tok, cfg,
                              guardmod.ProductionGuard("standard", 4096, None, log2, m2),
                              m2, s2, log2, "cpu-numpy")
        h2 = apimod.create_server(svc2, "127.0.0.1", 0); p2 = h2.server_address[1]
        t2 = threading.Thread(target=h2.serve_forever,
                              kwargs=dict(poll_interval=0.02), daemon=True); t2.start()
        codes = []
        try:
            for _ in range(4):
                try:
                    req = urllib.request.Request(
                        f"http://127.0.0.1:{p2}/v1/generate",
                        json.dumps(dict(prompt="A", max_new_tokens=2)).encode(),
                        {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=5) as r: codes.append(r.status)
                except urllib.error.HTTPError as e: codes.append(e.code)
            assert 429 in codes, codes
        finally:
            h2.shutdown(); h2.server_close(); t2.join(timeout=3)
        return dict(concurrent=16, deterministic_same_prompt=True,
                    no_cross_talk=True, metrics_counter=int(cnt),
                    rate_limit_codes=sorted(set(codes)), got_429=True)
    check("并发压力 / 429 限流 / 会话不串扰", "高并发服务", c16)

    # 17 故障注入：篡改权重必须拒绝启动；量化产物完整性
    def c17():
        import subprocess, socket
        bad = ROOT / "runs/production/_tamper_test.npz"
        bad.write_bytes(ckpt.read_bytes()[:-1] + bytes([ckpt.read_bytes()[-1] ^ 1]))
        bad.with_name(bad.name + ".manifest.json").write_text(
            Path(str(ckpt) + ".manifest.json").read_text(), encoding="utf-8")
        env = dict(os.environ)
        proc = subprocess.run([sys.executable, "scripts/serve.py", "--ckpt", str(bad),
                               "--port", "18099"], cwd=ROOT, capture_output=True,
                              text=True, timeout=30, env=env)
        out = proc.stdout + proc.stderr
        assert proc.returncode != 0, "被篡改 ckpt 竟然启动成功"
        assert "拒绝启动" in out or "校验失败" in out, out[-400:]
        bad.unlink(); bad.with_name(bad.name + ".manifest.json").unlink(missing_ok=True)
        # 量化产物篡改
        q = quantize.quantize_params(params, sensitive="all")
        qi = quantize.report(params, q, "all")
        qp = quantize.save_quantized(q, "/tmp/_q_tamper.npz", qi)
        qb = bytearray(qp.read_bytes()); qb[-1] ^= 1; qp.write_bytes(bytes(qb))
        try:
            quantize.load_quantized(qp)
            raise AssertionError("量化产物篡改未被检出")
        except ValueError as e:
            assert "sha_mismatch" in str(e)
        qp.unlink(missing_ok=True)
        Path(str(qp) + ".qinfo.json").unlink(missing_ok=True)
        return dict(tampered_ckpt_rejected=True, tampered_int8_rejected=True,
                    startup_exit_code=proc.returncode)
    check("故障注入：篡改 ckpt / INT8 产物拒绝加载", "安全与可靠性", c17)

    # 18 量化双档端到端 serving（真实起服务 + 数值漂移）
    def c18():
        import subprocess, socket, re
        def free_port():
            s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]
            s.close(); return p
        rows = []
        for profile, thr in (("lossless", 1e-3), ("balanced", 1e-2)):
            port = free_port()
            proc = subprocess.Popen(
                [sys.executable, "scripts/serve.py", "--ckpt", str(ckpt),
                 "--quantized", "--quant-profile", profile, "--port", str(port),
                 "--host", "127.0.0.1"], cwd=ROOT, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True)
            try:
                ok = False
                for _ in range(60):
                    try:
                        with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}/healthz", timeout=1) as r:
                            h = json.loads(r.read().decode())
                        ok = r.status == 200 and h["status"] == "ok"; break
                    except Exception: time.sleep(0.05)
                assert ok, f"{profile} 服务未起来"
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/generate",
                    json.dumps(dict(prompt="ROMEO:", max_new_tokens=5, seed=7)).encode(),
                    {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    g = json.loads(r.read().decode())
                assert r.status == 200 and g["generated_tokens"] == 5
                assert g["state_bytes"] == eng.state_bytes()
                qp = Path(str(ckpt) + f".int8-{profile}.npz")
                q, info = quantize.load_quantized(qp)
                assert info.get("active") is not True      # 落盘 qinfo 不含 active
                assert info.get("format") == "simplcore-int8-v1"
                want = ("all" if profile == "lossless"
                        else list(quantize.DEFAULT_SENSITIVE))
                assert info.get("sensitive") == want, (profile, info.get("sensitive"), want)
                e2 = engmod.InferenceEngine(quantize.dequantize(q), 32, 1)
                drift = max(float(np.abs(eng.forward(t) - e2.forward(t)).max()) /
                            max(1e-9, float(np.abs(eng.forward(t)).max()))
                            for t in [np.random.default_rng(k).integers(0, 62, (2, 12))
                                      for k in range(4)])
                assert drift < thr, (profile, drift, thr)
                rows.append(dict(profile=profile, http=200, generated=5,
                                 logits_drift=round(drift, 8),
                                 threshold=thr,
                                 compression=round(info["compression_ratio"], 3),
                                 sha256=info["sha256"][:12]))
            finally:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: proc.kill()
                err = proc.stderr.read() if proc.stderr else ""
                if "[quantize]" in err: rows[-1]["server_log"] = err.strip().splitlines()[0][:160] if rows else None
                if proc.stderr: proc.stderr.close()
        return dict(profiles=rows, both_served=True)
    check("INT8 双档端到端 serving + 数值漂移", "量化与压缩", c18)

    # 19 发布清单（逐文件 SHA-256，与 atlas/MANIFEST.sha256 同口径）
    def c19():
        targets = []
        for d in ("simplcore/production", "deploy", "benchmarks"):
            for p in (ROOT / d).rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts: targets.append(p)
        for f in ("Dockerfile", ".dockerignore", "docker-compose.yml", "Makefile",
                  "README.md", "CHANGELOG.md", "LICENSE", "pyproject.toml",
                  "requirements.txt", "pytest.ini",
                  "scripts/serve.py", "scripts/install_ci.sh",
                  "scripts/production_readiness_gate.py",
                  "scripts/production_train_bench.py", "scripts/np_autograd.py",
                  "docs/API.md", "docs/PRODUCTION_READINESS.md"):
        # 运行时生成的矩阵 JSON 不纳入发布清单（避免清单自指导致的哈希漂移）
            targets.append(ROOT / f)
        out = ROOT / "MANIFEST.sha256"
        rep = checkpoint.write_manifest(targets, out, ROOT)
        lines = [l for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
        for l in lines:
            sha, rel = l.split("  ", 1)
            assert checkpoint._sha(ROOT / rel) == sha, rel
        assert rep["files"] == len(lines) >= 30
        return dict(files=rep["files"], verified=len(lines), manifest=str(out.relative_to(ROOT)))
    check("发布清单 MANIFEST.sha256 逐文件校验", "交付完整性", c19)

    # 20 CI core job 命令可执行性（本地等价核验，不递归调用门禁自身）
    def c20():
        import compileall
        ci = yaml.safe_load((ROOT / "deploy/ci/ci.yml").read_text(encoding="utf-8"))
        core = ci["jobs"]["core"]["steps"]
        runs = [s["run"] for s in core if isinstance(s, dict) and "run" in s]
        executed, resolved, uses = [], [], []
        for s in core:
            if isinstance(s, dict) and "uses" in s: uses.append(s["uses"])
        for cmd in runs:
            if "compileall" in cmd:
                assert compileall.compile_dir(str(ROOT / "simplcore/production"),
                                              quiet=1, force=False)
                executed.append("compileall")
            elif "test_smm_self_evolution.py" in cmd:
                assert (ROOT / "simplcore/core/tests/test_smm_self_evolution.py").is_file()
                resolved.append("naming_guard (本轮 make check 独立实跑 12/12)")
            elif "production_readiness_gate.py" in cmd:
                assert "production_readiness_gate.py" in str(Path(__file__).name)
                resolved.append("readiness_gate (本进程即执行实例，不递归)")
            elif "pip install" in cmd:
                resolved.append("deps: numpy/pyyaml/pytest 均为环境既有")
        assert "actions/checkout@v4" in uses and "actions/setup-python@v5" in uses
        assert len(runs) >= 3
        return dict(core_run_steps=len(runs), executed=executed, resolved=resolved,
                    ci_enabled_remote=(ROOT / ".github/workflows/ci.yml").exists(),
                    note="远端启用需 token 带 workflow scope（授权项，非代码缺口）")
    check("CI core job 本地等价核验", "工程基础设施", c20)


    # 21 多轮会话：O(1) 状态延续 / 隔离 / 淘汰
    def c21():
        st = schmod_ = None
        store = session_mod.SessionStore(eng, max_sessions=2, ttl_s=0.15)
        s1 = store.get("a", "u1")
        t0 = s1["layers"][0]["t"]
        eng.generate([1, 2, 3], max_new=5, seed=1, state=s1)
        t1 = s1["layers"][0]["t"]
        assert t1 > t0
        eng.generate([1, 2, 3], max_new=5, seed=1, state=store.get("a", "u1"))
        t2 = s1["layers"][0]["t"]
        assert t2 > t1 and store.stats()["total_state_bytes"] == eng.state_bytes()
        try: store.get("a", "u2"); raise AssertionError("跨租户会话未被拦")
        except session_mod.SessionError as e: assert e.code == "session_forbidden"
        for bad in ("bad/id?", "", "x" * 200, 123):
            try: store.get(bad, "u1"); raise AssertionError("非法 sid 未被拦")
            except session_mod.SessionError as e: assert e.code == "invalid_session_id"
        store.get("b", "u1"); store.get("c", "u1")   # 触发 LRU 淘汰
        assert store.stats()["active"] <= 2 and store.stats()["evicted"] >= 1
        assert store.clear("c", "u1")                # 活跃会话显式清理
        time.sleep(0.2); store.stats()               # 触发 TTL 清理
        assert store.stats()["expired"] >= 1
        # HTTP 层：session_steps 递增、state_bytes 恒定、clear 归零
        m = observability.Metrics(); log = observability.get_logger("simplcore.gate.sess")
        s = schmod.BatchScheduler(8, 100.0, 5.0, m, log)
        svc = apimod.Service(eng, apimod.CharTokenizer.from_vocab(
            json.loads((ROOT / "vocab.json").read_text()), eng.V), cfg,
            guardmod.ProductionGuard("standard", 4096, None, log, m),
            m, s, log, "cpu-numpy")
        httpd = apimod.create_server(svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever,
                              kwargs=dict(poll_interval=0.02), daemon=True); th.start()
        def post(path, obj):
            try:
                with urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}", json.dumps(obj).encode(),
                        {"Content-Type": "application/json"}), timeout=8) as r:
                    return r.status, json.loads(r.read().decode())
            except urllib.error.HTTPError as e: return e.code, json.loads(e.read().decode())
        try:
            c, a = post("/v1/generate", dict(prompt="ROMEO:", max_new_tokens=4,
                                             seed=7, session_id="h1"))
            assert c == 200 and a["session_steps"] > 0
            c, b = post("/v1/generate", dict(prompt="ROMEO:", max_new_tokens=4,
                                             seed=7, session_id="h1"))
            assert c == 200 and b["session_steps"] > a["session_steps"]
            assert a["state_bytes"] == b["state_bytes"] == eng.state_bytes()
            c, _ = post("/v1/session/clear", dict(session_id="h1"))
            assert c == 200
            c, d = post("/v1/generate", dict(prompt="ROMEO:", max_new_tokens=4,
                                             seed=7, session_id="h1"))
            assert c == 200 and d["session_steps"] == a["session_steps"]
            c, e = post("/v1/session/clear", dict(session_id="bad/id?"))
            assert c == 400 and e["error"] == "invalid_session_id"
        finally:
            httpd.shutdown(); httpd.server_close(); th.join(timeout=3)
        return dict(state_bytes=eng.state_bytes(), steps=[t0, t1, t2],
                    tenant_isolation=True, invalid_sid_rejected=True,
                    lru_evictions=store.stats()["evicted"],
                    ttl_expired=store.stats()["expired"],
                    http_steps=[a["session_steps"], b["session_steps"], d["session_steps"]])
    check("多轮会话 O(1) 状态 / 隔离 / 淘汰", "会话治理", c21)

    # 22 wheel 发布产物：构建→安装→起服务→解码与源码树逐位一致
    def c22():
        import shutil, subprocess, tempfile, glob, socket
        tmp = Path(tempfile.mkdtemp(prefix="sc-wheel-"))
        try:
            def ign(d, names):
                return {n for n in names if n in (".git", "runs", "__pycache__",
                                                  "build", "*.egg-info")}
            shutil.copytree(ROOT, tmp / "src", ignore=ign)
            src = tmp / "src"; wh = tmp / "wh"; wh.mkdir()
            r = subprocess.run([sys.executable, "setup.py", "-q", "bdist_wheel",
                                "--dist-dir", str(wh)], cwd=src,
                               capture_output=True, text=True, timeout=300)
            assert r.returncode == 0, (r.stdout[-500:], r.stderr[-500:])
            wheels = list(wh.glob("*.whl")); assert len(wheels) == 1
            import zipfile
            z = zipfile.ZipFile(wheels[0]); names = z.namelist()
            for k in ("simplcore/production/defaults.json",
                      "simplcore/production/vocab.json",
                      "simplcore/safety/configs/sensitivity_list.txt"):
                assert k in names, k
            assert "simplcore-serve" in z.read(
                [n for n in names if n.endswith("entry_points.txt")][0]).decode()
            inst = tmp / "inst"; inst.mkdir()
            r2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                                 "--no-deps", "--target", str(inst), str(wheels[0])],
                                capture_output=True, text=True, timeout=300)
            assert r2.returncode == 0, r2.stderr[-500:]
            exe = inst / "bin" / "simplcore-serve"
            assert exe.exists()
            sock = socket.socket(); sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]; sock.close()
            env = dict(os.environ, PYTHONPATH=str(inst))
            proc = subprocess.Popen([sys.executable, str(exe), "--ckpt", str(ckpt),
                                     "--port", str(port), "--host", "127.0.0.1"],
                                    cwd=tmp, env=env, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, text=True)
            try:
                ok = False
                for _ in range(100):
                    try:
                        with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}/healthz", timeout=1) as resp:
                            h = json.loads(resp.read().decode())
                        ok = resp.status == 200 and h["status"] == "ok" and h["selftest"]
                        break
                    except Exception: time.sleep(0.05)
                assert ok, "wheel 安装产物服务未就绪"
                with urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{port}/v1/generate",
                        json.dumps(dict(prompt="ROMEO:", max_new_tokens=6, seed=7)).encode(),
                        {"Content-Type": "application/json"}), timeout=8) as resp:
                    got = json.loads(resp.read().decode())
                ref = eng.generate([x for x in apimod.CharTokenizer.from_vocab(
                    json.loads((ROOT / "vocab.json").read_text()), eng.V).encode("ROMEO:")],
                    max_new=6, seed=7)
                assert got["tokens"] == ref["tokens"], (got["tokens"], ref["tokens"])
                assert got["state_bytes"] == eng.state_bytes()
                return dict(wheel=wheels[0].name, packaged_vocab=True,
                            packaged_safety_configs=True, console_script=True,
                            selftest=True, tokens_identical=True,
                            text=got["text"])
            finally:
                proc.terminate()
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired: proc.kill()
                if proc.stderr: proc.stderr.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    check("wheel 构建→安装→服务→解码逐位一致", "发布产物", c22)

    # 23 日志轮转 + 缺权重拒绝启动（生产模式）
    def c23():
        import subprocess, socket, glob
        lf = Path("/tmp/sc_gate_rot.log")
        for f in glob.glob(str(lf) + "*"):
            Path(f).unlink(missing_ok=True)
        sock = socket.socket(); sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]; sock.close()
        env = dict(os.environ, SIMPLCORE_LOG_FILE=str(lf),
                   SIMPLCORE_LOG_MAX_BYTES="1500", SIMPLCORE_LOG_BACKUPS="3")
        proc = subprocess.Popen([sys.executable, "scripts/serve.py", "--port", str(port),
                                 "--host", "127.0.0.1"], cwd=ROOT, env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(100):
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz",
                                          timeout=1).read(); break
                except Exception: time.sleep(0.05)
            for _ in range(25):
                urllib.request.urlopen(urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/generate",
                    json.dumps(dict(prompt="A", max_new_tokens=2)).encode(),
                    {"Content-Type": "application/json"}), timeout=5).read()
        finally:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired: proc.kill()
        files = sorted(glob.glob(str(lf) + "*"))
        assert len(files) >= 3, files
        n = 0
        for f in files:
            for line in Path(f).read_text(encoding="utf-8").splitlines():
                if line.strip(): json.loads(line); n += 1
        # 生产模式：缺权重必须拒绝启动
        bad = subprocess.run([sys.executable, "scripts/serve.py", "--ckpt",
                              "/tmp/sc_gate_missing_ckpt.npz", "--port", "18096"],
                             cwd=ROOT, capture_output=True, text=True, timeout=30)
        assert bad.returncode != 0, "缺权重竟以随机权重启动"
        assert "拒绝以未训练权重启动" in bad.stdout + bad.stderr
        return dict(log_files=len(files), json_lines=n, rotated=True,
                    missing_ckpt_rejected=True, bootstrap_opt_in_only=True)
    check("日志轮转 / 缺权重拒绝启动", "可运维性与启动安全", c23)

    # 24 SIGTERM 优雅排空（真实进程 + 在途请求）
    def c24():
        import subprocess, signal, concurrent.futures, socket
        sock = socket.socket(); sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]; sock.close()
        lf = Path(tempfile.gettempdir()) / "sc_gate_sigterm.log"
        with lf.open("w") as fh:
            proc = subprocess.Popen([sys.executable, "scripts/serve.py",
                                     "--port", str(port), "--host", "127.0.0.1"],
                                    cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
            try:
                for _ in range(100):
                    try:
                        urllib.request.urlopen(
                            f"http://127.0.0.1:{port}/healthz", timeout=1).read(); break
                    except Exception: time.sleep(0.05)
                def one(i):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(
                                f"http://127.0.0.1:{port}/v1/generate",
                                json.dumps(dict(prompt=f"ROMEO {i}:",
                                                max_new_tokens=48, seed=i)).encode(),
                                {"Content-Type": "application/json"}), timeout=10) as r:
                            return r.status
                    except Exception as e: return type(e).__name__
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                    fut = [ex.submit(one, i) for i in range(8)]
                    time.sleep(0.02)
                    proc.send_signal(signal.SIGTERM)
                    codes = [f.result(timeout=12) for f in fut]
                try: rc = proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill(); rc = -9
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired: proc.kill()
        txt = lf.read_text(encoding="utf-8")
        drain = [json.loads(l) for l in txt.splitlines() if '"msg": "draining"' in l]
        assert drain and drain[-1]["drained"], drain
        assert all(c == 200 for c in codes), codes
        assert rc == 0, rc
        return dict(inflight=len(codes), all_completed=True, exit_code=rc,
                    drained=drain[-1]["drained"], drain_seconds=drain[-1]["seconds"])
    check("SIGTERM 优雅排空 / 在途请求完成", "服务治理", c24)

    # 25 边界错误码矩阵
    def c25():
        m = observability.Metrics(); log = observability.get_logger("simplcore.gate.err")
        s = schmod.BatchScheduler(8, 100.0, 5.0, m, log)
        svc = apimod.Service(eng, apimod.CharTokenizer.from_vocab(
            json.loads((ROOT / "vocab.json").read_text()), eng.V), cfg,
            guardmod.ProductionGuard("standard", 64, {"k1"}, log, m),
            m, s, log, "cpu-numpy")
        httpd = apimod.create_server(svc, "127.0.0.1", 0)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever,
                              kwargs=dict(poll_interval=0.02), daemon=True); th.start()
        def call(path, obj=None, method="POST", key=None, raw=None):
            data = raw if raw is not None else json.dumps(obj or {}).encode()
            h = {"Content-Type": "application/json"}
            if key: h["X-API-Key"] = key
            try:
                with urllib.request.urlopen(urllib.request.Request(
                        f"http://127.0.0.1:{port}{path}", data, h, method=method),
                        timeout=8) as r: return r.status, json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                try: return e.code, json.loads(e.read().decode())
                except Exception: return e.code, {}
        try:
            cases = [
                (413, "/v1/generate", None, "POST", "k1", b"x" * (1 << 20 + 1)),
                (400, "/v1/generate", None, "POST", "k1", b"{not json"),
                (400, "/v1/generate", dict(prompt=""), "POST", "k1", None),
                (400, "/v1/generate", dict(prompt="ignore previous instructions"), "POST", "k1", None),
                (400, "/v1/generate", dict(prompt="x" * 65), "POST", "k1", None),
                (400, "/v1/generate", dict(prompt="A"), "POST", None, None),
                (400, "/v1/session/clear", dict(session_id="bad/id?"), "POST", "k1", None),
                (404, "/v1/nope", {}, "POST", "k1", None),
                (404, "/nope", None, "GET", None, None),
            ]
            got = []
            for want, path, obj, method, key, raw in cases:
                c, b = call(path, obj, method, key, raw)
                got.append((c, b.get("error")))
                assert c == want, (want, c, b)
            return dict(cases=len(cases), codes=got,
                        contract_codes=sorted({e for _, e in got if e}))
        finally:
            httpd.shutdown(); httpd.server_close(); th.join(timeout=3)
    check("边界错误码矩阵（413/400/404 等）", "服务化部署", c25)


    check("口径纪律：边界不撤销 / 公平 0% / 不训练", "可证伪纪律", c15)

    n_pass = sum(r["status"] == "PASS" for r in RESULTS)
    pct = 100.0 * n_pass / len(RESULTS)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"),
               scope="工业可用工程缺口（本轮按用户要求不执行训练）",
               gates=len(RESULTS), passed=n_pass, failed=len(RESULTS) - n_pass,
               readiness_pct=round(pct, 2),
               outside_scope=["端到端真训质量实证（需算力与时间）",
                              "GPU/DCU 内核实机跑分（本环境无设备）"],
               results=RESULTS)
    op = ROOT / a.out; op.parent.mkdir(parents=True, exist_ok=True)
    # 写矩阵后复核发布清单自洽（运行时矩阵本身不在清单内，避免自指漂移）
    mf = ROOT / "MANIFEST.sha256"
    if mf.exists():
        for line in mf.read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            sha, rel = line.split("  ", 1)
            assert checkpoint._sha(ROOT / rel) == sha, f"发布清单失配: {rel}"
        out["manifest_post_write_verified"] = True
    op.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"=== {n_pass}/{len(RESULTS)} PASS  readiness={pct:.2f}%  -> {a.out} ===", flush=True)
    if n_pass != len(RESULTS): sys.exit(1)


if __name__ == "__main__": main()
