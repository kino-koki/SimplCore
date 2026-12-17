#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SimplCore 生产服务入口（纯 numpy，无 torch 依赖）。

    python3 scripts/serve.py --config simplcore/production/defaults.json
    SIMPLCORE_PORT=9000 python3 scripts/serve.py --ckpt runs/production/final.npz
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simplcore.production import config as cfgmod, checkpoint, quantize, engine
from simplcore.production import observability, guard as guardmod, scheduler, api


def load_engine(ckpt: str, quantized: bool, d: int = 32, n_layers: int = 1):
    """权重缺失时生成确定性未训练权重（服务链路可跑，绝不冒充训练产物）。"""
    if not Path(ckpt).exists():
        import sys as _s
        _s.path.insert(0, str(ROOT / "scripts"))
        from production_train_bench import make_params
        from simplcore.production import checkpoint as _ck
        P = {k: v.data.copy() for k, v in make_params(62, 32, 1, 0).items()}
        _ck.save(P, ckpt, meta=dict(origin="deterministic-init (NOT trained)",
                                    purpose="serving pipeline bootstrap"))
        print(f"[bootstrap] 未发现 {ckpt}，已生成确定性未训练权重（NOT trained）",
              file=sys.stderr, flush=True)
    if quantized:
        q, info = quantize.load_quantized(ckpt)
        params = quantize.dequantize(q)
    else:
        params = checkpoint.load(ckpt, strict=False)
        if not params: params = checkpoint.load(ckpt)
        info = {}
    if "E" not in params:
        raise SystemExit(f"checkpoint 缺少 E 张量: {ckpt}")
    d = int(params["E"].shape[1])
    n_layers = max(0, len([k for k in params if k.startswith("L") and k.endswith(".W1")]))
    return engine.InferenceEngine(params, d=d, n_layers=n_layers), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--quantized", action="store_true")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--vocab", default="vocab.json")
    a = ap.parse_args()
    cfg = cfgmod.ServeConfig.load(a.config)
    if a.ckpt: cfg.ckpt = a.ckpt
    if a.quantized: cfg.quantized = True
    if a.host: cfg.host = a.host
    if a.port: cfg.port = a.port
    cfg.validate()

    m = observability.Metrics()
    log = observability.get_logger("simplcore.serve", cfg.log_level)
    eng, qinfo = load_engine(cfg.ckpt, cfg.quantized)
    vp = ROOT / a.vocab
    if vp.exists():
        v = json.loads(vp.read_text(encoding="utf-8"))
        itos = api.CharTokenizer.from_vocab(v, eng.V).itos
    else:
        man = Path(str(cfg.ckpt) + ".manifest.json")
        itos = (json.loads(man.read_text()).get("meta", {}).get("itos")
                if man.exists() else None) or [chr(i) for i in range(eng.V)]
    tok = api.CharTokenizer(itos)
    keys = set(filter(None, os.environ.get("SIMPLCORE_API_KEYS", "").split(","))) or None
    g = guardmod.ProductionGuard(cfg.guard_level, cfg.max_prompt_chars, keys, log, m)
    sch = scheduler.BatchScheduler(cfg.max_concurrency, cfg.rate_limit_qps,
                                   cfg.request_timeout_s, m, log)
    try:
        from simplcore.core.backend.device_portability import probe_backend, describe
        backend = describe(probe_backend())
    except Exception:
        backend = "cpu-numpy (backend probe unavailable)"
    svc = api.Service(eng, tok, cfg, g, m, sch, log, backend)
    httpd = api.create_server(svc, cfg.host, cfg.port)
    api.install_signal_handlers(svc, httpd)
    log.info("serving", extra=dict(host=cfg.host, port=httpd.server_address[1],
                                   backend=backend, vocab=eng.V, dim=eng.d,
                                   quantized=cfg.quantized, qinfo=qinfo))
    try: httpd.serve_forever(poll_interval=0.2)
    finally: httpd.server_close()


if __name__ == "__main__": main()
