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


def load_engine(ckpt: str, quantized: bool, profile: str = "lossless",
                d: int = 32, n_layers: int = 1):
    """权重缺失时生成确定性未训练权重（服务链路可跑，绝不冒充训练产物）。"""
    if Path(ckpt).exists():
        v = checkpoint.verify(ckpt)
        # 无清单的旧 ckpt 允许兼容加载；sha/指纹/格式不符一律拒绝启动，
        # 绝不静默加载被篡改或不完整的权重。
        if not v.get("ok") and v.get("reason") != "missing_manifest":
            raise SystemExit(f"checkpoint 校验失败，拒绝启动: {v['reason']} ({ckpt})")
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
        # INT8 档：量化产物由原始 checkpoint 确定性派生（<ckpt>.int8.npz），
        # 首次启动自动生成；误差超近无损阈值则回退原权重，绝不静默降精度。
        lossless = profile == "lossless"
        sens = "all" if lossless else None
        thr = 1e-3 if lossless else 1e-2
        qpath = Path(str(ckpt) + f".int8-{profile}.npz")
        if qpath.exists():
            # 旧格式（无 format/sha256）自动迁移重建，绝不静默加载未校验产物
            _ip = Path(str(qpath) + ".qinfo.json")
            try: _old = json.loads(_ip.read_text(encoding="utf-8"))
            except Exception: _old = {}
            if _old.get("format") != "simplcore-int8-v1" or not _old.get("sha256"):
                qpath.unlink(missing_ok=True); _ip.unlink(missing_ok=True)
        if not qpath.exists():
            raw = checkpoint.load(ckpt, strict=False)
            q = quantize.quantize_params(raw, sensitive=sens)
            info = quantize.report(raw, q, sens)
            if info["worst_rel_fro_err"] >= thr:
                print(f"[quantize] {profile} 误差 {info['worst_rel_fro_err']:.3e} "
                      f"超阈值 {thr:.0e}，回退原权重", file=sys.stderr, flush=True)
                quantized = False
                info = {"active": False, "profile": profile,
                        "reason": "quant_error_over_threshold"}
            else:
                quantize.save_quantized(q, qpath, info)
                print(f"[quantize] 生成 {qpath.name}（{profile}），压缩 "
                      f"{info['compression_ratio']:.2f}×，worst_rel_fro_err="
                      f"{info['worst_rel_fro_err']:.3e}（计算前反量化，不宣称 INT8 加速）",
                      file=sys.stderr, flush=True)
        if quantized:
            q, info = quantize.load_quantized(qpath)   # 内含 sha256 完整性校验
            params = quantize.dequantize(q)
            info["active"] = True; info["profile"] = profile
    if not quantized:
        params = checkpoint.load(ckpt, strict=False)
        if not params: params = checkpoint.load(ckpt)
        info = {"active": False, "profile": profile, "reason": "fp32_weights"}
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
    ap.add_argument("--quant-profile", choices=("lossless", "balanced"),
                    default="lossless", help="INT8 量化档：近无损(<0.1%)/均衡(<1%)")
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
    eng, qinfo = load_engine(cfg.ckpt, cfg.quantized, a.quant_profile)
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
                                   quantized=qinfo.get("active", False),
                                   quant_profile=qinfo.get("profile"),
                                   quant_ratio=round(float(qinfo.get("compression_ratio", 0)), 3),
                                   quant_err=qinfo.get("worst_rel_fro_err")))
    try: httpd.serve_forever(poll_interval=0.2)
    finally: httpd.server_close()


if __name__ == "__main__": main()
