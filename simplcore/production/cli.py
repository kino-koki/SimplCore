# -*- coding: utf-8 -*-
"""包内服务入口：``simplcore-serve``（pip install 后可用，不依赖仓库根目录）。

``scripts/serve.py`` 保留为源码树薄包装；wheel/容器均可直接使用本入口。
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent          # simplcore/production
INSTALL_ROOT = PKG_ROOT.parents[1]                 # 源码树根 / site-packages 父级
sys.path.insert(0, str(INSTALL_ROOT))

from simplcore.production import config as cfgmod, checkpoint, quantize, engine
from simplcore.production import observability, guard as guardmod, scheduler, api, session


def load_engine(ckpt: str, quantized: bool, profile: str = "lossless",
                allow_bootstrap: bool = False):
    """权重缺失时生成确定性未训练权重（服务链路可跑，绝不冒充训练产物）。"""
    if Path(ckpt).exists():
        v = checkpoint.verify(ckpt)
        # 无清单的旧 ckpt 允许兼容加载；sha/指纹/格式不符一律拒绝启动。
        if not v.get("ok") and v.get("reason") != "missing_manifest":
            raise SystemExit(f"checkpoint 校验失败，拒绝启动: {v['reason']} ({ckpt})")
    if not Path(ckpt).exists():
        if not allow_bootstrap:
            raise SystemExit(
                f"权重缺失，拒绝以未训练权重启动: {ckpt}（生产模式；"
                "开发可设 SIMPLCORE_ALLOW_BOOTSTRAP=1）")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        try:
            from production_train_bench import make_params
        except ImportError:
            raise SystemExit(
                f"未发现 {ckpt}，且无法生成确定性初始化权重（需要 scripts/production_train_bench.py）")
        P = {k: v.data.copy() for k, v in make_params(62, 32, 1, 0).items()}
        checkpoint.save(P, ckpt, meta=dict(
            origin="deterministic-init (NOT trained)",
            purpose="serving pipeline bootstrap",
            itos=load_itos("vocab.json", ckpt, 62)))
        print(f"[bootstrap] 未发现 {ckpt}，已生成确定性未训练权重（NOT trained）",
              file=sys.stderr, flush=True)
    if quantized:
        lossless = profile == "lossless"
        sens = "all" if lossless else None
        thr = 1e-3 if lossless else 1e-2
        qpath = Path(str(ckpt) + f".int8-{profile}.npz")
        if qpath.exists():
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
            q, info = quantize.load_quantized(qpath)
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


def load_itos(vocab_arg: str, ckpt: str, V: int):
    """词表随权重/发布包走，保证安装产物与源码树解码逐位一致。"""
    # 1) 显式 --vocab
    vp = Path(vocab_arg)
    cands = [vp] if vp.is_absolute() else [Path.cwd() / vp, INSTALL_ROOT / vp]
    for p in cands:
        if p.exists():
            return api.CharTokenizer.from_vocab(
                json.loads(p.read_text(encoding="utf-8")), V).itos
    # 2) 权重清单自带 itos（最理想：权重与词表不可分）
    man = Path(str(ckpt) + ".manifest.json")
    if man.exists():
        itos = json.loads(man.read_text(encoding="utf-8")).get("meta", {}).get("itos")
        if itos: return api.CharTokenizer.from_vocab({"itos": itos}, V).itos
    # 3) 包内随 wheel 发布的词表
    pkg = PKG_ROOT / "vocab.json"
    if pkg.exists():
        return api.CharTokenizer.from_vocab(
            json.loads(pkg.read_text(encoding="utf-8")), V).itos
    return [chr(i) for i in range(V)]


def build_parser():
    ap = argparse.ArgumentParser(prog="simplcore-serve")
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--quantized", action="store_true")
    ap.add_argument("--quant-profile", choices=("lossless", "balanced"),
                    default="lossless", help="INT8 量化档：近无损(<0.1%)/均衡(<1%)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--vocab", default="vocab.json")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    cfg = cfgmod.ServeConfig.load(a.config)
    if a.ckpt: cfg.ckpt = a.ckpt
    if a.quantized: cfg.quantized = True
    if a.host: cfg.host = a.host
    if a.port: cfg.port = a.port
    cfg.validate()

    m = observability.Metrics()
    log = observability.get_logger("simplcore.serve", cfg.log_level,
                                   log_file=cfg.log_file,
                                   max_bytes=cfg.log_max_bytes,
                                   backups=cfg.log_backups)
    eng, qinfo = load_engine(cfg.ckpt, cfg.quantized, a.quant_profile,
                             cfg.allow_bootstrap)
    tok = api.CharTokenizer(load_itos(a.vocab, cfg.ckpt, eng.V))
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
                                   quant_err=qinfo.get("worst_rel_fro_err"),
                                   selftest=svc.selftest, sessions=svc.sessions.stats()))
    try: httpd.serve_forever(poll_interval=0.2)
    finally: httpd.server_close()


if __name__ == "__main__": main()
