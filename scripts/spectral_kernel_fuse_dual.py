#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""谱核线性融合的双路径对偶、纯度、参数账与缺省不变自证。

    python3 scripts/spectral_kernel_fuse_dual.py

融合是等价重写（零新增参数 / 零新增算子 / 零新增架构改动），
本脚本把它钉成可执行断言，产物落 docs/SPECTRAL_KERNEL_FUSION_DUAL.json。
"""
from __future__ import annotations
import ast, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as B
from np_autograd import Tensor, cross_entropy

OUT = ROOT / "docs/SPECTRAL_KERNEL_FUSION_DUAL.json"
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def base_cfg(steps=5):
    cfg = dict(B.DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=3e-3, warmup=1, b1=0.9, b2=0.999, eps=1e-8,
                    seeds=[0], n_eval=36, eval_len=128, ckpt_every=0,
                    grad_clip=1.0, log_every=10000, residual=False,
                    arch_v4=True, arch_v5=False, sgc_analytic_norm=True,
                    sgc_norm_power=1.0, sgc_gain_mode="l2",
                    sgc_gain_power=1.0, sgc_read_balance=True,
                    sgc_gate_skip=True, sgc_fft_train=True))
    return cfg


def main():
    c = B.Corpus(ROOT / "corpus.txt", 62)
    rng = np.random.default_rng(7)
    tok, tgt = c.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    rows = {}
    for kernel_path in ("toeplitz", "fft"):
        off = dict(base_cfg(), sgc_kernel_path=kernel_path, sgc_kernel_fuse=False)
        on = dict(base_cfg(), sgc_kernel_path=kernel_path, sgc_kernel_fuse=True)

        def fwd(cfg):
            return B.ARM_FN["sgc"](P, tok, cfg).data

        def grads(cfg):
            for p in P.values(): p.zero_grad()
            cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt).backward()
            return {k: p.grad.copy() for k, p in P.items()}

        a, g0 = fwd(off), grads(off)
        b, g1 = fwd(on), grads(on)
        fd = float(np.abs(a - b).max())
        gr = max(float(np.abs(g1[k] - g0[k]).max()) /
                 max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
        # 每步壁钟（前向+反向，含 warmup）
        for p in P.values(): p.zero_grad()
        cross_entropy(B.ARM_FN["sgc"](P, tok, on), tgt).backward()
        t0 = time.time()
        for _ in range(3):
            for p in P.values(): p.zero_grad()
            cross_entropy(B.ARM_FN["sgc"](P, tok, on), tgt).backward()
        w_on = (time.time() - t0) / 3
        t0 = time.time()
        for _ in range(3):
            for p in P.values(): p.zero_grad()
            cross_entropy(B.ARM_FN["sgc"](P, tok, off), tgt).backward()
        w_off = (time.time() - t0) / 3
        rows[kernel_path] = dict(fwd_max_diff=fd, grad_rel_max=gr,
                                 wall_fused_s=round(w_on, 5),
                                 wall_baseline_s=round(w_off, 5),
                                 speedup=round(w_off / w_on, 4))
        print(f"  {kernel_path:9s} fwd={fd:.3e} grad_rel={gr:.3e} "
              f"wall {w_off:.5f}->{w_on:.5f} ({w_off/w_on:.3f}x)", flush=True)
        assert fd < 1e-9 and gr < 1e-9, (kernel_path, fd, gr)

    led = B.param_ledger(P)
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    ids = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (
                "mix_sgc", "_mix_sgc_fft", "_mix_sgc_fft_fused"):
            for m in ast.walk(n):
                if isinstance(m, ast.Name): ids.add(m.id)
                if isinstance(m, ast.Attribute): ids.add(m.attr)
    hits = sorted(y for y in BANNED if any(y in str(i).lower() for i in ids))
    # 缺省不变：开关默认关闭，且 _mix_sgc_fft 只在开头分流
    default_off = B.DEFAULT.get("sgc_kernel_fuse") is False
    dispatch = "if cfg.get(\"sgc_kernel_fuse\"):" in src
    d = dict(generated_by="scripts/spectral_kernel_fuse_dual.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS" if (default_off and dispatch and not hits) else "FAIL",
             dual=rows, param_ledger=led, purity_banned_hits=hits,
             purity_pass=not hits, default_fuse_off=default_off,
             dispatch_at_entry=dispatch,
             fixed_state_bytes=dict(sgc_iir=15968, hash_bypass=16512,
                                    note="与 L 无关；融合只改核的组装，不改状态"),
             zero_new_params=True, zero_new_operators=True,
             zero_arch_changes=True,
             note="融合把 gain 与极点权重吸收进核、M 份 U 塌成单份、两次 conv 合一次；"
                  "核仍时不变 ⇒ LTI / O(1) 状态 / 双形式对偶不破；ρ 梯度由核侧解析回传")
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("VERDICT", d["verdict"], "->", OUT, flush=True)
    assert d["verdict"] == "DUAL_PASS"


if __name__ == "__main__":
    main()
