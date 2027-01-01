#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 F：基组规模 M（阻尼振荡基个数）——直击「墙 2」表达力差。

全仓 M=8 硬编码（make_params / _balanced_coef / _rho_logit_bias /
_mix_sgc_fft / mix_sgc），从未被当作可调轴攻过。已有 sgc_rho_ladder 只重排
这 8 个 ρ 的时间常数，sgc_pole_expand 只扩实极点，都没动**基的个数**。

零新增参数实现：M_eff 个 ρ 由 8 个可训练 logit_rho 经**常数插值矩阵** I
(M_eff,8) 线性展开 ⇒ 仍是 ρ 的函数、梯度完整、参数账逐位一致（B2 的 32 个
标量不变）；θ 由原 8 点常数插值到 M_eff（不训）。核仍与 t 无关 ⇒ LTI /
O(1) 状态 / 纯度 / 双形式对偶不破；无 QKV-softmax 打分、无跨槽归一化。

先做同步数 200 步探路（M_eff = 8/16/32/64），全档如实登记，不择优隐藏。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import production_train_bench as B
from np_autograd import Tensor, concat, cross_entropy

OUT = ROOT / "runs/axis_probe"
CORPUS = B.Corpus(ROOT / "corpus.txt", 62)
LR = 3e-3


def base_cfg(steps=200, lr=LR):
    cfg = dict(B.DEFAULT)
    cfg.update(dict(V=62, d=64, n_layers=2, seq=128, batch=8, steps=steps,
                    lr=lr, warmup=max(1, round(20 * steps / 200)),
                    b1=0.9, b2=0.999, eps=1e-8, seeds=[0], n_eval=36,
                    eval_len=128, ckpt_every=0, grad_clip=1.0,
                    log_every=10000, residual=False, arch_v4=True, arch_v5=False,
                    sgc_analytic_norm=True, sgc_norm_power=1.0,
                    sgc_gain_mode="l2", sgc_gain_power=1.0,
                    sgc_read_balance=True, sgc_gate_skip=True,
                    sgc_fft_train=True, sgc_kernel_path="toeplitz",
                    sgc_kernel_fuse=True))
    return cfg


def interp_matrix(M_eff):
    """常数插值矩阵 (M_eff,8)：把 8 个 logit_rho 线性展开到 M_eff 点（零参数）。"""
    src = np.arange(8, dtype=np.float64)
    dst = np.linspace(0, 7, M_eff)
    I = np.zeros((M_eff, 8))
    for j, x in enumerate(dst):
        lo = int(np.floor(x)); hi = min(lo + 1, 7)
        w = x - lo
        I[j, lo] += 1 - w
        I[j, hi] += w
    return I


def balanced_coef_M(rho, th_np):
    """_balanced_coef 的动态 M 版（只改 M=8 → rho.shape[0]，公式逐字同源）。"""
    M = rho.data.shape[0]
    one = Tensor(np.ones((M, 1)))
    a = Tensor((2 * np.cos(th_np))[:, None]) * rho
    b = Tensor(-np.ones((M, 1))) * rho * rho
    omb = one - b
    den = (one + b) * (omb * omb - a * a) + Tensor(np.full((M, 1), 1e-8))
    g0 = omb / den
    c = (g0.log() * Tensor(-0.5)).exp()
    norm = (((c * c).sum()).log() * Tensor(0.5)).exp()
    return c / norm


def mix_sgc_bases(P, tok, cfg, M_eff):
    """融合版的参数化基组规模实现（原地等价重写，M_eff=8 时逐位回到落地版）。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    for k in ("sgc_hash_route", "sgc_ffn_route", "ffn_ratio", "arch_v5",
              "sgc_inject_rms", "sgc_read_rms", "sgc_out_rms",
              "sgc_cold_inject", "sgc_cold_store"):
        if cfg.get(k): raise ValueError(f"bases path does not support {k}")
    if not cfg.get("arch_v4"): raise ValueError("bases requires arch_v4")
    conv = B._toeplitz_conv
    M = M_eff
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    I = interp_matrix(M)
    th0 = np.linspace(0.05, 1.2, 8)
    theta = np.interp(np.linspace(0, 7, M), np.arange(8), th0).reshape(M, 1)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        # 零新增参数：常数插值矩阵展开 8 个可训练 logit_rho ⇒ (M,1) Tensor
        _rl = Tensor(I) @ P[p + "logit_rho"].reshape(8, 1)
        rho = _rl.sigmoid()
        a = Tensor(2 * np.cos(theta)) * rho
        b = Tensor(-np.ones((M, 1))) * rho * rho
        coef = balanced_coef_M(rho, theta.ravel())
        one = Tensor(np.ones((M, 1)))
        base_l2 = ((one + b) * ((one - b) * (one - b) - a * a)
                   / (one - b)) + Tensor(np.full((M, 1), 1e-8))
        pw = float(cfg.get("sgc_gain_power", 1.0))
        gain = (base_l2.log() * pw).exp().reshape(M, 1)
        u = (xp @ W2) * (xp @ W1).sigmoid()
        hk = B._iir_kernel_analytic(rho, theta, L)
        hk2 = concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
        Ha, Hb = hk * gain, hk2 * gain
        rho_bank, w_bank, Kp = B._pole_bank(P, p, cfg)
        gp = B._pole_kernel(rho_bank, L)
        Hp = (Tensor(w_bank[:, None]) * gp).sum(axis=0).reshape(1, L)
        H_all = concat([Ha, Hb, Hp], axis=0)
        U = u.transpose(0, 2, 1).reshape(1, Bsz * d, L)
        Y = conv(U, H_all, L)
        y1 = Y[:M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)
        y2 = Y[M:2 * M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)
        _st = y1
        hs = (B._coef_tensor(coef) * _st).sum(axis=2)
        hp = Y[2 * M].reshape(1, Bsz, d, L).transpose(1, 3, 0, 2).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def arm_fn(P, tok, cfg, M_eff):
    return mix_sgc_bases(P, tok, cfg, M_eff) @ P["E"].T


def train(M_eff, steps=200, seed=3, lr=LR):
    cfg = base_cfg(steps, lr)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(arm_fn(P, tok, cfg, M_eff), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = arm_fn(P, tok, cfg, M_eff)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    return dict(M_eff=M_eff, steps=steps, seed=seed, lr=lr,
                wall_s=round(wall, 2), per_step=round(wall / steps, 5),
                bpc128=float(nll.mean() / math.log(2.0)),
                per_window=[float(x) for x in nll.mean(axis=1) / math.log(2.0)],
                param_ledger=B.param_ledger(P))


def dual():
    """M_eff=8 必须逐位回到仓库落地版（融合 + 8 基）。"""
    cfg = base_cfg(steps=5)
    rng = np.random.default_rng(7)
    tok, tgt = CORPUS.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = arm_fn(P, tok, cfg, 8).data
    for p in P.values(): p.zero_grad()
    cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt).backward()
    g0 = {k: p.grad.copy() for k, p in P.items()}
    for p in P.values(): p.zero_grad()
    cross_entropy(arm_fn(P, tok, cfg, 8), tgt).backward()
    g1 = {k: p.grad.copy() for k, p in P.items()}
    fd = float(np.abs(a - b).max())
    gr = max(float(np.abs(g1[k] - g0[k]).max()) / max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
    print(f"  DUAL M=8 vs 落地版: fwd={fd:.3e} grad_rel={gr:.3e}", flush=True)
    return dict(fwd_max_diff=fd, grad_rel_max=gr, pass_=fd < 1e-9 and gr < 1e-9)


def main():
    d = dual()
    assert d["pass_"], d
    rows = []
    for M in (8, 16, 32, 64):
        r = train(M)
        rows.append(r)
        print(f"  M={M:3d} steps=200 bpc={r['bpc128']:.4f} wall={r['wall_s']:.2f}s "
              f"per_step={r['per_step']:.5f}s", flush=True)
    (OUT / "BASES_200.json").write_text(json.dumps(
        dict(dual=d, rows=[{k: v for k, v in r.items() if k != 'per_window'} for r in rows]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
