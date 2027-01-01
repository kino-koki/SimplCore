#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 J：低基档的**谱栅格锚点**（常数插值位置 / θ 栅格），成本完全不变。

轴 H 把 M 降到 2 后每步 0.0346s（≈mamba 0.0331s，墙 1 基本攻破），
正式台仍差 mamba +0.1152 bpc。M=2 只剩 2 个阻尼振荡基 ⇒ **这两个基落在
谱栅格哪里**成了决定性自由度，而全仓从未攻过：
`bases_scale_probe.interp_matrix(M)` 固定 `dst=np.linspace(0,7,M)`，
θ 由 `np.interp(dst, arange(8), linspace(0.05,1.2,8))` 决定，二者都是常数。

零新增参数 / 零成本变化（核数 2M+1=5 不变）/ 零架构改动；
8 个可训练 logit_rho 仍经常数插值矩阵展开、参数账逐位一致、
LTI / O(1) 状态 / 纯度 / 双形式对偶不破（只改常数锚点，不改算子）。

档位（M=2，全列不挑档）：
  J0  基线 dst=[0,7], θ=interp ⇒ [0.05,1.2]
  J1~J5  改 dst（ρ 与 θ 一起插值）：[1,6] [2,5] [3,4] [0,3] [4,7]
  J6~J10 固定 dst=[0,7]、直接指定 θ 对：
          [0.3,0.9] [0.6,1.2] [0.05,0.6] [0.2,0.5] [0.4,0.8]

判据产物前固定：同步数 200 步与同算力 773 步（M=2 正式台步数）两表全列；
门槛 = 同算力档 BEST 相对 J0 改善 ≥ 0.03 bpc（值得进正式独立 seeds 台）。
与 mamba 正式读数 2.6624 的差距只作如实登记，不作为挑档依据。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bases_scale_probe as BP
import kernel_lr_probe as KP
import production_train_bench as B
from np_autograd import Tensor, concat, cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
M = 2
SEED = 3
STEPS = (200, 773)
N_EVAL = 36
TH0 = np.linspace(0.05, 1.2, 8)

VARIANTS = {
    "J0":  (np.array([0., 7.]), None),
    "J1":  (np.array([1., 6.]), None),
    "J2":  (np.array([2., 5.]), None),
    "J3":  (np.array([3., 4.]), None),
    "J4":  (np.array([0., 3.]), None),
    "J5":  (np.array([4., 7.]), None),
    "J6":  (np.array([0., 7.]), np.array([0.30, 0.90])),
    "J7":  (np.array([0., 7.]), np.array([0.60, 1.20])),
    "J8":  (np.array([0., 7.]), np.array([0.05, 0.60])),
    "J9":  (np.array([0., 7.]), np.array([0.20, 0.50])),
    "J10": (np.array([0., 7.]), np.array([0.40, 0.80])),
}


def interp_matrix_at(dst):
    I = np.zeros((len(dst), 8))
    for j, x in enumerate(dst):
        lo = int(np.floor(x)); hi = min(lo + 1, 7); w = x - lo
        I[j, lo] += 1 - w
        I[j, hi] += w
    return I


def spec(variant):
    dst, th = VARIANTS[variant]
    I = interp_matrix_at(dst)
    theta = (np.interp(dst, np.arange(8), TH0) if th is None else th).reshape(M, 1)
    return I, theta


def mix(P, tok, cfg, variant):
    """bases_scale_probe.mix_sgc_bases 的锚点参数化版（其余逐字同源）。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    conv = B._toeplitz_conv
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    I, theta = spec(variant)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        _rl = Tensor(I) @ P[p + "logit_rho"].reshape(8, 1)
        rho = _rl.sigmoid()
        a = Tensor(2 * np.cos(theta)) * rho
        b = Tensor(-np.ones((M, 1))) * rho * rho
        coef = BP.balanced_coef_M(rho, theta.ravel())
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
        hs = (B._coef_tensor(coef) * y1).sum(axis=2)
        hp = Y[2 * M].reshape(1, Bsz, d, L).transpose(1, 3, 0, 2).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def arm(P, tok, cfg, variant):
    return mix(P, tok, cfg, variant) @ P["E"].T


def dual():
    """J0 必须逐位回到 M=2 的轴 H 落地探针（同一常数插值矩阵与 θ）。"""
    cfg = KP.base_cfg(5)
    rng = np.random.default_rng(7)
    tok, tgt = CORPUS.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    a = BP.arm_fn(P, tok, cfg, 2).data
    b = arm(P, tok, cfg, "J0").data
    fd = float(np.abs(a - b).max())
    for p in P.values(): p.zero_grad()
    cross_entropy(BP.arm_fn(P, tok, cfg, 2), tgt).backward()
    g0 = {k: p.grad.copy() for k, p in P.items()}
    for p in P.values(): p.zero_grad()
    cross_entropy(arm(P, tok, cfg, "J0"), tgt).backward()
    gr = max(float(np.abs(P[k].grad - g0[k]).max()) / max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
    print(f"  J0 DUAL fwd={fd:.3e} grad_rel={gr:.3e}", flush=True)
    assert fd < 1e-9 and gr < 1e-9
    return dict(fwd=fd, grad_rel=gr)


def train(variant, steps, seed=SEED):
    cfg = KP.base_cfg(steps)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(arm(P, tok, cfg, variant), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["eval_len"], 12345)
    out = arm(P, tok, cfg, variant)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(variant=variant, steps=steps, seed=seed,
                wall_s=round(wall, 2), per_step=round(wall / steps, 5),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def main():
    d = dual()
    rows = []
    for steps in STEPS:
        for v in VARIANTS:
            r = train(v, steps)
            rows.append(r)
            print(f"  steps={steps:3d} {v:4s} bpc={r['bpc']:.4f} "
                  f"per_step={r['per_step']:.5f}s", flush=True)
    def get(v, s): return [r for r in rows if r["variant"] == v and r["steps"] == s][0]
    tab = {s: dict(base=get("J0", s)["bpc"],
                   variants={v: get(v, s)["bpc"] for v in VARIANTS},
                   best=min(VARIANTS, key=lambda v: get(v, s)["bpc"]))
           for s in STEPS}
    bestv = min((v for v in VARIANTS if v != "J0"), key=lambda v: get(v, 773)["bpc"])
    improve = get("J0", 773)["bpc"] - get(bestv, 773)["bpc"]
    mamba_ref = 2.6624
    gap = get(bestv, 773)["bpc"] - mamba_ref
    print(f"  同算力 773: J0={get('J0',773)['bpc']:.4f} BEST={bestv} "
          f"{get(bestv,773)['bpc']:.4f} improve={improve:.4f} "
          f"gap_vs_mamba={gap:+.4f}", flush=True)
    print(f"  GATE(improve>=0.03): {improve >= 0.03}", flush=True)
    (OUT / "GRID_ANCHOR.json").write_text(json.dumps(dict(
        prereg=dict(variants=list(VARIANTS), steps=list(STEPS), seed=SEED,
                    gate="同算力 773 步最佳非 J0 档相对 J0 改善 >=0.03 bpc",
                    note="与 mamba 2.6624 的差距只如实登记，不作挑档依据"),
        dual=d, spec={v: dict(dst=VARIANTS[v][0].tolist(),
                              theta=(np.interp(VARIANTS[v][0], np.arange(8), TH0).tolist()
                                     if VARIANTS[v][1] is None else VARIANTS[v][1].tolist()))
                      for v in VARIANTS},
        tables=tab, best=bestv, improve_773=improve, gap_vs_mamba=gap,
        gate_pass=bool(improve >= 0.03),
        rows=[{k: v for k, v in r.items() if k != "per_window"} for r in rows]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
