#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 I：逐基输入依赖**读出**（selective readout），状态转移仍严格 LTI。

这是机制级而非旋钮：Mamba 的 selective 在状态转移 A_t（LTV），SGC 要守住
"无输入依赖状态转移"这条硬纯度指标，就不能抄。但 **LTI 卷积的输出组合**
可以是当前 token 的因果函数 α_m(x_t) 而不动 A：

    s_n = A s_{n-1} + [u_n, 0]        (A 常数，LTI，O(1) 状态不变)
    h_n = Σ_m α_m(x_n) · y1_{m,n}     (α 只读当前 token，因果)

⇒ 整段并行 / 流式递推逐位一致（α 不进状态，流式同样按 α_t 组合）、
无 QKV/softmax 打分、**不做跨基归一化**（避开已退役的归一化路由轴）、
零新增参数（门复用已有 W1/W2 投影的前 M 列）。

正对墙 2 的痛处：`coef` 把 M 个基状态压成 1 个 d 维向量的**静态 8 标量
信息瓶颈**；轴 C（单输出门）/ 轴 D（静态跨基混合）都判负，但没人攻过
"逐基、输入依赖、非归一化"这一格。

档位（全列、不挑档）：
  I0 静态 coef（基线，必须逐位回到落地融合版）
  I1 coef · 2σ(xp@W1 前 M 列)      —— 均值≈1，保留能量尺度
  I2 coef · 2σ(xp@W2 前 M 列)      —— 换投影侧
  I3 coef · (1+tanh(xp@W1 前 M 列)) —— 均值≈1，无饱和上限 1
  I4        2σ(xp@W1 前 M 列)      —— 不乘 coef，纯输入依赖

判据产物前固定：同步数 200 步与同算力 387 步两张表全列；
门槛 = 同算力档 BEST 相对 I0 改善 ≥ 0.03 bpc（值得进正式独立 seeds 台）。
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
M = 8
VARIANTS = ("I0", "I1", "I2", "I3", "I4")
SEED = 3
STEPS = (200, 387)
N_EVAL = 36


def alpha_gate(variant, xp, W1, W2, coef, Bsz, L):
    """返回 (B,L,M,1) Tensor 的逐基读出系数；不做跨基归一化。"""
    c = B._coef_tensor(coef)          # (1,1,M,1) 广播用
    if variant == "I0":
        return c
    src = (xp @ W1) if variant in ("I1", "I3", "I4") else (xp @ W2)
    g = src[:, :, :M]                  # (B,L,M)，零新增参数：复用已有投影切片
    if variant == "I3":
        gate = Tensor(1.0) + g.tanh()  # 均值≈1，范围 (0,2)
    else:
        gate = g.sigmoid() * Tensor(2.0)   # 均值≈1，范围 (0,2)
    g4 = gate.reshape(Bsz, L, M, 1)
    return g4 if variant == "I4" else (c * g4)


def mix(P, tok, cfg, variant):
    """bases_scale_probe.mix_sgc_bases 的 M=8 版，只把 coef 换成 α(x_t)。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    conv = B._toeplitz_conv
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    I = BP.interp_matrix(M)
    th0 = np.linspace(0.05, 1.2, 8)
    theta = np.interp(np.linspace(0, 7, M), np.arange(8), th0).reshape(M, 1)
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
        alpha = alpha_gate(variant, xp, W1, W2, coef, Bsz, L)
        hs = (alpha * y1).sum(axis=2)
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
    """I0 必须逐位回到落地融合版；I1 做有限差分 gradcheck。"""
    cfg = KP.base_cfg(5)
    rng = np.random.default_rng(7)
    tok, tgt = CORPUS.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    bb = arm(P, tok, cfg, "I0").data
    fd = float(np.abs(a - bb).max())
    for p in P.values(): p.zero_grad()
    cross_entropy(B.ARM_FN["sgc"](P, tok, cfg), tgt).backward()
    g0 = {k: p.grad.copy() for k, p in P.items()}
    for p in P.values(): p.zero_grad()
    cross_entropy(arm(P, tok, cfg, "I0"), tgt).backward()
    gr = max(float(np.abs(P[k].grad - g0[k]).max()) / max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
    print(f"  I0 DUAL fwd={fd:.3e} grad_rel={gr:.3e}", flush=True)
    assert fd < 1e-9 and gr < 1e-9
    # I1 的梯度正确性（有限差分，6 个分量）
    ps = [P[k] for k in P]
    for p in ps: p.zero_grad()   # finite_diff_gradcheck 内部不清零，需先清干净
    gc = B.finite_diff_gradcheck(
        lambda: arm(P, tok, cfg, "I1"), ps,
        lambda o: cross_entropy(o, tgt), n=6, eps=1e-5, seed=0)
    print(f"  I1 finite_diff_gradcheck = {gc}", flush=True)
    return dict(i0_fwd=fd, i0_grad_rel=gr, i1_gradcheck=gc)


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
            print(f"  steps={steps:3d} {v} bpc={r['bpc']:.4f} "
                  f"per_step={r['per_step']:.5f}s wall={r['wall_s']:.2f}s", flush=True)
    def get(v, s): return [r for r in rows if r["variant"] == v and r["steps"] == s][0]
    tab = {s: dict(base=get("I0", s)["bpc"],
                   variants={v: get(v, s)["bpc"] for v in VARIANTS},
                   best=min(VARIANTS, key=lambda v: get(v, s)["bpc"]))
           for s in STEPS}
    improve = tab[387]["base"] - min(tab[387]["variants"][v] for v in VARIANTS if v != "I0")
    print(f"  同算力 387 步: base={tab[387]['base']:.4f} improve={improve:.4f} "
          f"best={tab[387]['best']}", flush=True)
    print(f"  GATE(improve>=0.03): {improve >= 0.03}", flush=True)
    (OUT / "SELECTIVE_READOUT.json").write_text(json.dumps(dict(
        prereg=dict(variants=list(VARIANTS), steps=list(STEPS), seed=SEED,
                    gate="同算力 387 步最佳非基线档相对 I0 改善 >=0.03 bpc",
                    lti_contract="α 只读当前 token，不进状态转移 A；无跨基归一化"),
        dual=d, tables=tab, improve_387=improve, gate_pass=bool(improve >= 0.03),
        rows=[{k: v for k, v in r.items() if k != "per_window"} for r in rows]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
