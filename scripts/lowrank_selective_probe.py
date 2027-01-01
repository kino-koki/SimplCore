#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 L：**低基档**的逐基输入依赖选择性读出（轴 I × 轴 H 的组合）。

轴 I 判负是在 M=8 下测的；M=2 时只剩「快 / 慢」两个阻尼振荡基，
逐基 α(x_t) 在两者间动态加权 ≈ **输入依赖的时间尺度选择**，
这比 8 路门更接近 Mamba selective 的能力，但仍不进状态转移 A：

    s_n = A s_{n-1} + [u_n, 0]        (A 常数，LTI / O(1) 状态不变)
    h_n = Σ_{m=0,1} α_m(x_n) · y1_{m,n}

⇒ 这是**有理论动机的机制级组合轴**，不是旋钮搜索；LTI / 纯度 / 双形式
对偶不破、零新增参数（门复用 W1/W2 前 2 列）、不做跨基归一化。

档位（M=2，全列不挑档）：
  K0 静态 coef（轴 H 的 M=2 基线，逐位回退）
  K1 coef·2σ(xp@W1 前 2 列)   K2 coef·2σ(xp@W2 前 2 列)
  K3 coef·(1+tanh(xp@W1 前 2 列))
  K4 2σ(xp@W1 前 2 列)（不乘 coef）

区制：同步数 200 步 + 同算力 773 步（M=2 正式台步数）两表全列，
seed=3、n_eval=36、同语料同 windows(12345)；mamba 809 步作参照。
判据产物前固定：同算力档 BEST 的 36 窗配对 `BEST−mamba` 均值 ≤ 0
且 CI95 上界 < 0 ⇒ 值得进正式 3 seeds 仲裁；否则判负。
额外确认档：轴 K 发现全臂同构 lr=1e-2 / warm=0.20 使两臂绝对 bpc
降约 0.17 —— 在最优档上补一组同构 lr 确认（如实登记、不挑档、
不冲抵；lr 对 sgc 与 mamba 同构施加）。
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bases_scale_probe as BP
import kernel_lr_probe as KP
import grid_anchor_probe as GA
import production_train_bench as B
from np_autograd import Tensor, cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
M = 2
VARIANTS = ("K0", "K1", "K2", "K3", "K4")
SEED = 3
STEPS = {"sgc": 773, "mamba": 809}
ES_STEPS = 200
N_EVAL = 36
CONFIRM = dict(lr=1e-2, warm_frac=0.20)


def cfg_for(arm, steps, lr=3e-3, warm_frac=0.10):
    c = KP.base_cfg(steps, lr=lr)
    c["warmup"] = max(1, round(warm_frac * steps))
    if arm == "mamba": c["mamba_parallel_scan"] = True
    return c


def alpha(variant, xp, W1, W2, coef, Bsz, L):
    """(B,L,M,1) 逐基读出系数，不做跨基归一化。"""
    c = B._coef_tensor(coef)
    if variant == "K0": return c
    src = (xp @ W1) if variant in ("K1", "K3", "K4") else (xp @ W2)
    g = src[:, :, :M]
    gate = (Tensor(1.0) + g.tanh()) if variant == "K3" else (g.sigmoid() * Tensor(2.0))
    g4 = gate.reshape(Bsz, L, M, 1)
    return g4 if variant == "K4" else (c * g4)


def arm_fn(P, tok, cfg, variant):
    """基于 grid_anchor_probe.mix 的 J0 锚点，只替换 coef 为 α(x_t)。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    conv = B._toeplitz_conv
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    I, theta = GA.spec("J0")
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
        gain = (base_l2.log() * float(cfg.get("sgc_gain_power", 1.0))).exp().reshape(M, 1)
        u = (xp @ W2) * (xp @ W1).sigmoid()
        hk = B._iir_kernel_analytic(rho, theta, L)
        hk2 = GA.concat([Tensor(np.zeros((M, 1))), hk[:, :L - 1]], axis=1)
        Ha, Hb = hk * gain, hk2 * gain
        rho_bank, w_bank, Kp = B._pole_bank(P, p, cfg)
        gp = B._pole_kernel(rho_bank, L)
        Hp = (Tensor(w_bank[:, None]) * gp).sum(axis=0).reshape(1, L)
        H_all = GA.concat([Ha, Hb, Hp], axis=0)
        U = u.transpose(0, 2, 1).reshape(1, Bsz * d, L)
        Y = conv(U, H_all, L)
        y1 = Y[:M].reshape(M, Bsz, d, L).transpose(1, 3, 0, 2)
        hs = (alpha(variant, xp, W1, W2, coef, Bsz, L) * y1).sum(axis=2)
        hp = Y[2 * M].reshape(1, Bsz, d, L).transpose(1, 3, 0, 2).sum(axis=2)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = (hs + hp) @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h) @ P["E"].T


def dual():
    cfg = KP.base_cfg(5)
    rng = np.random.default_rng(7)
    tok, tgt = CORPUS.batch(rng, 128, 8)
    P = B.make_params(62, 64, 2, 0)
    a = BP.arm_fn(P, tok, cfg, 2).data
    b = arm_fn(P, tok, cfg, "K0").data
    fd = float(np.abs(a - b).max())
    for p in P.values(): p.zero_grad()
    cross_entropy(BP.arm_fn(P, tok, cfg, 2), tgt).backward()
    g0 = {k: p.grad.copy() for k, p in P.items()}
    for p in P.values(): p.zero_grad()
    cross_entropy(arm_fn(P, tok, cfg, "K0"), tgt).backward()
    gr = max(float(np.abs(P[k].grad - g0[k]).max()) / max(1e-12, float(np.abs(g0[k]).max())) for k in g0)
    print(f"  K0 DUAL fwd={fd:.3e} grad_rel={gr:.3e}", flush=True)
    assert fd < 1e-9 and gr < 1e-9
    ps = [P[k] for k in P]
    for p in ps: p.zero_grad()
    gc = B.finite_diff_gradcheck(lambda: arm_fn(P, tok, cfg, "K1"), ps,
                                 lambda o: cross_entropy(o, tgt),
                                 n=6, eps=1e-5, seed=0)
    print(f"  K1 finite_diff_gradcheck = {gc:.3e}", flush=True)
    return dict(fwd=fd, grad_rel=gr, gradcheck=gc)


def train(key, steps, lr=3e-3, warm_frac=0.10, seed=SEED):
    arm = "mamba" if key == "mamba" else "sgc"
    cfg = cfg_for(arm, steps, lr, warm_frac)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], seed)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"], cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    fwd = (lambda P_, t, c: B.ARM_FN["mamba"](P_, t, c)) if arm == "mamba" else (
        lambda P_, t, c: arm_fn(P_, t, c, key))
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(fwd(P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, cfg["eval_len"], 12345)
    out = fwd(P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(pr[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(key=key, steps=steps, lr=lr, warm_frac=warm_frac, seed=seed,
                warmup=cfg["warmup"], wall_s=round(wall, 2),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array([x - y for x, y in zip(a, b)], dtype=np.float64)
    lo, hi = B.bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=len(d))


def main():
    du = dual()
    cache = OUT / "LOWRANK_SELECTIVE_CACHE.json"
    runs = json.loads(cache.read_text()) if cache.exists() else {}
    def get(k, s, lr=3e-3, w=0.10):
        key = f"{k}/{s}/{lr}/{w}"
        if key in runs:
            print(f"  {key:36s} CACHED bpc={runs[key]['bpc']:.4f}", flush=True)
        else:
            runs[key] = train(k, s, lr, w)
            cache.write_text(json.dumps(runs))
            print(f"  {key:36s} bpc={runs[key]['bpc']:.4f} "
                  f"wall={runs[key]['wall_s']:.1f}s", flush=True)
        return runs[key]

    rows = []
    for s in (ES_STEPS, STEPS["sgc"]):
        for k in VARIANTS:
            rows.append(get(k, s))
    mamba = get("mamba", STEPS["mamba"])

    def stat(k, s, lr=3e-3, w=0.10):
        a = [r for r in runs.values() if r["key"] == k and r["steps"] == s
             and r["lr"] == lr and r["warm_frac"] == w][0]
        return a

    table = []
    for k in VARIANTS:
        v = paired(stat(k, STEPS["sgc"])["per_window"], mamba["per_window"])
        table.append(dict(variant=k, bpc200=stat(k, ES_STEPS)["bpc"],
                          bpc_eb=stat(k, STEPS["sgc"])["bpc"], **v))
        print(f"  EB {k} bpc={stat(k,STEPS['sgc'])['bpc']:.4f} "
              f"diff_vs_mamba={v['mean_diff']:+.4f} "
              f"CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] wins={v['wins']}/36", flush=True)
    best = min((t for t in table if t["variant"] != "K0"),
               key=lambda t: t["mean_diff"])
    improve = stat("K0", STEPS["sgc"])["bpc"] - best["bpc_eb"]
    hits = [t for t in table if t["mean_diff"] <= 0 and t["ci95"][1] < 0]
    print(f"  BEST {best['variant']} improve_vs_K0={improve:.4f} "
          f"best_diff={best['mean_diff']:+.4f} mamba={mamba['bpc']:.4f}", flush=True)
    print(f"  GATE(存在档 mean<=0 且 CI_hi<0): {bool(hits)}", flush=True)

    # 额外确认档：全臂同构 lr=1e-2 / warm=0.20（轴 K 发现的更好标定）
    conf = {}
    for k, s in ((best["variant"], STEPS["sgc"]), ("K0", STEPS["sgc"]),
                 ("mamba", STEPS["mamba"])):
        r = get(k, s, CONFIRM["lr"], CONFIRM["warm_frac"])
        conf[k] = r
        print(f"  CONFIRM {k:6s} bpc={r['bpc']:.4f} wall={r['wall_s']:.1f}s", flush=True)
    cp = paired(conf[best["variant"]]["per_window"], conf["mamba"]["per_window"])
    print(f"  CONFIRM paired {best['variant']}−mamba diff={cp['mean_diff']:+.4f} "
          f"CI=[{cp['ci95'][0]:+.4f},{cp['ci95'][1]:+.4f}] wins={cp['wins']}/36", flush=True)

    (OUT / "LOWRANK_SELECTIVE.json").write_text(json.dumps(dict(
        prereg=dict(variants=list(VARIANTS), steps=[ES_STEPS, STEPS["sgc"]],
                    mamba_steps=STEPS["mamba"], seed=SEED, n_eval=N_EVAL,
                    gate="同算力档存在某 K 使 36 窗配对差 mean<=0 且 CI95_hi<0",
                    confirm="全臂同构 lr=1e-2/warm=0.20 补一组确认，不挑档不冲抵"),
        dual=du, mamba_bpc=mamba["bpc"], table=table,
        best=dict(variant=best["variant"], improve_vs_K0=improve,
                  mean_diff=best["mean_diff"], ci95=best["ci95"]),
        hits=[t["variant"] for t in hits], gate_pass=bool(hits),
        confirm=dict(lr=CONFIRM["lr"], warm_frac=CONFIRM["warm_frac"],
                     bpc={k: v["bpc"] for k, v in conf.items()}, paired=cp),
        boundaries=["LTI / O(1) 状态 / 纯度不破；α 只读当前 token，不进状态转移 A",
                    "零新增参数/算子；不做跨基归一化",
                    "tiny 规模 / 纯 numpy 2 线程 CPU / 单 seed=3 探路",
                    "不进 200M 主表，不与既有各台冲抵；§9 不撤销"]),
        ensure_ascii=False, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
