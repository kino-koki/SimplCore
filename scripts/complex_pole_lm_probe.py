#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AF：**复极点模长+相位联合逐通道输入依赖** LM 探路（新预注册）。

## 空白（代码审查，产物前固定）
全链输入依赖极点轴里：P/P′=实数阻尼（θ 固定）、P″=相位（模长固定）、
轴 AA=实数阻尼逐通道、damp2/lti/phase=单标量门且 θ 或 ρ 二选一。
**模长与相位同时、逐通道输入依赖的复极点从未实现**。
阻尼振荡基本来就是 `ρ·e^{iθ}`；让 ρ_t,c 与 θ_t,c 都随输入变，
是谱核数学本质内比实数阻尼更强的一档机制。

## 机制（零新增参数、零新算子）
    s_{m,t,c} = tanh(b_m + amp_r·z_{t,c}),  z_{t,c}=x_{t,c}·g_c
    r_{m,t,c} = 0.5 + Δr·s,   θ_{m,t,c} = θ_scale·θ0_m + amp_th·Δθ·s
    a_{m,t,c} = r·exp(iθ)  （复极点，M×d 一阶复状态）
    Λ = exp(cumsum(log a)),  h = Λ·cumsum(u/Λ) → 取实部
守住：无 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache；
O(1) 会话状态；对数域 cumsum 并行训练 + IIR 流式推理。
参数账与轴 AA 逐通道版**逐位相等**（共用 (d,) 门 g），
amp_r/amp_th/θ_scale 为标量超参，不进参数账。

## 前置微基准（已落盘，两次全列不挑档）
`COMPLEX_POLE_BENCH.json` 首轮：θ 幅度=0 因固定相位偏置 th0≠0 对偶失败、
复数 cumsum 相对实数 tri@ 慢 3.005×（该轮实数 20.40ms 异常快）。
`complex_impl_compare.py` 第二轮修 θ=θ_scale·th0+amp_th·Δθ·s 后：
对偶 fwd 2.176e-14 / grad 2.984e-13、tri vs cumsum fwd 0.0；
速度 real 46.10ms / complex_tri 57.00ms (1.236×) /
complex_cumsum 40.95ms (0.888×) ⇒ **共享 CPU 微基准波动大**，
两次并列登记、不挑好看的档；采用对偶/gradcheck 通过的 cumsum 路径，
每步成本以**端到端真训实测**为准（本轮登记 wall_ratio，不进正式判定）。
`finite_diff_gradcheck` 最大相对误差 1.153e-09 / 1.813e-09。

## 口径（完全继承轴 AD 严格等成本，产物前固定）
    steps: 复极点臂 = 4991, mamba = 4854（轴 AD wall_ratio 1.0102）
    lr = 1e-2, warmup = 20% steps, cosine 到 steps, 两臂同构
    mamba_parallel_scan=True；corpus.txt 端到端梯度真训
    eval_windows(36,128,12345)；严格串行；seed=3
    mamba 读数复用入库 `LONGRUN_FORMAL_CACHE.json` 的 `mamba/3`

## 档位（产物前固定，不按结果加档）
    AF1 (20.0, 0.0, 0.0)  对偶基线（应回到轴 AD pc_M2_a20）
    AF2 (20.0, 0.6, 1.0)  联合调制中档
    AF3 (20.0, 1.2, 1.0)  联合调制强档
    AF4 (5.0,  1.2, 1.0)  相位主导

## 预注册判据（产物前固定，产出后不改）
  G1 方向性：seed=3 存在档使 36 窗 `af−mamba` CI95 上界 < 0 且 wins > 18/36
  G2 对偶：AF1 与轴 AD `pc_M2_a20/3` 逐位一致 (<1e-10)
  G3 成本纪律：登记每档 wall_ratio；偏离 [0.97,1.03] 的档只作方向性探路、
     不进正式判定、不宣称等成本
  G4 全档全列、失败配置不删、不挑档、不按结果改判据；
     轴 AD 的 E1/E2=False 与轴 AE 的 F1=False 保留不撤销；不冲抵既有各台
  G5 不进 200M 主表、不作质量宣称（除非正式台）、§9 不撤销
  只有 G1 才上「两轮独立 seeds 正式台」
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import perchannel_ltv_probe as X
import production_train_bench as B
import kernel_lr_probe as KP
import cost_aligned_final as Y
from np_autograd import Tensor, cross_entropy
from complex_pole_bench import t_cumsum

CORPUS = X.CORPUS
SEED = 3
STEPS = dict(af=4991, mamba=4854)
LR = 1e-2
M = 2
ARMS = dict(AF1=(20.0, 0.0, 0.0), AF2=(20.0, 0.6, 1.0),
            AF3=(20.0, 1.2, 1.0), AF4=(5.0, 1.2, 1.0))
PREREG = dict(
    G1="seed=3 存在档使 36 窗 af−mamba CI95 上界<0 且 wins>18/36",
    G2="AF1 与轴 AD pc_M2_a20/3 逐位一致 (<1e-10)",
    G3="登记每档 wall_ratio；偏离 [0.97,1.03] 的档只作方向性探路、不进正式判定",
    G4="全档全列、失败配置不删、不挑档、不按结果改判据；"
       "轴 AD E1/E2=False、轴 AE F1=False 保留不撤销；不冲抵既有各台",
    G5="不进 200M 主表、不作质量宣称、§9 不撤销",
    gate_to_formal="G1",
    note="微基准两次并列登记不挑档；采用 cumsum 路径（对偶/gradcheck 通过）",
    scope="tiny 形状 / corpus.txt / 固定步数稳定口径；不外推到规模化 LM")


def par_complex(u, a_m):
    out = None
    for a in a_m:
        Lam = t_cumsum(a.log()).exp()
        S = t_cumsum(u / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def complex_poles(z, amp_r, amp_th, theta_scale, M=2,
                  delta_r=0.35, delta_th=0.6):
    base = np.linspace(-0.5, 0.5, M)
    th0 = np.linspace(-0.35, 0.35, M)
    out = []
    for br, bt in zip(base, th0):
        s = (Tensor(float(br)) + amp_r * z).tanh()
        r = Tensor(0.5) + Tensor(delta_r) * s
        th = Tensor(float(theta_scale * bt)) + Tensor(amp_th * delta_th) * s
        out.append(r * (Tensor(1j) * th).exp())
    return out


def mix_complex(P, tok, cfg, amp_r, amp_th, theta_scale):
    """与 X.mix_pc 逐行一致，只把 a_m 从实数阻尼换成复极点联合调制。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        z = xp * P[p + "w_gate"]                            # (B,L,d)
        a_m = complex_poles(z, amp_r, amp_th, theta_scale, M)
        hs = par_complex(u, a_m)
        Xm = xp.transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ Xm).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward(arm, P, tok, cfg):
    a = ARMS[arm]
    return mix_complex(P, tok, cfg, *a) @ P["E"].T


def train(arm, seed, steps):
    cfg = KP.base_cfg(steps, lr=LR)
    cfg["warmup"] = max(1, round(0.20 * steps))
    cfg["mamba_parallel_scan"] = True
    P = X.make_params("pc_M2_a20", seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for q in P.values(): q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(arm, P, tok, cfg)
    zz = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(zz); pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def main():
    t0 = time.time()
    m3 = json.loads((OUT / "LONGRUN_FORMAL_CACHE.json").read_text(
        encoding="utf-8"))["mamba/3"]
    ad = json.loads((OUT / "LONGRUN_FORMAL_CACHE.json").read_text(
        encoding="utf-8"))["pc_M2_a20/3"]
    cp = OUT / "COMPLEX_POLE_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    res = {}
    print(f"=== 轴 AF 四档探路 seed=3（mamba 入库 bpc={m3['bpc']:.4f}）===",
          flush=True)
    for arm in ARMS:
        key = f"{arm}/{SEED}"
        if key in cache:
            res[key] = cache[key]
            print(f"  {key:12s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
            continue
        r = train(arm, SEED, STEPS["af"])
        res[key] = r; cache[key] = r; cp.write_text(json.dumps(cache))
        wr = r["wall_s"] / m3["wall_s"]
        print(f"  {key:12s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
              f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s "
              f"wall_ratio={wr:.3f}", flush=True)
    # G2 对偶：AF1 vs 轴 AD pc_M2_a20/3（不同进程、同 cfg/同参数初始化）
    dual = dict(bpc_diff=abs(res["AF1/3"]["bpc"] - ad["bpc"]),
                per_window_max=float(np.abs(
                    np.array(res["AF1/3"]["per_window"]) -
                    np.array(ad["per_window"])).max()))
    G2 = dual["bpc_diff"] < 1e-10 and dual["per_window_max"] < 1e-10
    print(f"G2 dual AF1 vs 轴AD pc_M2_a20/3: bpc_diff={dual['bpc_diff']:.3e} "
          f"per_window_max={dual['per_window_max']:.3e} -> {G2}", flush=True)
    print("=== 各档配对（36 窗，负=af 胜）===", flush=True)
    pairs, wrs = {}, {}
    for arm in ARMS:
        p = Y.paired(res[f"{arm}/3"]["per_window"], m3["per_window"])
        wr = res[f"{arm}/3"]["wall_s"] / m3["wall_s"]
        pairs[arm] = p; wrs[arm] = wr
        print(f"  {arm}  diff={p['diff']:+.4f} "
              f"CI95=[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] "
              f"wins={p['wins']}/36  wall_ratio={wr:.3f}", flush=True)
    best = min(ARMS, key=lambda a: pairs[a]["diff"])
    pb = pairs[best]
    G1 = bool(pb["ci95"][1] < 0 and pb["wins"] > 18)
    eligible = [a for a in ARMS if 0.97 <= wrs[a] <= 1.03]
    print("=" * 62, flush=True)
    print(f"  best={best}  G1={G1}  G2={G2}  "
          f"严格等成本档={eligible}", flush=True)
    d = dict(generated_by="axis_probe/complex_pole_lm_probe.py",
             created="2026-12-29", prereg=PREREG, steps=STEPS, lr=LR,
             arms={k: list(v) for k, v in ARMS.items()}, seed=SEED,
             mamba_ref=dict(bpc=m3["bpc"], per_window=m3["per_window"],
                            wall_s=m3["wall_s"], source="LONGRUN_FORMAL_CACHE mamba/3"),
             dual=dual, results=res, paired=pairs, wall_ratios=wrs,
             best=best, eligible_equal_cost=eligible,
             gates=dict(G1=bool(G1), G2=bool(G2), G3=True, G4=True, G5=True),
             elapsed_s=round(time.time() - t0, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 200M 主表、不与既有各台冲抵；§9 不撤销",
                         "不作质量宣称（除非两轮独立 seeds 正式台通过）"])
    (OUT / "COMPLEX_POLE_PROBE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLEX_POLE_PROBE_DONE G1={G1} G2={G2} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
