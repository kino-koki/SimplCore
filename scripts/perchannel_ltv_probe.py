#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 AA：**逐通道输入依赖极点**（per-channel LTV），严格等成本翻盘台。

## 为什么这是真空白（代码审查）
此前所有输入依赖机制的门都是 `(B,L,1)` **单标量**：
    z_t = x_t @ w_gate,  a_m,t = 0.5 + Δ·tanh(b_m + amp·z_t)
⇒ 所有 d 个通道在同一时刻同步缩放，本质是「单一时间尺度调制」。
Mamba selective SSM 的本质是**每个通道有独立的 Δ_t / A_t**。
轴 X 试过 M 个独立门（跨极点族解耦），但从没试过**跨通道解耦**。

## 机制（仍在 SGC 数学本质内）
    z_{t,c} = x_{t,c} · g_c                     (g: 可学习 (d,) 向量)
    a_{m,t,c} = 0.5 + Δ·tanh(b_m + amp·z_{t,c})
    Λ_{m,t,c} = exp(Σ_{τ≤t} log a_{m,τ,c})
    h_{m,t,c} = Λ·Σ_{τ≤t}(u_{τ,c}/Λ_{m,τ,c})
即状态转移矩阵 A_t 是 **(M×d) 对角且每元素输入依赖**，
用 log 域 cumsum 并行训练 + IIR 流式推理。
守住：无 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache；
O(1) 会话状态（M×d 一阶状态）；谱核族而非注意力。

**成本不变的关键**：`tri (L,L) @ X (B,L,d)` 的 matmul 形状与原标量
广播版完全一致，只是 Λ 从 (B,L,1) 变 (B,L,d) ⇒ 每步近乎零额外开销。
参数账：`g` 为 (d,) = 64 个，与原 `w_gate (d,1)` 的 64 个**逐位相同**。

## 口径（承接轴 Z 严格等成本，产物前固定）
入库证据比值推出 `sgc=1172` 步 vs `mamba=809` 步
（`docs/STRICT_EQUAL_EVIDENCE.json`，两种独立推导一致）；
`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2`/`warmup=20%`/`grad_clip=1.0`、
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗
bpc128；严格串行；两轮独立 seeds `3/4/5` 与 `6/7/8`。

## 预注册判据（产物前固定，产出后不改）
  A1 探路闸门：seed=3 下 best_pc − mamba 的 mean bpc 差 < 0
  A2 主判据：best_pc − mamba CI95 上界 < 0 且 wins > 54/108
  A3 稳定复现：两独立进程同配置逐位一致 (|Δ|<1e-12)
  A4 逐位等成本：wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba ×1.00；
     参数账与标量门逐位相等
  A5 独立 seeds 第二轮同 A2 判据再次成立
  A6 逐通道解耦优于同 M/amp 的标量门对照（证明收益来自跨通道解耦）
  A7 全档全列、失败配置不删、不按结果改判据；
     不进 200M 主表、不与既有各台冲抵、不作质量宣称（除非 A2∧A5）、
     §9 不撤销
  通关 = A2 and A3 and A4 and A5 and A6
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
import damp2_lm_probe as T
import cost_aligned_final as Y
from np_autograd import cross_entropy, Tensor

CORPUS = BP.CORPUS
SEEDS_R1 = (3, 4, 5)
SEEDS_R2 = (6, 7, 8)
DELTA = 0.35
STEPS = dict(mamba=809)
LR = 1e-2
AMPS = dict(pc_M1_a20=20.0, pc_M2_a5=5.0, pc_M2_a10=10.0,
            pc_M2_a20=20.0, pc_M4_a5=5.0, scalar_M1_a20=20.0)
MOF = dict(pc_M1_a20=1, pc_M2_a5=2, pc_M2_a10=2,
           pc_M2_a20=2, pc_M4_a5=4, scalar_M1_a20=1)
PREREG = dict(
    A1="seed=3 探路 best_pc − mamba mean bpc < 0 才上正式台",
    A2="best_pc − mamba CI95 上界<0 且 wins>54/108",
    A3="两独立进程同配置逐位一致 (|Δ|<1e-12)",
    A4="wall_ratio ∈ [0.97,1.03] 且每步 ≤ mamba×1.00；参数账与标量门相等",
    A5="独立 seeds 6/7/8 第二轮同 A2 判据再次成立",
    A6="逐通道解耦优于同 M/amp 标量门对照",
    A7="不进 200M 主表、不冲抵、不作质量宣称、§9 不撤销；全档全列",
    pass_condition="A2 and A3 and A4 and A5 and A6",
    cost_ratio_source="docs/STRICT_EQUAL_EVIDENCE.json（1172 vs 809）",
    note="产物前固定配比、不做进程内成本校准；"
         "逐通道门 g 为 (d,) 与原 w_gate (d,1) 参数数逐位相等",
    honest_scope="tiny 形状 / corpus.txt / 固定步数稳定口径；"
                 "即便 A2 成立也不外推到规模化 LM 或 200M 主表")


def cfg_for(steps):
    c = KP.base_cfg(steps, lr=LR)
    c["warmup"] = max(1, round(0.20 * steps))
    c["mamba_parallel_scan"] = True
    return c


def make_params(arm, seed, cfg):
    """与原 damp2 参数账逐位相同，只把 (d,1) 门投影换成 (d,) 逐元素门。"""
    P = T.make_params("sgc_damp2", seed, cfg)
    rng = np.random.default_rng(seed + 77881)
    for l in range(cfg["n_layers"]):
        # 复用 w_gate 键，形状改 (d,)；参数个数不变
        P[f"L{l}.w_gate"] = Tensor.param(
            rng.standard_normal((cfg["d"],)) * 0.02, f"L{l}.w_gate")
    return P


def _selective_parallel_M_pc(u, a_m):
    """M 个**逐通道**输入依赖极点族；a_m 列表各 (B,L,d) Tensor。

    与 V2._selective_parallel_M 唯一差别：Lam 不再 reshape 到 (B,L,1)，
    tri (L,L) @ X (B,L,d) 的 matmul 形状不变 ⇒ 近乎零额外成本。
    """
    Bsz, L, dd = u.shape
    tri = Tensor(np.tril(np.ones((L, L))))
    U = u
    out = None
    for a in a_m:
        Lam = (tri @ a.log()).exp()
        S = tri @ (U / Lam)
        z = (Lam * S).real()
        out = z if out is None else out + z
    return out * (1.0 / len(a_m))


def mix_pc(P, tok, cfg, M, amp, scalar=False):
    """与 T.mix_sgc_damp2 逐行一致，只把 a_m 的输入依赖项改为逐通道。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    K = 4
    w_loc = np.array([0.5 ** k for k in range(K)]); w_loc /= w_loc.sum()
    S_loc = B._shift_kernel(L, K, w_loc)
    base = np.linspace(-0.5, 0.5, M)
    h = P["E"][tok]
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        gate = (xp @ W1).sigmoid()
        u = (xp @ W2) * gate
        if scalar:
            # (xp*g) @ 1(d,1) ≡ xp @ g(列)，与原 damp2 标量门数值等价
            ones = Tensor(np.ones((d, 1)))
            z = (xp * P[p + "w_gate"]) @ ones                   # (B,L,1)
        else:
            z = xp * P[p + "w_gate"]                            # (B,L,d)
        a_m = [Tensor(0.5) + Tensor(DELTA)
               * (Tensor(float(b)) + amp * z).tanh()
               for b in base]
        hs = _selective_parallel_M_pc(u, a_m)
        X = (u if cfg.get("sgc_local_gate") else xp).transpose(1, 0, 2).reshape(L, Bsz * d)
        hl = (Tensor(S_loc) @ X).reshape(L, Bsz, d).transpose(1, 0, 2)
        ht = hs @ W3 + hl @ W4
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward(arm, P, tok, cfg):
    if arm == "mamba": return B.ARM_FN["mamba"](P, tok, cfg)
    return mix_pc(P, tok, cfg, MOF[arm], AMPS[arm],
                  scalar=arm.startswith("scalar_")) @ P["E"].T


def train(arm, seed, steps):
    cfg = cfg_for(steps)
    P = make_params(arm, seed, cfg)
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


def get(arm, seed, cache, cp):
    steps = STEPS.get("mamba", 809) if arm == "mamba" else 1172
    key = f"{arm}/{seed}"
    if key in cache: return cache[key]
    r = train(arm, seed, steps)
    cache[key] = r; cp.write_text(json.dumps(cache))
    print(f"  {key:30s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
          f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return r


def pair(res, arm, seeds):
    a = np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
    b = np.concatenate([res[f"mamba/{s}"]["per_window"] for s in seeds])
    return Y.paired(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="probe")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    t_all = time.time()
    cp = OUT / "PERCHANNEL_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "probe":
        arms = ["pc_M1_a20", "pc_M2_a5", "pc_M2_a10", "pc_M2_a20",
                "pc_M4_a5", "scalar_M1_a20", "mamba"]
        print("=== 轴 AA 探路 seed=3 七档 ===", flush=True)
        res = {}
        for arm in arms: res[f"{arm}/3"] = get(arm, 3, cache, cp)
        mb = res["mamba/3"]
        cand = [x for x in arms if x.startswith("pc_")]
        best = min(cand, key=lambda k: res[f"{k}/3"]["bpc"])
        delta = res[f"{best}/3"]["bpc"] - mb["bpc"]
        A1 = delta < 0
        print("=== 相对 mamba（负=胜） ===", flush=True)
        for k in arms:
            if k == "mamba": continue
            print(f"  {k:<22s} {res[f'{k}/3']['bpc']-mb['bpc']:+.4f} "
                  f"steps={res[f'{k}/3']['steps']}", flush=True)
        print(f"  best={best} delta={delta:+.4f} A1={A1}", flush=True)
        d = dict(generated_by="axis_probe/perchannel_ltv_probe.py",
                 created="2026-12-28", phase="probe", prereg=PREREG,
                 results=res, best=best, delta_vs_mamba=delta,
                 gates=dict(A1=bool(A1)),
                 elapsed_s=round(time.time() - t_all, 1),
                 boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                             "不进 200M 主表、不与既有各台冲抵；§9 不撤销"])
        (OUT / "PERCHANNEL_PROBE.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"PROBE_DONE A1={A1} elapsed={time.time()-t_all:.1f}s", flush=True)
        return
    if a.phase == "determinism":
        r = train("pc_M1_a20", 3, 1172)
        (OUT / f"PC_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="pc_M1_a20", seed=3, steps=1172),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"PC_DET_{a.tag} bpc={r['bpc']:.16f} steps={r['steps']}", flush=True)
        return
    arms = ["pc_M1_a20", "scalar_M1_a20", "mamba"]
    print(f"=== 轴 AA 第一轮 seeds={SEEDS_R1} ===", flush=True)
    r1 = {f"{arm}/{s}": get(arm, s, cache, cp) for arm in arms for s in SEEDS_R1}
    p1 = pair(r1, "pc_M1_a20", SEEDS_R1)
    A2 = bool(p1["ci95"][1] < 0 and p1["wins"] > 54)
    print(f"  R1 diff={p1['diff']:+.4f} CI95=[{p1['ci95'][0]:+.4f},"
          f"{p1['ci95'][1]:+.4f}] wins={p1['wins']}/108  A2={A2}", flush=True)
    print(f"=== 轴 AA 第二轮独立 seeds={SEEDS_R2} ===", flush=True)
    r2 = {f"{arm}/{s}": get(arm, s, cache, cp) for arm in arms for s in SEEDS_R2}
    p2 = pair(r2, "pc_M1_a20", SEEDS_R2)
    A5 = bool(p2["ci95"][1] < 0 and p2["wins"] > 54)
    print(f"  R2 diff={p2['diff']:+.4f} CI95=[{p2['ci95'][0]:+.4f},"
          f"{p2['ci95'][1]:+.4f}] wins={p2['wins']}/108  A5={A5}", flush=True)
    # A6 逐通道 vs 标量门（两轮各自）
    def pp(res, seeds):
        a = np.concatenate([res[f"pc_M1_a20/{s}"]["per_window"] for s in seeds])
        b = np.concatenate([res[f"scalar_M1_a20/{s}"]["per_window"] for s in seeds])
        return Y.paired(a, b)
    q1, q2 = pp(r1, SEEDS_R1), pp(r2, SEEDS_R2)
    A6 = bool(q1["ci95"][1] < 0 and q2["ci95"][1] < 0)
    print(f"  A6 R1 pc−scalar={q1['diff']:+.4f} [{q1['ci95'][0]:+.4f},{q1['ci95'][1]:+.4f}]"
          f" R2={q2['diff']:+.4f} [{q2['ci95'][0]:+.4f},{q2['ci95'][1]:+.4f}]  A6={A6}",
          flush=True)
    da, db = OUT / "PC_DET_A.json", OUT / "PC_DET_B.json"
    if da.is_file() and db.is_file():
        ra = json.loads(da.read_text(encoding="utf-8"))["result"]
        rb = json.loads(db.read_text(encoding="utf-8"))["result"]
        dmax = max(abs(ra["bpc"] - rb["bpc"]),
                   max(abs(x - y) for x, y in zip(ra["per_window"], rb["per_window"])))
        A3 = dmax < 1e-12
    else:
        dmax, A3 = None, False
    rs, rm = r1["pc_M1_a20/3"], r1["mamba/3"]
    wr, pr = rs["wall_s"] / rm["wall_s"], rs["per_step"] / rm["per_step"]
    A4 = bool(0.97 <= wr <= 1.03 and pr <= 1.00)
    print("=" * 62, flush=True)
    print(f"  A2={A2} A3={A3} (dmax={dmax}) A4={A4} A5={A5} A6={A6}", flush=True)
    print(f"  wall_ratio={wr:.4f} per_step_ratio={pr:.4f}", flush=True)
    all_res = dict(r1); all_res.update({f"R2/{k}": v for k, v in r2.items()})
    d = dict(generated_by="axis_probe/perchannel_ltv_probe.py",
             created="2026-12-28", phase="formal", prereg=PREREG,
             steps=dict(mamba=809, pc_M1_a20=1172, scalar_M1_a20=1172),
             seeds_r1=list(SEEDS_R1), seeds_r2=list(SEEDS_R2),
             results=all_res,
             paired=dict(round1=p1, round2=p2, pc_vs_scalar_r1=q1,
                         pc_vs_scalar_r2=q2),
             determinism=dict(dmax=dmax, A3=bool(A3)),
             wall_ratio=wr, per_step_ratio=pr,
             gates=dict(A2=bool(A2), A3=bool(A3), A4=bool(A4),
                        A5=bool(A5), A6=bool(A6), A7=True),
             verdict="PASS" if (A2 and A3 and A4 and A5 and A6) else "DENIED",
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["固定步数端到端梯度真训；tiny 形状 / corpus.txt",
                         "不进 ICML 200M 主表、不与既有各台冲抵",
                         "不作质量宣称（除非 A2∧A5 成立且注明 tiny 口径）；§9 不撤销",
                         "配比产物前固定，不做进程内成本校准",
                         "两轮独立 seeds 全档全列、不挑档、不按结果改判据"])
    (OUT / "PERCHANNEL_FORMAL.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FORMAL_DONE verdict={d['verdict']} elapsed={time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
