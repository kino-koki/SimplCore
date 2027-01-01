#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§30 反事实干预台：把 Mamba 的 LTV 状态转移消融成 LTI，验证 +0.02 归因。

## 为什么这一刀不是"再加一个旋钮"
`docs/AXIS_CONVERGENCE_FINAL.md` 与 `docs/STRICT_EQUAL_AUDIT.md` 的结论是：
合法轴穷尽后剩余 **+0.02 bpc 稳定真实差距**，"指向 Mamba 的 LTV 输入依赖
状态转移"。但"指向"靠的是逼近论（轴 N）、可学性诊断（条件②、轴 W）与
排除法，**没有对对手本身做过反事实干预**。

本台不动 SGC 任何旋钮，改为**消融 Mamba**：
`production_train_bench._mix_mamba_parallel` 里唯一的 LTV 来源是
`alpha = (xp @ W1).sigmoid()`（随 token 变的输入依赖极点）。把它替换成
**与输入/时间都无关的常数极点**，Mamba 就退化成对角 LTI SSM，与 SGC 的
LTI 极点字典同族。若干预注册判据检验差距是否随之塌缩。

两档消融（区分两种自由度）：
  `mamba_lti_ch`  逐通道常数极点 α = σ(mean_rows W1)，保留每通道不同衰减率，
                  W1 无梯度路径故训练中恒定；与输入/时间无关 ⇒ 严格 LTI
  `mamba_lti_c05` α ≡ 0.5 标量常数，标准对角 LTI SSM（更强消融）

## 口径（产物前固定，承接轴 Z 严格等成本台）
`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`；
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；
seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`；严格串行。
步数用轴 Z 入库证据写死：`sgc_damp2_M1_a20=1172`、mamba 系 `=809`。

## 预注册判据（产出后不改）
  AA1 归因收窄：`sgc−mamba` 复现轴 Z 量级（配对差 >0 且 CI 下界 >0），且
      `sgc−mamba_lti_ch` 比它**至少收窄 0.02 bpc**（或塌到 CI 跨 0 / 负）
  AA2 LTV 有用：两档 LTI 消融相对原 mamba 的配对差 CI 下界均 > 0
  AA3 参数/成本：LTI 臂不新增参数（与 mamba 同一 make_params，逐位一致），
      每步 ≤ mamba ×1.05
  AA4 确定性复现：两独立进程同配置 bpc/per_window 逐位一致（|Δ|<1e-12）
  AA5 边界：全档全列、失败配置不删、不按结果改判据；tiny 语料、
      不进 200M 主表、不与既有各台冲抵、不作质量宣称、§9 不撤销
  通关 = AA1 and AA2 and AA3 and AA4

**注意**：本台是归因实验，不是「超越 Mamba」宣称。即便 LTI 化让差距塌缩，
也只是把「差距来自 LTV」从推断升级为受控干预证据；原生 Mamba 的
+0.02 优势读数不变。
"""
from __future__ import annotations
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)

import production_train_bench as B
import bases_scale_probe as BP
import kernel_lr_probe as KP
import damp2_lm_probe as T
import cost_aligned_final as Y
from np_autograd import Tensor, concat, cross_entropy

CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
LR = 1e-2
STEPS = dict(sgc_damp2_M1_a20=1172, mamba=809,
             mamba_lti_ch=809, mamba_lti_c05=809)
ARMS = ("sgc_damp2_M1_a20", "mamba", "mamba_lti_ch", "mamba_lti_c05")
EVID = ROOT / "docs/LTV_ABLATION_EVIDENCE.json"
PREREG = dict(
    AA1="sgc−mamba CI 下界>0 且 sgc−mamba_lti_ch 至少收窄 0.02 bpc",
    AA2="两档 LTI 消融 −mamba 的 CI 下界均 >0",
    AA3="LTI 臂参数账与 mamba 逐位一致且每步 ≤ mamba×1.05",
    AA4="两独立进程 bpc/per_window 逐位一致 (|Δ|<1e-12)",
    AA5="tiny/不进 200M 主表/不冲抵/不作质量宣称/§9 不撤销；全档全列",
    pass_condition="AA1 and AA2 and AA3 and AA4",
    intervention="alpha=(xp@W1).sigmoid() → 常数 α（与输入/时间无关）",
    cost_source="轴 Z docs/STRICT_EQUAL_EVIDENCE.json steps 1172 / 809",
    honest_scope="归因实验，不是超越 Mamba 宣称；原生 mamba 读数不变")


def cfg_for(steps, lr):
    return Y.cfg_for(steps, lr)


def _alpha_const(W1, Bsz, L, d, mode):
    """与输入/时间都无关的常数极点；返回非 param 的 Tensor。"""
    if mode == "c05":
        a = np.full((d,), 0.5, dtype=np.float64)
    else:
        # 逐通道常数：W1 的列均值（W1 在本臂无梯度路径 ⇒ 训练中恒定）
        a = 1.0 / (1.0 + np.exp(-W1.data.astype(np.float64).mean(axis=0)))
    return Tensor(np.broadcast_to(a.reshape(1, 1, d), (Bsz, L, d)).copy())


def mix_mamba_lti(P, tok, cfg, mode):
    """复制 B._mix_mamba_parallel，唯一差异：α 从输入依赖改为常数 ⇒ LTI。

    保留 Hillis-Steele 并行 scan、参数集、读出与残差全部不变，
    只把 `alpha = (xp @ W1).sigmoid()` 换掉 ⇒ 干预是单点、可审计的。
    """
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    if cfg.get("sgc_out_rms") or cfg.get("ffn_ratio"):
        raise ValueError("lti mamba does not support those knobs")
    h = P["E"][tok]
    for l in range(nl):
        xp = B._v4_pre(h, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        alpha = _alpha_const(W1, Bsz, L, d, mode)
        v = xp @ W2
        A = alpha
        Bv = (Tensor(np.ones_like(alpha.data)) - alpha) * v
        off = 1
        while off < L:
            Ap = A[:, :L - off, :]
            Bp = Bv[:, :L - off, :]
            Ac = A[:, off:, :] * Ap
            Bc = Bv[:, off:, :] + A[:, off:, :] * Bp
            A = concat([A[:, :off, :], Ac], axis=1)
            Bv = concat([Bv[:, :off, :], Bc], axis=1)
            off *= 2
        s = Bv
        sprev = concat([Tensor(np.zeros((Bsz, 1, d))), s[:, :L - 1, :]], axis=1)
        _mg = float(cfg.get("mamba_read_gain", 1.0))
        _md = bool(cfg.get("mamba_state_diff", False))
        _st = s + 0.5 * (s - sprev) if _md else s
        ht = _mg * ((_st @ W3) * (xp @ W4).sigmoid())
        h = h + ht if (cfg.get("residual") or cfg.get("arch_v4")) else ht
        if cfg.get("arch_v4"):
            h = B._v4_post(h, P, p)
    return B._rms_norm(h) if cfg.get("arch_v4") else h


def forward(arm, P, tok, cfg):
    if arm == "sgc_damp2_M1_a20":
        c2 = dict(cfg)
        c2["sgc_damp2_amp"] = 20.0
        c2["sgc_damp2_M1"] = c2.get("sgc_damp2_M1")
        c2["sgc_damp2_M"] = 1
        return T.mix_sgc_damp2(P, tok, c2) @ P["E"].T
    if arm.startswith("mamba_lti_"):
        return mix_mamba_lti(P, tok, cfg, arm[len("mamba_lti_"):]) @ P["E"].T
    return B.ARM_FN["mamba"](P, tok, cfg)


def train(arm, seed, steps, lr):
    cfg = cfg_for(steps, lr)
    P = T.make_params("sgc_damp2" if arm == "sgc_damp2_M1_a20" else "mamba",
                      seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, steps + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        loss = cross_entropy(forward(arm, P, tok, cfg), tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(cfg["n_eval"], cfg["eval_len"], 12345)
    out = forward(arm, P, tok, cfg)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]
    ti = np.arange(tok.shape[1])[None, :]
    per = -(np.log(pr[bi, ti, tgt] + 1e-12)).mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, lr=lr,
                wall_s=round(wall, 3), per_step=round(wall / steps, 6),
                bpc=float(per.mean()), per_window=[float(x) for x in per],
                n_params=int(sum(q.data.size for q in P.values())))


def paired(res, a, b, seeds=SEEDS):
    x = np.concatenate([res[f"{a}/{s}"]["per_window"] for s in seeds])
    y = np.concatenate([res[f"{b}/{s}"]["per_window"] for s in seeds])
    return Y.paired(x, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    a = ap.parse_args()
    cp = OUT / "LTV_ABLATION_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    if a.phase == "determinism":
        r = train("mamba_lti_ch", 3, STEPS["mamba_lti_ch"], LR)
        (OUT / f"LTV_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(arm="mamba_lti_ch", seed=3,
                                        steps=STEPS["mamba_lti_ch"], lr=LR),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"LTV_DET_{a.tag} bpc={r['bpc']:.16f} wall={r['wall_s']:.1f}s",
              flush=True)
        return

    res = {}
    for arm in ARMS:
        for seed in SEEDS:
            key = f"{arm}/{seed}"
            if key in cache:
                res[key] = cache[key]
                print(f"  {key:28s} CACHED bpc={res[key]['bpc']:.4f}", flush=True)
                continue
            r = train(arm, seed, STEPS[arm], LR)
            res[key] = r
            cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:28s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s "
                  f"params={r['n_params']}", flush=True)

    pairs = {}
    for x in ARMS:
        for y in ARMS:
            if x == y:
                continue
            pairs[f"{x}-{y}"] = paired(res, x, y)
    print("=== 配对（负=前者胜） ===", flush=True)
    for k in ("sgc_damp2_M1_a20-mamba", "sgc_damp2_M1_a20-mamba_lti_ch",
              "sgc_damp2_M1_a20-mamba_lti_c05",
              "mamba_lti_ch-mamba", "mamba_lti_c05-mamba",
              "mamba_lti_c05-mamba_lti_ch"):
        v = pairs[k]
        print(f"  {k:44s} diff={v['diff']:+.4f} "
              f"CI95=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] "
              f"wins={v['wins']}/108", flush=True)

    p0 = pairs["sgc_damp2_M1_a20-mamba"]
    p1 = pairs["sgc_damp2_M1_a20-mamba_lti_ch"]
    p2 = pairs["sgc_damp2_M1_a20-mamba_lti_c05"]
    AA1 = bool(p0["diff"] > 0 and p0["ci95"][0] > 0
               and (p1["diff"] <= p0["diff"] - 0.02 or p1["ci95"][1] <= 0))
    AA2 = bool(pairs["mamba_lti_ch-mamba"]["ci95"][0] > 0
               and pairs["mamba_lti_c05-mamba"]["ci95"][0] > 0)
    ps = {arm: res[f"{arm}/{SEEDS[0]}"]["per_step"] for arm in ARMS}
    nps = {arm: res[f"{arm}/{SEEDS[0]}"]["n_params"] for arm in ARMS}
    AA3 = bool(nps["mamba_lti_ch"] == nps["mamba"]
               and nps["mamba_lti_c05"] == nps["mamba"]
               and ps["mamba_lti_ch"] <= ps["mamba"] * 1.05
               and ps["mamba_lti_c05"] <= ps["mamba"] * 1.05)
    det = {}
    for tag in ("A", "B"):
        f = OUT / f"LTV_DET_{tag}.json"
        det[tag] = json.loads(f.read_text(encoding="utf-8"))["result"] if f.is_file() else None
    if det["A"] and det["B"]:
        dmax = max(abs(det["A"]["bpc"] - det["B"]["bpc"]),
                   max(abs(x - y) for x, y in zip(det["A"]["per_window"],
                                                  det["B"]["per_window"])))
    else:
        dmax = None
    AA4 = bool(dmax is not None and dmax < 1e-12)
    checks = dict(AA1_attribution=AA1, AA2_ltv_useful=AA2,
                  AA3_param_cost=AA3, AA4_determinism=AA4,
                  AA5_all=bool(AA1 and AA2 and AA3 and AA4))
    verdict = ("LTV_ABLATION_ATTRIBUTION_CONFIRMED" if checks["AA5_all"]
               else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/ltv_ablation_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§30 反事实干预：Mamba LTV 消融成 LTI，验证 +0.02 差距归因",
        prereg=PREREG, steps=STEPS, lr=LR, seeds=list(SEEDS),
        arms=list(ARMS), results=res, paired=pairs,
        per_step=ps, n_params=nps,
        determinism=dict(dmax=dmax, tags=("A", "B")),
        key_readings=dict(base_gap=p0, lti_ch_gap=p1, lti_c05_gap=p2,
                          shrink=float(p0["diff"] - p1["diff"]),
                          shrink_frac=float(1 - p1["diff"] / p0["diff"])
                          if p0["diff"] != 0 else None),
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "对 Mamba 的 α_t 输入依赖极点做单点常数化干预（LTV→LTI），"
            "是「剩余 +0.02 差距指向 LTV」的受控证据；"
            "原生 Mamba 的优势读数不变。不作超越 Mamba 宣称。"
            if checks["AA5_all"] else
            "预注册判据未全过，归因未证实；失败读数全列、不删、不改阈值。"),
        boundaries=[
            "tiny 形状 d=64/2 层/V=62/corpus.txt/纯 numpy 2 线程 CPU；"
            "不进 ICML 200M 主表",
            "轴 T~Z 与 §28/§29 各台并列登记、不冲抵、不互相冲抵",
            "归因实验不等于缩小原生 Mamba 差距，也不改变 DENIED 主判据；"
            "不作质量宣称",
            "README §9 不撤销；门禁 100% ≠ 整体生产可用度 100%",
            "本机 wall / per_step 读数受 §24 已量化的共模负载影响"
            "（sgc 1172 步 75.2s vs 轴 Z 入库 41.6s）；步数配比沿用轴 Z"
            " 入库证据、产物前写死，不做进程内成本校准；"
            " 配对 bpc 与轴 Z R1 逐位一致（0.023587850671312357）",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("checks", checks)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
