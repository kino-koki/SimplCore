#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 M：最优**全臂同构**标定下的正式 3 seeds 同算力仲裁（判据产物前固定）。

动机（不是搜旋钮，是把已发现的全台收益纳入正式判据口径）：
  轴 K 在 12 档全臂同构 (lr,warm_frac) 网格上发现 `lr=1e-2 / warm=0.20`
  使 sgc_M2 与 mamba **各降约 0.17 bpc**（全台共同收益），单 seed=3 的
  `sgc_M2 − mamba` 点估计 +0.0908（网格最佳档 +0.0850）。
  但 `BASES_DOWN_FORMAL.json` 的 3 seeds 正式台是在旧标定 `lr=3e-3` 下跑的，
  得到 +0.1152。⇒ 必须用**独立 seeds + 108 配对窗**复核更优标定下的结论，
  否则不能判定剩余差距的真实下界。

预注册判据（本文件写死，产出后不改；与 `bases_down_formal.py` 同口径）：
  M1  best_small − mamba:       CI95 上界 < 0 且 wins > 54/108
  M2  best_small − transformer: CI95 上界 < 0 且 wins > 54/108
  M3  显著收窄: best_small−mamba 的 CI95 上界 < +0.3681（融合轴正式台 CI 下界）
  通关 = M1 ∧ M2 ∧ M3

区制（产物前固定）：
  预算 26.76s；步数 = `BASES_DOWN_PERSTEP.json` 串行标定（lr 不改每步成本）
  lr=1e-2, warm_frac=0.20 对**所有臂同构施加**（轴 K 的最优档，避免 B4 挑 winner）
  臂 = sgc_M1/M2/M4/M8 + mamba(parallel_scan) + transformer
  seeds = 3/4/5（独立）；n_eval=36 ⇒ 108 配对窗；bootstrap_ci 同仓库
  两表全列：equal_budget 主判据表 + equal_steps 200 步同步数表（不冲抵）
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
from np_autograd import cross_entropy

OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS = BP.CORPUS
SEEDS = (3, 4, 5)
N_EVAL = 36
LR = 1e-2
WARM_FRAC = 0.20
PREREG = dict(M1="CI95_hi < 0 and wins > 54/108 (best_small − mamba)",
              M2="CI95_hi < 0 and wins > 54/108 (best_small − transformer)",
              M3="CI95_hi < +0.3681 (fusion formal CI95_lo)",
              pass_condition="M1 and M2 and M3",
              note="best_small = equal_budget 表 M<8 中 mean bpc 最小档；全档列出不挑档",
              symmetry="lr/warm_frac 对所有臂同构施加，不单独给 sgc 调参")

CAL = json.loads((ROOT / "docs/BASES_DOWN_PERSTEP.json").read_text())
BUDGET = CAL["budget_s"]
STEPS = CAL["steps"]
ARMS = ("sgc_M1", "sgc_M2", "sgc_M4", "sgc_M8", "mamba", "transformer")
SMALL = ("sgc_M1", "sgc_M2", "sgc_M4")
ES_STEPS = 200


def cfg_for(arm, steps):
    c = KP.base_cfg(steps, lr=LR)
    c["warmup"] = max(1, round(WARM_FRAC * steps))
    if arm == "mamba": c["mamba_parallel_scan"] = True
    return c


def forward(arm, P, tok, c):
    if arm.startswith("sgc_M"):
        return BP.arm_fn(P, tok, c, int(arm.split("M")[1]))
    return B.ARM_FN[arm](P, tok, c)


def train_and_windows(arm, seed, steps):
    c = cfg_for(arm, steps)
    P = B.make_params(62, c["d"], c["n_layers"], seed)
    opt = B.Adam(P, c["lr"], c["b1"], c["b2"], c["eps"], c["warmup"], c["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for step in range(1, steps + 1):
        for p in P.values(): p.zero_grad()
        tok, tgt = CORPUS.batch(rng, c["seq"], c["batch"])
        loss = cross_entropy(forward(arm, P, tok, c), tgt)
        loss.backward()
        opt.step(c["grad_clip"])
    wall = time.time() - t0
    tok, tgt = CORPUS.eval_windows(N_EVAL, c["eval_len"], 12345)
    out = forward(arm, P, tok, c)
    z = out.data - out.data.max(-1, keepdims=True)
    e = np.exp(z); p = e / e.sum(-1, keepdims=True)
    bi = np.arange(tok.shape[0])[:, None]; ti = np.arange(tok.shape[1])[None, :]
    nll = -(np.log(p[bi, ti, tgt] + 1e-12))
    per = nll.mean(axis=1) / math.log(2.0)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 2),
                per_step=round(wall / steps, 5),
                bpc=float(per.mean()), per_window=[float(x) for x in per])


def paired(a, b):
    d = np.array([x - y for x, y in zip(a, b)], dtype=np.float64)
    lo, hi = B.bootstrap_ci(d)
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=len(d))


def windows(runs, table, arm):
    return [x for s in SEEDS for x in runs[f"{table}/{arm}/{s}"]["per_window"]]


def main():
    t_all = time.time()
    cache_path = OUT / "BEST_CALIB_FORMAL_CACHE.json"
    runs = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    tables = {"equal_budget": {a: STEPS[a] for a in ARMS},
              "equal_steps": {a: ES_STEPS for a in ARMS}}
    for table, smap in tables.items():
        for arm in ARMS:
            for seed in SEEDS:
                k = f"{table}/{arm}/{seed}"
                if k in runs:
                    print(f"  {k:36s} CACHED bpc={runs[k]['bpc']:.4f}", flush=True)
                    continue
                r = train_and_windows(arm, seed, smap[arm])
                runs[k] = r
                cache_path.write_text(json.dumps(runs))
                print(f"  {k:36s} bpc={r['bpc']:.4f} wall={r['wall_s']:.2f}s "
                      f"per_step={r['per_step']:.5f}s", flush=True)

    pairs = {}
    for table in tables:
        pairs[table] = {}
        for arm in ARMS:
            for opp in ("mamba", "transformer"):
                if arm == opp: continue
                pairs[table][f"{arm}-minus-{opp}"] = paired(
                    windows(runs, table, arm), windows(runs, table, opp))
    means = {a: float(np.mean([runs[f"equal_budget/{a}/{s}"]["bpc"] for s in SEEDS]))
             for a in ARMS}
    best = min(SMALL, key=lambda a: means[a])
    p1 = pairs["equal_budget"][f"{best}-minus-mamba"]
    p2 = pairs["equal_budget"][f"{best}-minus-transformer"]
    M1 = p1["ci95"][1] < 0 and p1["wins"] > 54
    M2 = p2["ci95"][1] < 0 and p2["wins"] > 54
    M3 = p1["ci95"][1] < 0.3681
    verdict = "PASS" if (M1 and M2 and M3) else "DENIED"
    d = dict(generated_by="axis_probe/best_calib_formal.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, prereg=PREREG,
             gates=dict(M1=bool(M1), M2=bool(M2), M3=bool(M3)),
             budget_s=BUDGET, steps=STEPS, lr=LR, warm_frac=WARM_FRAC,
             seeds=list(SEEDS), n_eval=N_EVAL,
             best_small=best, mean_bpc=means,
             baseline_old_calib_formal=dict(mean_diff=0.11517612384357248,
                                            ci95=[0.09591390812483667, 0.1341603152980752],
                                            source="docs/BASES_DOWN_FORMAL.json"),
             baseline_fusion_formal=dict(mean_diff=0.4003158408066422,
                                         ci95=[0.3681, 0.4327]),
             paired=pairs, runs=runs,
             elapsed_s=round(time.time() - t_all, 1),
             boundaries=["lr/warm_frac 全臂同构施加（轴 K 最优档），不单独给 sgc 调参",
                         "步数沿用串行标定：lr 不改变每步成本；并行污染轮已作废",
                         "零新增参数/算子/架构改动；LTI / O(1) 状态 / 纯度不破",
                         "tiny 规模 / 纯 numpy 2 线程 CPU，不进 ICML 200M 主表",
                         "不与轴 H 旧标定正式台 / 融合轴 / TOTAL_FAIR / §1.1 冲抵；§9 不撤销"])
    (OUT / "BEST_CALIB_FORMAL.json").write_text(json.dumps(d, ensure_ascii=False, indent=2))
    print("=" * 60, flush=True)
    print(f"  best_small={best}  mean_bpc={means[best]:.4f}  mamba={means['mamba']:.4f}  "
          f"transformer={means['transformer']:.4f}", flush=True)
    for k in (f"{best}-minus-mamba", f"{best}-minus-transformer"):
        v = pairs["equal_budget"][k]
        print(f"  {k:32s} diff={v['mean_diff']:+.4f} CI=[{v['ci95'][0]:+.4f},"
              f"{v['ci95'][1]:+.4f}] wins={v['wins']}/108", flush=True)
    print(f"  VERDICT {verdict}  gates M1={bool(M1)} M2={bool(M2)} M3={bool(M3)} "
          f"elapsed={d['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
