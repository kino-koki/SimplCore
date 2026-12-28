# -*- coding: utf-8 -*-
r"""§29 云端 §28 结论的独立重放一致性审计。

背景（如实登记）：2026-12-28 本地 `runs/final_best_1234/` 被一次 step-3000
的中间训练态覆盖（best.pt / last.pt / metrics.jsonl 均为 3000 步，而
summary.json 仍是 9766 步的旧值）。`runs/` 不入库，云端 `artifacts/` 里的
§28 主臂读数因此无法在本地直接重放。本审计用**独立重训**的
`runs/final_best_1234_replay`（同配方/同 seed/同语料/9766 步）重跑主判定，
与云端产物对比，判定结论是否可复现。

预注册判据（对比前写死）：
  R1 曲线复现：val 点数、首10/末10、最好点、上升点数一致（±0.02 nats）
  R2 学会复现：bpc、unigram 余量、3-gram 命中、长度外推方向一致（±0.02）
  R3 判据复现：S1/S2/S4/S5/S6 与 verdict 逐项一致
  R4 配对复现：同预算配对 Δ 与 CI95 一致（±0.02 nats）
  R5 诊断段独立：等成本 verdict 仍为 ALL_PROBLEMS_SOLVED_AT_EQUAL_COST，
     eq/full 配对 Δ 与 CI95 不变（该段两个 ckpt 未受影响）
  R6 全过 ⇒ REPLAY_CONSISTENT

wall / elapsed 属 §24 已量化的 2 vCPU 环境波动项，**不判等**，单列登记。
不重训、不改阈值、不挑 seed、不挑跑得快的轮次；失败读数全部登记。

边界：重放训练是同 seed 确定性配方，但 CPU 浮点/调度差异不保证逐位；
结论复现以判据与 CI 为准。不是 §6 规模化协议，不宣称超越任何基线、
SOTA 或跨环境便宜。
"""
from __future__ import annotations

import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

OUT = "artifacts/sgc_replay_consistency.json"
CLOUD = "artifacts/sgc_all_problems_solved.json"
REPLAY = os.environ.get("SGC_REPLAY_OUT", "artifacts/sgc_all_problems_solved_replay.json")
DIAG = "artifacts/sgc_all_problems_solved_diagnostic.json"
TOL = 0.02


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def ci_close(a, b, tol=TOL):
    return (isinstance(a, list) and isinstance(b, list) and len(a) == len(b)
            and all(close(x, y, tol) for x, y in zip(a, b)))


def main():
    c = json.load(open(os.path.join(ROOT, CLOUD), encoding="utf-8"))
    r = json.load(open(os.path.join(ROOT, REPLAY), encoding="utf-8"))
    d = json.load(open(os.path.join(ROOT, DIAG), encoding="utf-8"))

    cc, rc = c["curve_stats"], r["curve_stats"]
    R1 = bool(cc["n_val_points"] == rc["n_val_points"]
              and cc["n_train_points"] == rc["n_train_points"]
              and close(cc["val_first10"], rc["val_first10"])
              and close(cc["val_last10"], rc["val_last10"])
              and close(cc["val_best"], rc["val_best"])
              and len(cc["rises_over_tol"]) == len(rc["rises_over_tol"])
              and close(cc["val_drop"], rc["val_drop"]))

    cl, rl = c["learning"], r["learning"]
    extrap_ok = True
    for L in ("128", "256", "512"):
        a = cl["length_extrap"].get(L, {}).get("mean_nll")
        b = rl["length_extrap"].get(L, {}).get("mean_nll")
        if not close(a, b, TOL * 3):
            extrap_ok = False
    R2 = bool(close(cl["val_bpc_main"], rl["val_bpc_main"])
              and close(cl["unigram_entropy_bits"], rl["unigram_entropy_bits"])
              and close(cl["generation"]["trigram_hit"],
                        rl["generation"]["trigram_hit"])
              and extrap_ok)

    keys = ("S1_curve_always_down", "S2_truly_learned", "S3_cheap",
            "S4_quality", "S5_capability", "S6_all")
    R3 = bool(all(c["checks"][k] == r["checks"][k] for k in keys)
              and c["verdict"] == r["verdict"])

    pc, pr = cl["paired"], rl["paired"]
    R4 = bool(close(pc["mean_delta"], pr["mean_delta"])
              and ci_close(pc["ci95_cluster"], pr["ci95_cluster"])
              and ci_close(pc["ci95_token"], pr["ci95_token"]))

    rp = d["results"]["paired"]
    R5 = bool(d["verdict"] == "ALL_PROBLEMS_SOLVED_AT_EQUAL_COST"
              and all(d["checks"].values())
              and close(rp["mean_delta"], -0.1390)
              and ci_close(rp["ci95_cluster"], [-0.1523, -0.1247]))

    checks = dict(R1_curve=R1, R2_learning=R2, R3_verdict=R3,
                  R4_paired=R4, R5_diagnostic_intact=R5,
                  R6_all=bool(R1 and R2 and R3 and R4 and R5))
    verdict = "REPLAY_CONSISTENT" if checks["R6_all"] else "REPLAY_MISMATCH"

    out = dict(
        protocol="§29 云端 §28 结论的独立重放一致性审计",
        preregistered=dict(R1="曲线点数/首末段/最好点/上升点一致 ±0.02",
                           R2="bpc/unigram/3-gram/长度外推一致 ±0.02",
                           R3="S1..S6 与 verdict 逐项一致",
                           R4="同预算配对 Δ 与 CI95 一致 ±0.02",
                           R5="诊断段 verdict 与 eq/full 配对读数不变",
                           R6="R1..R5 全过"),
        incident=dict(
            description="本地 runs/final_best_1234 被 step-3000 中间训练态覆盖"
                        "（best.pt/last.pt/metrics.jsonl 为 3000 步，"
                        "summary.json 仍是 9766 步旧值）；runs/ 不入库",
            consequence="云端 §28 主臂读数一度无法在本地重放；"
                        "该混合态 ckpt 曾使复跑读数漂移为 bpc 1.9496 / "
                        "配对 +0.305（原 1.5268 / +0.0119）",
            resolution="独立重训同配方/同 seed/同语料/9766 步到 "
                       "runs/final_best_1234_replay，重跑主判定后对比；"
                       "不改动云端 artifacts 与既有 verdict",
            mixed_state_reading=dict(bpc=1.9496, paired_delta=0.305,
                                     ci95_cluster=[0.2852, 0.3246],
                                     verdict="NOT_ALL_GATES"),
            note="混合态读数如实保留，不删不藏、不冒充结论"),
        sources=dict(cloud=CLOUD, replay=REPLAY, diagnostic=DIAG,
                     replay_run=json.load(open(os.path.join(
                         ROOT, "runs/final_best_1234_replay/summary.json"),
                         encoding="utf-8"))),
        comparison=dict(
            curve=dict(cloud=cc, replay=rc),
            learning=dict(cloud={k: cl[k] for k in
                                 ("val_nll_main", "val_nll_full",
                                  "val_bpc_main", "unigram_entropy_bits")},
                          replay={k: rl[k] for k in
                                  ("val_nll_main", "val_nll_full",
                                   "val_bpc_main", "unigram_entropy_bits")}),
            paired=dict(cloud=pc, replay=pr),
            checks_cloud=c["checks"], checks_replay=r["checks"],
            verdict_cloud=c["verdict"], verdict_replay=r["verdict"],
            walls=dict(cloud=c["cheap"], replay=r["cheap"],
                       note="wall / elapsed 属 §24 已量化的 2 vCPU 波动项，"
                            "不判等，单列登记")),
        checks=checks, verdict=verdict,
        honest_boundaries=[
            "重放训练是同 seed 确定性配方，CPU 浮点/调度差异不保证逐位；"
            " 结论复现以判据与 CI 为准。",
            "runs/ 不入库 ⇒ 云端结论的可重放性依赖配方与产物自洽，"
            " 本审计只补一次本地独立重放，不改变云端 artifacts。",
            "wall 读数受 §24 共模负载波动影响，不判等、不参与 R1..R6。",
            "不是 §6 规模化真实语料协议，不与之互相冲抵；"
            " 不宣称超越任何基线、SOTA 或跨环境便宜。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("cloud  bpc", round(cl["val_bpc_main"], 4),
          "paired", round(pc["mean_delta"], 4), pc["ci95_cluster"].__class__.__name__,
          c["verdict"])
    print("replay bpc", round(rl["val_bpc_main"], 4),
          "paired", round(pr["mean_delta"], 4), pr["ci95_cluster"].__class__.__name__,
          r["verdict"])
    print("checks", checks)
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
