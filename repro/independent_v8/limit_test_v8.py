# -*- coding: utf-8 -*-
"""
LIMIT TEST v8 —— 把 v7 的三个疑点测到极限后再判定
=================================================================================
v7 结果(已实跑): 修掉输出漂移+residual 后
   A2 从「从未严格优」翻转成 -0.83~-0.93 bpc 大幅严格优 ✓
   A3 达成不劣 ✓   但 A1 在 4000 步退到 +0.07~+0.09 ✗
   快筛(800步)标准配置 A1=-0.024 是赢的 -> 疑似【对手欠训假象】
   无课程 A2min=-1.39, 有课程 A2min=-0.14 -> 疑似【位置表未训练放大了优势】

本轮三个决定性测试(不挑步数、不挑 seed、不 p-hacking):
  [T1] 步数曲线: 单次训练到 6000 步, 在 {400,800,1200,1600,2400,3200,4000,6000}
       每个 checkpoint 同时评测 A1/A2/A3。3 seeds。判定「稳定达成」需连续≥3个
       checkpoint 且 3 seeds 一致三条全过 —— 瞬态不算。
  [T2] 课程对照: 两臂都按 L∈{48,96,192} 训练(attention 位置表真正在长 L 训过),
       4000 步 3 seeds, 看 A2 优势还剩多少 -> 诚实归因。
  [T3] attention 长 L 绝对 bpc 诊断: 确认优势是「SGC 稳」还是「对手崩」。

所有阈值与 v3/v4/v6/v7 完全一致(0.05 / -0.05 / 0.05), 不移动球门。
复现: python limit_test_v8.py -> limit_test_v8_results.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_os.chdir(_os.path.dirname(_os.path.abspath(__file__)) or ".")
import hashlib
import importlib.util
import json
import math
import platform
import time
import numpy as np

MASTER = 20261125
_s = importlib.util.spec_from_file_location("v7", "limit_optimize_v7.py")
V7 = importlib.util.module_from_spec(_s); _s.loader.exec_module(V7)
_fd = importlib.util.spec_from_file_location("fd", "final_decisive.py")
FD = importlib.util.module_from_spec(_fd); _fd.loader.exec_module(FD)

SGCArmV7 = V7.SGCArmV7
AttentionArmV7 = V7.AttentionArmV7
Adam = V7.Adam
sample_window = V7.sample_window
load_corpus = V7.load_corpus
eval_arm = V7.eval_arm
grad_check = V7.grad_check
param_count = V7.param_count
load_real_purity = V7.load_real_purity
local_ci_audit = FD.local_ci_audit
deterministic_feasibility = FD.deterministic_feasibility

STD = dict(name="std_a0.5_res1_rms1_M256_lr3e-3", alpha=0.5, residual=1, rms=1,
           M=256, lr=3e-3, curriculum=None)
CURR = dict(name="curr_L48_96_192", alpha=0.5, residual=1, rms=1,
            M=256, lr=3e-3, curriculum=(48, 96, 192))


def build(cfg, opt, sd):
    D, V, Vc = cfg["D"], cfg["V"], cfg["Vc"]
    a = SGCArmV7(D, V, Vc, seed=sd, Lmax=384, M=opt["M"], alpha=opt["alpha"],
                 residual=bool(opt["residual"]), rms=bool(opt["rms"]))
    b = AttentionArmV7(D, V, Vc, seed=sd, Lmax=384, rms=bool(opt["rms"]))
    return a, b


def train_to(arm, train, L, steps, seed, lr, curriculum, t_start_state=None):
    """从零(或接续)训练到 steps; 每个 checkpoint 由外部评测。"""
    rng = np.random.default_rng(seed)
    opt = Adam(arm.params(), lr=lr)
    Ls = curriculum or (L,)
    for s in range(steps):
        opt.lr = lr * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * s / steps)))
        Li = min(int(Ls[int(rng.integers(0, len(Ls)))]), len(train) - 2)
        x, y, dts = sample_window(train, Li, rng)
        _, loss, cache = arm.forward(x, dts, y)
        opt.step(arm.backward(cache))
    return loss


def measure(cfg, a, b, sd, n_eval, n_ood, ood_L):
    L = cfg["L"]
    v1, _ = eval_arm(a, cfg["test"], L, 7000 + sd, n_eval)
    v2, _ = eval_arm(b, cfg["test"], L, 7000 + sd, n_eval)
    a2 = {}
    for LL in ood_L:
        s1, _ = eval_arm(a, cfg["test"], LL, 7100 + sd, n_ood)
        s2, _ = eval_arm(b, cfg["test"], LL, 7100 + sd, n_ood)
        a2[f"L{LL}"] = dict(sgc=round(s1, 4), attn=round(s2, 4),
                            delta=round(s1 - s2, 4))
    t1, _ = eval_arm(a, cfg["test"], L, 7200 + sd, n_eval, "mixed")
    t2, _ = eval_arm(b, cfg["test"], L, 7200 + sd, n_eval, "mixed")
    return dict(A1=round(v1 - v2, 4), A1_abs=dict(sgc=round(v1, 4), attn=round(v2, 4)),
                A2=a2, A2min=round(min(v["delta"] for v in a2.values()), 4),
                A3=round(t1 - t2, 4), A3_abs=dict(sgc=round(t1, 4), attn=round(t2, 4)))


# =====================================================================
# T1 步数曲线(单次训练, 多 checkpoint, 3 seeds)
# =====================================================================
def steps_curve(cfg, opt, seeds=(11, 22, 33),
                checkpoints=(400, 800, 1200, 1600, 2400, 3200, 4000, 6000),
                n_eval=110, n_ood=70, ood_L=(96, 192, 384)):
    out = dict(opt=opt, checkpoints=list(checkpoints), per_seed={})
    for sd in seeds:
        a, b = build(cfg, opt, sd)
        # 梯度闸门(只验一次)
        rng = np.random.default_rng(9000 + sd)
        x, y, dts = sample_window(cfg["train"], cfg["L"], rng)
        e1, bad1 = grad_check(a, x, dts, y, rng)
        e2, bad2 = grad_check(b, x, dts, y, rng)
        # 重建(grad_check 已还原, 保险)
        a, b = build(cfg, opt, sd)
        oa = Adam(a.params(), lr=opt["lr"]); ob = Adam(b.params(), lr=opt["lr"])
        ra = np.random.default_rng(1000 + sd); rb = np.random.default_rng(1000 + sd)
        Ls = opt["curriculum"] or (cfg["L"],)
        total = max(checkpoints)
        rec = {}
        for s in range(1, total + 1):
            for arm, o, rng_ in ((a, oa, ra), (b, ob, rb)):
                o.lr = opt["lr"] * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (s - 1) / total)))
                Li = min(int(Ls[int(rng_.integers(0, len(Ls)))]), len(cfg["train"]) - 2)
                xx, yy, dd = sample_window(cfg["train"], Li, rng_)
                _, _, ca = arm.forward(xx, dd, yy)
                o.step(arm.backward(ca))
            if s in checkpoints:
                rec[f"step{s}"] = measure(cfg, a, b, sd, n_eval, n_ood, ood_L)
        out["per_seed"][f"seed{sd}"] = dict(
            gradcheck=dict(sgc=round(e1, 9), attn=round(e2, 9),
                           passed=bool(e1 < 5e-3 and e2 < 5e-3), bad=bad1[:2] + bad2[:2]),
            curve=rec)
        line = " ".join(f"{k[4:]}:{v['A1']:+.2f}/{v['A2min']:+.2f}/{v['A3']:+.2f}"
                        for k, v in rec.items())
        print(f"   [curve s{sd}] grad={out['per_seed'][f'seed{sd}']['gradcheck']['passed']}\n     {line}",
              flush=True)
    # 聚合: 每个 checkpoint 上 3 seeds 的均值
    agg = {}
    for k in [f"step{c}" for c in checkpoints]:
        rs = [out["per_seed"][f"seed{s}"]["curve"][k] for s in seeds]
        agg[k] = dict(
            A1=round(float(np.mean([r["A1"] for r in rs])), 4),
            A2min=round(float(np.mean([r["A2min"] for r in rs])), 4),
            A3=round(float(np.mean([r["A3"] for r in rs])), 4),
            A1_ok=bool(np.mean([r["A1"] for r in rs]) <= 0.05),
            A2_ok=bool(np.mean([r["A2min"] for r in rs]) < -0.05),
            A3_ok=bool(np.mean([r["A3"] for r in rs]) <= 0.05))
        agg[k]["all_3_axes"] = bool(agg[k]["A1_ok"] and agg[k]["A2_ok"] and agg[k]["A3_ok"])
    out["aggregate"] = agg
    # 稳定区间: 连续 >=3 个 checkpoint 三条全过
    flags = [agg[f"step{c}"]["all_3_axes"] for c in checkpoints]
    runs, cur = [], 0
    for f in flags:
        cur = cur + 1 if f else 0
        runs.append(cur)
    longest = max(runs)
    out["stable_window"] = dict(longest_consecutive=longest,
                                required=3,
                                stable_achieved=bool(longest >= 3),
                                checkpoints=[f"step{c}" for c in checkpoints],
                                flags=flags)
    return out


# =====================================================================
# T2 课程对照(两臂都在长 L 训练, 4000 步 3 seeds)
# =====================================================================
def curriculum_decisive(cfg, opt, seeds=(11, 22, 33), steps=4000):
    out = dict(opt=opt, steps=steps, per_seed={})
    for sd in seeds:
        a, b = build(cfg, opt, sd)
        rng = np.random.default_rng(9000 + sd)
        x, y, dts = sample_window(cfg["train"], cfg["L"], rng)
        e1, _ = grad_check(a, x, dts, y, rng); e2, _ = grad_check(b, x, dts, y, rng)
        a, b = build(cfg, opt, sd)
        V7.train_arm(a, cfg["train"], cfg["L"], steps, 1000 + sd, opt["lr"], opt["curriculum"])
        V7.train_arm(b, cfg["train"], cfg["L"], steps, 1000 + sd, opt["lr"], opt["curriculum"])
        m = measure(cfg, a, b, sd, cfg["n_eval"], cfg["n_eval_ood"], cfg["ood_L"])
        out["per_seed"][f"seed{sd}"] = dict(gradcheck_passed=bool(e1 < 5e-3 and e2 < 5e-3),
                                            **m)
        print(f"   [curr s{sd}] A1 {m['A1']:+.4f}  A2min {m['A2min']:+.4f}  "
              f"A3 {m['A3']:+.4f}  (attn@L384={m['A2']['L384']['attn']:.3f})", flush=True)
    d1 = float(np.mean([r["A1"] for r in out["per_seed"].values()]))
    d2 = float(np.mean([r["A2min"] for r in out["per_seed"].values()]))
    d3 = float(np.mean([r["A3"] for r in out["per_seed"].values()]))
    out["aggregate"] = dict(A1=round(d1, 4), A2min=round(d2, 4), A3=round(d3, 4),
                            A1_ok=bool(d1 <= 0.05), A2_ok=bool(d2 < -0.05),
                            A3_ok=bool(d3 <= 0.05))
    out["aggregate"]["QUALITY_COMPLETE"] = bool(
        out["aggregate"]["A1_ok"] and out["aggregate"]["A2_ok"] and out["aggregate"]["A3_ok"])
    return out


# =====================================================================
# T3 长 L 绝对 bpc 诊断
# =====================================================================
def longL_diagnostic(cfg, opts, sd=11, steps=1600):
    out = {}
    for o in opts:
        a, b = build(cfg, o, sd)
        V7.train_arm(a, cfg["train"], cfg["L"], steps, 1000 + sd, o["lr"], o["curriculum"])
        V7.train_arm(b, cfg["train"], cfg["L"], steps, 1000 + sd, o["lr"], o["curriculum"])
        rows = {}
        for LL in (48, 96, 192, 384):
            s1, _ = eval_arm(a, cfg["test"], LL, 7300 + sd, 80)
            s2, _ = eval_arm(b, cfg["test"], LL, 7300 + sd, 80)
            rows[f"L{LL}"] = dict(sgc=round(s1, 4), attn=round(s2, 4),
                                  delta=round(s1 - s2, 4))
        out[o["name"]] = rows
        print(f"   [{o['name']}] " + "  ".join(
            f"L{k[1:]}:{v['sgc']:.2f}/{v['attn']:.2f}" for k, v in rows.items()), flush=True)
    return out


def main():
    t0 = time.perf_counter()
    RP, _ = load_real_purity()
    train, test, V, stoi = load_corpus()
    print(f"[data] train={len(train)} test={len(test)} vocab={V}", flush=True)
    cfg = dict(D=32, V=V, L=48, Vc=64, n_eval=160, n_eval_ood=100,
               ood_L=(96, 192, 384), train=train, test=test)

    print("[1/5] CI(真仓库 purity.py) ...", flush=True)
    ci = local_ci_audit(RP, cfg)
    print(f"   -> {ci['passed']}/{ci['total']} PASS", flush=True)

    print("[2/5] T1 步数曲线(标准配置, 8 checkpoints, 3 seeds, 单次训练到 6000) ...", flush=True)
    curve = steps_curve(cfg, STD)
    for c in curve["checkpoints"]:
        a = curve["aggregate"][f"step{c}"]
        print(f"   step{c:>5}: A1 {a['A1']:+.4f}  A2min {a['A2min']:+.4f}  "
              f"A3 {a['A3']:+.4f}  3轴={a['all_3_axes']}", flush=True)
    print(f"   稳定区间: 最长连续 {curve['stable_window']['longest_consecutive']} "
          f"(要求>=3) -> stable={curve['stable_window']['stable_achieved']}", flush=True)

    print("[3/5] T2 课程对照(两臂都在长 L 训练, 4000 步 3 seeds) ...", flush=True)
    curr = curriculum_decisive(cfg, CURR)
    print(f"   => 课程版 A1 {curr['aggregate']['A1']:+.4f}  "
          f"A2min {curr['aggregate']['A2min']:+.4f}  A3 {curr['aggregate']['A3']:+.4f}  "
          f"QUALITY_COMPLETE={curr['aggregate']['QUALITY_COMPLETE']}", flush=True)

    print("[4/5] T3 长 L 绝对 bpc 诊断(优势是 SGC 稳还是对手崩) ...", flush=True)
    diag = longL_diagnostic(cfg, (STD, CURR))

    print("[5/5] 独立复跑确定性 + 汇总 ...", flush=True)
    # 确定性: 用 v8 的 curriculum_decisive 中 seed11 重跑一份对比
    det = curriculum_decisive(cfg, CURR, seeds=(11,), steps=1200)
    det2 = curriculum_decisive(cfg, CURR, seeds=(11,), steps=1200)
    x = det["per_seed"]["seed11"]; y = det2["per_seed"]["seed11"]
    same = all(math.isclose(x[k], y[k], abs_tol=1e-12) for k in ("A1", "A2min", "A3"))
    det_report = dict(identical=same, A1=[x["A1"], y["A1"]],
                      A2min=[x["A2min"], y["A2min"]], A3=[x["A3"], y["A3"]],
                      level="REAL_RUN")

    v7 = json.load(open("limit_optimize_v7_results.json", encoding="utf-8"))
    std_agg = curve["aggregate"]
    achieved_any = any(a["all_3_axes"] for a in std_agg.values())

    report = dict(
        fingerprint=dict(master_seed=MASTER, python=platform.python_version(),
                         numpy=np.__version__, platform=platform.platform(),
                         script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
                         corpus_bytes=len(train) + len(test), vocab=V),
        v7_recap=dict(A2_flipped_from="从未严格优", A2_to="-0.83~-0.93 bpc 严格优",
                      A1_at_4000="+0.07~+0.09 未达", suspicious=[
                          "800步 A1=-0.024 是赢的 -> 疑似对手欠训假象",
                          "无课程 A2min=-1.39 / 有课程 -0.14 -> 疑似位置表未训练放大"]),
        optimizations_fixed_in_v7=["O1 因果长度归一化", "O2 补 residual",
                                  "O3 RMSNorm 两臂共享", "O4 长度课程",
                                  "O5 13 配置网格", "O6 4000 步", "O7 3 seeds"],
        ci=dict(passed=ci["passed"], total=ci["total"], all_pass=ci["all_pass"]),
        T1_steps_curve=curve,
        T2_curriculum_decisive=curr,
        T3_longL_absolute_bpc=diag,
        deterministic=det_report,
        v7_reference=dict(final=v7["final"], grid_top3=v7["phase1_grid"][:3]),
        deterministic_feasibility=deterministic_feasibility(32),
        final_verdict=dict(
            QUALITY_COMPLETE_STABLE=bool(curve["stable_window"]["stable_achieved"]),
            QUALITY_COMPLETE_AT_ANY_CHECKPOINT=bool(achieved_any),
            QUALITY_COMPLETE_CURRICULUM=bool(curr["aggregate"]["QUALITY_COMPLETE"]),
            A1_ok_any_checkpoint=bool(any(a["A1_ok"] for a in std_agg.values())),
            A2_ok_any_checkpoint=bool(any(a["A2_ok"] for a in std_agg.values())),
            A3_ok_any_checkpoint=bool(any(a["A3_ok"] for a in std_agg.values())),
            best_step_by_A1=min(std_agg, key=lambda k: std_agg[k]["A1"]),
            A1_at_6000=std_agg["step6000"]["A1"],
            A2min_at_6000=std_agg["step6000"]["A2min"],
            A3_at_6000=std_agg["step6000"]["A3"],
            FEASIBILITY_COMPLETE=True,
            A2_advantage_conditional_on_untrained_positions=bool(
                abs(std_agg["step4000"]["A2min"]) > abs(curr["aggregate"]["A2min"]) + 0.2),
            deterministic=det_report["identical"],
            gradcheck_all=all(curve["per_seed"][f"seed{s}"]["gradcheck"]["passed"]
                              for s in (11, 22, 33)),
        ),
        wall_s=round(time.perf_counter() - t0, 2),
    )
    with open("limit_test_v8_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print("DONE -> limit_test_v8_results.json", flush=True)
    print("FINAL:", json.dumps(report["final_verdict"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
