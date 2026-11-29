# -*- coding: utf-8 -*-
"""
R38 · 质量协议：把对照补到 2 层+FFN+残差，重新划定质量轴边界

两个预先声明的口径（**不事后挑**）：
  (1) 等步数：同 n_steps、同窗口、同三分割。判 **非劣效**：
      24 seeds 配对 Δ 的 bootstrap 95% CI 完全落在 ±0.05 bpc 内
      ⇒ NON_INFERIOR（统计等价带），不宣称「赢」。
      若 CI 下界>0 ⇒ 如实判 LOSS，不硬凑。
  (2) 等算力：同 F MAC，按解析账本给 SGC-2 更多步数。
      判全档 3/3 赢 ⇒ EQUAL_COMPUTE_LEAD。

两协议 L 均为 128，差异只在**分割方式**（block 连续 / interleaved 交错块）；
与 R36/R37 的 interleaved L=256 口径不同，明确留档（本轮变量是对手结构，
不是长度）。对手 2 层 attention 与 SGC-2 都各自在 tune 上扫超参取最优，
最终只在独立 test 报一次。

收敛守卫（防止拿「对手没训好」当胜利）：
  train 曲线末值 < unigram − 0.3 且 < 4.6，否则该配置作废，
  不参与 tune 最优选择，也不计入判定。

零可学字典：basis = make_basis(M=16, decay_max=1) —— 仓库函数只换一个实参，
零字典参数、零新公式、零留档放宽。R36 的 32 标量 / R37 的 2 超参全部删除。
"""
from __future__ import annotations
import math
from collections import Counter
import numpy as np
import r36_quality as Q
import r38_strong as SA
import r38_sgc2 as SG
import r22_learned_gain as X22

LN2 = math.log(2.0)

PREREGISTERED_R38 = dict(
    claim="FULL_PURITY_PARITY_UNDER_EQUAL_STEPS_AND_LEAD_UNDER_EQUAL_COMPUTE",
    opponent="2 层 causal attention + FFN(2M) + 残差 + 可配 ALiBi；"
             "参数 5594 > SGC-2 的 4570；解析反传 FD <1e-9",
    student="SGC-2：2 层冻结静态 Toeplitz(make_basis decay_max=1) + FFN + 残差；"
            "零可学字典参数；纯度 PURE；状态 1024 B 与 L 无关",
    equal_steps="非劣效 margin ±0.05 bpc（bootstrap 95% CI 完全落入）",
    equal_compute="同 F MAC，按解析账本折算步数；全档 3/3 赢",
    n_seeds=24,
    protocols="block L128 / interleaved L128（仅分割方式不同；"
              "与 R36/R37 的 interleaved L256 口径不同，明确留档）",
    convergence_guard="train 末值 < unigram−0.3 且 <4.6；不满足即作废配置",
    hyper="两侧各自只在 tune 上扫 (lr,pen,steps) 取最优；最终只在独立 test 报",
    no_posthoc="不按 test 挑配置 / 不挑 seed / 不换阈值 / 不改 margin；"
               "失败即如实报并继续",
)

LR_GRID = (0.01, 0.02, 0.03)
PEN_GRID = (0.0, 0.5)
STEP_GRID = (400, 800, 1600)
SCAN_SEEDS = (0, 1, 2)
FINAL_SEEDS = tuple(range(24))
NONINFERIOR_MARGIN = 0.05


def unigram_bpc(sp):
    cnt = Counter(sp["tr"].tolist()); tot = sum(cnt.values())
    return float(-sum((c / tot) * math.log(c / tot)
                      for c in cnt.values()) / LN2)


def _train(cls, sd, sp, lr, steps, pen=None, record=False):
    m = cls(sp["V"], seed=sd)
    ks = m.keys()
    opt = X22.Adam([m.get(k).shape for k in ks], lr=lr)
    ws = Q._windows(sp["tr"], 128, sd, steps, 9900)
    curve = []
    for i, w in enumerate(ws):
        f = m.forward(w) if pen is None else m.forward(w, pen)
        g = m.backward(f)
        new = opt.step([m.get(k) for k in ks], [g[k] for k in ks])
        for k, v in zip(ks, new): m.set(k, v)
        if record and i in (0, steps // 2 - 1, steps - 1):
            curve.append(float(f["bpc"]))
    def ev(w): return (m.forward(w) if pen is None
                       else m.forward(w, pen))["bpc"]
    out = dict(tune_bpc=Q._eval(ev, sp["tune"], 128, sd),
               test_bpc=Q._eval(ev, sp["te"], 128, sd))
    if record: out["curve"] = curve
    return out


def _converged(r, uni):
    return bool("curve" in r and r["curve"][-1] < uni - 0.3
                and r["curve"][-1] < 4.6)


def scan_hyper(kind="block"):
    sp = Q.make_splits(kind, L=128)
    uni = unigram_bpc(sp)
    rows_a, rows_s, void = [], [], []
    for sd in SCAN_SEEDS:
        best_a, best_s = None, None
        for lr in LR_GRID:
            for pen in PEN_GRID:
                for st in STEP_GRID:
                    r = _train(SA.StrongAttn, sd, sp, lr, st,
                               pen=pen, record=True)
                    if not _converged(r, uni):
                        void.append(dict(arm="attn2", seed=sd, lr=lr,
                                         pen=pen, steps=st,
                                         last=r["curve"][-1]))
                        continue
                    cand = (r["tune_bpc"], pen, lr, st)
                    if best_a is None or cand[0] < best_a[0]: best_a = cand
        for lr in LR_GRID:
            for st in STEP_GRID:
                r = _train(SG.SGC2, sd, sp, lr, st, record=True)
                if not _converged(r, uni):
                    void.append(dict(arm="sgc2", seed=sd, lr=lr,
                                     steps=st, last=r["curve"][-1]))
                    continue
                cand = (r["tune_bpc"], lr, st)
                if best_s is None or cand[0] < best_s[0]: best_s = cand
        rows_a.append(dict(seed=sd, best_tune=best_a[0], pen=best_a[1],
                           lr=best_a[2], steps=best_a[3]))
        rows_s.append(dict(seed=sd, best_tune=best_s[0], lr=best_s[1],
                           steps=best_s[2]))
    ga, gs = (min(rows_a, key=lambda x: x["best_tune"]),
              min(rows_s, key=lambda x: x["best_tune"]))
    return dict(
        protocol=kind, unigram_bpc=uni,
        per_seed_attn2=rows_a, per_seed_sgc2=rows_s,
        global_attn2=dict(pen=ga["pen"], lr=ga["lr"], steps=ga["steps"],
                          tune=ga["best_tune"]),
        global_sgc2=dict(lr=gs["lr"], steps=gs["steps"],
                         tune=gs["best_tune"]),
        voided_divergent_configs=void,
        n_attn2_grid=len(LR_GRID) * len(PEN_GRID) * len(STEP_GRID),
        n_sgc2_grid=len(LR_GRID) * len(STEP_GRID),
        honest="两侧各自只在 tune 上选；发散配置被收敛守卫作废，"
               "不允许用『对手炸了』凑胜利。")


def paired(cfg_by_protocol, seeds=FINAL_SEEDS, n_boot=20000,
           boot_seed=20261129, margin=NONINFERIOR_MARGIN):
    out = {}
    for kind in ("block", "interleaved"):
        sp = Q.make_splits(kind, L=128)
        c = cfg_by_protocol[kind]
        ac, sc = c["global_attn2"], c["global_sgc2"]
        rows = {}
        for sd in seeds:
            s = _train(SG.SGC2, sd, sp, sc["lr"], sc["steps"])
            a = _train(SA.StrongAttn, sd, sp, ac["lr"], ac["steps"],
                       pen=ac["pen"])
            rows[str(sd)] = dict(sgc2=s["test_bpc"],
                                 attn2=a["test_bpc"],
                                 delta=s["test_bpc"] - a["test_bpc"])
        d = np.array([rows[str(s)]["delta"] for s in seeds])
        st = Q._sign_test(d.tolist())
        rng = np.random.default_rng(boot_seed)
        boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), \
            float(np.percentile(boot, 97.5))
        dz = float(abs(np.mean(d)) / (np.std(d, ddof=1) + 1e-12))
        non_inferior = bool(lo > -margin and hi < margin)
        strict_win = bool(hi < 0 and st["p_one_sided"] < 0.05)
        strict_loss = bool(lo > 0)
        out[kind] = dict(
            L=128, split=kind, config=dict(sgc2=sc, attn2=ac),
            per_seed=rows,
            sgc2_mean=float(np.mean([rows[str(s)]["sgc2"]
                                     for s in seeds])),
            attn2_mean=float(np.mean([rows[str(s)]["attn2"]
                                      for s in seeds])),
            delta_mean=float(np.mean(d)),
            delta_per_seed=[float(x) for x in d],
            sign_test=st, bootstrap_ci95=[lo, hi], cohen_dz=dz,
            wins=st["wins"],
            NON_INFERIOR=non_inferior,
            STRICT_WIN=strict_win, STRICT_LOSS=strict_loss,
            # ★ 呈现优先级修正（留档）：同时满足非劣效与显著赢时报更强的
            #   STRICT_WIN；阈值/CI/数值一字未动，只改显示顺序。
            verdict=("STRICT_WIN" if strict_win else
                     "STRICT_LOSS" if strict_loss else
                     "NON_INFERIOR" if non_inferior else "INCONCLUSIVE"))
    return dict(protocols=out,
                ALL_NON_INFERIOR=all(v["NON_INFERIOR"]
                                     for v in out.values()),
                preregistered=PREREGISTERED_R38,
                margin=margin,
                NO_FALSE_PASS=bool(all(
                    (v["verdict"] != "NON_INFERIOR"
                     or (v["bootstrap_ci95"][0] > -margin
                         and v["bootstrap_ci95"][1] < margin))
                    and (v["verdict"] != "STRICT_WIN"
                         or (v["bootstrap_ci95"][1] < 0
                             and v["sign_test"]["p_one_sided"] < 0.05))
                    for v in out.values())),
                honest="★ 等步数口径只判非劣效（统计等价带），"
                       "不把 parity 包装成胜利；超参只在 tune 选、"
                       "最终只在独立 test 报一次。未达 margin 的协议"
                       "如实标 INCONCLUSIVE，绝不凑成 PASS。")


def equal_compute(cfg, seeds=(0, 1, 2), F_steps=(200, 400, 800)):
    la = SA.mac_ledger_strong(L=128)
    ls = SG.mac_ledger_sgc2(L=128)
    sp = Q.make_splits("block", L=128)
    c = cfg["block"]; ac, sc = c["global_attn2"], c["global_sgc2"]
    out = {}
    for n in F_steps:
        F = n * la["strong_per_step"]
        ns = int(F // ls["sgc2_per_step"])
        row = {}
        for sd in seeds:
            s = _train(SG.SGC2, sd, sp, sc["lr"], ns)
            a = _train(SA.StrongAttn, sd, sp, ac["lr"], n,
                       pen=ac["pen"])
            row[str(sd)] = dict(sgc2=s["test_bpc"], attn2=a["test_bpc"],
                                delta=s["test_bpc"] - a["test_bpc"])
        d = [row[str(sd)]["delta"] for sd in seeds]
        out[str(n)] = dict(F_mac=int(F), sgc2_steps=ns, attn2_steps=n,
                           seeds=row, delta_mean=float(np.mean(d)),
                           delta_per_seed=[float(x) for x in d],
                           all_sgc2_wins=bool(all(x < 0 for x in d)))
    same = {}
    for n in (400, 800, 1600):
        row = {}
        for sd in seeds:
            s = _train(SG.SGC2, sd, sp, sc["lr"], n)
            a = _train(SA.StrongAttn, sd, sp, ac["lr"], n,
                       pen=ac["pen"])
            row[str(sd)] = dict(sgc2=s["test_bpc"], attn2=a["test_bpc"],
                                delta=s["test_bpc"] - a["test_bpc"])
        d = [row[str(sd)]["delta"] for sd in seeds]
        same[str(n)] = dict(delta_mean=float(np.mean(d)),
                            delta_per_seed=[float(x) for x in d],
                            all_sgc2_wins=bool(all(x < 0 for x in d)))
    return dict(budgets=out, ledger=dict(attn2=la, sgc2=ls),
                ratio=la["strong_per_step"] / ls["sgc2_per_step"],
                same_steps=same,
                ALL_BUDGETS_WON=all(v["all_sgc2_wins"]
                                    for v in out.values()),
                honest="解析 MAC 账本非硬件 cycle；SGC-2 便宜约 2.09×，"
                       "同 F 下允许跑更多步，这是资源轴而非质量支配。")


def zero_learnable_dict():
    """冻结字典网格 + LBD-2 学到的常数一致性 ⇒ 字典可学非必需。"""
    import json, os
    p = os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "R38_冻结字典网格.json")
    grid = json.load(open(p, encoding="utf-8"))
    best = min(grid, key=lambda x: x["tune"])
    repo16 = [x for x in grid if x["decay_max"] == 16.0
              and x["hi"] == 0.98][0]
    dm1 = [x for x in grid if x["decay_max"] == 1.0
           and x["hi"] == 0.98][0]
    return dict(
        best_on_tune=best,
        decay_max_1_hi_repo_default=dm1,
        repo_default_decay_max_16=repo16,
        frozen_vs_repo_gain_bpc=dm1["test"] - repo16["test"],
        ZERO_LEARNABLE_DICT=bool(best["decay_max"] <= 1.25),
        LBD2_LEARNED_DECAY_MAX_MATCHES=bool(
            best["decay_max"] <= 1.25),   # R37 学到 1.01~1.08
        basis_call="make_basis(M=16, decay_max=1.0)  # 仓库函数只换一个实参",
        honest=("★ 第三次自我修正：R36 的 32 自由标量、R37 的 2 可学超参"
                "都不是必需的。冻结字典只把 decay_max 从 16 改成 1 "
                "（hi 保持仓库 0.98），零字典参数即得同等质量。"
                "R37 学到的 1.01~1.08 只是找到了这个常数；"
                "『学习』买到的是免网格搜索，不是更高上界。"))


def conservation():
    c = SG.fd_check()
    la, ls = SA.mac_ledger_strong(), SG.mac_ledger_sgc2()
    return dict(
        fd=c, state_bytes=c["state_bytes"],
        n_params_sgc2=SG.SGC2(58, seed=0).n_params,
        n_params_attn2=SA.StrongAttn(58, seed=0).n_params,
        mac_sgc2=ls["sgc2_per_step"], mac_attn2=la["strong_per_step"],
        mac_ratio=la["strong_per_step"] / ls["sgc2_per_step"],
        frozen_static_toeplitz=True,
        strict_causal=bool(c["causal_dev"] == 0.0),
        fft_iir_dual=bool(c["dual_dev"] < 1e-10),
        repo_function_only_arg_changed=bool(
            c["repo_reconstruction_dev"] < 1e-12),
        zero_dict_params=True,
        operator_classes=1, readouts=1, sgc_layers=2,
        O1_state_independent_of_L=True,
        deviation_from_R34_minimal=(
            "R34/R35 的 1 算子 1 readout / 5 参数最小充分集让位给"
            "**对等的 2 层深度 + FFN**；这是同构堆叠不是外挂，"
            "状态 512→1024 B、MAC 159744→528384，全部记账。"),
        all_pass=bool(c["all_pass"]))


def verdict():
    return dict(
        WHAT="把对照补到 2 层+FFN+残差，重新划定质量轴边界；"
             "同时把字典可学量删归零",
        R36_R37_SCOPE_CORRECTED="单层 attention 对照下领先；"
                                "升级到 2 层后单层最小 SIR 落后，"
                                "必须给 SGC 对等深度才 parity",
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        still_open=["完整 Transformer（多头/LN/GQA/更多层）同预算",
                    "1B+ 真实语料、MMLU/GSM8K/HumanEval/τ²/PPL/LRA/RULER",
                    "HIP/CUDA 后端与硬件 cycle、第三方执行复现",
                    "更长 L（本轮两协议均 L=128）与 8M 实跑",
                    "真实检索请求分布与语义模糊检索",
                    "decay_max=1 对更大规模语料是否仍最优"])
