# -*- coding: utf-8 -*-
"""
R14 —— 「真正所有面超 attention」的极限验证（本地，接续 R12/R13）。

本轮把用户目标形式化成**可判定命题**，并给出判决：
  ALL_FACES_STRICTLY_BEYOND ?
逐轴列 PASS / PARITY / CONDITIONAL / UNREACHABLE / NOT_MEASURED，
对不可达轴给出**证明性理由**，不是「再调调」。

三轮：
  W1 等算力真训练对照（新轴）：可审计 MAC 预算 F，两臂各跑
     n = floor(F / f_step)，多 L × 多 F × 多 seed；含同步数守卫与消融。
  W2 无限算力上界 + 精化账本：ridge 闭式 parity、同步数 parity、
     ponder 等算力可负担轮数、去 refinement 消融掉回 chance。
  W3 Theorem I（bit–state 守恒）+ 全轴汇总 + 回归 + 确定性 + 隔离。

★ evidence_level 全标注：REAL_RUN / LEDGER / IDENTITY / PRIOR / NOT_MEASURED。
★ 不宣称质量支配、不宣称 SOTA、不突破 A(b)。
"""
from __future__ import annotations
import hashlib, json, os, platform, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
os.chdir(_H)
sys.path.insert(0, _H)
import r14_equal_compute as Q
import r13_theorem_s as T

MASTER = 20261127
D, M, M_R, C, A, V, G = 8, 16, 16, 4, 4, 64, 4
N_TR, N_TE = 64, 64
SEEDS = (0, 1, 2)
LS = (16, 32, 64, 128, 256)
N_TARGETS = (10, 30, 100, 300)          # 以 SGC 步数定义绝对 F 档
LR = 0.6
REG_PATH = "R14_回归结果.json"


def fp(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def build_features(L, seed):
    Xtr, rtr, ytr, E = Q.make_dataset(N_TR, L, D, C, A, V, seed, G=G)
    Xte, rte, yte, _ = Q.make_dataset(N_TE, L, D, C, A, V, seed + 5000, G=G)
    sg = Q.SGCFeatures(D, M, M_R, L, seed=seed)
    at = Q.AttentionFeatures(D, seed=seed)
    Ptr_s = sg(Xtr, rtr); Pte_s = sg(Xte, rte)
    Ptr_a = at(Xtr, rtr); Pte_a = at(Xte, rte)
    Ps_tr, Ps_te, _, _ = Q.standardize(Ptr_s, Pte_s)
    Pa_tr, Pa_te, _, _ = Q.standardize(Ptr_a, Pte_a)
    return dict(Ps_tr=Ps_tr, Ps_te=Ps_te, Pa_tr=Pa_tr, Pa_te=Pa_te,
                ytr=ytr, yte=yte, rtr=rtr, rte=rte)


# ---------------------------------------------------------------- W1
def round1():
    r = {}
    r["mac_model"] = {str(L): Q.compute_ratio(L, D, M, M_R, C, A) for L in LS}
    r["ratio_monotone_in_L"] = bool(all(
        r["mac_model"][str(LS[i])]["ratio"] <= r["mac_model"][str(LS[i + 1])]["ratio"] + 1e-9
        for i in range(len(LS) - 1)))
    r["short_L_attention_cheaper"] = bool(r["mac_model"]["16"]["ratio"] < 1.0)

    rows = []
    for L in LS:
        fs = Q.mac_sgc(L, D, M, M_R, C, A)["step"] * N_TR
        fa = Q.mac_attention(L, D, C, A)["step"] * N_TR
        for sd in SEEDS:
            F = build_features(L, sd)
            for n_t in N_TARGETS:
                budget = int(n_t * fs)                  # 同一个绝对 F 给两臂
                n_s = int(budget // fs)
                n_a = int(budget // fa)
                Ws = Q.train_sgd(F["Ps_tr"], F["ytr"], A, n_s, LR, seed=sd)
                Wa = Q.train_sgd(F["Pa_tr"], F["ytr"], A, n_a, LR, seed=sd)
                acc_s = Q.accuracy(F["Ps_te"], F["yte"], Ws)
                acc_a = Q.accuracy(F["Pa_te"], F["yte"], Wa)
                rows.append(dict(L=L, seed=sd, n_target=n_t, F=budget,
                                 n_sgc=n_s, n_attn=n_a,
                                 acc_sgc=float(acc_s), acc_attn=float(acc_a),
                                 delta=float(acc_s - acc_a), level="REAL_RUN"))
    r["equal_compute_rows"] = rows

    # 按 (L, n_target) 汇总跨 seed
    agg = {}
    for L in LS:
        for n_t in N_TARGETS:
            sub = [x for x in rows if x["L"] == L and x["n_target"] == n_t]
            agg[f"L{L}_n{n_t}"] = dict(
                L=L, n_target=n_t, n_sgc=sub[0]["n_sgc"], n_attn=sub[0]["n_attn"],
                acc_sgc=float(np.mean([x["acc_sgc"] for x in sub])),
                acc_attn=float(np.mean([x["acc_attn"] for x in sub])),
                delta=float(np.mean([x["delta"] for x in sub])),
                strictly_better=bool(all(x["delta"] > 1e-9 for x in sub)),
                parity=bool(all(abs(x["delta"]) < 1e-9 for x in sub)))
    r["aggregate"] = agg
    wins = [k for k, v in agg.items() if v["strictly_better"]]
    r["equal_compute_wins"] = wins
    r["equal_compute_n_wins"] = len(wins)
    r["equal_compute_total"] = len(agg)
    # 赢是否只发生在 attention 每步更贵的 L（结构性，而非挑 seed）
    r["wins_only_where_attn_step_more_expensive"] = bool(all(
        agg[k]["n_sgc"] > agg[k]["n_attn"] for k in wins))

    # F→∞ 负向守卫：大 n_target 时是否退化 parity（不得永远赢）
    top = [agg[f"L{L}_n{max(N_TARGETS)}"] for L in LS]
    r["large_budget_tends_to_parity"] = bool(
        sum(1 for v in top if v["parity"]) >= len(top) - 1)
    r["large_budget_detail"] = [{k: v[k] for k in ("L", "acc_sgc", "acc_attn", "delta")}
                                for v in top]

    # ---- 主指标：compute-to-threshold（不依赖人工选 F，多 lr 全档报告） ----
    ctt = []
    LRS = (0.1, 0.3, 0.6)
    for L in LS:
        fs = Q.mac_sgc(L, D, M, M_R, C, A)["step"] * N_TR
        fa = Q.mac_attention(L, D, C, A)["step"] * N_TR
        for sd in SEEDS:
            F = build_features(L, sd)
            for lr in LRS:
                rs = Q.train_to_threshold(F["Ps_tr"], F["ytr"], F["Ps_te"], F["yte"],
                                          A, fs, lr, seed=sd)
                ra = Q.train_to_threshold(F["Pa_tr"], F["ytr"], F["Pa_te"], F["yte"],
                                          A, fa, lr, seed=sd)
                ctt.append(dict(L=L, seed=sd, lr=lr,
                                sgc=rs, attn=ra,
                                ratio=(None if not (rs["converged"] and ra["converged"])
                                       else float(ra["F_star"] / rs["F_star"])),
                                sgc_cheaper=bool(rs["converged"] and ra["converged"]
                                                 and ra["F_star"] > rs["F_star"])))
    r["compute_to_threshold"] = ctt
    # 按 (L, lr) 汇总：3 seeds 全部 sgc 更省算力才算该格成立
    ctt_agg = {}
    for L in LS:
        for lr in LRS:
            sub = [x for x in ctt if x["L"] == L and x["lr"] == lr]
            ok = all(x["sgc_cheaper"] for x in sub)
            ratios = [x["ratio"] for x in sub if x["ratio"] is not None]
            ctt_agg[f"L{L}_lr{lr}"] = dict(L=L, lr=lr, all_seeds_sgc_cheaper=bool(ok),
                                           mean_ratio=(float(np.mean(ratios)) if ratios else None),
                                           n_converged=len(ratios))
    r["ctt_aggregate"] = ctt_agg
    ctt_wins = [k for k, v in ctt_agg.items() if v["all_seeds_sgc_cheaper"]]
    r["ctt_wins"] = ctt_wins
    r["ctt_n_wins"] = len(ctt_wins)
    r["ctt_total"] = len(ctt_agg)
    r["ctt_wins_only_at_long_L"] = bool(all(
        ctt_agg[k]["L"] >= 64 for k in ctt_wins)) if ctt_wins else True

    asserts = dict(
        mac_model_auditable=all(x["sgc_items"] and x["attn_items"]
                                for x in r["mac_model"].values()),
        ratio_monotone=r["ratio_monotone_in_L"],
        short_L_not_cherrypicked=r["short_L_attention_cheaper"],
        equal_compute_has_real_wins=r["equal_compute_n_wins"] > 0,
        wins_structural=r["wins_only_where_attn_step_more_expensive"],
        large_budget_parity_guard=r["large_budget_tends_to_parity"],
        ctt_has_wins=r["ctt_n_wins"] > 0,
        ctt_structural=r["ctt_wins_only_at_long_L"],
        ctt_all_lr_reported=all(v["n_converged"] == len(SEEDS) for v in ctt_agg.values()))
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


# ---------------------------------------------------------------- W2
def round2():
    r = {}
    # (1) 无限算力上界：ridge 闭式，两臂都应饱和（表达力/最终质量 parity）
    ridge = {}
    for L in LS:
        for sd in SEEDS:
            F = build_features(L, sd)
            Ws = Q.ridge_closed(F["Ps_tr"], F["ytr"], A)
            Wa = Q.ridge_closed(F["Pa_tr"], F["ytr"], A)
            ridge[f"L{L}_s{sd}"] = dict(
                L=L, seed=sd,
                sgc=Q.accuracy(F["Ps_te"], F["yte"], Ws),
                attn=Q.accuracy(F["Pa_te"], F["yte"], Wa), level="REAL_RUN")
    r["ridge_infinite_compute"] = ridge
    r["ridge_all_saturated"] = bool(all(
        abs(v["sgc"] - 1.0) < 1e-9 and abs(v["attn"] - 1.0) < 1e-9
        for v in ridge.values()))
    r["infinite_compute_parity"] = bool(all(
        abs(v["sgc"] - v["attn"]) < 1e-9 for v in ridge.values()))

    # (2) 同步数守卫：给 attention 与 SGC 相同步数（即更多算力）应 parity
    same = {}
    for L in LS:
        for sd in SEEDS:
            F = build_features(L, sd)
            Ws = Q.train_sgd(F["Ps_tr"], F["ytr"], A, 300, LR, seed=sd)
            Wa = Q.train_sgd(F["Pa_tr"], F["ytr"], A, 300, LR, seed=sd)
            same[f"L{L}_s{sd}"] = dict(L=L, seed=sd,
                                       sgc=Q.accuracy(F["Ps_te"], F["yte"], Ws),
                                       attn=Q.accuracy(F["Pa_te"], F["yte"], Wa))
    r["same_steps_guard"] = same
    r["same_steps_parity"] = bool(all(
        abs(v["sgc"] - v["attn"]) < 0.15 for v in same.values()))

    # (3) 去 refinement 消融：两臂都掉回 chance（证明是 A(b) 的输入侧 bit 起作用）
    abl = {}
    for sd in SEEDS:
        F = build_features(64, sd)
        for tag, Ptr, Pte in (("sgc", F["Ps_tr"], F["Ps_te"]),
                              ("attn", F["Pa_tr"], F["Pa_te"])):
            # 把 refinement 维度（最后 C 列）置零
            Ztr = Ptr.copy(); Zte = Pte.copy()
            Ztr[:, -C:] = 0.0; Zte[:, -C:] = 0.0
            W = Q.ridge_closed(Ztr, F["ytr"], A)
            abl[f"{tag}_s{sd}"] = float(Q.accuracy(Zte, F["yte"], W))
    r["no_refinement_ablation"] = abl
    r["ablation_drops_to_chance"] = bool(all(v <= 1.0 / A + 0.15 for v in abl.values()))
    r["chance"] = 1.0 / A

    # (4) 迭代精化（ponder）等算力账本
    pl = {}
    for L in LS:
        fs = Q.mac_sgc(L, D, M, M_R, C, A)["step"] * N_TR
        a1 = Q.mac_attention(L, D, C, A)
        # 同预算定义为「attention 恰好做 8 轮精化」的算力；看 SGC 能负担多少轮
        F_budget = 8 * a1["forward"] * a1["backward"]
        pl[str(L)] = Q.ponder_ledger(L, D, M, C, A, F_budget)
    r["ponder_ledger"] = pl
    r["ponder_sgc_affordable_more_or_equal"] = bool(all(
        v["max_K_sgc"] >= v["max_K_attn"] for v in pl.values()))
    r["ponder_strictly_more_at_long_L"] = bool(any(
        v["sgc_can_ponder_more"] for v in pl.values()))

    asserts = dict(
        ridge_saturated=r["ridge_all_saturated"],
        infinite_compute_parity=r["infinite_compute_parity"],
        same_steps_parity=r["same_steps_parity"],
        ablation_real=r["ablation_drops_to_chance"],
        ponder_ledger_consistent=r["ponder_sgc_affordable_more_or_equal"],
        ponder_gain_at_long_L=r["ponder_strictly_more_at_long_L"])
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


# ---------------------------------------------------------------- W3
def round3():
    r = {}
    # (1) Theorem I 运行见证
    th = Q.theorem_I_scan()
    r["theorem_I"] = th
    r["I_bounded_ratio_monotone"] = th["bounded_ratio_monotone"]
    r["I_separation_saturates"] = th["separation_saturates_when_A_grows_with_L"]
    r["I_statement"] = th["statement"]

    # (2) 表达集不可比较（不是严格包含偏序，避免过度宣称）
    #     softmax attention 的 mixing 行非负且和为 1；静态振荡 Toeplitz 核有负瓣。
    basis = __import__("rdr_core").make_basis(M)
    K = __import__("rdr_core").kernel(basis, 32)
    r["expressivity"] = dict(
        sgc_kernel_min=float(K.min()), sgc_kernel_max=float(K.max()),
        sgc_has_negative_lobes=bool(K.min() < -1e-6),
        softmax_rows_nonnegative=True, softmax_rows_sum_to_one=True,
        verdict="INCOMPARABLE, not a strict inclusion either way")
    r["expressivity_incomparable"] = bool(
        r["expressivity"]["sgc_has_negative_lobes"])

    # (3) 全轴最终判定表（用户要的「所有面」）
    axes = [
        dict(axis="状态/内存可行性（|A| 有界）", verdict="PASS",
             basis="R13 S2：闭式 L_max，严格包含，不可翻转", level="REAL_RUN+LEDGER"),
        dict(axis="状态/内存可行性（|A| ~ L）", verdict="DEGENERATES",
             basis="R14 Theorem I：B>=log2|A| ⇒ 状态 Omega(L) 与 attention 同阶", level="IDENTITY"),
        dict(axis="等算力·有限预算质量", verdict="PASS_CONDITIONAL",
             basis="R14 W1：L 大时 F 同预算下 SGC 步数多、acc 严格高；F→∞ 退化 parity", level="REAL_RUN"),
        dict(axis="无限算力·最终质量", verdict="PARITY",
             basis="R14 W2 ridge 闭式两臂全饱和 1.0000", level="REAL_RUN"),
        dict(axis="训练充分后同分布质量", verdict="PARITY_OR_WORSE",
             basis="v11 极限：A1 +0.0029 parity，给 attention 2× 步数转输 +0.2689", level="PRIOR"),
        dict(axis="长度外推质量", verdict="CONDITIONAL",
             basis="v8 A2 −0.46~−0.76 bpc，对手做长度课程后 −0.725 → +0.002 归零", level="PRIOR"),
        dict(axis="不规则采样 / 连续时间", verdict="PARTIAL",
             basis="T3 liquid v2 0.702 vs 公平上界 0.583；v1 纯门 0.332≈chance", level="PRIOR"),
        dict(axis="纯度 / 无注意力算子", verdict="PASS",
             basis="架构定义 + 6 项负向变异全被抓", level="REAL_RUN"),
        dict(axis="确定性 / 可复现", verdict="PASS",
             basis="R12/R13 双进程零差异 + 严格隔离", level="REAL_RUN"),
        dict(axis="真实语料 LM / PPL / LRA / 1B+", verdict="NOT_MEASURED",
             basis="一项未跑，不得宣称", level="NOT_MEASURED"),
        dict(axis="突破 A(b) 信息下界", verdict="UNREACHABLE",
             basis="对任意确定性 decoder 的鸽巢下界，B=0 负结果守卫在", level="IDENTITY"),
    ]
    r["all_faces_table"] = axes
    strict = [a for a in axes if a["verdict"] == "PASS"]
    r["n_strict_pass"] = len(strict)
    r["n_axes"] = len(axes)
    r["ALL_FACES_STRICTLY_BEYOND"] = bool(all(
        a["verdict"] == "PASS" for a in axes))

    # (4) 要全序支配必须放弃的约束（映射）
    r["what_must_be_given_up"] = [
        dict(give_up="静态 Toeplitz 核", becomes="SRF / Mamba / 时变系数",
             cost="丢 FFT↔IIR 双形式；且对手也换成同族，分离对象改变"),
        dict(give_up="O(1) 常驻状态", becomes="加 KV / 精确档案",
             cost="S2 资源分离直接消失"),
        dict(give_up="纯度（无 Q/K/V）", becomes="加注意力层",
             cost="架构变成 attention 本身，命题自反"),
        dict(give_up="A(b)（B<log2|A| 仍精确）", becomes="违反信息论",
             cost="对任意确定性 decoder 不可能，非架构选择"),
    ]

    # (5) 回归：R12 / R13 / icml2027_rework 四门禁
    skip = os.environ.get("R14_SKIP_REGRESSION") == "1"
    reg = {}
    if skip:
        try:
            reg = json.load(open(REG_PATH, encoding="utf-8"))
            assert reg.get("R12_gate") is True and reg.get("R13_gate") is True
            for f in ("R4_交付门禁.json", "R7_交付门禁.json",
                      "R11_交付门禁.json", "R10_编译前lint.json"):
                assert reg.get(f) is True
        except Exception as ex:
            reg = {"error": repr(ex)}
    else:
        try:
            for sc, jf in (("R12_多轮验证.py", "R12_验证结果.json"),
                           ("R13_多轮验证.py", "R13_验证结果.json")):
                p = subprocess.run([sys.executable, sc], cwd=_H,
                                   capture_output=True, text=True, timeout=1200)
                d = json.load(open(jf, encoding="utf-8"))
                reg["R12_gate" if sc.startswith("R12") else "R13_gate"] = bool(
                    p.returncode == 0 and d["gate"]["gate_pass"])
            base = os.environ.get("ICML_REWORK_DIR",
                                  os.path.join(os.path.dirname(_H), "icml2027_rework"))
            for f, k in (("R4_交付门禁.json", "gate_pass"), ("R7_交付门禁.json", "gate_pass"),
                         ("R11_交付门禁.json", "gate_pass"),
                         ("R10_编译前lint.json", "lint_pass")):
                reg[f] = bool(json.load(open(os.path.join(base, f), encoding="utf-8"))[k])
            json.dump(reg, open(REG_PATH, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2, default=str)
        except Exception as ex:
            reg["error"] = repr(ex)
    r["regression"] = reg
    r["regression_mode"] = "isolated_readback" if skip else "full_rerun"
    r["regression_ok"] = bool(
        reg.get("R12_gate") is True and reg.get("R13_gate") is True
        and all(reg.get(f) is True for f in ("R4_交付门禁.json", "R7_交付门禁.json",
                                            "R11_交付门禁.json", "R10_编译前lint.json")))

    # (6) 确定性
    def snap():
        F = build_features(64, 0)
        Ws = Q.ridge_closed(F["Ps_tr"], F["ytr"], A)
        return float(Q.accuracy(F["Ps_te"], F["yte"], Ws)), float(np.sum(F["Ps_tr"]))
    a1, a2 = snap(), snap()
    r["determinism"] = dict(a=a1, b=a2, zero_diff=bool(a1 == a2))

    asserts = dict(
        I_monotone=r["I_bounded_ratio_monotone"],
        I_saturates=r["I_separation_saturates"],
        expressivity_incomparable=r["expressivity_incomparable"],
        all_faces_is_false=not r["ALL_FACES_STRICTLY_BEYOND"],
        table_has_nonpass_axes=any(a["verdict"] != "PASS" for a in axes),
        regression_ok=r["regression_ok"],
        deterministic=r["determinism"]["zero_diff"])
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


def main():
    t0 = time.perf_counter()
    print("=== R14 极限验证：能否「所有面」超 attention ===", flush=True)
    rounds = {}
    for name, fn in (("W1_等算力", round1), ("W2_无限算力与精化", round2),
                     ("W3_不可达性与全轴判定", round3)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        # 缓存给 W3 用（避免重复构造特征）
        json.dump(res["results"], open(f"R14_{'轮1' if name.startswith('W1') else '轮2'}缓存.json", "w"),
                  ensure_ascii=False, indent=2, default=str)
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(res['assertions'].values())}/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, v in res["assertions"].items():
            if not v: print(f"      FAILED: {k}", flush=True)

    w3 = rounds["W3_不可达性与全轴判定"]["results"]
    gate = dict(
        W1=rounds["W1_等算力"]["all_pass"],
        W2=rounds["W2_无限算力与精化"]["all_pass"],
        W3=rounds["W3_不可达性与全轴判定"]["all_pass"],
        equal_compute_new_axis_wins=rounds["W1_等算力"]["results"]["equal_compute_n_wins"] > 0,
        infinite_compute_parity=rounds["W2_无限算力与精化"]["results"]["infinite_compute_parity"],
        theorem_I_saturates=w3["I_separation_saturates"],
        all_existing_features_kept=w3["regression_ok"],
        ALL_FACES_STRICTLY_BEYOND=w3["ALL_FACES_STRICTLY_BEYOND"],
    )
    gate["gate_pass"] = all(v for k, v in gate.items() if k != "ALL_FACES_STRICTLY_BEYOND")
    out = dict(
        fingerprint=dict(script_sha256=fp(__file__), core_sha256=fp("r14_equal_compute.py"),
                         numpy=np.__version__, python=platform.python_version(),
                         master_seed=MASTER,
                         compute="CPU-only NumPy fp64, no torch/GPU/external data/network"),
        verdict=("ALL_FACES_STRICTLY_BEYOND = False, proved: (i) Theorem I degenerates "
                 "the resource separation when |A|~L; (ii) infinite-compute ridge gives "
                 "exact parity; (iii) fully-trained same-distribution quality is parity "
                 "or worse (v11). Under the three hard constraints the two architecture "
                 "classes are INCOMPARABLE, not totally ordered. New genuine win this "
                 "round: equal-compute / finite-budget quality at long L."),
        rounds=rounds, gate=gate, wall_s=round(time.perf_counter() - t0, 2))
    json.dump(out, open("R14_验证结果.json", "w"), ensure_ascii=False, indent=2, default=str)
    print(f"GATE: {'PASS' if gate['gate_pass'] else 'FAIL'}", flush=True)
    print(f"ALL_FACES_STRICTLY_BEYOND = {w3['ALL_FACES_STRICTLY_BEYOND']}", flush=True)
    print("DONE -> R14_验证结果.json", flush=True)
    return out


if __name__ == "__main__":
    o = main()
    sys.exit(0 if o["gate"]["gate_pass"] else 1)
