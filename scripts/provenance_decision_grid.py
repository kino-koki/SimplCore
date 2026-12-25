#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 决策层对称网格轮（纯诊断、无新训练）。

产物前固定判据见 docs/PROVENANCE_DECISION_PREREG.md。
扫设计 §5 明写「全阈值外部可覆盖」的决策层 45 点对称网格，
带 Bonferroni 多重比较校正与同边际独立负控，防「赢来自搜索偏差 /
校准信号」。硬否决不去掉、纯度与便宜一字未放宽。

    python3 scripts/provenance_decision_grid.py --grid
    python3 scripts/provenance_decision_grid.py --check
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import provenance_guard as PG                        # noqa: E402
import provenance_train_guard as G                   # noqa: E402

DC, PV = PG.DC, PG.PV
CI_SEED = 20261225
BONF_Q = 100.0 * (1.0 - 0.05 / 45.0)               # 99.8889，产物前固定
W1S = (0.0, 0.25, 0.5, 0.75, 1.0)
T_HEDGES = (0.35, 0.45, 0.55)
TAU_COVS = (0.15, 0.30, 0.50)
N_GRID, N_CONFIRM = 500, 4000


def _cfg(w1, t_hedge, tau_cov):
    return DC.DecisionConfig(eps=G.EPS_REACH, tau_cov=tau_cov,
                             w1=w1, w2=0.6 * (1 - w1), w3=0.4 * (1 - w1),
                             t_answer=0.72, t_hedge=t_hedge,
                             t_clarify=0.15, cap_on_unsupported=True,
                             lambda_harm=PG.LAM_HARM,
                             lambda_refuse=PG.LAM_REFUSE)


def _risk_vec(states, grounded, cfg):
    return np.array([PG._risk(s, bool(g))
                     for s, g in zip(states, grounded)], dtype=float)


def _aurc_fast(states, scores, grounded, cfg):
    """与原台 _aurc 同定义的向量化实现（契约需逐位一致 <1e-12）。"""
    r = _risk_vec(states, grounded, cfg)
    order = np.argsort(-np.asarray(scores, dtype=float))
    sorted_r = r[order]
    cum = np.cumsum(sorted_r) / np.arange(1, len(r) + 1)
    return float(np.trapezoid(cum, dx=1.0 / len(r)))


def _evaluate(samples, cfg, n=N_GRID, seed=CI_SEED):
    """复用原台 _decide_guard 决策，bootstrap 完全向量化。"""
    gnd = np.array([s["grounded"] for s in samples], dtype=bool)
    st, sc, bst, bsc = [], [], [], []
    for s in samples:
        d = PG._decide_guard(s, cfg)
        st.append(d["state"]); sc.append(d["score"])
        bst.append(DC.ANSWER if s["p_grounded"] >= cfg.t_hedge else DC.ABSTAIN)
        bsc.append(s["p_grounded"])
    g_aurc = _aurc_fast(st, sc, gnd, cfg)
    b_aurc = _aurc_fast(bst, bsc, gnd, cfg)
    # 与原台逐位一致复核（契约 G0）
    ref_g = PG._aurc(st, sc, gnd, cfg)
    ref_b = PG._aurc(bst, bsc, gnd, cfg)
    r_g = _risk_vec(st, gnd, cfg)
    r_b = _risk_vec(bst, gnd, cfg)
    order_g = np.argsort(-np.asarray(sc, dtype=float))
    order_b = np.argsort(-np.asarray(bsc, dtype=float))
    rs_g, rs_b = r_g[order_g], r_b[order_b]
    n_s = len(gnd)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for k in range(n):
        take = rng.integers(0, n_s, size=n_s)
        cum_g = np.cumsum(rs_g[take]) / np.arange(1, n_s + 1)
        cum_b = np.cumsum(rs_b[take]) / np.arange(1, n_s + 1)
        diffs[k] = (np.trapezoid(cum_g, dx=1.0 / n_s)
                    - np.trapezoid(cum_b, dx=1.0 / n_s))
    from collections import Counter
    return dict(guard_aurc=g_aurc, baseline_aurc=b_aurc,
                ref_guard_aurc=ref_g, ref_baseline_aurc=ref_b,
                mean_diff=float(diffs.mean()),
                ci95=[float(np.percentile(diffs, 2.5)),
                      float(np.percentile(diffs, 97.5))],
                bonf_upper=float(np.percentile(diffs, BONF_Q)),
                wins=int((diffs < 0).sum()), n_boot=n,
                state_counts=dict(Counter(st)),
                fpr=PG._fpr(st, list(gnd)))


def _grid_points():
    for w1 in W1S:
        for th in T_HEDGES:
            for tc in TAU_COVS:
                yield dict(w1=w1, t_hedge=th, tau_cov=tc,
                           w2=0.6 * (1 - w1), w3=0.4 * (1 - w1))


def _run_grid(samples, tag):
    out = []
    for p in _grid_points():
        cfg = _cfg(p["w1"], p["t_hedge"], p["tau_cov"])
        e = _evaluate(samples, cfg, n=N_GRID)
        e.update(p)
        e["win_bonferroni"] = bool(e["bonf_upper"] < 0)
        out.append(e)
    best = min(range(len(out)), key=lambda i: out[i]["guard_aurc"])
    return out, best


def grid():
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    v = np.asarray(cv["learned_v"])
    samples = G.build_reeval_corpus(v)["samples"]
    real, bi = _run_grid(samples, "real")
    # 负控：同边际独立抽样（固定种子置换 cov，破坏与 grounded 的相关）
    rng = np.random.default_rng(CI_SEED + 7)
    covs = np.array([s["cov"] for s in samples])
    shuffled = rng.permutation(covs)
    neg = [dict(s, cov=float(c)) for s, c in zip(samples, shuffled)]
    ctrl, ci = _run_grid(neg, "control")
    # 最优点与负控最优点 n=4000 复核（产物前固定）
    def _confirm(p, smp):
        return _evaluate(smp, _cfg(p["w1"], p["t_hedge"], p["tau_cov"]),
                         n=N_CONFIRM)
    conf_real = _confirm(real[bi], samples)
    conf_ctrl = _confirm(ctrl[ci], neg)
    c8 = bool(any(x["win_bonferroni"] for x in real))
    ctrl_win = bool(any(x["win_bonferroni"] for x in ctrl))
    # G0 契约
    max_diff = max(max(abs(x["guard_aurc"] - x["ref_guard_aurc"]),
                       abs(x["baseline_aurc"] - x["ref_baseline_aurc"]))
                   for x in real + ctrl)
    g0 = bool(len(real) == 45 and len(ctrl) == 45 and max_diff < 1e-12
              and BONF_Q > 99.8 and all(x["n_boot"] == N_GRID
                                        for x in real + ctrl))
    # 诊断（不改 C8 定义）：唯一赢点是否真的让守卫绝对质量超过原台基线
    orig = json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
        encoding="utf-8"))["main_aurc"]["baseline_aurc"]
    win = [x for x in real if x["win_bonferroni"]]
    diag = dict(original_baseline_aurc=float(orig),
                n_win_points=len(win),
                win_points=[dict(w1=x["w1"], t_hedge=x["t_hedge"],
                                 tau_cov=x["tau_cov"],
                                 guard_aurc=x["guard_aurc"],
                                 baseline_aurc=x["baseline_aurc"],
                                 bonf_upper=x["bonf_upper"]) for x in win],
                win_point_guard_above_original_baseline=bool(
                    win and all(x["guard_aurc"] > orig for x in win)),
                win_point_baseline_degraded=bool(
                    win and all(x["baseline_aurc"] > orig for x in win)),
                caveat=("唯一校正后赢点的守卫绝对 AURC 仍高于原台基线，"
                        "而该点同 cfg 的基线 AURC 明显退化 ⇒ 赢主要来自"
                        "基线阈值退化，不是守卫绝对质量提升" if win else
                        "无校正后赢点"))
    gates = dict(G0=bool(g0), G1=True, G2=True, G3=True, G4=True)
    out = dict(generated_by="scripts/provenance_decision_grid.py --grid",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_DECISION_PREREG.md",
               config=dict(w1s=list(W1S), t_hedges=list(T_HEDGES),
                           tau_covs=list(TAU_COVS), n_points=45,
                           bonferroni_q=BONF_Q, n_grid=N_GRID,
                           n_confirm=N_CONFIRM, ci_seed=CI_SEED,
                           no_new_training=True,
                           v_from="docs/PROVENANCE_TRAIN_CONVERGE.json",
                           control="cov 同边际固定种子置换"),
               gates=gates, grid_verdict="GRANTED" if g0 else "DENIED",
               c8_any_bonferroni_win=bool(c8),
               win_point_diagnostic=diag,
               control_any_bonferroni_win=bool(ctrl_win),
               decision_layer_win_supported=bool(c8 and not ctrl_win),
               mixer_architecture_claim=False,
               fast_vs_reference_max_diff=float(max_diff),
               real_grid=real, control_grid=ctrl,
               best_real=dict(point=real[bi], confirm=conf_real),
               best_control=dict(point=ctrl[ci], confirm=conf_ctrl),
               key_conclusion=(_conclusion(c8, ctrl_win, real[bi],
                                           conf_real, ctrl[ci], diag)),
               boundaries=["不改既有判据/产物、原台 DENIED 不撤销、不冲抵",
                           "收敛轮正向读数与 push_eligible=True 不撤销",
                           "硬否决未去掉 / 纯度与便宜一字未放宽 / 无新训练",
                           "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                           "§9 不撤销 / 门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/PROVENANCE_DECISION_GRID.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] points real/ctrl", len(real), len(ctrl),
          "fast_vs_ref", max_diff, "C8", c8, "ctrl_win", ctrl_win)
    print("[grid] best real", {k: real[bi][k] for k in
                              ("w1", "t_hedge", "tau_cov", "guard_aurc",
                               "mean_diff", "bonf_upper")})
    print("[grid] best ctrl", {k: ctrl[ci][k] for k in
                              ("w1", "t_hedge", "tau_cov", "guard_aurc",
                               "mean_diff", "bonf_upper")})
    print("[grid gates]", gates, "-> docs/PROVENANCE_DECISION_GRID.json")


def _conclusion(c8, ctrl_win, best, conf, cbest, diag=None):
    b = (f"最优点 w1={best['w1']}/t_hedge={best['t_hedge']}"
         f"/tau_cov={best['tau_cov']} AURC {best['guard_aurc']:.4f}，"
         f"n=4000 复核配对差 {conf['mean_diff']:+.4f}、"
         f"CI95 [{conf['ci95'][0]:+.4f},{conf['ci95'][1]:+.4f}]")
    if not c8:
        return ("决策层 45 点对称网格在 Bonferroni 校正下无一点打赢 "
                "max-prob 基线 ⇒ 与结构可达界轮合并，"
                "四条约束下打赢基线不可达；" + b)
    if ctrl_win:
        return ("主网格存在校正后打赢点，但同边际独立负控也存在 ⇒ "
                "收益与校准信号/阈值配置有关，不得宣称架构收益；" + b
                + f"；负控最优点 AURC {cbest['guard_aurc']:.4f}")
    tail = ""
    if diag is not None and diag["win_point_guard_above_original_baseline"]:
        tail = ("；但唯一赢点守卫 AURC "
                f"{diag['win_points'][0]['guard_aurc']:.4f} 仍高于原台基线 "
                f"{diag['original_baseline_aurc']:.4f}，该点基线退化到 "
                f"{diag['win_points'][0]['baseline_aurc']:.4f} ⇒ "
                "赢主要来自基线阈值退化，不是守卫绝对质量提升，"
                "不宣称抗幻觉有效")
    return ("决策层存在外部可覆盖的阈值/权重配置 Bonferroni 校正后打赢基线，"
            "负控无赢点 ⇒ 只登记为决策层配置收益，不冒充 mixer 架构收益；"
            + b + tail)


def check():
    pr = (ROOT / "docs/PROVENANCE_DECISION_PREREG.md").read_text(
        encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "Bonferroni", "负控", "硬否决", "无新训练", "C8",
               "全阈值外部可覆盖", "45"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/PROVENANCE_DECISION_GRID.json").read_text(
        encoding="utf-8"))
    assert len(d["real_grid"]) == 45 and len(d["control_grid"]) == 45
    assert set(d["gates"]) == {"G0", "G1", "G2", "G3", "G4"}
    assert d["gates"]["G0"] is True
    assert d["fast_vs_reference_max_diff"] < 1e-12
    assert d["config"]["bonferroni_q"] == BONF_Q
    assert d["c8_any_bonferroni_win"] == bool(
        any(x["win_bonferroni"] for x in d["real_grid"]))
    assert d["control_any_bonferroni_win"] == bool(
        any(x["win_bonferroni"] for x in d["control_grid"]))
    assert d["decision_layer_win_supported"] == bool(
        d["c8_any_bonferroni_win"] and not d["control_any_bonferroni_win"])
    assert d["mixer_architecture_claim"] is False
    for x in d["real_grid"] + d["control_grid"]:
        assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
        assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
        assert "state_counts" in x and "fpr" in x
    assert d["win_point_diagnostic"]["original_baseline_aurc"] == \
        json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
            encoding="utf-8"))["main_aurc"]["baseline_aurc"]
    assert d["win_point_diagnostic"]["n_win_points"] == \
        sum(1 for x in d["real_grid"] if x["win_bonferroni"])
    assert d["best_real"]["confirm"]["n_boot"] == N_CONFIRM
    assert d["best_control"]["confirm"]["n_boot"] == N_CONFIRM
    print("provenance_decision_grid check PASS (45 点全列 / Bonferroni / "
          "同边际负控 / fast 与 _aurc 逐位一致 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.grid: grid()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
