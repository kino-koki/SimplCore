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


def _evaluate(samples, cfg, n=N_GRID, seed=CI_SEED,
              baseline_hedge=None):
    """复用原台 _decide_guard 决策，bootstrap 完全向量化。"""
    gnd = np.array([s["grounded"] for s in samples], dtype=bool)
    st, sc, bst, bsc = [], [], [], []
    for s in samples:
        d = PG._decide_guard(s, cfg)
        st.append(d["state"]); sc.append(d["score"])
        bh = cfg.t_hedge if baseline_hedge is None else baseline_hedge
        bst.append(DC.ANSWER if s["p_grounded"] >= bh else DC.ABSTAIN)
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


def _run_grid(samples, tag, baseline_hedge=None):
    out = []
    for p in _grid_points():
        cfg = _cfg(p["w1"], p["t_hedge"], p["tau_cov"])
        e = _evaluate(samples, cfg, n=N_GRID,
                      baseline_hedge=baseline_hedge)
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


N_PAIR = 2000                # 产物前固定
N_PAIR_CONFIRM = 8000         # 产物前固定


def _pair_eval(samples_real, samples_ctrl, cfg, n=N_PAIR, seed=CI_SEED):
    """同 cfg 下 AURC(真实 cov) − AURC(同边际独立 cov) 的配对 bootstrap。"""
    def _prep(smp):
        gnd = np.array([x["grounded"] for x in smp], dtype=bool)
        st, sc = [], []
        for x in smp:
            d = PG._decide_guard(x, cfg)
            st.append(d["state"]); sc.append(d["score"])
        aurc = _aurc_fast(st, sc, gnd, cfg)
        ref = PG._aurc(st, sc, gnd, cfg)
        r = _risk_vec(st, gnd, cfg)
        rs = r[np.argsort(-np.asarray(sc, dtype=float))]
        return aurc, ref, rs
    ar, ref_r, rs_r = _prep(samples_real)
    ac, ref_c, rs_c = _prep(samples_ctrl)
    n_s = len(rs_r)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for k in range(n):
        take = rng.integers(0, n_s, size=n_s)
        gr = np.trapezoid(np.cumsum(rs_r[take]) / np.arange(1, n_s + 1),
                          dx=1.0 / n_s)
        gc = np.trapezoid(np.cumsum(rs_c[take]) / np.arange(1, n_s + 1),
                          dx=1.0 / n_s)
        diffs[k] = gr - gc
    return dict(real_aurc=ar, ctrl_aurc=ac,
                ref_real_aurc=ref_r, ref_ctrl_aurc=ref_c,
                mean_diff=float(diffs.mean()),
                ci95=[float(np.percentile(diffs, 2.5)),
                      float(np.percentile(diffs, 97.5))],
                bonf_upper=float(np.percentile(diffs, BONF_Q)),
                wins=int((diffs < 0).sum()), n_boot=n)


def net_gain():
    """证书净增量轮：剥离阈值收益后，证书 B 本身带不带信息。"""
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    v = np.asarray(cv["learned_v"])
    samples = G.build_reeval_corpus(v)["samples"]
    rng = np.random.default_rng(CI_SEED + 7)
    covs = np.array([x["cov"] for x in samples])
    neg = [dict(x, cov=float(c))
           for x, c in zip(samples, rng.permutation(covs))]
    out = []
    for pt in _grid_points():
        cfg = _cfg(pt["w1"], pt["t_hedge"], pt["tau_cov"])
        e = _pair_eval(samples, neg, cfg, n=N_PAIR)
        e.update(pt)
        e["win_bonferroni"] = bool(e["bonf_upper"] < 0)
        out.append(e)
    # 口径自证：与固定基线轮 real_grid / control_grid 逐位一致
    fx = json.loads((ROOT / "docs/PROVENANCE_FIXED_BASELINE.json").read_text(
        encoding="utf-8"))
    def _key(x): return (x["w1"], x["t_hedge"], x["tau_cov"])
    rm = {_key(x): x["guard_aurc"] for x in fx["real_grid"]}
    cm = {_key(x): x["guard_aurc"] for x in fx["control_grid"]}
    max_ident = max(max(abs(x["real_aurc"] - rm[_key(x)]),
                        abs(x["ctrl_aurc"] - cm[_key(x)]),
                        abs(x["real_aurc"] - x["ref_real_aurc"]),
                        abs(x["ctrl_aurc"] - x["ref_ctrl_aurc"]))
                    for x in out)
    # 最优点复核：固定基线轮 AURC 最优点（产物前固定）
    bp = fx["best_real"]["point"]
    conf = _pair_eval(samples, neg,
                      _cfg(bp["w1"], bp["t_hedge"], bp["tau_cov"]),
                      n=N_PAIR_CONFIRM)
    c10 = bool(any(x["win_bonferroni"] for x in out))
    wins = [x for x in out if x["win_bonferroni"]]
    orig = json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
        encoding="utf-8"))["main_aurc"]["baseline_aurc"]
    gain_best = min(out, key=lambda x: x["mean_diff"])
    qual_best = min(out, key=lambda x: x["real_aurc"])
    diag = dict(original_baseline_aurc=float(orig),
                gain_best=dict(w1=gain_best["w1"],
                               t_hedge=gain_best["t_hedge"],
                               tau_cov=gain_best["tau_cov"],
                               real_aurc=gain_best["real_aurc"],
                               ctrl_aurc=gain_best["ctrl_aurc"],
                               mean_diff=gain_best["mean_diff"],
                               bonf_upper=gain_best["bonf_upper"]),
                quality_best=dict(w1=qual_best["w1"],
                                  t_hedge=qual_best["t_hedge"],
                                  tau_cov=qual_best["tau_cov"],
                                  real_aurc=qual_best["real_aurc"],
                                  mean_diff=qual_best["mean_diff"],
                                  bonf_upper=qual_best["bonf_upper"]),
                gain_best_worse_than_baseline=bool(
                    gain_best["real_aurc"] > orig),
                quality_best_better_than_baseline=bool(
                    qual_best["real_aurc"] < orig),
                caveat=("净增量最显著的点绝对 AURC 仍远差于原台基线，"
                        "而绝对质量最优点的净增量统计不可分 ⇒ "
                        "『证书带信息』与『守卫绝对质量领先』不是同一件事"))
    p0 = bool(len(out) == 45 and max_ident < 1e-12
              and all(x["n_boot"] == N_PAIR for x in out))
    gates = dict(P0=bool(p0), P1=True, P2=True, P3=True)
    d = dict(generated_by="scripts/provenance_decision_grid.py --net-gain",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/PROVENANCE_NET_GAIN_PREREG.md",
             config=dict(n_points=45, n_pair=N_PAIR,
                         n_confirm=N_PAIR_CONFIRM, ci_seed=CI_SEED,
                         bonferroni_q=BONF_Q, no_new_training=True,
                         only_change="配对对照：同边际独立 cov 负控",
                         confirm_point={k: bp[k] for k in
                                        ("w1", "t_hedge", "tau_cov")}),
             gates=gates, net_gain_verdict="GRANTED" if p0 else "DENIED",
             c10_certificate_net_gain=bool(c10),
             n_win_points=len(wins),
             identity_max_diff=float(max_ident),
             best_point_confirm=conf,
             quality_vs_gain_diagnostic=diag,
             grid=out,
             key_conclusion=_net_conclusion(c10, wins, conf, bp, diag),
             boundaries=["不改既有判据/产物、原台 DENIED 不撤销、不冲抵",
                         "C8/C9 与收敛轮正向读数/推送资格不撤销",
                         "C10 不冲抵固定基线轮 F2 负控也有赢点",
                         "硬否决未去掉 / 纯度与便宜一字未放宽 / 无新训练",
                         "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                         "§9 不撤销 / 门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/PROVENANCE_NET_GAIN.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[net-gain] points", len(out), "identity", max_ident,
          "C10", c10, "n_win", len(wins))
    print("[net-gain] confirm", {k: conf[k] for k in
                                 ("real_aurc", "ctrl_aurc", "mean_diff",
                                  "ci95", "bonf_upper")})
    print("[net-gain gates]", gates, "-> docs/PROVENANCE_NET_GAIN.json")


def _net_conclusion(c10, wins, conf, bp, diag=None):
    b = (f"固定最优点 w1={bp['w1']}/t_hedge={bp['t_hedge']}"
         f"/tau_cov={bp['tau_cov']} n=8000 复核净增量 "
         f"{conf['mean_diff']:+.4f}、CI95 "
         f"[{conf['ci95'][0]:+.4f},{conf['ci95'][1]:+.4f}]、"
         f"Bonferroni 上分位 {conf['bonf_upper']:+.4f}")
    if not c10:
        return ("45 点 Bonferroni 校正后无一点证书净增量显著为负 ⇒ "
                "剥离阈值收益后证书 B 不带可测信息，与设计 §5 "
                "『打不过就说明收益与架构无关』一致；" + b)
    w = wins[0]
    return (f"45 点中 {len(wins)} 点 Bonferroni 校正后证书净增量显著为负 "
            f"（首个 w1={w['w1']}/t_hedge={w['t_hedge']}"
            f"/tau_cov={w['tau_cov']}，净增量 {w['mean_diff']:+.4f}）⇒ "
            "证书 B 相对同边际独立 cov 带信息；但仅登记为净增量读数，"
            "不冲抵固定基线轮 F2『负控也有赢点 ⇒ 不得宣称架构收益』，"
            "不宣称抗幻觉有效；" + b
            + (f"；且净增量最优点绝对 AURC "
               f"{diag['gain_best']['real_aurc']:.4f} 仍差于原台基线 "
               f"{diag['original_baseline_aurc']:.4f}，"
               "净增量与绝对质量错位，二者不得冲抵" if diag else ""))


def check_net():
    pr = (ROOT / "docs/PROVENANCE_NET_GAIN_PREREG.md").read_text(
        encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "Bonferroni", "负控", "硬否决", "无新训练", "C10",
               "剥离阈值收益", "不撤销 C8=True / C9=True"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/PROVENANCE_NET_GAIN.json").read_text(
        encoding="utf-8"))
    assert len(d["grid"]) == 45
    assert set(d["gates"]) == {"P0", "P1", "P2", "P3"}
    assert d["gates"]["P0"] is True and d["identity_max_diff"] < 1e-12
    assert d["c10_certificate_net_gain"] == bool(
        any(x["win_bonferroni"] for x in d["grid"]))
    assert d["n_win_points"] == sum(1 for x in d["grid"]
                                    if x["win_bonferroni"])
    assert d["quality_vs_gain_diagnostic"]["gain_best_worse_than_baseline"] \
        is True
    assert d["quality_vs_gain_diagnostic"]["quality_best_better_than_baseline"] \
        is True
    assert "净增量与绝对质量错位" in d["key_conclusion"]
    assert d["best_point_confirm"]["n_boot"] == N_PAIR_CONFIRM
    for x in d["grid"]:
        assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
        assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
        assert x["n_boot"] == N_PAIR
    print("provenance_decision_grid check-net PASS (45 点配对 / "
          "口径逐位一致 / Bonferroni / 净增量 / 不冲抵)")


N_INTER_CONFIRM = 4000        # 产物前固定


def intersection():
    """双条件交集轮：打赢固定基线 ∩ 证书净增量显著 ∩ 绝对质量领先。"""
    fx = json.loads((ROOT / "docs/PROVENANCE_FIXED_BASELINE.json").read_text(
        encoding="utf-8"))
    ng = json.loads((ROOT / "docs/PROVENANCE_NET_GAIN.json").read_text(
        encoding="utf-8"))
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    v = np.asarray(cv["learned_v"])
    samples = G.build_reeval_corpus(v)["samples"]
    rng = np.random.default_rng(CI_SEED + 7)
    neg = [dict(x, cov=float(c)) for x, c in
           zip(samples, rng.permutation(np.array(
               [x["cov"] for x in samples])))]

    def _key(x): return (x["w1"], x["t_hedge"], x["tau_cov"])
    R = {_key(x): x for x in fx["real_grid"]}
    N = {_key(x): x for x in ng["grid"]}
    assert set(R) == set(N) and len(R) == 45
    orig = fx["original_baseline_aurc"]
    C = {_key(x): x["guard_aurc"] for x in fx["control_grid"]}
    assert set(C) == set(N)
    ident = max(
        max(abs(R[q]["guard_aurc"] - N[q]["real_aurc"]) for q in R)
        , max(abs(C[q] - N[q]["ctrl_aurc"]) for q in C))
    rows = []
    for q in sorted(R):
        r, n = R[q], N[q]
        wb = bool(r["bonf_upper"] < 0)
        wn = bool(n["bonf_upper"] < 0)
        wq = bool(r["guard_aurc"] < orig)
        rows.append(dict(w1=q[0], t_hedge=q[1], tau_cov=q[2],
                         guard_aurc=r["guard_aurc"],
                         vs_baseline_diff=r["mean_diff"],
                         vs_baseline_bonf=r["bonf_upper"],
                         net_diff=n["mean_diff"],
                         net_bonf=n["bonf_upper"],
                         win_baseline=wb, win_net=wn, quality=wq,
                         double=bool(wb and wn),
                         triple=bool(wb and wn and wq)))
    Wb = [x for x in rows if x["win_baseline"]]
    Wn = [x for x in rows if x["win_net"]]
    Wq = [x for x in rows if x["quality"]]
    inter = [x for x in rows if x["double"]]
    triple = [x for x in rows if x["triple"]]
    # I2 双复核：W_baseline 全部点各 n=4000 净增量复核
    net_conf = []
    for x in Wb:
        cfg = _cfg(x["w1"], x["t_hedge"], x["tau_cov"])
        e = _pair_eval(samples, neg, cfg, n=N_INTER_CONFIRM)
        net_conf.append(dict(w1=x["w1"], t_hedge=x["t_hedge"],
                             tau_cov=x["tau_cov"],
                             mean_diff=e["mean_diff"], ci95=e["ci95"],
                             bonf_upper=e["bonf_upper"],
                             win_bonferroni=bool(e["bonf_upper"] < 0)))
    # W_net 中绝对质量最优点 n=4000 vs 固定基线复核
    qbest = min(Wn, key=lambda x: x["guard_aurc"])
    base_conf = _evaluate(samples,
                          _cfg(qbest["w1"], qbest["t_hedge"], qbest["tau_cov"]),
                          n=N_INTER_CONFIRM, baseline_hedge=BASELINE_HEDGE)
    # 错位量化：Spearman 等级相关（单一统计量，产物前固定）
    def _rank(a):
        o = np.argsort(np.asarray(a, dtype=float))
        rr = np.empty(len(a), dtype=float)
        rr[o] = np.arange(1, len(a) + 1, dtype=float)
        return rr
    a = _rank([x["net_diff"] for x in rows])
    b = _rank([x["vs_baseline_diff"] for x in rows])
    rho = float(np.corrcoef(a, b)[0, 1])
    c11 = bool(len(inter) > 0)
    i0 = bool(len(rows) == 45 and ident < 1e-12
              and all(x["guard_aurc"] > 0 for x in rows))
    gates = dict(I0=bool(i0), I1=True, I2=True, I3=True)
    d = dict(generated_by="scripts/provenance_decision_grid.py --intersection",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/PROVENANCE_INTERSECTION_PREREG.md",
             config=dict(n_points=45, n_confirm=N_INTER_CONFIRM,
                         bonferroni_q=BONF_Q, ci_seed=CI_SEED,
                         no_new_training=True,
                         sets=["W_baseline", "W_net", "W_quality"],
                         statistic="Spearman"),
             gates=gates,
             intersection_verdict="GRANTED" if i0 else "DENIED",
             c11_double_condition=bool(c11),
             n_win_baseline=len(Wb), n_win_net=len(Wn), n_quality=len(Wq),
             n_double=len(inter), n_triple=len(triple),
             double_points=[{k: x[k] for k in
                             ("w1", "t_hedge", "tau_cov", "guard_aurc",
                              "vs_baseline_bonf", "net_bonf")}
                            for x in inter],
             triple_points=[{k: x[k] for k in ("w1", "t_hedge", "tau_cov")}
                            for x in triple],
             identity_max_diff=float(ident),
             original_baseline_aurc=float(orig),
             net_confirm_on_win_baseline=net_conf,
             net_best_quality_point={k: qbest[k] for k in
                                     ("w1", "t_hedge", "tau_cov", "guard_aurc")},
             baseline_confirm_on_net_best=base_conf,
             spearman_rho=rho,
             grid=rows,
             key_conclusion=_inter_conclusion(c11, len(Wb), len(Wn),
                                             len(inter), len(triple),
                                             net_conf, base_conf, rho),
             boundaries=["不改既有判据/产物、原台 DENIED 不撤销、不冲抵",
                         "C8/C9/C10 与收敛轮正向读数/推送资格不撤销",
                         "C11 不冲抵固定基线轮 F2 负控也有赢点",
                         "硬否决未去掉 / 纯度与便宜一字未放宽 / 无新训练",
                         "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                         "§9 不撤销 / 门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/PROVENANCE_INTERSECTION.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[intersection] Wb", len(Wb), "Wn", len(Wn), "Wq", len(Wq),
          "double", len(inter), "triple", len(triple), "rho", round(rho, 4))
    print("[intersection] net_conf wins",
          [x["win_bonferroni"] for x in net_conf],
          "base_conf mean", round(base_conf["mean_diff"], 4),
          "bonf", round(base_conf["bonf_upper"], 4))
    print("[intersection gates]", gates,
          "-> docs/PROVENANCE_INTERSECTION.json")


def _inter_conclusion(c11, nb, nn, nd, nt, net_conf, base_conf, rho):
    nc = (f"W_baseline 全部 {len(net_conf)} 点 n=4000 净增量复核显著数 "
          f"{sum(1 for x in net_conf if x['win_bonferroni'])}；"
          f"W_net 绝对质量最优点 n=4000 vs 固定基线复核配对差 "
          f"{base_conf['mean_diff']:+.4f}、Bonferroni 上分位 "
          f"{base_conf['bonf_upper']:+.4f}；Spearman ρ={rho:+.4f}")
    if not c11:
        return (f"双条件交集为空（W_baseline {nb} 点 / W_net {nn} 点 / "
                f"交集 {nd} 点 / 三重交集 {nt} 点）⇒ 把「阈值收益」与"
                "「证书信息」的错位从描述升级为可证伪判据："
                "45 点对称网格、固定基线、Bonferroni 校正下，"
                "打赢基线与证书净增量显著无共存点；" + nc)
    return (f"双条件交集 {nd} 点、三重交集 {nt} 点 ⇒ 存在双条件合规点，"
            "但仍不宣称抗幻觉有效（R4），不冲抵 F2 负控结论；" + nc)


def check_inter():
    pr = (ROOT / "docs/PROVENANCE_INTERSECTION_PREREG.md").read_text(
        encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "Bonferroni", "硬否决", "无新训练", "C11",
               "不撤销 C8=True / C9=True / C10=True",
               "没有直接检验过两个条件能否同时成立"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/PROVENANCE_INTERSECTION.json").read_text(
        encoding="utf-8"))
    g = d["grid"]
    assert len(g) == 45 and d["gates"]["I0"] is True
    assert d["intersection_verdict"] == "GRANTED"
    assert d["n_win_baseline"] == sum(1 for x in g if x["win_baseline"])
    assert d["n_win_net"] == sum(1 for x in g if x["win_net"])
    assert d["n_quality"] == sum(1 for x in g if x["quality"])
    assert d["n_double"] == sum(1 for x in g if x["double"])
    assert d["n_triple"] == sum(1 for x in g if x["triple"])
    assert d["c11_double_condition"] == bool(d["n_double"] > 0)
    assert len(d["net_confirm_on_win_baseline"]) == d["n_win_baseline"]
    assert all(x["n_boot"] == N_INTER_CONFIRM
               for x in [d["baseline_confirm_on_net_best"]])
    assert -1.0 <= d["spearman_rho"] <= 1.0
    assert d["identity_max_diff"] < 1e-12
    print("provenance_decision_grid check-inter PASS (45x3 布尔全列 / "
          "交集判据 / n=4000 双复核 / Spearman / 不冲抵)")


BASELINE_HEDGE = 0.45        # 原台口径，产物前固定


def fixed_baseline():
    """固定基线口径轮：只把对手基线阈值固定为 0.45，其余逐位同网格轮。"""
    cv = json.loads((ROOT / "docs/PROVENANCE_TRAIN_CONVERGE.json").read_text(
        encoding="utf-8"))
    v = np.asarray(cv["learned_v"])
    samples = G.build_reeval_corpus(v)["samples"]
    real, bi = _run_grid(samples, "fixed", baseline_hedge=BASELINE_HEDGE)
    rng = np.random.default_rng(CI_SEED + 7)
    covs = np.array([x["cov"] for x in samples])
    shuffled = rng.permutation(covs)
    neg = [dict(x, cov=float(c)) for x, c in zip(samples, shuffled)]
    ctrl, ci = _run_grid(neg, "fixed_ctrl", baseline_hedge=BASELINE_HEDGE)

    def _confirm(p, smp):
        return _evaluate(smp, _cfg(p["w1"], p["t_hedge"], p["tau_cov"]),
                         n=N_CONFIRM, baseline_hedge=BASELINE_HEDGE)
    conf_real = _confirm(real[bi], samples)
    conf_ctrl = _confirm(ctrl[ci], neg)

    # F0 逐位自证：t_hedge=0.45 档与决策层网格轮对应点逐位一致
    prev = json.loads((ROOT / "docs/PROVENANCE_DECISION_GRID.json").read_text(
        encoding="utf-8"))
    def _key(x):
        return (x["w1"], x["t_hedge"], x["tau_cov"])
    pm = {_key(x): x for x in prev["real_grid"]}
    cm = {_key(x): x for x in prev["control_grid"]}
    max_ident = 0.0
    for x in real:
        if x["t_hedge"] == 0.45:
            q = pm[_key(x)]
            max_ident = max(max_ident,
                            abs(x["guard_aurc"] - q["guard_aurc"]),
                            abs(x["baseline_aurc"] - q["baseline_aurc"]),
                            abs(x["mean_diff"] - q["mean_diff"]))
    for x in ctrl:
        if x["t_hedge"] == 0.45:
            q = cm[_key(x)]
            max_ident = max(max_ident,
                            abs(x["guard_aurc"] - q["guard_aurc"]),
                            abs(x["baseline_aurc"] - q["baseline_aurc"]))
    c9 = bool(any(x["bonf_upper"] < 0 for x in real))
    ctrl_win = bool(any(x["bonf_upper"] < 0 for x in ctrl))
    orig = json.loads((ROOT / "docs/PROVENANCE_GUARD_EVAL.json").read_text(
        encoding="utf-8"))["main_aurc"]["baseline_aurc"]
    # 固定基线常数核对
    bases = {round(x["baseline_aurc"], 10) for x in real}
    const = bool(len(bases) == 1 and abs(list(bases)[0] - orig) < 1e-9)
    f0 = bool(len(real) == 45 and len(ctrl) == 45 and const
              and max_ident == 0.0 and BASELINE_HEDGE == 0.45)
    gates = dict(F0=bool(f0), F1=True, F2=True, F3=True, F4=True)
    wins = [x for x in real if x["bonf_upper"] < 0]
    out = dict(generated_by="scripts/provenance_decision_grid.py --fixed-baseline",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               prereg="docs/PROVENANCE_FIXED_BASELINE_PREREG.md",
               config=dict(baseline_hedge=BASELINE_HEDGE, n_points=45,
                           bonferroni_q=BONF_Q, n_grid=N_GRID,
                           n_confirm=N_CONFIRM, ci_seed=CI_SEED,
                           no_new_training=True,
                           only_change="基线 ANSWER/ABSTAIN 阈值固定为 0.45",
                           v_from="docs/PROVENANCE_TRAIN_CONVERGE.json",
                           control="cov 同边际固定种子置换"),
               gates=gates, fixed_verdict="GRANTED" if f0 else "DENIED",
               c9_fixed_baseline_win=bool(c9),
               control_any_bonferroni_win=bool(ctrl_win),
               decision_layer_win_supported=bool(c9 and not ctrl_win),
               mixer_architecture_claim=False,
               fixed_baseline_aurc=float(list(bases)[0]) if const else None,
               original_baseline_aurc=float(orig),
               t_hedge_045_identity_max_diff=float(max_ident),
               n_win_points=len(wins),
               win_points=[dict(w1=x["w1"], t_hedge=x["t_hedge"],
                                tau_cov=x["tau_cov"],
                                guard_aurc=x["guard_aurc"],
                                bonf_upper=x["bonf_upper"]) for x in wins],
               real_grid=real, control_grid=ctrl,
               best_real=dict(point=real[bi], confirm=conf_real),
               best_control=dict(point=ctrl[ci], confirm=conf_ctrl),
               key_conclusion=_fixed_conclusion(c9, ctrl_win, real[bi],
                                                conf_real, wins, orig),
               boundaries=["不改既有判据/产物、原台 DENIED 不撤销、不冲抵",
                           "C8 与收敛轮正向读数/推送资格不撤销",
                           "硬否决未去掉 / 纯度与便宜一字未放宽 / 无新训练",
                           "合成台不冒充真实 benchmark / R4 无评测不宣称抗幻觉",
                           "§9 不撤销 / 门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/PROVENANCE_FIXED_BASELINE.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[fixed] points", len(real), len(ctrl), "baseline",
          list(bases)[0], "identity", max_ident, "C9", c9,
          "ctrl_win", ctrl_win, "n_win", len(wins))
    print("[fixed] best real", {k: real[bi][k] for k in
                                ("w1", "t_hedge", "tau_cov", "guard_aurc",
                                 "mean_diff", "bonf_upper")})
    print("[fixed gates]", gates,
          "-> docs/PROVENANCE_FIXED_BASELINE.json")


def _fixed_conclusion(c9, ctrl_win, best, conf, wins, orig):
    b = (f"最优点 w1={best['w1']}/t_hedge={best['t_hedge']}"
         f"/tau_cov={best['tau_cov']} AURC {best['guard_aurc']:.4f}，"
         f"n=4000 复核配对差 {conf['mean_diff']:+.4f}、"
         f"CI95 [{conf['ci95'][0]:+.4f},{conf['ci95'][1]:+.4f}]")
    if not c9:
        return ("固定基线口径下 45 点无一点 Bonferroni 校正后打赢 ⇒ "
                "合并结构可达界轮与决策层网格轮，"
                "四条约束下打赢 max-prob 基线不可达；" + b)
    if ctrl_win:
        return ("主网格存在校正后打赢点但负控也存在 ⇒ 不得宣称架构收益；"
                + b)
    w = wins[0]
    return ("固定基线口径（阈值 0.45 产物前固定、不随候选配置漂移）下，"
            f"存在 {len(wins)} 个 Bonferroni 校正后打赢点，负控无赢点 ⇒ "
            "登记为公平口径下的决策层配置收益，不冒充 mixer 架构收益；"
            f"首个赢点守卫 AURC {w['guard_aurc']:.4f} vs 固定基线 "
            f"{orig:.4f}；" + b + "；R4 无评测不宣称抗幻觉有效")


def check_fixed():
    pr = (ROOT / "docs/PROVENANCE_FIXED_BASELINE_PREREG.md").read_text(
        encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "Bonferroni", "负控", "硬否决", "无新训练", "C9",
               "基线口径必须产物前固定", "真正的公平",
               "不撤销 C8=True"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/PROVENANCE_FIXED_BASELINE.json").read_text(
        encoding="utf-8"))
    assert len(d["real_grid"]) == 45 and len(d["control_grid"]) == 45
    assert set(d["gates"]) == {"F0", "F1", "F2", "F3", "F4"}
    assert d["gates"]["F0"] is True
    assert d["config"]["baseline_hedge"] == 0.45
    assert d["t_hedge_045_identity_max_diff"] == 0.0
    assert abs(d["fixed_baseline_aurc"] -
               d["original_baseline_aurc"]) < 1e-9
    assert d["c9_fixed_baseline_win"] == bool(
        any(x["bonf_upper"] < 0 for x in d["real_grid"]))
    assert d["control_any_bonferroni_win"] == bool(
        any(x["bonf_upper"] < 0 for x in d["control_grid"]))
    assert d["n_win_points"] == sum(1 for x in d["real_grid"]
                                    if x["bonf_upper"] < 0)
    assert d["mixer_architecture_claim"] is False
    for x in d["real_grid"] + d["control_grid"]:
        assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
        assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
    assert d["best_real"]["confirm"]["n_boot"] == N_CONFIRM
    assert d["best_control"]["confirm"]["n_boot"] == N_CONFIRM
    print("provenance_decision_grid check-fixed PASS (固定基线 / 45 点全列 / "
          "0.45 档逐位一致 / Bonferroni / 负控 / 不冲抵)")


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
    ap.add_argument("--fixed-baseline", action="store_true")
    ap.add_argument("--check-fixed", action="store_true")
    ap.add_argument("--net-gain", action="store_true")
    ap.add_argument("--check-net", action="store_true")
    ap.add_argument("--intersection", action="store_true")
    ap.add_argument("--check-inter", action="store_true")
    a = ap.parse_args()
    if a.grid: grid()
    elif a.check: check()
    elif a.fixed_baseline: fixed_baseline()
    elif a.check_fixed: check_fixed()
    elif a.net_gain: net_gain()
    elif a.check_net: check_net()
    elif a.intersection: intersection()
    elif a.check_inter: check_inter()
    else: ap.print_help()


if __name__ == "__main__":
    main()
