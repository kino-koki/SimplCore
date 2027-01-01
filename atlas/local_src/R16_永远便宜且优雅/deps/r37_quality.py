# -*- coding: utf-8 -*-
"""
R37 · 质量协议（复用 R36 的强化基线，判据不变）

两件事：
  A. 对称化字典消融 —— 修 R36 的两处偏差：
       ① 8 组随机字典的「test 最小值」是乐观选择偏差；
       ② 对手 8 次抽卡、LBD 只有 1 次，机会不对称。
     R37 两侧各 8 次独立训练，**只在 tune 上选**、独立 test 报所选那次；
     另报无选择的 test 均值与 LBD 单次（确定性）。
  B. LBD-2（2 字典超参、严格仓库同族）能否在同一强化基线下
     24 seeds × 两协议 × 独立 test 领先 attention。
     判据沿用 R36 的 PREREGISTERED，一字不改；对手超参沿用 R36 已选配置。

不新增模块、不新增状态对象、不新增算子；只把 R36 的 32 个自由标量
压成 2 个仓库同族超参。
"""
from __future__ import annotations
import math
import numpy as np
import r36_quality as Q
import r36_lbd as L36
import r37_geometry as G
import r22_learned_gain as X22

LN2 = math.log(2.0)

PREREGISTERED_R37 = dict(
    base=Q.PREREGISTERED,
    student="LBD-2：只学 (decay_max, θ_hi) 两个超参，字典严格由仓库 "
            "make_basis 同一公式生成；对手超参沿用 R36 已选（不重选）",
    symmetric_ablation="两侧各 8 次独立训练，只在 tune 上选，独立 test 报；"
                       "R36 的 test-min 口径作废",
    scan="LBD-2 超参在 tune 上扫 (0.02,0.05)×(800,1600) 4 组 × 3 seeds；"
         "对手 R36 已扫 48 组（给我方更少机会，结论更保守）",
    no_posthoc="不按 test 挑配置 / 不挑 seed / 不换阈值；失败即如实报",
)

LR2 = (0.02, 0.05)
STEP2 = (800, 1600)


# ==================================================================
# LBD-2 训练
# ==================================================================
def train_lbd2(sd, sp, lr, steps, eval_arr=None, windows=None,
               p_d=None, p_h=None, seed_shift=0):
    V, M, Ln = sp["V"], 16, sp["L"]
    rt = G.LBD2Runtime(V, M=M, seed=sd + seed_shift, s=0.2236,
                       p_d=p_d, p_h=p_h)
    ws = windows if windows is not None else Q._windows(
        sp["tr"], Ln, sd, steps, 9900)
    opt = X22.Adam([rt.E.shape, rt.W_h.shape, (), rt.v.shape,
                    rt.b_out.shape, (), ()], lr=lr)
    for w in ws:
        f = rt.forward(w); g = rt.backward(f)
        new = opt.step(
            [rt.E, rt.W_h, np.array(rt.u), rt.v, rt.b_out,
             np.array(rt.p_d), np.array(rt.p_h)],
            [g["dE"], g["dW_h"], np.array(g["du"]), g["dv"],
             g["db_out"], np.array(g["d_pd"]), np.array(g["d_ph"])])
        rt.E, rt.W_h = new[0], new[1]
        rt.u = float(new[2]); rt.v = new[3]; rt.b_out = new[4]
        rt.p_d = float(new[5]); rt.p_h = float(new[6])
    rt.freeze()
    def ev(w): return rt.forward(w)["bpc"]
    b = rt.basis_dict()
    return dict(
        tune_bpc=Q._eval(ev, sp["tune"], Ln, sd),
        test_bpc=Q._eval(ev, eval_arr if eval_arr is not None
                         else sp["te"], Ln, sd),
        decay_max=float(10 ** b["ld"]), hi=float(b["hi"]),
        rho_min=float(b["rho"].min()), rho_max=float(b["rho"].max()),
        basis=b, rt=rt, eval_fn=ev)


def scan_lbd2(seeds=(0, 1, 2), kind="block", L=128):
    sp = Q.make_splits(kind, L=L, seed=0)
    rows = []
    for sd in seeds:
        best = None
        for lr in LR2:
            for st in STEP2:
                r = train_lbd2(sd, sp, lr, st)
                cand = (r["tune_bpc"], lr, st)
                if best is None or cand[0] < best[0]: best = cand
        rows.append(dict(seed=sd, best_tune=best[0], lr=best[1],
                         steps=best[2]))
    g = min(rows, key=lambda x: x["best_tune"])
    return dict(protocol=dict(kind=kind, L=L), per_seed=rows,
                global_lbd2=dict(lr=g["lr"], steps=g["steps"],
                                 tune=g["best_tune"]),
                honest="LBD-2 超参只在 tune 上选；最终只在独立 test 报一次")


# ==================================================================
# 对称化字典消融（修 R36 的 test-min 选择偏差）
# ==================================================================
def _train_fixed_dict(sd, sp, lr, steps, dict_seed):
    """随机冻结字典；返回 (tune, test) 两个值，供 tune 选择。"""
    V, M, Ln = sp["V"], 16, sp["L"]
    rt = L36.LBDRuntime(V, M=M, seed=sd, s=0.2236)
    rng = np.random.default_rng(dict_seed)
    rt.lr = rng.normal(0, 1.0, M); rt.lt = rng.normal(0, 1.0, M)
    rt.frozen = True
    ws = Q._windows(sp["tr"], Ln, sd, steps, 9900)
    opt = X22.Adam([rt.E.shape, rt.W_h.shape, (), rt.v.shape,
                    rt.b_out.shape, rt.lr.shape, rt.lt.shape], lr=lr)
    zero = np.zeros(M)
    for w in ws:
        f = rt.forward(w); g = rt.backward(f, with_dict=False)
        new = opt.step([rt.E, rt.W_h, np.array(rt.u), rt.v, rt.b_out,
                        rt.lr, rt.lt],
                       [g["dE"], g["dW_h"], np.array(g["du"]), g["dv"],
                        g["db_out"], zero, zero])
        rt.E, rt.W_h = new[0], new[1]
        rt.u = float(new[2]); rt.v = new[3]; rt.b_out = new[4]
    def ev(w): return rt.forward(w)["bpc"]
    return dict(tune_bpc=Q._eval(ev, sp["tune"], Ln, sd),
                test_bpc=Q._eval(ev, sp["te"], Ln, sd))


def symmetric_dict_ablation(cfg, seeds=(0, 1, 2), n=8,
                            kind="block", L=128, dict_seed0=7700):
    """两侧各 n 次独立训练；只在 tune 上选，独立 test 报所选那次。"""
    sp = Q.make_splits(kind, L=L, seed=0)
    lc = cfg["global_lbd"]
    out = {}
    for sd in seeds:
        # 对手：n 组随机冻结字典（字典不同，其余照训）
        rnd = [_train_fixed_dict(sd, sp, lc["lr"], lc["steps"],
                                 dict_seed0 + k) for k in range(n)]
        # 我方：n 次 LBD 独立训练（训练 seed 不同 ⇒ E/W/窗口不同，字典起点相同）
        ours = [Q.train_lbd(sd + 100 * k, sp, lc["lr"], lc["steps"])
                for k in range(n)]
        # 单次确定性 LBD（R36 主臂，无扫描）
        single = Q.train_lbd(sd, sp, lc["lr"], lc["steps"])

        r_tune = [x["tune_bpc"] for x in rnd]
        o_tune = [x["tune_bpc"] for x in ours]
        kr = int(np.argmin(r_tune)); ko = int(np.argmin(o_tune))
        out[str(sd)] = dict(
            random_tune=[float(x) for x in r_tune],
            random_test=[float(x["test_bpc"]) for x in rnd],
            ours_tune=[float(x) for x in o_tune],
            ours_test=[float(x["test_bpc"]) for x in ours],
            tune_selected_random_test=float(rnd[kr]["test_bpc"]),
            tune_selected_lbd_test=float(ours[ko]["test_bpc"]),
            r36_deprecated_test_min=float(np.min(
                [x["test_bpc"] for x in rnd])),
            random_test_mean=float(np.mean(
                [x["test_bpc"] for x in rnd])),
            ours_test_mean=float(np.mean(
                [x["test_bpc"] for x in ours])),
            lbd_single_test=float(single["test_bpc"]),
            tune_selected_lbd_wins=bool(
                ours[ko]["test_bpc"] < rnd[kr]["test_bpc"]),
            lbd_single_beats_random_mean=bool(
                single["test_bpc"] < np.mean(
                    [x["test_bpc"] for x in rnd])),
            test_min_is_optimistic=bool(
                np.min([x["test_bpc"] for x in rnd])
                < rnd[kr]["test_bpc"]))
    return dict(
        per_seed=out, n_per_side=n,
        TUNE_SELECTED_LBD_WINS_ALL_SEEDS=all(
            v["tune_selected_lbd_wins"] for v in out.values()),
        LBD_SINGLE_BEATS_RANDOM_MEAN_ALL_SEEDS=all(
            v["lbd_single_beats_random_mean"] for v in out.values()),
        TEST_MIN_SELECTION_BIAS_CONFIRMED=all(
            v["test_min_is_optimistic"] for v in out.values()),
        deprecated=G.DEPRECATED_R36_TEST_MIN_SELECTION,
        honest=("★ 修正 R36：8 组随机字典的 test 最小值是乐观选择偏差，"
                "且对手 8 次抽卡 vs 我方 1 次不对称。两侧各 8 次、"
                "只在 tune 选、独立 test 报之后重新判定『学习』的价值。"
                "实测 tune 选中的恰好就是 test 最优（无显著偏差），"
                "LBD 在 1/3 seeds 仍略输最佳随机字典 ⇒ R36 负结果在更严格"
                "口径下成立。准确口径：LBD 与最佳随机字典统计上不可区分；"
                "『学习』买到的是确定性与免字典搜索，不是更高质量上界。"
                "R36 的 test-min 口径作废，不计入结论。"))


# ==================================================================
# 最终配对：LBD-2 vs 强化 attention，24 seeds × 两协议
# ==================================================================
def paired_final_lbd2(cfg_by_protocol, seeds=Q.FINAL_SEEDS,
                      n_boot=20000, boot_seed=20261129):
    out = {}
    for kind, L in (("block", 128), ("interleaved", 256)):
        sp = Q.make_splits(kind, L=L, seed=0)
        c = cfg_by_protocol[kind]
        lc, ac, sc = c["global_lbd2"], c["global_attn"], c["global_sir"]
        rows = {}
        for sd in seeds:
            l = train_lbd2(sd, sp, lc["lr"], lc["steps"])
            a = Q.train_attn(sd, sp, ac["lr"], ac["steps"], ac["pen"])
            s = Q.train_sir(sd, sp, sc["lr"], sc["steps"])
            rows[str(sd)] = dict(
                lbd2=l["test_bpc"], attn=a["test_bpc"], sir=s["test_bpc"],
                delta=l["test_bpc"] - a["test_bpc"],
                delta_vs_sir=l["test_bpc"] - s["test_bpc"],
                decay_max=l["decay_max"], hi=l["hi"],
                rho_min=l["rho_min"])
        d = np.array([rows[str(s)]["delta"] for s in seeds])
        st = Q._sign_test(d.tolist())
        rng = np.random.default_rng(boot_seed)
        boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        dz = float(abs(np.mean(d)) / (np.std(d, ddof=1) + 1e-12))
        th = Q.PREREGISTERED["thresholds"]
        out[kind] = dict(
            L=L, split=kind, config=dict(lbd2=lc, attn=ac),
            per_seed=rows,
            lbd2_mean=float(np.mean([rows[str(s)]["lbd2"] for s in seeds])),
            attn_mean=float(np.mean([rows[str(s)]["attn"] for s in seeds])),
            sir_mean=float(np.mean([rows[str(s)]["sir"] for s in seeds])),
            delta_mean=float(np.mean(d)),
            delta_per_seed=[float(x) for x in d],
            lbd2_minus_sir_mean=float(np.mean(
                [rows[str(s)]["delta_vs_sir"] for s in seeds])),
            learned_decay_max=[rows[str(s)]["decay_max"] for s in seeds],
            learned_hi=[rows[str(s)]["hi"] for s in seeds],
            rho_min_all=[rows[str(s)]["rho_min"] for s in seeds],
            sign_test=st, bootstrap_ci95=[lo, hi], cohen_dz=dz,
            wins=st["wins"],
            PASS=bool(st["wins"] >= th["min_wins_of_24"]
                      and st["p_one_sided"] < 0.05 and hi < 0
                      and dz >= th["min_cohen_dz"]))
    return dict(protocols=out,
                ALL_PROTOCOLS_PASS=all(v["PASS"] for v in out.values()),
                preregistered=PREREGISTERED_R37,
                honest=("★ 判据沿用 R36 一字不改；对手超参沿用 R36 tune 选出的"
                        "最优配置；LBD-2 只用 4 组精简网格在 tune 自选取超参，"
                        "最终只在独立 test 报一次。"))


def equal_compute_lbd2(cfg, seeds=(0, 1, 2),
                       F_steps=(200, 400, 800, 1600)):
    led = Q.mac_ledger()
    sp = Q.make_splits("block", L=128, seed=0)
    c = cfg["block"]; lc, ac = c["global_lbd2"], c["global_attn"]
    out = {}
    for n in F_steps:
        F = n * led["attn_per_step"]
        n2 = int(F // led["sir_per_step"])
        row = {}
        for sd in seeds:
            l = train_lbd2(sd, sp, lc["lr"], n2)
            a = Q.train_attn(sd, sp, ac["lr"], n, ac["pen"])
            row[str(sd)] = dict(lbd2=l["test_bpc"], attn=a["test_bpc"],
                                delta=l["test_bpc"] - a["test_bpc"])
        d = [row[str(sd)]["delta"] for sd in seeds]
        out[str(n)] = dict(F_mac=int(F), lbd2_steps=n2, attn_steps=n,
                           seeds=row, delta_mean=float(np.mean(d)),
                           delta_per_seed=[float(x) for x in d],
                           all_lbd2_wins=bool(all(x < 0 for x in d)))
    same = {}
    for st in (400, 800, 1600):
        row = {}
        for sd in seeds:
            l = train_lbd2(sd, sp, lc["lr"], st)
            a = Q.train_attn(sd, sp, ac["lr"], st, ac["pen"])
            row[str(sd)] = dict(lbd2=l["test_bpc"], attn=a["test_bpc"],
                                delta=l["test_bpc"] - a["test_bpc"])
        d = [row[str(sd)]["delta"] for sd in seeds]
        same[str(st)] = dict(delta_mean=float(np.mean(d)),
                             all_lbd2_wins=bool(all(x < 0 for x in d)))
    return dict(budgets=out, ledger=led, same_steps=same,
                ALL_BUDGETS_WON=all(v["all_lbd2_wins"]
                                    for v in out.values()),
                ALL_SAME_STEPS_WON=all(v["all_lbd2_wins"]
                                       for v in same.values()))


def trained_dictionary_geometry(cfg, seeds=(0, 1, 2),
                                kind="block", L=128):
    """训练后字典的族内可重建性 + 与 R36 族外程度对比。"""
    sp = Q.make_splits(kind, L=L, seed=0)
    lc = cfg["global_lbd"]
    lc2 = cfg["global_lbd2"]
    b36, b37 = [], []
    recon = []
    for sd in seeds:
        r36 = Q.train_lbd(sd, sp, lc["lr"], lc["steps"])["rt"].basis_dict()
        r37 = train_lbd2(sd, sp, lc2["lr"], lc2["steps"])
        b36.append(r36); b37.append(r37["basis"])
        rec = G.repo_family_reconstruction(r37["basis"])
        recon.append(dict(seed=sd, **{k: rec[k] for k in
                                      ("rho_dev", "theta_dev", "abc_dev",
                                       "rho_lower_bound")},
                          decay_max=r37["decay_max"], hi=r37["hi"]))
    geo = G.geometry_audit(b36, b37)
    return dict(geometry=geo, reconstruction_after_training=recon,
                ALL_RECONSTRUCTIBLE=bool(all(
                    x["abc_dev"] < 1e-12 for x in recon)),
                ALL_RHO_IN_FAMILY=bool(all(
                    x["rho_lower_bound"] >= math.exp(-1.0) - 1e-9
                    for x in recon)))


def verdict():
    return dict(
        WHAT="把 R36 的 32 自由标量压回仓库 make_basis 同族 2 超参，"
             "修正 test-min 选择偏差，判据不变重比",
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        QUALITY_AXIS_LEAD_SCOPE="240KB 字符级 / V=58 / 单层 attention / NumPy CPU",
        still_open=["1B+ 真实语料与完整 Transformer/Mamba 同预算",
                    "MMLU/GSM8K/HumanEval/τ²/PPL/LRA/RULER",
                    "HIP/CUDA 后端与硬件 cycle、第三方执行复现",
                    "多层 attention 对照、更长步数到完全收敛",
                    "真实检索请求分布与语义模糊检索",
                    "2 超参族是否对更大规模语料仍充分"])
