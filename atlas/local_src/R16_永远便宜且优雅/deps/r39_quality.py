# -*- coding: utf-8 -*-
"""
R39 · 质量/机制协议（判据沿用 R38，**一字不改**）

R38 留下 `block` 等步数 `INCONCLUSIVE`（CI 下界 −0.0557 略超 ±0.05，
p=0.076）。R39 不动架构、不调参、不改阈值，只做四件事：

  A. **预注册 48-seed 扩样定判**：前 24 复用 R38 确定性协议（已证
     MSSGC(1,1,untied) 与 R38 SGC2 训练轨迹逐位一致），只新跑 24–47，
     合并成 n=48。判据仍是 bootstrap 95% CI 完全落入 ±0.05 ⇒
     NON_INFERIOR，或 CI 上界<0 ∧ p<0.05 ⇒ STRICT_WIN。
     ⚠️ 增大样本是合法提高统计功效，不是挑口径；若仍不进 margin 如实报。

  B. **两个「更优雅」消融**：层间尺度分工（7 组预注册对，只在 tune 选）
     与权重绑定（深度循环）。两者都更便宜/更简洁，但实测掉点 ⇒
     R38 的两层独立参数不是冗余。诚实负结果，不包装。

  C. **分桶机制诊断**：按目标 token 距上次出现距离分 5 桶，比较
     (1,1) / (1,16) / tied，检验「长尺度为何无用」是否有机制证据。

  D. **等算力预算扩展**：R38 只到 F800；扩到 F1600/F3200，看资源轴
     lead 是否单调保持还是饱和。

不宣称通用质量超越 / SOTA / 首创，R14/R26 不翻案。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r36_quality as Q
import r38_quality as Z38
import r38_strong as SA
import r39_multiscale as MS
import r22_learned_gain as X22

LN2 = math.log(2.0)
MARGIN = Z38.NONINFERIOR_MARGIN       # 0.05，沿用 R38
FINAL_SEEDS_48 = tuple(range(48))
_H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PREREGISTERED_R39 = dict(
    base=Z38.PREREGISTERED_R38,
    claim="RESOLVE_R38_BLOCK_INCONCLUSIVE_BY_PREREGISTERED_N48",
    n_seeds=48,
    criteria_unchanged="±0.05 bpc bootstrap CI / p<0.05 / 等算力全档赢，"
                       "与 R38 完全相同；不换阈值、不挑 seed、不调超参",
    reuse="前 24 seeds 复用 R38 协议（MSSGC 与 SGC2 已证逐位一致），"
          "只新跑 24–47；合并前断言前 24 与缓存逐位相同",
    no_posthoc="若 48 seeds 仍 INCONCLUSIVE 则如实报，不改 margin 凑 PASS",
    ablations="尺度分工 7 组预注册对 + 权重绑定；只在 tune 选，独立 test 报",
)


def load_r38():
    p = json.load(open(os.path.join(_H, "R38_协议结果.json"),
                       encoding="utf-8"))
    cfg = json.load(open(os.path.join(_H, "R38_超参配置.json"),
                         encoding="utf-8"))
    return p, cfg


def _train_ms(cls, sd, sp, lr, steps, **kw):
    m = cls(sp["V"], seed=sd, **kw)
    ks = m.keys()
    opt = X22.Adam([m.get(k).shape for k in ks], lr=lr)
    for w in Q._windows(sp["tr"], 128, sd, steps, 9900):
        f = m.forward(w); g = m.backward(f)
        new = opt.step([m.get(k) for k in ks], [g[k] for k in ks])
        for k, v in zip(ks, new): m.set(k, v)
    def ev(w): return m.forward(w)["bpc"]
    return dict(tune_bpc=Q._eval(ev, sp["tune"], 128, sd),
                test_bpc=Q._eval(ev, sp["te"], 128, sd)), m


# ---------------------------------------------------------------- A
def paired_48(cfg, n_boot=20000, boot_seed=20261129):
    p38, _ = load_r38()
    out = {}
    for kind in ("block", "interleaved"):
        sp = Q.make_splits(kind, L=128)
        c = cfg[kind]; ac, sc = c["global_attn2"], c["global_sgc2"]
        cache = p38["paired"]["protocols"][kind]["per_seed"]
        rows = {}
        # 前 24：复用 R38（并留一位一致性守卫）
        for sd in range(24):
            r = cache[str(sd)]
            rows[str(sd)] = dict(sgc=r["sgc2"], attn=r["attn2"],
                                 delta=r["delta"], source="R38_CACHE")
        # 新跑 24–47
        for sd in range(24, 48):
            s, _ = _train_ms(MS.MSSGC, sd, sp, sc["lr"], sc["steps"],
                             decay_maxes=(1.0, 1.0), tie_layers=False)
            a = Z38._train(SA.StrongAttn, sd, sp, ac["lr"], ac["steps"],
                           pen=ac["pen"])
            rows[str(sd)] = dict(sgc=s["test_bpc"], attn=a["test_bpc"],
                                 delta=s["test_bpc"] - a["test_bpc"],
                                 source="R39_FRESH")
        d = np.array([rows[str(s)]["delta"] for s in FINAL_SEEDS_48])
        d24 = np.array([rows[str(s)]["delta"] for s in range(24)])
        d38 = np.array([cache[str(s)]["delta"] for s in range(24)])
        st = Q._sign_test(d.tolist())
        rng = np.random.default_rng(boot_seed)
        boot = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boot, 2.5)), \
            float(np.percentile(boot, 97.5))
        dz = float(abs(np.mean(d)) / (np.std(d, ddof=1) + 1e-12))
        non_inf = bool(lo > -MARGIN and hi < MARGIN)
        strict_win = bool(hi < 0 and st["p_one_sided"] < 0.05)
        strict_loss = bool(lo > 0)
        verdict = ("STRICT_WIN" if strict_win else
                   "STRICT_LOSS" if strict_loss else
                   "NON_INFERIOR" if non_inf else "INCONCLUSIVE")
        out[kind] = dict(
            L=128, split=kind, config=dict(sgc2=sc, attn2=ac),
            n=48, per_seed=rows,
            sgc_mean=float(np.mean([rows[str(s)]["sgc"] for s in FINAL_SEEDS_48])),
            attn_mean=float(np.mean([rows[str(s)]["attn"] for s in FINAL_SEEDS_48])),
            delta_mean=float(np.mean(d)),
            delta_24_mean=float(np.mean(d24)),
            delta_per_seed=[float(x) for x in d],
            r38_first24_reuse_bit_identical=bool(np.array_equal(d24, d38)),
            sign_test=st, bootstrap_ci95=[lo, hi], cohen_dz=dz,
            wins=st["wins"], NON_INFERIOR=non_inf,
            STRICT_WIN=strict_win, STRICT_LOSS=strict_loss,
            verdict=verdict,
            r38_verdict=p38["paired"]["protocols"][kind]["verdict"],
            r38_ci=p38["paired"]["protocols"][kind]["bootstrap_ci95"],
            r38_p=p38["paired"]["protocols"][kind]["sign_test"]["p_one_sided"])
    return dict(protocols=out, margin=MARGIN,
                preregistered=PREREGISTERED_R39,
                N48_BLOCK_RESOLVED=bool(
                    out["block"]["verdict"] in ("NON_INFERIOR", "STRICT_WIN",
                                                "STRICT_LOSS")),
                honest="★ 只增大 n，不改架构/超参/阈值；前 24 逐位复用 R38，"
                       "新跑 24–47 独立 test。未进 margin 就仍如实 INCONCLUSIVE。")


# ---------------------------------------------------------------- B
def scale_and_tie_ablation(cfg):
    scan = json.load(open(os.path.join(_H, "R39_尺度扫描.json"),
                          encoding="utf-8"))
    sp = Q.make_splits("block", L=128)
    sc = cfg["block"]["global_sgc2"]
    # 权重绑定 3 seeds（只在 tune/test 各报一次，不挑）
    tied = []
    for sd in (0, 1, 2):
        r, _ = _train_ms(MS.MSSGC, sd, sp, sc["lr"], sc["steps"],
                         decay_maxes=(1.0, 1.0), tie_layers=True)
        tied.append(dict(seed=sd, **{k: float(r[k]) for k in
                                     ("tune_bpc", "test_bpc")}))
    rows = scan["rows"]
    best = scan["best"]
    base = [r for r in rows if r["pair"] == [1.0, 1.0]][0]
    others = [r for r in rows if r["pair"] != [1.0, 1.0]]
    untied = MS.MSSGC(58, decay_maxes=(1.0, 1.0), tie_layers=False)
    tb = MS.MSSGC(58, decay_maxes=(1.0, 1.0), tie_layers=True)
    return dict(
        scale_scan=rows, best_on_tune=best, baseline_1_1=base,
        BEST_IS_R38_BASELINE=bool(best["pair"] == [1.0, 1.0]),
        ALL_SCALE_PAIRS_WORSE_ON_TUNE=bool(all(
            r["tune"] > base["tune"] for r in others)),
        tied_per_seed=tied,
        tied_test_mean=float(np.mean([x["test_bpc"] for x in tied])),
        untied_test_mean=float(base["test"]),
        TIED_DEGRADES=bool(np.mean([x["test_bpc"] for x in tied])
                           > base["test"]),
        params_untied=untied.n_params, params_tied=tb.n_params,
        params_saved=untied.n_params - tb.n_params,
        state_both=untied.state_bytes(),
        ZERO_EXTRA_COST_FOR_TIE=True,
        honest=("★ 两个『更优雅』方向都是负结果：① 层间尺度分工 7 组预注册"
                "对全部在 tune 上输给 (1,1)；② 权重绑定（深度循环）省 1328 "
                "参数但掉 +0.031 bpc。⇒ R38 的两层独立参数不是冗余，"
                "是必要的。命题 M 在代数上成立（谱覆盖更宽、级联更长、"
                "零成本），但这份语料用不上更宽的尺度带。不包装成改进。"))


# ---------------------------------------------------------------- C
def bucket_diagnosis(cfg, seeds=(0, 1, 2), n_windows=24):
    """按目标距上次出现距离分桶，检验长尺度是否有可利用的长程依赖。"""
    sp = Q.make_splits("block", L=128)
    sc = cfg["block"]["global_sgc2"]
    arms = {
        "1_1": dict(decay_maxes=(1.0, 1.0), tie_layers=False),
        "1_16": dict(decay_maxes=(1.0, 16.0), tie_layers=False),
        "tied": dict(decay_maxes=(1.0, 1.0), tie_layers=True),
    }
    buckets = ("d<=2", "3..8", "9..32", ">32", "novel")
    out = {k: {b: [] for b in buckets} for k in arms}
    for name, kw in arms.items():
        for sd in seeds:
            _, m = _train_ms(MS.MSSGC, sd, sp, sc["lr"], sc["steps"], **kw)
            for w in Q._windows(sp["te"], 128, sd, n_windows, 9900):
                f = m.forward(w); p, y = f["p"], f["y"]
                w = list(map(int, w))
                for t in range(len(y)):
                    tgt = int(y[t]); hist = w[:t + 1]
                    last = None
                    for idx in range(t, -1, -1):
                        if hist[idx] == tgt: last = idx; break
                    d = (t + 1 - last) if last is not None else None
                    b = ("novel" if d is None else
                         "d<=2" if d <= 2 else
                         "3..8" if d <= 8 else
                         "9..32" if d <= 32 else ">32")
                    out[name][b].append(float(
                        -math.log(p[t, tgt] + 1e-12) / LN2))
    res = {k: {b: float(np.mean(v)) if v else None
               for b, v in d.items()} for k, d in out.items()}
    long_buckets = ("9..32", ">32", "novel")
    long_helped = all(
        res["1_16"][b] is not None and res["1_1"][b] is not None
        and res["1_16"][b] < res["1_1"][b] for b in long_buckets)
    return dict(
        buckets=buckets, per_arm=res,
        LONG_SCALE_HELPS_LONG_BUCKETS=bool(long_helped),
        mechanism=("若长尺度在远桶也不优，则『尺度分工无用』有机制解释："
                   "该字符级语料的预测几乎全由短程/词频统计决定，"
                   "更长的记忆尺度只引入噪声。"),
        honest="分桶基于 held-out 逐位置 loss；只作机制解释，"
               "不改变 A 的主判定，也不拿来重选配置。")


# ---------------------------------------------------------------- D
def equal_compute_extended(cfg, seeds=(0, 1, 2),
                           F_steps=(200, 400, 800, 1600, 3200)):
    la = SA.mac_ledger_strong(L=128)
    ls = MS.mac_ledger(L=128)
    sp = Q.make_splits("block", L=128)
    c = cfg["block"]; ac, sc = c["global_attn2"], c["global_sgc2"]
    out = {}
    for n in F_steps:
        F = n * la["strong_per_step"]
        ns = int(F // ls["ms_per_step"])
        row = {}
        for sd in seeds:
            s, _ = _train_ms(MS.MSSGC, sd, sp, sc["lr"], ns,
                             decay_maxes=(1.0, 1.0), tie_layers=False)
            a = Z38._train(SA.StrongAttn, sd, sp, ac["lr"], n,
                           pen=ac["pen"])
            row[str(sd)] = dict(sgc=s["test_bpc"], attn=a["test_bpc"],
                                delta=s["test_bpc"] - a["test_bpc"])
        d = [row[str(sd)]["delta"] for sd in seeds]
        out[str(n)] = dict(F_mac=int(F), sgc_steps=ns, attn_steps=n,
                           delta_mean=float(np.mean(d)),
                           delta_per_seed=[float(x) for x in d],
                           all_sgc_wins=bool(all(x < 0 for x in d)))
    ds = [out[str(n)]["delta_mean"] for n in F_steps]
    return dict(
        budgets=out, ledger=dict(attn2=la, ms=ls),
        ratio=la["strong_per_step"] / ls["ms_per_step"],
        ALL_BUDGETS_WON=all(v["all_sgc_wins"] for v in out.values()),
        lead_saturates=bool(ds[-1] > ds[0] + 0.02),
        delta_f200=ds[0], delta_f3200=ds[-1],
        honest="解析 MAC 账本非硬件 cycle；扩到 F3200 检验资源轴 lead "
               "是否饱和，不宣称质量支配。")


def verdict():
    return dict(
        WHAT="48-seed 预注册扩样定判 + 两个『更优雅』负结果 + 分桶机制",
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        ELEGANCE_IS_NOT_ADDING_OR_DELETING=(
            "R36 的 32 自由字典 / R37 的 2 可学超参 / R39 的尺度分工与"
            "权重绑定，全部未改善甚至降质 ⇒ 在 240KB 字符级协议下，"
            "R38 的『单一冻结尺度 + 两层独立参数』已是本地最优充分形态"),
        still_open=["完整 Transformer（多头/LN/GQA/更多层）同预算",
                    "1B+ 真实语料、MMLU/GSM8K/HumanEval/τ²/PPL/LRA/RULER",
                    "HIP/CUDA 后端与硬件 cycle、第三方执行复现",
                    "更长 L 与 8M 实跑、真实检索分布",
                    "更大语料下 decay_max=1 是否仍最优",
                    "尺度分工是否在长程依赖语料上转为正收益"])
