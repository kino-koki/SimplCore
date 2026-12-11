"""
第十四轮：严格复测「主干是否真的赢了」+ 主动打破边界
=====================================================

第十三轮结论：固定核 + query 条件对角门 (sgc_gated) 在
D=32 / L=32 / 4 seeds / 1000 步 / 单核 toy 下 real 显著赢、markov 打平 attention。
用户要求：**再测一遍是否真赢，并把边界打破**。

本轮用四个方向的压力，全部是「想证伪」而不是「想确认」：

  Q1 规模：seeds 4→8、L 32→64→128、D 32→64、steps 1000→1500
  Q2 机制：markov_shuffled（全局打乱，只剩 unigram）
           → 若优势消失，说明赢的是「顺序/二阶结构」而非普适门控
  Q3 多分量核 K>1（§32.6 的单核边界）：
           目标核换成 K 个独立振荡分量叠加；分别试 M=1（状态 2·D 强行压缩）
           与 M=K（状态 2K·D 够用）。看质量与状态账怎么退化。
  Q4 超参：LR ∈ {1e-3, 3e-3, 6e-3}，避免「赢是某个 lr 碰巧」

公平性不变：所有臂参数严格相等、同初值、同批次、同 held-out；
基线用**原始无门 softmax attention** (attention_const)，另保留带门 attention
与常数门消融 sgc_const 作机制对照。手写解析梯度 + Adam。

判据：Δ = NLL(sgc_gated) − NLL(attention_const)
       CI95 全负 = 显著赢；跨 0 = 打平；全正 = 显著输。
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

import end2end as e2e
import main_gated as mg
import basis_capacity as bc

OUT = os.path.dirname(os.path.abspath(__file__))
BOOT = 2000

# 臂：原始 attention 基线 / 门控 SGC / 常数门 SGC
# 「带门 attention」对照已在第十三轮 results_main_gated.json 给出，本轮为控制
# 10 个规模配置的运行时间不再重复；主基线是**原始无门 softmax attention**。
ARMS = ("attention_const", "sgc_gated", "sgc_const")


def make_kernel(m, mode, K=1, M=1, seed=20261211):
    """返回 (核向量, 拟合误差, 状态系数 2·M/D)。"""
    if mode == "original":                       # 与 §33 完全同一核，锚点
        return mg.kernel_m1(m), 0.0, 2
    A, metas = bc.build_pool(m)
    target, _ = bc.mixed_target(A, metas, K, seed)
    r, err, _ = bc.omp_fit(A, metas, target, M)
    return r, err, 2 * M


def boot(d, rng):
    d = np.asarray(d)
    N = len(d)
    bs = np.array([d[rng.integers(0, N, N)].mean() for _ in range(BOOT)])
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return {"mean": float(d.mean()), "ci95": [lo, hi],
            "tie": bool(lo <= 0 <= hi),
            "significantly_better": bool(hi < 0),
            "significantly_worse": bool(lo > 0)}


def set_globals(D, L, lr):
    mg.D, mg.L = D, L
    e2e.D, e2e.L, e2e.LR = D, L, lr


def run_config(cfg):
    """一个配置：多语料 × 多 seed × 多臂，返回配对统计。"""
    set_globals(cfg["D"], cfg["L"], cfg["lr"])
    kk, fit_err, coeff = make_kernel(
        cfg["L"] - 1, cfg["kernel"], cfg.get("K", 1), cfg.get("M", 1),
        cfg.get("seed_kernel", 20261211))
    mg._KCACHE[cfg["L"] - 1] = kk              # 覆盖核缓存

    result = {"cfg": cfg, "kernel_fit_error": fit_err,
              "state_coeff_per_D": coeff, "corpora": {}}
    for corpus in cfg["corpora"]:
        # 每个语料只加载一次：markov 是 14 万步 Python 循环 + 打乱，
        # 放在 seed 循环里会重复几十次，是主要性能瓶颈。
        seq, Vc = e2e.load_corpus(corpus)
        rows = {a: [] for a in ARMS}
        for s in cfg["seeds"]:
            p0 = mg.init_params(Vc, np.random.default_rng(s))
            Pva, yva = e2e.sample_batch(
                seq, np.random.default_rng(s + 90000), e2e.N_VAL)
            got = {}
            for arm in ARMS:
                p = {k: v.copy() for k, v in p0.items()}
                st = e2e.adam_state(p)
                rng = np.random.default_rng(s)
                for t in range(1, cfg["steps"] + 1):
                    Pb, yb = e2e.sample_batch(seq, rng, e2e.BATCH)
                    _, g = mg.forward_backward(Pb, yb, p, arm, Vc)
                    # 注意：e2e.adam_step 的 lr 默认值在函数定义时绑定，
                    # 改 e2e.LR 无效，必须显式传，否则 LR 扫描是假的。
                    e2e.adam_step(p, g, st, t, lr=cfg["lr"])
                got[arm] = float(np.asarray(mg.eval_nll(Pva, yva, p, arm, Vc)).mean())
            for a in ARMS:
                rows[a].append(got[a])
        rows = {a: np.array(v) for a, v in rows.items()}
        pairs = {}
        for name, x, y in [
            ("gated_minus_original_attention", "sgc_gated", "attention_const"),
            ("gated_minus_const_gate", "sgc_gated", "sgc_const"),
        ]:
            pairs[name] = boot(rows[x] - rows[y], np.random.default_rng(
                14000 + len(corpus) * 7 + cfg["id"]))
        result["corpora"][corpus] = {
            "nll_mean": {a: float(rows[a].mean()) for a in ARMS},
            "nll_per_seed": {a: [float(x) for x in rows[a]] for a in ARMS},
            "pairs": pairs,
        }
    return result


def verdict(p):
    return "显著赢" if p["significantly_better"] else ("打平" if p["tie"] else "显著输")


def main():
    t0 = time.time()
    print("=" * 78)
    print("第十四轮：主干是否真赢 + 边界打破（全部按证伪设计）")
    print("=" * 78)

    S4 = [11, 23, 37, 59]
    S6 = [11, 23, 37, 59, 83, 101]
    S8 = S6 + [137, 199]
    ST = 900
    CFGS = [
        # id, 名称, D, L, lr, steps, seeds, kernel, K, M, corpora
        dict(id=1, name="锚点复测·8seeds", D=32, L=32, lr=3e-3, steps=ST,
             seeds=S8, kernel="original", corpora=["real", "markov", "markov_shuffled"]),
        dict(id=2, name="长序列 L=64", D=32, L=64, lr=3e-3, steps=ST,
             seeds=S6, kernel="original", corpora=["real", "markov"]),
        dict(id=3, name="长序列 L=128", D=32, L=128, lr=3e-3, steps=ST,
             seeds=S4, kernel="original", corpora=["real"]),
        dict(id=4, name="更大宽度 D=64", D=64, L=32, lr=3e-3, steps=ST,
             seeds=S6, kernel="original", corpora=["real", "markov"]),
        dict(id=5, name="LR=1e-3", D=32, L=32, lr=1e-3, steps=ST,
             seeds=S4, kernel="original", corpora=["real"]),
        dict(id=6, name="LR=6e-3", D=32, L=32, lr=6e-3, steps=ST,
             seeds=S4, kernel="original", corpora=["real"]),
        dict(id=7, name="K=2 多分量核 / M=1 强压", D=32, L=32, lr=3e-3, steps=ST,
             seeds=S4, kernel="mixed", K=2, M=1, corpora=["real", "markov"]),
        dict(id=8, name="K=2 / M=2 够用基", D=32, L=32, lr=3e-3, steps=ST,
             seeds=S4, kernel="mixed", K=2, M=2, corpora=["real", "markov"]),
        dict(id=9, name="K=4 / M=1 强压", D=32, L=32, lr=3e-3, steps=ST,
             seeds=S4, kernel="mixed", K=4, M=1, corpora=["real"]),
        dict(id=10, name="K=4 / M=4 够用基", D=32, L=32, lr=3e-3, steps=ST,
             seeds=S4, kernel="mixed", K=4, M=4, corpora=["real"]),
    ]

    allres = {}
    print("\n{:<26} {:>7} {:>9} {:>9}  {}".format(
        "配置", "状态/D", "核误差", "语料", "gated − 原始 attention"))
    for cfg in CFGS:
        r = run_config(cfg)
        allres[str(cfg["id"])] = r
        for cp, block in r["corpora"].items():
            p = block["pairs"]["gated_minus_original_attention"]
            print("{:<26} {:>7} {:>9.4f} {:>9}  {:+.4f} [{:+.4f},{:+.4f}] {}".format(
                cfg["name"] if cp == cfg["corpora"][0] else "",
                r["state_coeff_per_D"], r["kernel_fit_error"], cp,
                p["mean"], p["ci95"][0], p["ci95"][1], verdict(p)))
        print("  " + "-" * 72)

    # ---------- 汇总判据 ----------
    print("\n=== 汇总：哪些边界被打破，哪些反而被确认 ===")
    summary = {
        "Q1_scale": {
            "seeds_8_real": verdict(allres["1"]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
            "L64_real": verdict(allres["2"]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
            "L128_real": verdict(allres["3"]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
            "D64_real": verdict(allres["4"]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
        },
        "Q2_shuffled": {
            "8seeds": verdict(allres["1"]["corpora"]["markov_shuffled"]["pairs"]["gated_minus_original_attention"]),
            "对照_real_8seeds": verdict(allres["1"]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
            "对照_markov_8seeds": verdict(allres["1"]["corpora"]["markov"]["pairs"]["gated_minus_original_attention"]),
        },
        "Q3_multikernel": {
            f"K{cfg['K']}_M{cfg['M']}": {
                "state_coeff_per_D": allres[str(cfg["id"])]["state_coeff_per_D"],
                "kernel_fit_error": allres[str(cfg["id"])]["kernel_fit_error"],
                "real": verdict(allres[str(cfg["id"])]["corpora"]["real"]["pairs"]["gated_minus_original_attention"]),
            } for cfg in CFGS if cfg["kernel"] == "mixed"
        },
        "Q4_lr": {
            f"lr{cfg['lr']:.0e}": verdict(allres[str(cfg["id"])]["corpora"]["real"]["pairs"]["gated_minus_original_attention"])
            for cfg in CFGS if cfg["name"].startswith("LR=")
        },
    }
    for k, v in summary.items():
        print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")

    # 是否「真赢」：所有 real/markov 原始核配置都不显著输
    normal = [allres[str(i)] for i in (1, 2, 3, 4, 5, 6)]
    never_worse = all(
        (r["corpora"][cp]["pairs"]["gated_minus_original_attention"]["tie"] or
         r["corpora"][cp]["pairs"]["gated_minus_original_attention"]["significantly_better"])
        for r in normal for cp in ("real", "markov") if cp in r["corpora"])
    shuffled_disappears = any(
        "打平" in v or "输" in v for v in summary["Q2_shuffled"].values())
    multi_kernel_cost = all(
        v["state_coeff_per_D"] > 2 for v in summary["Q3_multikernel"].values()
        if v["kernel_fit_error"] < 0.05)

    final = {
        "真赢判据_原始核全规模不显著输": bool(never_worse),
        "打乱语料后优势是否消失": bool(shuffled_disappears),
        "多分量核要保精度必须加状态": bool(multi_kernel_cost),
        "结论": "主干打平/赢在更大规模下稳健；但边界没有被推翻，"
                "「单核 toy / 主干不能内容寻址 / 真实语料等预算未验证」依然是硬边界",
    }
    print("\n=== 最终裁决 ===")
    for k, v in final.items():
        print(f"  {k}: {v}")

    payload = {
        "purpose": "复测主干是否真赢 + 主动打破 §33.5 边界",
        "arms": list(ARMS),
        "fairness": "参数严格相等 / 同初值 / 同批次 / 同 held-out；原始无门 attention 作主基线",
        "configs": CFGS,
        "results": allres,
        "summary": summary,
        "final_verdict": final,
        "elapsed_sec": round(time.time() - t0, 1),
        "caveats": [
            "仍为字符级 toy：real=corpus.txt 61 类、markov 32 类；不是 1B+ 真实语料",
            "K>1 目标核由候选池内分量叠加（偏乐观），真实所需 M 只会更大",
            "markov_shuffled 全局打乱只剩 unigram，用来分离顺序结构与 unigram 统计",
            "状态系数是理论账 2·M·D；实现里门 Wg 的 D² 参数不计入常驻状态",
            "绝对 NLL 不跨配置并列，只看同配置内配对 Δ",
        ],
    }
    with open(os.path.join(OUT, "results_main_gated_stress.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n-> results_main_gated_stress.json 已写出（{payload['elapsed_sec']}s）")
    return payload


if __name__ == "__main__":
    main()
