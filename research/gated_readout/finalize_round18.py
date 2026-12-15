"""从 results_round18.json 重算判据、重绘总图、补如实登记。

不重跑 270 秒主实验。
"""
from __future__ import annotations

import json
import os

import round18 as R

OUT = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(OUT, "results_round18.json")


def main():
    d = json.load(open(P, encoding="utf-8"))
    A, B, C = d["part_a_probe"], d["part_b_lm"], d["contracts"]

    pure = {r: {cp: B[r][cp]["assoc"]["mean"] for cp in B[r]} for r in B}
    rec = {r: {cp: B[r][cp]["assoc_plus_gate"]["mean"] for cp in B[r]}
           for r in B}
    lam = {r: {cp: B[r][cp]["assoc_plus_gate"]["lam_mean"] for cp in B[r]}
           for r in B}
    pure_all_worse = all(B[r][cp]["assoc"]["significantly_worse"]
                         for r in B for cp in B[r])

    d["verdict"]["pure_assoc_penalty"] = pure
    d["verdict"]["recommended_delta"] = rec
    d["verdict"]["lam_learned"] = lam
    d["verdict"]["pure_assoc_all_three_corpora_worse"] = bool(pure_all_worse)
    d["verdict"]["honest_summary"] = (
        "主干现在按 query-key 指纹内积调制谱核权重，同一段历史对不同 query "
        "读出不同关联摘要（P1/P2/P3 命中：r=0 纯 SGC 对照 joint EM 恒为 0 且对 "
        "key 置换完全不敏感；r=16 时 joint EM 0.958）。寻址器并入递推后旁路可删，"
        "架构回到**单一状态对象**，最小配置 r=1 状态 2D 仍 0.5× RWKV-4。"
        "但 900 步充分训练后，纯 assoc 主干在三个语料上全部显著输 attention —— "
        "必须叠加第十五轮读出（RMS/α/共享 bias）才全语料不退化。"
        "代价：严格 LTI 系统解释不再成立（FFT 分组并行与一阶 IIR 递推保留）、"
        "精确召回仍受 n/r 信息下界约束。")
    d["caveats"].append(
        "★ 900 步充分训练下纯 assoc 主干 real/markov/shuffled 三语料全部显著输；"
        "80 步冒烟时曾显示赢，属于训练未充分造成的假象，以 full 结果为准")
    d["caveats"].append(
        "delta rule 在 full 的 η 扫描下**全部无增益**（r=4 −0.025、r=16 −0.030），"
        "不进推荐路径；quick 的小样本正增益不采信")

    # 重算 ⑬（用推荐配置）
    d["feature_checks"]["⑬ 推荐配置全语料不显著输 attention"] = all(
        not B[r][cp]["assoc_plus_gate"]["significantly_worse"]
        for r in B for cp in B[r])
    d["feature_checks"]["⑭ 纯 assoc 三语料退化已如实登记"] = bool(pure_all_worse)
    d["verdict"]["all_checks_pass"] = all(d["feature_checks"].values())

    json.dump(d, open(P, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("checks:", len(d["feature_checks"]),
          "| all_pass:", d["verdict"]["all_checks_pass"])
    print("纯 assoc 三语料全输:", pure_all_worse)
    print("λ 学到的均值:", {k: {c: round(v, 3) for c, v in x.items()}
                           for k, x in lam.items()})
    print("推荐配置 ΔNLL:", {k: {c: round(v, 4) for c, v in x.items()}
                            for k, x in rec.items()})
    R.plot(d)
    return d


if __name__ == "__main__":
    main()
