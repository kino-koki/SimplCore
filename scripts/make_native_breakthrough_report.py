#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从预注册正式档 JSON 生成原生突破报告（不手写数字、不挑档）。

    python3 scripts/make_native_breakthrough_report.py
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = lambda n: json.loads((ROOT / "docs" / n).read_text(encoding="utf-8"))
W = []


def add(s=""): W.append(s)


def main():
    m = D("NATIVE_BREAKTHROUGH.json")
    du = D("NATIVE_COLD_DUAL.json")
    ss = {s: D(f"NATIVE_BREAKTHROUGH_{s}.json") for s in ("s64", "s128")}
    g = m["gates"]
    add("# 原生突破报告：冷存查询元数据 f2 × isoFLOP 两档规模")
    add()
    add("> 判据与口径**产物前固定**于 `docs/NATIVE_BREAKTHROUGH_PREREG.md`；"
        "机器可读：`docs/NATIVE_COLD_DUAL.json`（自证）、"
        "`docs/NATIVE_BREAKTHROUGH_s64.json` / `_s128.json`（两档正式档）、"
        "`docs/NATIVE_BREAKTHROUGH.json`（六判据合并）。"
        "**不按结果修改判据、不挑档、不合并旧档。**")
    add()
    add("## 1. 结论先行")
    add()
    true = [k for k, v in g.items() if v]
    false = [k for k, v in g.items() if not v]
    add(f"六判据如实登记：**成立 {len(true)} 项（{', '.join(true) or '无'}），"
        f"不成立 {len(false)} 项（{', '.join(false) or '无'}）**。"
        "CI 上界<0 算赢、下界>0 算输、跨 0 记平；`bootstrap_ci(n=4000, seed=20261217)`。")
    add()
    for s, p in m["per_scale"].items():
        add(f"- **{s}**：cold−baseline 同算力均差 "
            f"{p['cold_minus_baseline']['L128']['mean_diff']:+.4f} bpc；"
            f"cold excess {p['mean_excess_cold']:+.4f} vs baseline "
            f"{p['mean_excess_baseline']:+.4f} / mamba {p['mean_excess_mamba']:+.4f}；"
            f"N1={p['N1']} N2={p['N2']} N3={p['N3']} N4={p['N4']} O1={p['O1']}。")
    add("  ")
    add("判据含义：N1 自身突破（冷存让 sgc 变强）/ N2 LM 真学会（前缀替换 excess "
        "CI 下界>0）/ N3 真正反超 mamba / N4 长度轴 / O1 O(1) 兑现 / X1 跨规模一致。")
    add()
    add("## 2. 原生契约与自证")
    add()
    add("档案 §7.4 停止条件要求「换区制」：tiny 台不再搜旋钮，接上 §8.4 最小充分"
        "形态「冷存查询元数据」并做两档规模 + 强基线对称对照。本轮实现：")
    add()
    add("- 冻结 LSH 位码（12 bit / S=512 / CD=16）→ 确定性硬路由 `j=base%S`；"
        "写键=前驱 token 桶号、写值=当前码、`insert-if-absent`；"
        "单槽 gather 得 `f2` 与 `cold_vec`。")
    add("- 两个零参数原生通道：`sgc_cold_store`（读出侧 f2 门 + 槽内容固定维注入）、"
        "`sgc_cold_inject`（f2 调制注入幅度，让命中位置在 LTI 谱核里留可衰减痕迹）。")
    add("- `np.minimum.at` scatter-min 向量化，与逐步流式表维护逐位一致；"
        "严格因果、状态 O(S·CD) 与 L 无关；`a=2ρcosθ`、`b=−ρ²` 常数 ⇒ LTI。")
    add("- 纯度不破：无 Q/K/V 三投影、无 softmax 成对打分、无跨槽归一化、"
        "无 RoPE / 位置表、无随 L 增长 KV；f2 是冻结确定性元数据，"
        "不进参数账、不进 tape、不改变状态转移，梯度只经被调制的 `u` / `W4` 回传。")
    add()
    add(f"`docs/NATIVE_COLD_DUAL.json` 自证 **{du['verdict']}**，{len(du['cases'])} 档：")
    add()
    add("| 档 | 向量化/流式 vec | f2 | 双路径前向 | 梯度相对差 | 因果偏差 |")
    add("|---|---|---|---|---|---|")
    for c in du["cases"]:
        add(f"| {c['scale']} | {c['vectorized_vs_stream_vec']:.1e} | "
            f"{c['vectorized_vs_stream_f2']:.1e} | {c['dual_forward']:.1e} | "
            f"{c['dual_grad_rel']:.1e} | {c['causal_maxdev']:.0f} |")
    add()
    add("评估分批 `eval_chunk=4/1` 与评估期 `eval_no_grad`（只关 `req` 建图标志）"
        "均逐位同值，属内存治理，不改数值、不改判据、不改训练路径。")
    add()
    add("## 3. isoFLOP 两档规模（三臂对称）")
    add()
    add("三臂串联 `sgc_cold → sgc_baseline → mamba → transformer`，3 seeds、"
        "三长度逐窗配对（每格 36 窗）、`equal_steps` 与 `equal_compute` 两表全列出；"
        "步数由**产物前 20 步探测**固定，冷存通道额外开销不被隐藏；"
        "对手臂对称给最快实现（`mamba_parallel_scan`）。")
    add()
    add("| 档 | d | 非嵌入参数 | equal_compute 步数（cold/base/mamba/transformer） |")
    add("|---|---|---|---|")
    for s, d in ss.items():
        e = d["steps_equal_compute"]
        led = du["cases"][0 if s == "s64" else 1]["param_ledger"]
        ne = sum(led.values()) - led["E"]
        add(f"| {s} | {d['scale_cfg']['d']} | {ne} | "
            f"{e['sgc_cold']}/{e['sgc_baseline']}/{e['mamba']}/{e['transformer']} |")
    add()
    for s, d in ss.items():
        add(f"### {s} 同算力主表（配对均差 bpc / 36 窗中 cold 赢窗数）")
        add()
        add("| 长度 | cold−baseline | cold vs mamba | cold vs transformer |")
        add("|---|---|---|---|")
        p = d["tables"]["equal_compute"]["paired"]
        for L in (128, 256, 512):
            def cell(key):
                x = p[f"L{L}/{key}"]
                return f"{x['mean_diff']:+.4f} ({x['wins']}/36, "
                f"CI [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}])"
            add(f"| L{L} | {cell('cold_minus_baseline')} | {cell('cold_vs_mamba')} | "
                f"{cell('cold_vs_transformer')} |")
        add()
        cs = d["tables"]["equal_compute"]["context_sensitivity"]
        add("前缀替换 excess（3 seeds 均值）：" +
            "；".join(f"{a} {sum(x['excess'] for x in v)/3:+.4f}"
                      for a, v in cs.items()))
        add()
    add("## 4. 与存档的关系")
    add()
    add("上一轮 `docs/COLD_STORE_FORMAL.json` 的 isoFLOP 两档正式档 C1~C5 全 False、"
        "12 档冷存杠杆全淘汰；本轮换区制后**仍以同一族原生通道做两档规模 + 自身"
        "baseline 逐窗配对**，把「是否突破自己」变成可证伪判据。"
        "与两轴攻坚、轴 6/7 公平仲裁、§1.1 冻结+ridge 机制对照、档案 13 档矩阵"
        "各自成立、**不得冲抵**。")
    add()
    add("## 5. 诚实边界")
    add()
    add("- 若 N1/N2 仍不成立，则冷存元数据不足以让原生 LTI 状态携带内容，"
        "需如实登记并换下一区制，不继续加旋钮。")
    add("- tiny 规模（62 字符词表 / d64、d128 / 2 层 / 200 步 / 128 训练窗）；"
        "350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。")
    add("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**；"
        "工程断言就绪不等于 LM 建模质量达标。")
    add("- 判据在产物前固定，产出后不修改；`gates` 逐条 true/false 如实登记，"
        "两表、三长度、各台各自成立、不得冲抵。")
    add()
    out = ROOT / "docs/NATIVE_BREAKTHROUGH_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, "gates", g)


if __name__ == "__main__":
    main()
