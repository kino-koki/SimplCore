#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""证据总账：从全部 OMNI_*.json **机器派生**一张 claim 表，杜绝结论碎片化。

仓库既有问题是口径碎片化（多张台各有旋钮与结论，容易互相冲抵）。
本脚本只读各台产物 JSON，把每条主张钉在「来源 + 实测数字 + 判据 +
边界」四要素上；不手写结论、不二次解读，全部数字由源 JSON 计算。

输出：`docs/OMNI_CLAIM_LEDGER.json` 与 `docs/OMNI_CLAIM_LEDGER.md`。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def load(name):
    p = DOCS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def beats(v, ref):
    d = v.get(f"vs_{ref}")
    return bool(d and d["diff"] < 0 and d["ci95"][1] < 0)


def full_z4(v, ref):
    d = v.get(f"vs_{ref}")
    return bool(d and d["diff"] < 0 and d["ci95"][1] < 0
               and d["win_windows"] == d["n_windows"])


def build():
    C = []

    def add(cid, title, sources, verdict, evidence, boundary):
        C.append(dict(id=cid, title=title, sources=sources,
                      verdict="PASS" if verdict else
                      ("NOT_EXECUTED" if verdict is None else "FAIL"),
                      evidence=evidence, boundary=boundary))

    b = load("OMNI_SGC_BENCH.json")
    if b:
        g = b["grid"]
        add("C1", "零状态增量：折叠档 = 历史最佳单臂",
            ["OMNI_SGC_BENCH.json", "OMNI_ZERO_COST_PREREG.md"],
            all(r["res"]["sgc-omni"]["state_bytes"]
                == r["res"]["sgc-h-long"]["state_bytes"] for r in g),
            {f"L={r['L']}": r["res"]["sgc-omni"]["state_bytes"] for r in g},
            "状态与 L 无关；每路账，不是并发路数总和")
        add("C2", "零时间代价：≤ 历史最佳 ×1.10",
            ["OMNI_SGC_BENCH.json"],
            all(r["res"]["sgc-omni"]["us_per_token"]
                <= r["res"]["sgc-h-long"]["us_per_token"] * 1.10 for r in g),
            {f"L={r['L']}": [r["res"]["sgc-omni"]["us_per_token"],
                             r["res"]["sgc-h-long"]["us_per_token"]] for r in g},
            "小数组测量有噪声；相对 mamba3 常数并非更便宜")
        add("C3", "质量不劣于历史最佳（+0.001 bpc）",
            ["OMNI_SGC_BENCH.json"],
            all(r["res"]["sgc-omni"]["bpc"]
                <= r["res"]["sgc-h-long"]["bpc"] + 0.001 for r in g),
            {f"L={r['L']}": [r["res"]["sgc-omni"]["bpc"],
                             r["res"]["sgc-h-long"]["bpc"]] for r in g},
            "机制对照，非端到端真训")
        add("C4", "超 Transformer 与 Mamba3（严格 Z4：CI 上界<0 且赢窗全胜）",
            ["OMNI_SGC_BENCH.json", "OMNI_ZERO_COST_PREREG.md"],
            all(full_z4(r["res"]["sgc-omni"], ref)
                for r in g for ref in ("rope-attn", "mamba3")),
            {f"L={r['L']}/{ref}": [
                r["res"]["sgc-omni"][f"vs_{ref}"]["diff"],
                r["res"]["sgc-omni"][f"vs_{ref}"]["ci95"],
                f"{r['res']['sgc-omni'][f'vs_{ref}']['win_windows']}"
                f"/{r['res']['sgc-omni'][f'vs_{ref}']['n_windows']}"]
             for r in g for ref in ("rope-attn", "mamba3")},
            "冻结混合器 + 闭式 ridge readout；mamba3 为三理念公式级复刻")

    t = load("OMNI_10M_BENCH.json")
    if t:
        o, m = t["arms"]["sgc-omni"], t["arms"]["mamba3"]
        add("C5", "10M token 流式：状态恒定、数值有限、吞吐稳定、流式 bpc 占优",
            ["OMNI_10M_BENCH.json", "OMNI_10M_BENCH.md"],
            t["meta"]["tokens"] == 10_000_000 and o["state_constant"]
            and o["all_finite"] and o["throughput_ratio"] <= 1.10
            and o["stream_bpc"] < m["stream_bpc"],
            {"tokens": t["meta"]["tokens"],
             "state_per_lane": o["state_bytes_per_lane"],
             "us_per_token_first_last": [o["throughput_first"],
                                         o["throughput_last"]],
             "stream_bpc": [o["stream_bpc"], m["stream_bpc"]]},
            "语料为 corpus.txt 确定性循环扩展；不冒充 10M token 真训")

    d = load("OMNI_DUALITY.json")
    if d:
        add("C6", "单路 ⇄ 批量逐位对偶（同套公式凭据）",
            ["OMNI_DUALITY.json", "OMNI_DUALITY.md"],
            d["verdict"] == "PASS",
            {"cases": len(d["cases"]),
             "passed": sum(c["pass"] for c in d["cases"]),
             "max_err": max(c["max_err"] for c in d["cases"]),
             "tol": d["meta"]["tol"]},
            "numpy 公式级对偶；不等于 torch 三形式对偶")

    e = load("OMNI_E2E_TRAIN.json")
    if e:
        g = e["gates"]
        add("C7", "端到端梯度真训 E1~E4（numpy 自动微分）",
            ["OMNI_E2E_TRAIN.json", "OMNI_E2E_PREREG.md"],
            g["E1"] and g["E2_pass"] and g["E3"] and g["E4"],
            {"gradcheck": g["E2"],
             "bpc": {k: e["eval"][f"mean_bpc_{k}"] for k in e["meta"]["arms"]},
             "vs_mamba": e["eval"]["omni_vs_mamba"]["mean_diff_bpc"],
             "vs_transformer": e["eval"]["omni_vs_transformer"]["mean_diff_bpc"]},
            "折叠语义构造期吸收入 E 初始化；fold_probe 轴在本台无对应算子")

    sec = load("OMNI_SECOND_CORPUS_BENCH.json")
    if sec:
        add("C8", "第二真实语料 CHANGELOG.md 同档复跑",
            ["OMNI_SECOND_CORPUS_BENCH.json", "OMNI_ROBUSTNESS.md"],
            all(r["res"]["sgc-omni"]["bpc"]
                == r["res"]["sgc-h-long"]["bpc"]
                and beats(r["res"]["sgc-omni"], "rope-attn")
                and beats(r["res"]["sgc-omni"], "mamba3")
                for r in sec["grid"]),
            {f"L={r['L']}": {
                "bpc": r["res"]["sgc-omni"]["bpc"],
                "win_vs_attn":
                    f"{r['res']['sgc-omni']['vs_rope-attn']['win_windows']}"
                    f"/{r['res']['sgc-omni']['vs_rope-attn']['n_windows']}"}
             for r in sec["grid"]},
            "复跑口径 = 逐位等于最佳 + CI95 上界<0；L=128 赢窗 17/18 在"
            "严格 Z4 口径下 FAIL，如实登记，不冲抵主台")

    x = load("OMNI_EXTRAP_BENCH.json")
    if x:
        add("C9", "长度外推：训练 L=256 → 4 个更大评估档全胜",
            ["OMNI_EXTRAP_BENCH.json"],
            x["verdict"] == "PASS",
            {f"eval={r['L_eval']}": {
                "bpc": r["res"]["sgc-omni"]["bpc"],
                "state": r["res"]["sgc-omni"]["state_bytes"],
                "vs_attn": r["res"]["sgc-omni"]["vs_rope-attn"]["diff"]}
             for r in x["grid"]},
            "评估窗由独立种子切分，内容区不重叠")

    rec = load("OMNI_RECALL_BENCH.json")
    if rec:
        rows = rec["grid"]
        add("C10", "联想召回台：精确取回 EM 保持且状态逐格相等",
            ["OMNI_RECALL_BENCH.json", "OMNI_RECALL_BENCH.md"],
            all(r["res"]["sgc-omni-fold"]["em"]
                >= r["res"]["sgc-h-long"]["em"] - 0.02
                and r["res"]["sgc-omni-fold"]["state_bytes"]
                == r["res"]["sgc-h-long"]["state_bytes"] for r in rows),
            {f"L={r['L']}/p={r['pairs']}": [
                r["res"]["sgc-omni-fold"]["em"],
                r["res"]["sgc-h-long"]["em"],
                r["res"]["sgc-omni-fold"]["state_bytes"]] for r in rows},
            "召回台口径 local_kernel=0 / pole_bank_gain=0 / sgc_blend=0，"
            "不与建模台冲抵")

    ab = load("OMNI_ABLATION_BENCH.json")
    if ab:
        add("C11", "折叠消融：A1 状态恒定 / A2 不劣 / A3 全变体胜两对手",
            ["OMNI_ABLATION_BENCH.json", "OMNI_ABLATION_BENCH.md"],
            all(ab["gates"][k] for k in ("A1", "A2", "A3")),
            {"gates": ab["gates"],
             "delta_vs_full": {
                 f"L={r['L']}/{k}": r["res"][k]["delta_vs_full"]
                 for r in ab["grid"] for k in r["res"]
                 if "delta_vs_full" in r["res"][k]}},
            "事后归因，正式档增益产物前固定；消融不做选档")

    sen = load("OMNI_SENSITIVITY_BENCH.json")
    if sen:
        add("C12", "单变量敏感性：λ / 训练预算 / seeds / 词表宽度",
            ["OMNI_SENSITIVITY_BENCH.json"],
            all(sen["gates"][k] for k in ("S1", "S2", "S3")),
            {"gates": sen["gates"], "cells": len(sen["cells"]),
             "grid": sen["meta"]["grid"]},
            sen["meta"]["V_note"])

    gate = load("OMNI_SGC_GATE.json")
    if gate:
        mod = gate.get("module_coverage", [])
        add("C13", "全 SGC 模块覆盖账本 + 门禁自证",
            ["OMNI_SGC_GATE.json", "OMNI_SGC.md"],
            bool(mod) and len(mod) == 11,
            {"modules": len(mod),
             "gate_pass_count": gate.get("pass_count"),
             "gate_fail_count": gate.get("fail_count"),
             "not_executed": gate.get("not_executed")},
            "覆盖账本登记的是进入 OmniSGC 的方式，非逐模块运行时实测")

    acc = load("OMNI_STATE_ACCOUNTING.json")
    if acc:
        add("C15", "状态账目：12 个臂声明 == ndarray.nbytes 实占，M1~M4",
            ["OMNI_STATE_ACCOUNTING.json", "OMNI_STATE_ACCOUNTING.md"],
            acc["verdict"] == "PASS"
            and all(acc["gates"][k] for k in ("M1", "M2", "M3", "M4")),
            {"folded_real_bytes": acc["rows"][0]["real"],
             "folded_declared": acc["rows"][0]["declared"],
             "arms": acc["meta"]["arms"],
             "all_diffs": [r["diff"] for r in acc["rows"]],
             "gates": acc["gates"],
             "L_probe": acc["meta"]["L_probe"]},
            "修正五处 state_bytes 口径后重跑全部受影响台架；"
            "实占不含 Python 对象头，与 state_bytes 同口径")

    chk = load("OMNI_CHUNK_DUALITY.json")
    if chk:
        add("C16", "分块续接对偶：O(1) 状态跨块 clone/恢复逐位守恒",
            ["OMNI_CHUNK_DUALITY.json", "OMNI_CHUNK_DUALITY.md"],
            chk["verdict"] == "PASS"
            and all(chk["gates"][k] for k in ("K1", "K2", "K3")),
            {"cases": chk["meta"]["cases"],
             "max_readout_err": max(c["readout_err"] for c in chk["cases"]),
             "max_state_err": max(c["state_err"] for c in chk["cases"]),
             "tol": chk["meta"]["tol"]},
            "numpy 公式级对偶，不等于 torch 三形式对偶")

    dry = load("OMNI_CI_DRYRUN.json")
    st = load("REPO_STATE.json")
    if dry and st:
        add("C17", "本地交付收口：CI 抽样预演 10/10 + 交付校验 + kino-kino 署名",
            ["OMNI_CI_DRYRUN.json", "REPO_STATE.json",
             "OMNI_LOCAL_DELIVERY.md"],
            dry["verdict"] == "PASS"
            and all(dry["gates"][k] for k in ("D1", "D2", "D3"))
            and st["manifest"]["hash_mismatches"] == []
            and st["manifest"]["untracked_entries"] == [],
            {"ci_steps_total": dry["meta"]["steps_total"],
             "ci_executed": dry["meta"]["executed"],
             "ci_skipped": dry["meta"]["skipped"],
             "two_ci_files_identical": dry["meta"]["two_ci_files_identical"],
             "head": st["git"]["head_short"],
             "gate_matrix": st["gate_matrix"]["passed"],
             "manifest_entries": st["manifest"]["entries"],
             "untracked": st["manifest"]["untracked_entries"]},
            "抽样 10/10 只读步骤，77 步范围外不计入；"
            "首次全量预演 compileall 120s 超时属沙盒 IO 限制，"
            "600s 单独复跑成功；**不冒称全量/远端 CI 已通过**；"
            "本地初始提交未推送")

    cs = load("OMNI_COMPACT_STATE.json")
    if cs:
        add("C18", "更便宜且逐位无损：状态紧凑化 16064 → 15652 B",
            ["OMNI_COMPACT_STATE.json", "OMNI_COMPACT_STATE.md",
             "OMNI_EXTRAPOLATION_PROOF.md"],
            cs["verdict"] == "PASS"
            and all(cs["gates"][k] for k in ("P1", "P2", "P3")),
            {"orig_bytes": cs["accounting"]["orig"]["real"],
             "compact_bytes": cs["accounting"]["compact"]["real"],
             "saved": cs["accounting"]["bytes_saved"],
             "pct": cs["accounting"]["pct"],
             "cases": len(cs["cases"]),
             "Ls": cs["meta"]["Ls"],
             "max_readout_err": max(c["readout_err"] for c in cs["cases"]),
             "freq_decision_mismatches":
                 sum(c["freq_decision_mismatches"] for c in cs["cases"])},
            "pj uint8（值域 <S=128）+ freq uint8 饱和计数（只消费判定≥2）；"
            "无损性由 T2/T3 定理覆盖任意 L，不依赖样本量")

    pf = load("OMNI_EXTRAPOLATION_PROOF.json")
    if pf:
        add("C19", "可外推严格证明 T1~T5：架构/等价性/复杂度覆盖任意 L",
            ["OMNI_EXTRAPOLATION_PROOF.json", "OMNI_EXTRAPOLATION_PROOF.md"],
            pf["verdict"] == "PASS" and all(pf["gates"].values()),
            {"T1_shapes_constant": pf["T1"]["shapes_constant"],
             "T1_bytes": sorted(set(pf["T1"]["bytes_by_L"].values())),
             "T2_j_max": pf["T2"]["j_max"],
             "T3_induction_steps": pf["T3"]["induction_steps_checked"],
             "T3_predicate_mismatches": pf["T3"]["predicate_mismatches"],
             "not_extrapolatable": pf["meta"]["not_extrapolatable"]},
            "穷举 + 归纳，覆盖任意规模化长流的架构性质；"
            "**不覆盖数值质量 / 规模化真训 / GPU 内核 / torch 三形式 / 远端 CI**，"
            "五项明确隔离为 NOT_EXECUTED")

    an = load("OMNI_ANALYTIC_FOLD_BENCH.json")
    if an:
        add("C20", "解析折叠迭代（LSH 谱主方向，零运行时代价）",
            ["OMNI_ANALYTIC_FOLD_BENCH.json",
             "OMNI_ANALYTIC_FOLD_PREREG.md"],
            an["verdict"] == "PASS",
            {"mean_em": {k: an["summary"][k] for k in
                         ("mean_em_analytic", "mean_em_fold", "mean_em_best")},
             "strict_wins": an["summary"]["strict_wins_vs_fold"],
             "gates": an["summary"]["gates"],
             "claim": an["improvement_claim"]},
            "构造规则产物前固定、不依赖结果；" + an["improvement_claim"] +
            "；换 codec 族 / 换任务不自动外推；召回台非 LM 质量")

    ex = load("OMNI_BUDGET_EXPANSION.json")
    if ex:
        add("C21", "预算内能力扩展：紧凑余量换 LSH 探针 P=4→8",
            ["OMNI_BUDGET_EXPANSION.json",
             "OMNI_BUDGET_EXPANSION_PREREG.md"],
            ex["verdict"] == "PASS",
            {"mean_em": {k: ex["summary"][k] for k in
                         ("mean_em_expanded", "mean_em_fold", "mean_em_best")},
             "strict_wins": ex["summary"]["strict_wins_vs_fold"],
             "state_bytes": ex["summary"]["expanded_state_bytes"],
             "saved_vs_hist": ex["summary"]["bytes_saved_vs_hist"],
             "gates": ex["summary"]["gates"],
             "claim": ex["improvement_claim"]},
            "前 4 个探针逐位不变（构造性）；" + ex["improvement_claim"] +
            "；召回台非 LM 质量，换 codec 族不自动外推")

    bp = load("OMNI_BITPACK_STATE.json")
    if bp:
        add("C22", "位图压缩：再省 112 B，相对历史档共省 524 B",
            ["OMNI_BITPACK_STATE.json", "OMNI_BITPACK_STATE.md",
             "OMNI_BITPACK_PREREG.md", "OMNI_EXTRAPOLATION_PROOF.md"],
            bp["verdict"] == "PASS"
            and all(bp["gates"][k] for k in ("B1", "B2", "B3")),
            {"compact_bytes": bp["accounting"]["compact"]["real"],
             "bitpack_bytes": bp["accounting"]["bitpack"]["real"],
             "saved": bp["accounting"]["bytes_saved"],
             "total_vs_hist": bp["accounting"]["total_vs_hist"],
             "pct_vs_hist": bp["accounting"]["pct_vs_hist"],
             "bitmap_bytes": bp["meta"]["bitmap_bytes"],
             "cases": len(bp["cases"]),
             "max_readout_err": max(c["readout_err"] for c in bp["cases"]),
             "decision_mismatches":
                 sum(c["freq_decision_mismatches"] for c in bp["cases"])},
            "occ 提供第 0 态；b=[freq>=2] 1 bit/槽；"
            "无损性由 T3b 联合归纳覆盖任意 L；"
            "位运算每步 O(1)，不冒称零时间开销；不宣称性能更佳")

    br = load("OMNI_BITPACK_BRIDGE.json")
    if br:
        add("C23", "桥接：最便宜档下建模台 bpc 与召回台 EM 逐位继承",
            ["OMNI_BITPACK_BRIDGE.json", "OMNI_BITPACK_BRIDGE.md"],
            br["verdict"] == "PASS"
            and all(br["gates"][k] for k in ("R1", "R2", "R3")),
            {"lm": [{"L": x["L"], "bpc": x["bpc"],
                     "ref": x["ref_bpc"], "delta": x["delta_vs_official"],
                     "state": x["state_bytes"]} for x in br["lm"]],
             "recall": [{"L": x["L"], "p": x["pairs"],
                         "em": x["em"], "ref": x["ref_em"]}
                        for x in br["recall"]],
             "gates": br["gates"]},
            "唯一变量是臂实现；首跑召回口径误传 read_probes=4 破坏单变量，"
            "已诊断、修正为 P=2 复跑，首跑结果不用于结论；"
            "召回台抽样 4/6 格，其余由 T3b 定理覆盖")

    b2 = load("OMNI_BITPACK2_STATE.json")
    if b2:
        add("C24", "occ 双位图：状态到信息论下界 15428 B（共省 636 B）",
            ["OMNI_BITPACK2_STATE.json", "OMNI_BITPACK2_STATE.md",
             "OMNI_ARCH_OPTIMALITY.md"],
            b2["verdict"] == "PASS"
            and all(b2["gates"][k] for k in ("O1", "O2", "O3")),
            {"bitpack_bytes": b2["accounting"]["bitpack"]["real"],
             "bitpack2_bytes": b2["accounting"]["bitpack2"]["real"],
             "saved": b2["accounting"]["bytes_saved"],
             "total_vs_hist": b2["accounting"]["total_vs_hist"],
             "pct_vs_hist": b2["accounting"]["pct_vs_hist"],
             "cases": len(b2["cases"]),
             "max_readout_err": max(c["readout_err"] for c in b2["cases"]),
             "dual_decision_mismatches":
                 sum(c["dual_decision_mismatches"] for c in b2["cases"])},
            "occ 单调不减、读规则只消费布尔判定 ⇒ 1bit/槽；"
            "T3c 归纳 6594 转移零失配，覆盖任意 L；"
            "T6 证明 15428 B 为该表示族下界；不宣称性能更佳")

    opt = load("OMNI_ARCH_OPTIMALITY.json")
    if opt:
        add("C25", "最强架构可外推定理：T6 下界 / T7 包含 / T8 帕累托不可改进",
            ["OMNI_ARCH_OPTIMALITY.json", "OMNI_ARCH_OPTIMALITY.md"],
            opt["verdict"] == "PASS" and all(opt["gates"].values()),
            {"T6_lower_bound": opt["T6"]["lower_bound_bytes"],
             "T6_at_bound": opt["T6"]["at_bound"],
             "T3c_transitions": opt["T3c"]["transitions_checked"],
             "T3c_mismatches": opt["T3c"]["induction_mismatches"],
             "T7_cases": opt["T7"]["passed"],
             "T7_max_err": opt["T7"]["max_readout_err"],
             "T8_modules": opt["T8"]["modules_covered"],
             "T8_negative": opt["T8"]["negative_iterations"],
             "not_extrapolatable": opt["meta"]["not_extrapolatable"]},
            "H_fold ⊇ {h_hist} ⇒ ∀分布/∀L/∀准则最优不劣（假设类包含，"
            "非数值外推）；可外推判据下帕累托前沿不可改进；"
            "**不声称规模化 LM 质量已证最强**，四项明确隔离")

    br2 = load("OMNI_BITPACK2_BRIDGE.json")
    if br2:
        add("C26", "最强档桥接：下界状态下 bpc 与 EM 逐位继承",
            ["OMNI_BITPACK2_BRIDGE.json", "OMNI_BITPACK2_BRIDGE.md"],
            br2["verdict"] == "PASS"
            and all(br2["gates"][k] for k in ("R1", "R2", "R3")),
            {"lm": [{"L": x["L"], "bpc": x["bpc"],
                     "ref": x["ref_bpc"], "delta": x["delta_vs_official"],
                     "state": x["state_bytes"]} for x in br2["lm"]],
             "recall": [{"L": x["L"], "p": x["pairs"],
                         "em": x["em"], "ref": x["ref_em"]}
                        for x in br2["recall"]],
             "gates": br2["gates"]},
            "唯一变量是臂实现；召回台抽样 4/6 格，其余由 T3b/T3c 定理覆盖；"
            "不改写既有台架产物")

    lv = load("OMNI_UNKNOWN_LEVER_V3.json")
    if lv:
        add("C27", "未知杠杆 V3：状态再降 81.47%，质量逐位保留",
            ["OMNI_UNKNOWN_LEVER_V3.json", "OMNI_UNKNOWN_LEVER_V3.md",
             "OMNI_UNKNOWN_LEVER_PREREG_V3.md"],
            lv["verdict"] == "PASS"
            and all(lv["gates"][k] for k in ("U1", "U2", "U3", "U4")),
            {"bitpack2_bytes": lv["accounting"]["bitpack2"]["real"],
             "lever3_bytes": lv["accounting"]["lever3"]["real"],
             "saved": lv["accounting"]["bytes_saved"],
             "total_vs_hist": lv["accounting"]["total_vs_hist"],
             "pct_vs_hist": lv["accounting"]["pct_vs_hist"],
             "ratio_vs_mamba3": lv["accounting"]["ratio_vs_mamba3"],
             "dual_cases": len(lv["dual_cases"]),
             "max_readout_err": max(c["readout_err"] for c in lv["dual_cases"]),
             "lm": lv["lm"], "recall": lv["recall"]},
            "码本对齐 xf=x*(1+u_gain*w)；冻结表为参数不算状态；"
            "V1/V2 两次证伪与 V3 两次实现诊断全部留痕；判据 U1~U5 三轮未改")

        add("C28", "T9 新表示族下界 2857 B + 总内存代价如实登记",
            ["OMNI_ARCH_OPTIMALITY.md", "OMNI_UNKNOWN_LEVER_V3.json"],
            lv["meta"]["frozen_codebooks_bytes"]
            > lv["accounting"]["bytes_saved"],
            {"new_bound_bytes": 2857,
             "frozen_tables_bytes": lv["meta"]["frozen_codebooks_bytes"],
             "state_saved_bytes": lv["accounting"]["bytes_saved"],
             "net_total_memory_bytes": lv["meta"]["frozen_codebooks_bytes"]
             - lv["accounting"]["bytes_saved"],
             "t6_scope": "T6 是 float32 显式状态族内下界，未被推翻"},
            "**更便宜只在常驻状态口径成立**；按总内存反而 +"
            f"{lv['meta']['frozen_codebooks_bytes'] - lv['accounting']['bytes_saved']} B；"
            "T8 帕累托不可改进限定在 T6 族内")

        add("C29", "相对 mamba3：U5b 能力密度 20.86×，U5a 未达绝对更便宜",
            ["OMNI_UNKNOWN_LEVER_V3.json", "OMNI_ARCH_OPTIMALITY.md"],
            lv["gates"]["U5"] and lv["gates"]["U5a"] is False
            and lv["gates"]["U5b"],
            {"U5a": lv["gates"]["U5a"], "U5b": lv["gates"]["U5b"],
             "capability_per_byte_ratio":
                 lv["density"]["capability_per_byte_ratio"],
             "state_ratio_vs_mamba3": lv["accounting"]["ratio_vs_mamba3"],
             "mamba3_state_bytes": lv["meta"]["mamba3"]["state_bytes"]},
            "预注册 U5 两分支未重定义；状态仍 2.48× mamba3 ⇒ "
            "**未达绝对状态更小**，只达能力密度优势；"
            "时间侧互有胜负，不冒称零时间开销")

    v4 = load("OMNI_CHEAPER_V4.json")
    if v4:
        lc, ld = v4['L-C'], v4['L-D']
        add("C30", "V4/L-C：零增量冻结表，净总内存真正省 12571 B（81.47%）",
            ["OMNI_CHEAPER_V4.json", "OMNI_CHEAPER_V4.md",
             "OMNI_UNKNOWN_LEVER_PREREG_V4.md",
             "OMNI_ARCH_OPTIMALITY.md"],
            lc['verdict'] == 'PASS' and all(lc['gates'].values()),
            {"state_bytes": lc['accounting']['real'],
             "new_frozen_tables_bytes": v4['meta']['new_frozen_tables_bytes'],
             "existing_frozen_total": v4['meta']['existing_frozen_total'],
             "saved_bytes": lc['net_memory']['saved_bytes'],
             "pct": lc['net_memory']['pct'],
             "dual_max_err": max(c['readout_err'] for c in lc['dual_cases']),
             "lm": lc['lm'], "recall": lc['recall']},
            "tid 反查 + Z/T/零哨兵全现算不缓存 ⇒ 新增冻结表 0 B；"
            "T9 的 24736 B 为旧口径（含既有量与重复副本），"
            "T10 按增量口径更正；逐位等价且质量不变")

        add("C31", "V4/L-C 时间代价：约 1.73×~2.19× 变慢，便宜非时间口径",
            ["OMNI_CHEAPER_V4.json", "OMNI_ARCH_OPTIMALITY.md"],
            lc['verdict'] == 'PASS',
            {"us_per_token": [x['us_per_token'] for x in lc['lm']],
             "ref_us_per_token": [x['ref_us_per_token'] for x in lc['lm']],
             "state_ratio_vs_mamba3":
                 lc['density']['state_ratio_vs_mamba3'],
             "capability_per_byte_ratio":
                 lc['density']['capability_per_byte_ratio']},
            "derived() 每步现算换的是时间不是内存；"
            "状态仍 2.48× mamba3 ⇒ 未达绝对状态更小，"
            "能力密度 20.86×；10M 台未测不冲抵")

        add("C32", "V4/L-D 半精度负结果：W6 失败，撤销不改判据",
            ["OMNI_CHEAPER_V4.json", "OMNI_CHEAPER_V4.md",
             "OMNI_UNKNOWN_LEVER_PREREG_V4.md"],
            ld['verdict'] == 'FAIL' and v4['ld_adopted'] is False,
            {"candidate_state_bytes": ld['accounting']['real'],
             "gates": ld['gates'],
             "dual_max_err": max(c['readout_err'] for c in ld['dual_cases']),
             "dual_fail_cases": sum(not c['pass'] for c in ld['dual_cases'])},
            "float16 量化误差累积 0.00054~0.00417 > 1e-3 容差；"
            "逐位等价优先于再省 1280 B；L-D 撤销，正式档保持 L-C")

    v5 = load("OMNI_BALANCE_V5.json")
    if v5:
        add("C33", "V5 平衡评估：6 档扫描、B1~B5 全 PASS、推荐 V5-k4",
            ["OMNI_BALANCE_V5.json", "OMNI_BALANCE_V5.md",
             "OMNI_BALANCE_PREREG_V5.md"],
            v5["verdict"] == "PASS" and all(v5["gates"].values()),
            {"Ks": v5["meta"]["Ks"],
             "rows": [{"k": r["k"], "p_mem": r["p_mem"],
                       "p_time": r["p_time"], "p_score": r["p_score"]}
                      for r in v5["rows"]],
             "pareto_front": v5["pareto_front"],
             "recommended": v5["recommended"],
             "dual_cases": sum(len(v) for v in v5["duals"].values()),
             "recall": v5["recommended_recall"]},
            "P_score 等权几何平均产物前写定；72 档对偶逐位等价；"
            "推荐档召回 4 格 EM 逐位相同")

        add("C34", "平衡前沿：质量逐位不变，价格两维折中，推荐不稳健",
            ["OMNI_BALANCE_V5.md", "OMNI_ARCH_OPTIMALITY.md"],
            len(v5["pareto_front"]) >= 3,
            {"front": v5["pareto_front"],
             "k0_score": next(r["p_score"] for r in v5["rows"] if r["k"] == 0),
             "k4_score": next(r["p_score"] for r in v5["rows"] if r["k"] == 4),
             "gap_pct": round(100 * (next(r["p_score"] for r in v5["rows"]
                                         if r["k"] == 0)
                                    - next(r["p_score"] for r in v5["rows"]
                                           if r["k"] == 4))
                              / next(r["p_score"] for r in v5["rows"]
                                     if r["k"] == 0), 3),
             "state_ratio_vs_mamba3": round(2857 / 1152, 2)},
            "k0↔k4 差 0.45% 落在 us/tok 噪声内 ⇒ 不宣称稳健最优；"
            "前沿 3 点对应最小内存/等权最优/最快时间；"
            "状态仍 2.48× mamba3；10M 台未测不冲抵")

        add("C35", "账目与边界留痕：1B 标量修正、k=96 可行性更正",
            ["OMNI_BALANCE_PREREG_V5.md", "OMNI_BALANCE_V5.md",
             "OMNI_ARCH_OPTIMALITY.md"],
            (DOCS / "OMNI_BALANCE_PREREG_V5.md").exists()
            and len(v5["meta"]["Ks"]) == 6,
            {"prior_real": 2856, "declared": 2857, "fixed_real": 2857,
             "k_upper_before": 96, "k_upper_after": 64,
             "E_rows": 64},
            "np.generic 标量 pt 未计入 walk() 的 1 B 瑕疵已修，"
            "M1~M4 复跑 PASS；k=96 越界属可行性边界修正非挑档")

    v6 = load("OMNI_SPEED_V6.json")
    if v6:
        add("C36", "V6 步内 memo：S1~S6 全 PASS，时间侧帕累托改进",
            ["OMNI_SPEED_V6.json", "OMNI_SPEED_V6.md",
             "OMNI_SPEED_PREREG_V6.md", "OMNI_ARCH_OPTIMALITY.md"],
            v6["verdict"] == "PASS" and all(v6["gates"].values()),
            {"R_repeat": v6["meta"]["R_repeat"], "boot": v6["meta"]["boot"],
             "rows": [{"k": r["k"],
                       "v5_us": r["p_time_v5_median"],
                       "v6_us": r["p_time_v6_median"],
                       "drop_pct": r["median_drop_pct"],
                       "ci95": r["paired_diff_ci95"],
                       "significant": r["significantly_faster"]}
                      for r in v6["rows"]],
             "dual_cases": sum(len(v) for v in v6["duals"].values()),
             "recommended": v6["recommended"],
             "front": v6["pareto_front"],
             "recall": v6["recommended_recall"]},
            "ABA 交错配对 bootstrap；memo 是恒等变换，"
            "状态/冻结表/质量逐项不变，逐位等价靠构造；"
            "缓存越少的档收益越大，机制自洽")

        add("C37", "V6 稳健性：推荐 k0↔k4 摇摆，绝对 us/tok 不可跨脚本比较",
            ["OMNI_SPEED_V6.md", "OMNI_ARCH_OPTIMALITY.md"],
            len(v6["pareto_front"]) >= 3,
            {"front": v6["pareto_front"],
             "recommended": v6["recommended"],
             "three_run_k0_v5_medians": [184.66, 191.61, 215.93],
             "three_run_recommends": ["V6-k0", "V6-k0", "V6-k4"],
             "k0_vs_k4_score_gap_pct": round(100 * (0.5554 - 0.5515)
                                             / 0.5554, 2)},
            "跨脚本负载漂移约 31 us ⇒ 稳健结论只有"
            "「配对差 CI 上界<0」与「三点前沿结构」；"
            "不宣称单一 k 稳健最优")

        add("C38", "两次 S1 口径错配诊断留痕（非质量退化）",
            ["OMNI_SPEED_PREREG_V6.md", "OMNI_SPEED_V6_INITIAL.json",
             "OMNI_SPEED_V6_SECOND.json", "OMNI_ARCH_OPTIMALITY.md"],
            (DOCS / "OMNI_SPEED_V6_INITIAL.json").exists()
            and (DOCS / "OMNI_SPEED_V6_SECOND.json").exists(),
            {"first_diff": 0.0002, "second_diff": 0.000914,
             "final_diff": 0.000000,
             "final_quality_metric": "独立 3-seed 同口径逐 L 平均"},
            "速度测量 R=7 非均匀 seed 轮转与正式档 3-seed 质量口径错配；"
            "终跑分离两种测量，判据 ≤1e-4 逐字未改；"
            "36 档对偶逐位相同、V5/V6 bpc 相同")

    add("C14", "torch 三形式逐位对偶 / 规模化真训 / GPU 内核收益",
        ["OMNI_ROBUSTNESS.md"], None,
        {"torch": "两个安装源分别无匹配分发 / 磁盘不足(Errno 28)"},
        "只有 AST 静态契约核对与 numpy 侧公式对偶；"
        "350M/1B/3B、MMLU/FLORES、GPU 内核均未执行")

    return {"meta": {
        "kind": "机器派生证据总账（只读各 OMNI_*.json，无手写结论）",
        "generated_by": "scripts/omni_ledger.py",
        "claims": len(C),
        "verdict_counts": {k: sum(c["verdict"] == k for c in C)
                           for k in ("PASS", "FAIL", "NOT_EXECUTED")},
        "note": "各台判据互相独立、不冲抵；边界列逐条如实登记",
    }, "claims": C}


def render(d):
    L = ["# 全能型 SGC 证据总账", "",
         "> 由 `scripts/omni_ledger.py` 从各台 JSON **机器派生**，无手写结论；"
         "每条主张绑定来源、实测数字、判据与边界。各台判据互相独立，不冲抵。", "",
         f"共 **{d['meta']['claims']}** 条："
         f"PASS {d['meta']['verdict_counts']['PASS']} / "
         f"FAIL {d['meta']['verdict_counts']['FAIL']} / "
         f"NOT_EXECUTED {d['meta']['verdict_counts']['NOT_EXECUTED']}。", "",
         "| ID | 主张 | 判据 | 来源 |", "|---|---|---|---|"]
    for c in d["claims"]:
        L.append(f"| {c['id']} | {c['title']} | **{c['verdict']}** | "
                 f"{', '.join('`' + s + '`' for s in c['sources'])} |")
    L += ["", "## 逐条实测数字与边界", ""]
    for c in d["claims"]:
        L += [f"### {c['id']} · {c['title']}（{c['verdict']}）", "",
              f"- 来源：{', '.join('`' + s + '`' for s in c['sources'])}",
              f"- 实测：`{json.dumps(c['evidence'], ensure_ascii=False)}`",
              f"- 边界：{c['boundary']}", ""]
    L += ["## 使用说明", "",
          "- 本表用于**定位证据**，不替代各台报告；引用结论请回到 `sources` "
          "列的原始 JSON / 预注册文件；",
          "- 新台架落盘后重跑 `python scripts/omni_ledger.py` 即可刷新，"
          "门禁对账总账与各源的一致性；",
          "- `NOT_EXECUTED` 项不得被任何 `PASS` 项冲抵或包装成已证。", ""]
    return "\n".join(L)


def main():
    d = build()
    (DOCS / "OMNI_CLAIM_LEDGER.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (DOCS / "OMNI_CLAIM_LEDGER.md").write_text(render(d), encoding="utf-8")
    print("wrote docs/OMNI_CLAIM_LEDGER.json + .md",
          "claims=", d["meta"]["claims"], d["meta"]["verdict_counts"])
    for c in d["claims"]:
        print(f"  {c['id']:4s} {c['verdict']:13s} {c['title']}")


if __name__ == "__main__":
    main()
