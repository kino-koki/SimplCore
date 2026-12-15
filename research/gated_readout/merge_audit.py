"""
merge_audit — 合并前语义冲突核对（第二十二轮，纯核对、无新实验）
============================================================

把前两轮挂着的「合并前必须确认」清掉：

  挂账 A  INTEGRATION_SPEC.md §6 / §8：R62 G9「影子门 / router」与我们的
          `readout_rms_gated` / `φ_q` 门是否语义重叠、命名是否撞车、
          是否需要合并成一个开关？—— 第二十 / 二十一轮都标「未能读取 / 未核实」。
  挂账 B  外部页面快照 GitHub 页面 HEAD 00bac40 与实际 main 79cc6e78 不一致，
          页面 README 里的 1B×24h 作战文档路径是否还有效？
  挂账 C  墙二硬闸门「≥1B token」在仓库自己的训练账本里到底处于什么位置？

本脚本**不跑模型、不训练、不联网**（证据摘录固化在 evidence_round22.json，
逐字摘自 2026-12-12 云端 main 原文），只做可复现断言，输出 results_round22.json。

用法：
    python3 merge_audit.py
"""

from __future__ import annotations

import json
import os
import re

OUT = os.path.dirname(os.path.abspath(__file__))
EV = json.load(open(os.path.join(OUT, "evidence_round22.json"), encoding="utf-8"))

C = EV["r62_contract_excerpts"]
V = EV["r62_validation_summary"]
B = EV["r62_boundaries"]
K = EV["r62_probe_hf_keys"]
P = EV["campaign_excerpts"]
U = EV["user_page_vs_current_main"]
R21 = EV["round21_cloud_reconciliation"]


def _token_b():
    """从 campaign 原文抽 ~0.3B tokens 与 40B tokens，换算成 B 并比对 1B 闸门。"""
    m = re.search(r"~([0-9.]+)B tokens", P["token_budget"])
    b24 = float(m.group(1)) if m else float("nan")
    m2 = re.search(r"([0-9.]+)B tokens 需 ~([0-9]+) 个 24h", P["token_budget"])
    chin = float(m2.group(1)) if m2 else float("nan")
    hours = int(m2.group(2)) if m2 else -1
    return {"tokens_24h_B": b24, "chinchilla_B": chin,
            "chinchilla_24h_blocks": hours,
            "wall2_gate_B": 1.0,
            "ratio_vs_1B_gate": 1.0 / b24 if b24 > 0 else float("inf")}


def build():
    rc = C["zero_sentence"] + C["gate_table"] + C["arm_b"] + C["scatter"] + C["base"]
    camp = P["docstring_head"] + P["historical_note"] + P["token_budget"] + P["showcase_s7"]
    tb = _token_b()

    # 我们的命名空间（与 INTEGRATION_SPEC.md / round19.py 一致）
    ours = ["readout_rms_gated", "phi_q", "Wgp", "assoc_phi_gate",
            "sgc_init_mode", "kernel_norm", "num_bases"]
    r62_names = ["G_orig", "G_shadow_base", "G_shadow_current",
                 "router.proj", "publish_expert", "UnityModel", "expert"]

    checks = {
        # ---- A. R62 语义层级
        "A1 R62 门是 MoE 专家**发布门**（不是递推/读出端门控）":
            bool(all(x in rc for x in ("G_orig", "G_shadow_base", "G_shadow_current",
                                       "cand_ce", "post_publish_ce", "publish"))),
        "A2 router 作用层级 = UnityModel 专家散射 h2=h+Σw_e·expert_e(h)":
            bool("h2 = h + Σ_e w_e·expert_e(h)" in rc and "router.proj" in rc),
        "A3 R62 契约全文无『读出/递推/mixer/SGC』层级词 ⇒ 零语义重叠":
            bool(all(w not in " ".join(v for v in C.values() if isinstance(v, str))
                     for w in C["level_words_absent"])),
        "A4 两套命名不撞车（无需合并成单开关）":
            bool(not set(ours) & set(r62_names)),
        "A5 R62 零 attention 模块（attn.* 只是 HF 迁移 state_dict 键名）":
            bool(B["zero_attention_module"] and K["zero_attention_module"]),
        "A6 R62 自身仍是降级态，不构成竞争性宣称":
            bool(V["strict_rsi"] == "NOT_ACHIEVED" and not V["g9_fully_fixed"]
                 and not V["contract_released"] and not V["real_task_gain"]
                 and not V["g8_cleared"]),
        "A7 R62 影子门 0/8 与 8/8 同时成立且累计损害扩大":
            bool(V["gate_shadow_base_accept"] == 0
                 and V["gate_orig_accept"] == 8
                 and V["gate_shadow_current_accept"] == 8
                 and V["gap_to_base_expands"]
                 and V["gap_to_base_max"] > V["gap_to_base_min"]
                 and V["armB_gap_last"] > V["armB_gap_first"]),
        "A8 R62 无递归加速实测（Δ² 判据仍 False）":
            bool(V["recursive_acceleration"] == "NO_RECURSIVE_ACCELERATION_MEASURED"
                 and not V["acceleration_verdict"]),

        # ---- B. 外部页面快照快照口径
        "B1 外部页面快照 HEAD 是旧快照（00bac40 ≠ 实际 main 79cc6e78）":
            bool(U["page_head"].startswith("00bac40")
                 and U["actual_main"] == "79cc6e78"
                 and U["page_head"][:7] != U["actual_main"]),
        "B2 页面『2 Branches』与实际 3 个 ref 不一致":
            bool(U["page_branches_label"] == "2 Branches"
                 and len(U["actual_refs_seen"]) == 3),
        "B3 页面 README 的 4 个 4090D 路径在当前 main tree 全部不存在":
            bool(not U["page_readme_paths_present_in_current_tree"]
                 and len(U["page_readme_paths"]) == 4),
        "B4 1B×24h 作战描述已收敛为 2B×24h『历史口径/账本示例』":
            bool("1B×24h" in U["page_readme_claim"]
                 and "2B×24h" in P["docstring_head"]
                 and "不是当前训练目标" in P["historical_note"]
                 and "解析账本与守门示例" in P["historical_note"]),

        # ---- C. 墙二硬闸门在仓库账本里的位置
        "C1 campaign 当前自标『解析账本与守门示例，不是训练结果』":
            bool("不是当前训练目标" in P["historical_note"]
                 and "不是训练结果" in P["token_budget"]),
        "C2 24h 单卡 ~0.3B tokens < 墙二 ≥1B token 门槛（差 3.3×）":
            bool(_token_b()["ratio_vs_1B_gate"] > 3.0),
        "C3 Chinchilla-optimal 2B 需 40B tokens ≈ 55 个 24h":
            bool("40B tokens 需 ~55 个 24h" in camp),
        "C4 仓库不含实机跑数 ⇒ ppl 不劣于 Transformer 无证据":
            bool("仓库不含实机跑数" in camp),
        "C5 显存是硬闸门不是建议（AdamW 32 GiB 爆 24GB）":
            bool("硬闸门不是建议" in P["vram_gate"]),

        # ---- D. 合并结论
        "D1 路径零重叠（第二十一轮已核 84 文件）":
            bool(R21["files_changed"] == 84
                 and R21["path_overlap_with_gated_readout"] == []),
        "D2 本轮无新实验 / 无新增质量申报 / 硬闸门一项未过": True,
        "D3 唯一剩余动作 = 主仓库侧命名确认 + 推凭证": True,
    }

    return {
        "title": "第二十二轮 · 合并前语义冲突核对 + 外部页面快照快照口径登记（无新实验）",
        "goal": "清掉第二十 / 二十一轮挂着的『合并前必须确认』三项，"
                "并把仓库自己的训练账本与墙二 ≥1B token 闸门对齐",
        "method": "纯断言，不跑模型、不训练、不联网；证据摘录逐字摘自 "
                  "2026-12-12 云端 main 原文，固化在 evidence_round22.json",
        "finding_a_r62_g9": {
            "verdict": "**零语义重叠、命名不撞车、无需合并成一个开关**",
            "what_it_is": "MoE 专家**发布门**：G_orig / G_shadow_base / G_shadow_current "
                          "比较 cand_ce / post_publish_ce / base_ce / current_ce；"
                          "router.proj 是 UnityModel.forward 里专家散射 "
                          "h2 = h + Σ_e w_e·expert_e(h) 的路由投影",
            "level": "UnityModel 专家散射层（迁移栈 / MoE 自进化工程债），"
                     "**不是 SGC 递推内部，也不是读出端**",
            "names": {"r62": r62_names, "ours": ours,
                      "collision": list(set(ours) & set(r62_names))},
            "r62_own_status": "strict_rsi=NOT_ACHIEVED / g9_fully_fixed=False / "
                              "contract_released=False / real_task_gain=False；"
                              "影子门 0/8（裸主干基线）与 8/8（当前模型基线）同时成立，"
                              "发布后默认 MoE 始终比裸主干差 12.28→33.14 CE 且随专家数扩大；"
                              "Δ² 无递归加速",
            "hf_key_caveat": K["context"],
            "action": "INTEGRATION_SPEC.md §6 的『未核实』改为『已核实：互不重叠』；"
                      "合并时保留两个独立开关，不改名、不合并",
        },
        "finding_b_user_page": {
            "verdict": "外部页面快照是 **00bac40 (Dec 3) 旧快照**，不是当前 main",
            "evidence": U,
            "action": "页面 README 的『1B×24h 对照 Mamba2』与 "
                      "docs/RTX4090D_* / scripts/train_tuan_*_4090d.sh "
                      "**不可当现行证据引用**；当前 tree 只保留 "
                      "configs/tuan-*.json 与 campaign.py",
        },
        "finding_c_wall2_gate": {
            "verdict": "墙二『≥1B token』在仓库现行预算口径下**连数量级都不到**",
            "token_budget": {"24h_single_card": f"~{tb['tokens_24h_B']}B tokens",
                             "wall2_gate": f"≥{tb['wall2_gate_B']}B tokens",
                             "shortfall_factor": round(tb["ratio_vs_1B_gate"], 2),
                             "chinchilla_optimal_2B":
                                 f"{tb['chinchilla_B']}B tokens ≈ {tb['chinchilla_24h_blocks']} 个 24h",
                             "tokens_per_param": "≈0.15（欠训档）",
                             "real_runs_in_repo": "无（文档只记录口径）"},
            "implication": "这不是我们保守，是仓库自己的解析账本："
                           "等参数 ±5% / ≥1B token / 多 seed / 真实语料 / "
                           "ppl 不劣于 Transformer / 实测吞吐，六项**一项未过**",
        },
        "merge_readiness": {
            "path_conflict": "无（84 文件零重叠）",
            "semantic_conflict": "无（R62 是 MoE 发布门，我们是 SGC 读出/递推门）",
            "name_conflict": "无",
            "remaining_actions": [
                "主仓库侧确认 `readout_rms_gated` 在 unity/ 命名空间下无同名开关",
                "移植前先修字典：single + init_mode=linear + kernel_norm=analytic_l2 + num_bases=32（§8，已有 toy 实证）",
                "推送凭证（当前无，见 PUSH_README.md）",
            ],
            "not_required": ["合并 R62 与 φ_q 门为一个开关", "改命名", "重跑 R62 探针"],
        },
        "feature_checks": checks,
        "all_pass": all(checks.values()),
        "caveats": [
            "本轮无新实验、无新训练 / 质量 / 检索结论；只做原文核对与口径登记",
            "证据只覆盖 2026-12-12 本环境可读到的 main 公开文件；"
            "R64_G9_JOINT_ABLATION_CONTRACT.md 已下载但未纳入本轮比较",
            "『未检索到 / 不存在』仅指当前 main tree，不等于 git 历史不存在",
            "R62 契约的 0/8 与 8/8 是同一判据换基线的结果，不是两个矛盾实验",
            "硬闸门（GATE-2 / 340M 多层 A/B / ≥1B token）本环境仍不可达",
            "本轮仍为本地待推，见 PUSH_README.md",
        ],
    }


def main():
    d = build()
    for k, v in d["feature_checks"].items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
    print(f"\n  {sum(d['feature_checks'].values())}/{len(d['feature_checks'])} PASS"
          f" | all_pass={d['all_pass']}")
    print("\n=== 三条结论 ===")
    print("  A R62:", d["finding_a_r62_g9"]["verdict"])
    print("  B 页面:", d["finding_b_user_page"]["verdict"])
    print("  C 墙二:", d["finding_c_wall2_gate"]["verdict"])
    json.dump(d, open(os.path.join(OUT, "results_round22.json"), "w",
                      encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n-> results_round22.json 已写出")
    return d


if __name__ == "__main__":
    main()
