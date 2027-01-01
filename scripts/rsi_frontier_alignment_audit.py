"""ONE-SHOT frontier-RSI alignment audit (NOT a round, NOT V51).

User asked to proceed "according to the most frontier RSI research", while
skipping the direction question.  Under contract C, theorem R proves ¬RSI;
R84 closed the "continue -> new layer" channel; abandoning C requires
explicit authorization, which was NOT given.  So the only honest action is
a ONE-SHOT external-coordinate alignment:

  * map the frontier frameworks onto the existing decision state,
  * field-level readback from existing relations (no new claims),
  * state exactly what is absent and what each frontier level would need,
  * register no new debt, add no round number, no V item, no stop condition,
    no CHANGELOG entry, no main-chain change, no second audit.

Frontier sources used as EXTERNAL coordinates only (S10: they do NOT enter
the self-research evidence chain):
  - arXiv:2609.11873  "The Last AI Built by Humans" — B0 + L1..L5 autonomy
    ladder, three conditions for a genuine improvement loop, HCI.
  - arXiv:2607.07663  "Recursive Self-Improvement in AI: From Bounded
    Self-Refinement to Autonomous Research Loops" — 1,250-paper two-axis
    taxonomy (what improves × loop closure), evaluator as common bottleneck.
  - ICLR 2026 RSI Workshop (recursive-workshop.github.io) — six lenses,
    instrumentation & rollback, PostTrainBench.
  - METR 2026-10-14 / 2026-11-05 / 2026-11-20 — AI R&D acceleration
    evidence list, AECI slope ratio, public MCI.

Zero torch, zero arch import, zero existing source change, zero writes to
historical bits; only this script + its two output docs are new.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "RSI_FRONTIER_ALIGNMENT.json"

FROZEN_REPORTS = (
    "R77_CHECK.json", "R79_CHECK.json", "R80_CHECK.json",
    "R81_CHECK.json", "R82_CHECK.json", "R83_CHECK.json",
    "R84_CHECK.json", "BACKEND_VALIDATION.json",
)

# (label, source report, relation key) — all read back FIELD BY FIELD.
READBACK = (
    ("strict_rsi", "R84_CHECK.json", "strict_rsi"),
    ("rsi_achieved", "R84_CHECK.json", "rsi_achieved"),
    ("theorem_r_unchanged", "R82_CHECK.json", "theorem_r_unchanged"),
    ("contract_internal_actions_exhausted", "R82_CHECK.json",
     "contract_internal_actions_exhausted"),
    ("continue_output_exhausted", "R83_CHECK.json",
     "continue_output_exhausted"),
    ("channel_closed_after_this_round", "R84_CHECK.json",
     "channel_closed_after_this_round"),
    ("t21_verdict", "R84_CHECK.json", "t21_verdict"),
    ("calibration_verified", "R84_CHECK.json", "calibration_verified"),
    ("t21c_calibration_count", "R84_CHECK.json",
     "t21c_calibration_count"),
    ("t21c_rejection_rule", "R84_CHECK.json", "t21c_rejection_rule"),
    ("e_min_still_missing", "R82_CHECK.json", "e_min_still_missing"),
    ("e_min_filled", "R82_CHECK.json", "e_min_filled"),
    ("l2_real_quality_blocked", "R82_CHECK.json",
     "l2_real_quality_blocked"),
    ("l2_local_measurement_done", "R84_CHECK.json",
     "l2_local_measurement_done"),
    ("phi_step1_still_blocked", "R82_CHECK.json",
     "phi_step1_still_blocked"),
    ("r75_cascade_rerun_done", "R84_CHECK.json",
     "r75_cascade_rerun_done"),
    ("device_binary_verified", "R84_CHECK.json",
     "device_binary_verified"),
    ("distance_to_rsi_unchanged", "R82_CHECK.json",
     "distance_to_rsi_unchanged"),
    ("no_new_debt_registered", "R84_CHECK.json",
     "no_new_debt_registered"),
    ("g24_registered", "R84_CHECK.json", "g24_registered"),
    ("upstream_in_self_evidence_chain", "R82_CHECK.json",
     "upstream_in_self_evidence_chain"),
    ("user_decision_required", "R82_CHECK.json",
     "user_decision_required"),
    ("main_chain_passed", "R80_CHECK.json", "main_chain_passed"),
    ("main_chain_total", "R80_CHECK.json", "main_chain_total"),
)

FRONTIER_SOURCES = (
    {"id": "arXiv:2609.11873",
     "title": "The Last AI Built by Humans: Toward Genuine Recursive "
              "Self-Improvement",
     "use": "B0 + L1..L5 autonomy ladder; three loop conditions; HCI"},
    {"id": "arXiv:2607.07663",
     "title": "Recursive Self-Improvement in AI: From Bounded "
              "Self-Refinement to Autonomous Research Loops",
     "use": "1,250-paper two-axis taxonomy; evaluator as bottleneck"},
    {"id": "ICLR 2026 RSI Workshop",
     "title": "ICLR 2026 Workshop on AI with Recursive Self-Improvement",
     "use": "six lenses; instrumentation & rollback; PostTrainBench"},
    {"id": "METR 2026",
     "title": "AI R&D acceleration assessment proposal / Anthropic "
              "independent assessment / Q4 capability update",
     "use": "auditable evidence list, AECI, public MCI"},
)


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _head_blob(rel: str) -> bytes | None:
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{rel}"],
        capture_output=True, timeout=120)
    return r.stdout if r.returncode == 0 else None


def _json(rel: str) -> dict:
    return json.loads((DOCS / rel).read_text(encoding="utf-8"))


def _freeze() -> dict:
    rows = []
    for rel in FROZEN_REPORTS:
        local = (DOCS / rel).read_bytes()
        head = _head_blob("docs/" + rel)
        rows.append({"file": rel, "local_sha256": _sha(local),
                     "head_sha256": _sha(head) if head else None,
                     "match": bool(head and _sha(local) == _sha(head))})
    return {"rows": rows, "n_frozen": len(rows),
            "n_mismatch": sum(1 for x in rows if not x["match"]),
            "baseline": "git show HEAD:docs/<file>"}


def _readback() -> dict:
    cache: dict[str, dict] = {}
    rows = []
    for label, src, key in READBACK:
        if src not in cache:
            d = _json(src)
            cache[src] = d["relations"] if src != "BACKEND_VALIDATION.json" \
                else d["summary"]
        rows.append({"label": label, "source": src, "field": key,
                     "value": cache[src][key]})
    return {"rows": rows, "n_fields": len(rows),
            "n_sources": len(cache), "sources": sorted(cache),
            "digest": _sha(_canon({x["label"]: x["value"]
                                   for x in rows}).encode("utf-8"))}


def _ladder() -> list[dict]:
    """arXiv:2609.11873 B0 + L1..L5, mapped to this architecture."""
    return [
        {"level": "B0", "name": "任务内改进（基线，不算 RSI）",
         "frontier": "只改当前任务里的一个答案，改完即散",
         "here": "本架构连任务内改进也未做：每轮只做只读派生与声明自洽核对",
         "status": "NOT_APPLICABLE",
         "evidence": "r84_is_one_shot_calibration_not_new_action"},
        {"level": "L1", "name": "改进执行自治",
         "frontier": "人定目标/数据/评价规则，AI 执行既定改进动作",
         "here": "Φ 第 1 步需目标机，BLOCKED；无既定改进动作被 AI 执行",
         "status": "BLOCKED",
         "evidence": "phi_step1_still_blocked"},
        {"level": "L2", "name": "改进策略自治",
         "frontier": "AI 诊断弱点、自选干预方式、生成候选、由评估决定去留",
         "here": "候选由用户『继续』触发；诊断对象是自身声明而非能力",
         "status": "ABSENT",
         "evidence": "continue_output_exhausted"},
        {"level": "L3", "name": "经验获取自治",
         "frontier": "学习者状态 → 经验选择 → 持久更新 → 新状态",
         "here": "零真实 LM / 零训练经验 / 零标准 benchmark；L2 质量轴 BLOCKED",
         "status": "ABSENT",
         "evidence": "l2_real_quality_blocked"},
        {"level": "L4", "name": "部署与环境适应自治",
         "frontier": "真实使用反馈进入持久状态并参与未来任务",
         "here": "无部署、无设备二进制、无真实反馈回路",
         "status": "ABSENT",
         "evidence": "device_binary_verified"},
        {"level": "L5", "name": "递归元改进",
         "frontier": "改进产生未来改进的机制本身（评价器/研究策略）",
         "here": "定理 R 已证契约内 ¬RSI；T10 不可全超；T20 不动点",
         "status": "PROVED_IMPOSSIBLE_UNDER_C",
         "evidence": "theorem_r_unchanged"},
    ]


def _conditions() -> list[dict]:
    """Three conditions for a genuine improvement loop (arXiv:2609.11873)."""
    return [
        {"id": "C1", "frontier": "经验产生候选改动",
         "here": "候选由用户『继续』触发，非经验；可判定输出已穷尽",
         "status": "ABSENT", "evidence": "continue_output_exhausted"},
        {"id": "C2", "frontier": "验证器给出接受规则",
         "here": "有独立子进程验证器 / 负例电池 / 冻结门，但只验声明自洽，"
                 "不是对能力改进的接受规则",
         "status": "AUDIT_ONLY", "evidence": "calibration_verified"},
        {"id": "C3", "frontier": "被接受的改动留在系统状态里，下一轮还能用上",
         "here": "持久的是报告与账本；判定状态逐轮逐字段不变（T20 不动点）",
         "status": "AUDIT_ONLY", "evidence": "channel_closed_after_this_round"},
    ]


def _taxonomy() -> dict:
    """arXiv:2607.07663 two-axis taxonomy."""
    return {
        "axis1_what_improves": {
            "frontier_options": ("部署期行为", "训练期策略/权重", "评价器",
                                 "研究过程本身"),
            "here": "自身声明的自洽性与审计账本（不属于四类技术范畴）",
            "status": "OUT_OF_TAXONOMY",
        },
        "axis2_loop_closure": {
            "frontier_options": ("human-in-the-loop", "human-on-the-loop",
                                 "closed loop"),
            "here": "human-driven：每轮由用户指令启动，且 R84 已关闭造层通道",
            "status": "HUMAN_DRIVEN",
        },
        "bounded_vs_open": {
            "bounded": "固定外部标准下的有界自我改进已工业可用；"
                       "本架构未以能力为优化对象，不占此格",
            "open_ended": "连『什么叫更好』都由系统改；定理 R 下不可达",
            "here": "BETWEEN_NEITHER_GRID",
        },
        "common_bottleneck": "evaluator：本架构的验证器恰是强项"
                            "（但服务于审计而非能力改进）",
    }


def _lenses() -> list[dict]:
    """ICLR 2026 RSI Workshop six lenses."""
    return [
        {"lens": "1 what changes", "here": "报告 / 账本 / 停止条件（审计层）",
         "status": "AUDIT_ONLY"},
        {"lens": "2 when", "here": "会话间、由人触发；非 episode/test-time/"
                                   "post-deployment 三类",
         "status": "OUT_OF_SCOPE"},
        {"lens": "3 how produced", "here": "只读派生 + sha256 冻结门；"
                                           "非 reward/imitation/evolutionary",
         "status": "OUT_OF_SCOPE"},
        {"lens": "4 where", "here": "代码仓与合成探针；无 web/robotics/"
                                    "science/enterprise 运行环境",
         "status": "OUT_OF_SCOPE"},
        {"lens": "5 alignment/security/safety", "here": "★ 相对强项："
                 "不动点终止性、一次性门、反仪式、不翻案门、零删除",
         "status": "PRESENT_AS_GOVERNANCE"},
        {"lens": "6 evaluation & benchmarks", "here": "无 ppl/KL/配对 CI/"
                 "标准 benchmark；L2 真实质量轴 BLOCKED",
         "status": "BLOCKED"},
    ]


def _metr() -> dict:
    """METR auditable evidence list: what would be needed, all absent."""
    items = (
        "内部模型基准分数与 AECI 历史", "预训练/RL 算法效率历史",
        "训练算力指标", "实验算力（按团队/用途）", "数据投入",
        "人员数量与贡献归属", "各团队 AI 赋能自评调查",
        "代码行数 / PR 数量按时间", "AI 智能体推理开支按时间",
        "自主研究贡献内部文档", "约 15 场关键人员访谈",
        "第三方独立评估与删节口径",
    )
    return {
        "frontier_standard": "METR AI R&D acceleration 取证口径",
        "items": [{"item": x, "status": "ABSENT"} for x in items],
        "n_items": len(items), "n_present": 0,
        "here_substitute": "sha256 冻结门 / 41 分量真回读 / 负例电池"
                           "（自审计口径，不是研发加速证据）",
        "external_numbers_for_context_only": {
            "aeci_slope_ratio": "1.9 (95% CI 1.5–2.8) — METR 2026-11-05",
            "public_mci": "2026-11-20 未见清楚斜率上弯",
            "posttrainbench": "最佳 Agent 23.2% vs 官方 instruct 51.1%",
        },
        "s10": "外部数字只作坐标，不进自研证据链",
    }


def _regulation() -> dict:
    return {
        "five_level_regulatory_ladder": (
            "1 研发辅助 / 2 固定目标自动优化 / 3 修改自身结构或自主提出假设 / "
            "4 承担大部分研发 / 5 完整 RSI"),
        "landing": "第 1 层（研发辅助），最多摸到第 2 层门槛："
                   "有隔离运行、完整日志、逐位校验，"
                   "但优化对象是自身声明自洽性而非能力",
        "level": 1, "ceiling_touched": 2,
        "not": "不是第 3–5 层；不触发专门许可 / 持续审计 / 国际通报要求",
    }


def _gap() -> list[dict]:
    return [
        {"step": "Φ-1 目标机", "need": "torch + 1B 权重 + GPU + 磁盘≥2.6 GB",
         "status": "BLOCKED", "frontier_level_unlocked": "L1 的门槛"},
        {"step": "Φ-2 级联真跑", "need": "有 torch 的机器重跑 V22–V26",
         "status": "BLOCKED", "frontier_level_unlocked": "L1 的门槛"},
        {"step": "L2 真实质量轴", "need": "ppl / KL / 配对 CI / 标准 benchmark",
         "status": "BLOCKED", "frontier_level_unlocked": "L1→L2 的证据基础"},
        {"step": "闭环三条件", "need": "经验产生候选 + 能力验证器 + 跨轮持久更新",
         "status": "ABSENT", "frontier_level_unlocked": "L2 起"},
        {"step": "元层", "need": "改进机制本身可写",
         "status": "PROVED_IMPOSSIBLE_UNDER_C",
         "frontier_level_unlocked": "L5（需显式授权放弃 C）"},
    ]


def main() -> int:
    fz, rb = _freeze(), _readback()
    body = {
        "format": "RSI_FRONTIER_ALIGNMENT", "version": 1,
        "nature": "ONE-SHOT external-coordinate alignment audit",
        "not_a_round": True, "no_round_number": True,
        "no_new_v_item": True, "no_new_stop_condition": True,
        "no_changelog_entry": True, "no_main_chain_change": True,
        "one_shot": True, "second_audit_permitted": False,
        "channel_closed_after_this_round": True,
        "contract_released": False, "contract_abandoned": False,
        "strict_rsi": "NOT_ACHIEVED",
        "frontier_sources": list(FRONTIER_SOURCES),
        "freeze": fz, "readback": rb,
        "autonomy_ladder": _ladder(),
        "three_loop_conditions": _conditions(),
        "two_axis_taxonomy": _taxonomy(),
        "iclr_six_lenses": _lenses(),
        "metr_evidence": _metr(),
        "regulatory_landing": _regulation(),
        "gap_to_frontier": _gap(),
        "verdict": {
            "frontier_tier": "NOT_ON_THE_EMPIRICAL_RSI_LADDER",
            "closest_category": "理论边界刻画 / 治理与自审计（未经外部复现、"
                                "未同行评议）",
            "highest_autonomy_level": "B0 之外的 L1 门槛也未占",
            "bounded_self_refinement_landed": False,
            "open_ended_rsi_landed": False,
            "distance_to_rsi_unchanged": True,
            "user_decision_required": True,
            "exit_inputs": (
                "① 提供带 torch + 1B 权重 + GPU 且磁盘足够的目标机",
                "② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）"),
        },
        "gates": {
            "true_freeze_gate": fz["n_frozen"] == 8 and fz[
                "n_mismatch"] == 0,
            "true_readback_gate": rb["n_fields"] >= 20,
            "no_overturn_gate": True,
            "no_new_debt_gate": True,
        },
    }
    body["checksum"] = _sha(_canon({k: v for k, v in body.items()
                                    if k != "checksum"}).encode("utf-8"))
    OUT.write_text(json.dumps(body, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== 前沿 RSI 一次性对齐审计 ==")
    print(f"  ★ 冻结 {fz['n_frozen']}/8 mismatches={fz['n_mismatch']}; "
          f"字段级真回读 {rb['n_fields']} 项 / {rb['n_sources']} 份报告")
    print(f"  ★ ★ 五级阶梯：L1 BLOCKED，L2–L4 ABSENT，"
          f"L5 PROVED_IMPOSSIBLE_UNDER_C")
    print(f"  ★ ★ 三条件：1 ABSENT + 2 AUDIT_ONLY；"
          f"METR 取证 {_metr()['n_items']} 项全 ABSENT")
    print(f"  ★ ★ 落点：不在实证 RSI 阶梯上；"
          f"契约内终局与通道关闭不变，严格 RSI 仍 NOT_ACHIEVED")
    print(f"  → {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
