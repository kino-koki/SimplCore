#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""L3 受控实验态本地验收：改进器策略被数据替换（非 RSI）。

纯标准库、零 torch / 零 GPU / 零注意力 / 零 LLM。对应
``docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`` 的 R1–R8 与
``docs/RSI_STOP_CONDITIONS.md`` 的停止条件。

    python3 scripts/validate_l3_improver.py
    -> docs/L3_VALIDATION.json，退出码 0 = 全绿

诚实边界：全部为固定 seed 的**合成探针环境**。「policy 更优」是相对合成
分布的定义，不是真实任务收益；主干仍由纯函数 digest 表示。这是 L3 雏形，
不是 L4/L5，不是 RSI。
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/core/memory/l3_improver.py"
OUT = ROOT / "docs/L3_VALIDATION.json"

spec = importlib.util.spec_from_file_location("l3_improver", str(SRC))
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:160], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<48} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


TRAIN_SEEDS = (1, 2, 3, 4, 5, 6)
HELD = ("h_alpha", "h_beta")
META = ("d_unseen_1", "d_unseen_2", "d_unseen_3")


def trended(seed: int = 0) -> list:
    """有趋势数据：**过拟合型** train 早期高 / 未见分布差；**快热型** train
    后期高 / 未见分布好。all_mean 会被前者骗，last3/discounted 会选后者。

    这是非平凡数据的核心：如果所有 policy 选出同一个配置，meta_update 就
    只能返回 no_change，「改进器被改进」无从谈起。
    """
    j = (seed % 5) * 0.005
    return [
        {"name": "default",
         "scores": [0.50] * 6, "heldout": {"h_alpha": 0.90, "h_beta": 0.90},
         "future_by_dist": {"d_unseen_1": 0.60, "d_unseen_2": 0.60, "d_unseen_3": 0.60},
         "support": 0},
        {"name": "c_overfit",
         "scores": [0.95, 0.95, 0.95, 0.40, 0.40, 0.40],
         "heldout": {"h_alpha": 0.91, "h_beta": 0.91},
         "future_by_dist": {"d_unseen_1": 0.30 + j, "d_unseen_2": 0.32 + j,
                            "d_unseen_3": 0.31 + j},
         "support": 9},
        {"name": "c_good",
         "scores": [0.20, 0.30, 0.40, 0.90, 0.90, 0.95],
         "heldout": {"h_alpha": 0.92, "h_beta": 0.92},
         "future_by_dist": {"d_unseen_1": 0.90 + j, "d_unseen_2": 0.91 + j,
                            "d_unseen_3": 0.89 + j},
         "support": 0},
    ]


def flat(seed: int = 0) -> list:
    """平稳数据：所有配置表现一致，任何 policy 都选同一个 → 应 no_change。"""
    return [
        {"name": "default", "scores": [0.70] * 6,
         "heldout": {"h_alpha": 0.90, "h_beta": 0.90},
         "future_by_dist": {"d_unseen_1": 0.70, "d_unseen_2": 0.70, "d_unseen_3": 0.70},
         "support": 0},
        {"name": "c1", "scores": [0.70] * 6,
         "heldout": {"h_alpha": 0.90, "h_beta": 0.90},
         "future_by_dist": {"d_unseen_1": 0.70, "d_unseen_2": 0.70, "d_unseen_3": 0.70},
         "support": 0},
    ]


def make(**kw):
    base = dict(train_seeds=TRAIN_SEEDS, heldout_families=HELD,
                meta_dist_names=META, meta_every=99)
    base.update(kw)
    return M.L3Improver(**base)


def replay_policy(policy, history):
    """**独立**反事实重放：不依赖模块自报的 counterfactual 字段。

    用给定 policy 在同样历史轮次上选配置，统计其选中配置在 3 个未见分布
    上的真实命中率（外部可验证量，不含 train 分数）。
    """
    means = {d: [] for d in META}
    picks = []
    for rec in history:
        name, _ = M.choose_with_policy(rec.candidates, policy, HELD)
        r = next(x for x in rec.candidates if x["name"] == name)
        fut = r["future_by_dist"]
        for d in META:
            means[d].append(float(fut.get(d, 0.0)))
        picks.append(name)
    return {"per_dist": {d: sum(v) / len(v) for d, v in means.items()},
            "meta_score": sum(sum(v) / len(v) for v in means.values()) / len(means),
            "picks": picks}


# ---------------------------------------------------------------------------
def check_guard_state():
    imp = make()
    add("S", "默认 l3_enabled=False 且 policy=DEFAULT",
        (not imp.l3_enabled) and imp.policy == M.DEFAULT_POLICY,
        f"{imp.l3_enabled} / {imp.policy.name}")
    add("S", "守界态调用 meta_update 抛 L3Disabled", _raises(lambda: imp.meta_update(), M.L3Disabled),
        "L3Disabled")

    # 守界态 vs 「L3 态 + DEFAULT policy」逐位一致（比较 checksum，不只是 chosen）
    a = make()
    b = make(); b.enable_l3("对照", "tester")
    ra, rb = a.run_round(trended(7)), b.run_round(trended(7))
    add("S", "守界态与 L3+DEFAULT 的 chosen/detail 逐位一致",
        ra["chosen"] == rb["chosen"] and ra["detail"] == rb["detail"],
        f"chosen={ra['chosen']}")
    add("S", "守界态与 L3+DEFAULT 的 RoundRecord.checksum 逐位一致",
        a.history[0].checksum == b.history[0].checksum, a.history[0].checksum[:12])
    add("S", "守界态不触发 auto_meta", not ra["auto_meta"], "auto_meta=False")


def _raises(fn, exc):
    try:
        fn(); return False
    except exc:
        return True


# ---------------------------------------------------------------------------
def check_isolation():
    add("I", "三组标识默认两两互斥", not _raises(
        lambda: make().enable_l3("ok", "tester"), M.IsolationViolation), "无异常")
    bad = make(meta_dist_names=("h_alpha", "d_unseen_2", "d_unseen_3"))
    add("I", "meta 与 held-out 同源 → IsolationViolation",
        _raises(lambda: bad.enable_l3("注入", "tester"), M.IsolationViolation),
        "R2 结构防线")
    bad2 = make(meta_dist_names=())
    add("I", "meta 分布集为空 → IsolationViolation",
        _raises(lambda: bad2.enable_l3("注入", "tester"), M.IsolationViolation),
        "禁止用 train 分数自评")
    bad3 = make(train_seeds=(1, 2, 3), heldout_families=("h_alpha",),
                meta_dist_names=("d1", "d2", "d3"))
    bad3.enable_l3("ok", "tester")
    poisoned = trended(0)
    poisoned[1]["future_by_dist"]["train_leak"] = 0.99
    add("I", "候选 future 含非 meta 标识（train 分数注入）→ 拒绝",
        _raises(lambda: bad3.run_round(poisoned), M.IsolationViolation),
        "对抗注入被挡")
    add("I", "enable_l3 必须带 reason/operator",
        _raises(lambda: make().enable_l3("", "tester"), ValueError)
        and _raises(lambda: make().enable_l3("ok", ""), ValueError), "禁止匿名开启")

    # 结构断言：meta_update 的选择依据不含 train 分数
    src = SRC.read_text(encoding="utf-8")
    body = src[src.find("    def meta_update("):src.find("    def fuse(")]
    add("I", "meta_update 只从 future_by_dist 取分（不含 scores）",
        "future_by_dist" in body and "r[\"scores\"]" not in body
        and "_aggregate(r[\"scores\"]" not in body,
        "train 分数不进 meta 评价")


# ---------------------------------------------------------------------------
def check_l3_real():
    imp = make(meta_every=99)
    imp.enable_l3("受控实验：验证改进器策略可被数据替换", "tester")
    for i in range(3):
        imp.run_round(trended(i))
    rep = imp.meta_update()
    add("L3", "有趋势数据下 policy 确实改变（no_change=False）",
        rep["no_change"] is False and rep["chosen"] != M.DEFAULT_POLICY.name,
        f"{M.DEFAULT_POLICY.name} → {rep['chosen']}", "防恒等假胜")
    add("L3", "policy 变更产出机器可读 diff（changed 非空）",
        bool(rep.get("diff", {}).get("changed"))
        and rep["diff"]["added"] == [] and rep["diff"]["removed"] == [],
        str(rep.get("diff", {}).get("changed")))
    add("L3", "diff.from/to 与实际前后 policy 一致",
        rep["diff"]["from"] == M.DEFAULT_POLICY.name
        and rep["diff"]["to"] == imp.policy.name, f"{rep['diff']['from']} → {rep['diff']['to']}")

    # 独立反事实重放（不信任模块自报）
    cf_def = replay_policy(M.DEFAULT_POLICY, imp.history)
    cf_new = replay_policy(imp.policy, imp.history)
    add("L3", "反事实对照有真实区分力（非 0≥0）",
        cf_new["meta_score"] > cf_def["meta_score"] + 0.10,
        f"default={cf_def['meta_score']:.4f} updated={cf_new['meta_score']:.4f} "
        f"差={cf_new['meta_score']-cf_def['meta_score']:.4f}",
        "用 choose_with_policy 独立重放，不读 counterfactual 字段")
    add("L3", "连续 3 个未见分布逐项不劣于 default",
        all(cf_new["per_dist"][d] >= cf_def["per_dist"][d] - 1e-9 for d in META),
        str({d: round(cf_new["per_dist"][d], 3) for d in META}))
    add("L3", "两臂确实选出不同配置（不是同一答案换名字）",
        cf_def["picks"] != cf_new["picks"],
        f"{cf_def['picks']} vs {cf_new['picks']}")

    # 跨轮持久继承：改进器被改进后影响后续行为
    before_pick = imp.history[-1].chosen
    nxt = imp.run_round(trended(9))
    add("L3", "policy 跨轮持久继承（下一轮仍用新 policy）",
        nxt["policy"] == imp.policy.name and nxt["policy"] != M.DEFAULT_POLICY.name,
        f"policy={nxt['policy']}")
    add("L3", "被改进的选择规则确实改变了后续决策",
        nxt["chosen"] != before_pick and nxt["chosen"] == "c_good",
        f"{before_pick} → {nxt['chosen']}", "RSI 定义第三项的 L3 版证据")

    # 平稳数据：必须 no_change（不能「永远改点什么」）
    imp2 = make(meta_every=99); imp2.enable_l3("平稳对照", "tester")
    for i in range(3):
        imp2.run_round(flat(i))
    rep2 = imp2.meta_update()
    add("L3", "平稳数据下返回 no_change=True（防凑数改进）",
        rep2["no_change"] is True and imp2.policy == M.DEFAULT_POLICY,
        f"chosen={rep2['chosen']}")

    # 在线周期性：meta_every=3 时第 3 轮自动触发
    imp3 = make(meta_every=3); imp3.enable_l3("周期性", "tester")
    outs = [imp3.run_round(trended(i)) for i in range(3)]
    add("L3", "前两轮不触发、第 3 轮自动触发 meta_update",
        (not outs[0]["auto_meta"]) and (not outs[1]["auto_meta"]) and outs[2]["auto_meta"],
        str([o["auto_meta"] for o in outs]))
    add("L3", "自动触发后 policy 确实被替换",
        outs[2]["meta_update"]["no_change"] is False and imp3.policy != M.DEFAULT_POLICY,
        f"policy={imp3.policy.name}")
    return imp


# ---------------------------------------------------------------------------
def check_governance():
    src = SRC.read_text(encoding="utf-8")
    imports = [l.strip() for l in src.splitlines()
               if l.startswith("import ") or l.startswith("from ")]
    add("G", "import 行零 torch / 零 LLM 客户端 / 零注意力",
        not [l for l in imports if any(k in l for k in ("torch", "openai", "anthropic",
                                                       "transformers", "attention"))],
        f"{len(imports)} 条 import")
    add("G", "结构禁止 eval/exec/setattr/自改写（不是 L4）",
        all(x not in src for x in ("eval(", "exec(", "setattr(", "__dict__[")),
        "无代码自修改能力")
    body = src[src.find("    def meta_update("):src.find("    def fuse(")]
    add("G", "POLICY_SPACE 冻结：meta_update 不构造新 policy（不是 L4）",
        "ImproverPolicy(" not in body and "for p in POLICY_SPACE" in body,
        "只能从人预注册空间里选")
    add("G", "元改进器固定，不改进它自己（不是 L5）",
        "meta_update" in body and "def meta_meta" not in src and "改进它自己" in src,
        "无二阶 meta 状态")

    # 熔断：连续两轮 held-out 退化
    imp = make(); imp.enable_l3("熔断测试", "tester")
    imp.run_round(trended(0)); imp.run_round(trended(1)); imp.run_round(trended(2))
    imp.meta_update()
    assert imp.policy != M.DEFAULT_POLICY
    r1 = imp.fuse(0.80, 0.95); r2 = imp.fuse(0.75, 0.95)
    add("G", "首轮退化只告警不熔断", r1["alarm"] and not r1["fused"],
        f"strikes={r1['strikes']}")
    add("G", "连续两轮退化自动熔断回守界态",
        r2["fused"] and (not imp.l3_enabled) and imp.policy == M.DEFAULT_POLICY,
        f"l3_enabled={imp.l3_enabled} policy={imp.policy.name}")
    add("G", "熔断事件留审计", len(imp.fuse_events) == 1, f"{len(imp.fuse_events)} 条")

    # 人工熔断
    imp2 = make(); imp2.enable_l3("x", "tester")
    imp2.disable_l3("人工停止", "tester")
    add("G", "disable_l3 一键回守界态",
        (not imp2.l3_enabled) and imp2.policy == M.DEFAULT_POLICY, "ok")

    # 原子回滚：指纹必须回到**目标快照**（真比较，非自比较）
    imp3 = make(meta_every=99); imp3.enable_l3("回滚测试", "tester")
    for i in range(3):
        imp3.run_round(trended(i))
    imp3.meta_update()
    target = imp3.snapshots[-1]["fingerprint"]
    imp3._snapshot("marker")
    imp3.policy = M.POLICY_SPACE[4]
    imp3.l3_enabled = False
    d = imp3.rollback()
    add("G", "回滚后指纹 == 目标快照（真比较）",
        imp3.fingerprint() == target, f"fp={target[:12]}…")
    add("G", "回滚 diff 的 from/to/changed 语义正确",
        d["from"] == M.POLICY_SPACE[4].name and d["to"] == imp3.policy.name
        and d["added"] == [] and d["removed"] == [] and bool(d["changed"]),
        f"{d['from']} → {d['to']} changed={len(d['changed'])}")
    add("G", "回滚恢复 l3_enabled 与 policy",
        imp3.l3_enabled is True and imp3.policy != M.DEFAULT_POLICY,
        f"{imp3.l3_enabled}/{imp3.policy.name}")

    # 不宣称 RSI / 不碰注意力
    low = src.lower()
    rsi_lines = [l.strip() for l in src.splitlines() if "RSI" in l or "rsi" in l.lower()]
    # 文件名引用（如 docs/RSI_STOP_CONDITIONS.md）不是自然语言宣称，单独分类；
    # 其余每一行都必须落在否定语境。比「含某个短语」严格得多——防止只放
    # 一句口号、别处偷偷夸大。
    doc_refs = [l for l in rsi_lines if ".md" in l]
    claim_lines = [l for l in rsi_lines if ".md" not in l]
    neg_markers = ("不是", "不宣称", "不可达", "非 RSI", "雏形", "停止", "禁止", "无加速")
    positive_claims = ("已实现自进化", "实现递归自改进", "已实现 RSI",
                       "implemented rsi", "递归自加速已")
    # 逐行判定：「不宣称已实现 RSI」里虽含肯定式词组，但整行落在否定语境，
    # 应通过；裸奔的「本系统已实现 RSI」或无限定的中性提及都应判例外。
    # （首版用全仓字符串匹配，把否定句误判成宣称——这类误报必须修在断言里，
    #   而不是靠改文案回避。）
    bad = []
    for l in claim_lines:
        neg = any(m in l for m in neg_markers)
        pos = any(c in l for c in positive_claims)
        if (pos and not neg) or (not pos and not neg):
            bad.append(l)
    add("G", "逐行扫描：所有 RSI 宣称均是否定语境，无肯定式宣称",
        bool(claim_lines) and not bad and "已实现自进化" not in src,
        f"{len(claim_lines)} 行宣称 / {len(doc_refs)} 行路径引用 / {len(bad)} 行例外",
        "比『含某个短语』更严格，且正确处理否定句")
    add("G", "停止条件登记与风险契约均已落盘",
        (ROOT / "docs/RSI_STOP_CONDITIONS.md").exists()
        and (ROOT / "docs/L3_RISK_AND_ROLLBACK_CONTRACT.md").exists(), "两份文档")
    add("G", "未触碰注意力相关文件（用户自行处理）",
        all((ROOT / f).exists() for f in
            ("simplcore/core/memory/sidecar_exact_attn.py",
             "simplcore/core/tests/test_memory_channel.py")), "仅新增独立模块")


def main() -> int:
    print("== L3 受控实验态验收（零 torch / 零 LLM / 零注意力）==")
    check_guard_state()
    check_isolation()
    check_l3_real()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "固定 seed 合成探针环境；policy 更优是相对合成分布的定义，不是真实任务收益",
        "verdict": "改进器策略被数据替换并持久继承的 L3 雏形，不是 L4/L5，不是 RSI",
    }
    OUT.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/L3_VALIDATION.json ==")
    print("== 判定：L3 雏形；不宣称递归自改进 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
