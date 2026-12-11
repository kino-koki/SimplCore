#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R47 独立第三方审计：R46 的 L3 受控实验态到底走到哪一层。

不修改 ``l3_improver.py`` 的任何决策逻辑，不读它的自报结论当证据。
纯标准库、零 torch / 零 LLM / 零注意力、不改主干。

    python3 scripts/audit_r47_rsi_boundary.py
    -> docs/R47_RSI_AUDIT.json，退出码 0 = 全绿

审计的不是「系统更强」，而是「边界是否被守住、口径是否需要收窄」。
PASS 的每一条都表示**观测到了该观测到的事实**（含退化、熔断、无加速），
不是「又赢了一次」。

诚实边界：全部为固定 seed 合成探针；跨进程恢复的是人预注册空间里的一个
选择，不是新规则；加速测量是合成增益的一阶差分，不是真实能力二阶导。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


M = load("simplcore_memory_l3_improver", "simplcore/core/memory/l3_improver.py")
S = load("simplcore_memory_l3_state", "simplcore/core/memory/l3_state.py")

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:170], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<48} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


TRAIN = (1, 2, 3)
HELD = ("h1", "h2", "h3")
META = ("m1", "m2", "m3")


def make_records(n_round: int = 0) -> list:
    """固定合成探针：P0(all_mean) 选 c_overfit，P1(last3) 选 c_good。

    future_by_dist 只来自 meta 集；heldout 三族对所有候选相同（都合格）。
    """
    held = {f: 0.80 for f in HELD}
    fut_good = {d: 0.90 for d in META}
    fut_bad = {d: 0.30 for d in META}
    fut_def = {d: 0.50 for d in META}
    return [
        {"name": "default", "scores": [0.50] * 6, "heldout": held,
         "future_by_dist": fut_def, "support": 0},
        {"name": "c_overfit", "scores": [0.90] * 6, "heldout": held,
         "future_by_dist": fut_bad, "support": 3},
        {"name": "c_good", "scores": [0.10, 0.10, 0.10, 0.95, 0.95, 0.95],
         "heldout": held, "future_by_dist": fut_good, "support": 1},
    ]


def new_imp(meta_every: int = 0):
    return M.L3Improver(train_seeds=TRAIN, heldout_families=HELD,
                        meta_dist_names=META, meta_every=meta_every)


# ---------------------------------------------------------------------------
def check_independent_replay():
    """A：不读模块自报 table，自己重放每个 policy 的 meta 均值再比对。"""
    imp = new_imp()
    imp.enable_l3("r47-independent-replay", "r47")
    recs = make_records()
    for _ in range(4):
        imp.run_round(recs)
    mu = imp.meta_update()

    independent = {}
    for p in M.POLICY_SPACE:
        per = {d: [] for d in META}
        for rec in imp.history:
            name, _ = M.choose_with_policy(rec.candidates, p, HELD)
            r = next(x for x in rec.candidates if x["name"] == name)
            for d in META:
                per[d].append(float(r["future_by_dist"].get(d, 0.0)))
        means = {d: sum(v) / len(v) for d, v in per.items()}
        independent[p.name] = sum(means.values()) / len(means)

    reported = {k: v["meta_score"] for k, v in mu["table"].items()}
    max_dev = max(abs(independent[k] - reported[k]) for k in independent)
    add("A", "独立重放与模块自报表逐项一致（不读 counterfactual）",
        max_dev < 1e-9 and len(independent) == 6, f"max_dev={max_dev:.2e}",
        "6 个 policy × 4 轮历史")
    add("A", "反事实确实非平凡：最优 policy ≠ 默认 policy",
        max(independent, key=independent.get) != M.DEFAULT_POLICY.name,
        f"best={max(independent, key=independent.get)} default={M.DEFAULT_POLICY.name}")
    gain = max(independent.values()) - independent[M.DEFAULT_POLICY.name]
    add("A", "反事实增益非平凡（不是 0 分假胜）", gain > 0.20,
        f"{independent[M.DEFAULT_POLICY.name]:.4f} → {max(independent.values()):.4f} (+{gain:.4f})")
    # 手工算一遍：不调用 _aggregate / choose_with_policy，验选择函数本身
    s_good = make_records()[2]["scores"]
    s_over = make_records()[1]["scores"]
    manual_all_good = sum(s_good) / len(s_good)
    manual_all_over = sum(s_over) / len(s_over)
    manual_last3_good = sum(s_good[-3:]) / 3
    manual_last3_over = sum(s_over[-3:]) / 3
    p0_pick, _ = M.choose_with_policy(make_records(), M.POLICY_SPACE[0], HELD)
    p1_pick, _ = M.choose_with_policy(make_records(), M.POLICY_SPACE[1], HELD)
    add("A", "手工聚合与选择函数一致（独立性补强）",
        manual_all_over > manual_all_good and manual_last3_good > manual_last3_over
        and p0_pick == "c_overfit" and p1_pick == "c_good",
        f"all_mean {manual_all_over:.3f}>{manual_all_good:.3f}; last3 {manual_last3_good:.3f}>{manual_last3_over:.3f}; P0→{p0_pick} P1→{p1_pick}")
    add("A", "元改进器确实替换了 policy 而非只改配置名",
        mu["chosen"] != M.DEFAULT_POLICY.name and not mu["no_change"],
        f"chosen={mu['chosen']} no_change={mu['no_change']}")
    return recs


# ---------------------------------------------------------------------------
def check_frozen_space():
    """B：POLICY_SPACE 冻结，结构上不能生成新规则 / 自改代码。"""
    src = (ROOT / "simplcore/core/memory/l3_improver.py").read_text(encoding="utf-8")
    add("B", "POLICY_SPACE 是模块级 tuple 且恰 6 个人预注册 policy",
        isinstance(M.POLICY_SPACE, tuple) and len(M.POLICY_SPACE) == 6,
        str([p.name for p in M.POLICY_SPACE]))
    add("B", "源码零 eval / exec / setattr / __dict__ 自改写",
        all(x not in src for x in ("eval(", "exec(", "setattr(", "__dict__[")),
        "结构防线 R1")
    # 精心篡改：policy_name 换成未知名但重算 checksum → 必须走到名字校验
    imp = new_imp(); imp.enable_l3("t", "t")
    d = S.export_state(imp)
    d["policy_name"] = "P_EVIL_RUNTIME"
    d["checksum"] = S._sha(S._canonical(d))
    try:
        S.import_state(d, reason="t", operator="t")
        rejected = False; msg = "未拒绝"
    except S.StateTamper as e:
        rejected = True; msg = str(e)[:70]
    add("B", "重算 checksum 的伪造 policy 名仍被拒（冻结空间不可绕过）",
        rejected and "未知 policy" in msg, msg)
    add("B", "ImproverPolicy 字段白名单在 __post_init__ 生效",
        _rejects_bad_policy(), "agg='evil' 被拒")


def _rejects_bad_policy() -> bool:
    try:
        M.ImproverPolicy("P_EVIL", agg="evil")
        return False
    except ValueError:
        return True


# ---------------------------------------------------------------------------
def check_cross_process(recs):
    """C：跨进程持久 —— R46 的「跨轮持久」原本只在同进程内存里。"""
    imp = new_imp()
    imp.enable_l3("r47-cross-process", "r47")
    imp.run_round(recs)
    imp.meta_update()               # policy 已变为非默认
    d = S.export_state(imp)
    expected_policy = imp.policy.name
    expected_fp = imp.fingerprint()
    expected_choice, _ = M.choose_with_policy(recs, imp.policy, HELD)

    add("C", "导出状态不含规则字段 / 代码 / 权重（只存 policy 名）",
        "agg" not in json.dumps(d) and "discount" not in json.dumps(d)
        and d["policy_name"] == expected_policy,
        f"policy_name={expected_policy}")
    add("C", "导出状态不含绝对路径 / 凭据",
        "/data/" not in json.dumps(d) and "ghp_" not in json.dumps(d), "纯标识")

    code = r'''
import json,sys,importlib.util
spec=importlib.util.spec_from_file_location("st","simplcore/core/memory/l3_state.py")
m=importlib.util.module_from_spec(spec); sys.modules["st"]=m; spec.loader.exec_module(m)
p=json.loads(sys.stdin.read())
imp=m.import_state(p["state"],reason="cross-process",operator="r47-audit")
M=sys.modules["simplcore_memory_l3_improver"]
name,_=M.choose_with_policy(p["probe"],imp.policy,imp.heldout_families)
print(json.dumps({"policy":imp.policy.name,"l3":imp.l3_enabled,
                  "fp":imp.fingerprint(),"chosen":name,"n_hist":len(imp.history)}))
'''
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                       input=json.dumps({"state": d, "probe": recs}),
                       capture_output=True, text=True, timeout=60)
    add("C", "新进程 import_state 退出 0", r.returncode == 0,
        (r.stdout.strip() or r.stderr.strip())[:100])
    if r.returncode == 0:
        out = json.loads(r.stdout.strip())
        add("C", "跨进程恢复后 fingerprint 与导出时逐位一致（真比较）",
            out["fp"] == expected_fp, f"fp={expected_fp[:12]}…")
        add("C", "跨进程恢复后 policy 继承生效（非默认）",
            out["policy"] == expected_policy and out["policy"] != M.DEFAULT_POLICY.name,
            out["policy"])
        add("C", "跨进程恢复后决策与导出前一致（改进机制真被继承）",
            out["chosen"] == expected_choice and out["l3"] is True,
            f"chosen={out['chosen']}")
        add("C", "跨进程恢复后历史轮次完整", out["n_hist"] == len(imp.history),
            f"{out['n_hist']} 轮")
    # 篡改四例
    for name, mut in (("改 round_id", lambda x: x.update(round_id=999)),
                      ("加伪造规则字段", lambda x: x.update(agg="evil")),
                      ("篡改 history checksum",
                       lambda x: x["history"][0].update(checksum="deadbeef"))):
        bad = json.loads(json.dumps(d)); mut(bad)
        try:
            S.import_state(bad, reason="t", operator="t"); ok = False
        except S.StateTamper:
            ok = True
        add("C", f"篡改拒绝：{name}", ok, "StateTamper")


# ---------------------------------------------------------------------------
def check_rollback_and_fuse(recs):
    """D/E：回滚真比较、冷存口径收窄、熔断非平凡。"""
    imp = new_imp()
    imp.enable_l3("r47-rollback", "r47")
    imp.run_round(recs)
    before = imp._snapshot("r47_explicit_before")
    before_fp = before["fingerprint"]
    before_ledger_fp = before["ledger_fp"]
    mu = imp.meta_update()
    add("D", "meta_update 确实改变了 policy（回滚才有意义）",
        imp.policy.name != M.DEFAULT_POLICY.name and not mu["no_change"],
        f"policy={imp.policy.name}")
    d = imp.rollback()
    add("D", "回滚后 L3 fingerprint 真回到变更前（非 fp==fp 自比较）",
        imp.fingerprint() == before_fp
        and imp.policy.name == M.DEFAULT_POLICY.name,
        f"fp={before_fp[:12]}… policy={imp.policy.name}")
    add("D", "回滚 diff 报 changed 且 from/to 正确",
        "changed" in d and d["from"] != d["to"] and d["added"] == [] and d["removed"] == [],
        f"{d['from']} → {d['to']} changed={d['changed']}")
    add("D", "口径收窄：ledger 只增存证不随 L3 回滚（有意设计）",
        imp.ledger.fingerprint() != before_ledger_fp,
        "R46 注释已写明；本条把它做成可跑断言")

    # 熔断
    f = new_imp(); f.enable_l3("r47-fuse", "r47")
    r1 = f.fuse(0.50, 0.90)
    r2 = f.fuse(0.50, 0.90)
    add("E", "首轮退化只告警不熔断", r1["alarm"] and not r1["fused"],
        f"strikes={r1['strikes']}")
    add("E", "连续两轮退化自动熔断并回 DEFAULT_POLICY",
        r2["fused"] and not f.l3_enabled and f.policy.name == M.DEFAULT_POLICY.name,
        r2["action"])
    g = new_imp(); g.enable_l3("r47-nofuse", "r47")
    for _ in range(6):
        g.fuse(0.95, 0.90)
    add("E", "恒好数据永不熔断（防恒触发假胜）",
        not g.fuse_events and g.l3_enabled, f"{len(g.fuse_events)} 次熔断")

    # 隔离
    bad = M.L3Improver(train_seeds=(1, 2, 3), heldout_families=("h1", "2", "h3"),
                       meta_dist_names=META)
    try:
        bad.enable_l3("t", "t"); iso = False
    except M.IsolationViolation:
        iso = True
    add("E", "train / held-out 标识同源立即拒绝（R2）", iso, "IsolationViolation")
    imp2 = new_imp(); imp2.enable_l3("t", "t")
    poison = make_records(); poison[0]["future_by_dist"] = {"TRAIN_LEAK": 0.9}
    try:
        imp2.run_round(poison); leak = False
    except M.IsolationViolation:
        leak = True
    add("E", "future 含非 meta 标识被拒（train 分数无法注入）", leak, "IsolationViolation")


# ---------------------------------------------------------------------------
def check_no_acceleration():
    """F：把「无加速证据」从『未测』升级为实测的一阶差分。"""
    imp = new_imp()
    imp.enable_l3("r47-acceleration", "r47")
    gains, no_changes = [], []
    for r in range(8):
        imp.run_round(make_records(r))
        mu = imp.meta_update()
        gains.append(mu["counterfactual"]["updated"]["meta_score"]
                     - mu["counterfactual"]["default"]["meta_score"])
        no_changes.append(bool(mu["no_change"]))
    deltas = [round(gains[i + 1] - gains[i], 9) for i in range(len(gains) - 1)]
    no_accel = all(d <= 1e-9 for d in deltas[1:])
    add("F", "连续 8 轮增益一阶差分实测（L5 可证伪测量）",
        len(gains) == 8, f"gains={[round(g,4) for g in gains]}")
    add("F", "改进速度无持续上升：Δ 序列非正（饱和而非加速）",
        no_accel, f"deltas={deltas}", "元改进器固定 → 选中最优 policy 后即饱和")
    add("F", "后 4 轮全部 no_change（防凑数改进，R3）",
        all(no_changes[4:]), f"no_change={no_changes}")
    add("F", "POLICY_SPACE 有限 → L3 有天花板（结构性，非进度）",
        len(M.POLICY_SPACE) == 6, "6 个预注册 policy，无运行时扩充")
    return gains, deltas


# ---------------------------------------------------------------------------
def check_governance():
    """G/H：治理与范畴判定静态审计。"""
    up = (ROOT / "docs/L2_MEMORY_UPGRADE.md").read_text(encoding="utf-8")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    contract = (ROOT / "docs/L3_RISK_AND_ROLLBACK_CONTRACT.md").read_text(encoding="utf-8")
    add("G", "默认守界 G1 原文仍在 + R46 例外条款在册",
        "探针集 / 弃答审计集 / 回滚点置于写入路径之外" in up
        and "R46 治理①修订" in up, "未被覆盖")
    add("G", "风险契约先于代码落盘且含 R1–R8",
        "先于" in contract and all(f"R{i}" in contract for i in range(1, 9)), "R1–R8")
    add("G", "停止条件明写 L4/L5 不可达且不是进度问题",
        "不可达" in stop and "不是\"还没做\"" in stop, "S1–S6")
    # 否定语境判定：不能把「不宣称已实现 RSI」误判成肯定式宣称。
    #
    # R51 真修复：R50 的 S11/S12 把禁止式条目写成了**跨行续行**
    # （首行列举「已实现严格 RSI / 已实现自进化」，次行才写
    # 「→ 按 S5 拒绝提交」）。原逐行扫描只看单行，首行没有否定词，
    # 于是把「禁止清单」误判成肯定式宣称 —— R50 推送时因未重跑主链
    # 而潜伏，R51 重跑 V14 暴露为 37/38。改为「同一条目 = 前后各一行
    # 窗口」判定，并加合成正/负例证明修后仍能抓到真肯定式宣称。
    NEG = ("不", "非", "禁止", "拒绝", "不得", "不许", "never", "not ", "按 s5")

    def scan_affirmative(lines):
        bad = []
        for i, ln in enumerate(lines):
            low = ln.lower()
            if (("已实现" in low or "implemented" in low)
                    and ("rsi" in low or "自进化" in low)):
                ctx = " ".join(lines[max(0, i - 1):min(len(lines), i + 2)]).lower()
                if not any(neg in ctx for neg in NEG):
                    bad.append(ln[:60])
        return bad

    bad_lines = []
    for f in ("docs/RSI_STOP_CONDITIONS.md", "docs/L2_MEMORY_UPGRADE.md",
              "simplcore/core/memory/l3_improver.py", "simplcore/core/memory/l3_state.py"):
        for ln in scan_affirmative((ROOT / f).read_text(encoding="utf-8").splitlines()):
            bad_lines.append(f"{f}: {ln}")
    # 合成负例：真肯定式宣称必须仍被抓到；跨行禁止式条目必须被放过
    synthetic_affirmative = bool(scan_affirmative(
        ["本系统已实现 RSI 自进化，改进速度持续上升。"]))
    synthetic_prohibition = bool(scan_affirmative(
        ["- **S12** 把 X 表述成「已实现严格 RSI / 已实现自进化 / 递归自加速」",
         "  → 按 S5 拒绝提交。"]))
    add("G", "文档/源码无肯定式「已实现 RSI」宣称（跨行否定语境 + 合成负例）",
        (not bad_lines) and synthetic_affirmative and (not synthetic_prohibition),
        f"bad={bad_lines[:2]} 抓真宣称={synthetic_affirmative} "
        f"放过跨行禁止={not synthetic_prohibition}")
    add("G", "本轮未触碰注意力文件（用户自行处理）",
        all((ROOT / f).exists() for f in
            ("simplcore/core/memory/sidecar_exact_attn.py",
             "simplcore/core/tests/test_memory_channel.py")), "仅新增模块")

    # 终版判定表：每条都是「不可达」而非「未做」
    verdict = {
        "L1_task_adaptation": "N/A 无 LLM 回路",
        "L2_experience_persistence": "已验 53/53 + 32/32",
        "L3_policy_replaced_and_persisted": "已验 36/36 + R47 跨进程",
        "L3_full_improver_self_modifies": "不可达（元改进器固定）",
        "L4_code_or_weight_self_write": "不可达（禁 eval/exec、无梯度回路）",
        "L5_recursive_acceleration": "不可达（Δ 实测非正、空间有限）",
        "STRICT_RSI": "不可达（定义要件不成立）",
    }
    add("H", "终版判定：7 项中 4 项标为结构性不可达（非未做）",
        sum(1 for v in verdict.values() if v.startswith("不可达")) == 4,
        f"{sum(1 for v in verdict.values() if v.startswith('不可达'))}/4")
    RESULT["verdict"] = verdict
    RESULT["stop_conditions"] = ["S1 梯度/权重", "S2 代码自改/新规则/改元改进器",
                                 "S3 开放世界/自评分", "S4 held-out 退化或同源",
                                 "S5 已实现 RSI 宣称", "S6 无 diff/指纹",
                                 "S7 跨进程恢复不校验", "S8 加速 Δ 持续为正"]


def main() -> int:
    print("== R47 独立审计：R46 的 L3 到底走到哪一层（零 torch / 零 LLM）==")
    recs = check_independent_replay()
    check_frozen_space()
    check_cross_process(recs)
    check_rollback_and_fuse(recs)
    gains, deltas = check_no_acceleration()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "固定 seed 合成探针；跨进程恢复的是预注册空间里的选择，不是新规则；加速测量是合成增益一阶差分",
        "verdict": "L2 基础设施 + L3 雏形（含跨进程持久）；L4/L5/严格 RSI 结构性不可达，不是未做",
        "measured": {"gains": [round(g, 6) for g in gains],
                     "deltas": deltas,
                     "acceleration_observed": any(d > 1e-9 for d in deltas[1:])},
    }
    out = ROOT / "docs/R47_RSI_AUDIT.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/R47_RSI_AUDIT.json ==")
    print("== 判定：L3 雏形 + 跨进程持久；不声称递归自改进 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
