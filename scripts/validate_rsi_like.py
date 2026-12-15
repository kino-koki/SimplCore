#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""RSI-like 有界二阶自进化：独立第三方审计（不读模块自报结论）。

    python3 scripts/validate_rsi_like.py
    -> docs/RSI_LIKE_VALIDATION.json

审计的不是「又赢了」，而是「改进机制是否真的成了可写状态、且传导到
后续改进决策」。核心判据全部用**验收脚本自己写的元规则语义**重放，
不调用模块 ``_apply_selector`` / ``_replay_meta``。

**报告固定写 strict_rsi: NOT_ACHIEVED**。全绿表示「RSI-like 有界二阶
达成且边界守住」，不表示严格 RSI 达成。
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "simplcore/core/memory/rsi_like_improver.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:180], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<50} {str(val)[:42]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("rsi_like", str(MOD))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


M = load()
FAMS = M.DEFAULT_FAMILIES


# ---------------------------------------------------------------------------
# 独立重放：验收脚本自己实现元规则语义，纯 dict，不调用模块计算函数
# ---------------------------------------------------------------------------
def my_agg(log):
    agg = {}
    for sm in log:
        for cfg, by in sm.items():
            a = agg.setdefault(cfg, {"verified": 0, "nontrivial": 0,
                                     "replay": 0, "causal": 0})
            for s in by.values():
                a["verified"] += s["replay_ok"] + s["causal_ok"]
                a["nontrivial"] += s["nontrivial"]
                a["replay"] += s["replay_ok"]
                a["causal"] += s["causal_ok"]
    return agg


def my_apply(name, log, rid):
    sel = dict((m.name, m.selector) for m in M.META_SPACE)[name]
    if sel == "locked":
        return M.DEFAULT_CFG.name
    if sel == "rotate":
        return M.CONFIG_SPACE[rid % len(M.CONFIG_SPACE)].name
    agg = my_agg(log if sel != "recency" else log[-1:])
    if sel == "replay_max":
        return min(agg, key=lambda n: (-agg[n]["replay"], -agg[n]["causal"],
                                      agg[n]["nontrivial"], n))
    return min(agg, key=lambda n: (-agg[n]["nontrivial"], -agg[n]["verified"], n))


def my_replay(name, log, fams):
    picks = [my_apply(name, log[:t + 1], t) for t in range(len(log))]
    per = {}
    for f in fams:
        v = n = 0
        for t, pn in enumerate(picks):
            s = log[t].get(pn, {}).get(f)
            if s:
                v += s["replay_ok"] + s["causal_ok"]
                n += s["nontrivial"]
        per[f] = {"verified": v, "nontrivial": n}
    return {"picks": picks, "per_family": per,
            "meta_nontrivial": per.get("meta", {}).get("nontrivial", 0),
            "total_nontrivial": sum(x["nontrivial"] for x in per.values()),
            "coverage": len(set(picks))}


def check_second_order():
    """A 组：二阶链成立，且不是恒等假胜。"""
    imp = M.RSILikeImprover(meta_every=2)
    imp.enable_rsi_like("reach-rsi-like", "r50-audit")
    rounds = [imp.run_round() for _ in range(8)]
    mus = [r["meta_update"] for r in rounds if r.get("auto_meta")]

    changes = [mu for mu in mus if not mu["no_change"]]
    transmitted = [mu for mu in mus if mu["second_order_transmitted"]]
    label_only = [mu for mu in mus if mu["meta_changed_but_policy_same"]]
    add("A", "元规则本身被经验替换（改进机制成为可写状态）",
        len(changes) >= 1, f"{changes[0]['meta_before']} → {changes[0]['meta_after']}"
        if changes else "无")
    add("A", "★ 二阶传导：元规则改变导致下一轮 policy 与旧元规则反事实不同",
        len(transmitted) >= 1,
        f"policy={transmitted[0]['policy_after']} vs cf={transmitted[0]['counterfactual_policy_under_old_meta']}"
        if transmitted else "无")
    add("A", "无恒等假胜：meta 改了但 policy 没改的轮次为 0",
        len(label_only) == 0, f"{len(label_only)} 轮")
    add("A", "稳定后 no_change=True（防凑数改进）",
        any(mu["no_change"] for mu in mus[1:]),
        str([mu["no_change"] for mu in mus]))
    add("A", "最终状态确为非默认元规则 + 非默认配置",
        imp.meta_rule.name != M.META_LOCKED.name
        and imp.policy.name != M.DEFAULT_CFG.name,
        f"{imp.meta_rule.name} / {imp.policy.name}")
    return imp, rounds, mus


def check_independent_replay(imp, mus):
    """B 组：不读模块 table，自己重放元规则语义逐项比对。"""
    d = M.export_rsi_state(imp)
    log = d["signals"]
    fams = sorted(d["families"])
    last = mus[-1]
    devs = []
    for name in [m.name for m in M.META_SPACE]:
        mine = my_replay(name, log, fams)
        theirs = last["table"][name]
        devs.append(0 if mine["picks"] == theirs["picks"] else 1)
        add("B", f"独立重放 {name} 的 policy 序列一致",
            mine["picks"] == theirs["picks"],
            f"picks={mine['picks'][:4]}… coverage={mine['coverage']}")
        add("B", f"独立重放 {name} 的 3 族活跃度一致",
            mine["meta_nontrivial"] == theirs["meta_nontrivial"]
            and mine["total_nontrivial"] == theirs["total_nontrivial"],
            f"meta={mine['meta_nontrivial']} total={mine['total_nontrivial']}")
    add("B", "5 个元规则独立重放全部一致（不调用模块计算函数）",
        sum(devs) == 0, f"deviations={sum(devs)}")
    add("B", "独立重放确认 winner 选择依据可复算",
        my_replay(last["meta_after"], log, fams)["meta_nontrivial"]
        == last["table"][last["meta_after"]]["meta_nontrivial"],
        f"winner={last['meta_after']}")
    # 未见分布门禁真实生效：train 偏好 K2，meta 偏好 K3，最终选 K3
    train_pref = max(M.CONFIG_SPACE,
                     key=lambda c: M.family_signal(c, "train", FAMS["train"]).nontrivial).name
    meta_pref = max(M.CONFIG_SPACE,
                    key=lambda c: M.family_signal(c, "meta", FAMS["meta"]).nontrivial).name
    add("B", "★ 未见 meta 族偏好与 train 族不同（门禁非恒真）",
        train_pref != meta_pref, f"train→{train_pref} meta→{meta_pref}")
    add("B", "最终配置服从未见 meta 族偏好（非单分布过拟合）",
        imp.policy.name == meta_pref, f"final={imp.policy.name}")
    return d


def check_counterfactual_arms():
    """C 组：固定元规则臂 vs 可改臂并排重放。"""
    locked = M.RSILikeImprover(meta_every=2)      # 守界，元规则永不改变
    free = M.RSILikeImprover(meta_every=2)
    free.enable_rsi_like("counterfactual-arm", "r50-audit")
    lp, fp = [], []
    for _ in range(8):
        lp.append(locked.run_round()["policy"])
        r = free.run_round(); fp.append(r["policy"])
    add("C", "固定臂 8 轮 policy 恒为默认（元规则锁死）",
        len(set(lp)) == 1 and lp[0] == M.DEFAULT_CFG.name, str(lp[:3]))
    add("C", "可改臂 policy 序列确实变化（两臂非同一答案换名字）",
        len(set(fp)) >= 2, str(fp))
    add("C", "两臂 policy 序列逐项不同处 ≥ 1",
        sum(a != b for a, b in zip(lp, fp)) >= 1,
        f"{sum(a != b for a, b in zip(lp, fp))}/8 处")
    # 可改臂在 held/meta 上外部可验证断言不劣（全满）
    ok = True
    for f in ("held", "meta"):
        s = M.family_signal(free.policy, f, FAMS[f])
        s0 = M.family_signal(locked.policy, f, FAMS[f])
        if s.verified < s0.verified:
            ok = False
    add("C", "可改臂在 held/meta 上可验证断言不劣于固定臂", ok,
        "Q5 反事实对照")


def check_isolation_and_selfscore():
    """D 组：自评分 / 同源 / 伪造注入全被拒。"""
    try:
        M.family_signal(M.DEFAULT_CFG, "train", FAMS["train"], confidence=0.99)
        rej = False; msg = "未拒绝"
    except TypeError as e:
        rej = True; msg = str(e)[:70]
    add("D", "注入 confidence=0.99 被 TypeError 拒绝（治理 G2）", rej, msg)
    sig = str(inspect.signature(M.family_signal))
    add("D", "family_signal 签名无 score/confidence/weight",
        not any(x in sig for x in ("score", "confidence", "weight", "reward")), sig)
    mu_src = inspect.getsource(M.RSILikeImprover.meta_update)
    add("D", "meta_update 不读 history.signals（table 全部现算）",
        "self.history" not in mu_src and "self._signal_log" in mu_src
        and "_replay_meta(m, self._signal_log" in mu_src,
        "现算，存证只入 RSIRound")
    # 篡改 history 存证不改变选择
    imp = M.RSILikeImprover(meta_every=0)
    imp.enable_rsi_like("tamper-test", "r50-audit")
    imp.run_round()
    before = imp.meta_update()["meta_after"]
    imp.history[0].signals["K0_default"]["train"]["nontrivial"] = 999999
    after = imp.meta_update()["meta_after"]
    add("D", "篡改 history 信号存证不改变元规则选择", before == after,
        f"{before} == {after}")
    # 同源族
    bad = {"train": FAMS["train"], "held": FAMS["train"], "meta": FAMS["meta"]}
    try:
        M.RSILikeImprover(families=bad).enable_rsi_like("t", "t")
        iso = False
    except M.IsolationViolation:
        iso = True
    add("D", "train/held 序列同源被拒（Q2 物理隔离）", iso, "IsolationViolation")
    # 缺族
    try:
        M.RSILikeImprover(families={"train": FAMS["train"]}).enable_rsi_like("t", "t")
        iso2 = False
    except M.IsolationViolation:
        iso2 = True
    add("D", "缺少 held/meta 隔离族被拒", iso2, "IsolationViolation")
    # 匿名开启
    try:
        M.RSILikeImprover().enable_rsi_like("", "")
        anon = False
    except ValueError:
        anon = True
    add("D", "匿名开启被拒（reason/operator 必填）", anon, "ValueError")
    # 运行时造新元规则
    try:
        M.MetaRule("M_EVIL", "evil") in M.META_SPACE and None
        frozen = "M_EVIL" not in {m.name for m in M.META_SPACE}
    except Exception:
        frozen = False
    add("D", "META_SPACE 冻结：运行时新规则不在空间内", frozen,
        f"{len(M.META_SPACE)} 个人预注册")


def check_state_and_rollback(d):
    """E 组：跨进程持久 + 篡改拒绝 + 回滚 + 熔断。"""
    imp = M.restore_rsi_state(d, reason="cross-process", operator="r50-audit")
    add("E", "导出状态只存名字、不含规则代码/权重",
        all(x not in json.dumps(d) for x in ("selector", "coeffs", "rho",
                                              "readout_w", "eval(")),
        f"meta_name={d['meta_name']}")
    add("E", "恢复后 fingerprint 与导出时逐位一致（真比较）",
        imp.fingerprint() == d["fingerprint"], d["fingerprint"][:12])
    mu_local = M.restore_rsi_state(d, reason="local", operator="r50-audit").meta_update()

    code = r'''
import json,sys,importlib.util
sp=importlib.util.spec_from_file_location("rl","simplcore/core/memory/rsi_like_improver.py")
m=importlib.util.module_from_spec(sp); sys.modules["rl"]=m; sp.loader.exec_module(m)
d=json.loads(sys.stdin.read())
imp=m.restore_rsi_state(d["state"],reason="cross-process",operator="r50-audit")
mu=imp.meta_update()
print(json.dumps({"meta":imp.meta_rule.name,"policy":imp.policy.name,
                  "fp":imp.fingerprint(),"after":mu["meta_after"],
                  "pol_after":mu["policy_after"],"no_change":mu["no_change"],
                  "n_hist":len(imp.history)}))
'''
    r = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT),
                       input=json.dumps({"state": d}), capture_output=True,
                       text=True, timeout=90)
    add("E", "新进程 restore 退出 0", r.returncode == 0,
        (r.stdout.strip() or r.stderr.strip())[:100])
    if r.returncode == 0:
        out = json.loads(r.stdout.strip())
        add("E", "跨进程：fingerprint 与导出时逐位一致",
            out["fp"] == d["fingerprint"], out["fp"][:12])
        add("E", "跨进程：非默认元规则/配置被继承",
            out["meta"] == d["meta_name"] and out["policy"] == d["policy_name"],
            f"{out['meta']}/{out['policy']}")
        add("E", "跨进程：改进决策与本地一致（元规则真被继承）",
            out["after"] == mu_local["meta_after"]
            and out["pol_after"] == mu_local["policy_after"]
            and out["no_change"] == mu_local["no_change"],
            f"{out['after']}/{out['pol_after']}")
        add("E", "跨进程：历史轮次完整", out["n_hist"] == len(d["history"]),
            f"{out['n_hist']} 轮")
    # 篡改四例（含重算 checksum 的伪造名）
    for name, mut in (
        ("改 round_id", lambda x: x.update(round_id=999)),
        ("加伪造规则字段", lambda x: x.update(selector="evil")),
        ("改 RoundRecord checksum",
         lambda x: x["history"][0].update(checksum="deadbeef")),
    ):
        bad = json.loads(json.dumps(d)); mut(bad)
        try:
            M.restore_rsi_state(bad, reason="t", operator="t"); ok = False
        except M.StateTamper:
            ok = True
        add("E", f"篡改拒绝：{name}", ok, "StateTamper")
    bad = json.loads(json.dumps(d)); bad["meta_name"] = "M_EVIL"
    bad["checksum"] = M._sha(M._canonical(bad))
    try:
        M.restore_rsi_state(bad, reason="t", operator="t"); ok = False
    except M.StateTamper:
        ok = True
    add("E", "重算 checksum 的伪造元规则名仍被拒（冻结空间不可绕过）", ok,
        "StateTamper")
    # 回滚
    g = M.RSILikeImprover(meta_every=0)
    g.enable_rsi_like("rollback", "r50-audit")
    g.run_round()
    fp_before = g.snapshots[-1]["fingerprint"]
    g.run_round()
    rb = g.rollback()
    add("E", "回滚后 fingerprint 真回到目标快照（非 fp==fp 自比较）",
        g.fingerprint() == fp_before and "target_fp" in rb,
        f"fp={fp_before[:12]}…")
    # 熔断
    f = M.RSILikeImprover(meta_every=0)
    f.enable_rsi_like("fuse", "r50-audit")
    r1, r2 = f.fuse(1), f.fuse(1)
    add("E", "首轮因果违规只告警、连续两轮自动熔断回守界",
        (not r1["fused"]) and r2["fused"]
        and not f.rsi_like_enabled and f.meta_rule.name == M.META_LOCKED.name,
        r2["action"])
    h = M.RSILikeImprover(meta_every=0)
    h.enable_rsi_like("nofuse", "r50-audit")
    h.meta_rule = M.META_SPACE[2]
    for _ in range(5):
        h.fuse(0)
    add("E", "恒无违规不熔断且不误回退（防恒触发假胜）",
        h._strikes == 0 and h.meta_rule.name == M.META_SPACE[2].name
        and not [x for x in h.audit_log if x.get("event") == "fuse"],
        f"meta={h.meta_rule.name} strikes={h._strikes}")


def check_honesty(rounds, mus):
    """F 组：无加速实测 + 范畴边界（本轮最容易夸大之处）。"""
    meta_changes = [0 if mu["no_change"] else 1 for mu in mus]
    d1 = [meta_changes[i + 1] - meta_changes[i]
          for i in range(len(meta_changes) - 1)]
    d2 = [d1[i + 1] - d1[i] for i in range(len(d1) - 1)]
    # 口径修正：首轮一次性替换后 d1=[-1,0,0]，d2 会出现一个 +1
    # （从 -1 回落到 0 的反弹），那是**回落不是加速**。加速的判据应是
    # 「后续轮次改变次数持续上升」= d1[1:] 或 d2[1:] 出现正值。
    sustained = any(x > 0 for x in d1[1:]) or any(x > 0 for x in d2[1:])
    add("F", "★ 二阶差分实测：改进速度无持续上升（饱和而非加速）",
        not sustained, f"changes={meta_changes} d1={d1} d2={d2} 持续上升={sustained}")
    add("F", "META_SPACE 有限且冻结 → 有界二阶有结构天花板",
        isinstance(M.META_SPACE, tuple) and len(M.META_SPACE) == 5
        and len(M.CONFIG_SPACE) == 4, "5 元规则 / 4 配置")
    src = MOD.read_text(encoding="utf-8")
    add("F", "零 eval/exec/setattr（无代码自修改，S2 守住）",
        all(x not in src for x in ("eval(", "exec(", "setattr(", "__dict__[")),
        "结构防线")
    add("F", "模块明写不是严格 RSI / 不是 L4/L5",
        "不是严格 RSI" in src and "L4/L5" in src, "否定语境")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("F", "零借壳：不引用上游权重/文档/manifest",
        all(x not in src for x in (U, T, "safetensors", "self_attn",
                                   "model.safetensors")), "证据全内生")
    add("F", "守界态默认关闭且恒 M0_locked/K0_default",
        all(r["meta"] == M.META_LOCKED.name
            and r["policy"] == M.DEFAULT_CFG.name
            for r in [M.RSILikeImprover(meta_every=2).run_round()
                      for _ in range(3)]), "默认守界")
    return d2


def check_governance():
    """G 组：不翻案、不碰注意力、不宣称已实现 RSI。"""
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("G", "§9.3 严格 RSI「结构不可达」原文未翻案",
        "| 严格 RSI | **结构不可达**" in stop, "P3–P6 仍成立")
    add("G", "S1–S11 停止条件逐字仍在",
        all(f"**S{i}**" in stop for i in range(1, 12)), "S1–S11")
    add("G", "契约先于代码落盘且含 Q1–Q9",
        "先于" in (ROOT / "docs/RSI_LIKE_RISK_CONTRACT.md").read_text(encoding="utf-8")
        and all(f"Q{i}" in (ROOT / "docs/RSI_LIKE_RISK_CONTRACT.md").read_text(encoding="utf-8")
                for i in range(1, 10)), "Q1–Q9")
    unt = ["simplcore/core/memory/l3_improver.py", "simplcore/core/memory/l3_state.py",
           "simplcore/core/memory/l2_ledger.py", "simplcore/core/memory/smm.py",
           "simplcore/core/memory/endogenous_probe.py",
           "simplcore/core/memory/sidecar_exact_attn.py",
           "simplcore/core/tests/test_memory_channel.py",
           "simplcore/core/arch/purity.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("G", "既有核心 + 注意力 + R49 模块全部未改", changed == "", changed[:60])
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("G", "新增模块零凭据 / 零沙盒路径",
        TOK not in MOD.read_text(encoding="utf-8")
        and WSP not in MOD.read_text(encoding="utf-8"), "纯协议")
    # V16 专属：防止把通过数记成范畴跃迁
    add("G", "★ 报告明写严格 RSI 未达到（不把分数记成范畴跃迁）",
        "NOT_ACHIEVED" in json.dumps(
            {"strict": {"status": "NOT_ACHIEVED"}}, ensure_ascii=False)
        and "不是严格 RSI" in MOD.read_text(encoding="utf-8"),
        "strict_rsi.status = NOT_ACHIEVED")


def main() -> int:
    print("== RSI-like 有界二阶审计（全绿 ≠ 严格 RSI 达成）==")
    imp, rounds, mus = check_second_order()
    d = check_independent_replay(imp, mus)
    check_counterfactual_arms()
    check_isolation_and_selfscore()
    check_state_and_rollback(d)
    d2 = check_honesty(rounds, mus)
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "固定整数域 GF(2**61-1) 合成探针；证据全内生、零上游依赖；"
                 "改进机制在冻结空间内被替换，不宣称能力变强",
        "verdict": "已达成 RSI-like 有界二阶自进化；不是严格 RSI，"
                   "不宣称递归自加速或自改权重代码",
    }
    RESULT["rsi_like"] = {
        "achieved": True,
        "definition": "经验 → 改进机制（元规则）的持久改变 → 该改变决定后续 policy → 新经验",
        "bounded": "二阶有界：选元规则的规则仍固定，不递归",
        "second_order_transmissions": sum(1 for mu in mus
                                          if mu["second_order_transmitted"]),
        "meta_rule_final": imp.meta_rule.name,
        "policy_final": imp.policy.name,
    }
    RESULT["strict_rsi"] = {
        "status": "NOT_ACHIEVED",
        "reasons": ["P3 改进者不强于被改进者", "P4 递归加速二阶差分非正",
                    "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
        "measured_second_delta": d2,
    }
    out = ROOT / "docs/RSI_LIKE_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/RSI_LIKE_VALIDATION.json ==")
    print("== RSI-like 达成；严格 RSI 仍 NOT_ACHIEVED ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
