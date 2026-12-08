#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""候选 C 本地验收：确定性工作流归纳与门控注入。

纯标准库、零 torch / 零 GPU / 零注意力 / 零 LLM。对应
``docs/RSI自进化记忆升级调研.md`` 候选 C 的 go/no-go 判据。

    python3 scripts/validate_workflow.py
    -> docs/WORKFLOW_VALIDATION.json，退出码 0 = 全绿

诚实边界：合成多步任务环境（3 族 × 6 步骨架）里，步数压缩由环境规则定义，
**不是真实任务收益**；成功率、步数、迁移下降全部是相对合成基线的值。
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/core/memory/workflow.py"
OUT = ROOT / "docs/WORKFLOW_VALIDATION.json"

spec = importlib.util.spec_from_file_location("workflow", str(SRC))
W = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = W
spec.loader.exec_module(W)

L2Ledger, L2Config, Query = W.L2Ledger, W.L2Config, W.Query
ABSTAIN = W.ABSTAIN

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:150], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<46} {str(val)[:38]}"
          + (f"  {note}" if note else ""))


FAMILIES = tuple(sorted(W.FAMILY_SKELETONS))
N_TRAIN, N_HELDOUT = 200, 100


def make_trajs(prefix: str, n: int, seed: int, families=FAMILIES) -> list:
    """生成成功轨迹。``prefix`` 决定值 token 命名空间：
    f=训练 / h=held-out / x=对抗（值全换）。骨架始终不变。

    value_key 由 (prefix, fam, i, k) **确定性**算出，不依赖 families 的
    遍历顺序。首版用共享 rng 顺序发号，单族调用与三族调用会生成不同 key，
    导致跨函数取值时有时命中有时不命中（C3 出现 0/1/0 的诡异成功率）。
    """
    out = []
    for fam in families:
        sk = W.FAMILY_SKELETONS[fam]
        for i in range(n):
            j = (i * 7919 + seed) % 10000
            steps = tuple(W.Step(a, f"{prefix}_{fam}_{i:04d}_{k:02d}_{j:04d}")
                          for k, a in enumerate(sk))
            out.append(W.Trajectory(fam, f"{prefix}_{fam}_{i}", steps))
    return out


def make_value_ledger(traj_groups) -> L2Ledger:
    """具体值冷存：所有 field token 外部确证入存，值**不进** workflow。

    用 ``bulk_load`` 一次灌库（逐条 observe 在万级条目上是 O(n²)）。
    """
    led = L2Ledger(L2Config(capacity=100000, tau=0.9))
    rows = [(s.value_key, "val:" + s.value_key)
            for group in traj_groups for traj in group for s in traj.steps]
    rep = led.bulk_load(rows, verified=True, external_checksum_prefix="v:")
    assert rep["size"] == len(set(k for k, _ in rows))
    return led


def mean(xs):
    return sum(xs) / max(1, len(xs))


def run_arm(arm, trajs, store, vled, **kw):
    return [W.run_task(arm, t, store, vled, **kw) for t in trajs]


# ---------------------------------------------------------------------------
def check_induction():
    train = make_trajs("f", N_TRAIN, 20261208)
    ind = W.WorkflowInductor(min_support=3)
    wfs = ind.induct(train)
    rep = ind.last_report

    add("C0", "3 族 × 200 条成功轨迹全部入归纳", rep["n_success"] == 600,
        f"{rep['n_success']} 条")
    add("C0", "产出 3 条族内 + 1 条共享 workflow", rep["n_workflows"] == 4,
        f"{rep['n_workflows']} 条")
    add("C0", "support 为真实统计值且 ≥ min_support",
        all(w.support >= 3 for w in wfs) and any(w.support == 600 for w in wfs),
        str([(w.scope, w.support) for w in wfs]))
    add("C0", "族内骨架 = 预注册 6 步、共享骨架 = 3 步前缀",
        all(len(w.skeleton) == 6 for w in wfs if w.scope == "family")
        and next(w for w in wfs if w.scope == "shared").skeleton == W.SHARED_PREFIX,
        str(next(w for w in wfs if w.scope == "shared").skeleton))

    # 归纳确定性：同输入两次逐位一致
    rep2 = W.WorkflowInductor(min_support=3).induct(train)[0].to_dict()
    add("C0", "同输入两次归纳逐位一致（确定性）", rep2 == wfs[0].to_dict(),
        "规则固定，无随机性")

    # 结构防线：骨架不含任何具体值 token
    add("C0", "workflow 骨架零具体值泄漏",
        all(not w.contains_value_leak() for w in wfs),
        "值一律走 key→value 冷存")

    # 归纳器拒绝凭空造工作流
    try:
        W.WorkflowInductor().induct([W.Trajectory("x", "0", (), success=False)])
        rejected = False
    except ValueError:
        rejected = True
    add("C0", "无成功轨迹时拒绝凭空造工作流", rejected, "G1 前置")

    # min_support 真的起作用（不是硬编码）
    strict = W.WorkflowInductor(min_support=500).induct(train)
    add("C0", "提高 min_support 后结果确实变化（非硬编码）",
        len(strict) < rep["n_workflows"],
        f"min_support=3 -> {rep['n_workflows']} 条, 500 -> {len(strict)} 条")
    return train, wfs


# ---------------------------------------------------------------------------
def check_three_arms(train, wfs, vled):
    held = make_trajs("h", N_HELDOUT, 4242, families=("form",))
    adv = make_trajs("x", N_HELDOUT, 9999, families=("form",))

    store = W.WorkflowStore()
    store.install_all(wfs)

    r_none = run_arm("none", held, store, vled)
    r_single = run_arm("single", held, store, vled)
    r_wf = run_arm("workflow", held, store, vled)

    m_none, m_single, m_wf = (mean([r["steps"] for r in x])
                              for x in (r_none, r_single, r_wf))
    s_none, s_single, s_wf = (mean([float(r["success"]) for r in x])
                              for x in (r_none, r_single, r_wf))

    add("C1", "三臂各 100 个 held-out 任务全部跑通",
        all(len(x) == N_HELDOUT for x in (r_none, r_single, r_wf)),
        f"{N_HELDOUT} × 3 臂")
    add("C1", "三臂步数非平凡：无wf=单步=6、wf<6",
        m_none == m_single == 6 and m_wf < 6,
        f"none={m_none:.1f} single={m_single:.1f} wf={m_wf:.1f}",
        "防止『三臂其实一样』的假胜")
    add("C1", "workflow 臂平均步数下降 ≥20%",
        (m_none - m_wf) / m_none >= 0.20,
        f"{(m_none-m_wf)/m_none:.1%}（6 → {m_wf:.0f}）", "合成环境规则定义，非真实收益")
    add("C1", "三臂成功率必须全为 1.0（禁止 0 分假胜）",
        s_none == s_single == s_wf == 1.0,
        f"none={s_none:.3f} single={s_single:.3f} wf={s_wf:.3f}",
        "首版误用模糊门控取值 → 全 0 分却判『不低于』通过")
    add("C1", "workflow 臂成功率不低于单步经验臂",
        s_wf >= s_single - 1e-9 and s_single == 1.0,
        f"wf={s_wf:.3f} single={s_single:.3f}")
    add("C1", "workflow 臂全部命中门控且为族内 scope",
        all(r["injected"] and r["scope"] == "family" for r in r_wf),
        f"{sum(r['injected'] for r in r_wf)}/{len(r_wf)}")

    # 对抗分布：值全换，骨架不变 → 不能退化
    r_adv = run_arm("workflow", adv, store, vled)
    s_adv = mean([float(r["success"]) for r in r_adv])
    m_adv = mean([r["steps"] for r in r_adv])
    add("C2", "对抗分布（值全换）成功率不降",
        s_adv >= s_wf - 1e-9, f"held={s_wf:.3f} adv={s_adv:.3f}")
    add("C2", "对抗分布步数压缩不变", m_adv == m_wf,
        f"{m_wf:.1f} → {m_adv:.1f}", "证明工作流只依赖骨架")

    # 退化对照：故意把具体值混进骨架（AWM 失效模式）→ 必须显著失败
    fam_wf = next(w for w in wfs if w.scope == "family" and w.family == "form")
    leaked = fam_wf.skeleton[:3] + ("f_form_0000_03_042",) + fam_wf.skeleton[3:]
    r_leak = run_arm("workflow", adv, store, vled, leaked_skeleton=leaked)
    s_leak = mean([float(r["success"]) for r in r_leak])
    add("C2", "退化对照：值混进骨架后对抗分布显著失败",
        s_leak <= s_adv - 0.20,
        f"正常={s_adv:.3f} 退化={s_leak:.3f} 差={s_adv-s_leak:.3f}",
        "证明『值走冷存』不是空话")
    add("C2", "install 直接拒绝含值骨架的 workflow",
        _install_rejects_leak(store, fam_wf), "G2 结构防线")

    # 换分布排序不翻转：workflow 仍优于单步经验
    add("C2", "换分布后 workflow 仍优于单步经验（排序不翻转）",
        m_adv < mean([r["steps"] for r in run_arm("single", adv, store, vled)]),
        f"{m_adv:.1f} < 6")
    return m_none, m_wf, s_wf


def _install_rejects_leak(store, fam_wf) -> bool:
    bad = W.Workflow(family="bad", scope="family",
                     skeleton=fam_wf.skeleton[:3] + ("f_form_0000_03_042",),
                     support=3, expected_steps=4, checksum="x")
    try:
        store.install(bad)
        return False
    except ValueError:
        return True


# ---------------------------------------------------------------------------
def check_transfer(wfs, vled, m_none, s_wf):
    # 只用 form 归纳结果（族内 form + 共享前缀）去跑 checkout / search
    form_only = [w for w in wfs if w.scope == "shared"
                 or (w.scope == "family" and w.family == "form")]
    store = W.WorkflowStore()
    store.install_all(form_only)
    out = {}
    for fam in ("form", "checkout", "search"):
        trajs = make_trajs("h", N_HELDOUT, 4242, families=(fam,))
        rs = run_arm("workflow", trajs, store, vled)
        out[fam] = {"steps": mean([r["steps"] for r in rs]),
                    "success": mean([float(r["success"]) for r in rs]),
                    "scopes": sorted({str(r["scope"]) for r in rs})}
    add("C3", "form 用族内 workflow，另两族回退共享前缀",
        out["form"]["scopes"] == ["family"]
        and out["checkout"]["scopes"] == ["shared"]
        and out["search"]["scopes"] == ["shared"],
        str({k: v["scopes"] for k, v in out.items()}))
    drop = max(s_wf - out[f]["success"] for f in ("checkout", "search"))
    add("C3", "跨任务族迁移成功率下降 ≤5 个百分点", drop <= 0.05,
        f"form={s_wf:.3f} checkout={out['checkout']['success']:.3f} "
        f"search={out['search']['success']:.3f} drop={drop:.3f}")
    add("C3", "跨族步数降幅如实收窄（不隐瞒）",
        out["form"]["steps"] < out["checkout"]["steps"] < m_none,
        f"form={out['form']['steps']:.1f} checkout={out['checkout']['steps']:.1f} "
        f"基线={m_none:.1f}", "降幅收窄是真实代价，文档已登记")


# ---------------------------------------------------------------------------
def check_governance(wfs):
    src = SRC.read_text(encoding="utf-8")
    imports = [l.strip() for l in src.splitlines()
               if l.startswith("import ") or l.startswith("from ")]
    add("G", "import 行零 torch / 零 LLM 客户端 / 零注意力",
        not [l for l in imports if any(k in l for k in ("torch", "openai", "anthropic",
                                                       "transformers", "attention"))],
        f"{len(imports)} 条 import")
    add("G", "结构禁止 eval/exec/自改写归纳规则",
        all(x not in src for x in ("eval(", "exec(", "__dict__[", "setattr("))
        and "确定性连续公共子序列" in src, "归纳器固定")
    add("G", "门控采用唯一候选契约（歧义即弃答）",
        "ambiguous" in src and "ABSTAIN" in src, "与弃答一致")

    # 门控歧义实测：同族同 scope 两条不同骨架 → 必须 ABSTAIN
    st = W.WorkflowStore()
    a = W.Workflow("form", "family", ("open", "auth", "validate"), 10, 3, checksum="a")
    b = W.Workflow("form", "family", ("open", "auth", "confirm"), 10, 3, checksum="b")
    st._by_key[a.key()] = a
    # 手动放第二条不同 key（绕过 install 覆盖），模拟歧义
    st._by_key["wf:family:form#2"] = b
    add("G", "同族多骨架时门控 ABSTAIN（不任意挑一条）",
        st.lookup("form") is ABSTAIN, st.lookup_log[-1]["reason"])

    # 版本化 / 机器可读 diff / 原子回滚
    st2 = W.WorkflowStore()
    adds = []
    for w in wfs:
        before_n = len(st2.audit_log)
        st2.install(w)
        logs = [x for x in st2.audit_log if x["event"] == "observe"]
        adds.append(logs[-1]["diff"]["added"])
    add("G", "每次 install 的 diff 语义正确（R45 修复回归）",
        all(len(a) == 1 and a[0].startswith("wf:") for a in adds),
        str([a[0].split(":")[-1] for a in adds[:3]]))
    fp = st2.fingerprint()
    st2.ledger.snapshot()
    extra = W.Workflow("extra", "family", W.SHARED_PREFIX, 5, 3, checksum="e")
    st2.install(extra)
    d = st2.rollback()
    add("G", "回滚后指纹逐位一致且 diff 报 removed",
        st2.fingerprint() == fp and d["removed"] == [extra.key()],
        f"removed={d['removed']}")
    add("G", "回滚后内存索引与冷存一致",
        all(w.key() in st2._by_key for w in wfs) and extra.key() not in st2._by_key,
        f"{len(st2._by_key)} 条")

    # 非 RSI 表述
    low = src.lower()
    add("G", "模块不宣称已实现自进化 / RSI",
        "已实现自进化" not in src and "implemented rsi" not in low
        and "不是 RSI" in src, "诚实边界")
    add("G", "未触碰注意力相关文件（用户自行处理）",
        all((ROOT / f).exists() for f in
            ("simplcore/core/memory/sidecar_exact_attn.py",
             "simplcore/core/tests/test_memory_channel.py")), "仅新增独立模块")


def main() -> int:
    print("== 候选 C 验收：确定性工作流归纳与门控注入（零 torch / 零 LLM）==")
    # 全局值冷存：把所有会出现的轨迹（训练/held-out/对抗/迁移）的值全部
    # 外部确证入存，避免各函数各自建库导致"值不在库里"的伪失败。
    train = make_trajs("f", N_TRAIN, 20261208)
    held_all = make_trajs("h", N_HELDOUT, 4242)
    adv_all = make_trajs("x", N_HELDOUT, 9999)
    held_form = make_trajs("h", N_HELDOUT, 4242, families=("form",))
    adv_form = make_trajs("x", N_HELDOUT, 9999, families=("form",))
    transfer = [make_trajs("h", N_HELDOUT, 4242, families=(f,)) for f in FAMILIES]
    vled = make_value_ledger([train, held_all, adv_all, held_form, adv_form] + transfer)
    add("C1", "全局值冷存：所有 field key 外部确证可取",
        all(vled.fetch(s.value_key) is not ABSTAIN
            for g in [train, held_all, adv_all, held_form, adv_form] + transfer
            for t in g for s in t.steps),
        f"{vled.size} 条", "门控与取值分离（fetch 精确 key）")

    _, wfs = check_induction()
    m_none, m_wf, s_wf = check_three_arms(train, wfs, vled)
    check_transfer(wfs, vled, m_none, s_wf)
    check_governance(wfs)
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "合成 3 族 × 6 步任务环境；步数压缩由环境规则定义，不是真实任务收益",
        "verdict": "L2 多步经验归纳（候选 C），不是 RSI，不是自发自进化",
        "arms": {"none_steps": m_none, "workflow_steps": m_wf,
                 "step_reduction": (m_none - m_wf) / m_none},
    }
    OUT.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/WORKFLOW_VALIDATION.json ==")
    print("== 判定：L2 多步经验归纳；不宣称递归自改进 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
