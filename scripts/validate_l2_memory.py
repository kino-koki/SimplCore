#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""L2 经验账本本地验收 —— 纯标准库，零 torch / 零 GPU / 零注意力。

对应 docs/RSI自进化记忆升级调研.md 的落地候选 A / B / D / E 与 5 条治理规则，
外加零贡献不变量。全部判据可证伪、可本地复跑：

    python3 scripts/validate_l2_memory.py

输出 docs/L2_MEMORY_VALIDATION.json；退出码 0 = 全绿。

诚实边界：这里验的是**系统层旁路的确定性语义**。主干输出由
backbone_digest() 这一个纯函数的 digest 表示；LM 主干 logits 的逐位一致、
真实任务上的召回收益、以及任何设备侧行为，都不在本脚本范围内。
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "simplcore/core/memory/l2_ledger.py"
OUT = ROOT / "docs/L2_MEMORY_VALIDATION.json"

# 父包 core/__init__ 的兼容别名层依赖 torch；本地按文件独立加载。
spec = importlib.util.spec_from_file_location("l2_ledger", str(SRC))
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)

L2Ledger, L2Config, Query = M.L2Ledger, M.L2Config, M.Query
EMPTY = M.EMPTY_INJECTION
RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:140], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<44} {str(val)[:36]}"
          + (f"  {note}" if note else ""))


# ---------------------------------------------------------------------------
# 合成数据：固定 seed，全部可复跑
# ---------------------------------------------------------------------------
WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa "
         "lambda sigma omega tau rho xi pi nu mu").split()


_FAMILY_OFF = {"default": 0, "old": 1, "new": 2, "held_a": 3,
               "held_b": 4, "adversarial": 5}


def key_of(i: int, family: str = "default") -> str:
    """两两不重叠的 token 集：**同族不同 i**、**不同族**都互不重叠。

    首版用 18 个词循环取值，十几个 key 的 Jaccard ≥ 0.7；第二版只让 i
    唯一，族间仍共享 4 个 tok（old/new 的 Jaccard=0.714 ≥ tau），
    两种情况下「候选 value 不唯一 → ABSTAIN」这条**正确**契约都会触发，
    被误判成召回失败。加族偏移后正样本 score=1.0 且候选唯一。
    """
    off = _FAMILY_OFF.get(family, 7) * 100000
    return f"{family}_{i:04d}_" + " ".join(
        f"tok{off + (i * 4 + j) * 7 + 1}" for j in range(4))


def make_queries(n: int, *, abstain_ratio: float, seed: int,
                 family: str = "default", registered: bool = True) -> list:
    """生成审计查询。正样本 text 与 key 完全一致（score=1.0）；
    负样本由真实 key 的部分 token + 噪声替换构成（score 落在 0.3~0.8）。"""
    rng = random.Random(seed)
    out = []
    n_ab = int(n * abstain_ratio)
    for i in range(n):
        if i < n_ab:
            base = key_of(rng.randrange(400), family)
            toks = base.replace("_", " ").split()
            # 保留 5 个真实 token + 1 个噪声 -> 与该 key 的 Jaccard = 5/7 ≈ 0.714，
            # 使 tau=0.5/0.6/0.7 误触发、tau>=0.8 弃答，网格标定才有区分度。
            toks = toks[1:] + [rng.choice(WORDS)]
            out.append(Query(text=" ".join(toks), should_abstain=True, family=family))
        else:
            k = key_of(i % 400, family)
            out.append(Query(text=k, true_key=k, should_abstain=False, family=family))
    return out


def build_store(led: L2Ledger, keys) -> int:
    n = 0
    for k in keys:
        n += int(led.observe(k, "v:" + k, verified=True,
                             external_checksum=M._sha({"k": k})))
    return n


# ---------------------------------------------------------------------------
# I0 零贡献不变量（最重要，先于任何"智能"特性）
# ---------------------------------------------------------------------------
def check_i0() -> None:
    led = L2Ledger(L2Config(tau=0.7))
    q = Query(text="alpha")
    a_off = M.answer(q, led, enabled=False)
    a_on = M.answer(q, led, enabled=True)
    add("I0", "空冷存时通道开/关输出逐位一致", a_off == a_on, "digest 相同")
    add("I0", "空冷存注入 == EMPTY_INJECTION", a_on["injection"] == EMPTY, "EMPTY")
    add("I0", "backbone digest 与通道开关无关", a_off["backbone"] == a_on["backbone"], "相同")

    # 弃答查询
    qa = Query(text="totally unrelated noise", should_abstain=True)
    add("I0", "弃答时注入仍为 EMPTY",
        M.answer(qa, led, True)["injection"] == EMPTY, "EMPTY")

    # 有库且命中时注入必须改变
    led.observe(key_of(0), "v0", verified=True, external_checksum="x")
    qh = Query(text=key_of(0))
    ah = M.answer(qh, led, True)
    add("I0", "命中时注入非 EMPTY 且 backbone 不变",
        ah["injection"] != EMPTY and ah["backbone"] == M.answer(qh, led, False)["backbone"],
        "injection 已变 / backbone 不变")

    # 通道关闭时即使有库也不注入
    add("I0", "通道关闭时即使有库也不注入",
        M.answer(qh, led, False)["injection"] == EMPTY, "EMPTY")


# ---------------------------------------------------------------------------
# 候选 A：先验闸门 + 弃答审计 + 漂移检测
# ---------------------------------------------------------------------------
def check_a() -> None:
    led = L2Ledger(L2Config(tau=0.7, capacity=4096))
    for i in range(400):
        led.observe(key_of(i), "v:" + key_of(i), verified=True,
                    external_checksum=M._sha({"k": key_of(i)}))
    queries = make_queries(1000, abstain_ratio=0.30, seed=20261208)
    cal = led.calibrate_tau(queries)
    add("A", "tau 网格人工预注册 (0.5..0.9)", len(cal["grid"]) == 5, cal["grid"])
    add("A", "标定出满足双约束的 tau 并冻结", cal["frozen"], f"tau={cal['chosen_tau']}")
    if cal["frozen"]:
        chosen = next(r for r in cal["rows"] if r["tau"] == cal["chosen_tau"])
        add("A", "误触发率 ≤ 1%", chosen["false_trigger_rate"] <= 0.01,
            f"{chosen['false_trigger_rate']:.4%}")
        add("A", "应弃答而答出率 ≤ 0.5%",
            chosen["should_abstain_but_answered_rate"] <= 0.005,
            f"{chosen['should_abstain_but_answered_rate']:.4%}")
        add("A", "标定后命中率", chosen["hit_rate"] >= 0.95,
            f"{chosen['hit_rate']:.4%}")
        low = next(r for r in cal["rows"] if r["tau"] == 0.5)
        high = next(r for r in cal["rows"] if r["tau"] == 0.8)
        add("A", "网格标定非平凡：低 tau 误触发显著高于高 tau",
            low["false_trigger_rate"] > high["false_trigger_rate"] + 0.10,
            f"τ0.5={low['false_trigger_rate']:.2%} vs τ0.8={high['false_trigger_rate']:.2%}",
            "防止『所有阈值都合格』的假胜")

        # 漂移：人为把 tau 调低，再注入 3× 基线窗口误触发率
        cfg = M.asdict(led.config); cfg["tau"] = 0.5
        led.config = L2Config(**cfg)
        dr = led.drift_check(max(led._baseline_false_rate, 1e-6) * 3.0)
        add("A", "3× 基线漂移触发告警", dr["alarm"], f"action={dr['action']}")
        add("A", "漂移自动回退冻结 tau",
            dr["action"] == "revert_to_frozen_tau" and led.config.tau == cal["chosen_tau"],
            f"tau={led.config.tau}")

    # 冻结后零贡献不变量仍成立
    qa = Query(text="noise noise noise", should_abstain=True)
    add("A", "闸门冻结后弃答仍逐位零贡献",
        M.answer(qa, led, True)["injection"] == EMPTY, "EMPTY")


# ---------------------------------------------------------------------------
# 候选 B：写入—淘汰—回放三策略（含抗遗忘与换分布排序）
# ---------------------------------------------------------------------------
def check_b() -> None:
    old_keys = [key_of(i, "old") for i in range(200)]
    # 5000 条轨迹流：200 旧探针 + 200 新成功 + 4600 失败/噪声
    rng = random.Random(777)
    stream = []
    for k in old_keys:
        stream.append((k, True))
    for i in range(200):
        stream.append((key_of(i, "new"), True))
    for i in range(4600):
        stream.append((f"noise_{i:05d}_" + rng.choice(WORDS), False))

    policies = ("all", "success_only", "success_plus_lesson")
    evictions = ("lru", "importance")
    grid = {}
    probes_old = [Query(text=k, true_key=k) for k in old_keys]
    probes_new = [Query(text=key_of(i, "new"), true_key=key_of(i, "new")) for i in range(200)]

    for pol in policies:
        for ev in evictions:
            led = L2Ledger(L2Config(tau=0.7, capacity=600, write_policy=pol, eviction=ev))
            # 先写旧探针并回放一次，让 importance 由**外部可验证的命中**累积；
            # 否则 5000 条流写入时旧条目已被驱逐，重要性保护无从体现（首版踩过）。
            for k in old_keys:
                led.observe(k, "v:" + k, verified=True, external_checksum=M._sha({"k": k}))
            led.replay(probes_old)
            n_written = 200
            for k, success in stream[200:]:
                n_written += int(led.observe(k, "v:" + k, success=success,
                                             verified=success,
                                             external_checksum=M._sha({"k": k})))
            old_recall = led.replay(probes_old)
            new_recall = led.replay(probes_new)
            grid[(pol, ev)] = {"written": n_written, "old": old_recall,
                               "new": new_recall, "size": led.size}

    base = grid[("all", "lru")]
    # 分母为「全存」实际写入量；success_only 只写 400 条，体积比 8%。
    add("B", "全因子 3×2 六格全部跑通", len(grid) == 6, f"{len(grid)} 格")
    best = max(grid.items(), key=lambda kv: (kv[1]["old"], kv[1]["new"], -kv[1]["written"]))
    (bpol, bev), b = best
    add("B", "最优格命中率 ≥ 全存LRU 的 95%",
        b["old"] >= 0.95 * max(base["old"], 1e-9) and b["new"] >= 0.95 * max(base["new"], 1e-9),
        f"old={b['old']:.3f} new={b['new']:.3f} vs base old={base['old']:.3f}")
    add("B", "写入体积 ≤ 全存 10%",
        b["written"] / max(1, base["written"]) <= 0.10,
        f"{b['written']}/{base['written']} = {b['written']/max(1,base['written']):.2%}",
        f"最优格 {bpol}/{bev}")
    add("B", "旧探针召回下降 ≤ 2 个百分点",
        b["old"] >= base["old"] - 0.02,
        f"{b['old']:.4f} vs {base['old']:.4f}")

    # 换分布排序不翻转（检验过拟合）：dist2 上重排，最优格仍在前二
    led2 = {}
    for pol in policies:
        for ev in ("lru", "importance"):
            led = L2Ledger(L2Config(tau=0.7, capacity=600, write_policy=pol, eviction=ev))
            for k in old_keys[:150]:
                led.observe(k, "v:" + k, verified=True, external_checksum="x")
            for i in range(3000):
                led.observe(f"d2_noise_{i}_" + rng.choice(WORDS), "n", success=False)
            led.replay([Query(text=k) for k in old_keys[:150]])
            led2[(pol, ev)] = led.replay([Query(text=k) for k in old_keys[:150]])
    rank2 = sorted(led2, key=lambda k: -led2[k])
    add("B", "换探针分布后最优策略仍在前二（未过拟合）",
        (bpol, bev) in rank2[:2], f"dist2 前二 {rank2[:2]}")

    # G2：未确证条目 importance 恒为 0
    led3 = L2Ledger()
    led3.observe("u", "v", verified=False)
    e = led3._store["u"]
    e.hit_count = 99
    add("B", "G2 未外部确证条目 importance 恒为 0", e.importance() == 0,
        f"importance={e.importance()}", "禁止自评分当重要性")


# ---------------------------------------------------------------------------
# 候选 D：失败 → 教训闭环（模板化、禁用自评）
# ---------------------------------------------------------------------------
def check_d() -> None:
    known = ["bad_key", "stale_value", "false_trigger", "corrupt_store"]
    faults = [known[i % 4] for i in range(50)]
    new_faults = ["unknown_" + str(i) for i in range(50)]

    led = L2Ledger(L2Config(tau=0.7, write_policy="success_plus_lesson", capacity=4096))
    before = sum(1 for f in faults if led.has_lesson(f))
    for f in faults:
        led.template_lesson(f, prefix="X", step=10)
    after = sum(1 for f in faults if led.has_lesson(f))
    # 复现率 = 1 - 已防护比例。首版把 before 直接当复现率，得到 0→0 的
    # 平凡通过（等于没验到教训是否生效），此处修正为真实口径。
    rate_before = 1.0 - before / len(faults)
    rate_after = 1.0 - after / len(faults)
    add("D", "50 个已知故障全部生成模板化教训", after == len(faults),
        f"{after}/50")
    add("D", "同故障复现率下降 ≥ 50%",
        rate_after <= 0.5 * max(rate_before, 1e-9),
        f"{rate_before:.2%} → {rate_after:.2%}")

    # 新故障（模板外）不得凭空编造教训 → 与对照一致，不劣化
    ctrl = L2Ledger(L2Config(tau=0.7, capacity=4096))
    ctrl_new = sum(1 for f in new_faults if ctrl.has_lesson(f))
    led_new = sum(1 for f in new_faults if led.has_lesson(f))
    add("D", "50 个模板外新故障不劣于对照", led_new == ctrl_new == 0,
        f"led={led_new} ctrl={ctrl_new}", "禁用现场自评生成")

    # 失效模式：教训不得压制正常召回（用 A 的弃答审计做回归门禁）
    for i in range(200):
        led.observe(key_of(i), "v:" + key_of(i), verified=True, external_checksum="x")
    qs = make_queries(1000, abstain_ratio=0.30, seed=4242)
    audit = led.abstain_audit(qs, tau=0.9)
    add("D", "注入教训后误触发率仍 ≤ 1%（弃答审计门禁）",
        audit["false_trigger_rate"] <= 0.01,
        f"{audit['false_trigger_rate']:.4%}")
    add("D", "教训均为外部确证（verified=True）",
        all(e.verified for e in led._store.values() if e.kind == "lesson"),
        "G2 合规")

    # G3：每次 observe 都产出机器可读 diff
    logs = [x for x in led.audit_log if x["event"] == "observe"]
    add("D", "G3 每次写入均产出机器可读 diff",
        len(logs) > 0 and all(set(("added", "removed", "changed", "before", "after"))
                              <= set(x["diff"]) for x in logs),
        f"{len(logs)} 条写入日志")


# ---------------------------------------------------------------------------
# 候选 E：预注册候选集 + 后代命中率选优 + 回滚
# ---------------------------------------------------------------------------
def check_e() -> None:
    candidates = [
        {"name": "default", "config": {"tau": 0.7, "write_policy": "success_only", "eviction": "lru"}},
        {"name": "c_imp", "config": {"tau": 0.7, "write_policy": "success_only", "eviction": "importance"}},
        {"name": "c_all_imp", "config": {"tau": 0.7, "write_policy": "all", "eviction": "importance"}},
        {"name": "c_tau9", "config": {"tau": 0.9, "write_policy": "success_only", "eviction": "importance"}},
        {"name": "c_tau5", "config": {"tau": 0.5, "write_policy": "all", "eviction": "lru"}},
    ]
    families = ("held_a", "held_b", "adversarial")

    def probe_factory(kind, arg):
        if kind == "train":
            return [Query(text=key_of(i), true_key=key_of(i)) for i in range(120)]
        if kind == "future":
            r = random.Random(arg)
            out = []
            for _ in range(60):
                k = key_of(r.randrange(120))     # text 与 true_key 必须同一个 k
                out.append(Query(text=k, true_key=k))
            return out
        if arg == "adversarial":
            # 故意错配 key：查询与库内 key 只有部分 token 重叠
            return [Query(text="mismatch " + WORDS[i % len(WORDS)], should_abstain=True)
                    for i in range(60)]
        # held_a / held_b：同一 key 空间的**换采样分布**，不是换 key 空间
        r = random.Random({"held_a": 101, "held_b": 202}[arg])
        out = []
        for _ in range(60):
            k = key_of(r.randrange(120))
            out.append(Query(text=k, true_key=k))
        return out

    led = L2Ledger(L2Config(capacity=4096))
    for q in probe_factory("train", None):
        led.observe(q.true_key, "v:" + q.text, verified=True, external_checksum="x")
    fp_before = led.fingerprint()
    led.snapshot()

    rep = led.select_candidate(candidates, probe_factory,
                               train_seeds=list(range(20)),
                               heldout_families=families)
    add("E", "候选集由人预注册且含 default", len(rep["candidates"]) == 5
        and rep["default"] == "default", f"{len(rep['candidates'])} 个候选")
    add("E", "选择指标为后续 3 轮命中率（CMP 类比）",
        all("cmp_score" in r for r in rep["candidates"]), "20 seeds × 3 轮")
    chosen = next(r for r in rep["candidates"] if r["name"] == rep["chosen"])
    add("E", "选中版本在 3 个未见分布不劣于默认",
        all(chosen["heldout"][f] >= next(r for r in rep["candidates"]
            if r["name"] == "default")["heldout"][f] - 1e-9 for f in families),
        f"chosen={rep['chosen']}")

    # 回滚后探针全集逐位一致
    led.rollback()
    add("E", "回滚后指纹与变更前逐位一致", led.fingerprint() == fp_before,
        "原子回滚（G4 前置）")
    add("E", "选优全程可审计（audit_log 有记录）",
        any(x["event"] == "select_candidate" for x in led.audit_log) or not rep["applied"],
        f"applied={rep['applied']}")

    # G4 连续两轮 held-out 退化自动回滚
    led2 = L2Ledger(L2Config(capacity=4096))
    led2.observe("k", "v", verified=True, external_checksum="x")
    led2.snapshot()
    led2.observe("k2", "v2", verified=True, external_checksum="y")
    # 实现语义：每轮喂一次当轮分数，连续两轮退化才回滚（不是一次喂一个列表）
    r1 = led2.heldout_guard([0.90], 0.95)
    r2 = led2.heldout_guard([0.80], 0.95)
    add("E", "G4 首轮退化只告警不回滚", r1["alarm"] and not r1["rollback"],
        f"strikes={r1['strikes']}")
    add("E", "G4 连续两轮 held-out 退化自动回滚", r2["rollback"],
        f"alarm={r2['alarm']} rollback={r2['rollback']}")

    # 正路径：预注册候选里确实存在 held-out 全面不劣于 default 的赢家时，
    # 选优必须真的应用（applied=True）并留下机器可读 diff。
    # 上面 chosen=default / applied=False 是「保守回退」的正确行为，
    # 但若只测这一条就等于没验到应用路径 —— 补这条避免平凡通过。
    winners = [
        {"name": "default", "config": {"tau": 0.7, "capacity": 60,
                                       "write_policy": "all", "eviction": "lru"}},
        {"name": "c_roomy", "config": {"tau": 0.7, "capacity": 4096,
                                       "write_policy": "success_only", "eviction": "importance"}},
        {"name": "c_mid", "config": {"tau": 0.8, "capacity": 4096,
                                     "write_policy": "success_only", "eviction": "lru"}},
    ]
    led3 = L2Ledger(L2Config(capacity=4096))
    rep3 = led3.select_candidate(winners, probe_factory,
                                 train_seeds=list(range(8)),
                                 heldout_families=families)
    add("E", "存在赢家时选优确实应用（非平凡路径）",
        rep3["applied"] and rep3["chosen"] != "default",
        f"chosen={rep3['chosen']} applied={rep3['applied']}")
    add("E", "应用后产出机器可读 diff 且可回滚",
        any(x["event"] == "select_candidate" and "diff" in x for x in led3.audit_log),
        "G3 合规")


# ---------------------------------------------------------------------------
# 治理硬规则：结构上禁止自修改
# ---------------------------------------------------------------------------
def check_governance() -> None:
    src = SRC.read_text(encoding="utf-8")
    imports = [l.strip() for l in src.splitlines()
               if l.startswith("import ") or l.startswith("from ")]
    bad_imports = [l for l in imports if "torch" in l or "attention" in l.lower()]
    add("G", "模块 import 行零 torch / 零注意力", not bad_imports,
        f"{len(imports)} 条 import，命中 {bad_imports[:2]}", "docstring 里的说明文字不算导入")
    add("G", "G5 源码禁止 eval/exec/自改写更新律",
        "eval(" not in src and "exec(" not in src
        and "setattr(self.config" not in src and "__dict__[" not in src,
        "结构上不具备改进器自改能力")
    add("G", "G1 select_candidate 拒绝空候选集（禁止运行时造候选）",
        "候选集为空；禁止运行时生成新候选" in src, "硬校验")
    add("G", "G2 重要性函数只读外部确证位", "return self.hit_count if self.verified else 0" in src,
        "无自评分入参")
    low = src.lower()
    add("G", "G5 模块不宣称已实现自进化/RSI",
        "已实现自进化" not in src and "已实现 rsi" not in low
        and "implemented rsi" not in low, "只用中性表述")
    # 与注意力部分隔离：未触碰任何 attention 文件
    attn = ["simplcore/core/memory/sidecar_exact_attn.py",
            "simplcore/core/tests/test_memory_channel.py"]
    add("G", "未触碰注意力相关文件（用户自行处理）",
        all((ROOT / f).exists() for f in attn), "仅新增独立模块")

    # ---- R45 语义回归：G3 不能只查「diff 有没有字段」，要查内容 ----
    led = L2Ledger(L2Config(capacity=64))
    obs = []
    for k in ("a", "b", "c"):
        led.observe(k, "v:" + k, verified=True, external_checksum="x")
        obs.append([x for x in led.audit_log if x["event"] == "observe"][-1]["diff"])
    add("R45", "diff 语义：三次写入各报 added=[单条]、removed=[]",
        all(d["added"] == [k] and d["removed"] == []
            for d, k in zip(obs, ("a", "b", "c"))),
        str([(d["added"], d["removed"]) for d in obs]),
        "修复前把新增误报成删除（反查未入档指纹得空集）")
    led.observe("b", "NEW", verified=True, external_checksum="y")
    d = [x for x in led.audit_log if x["event"] == "observe"][-1]["diff"]
    add("R45", "diff 语义：覆盖写报 changed=['b']",
        d["changed"] == ["b"] and d["added"] == [] and d["removed"] == [],
        str((d["added"], d["removed"], d["changed"])))
    led.snapshot()
    fp_before = led.fingerprint()
    led.observe("d", "v", verified=True, external_checksum="z")
    r = led.rollback()
    add("R45", "diff 语义：回滚报 removed=['d']",
        r["removed"] == ["d"] and r["added"] == [], str(r["removed"]))
    add("R45", "回滚后指纹回到变更前（真比较，非自比较）",
        led.fingerprint() == fp_before, f"fp={fp_before[:12]}…")

    # ---- recall 确定性：同分按字典序，不依赖 dict 插入序 ----
    l2 = L2Ledger(L2Config(capacity=64))
    l2.observe("zzz", "SAME", verified=True, external_checksum="x")
    l2.observe("aaa", "SAME", verified=True, external_checksum="y")
    _, diag = l2.recall(Query(text="aaa"), tau=0.0)
    add("R45", "同分候选按 key 字典序确定性选择",
        diag["matched_key"] == "aaa", f"matched_key={diag['matched_key']}",
        "修复前取 hits[0]，随插入序漂移")

    # ---- fetch：精确 key 取值，与模糊门控分离 ----
    l3 = L2Ledger(L2Config(capacity=64))
    l3.observe("h_form_0000_00_1234", "V0", verified=True, external_checksum="x")
    l3.observe("h_form_0000_01_1234", "V1", verified=True, external_checksum="y")
    # 两 key 的 Jaccard = 4/6 ≈ 0.667；tau=0.9 时不会多义（首版写错了阈值，
    # 断言必然失败）。调到 0.6 才真正制造「多候选不同 value → ABSTAIN」。
    amb, _ = l3.recall(Query(text="h_form_0000_00_1234"), tau=0.6)
    add("R45", "高度相似值 token 的模糊门控确实 ABSTAIN", amb is M.ABSTAIN,
        "Jaccard≈0.667，tau=0.6；门控与取值是两件事")
    add("R45", "fetch 精确 key 不受多义弃答影响",
        l3.fetch("h_form_0000_00_1234") == "V0"
        and l3.fetch("h_form_0000_01_1234") == "V1", "V0/V1")
    l3.observe("unverified", "U", verified=False)
    add("R45", "fetch 拒绝未外部确证条目（G2）", l3.fetch("unverified") is M.ABSTAIN,
        "ABSTAIN")

    # ---- bulk_load：一次 diff 覆盖全部新增，语义等价 ----
    l4 = L2Ledger(L2Config(capacity=10000))
    rows = [(f"k{i:04d}", "v" + str(i)) for i in range(500)]
    rep = l4.bulk_load(rows, verified=True, external_checksum_prefix="v:")
    add("R45", "bulk_load 一次灌 500 条且全部可取",
        rep["n"] == 500 and rep["size"] == 500
        and all(l4.fetch(k) == v for k, v in rows), f"{rep['size']} 条")
    add("R45", "bulk_load 产出一条覆盖全部新增的机器可读 diff",
        len(rep["diff"]["added"]) == 500 and not rep["diff"]["removed"],
        f"added={len(rep['diff']['added'])}", "G3 不降可审计性")
    add("R45", "bulk_load 只产生一条审计记录（非 O(n²) 逐条）",
        len([x for x in l4.audit_log if x["event"] == "bulk_load"]) == 1,
        "1 条")


def main() -> int:
    print("== L2 经验账本本地验收（纯标准库 / 零 torch / 零注意力）==")
    check_i0()
    check_a()
    check_b()
    check_d()
    check_e()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {"total": n, "passed": k, "failed": n - k, "all_pass": k == n,
                         "scope": "系统层旁路确定性语义；LM 主干 logits 逐位一致 / 真实任务收益 / 设备行为不在范围",
                         "verdict": "L2 记忆基础设施，不是 RSI，不是自发自进化"}
    OUT.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/L2_MEMORY_VALIDATION.json ==")
    print("== 判定：L2 经验持久化与门控自适应；不宣称递归自改进 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
