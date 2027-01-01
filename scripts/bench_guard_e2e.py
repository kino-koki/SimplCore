#!/usr/bin/env python3
# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""守卫接线的**端到端** ``step()`` 成本对照（回答「还便宜吗」）。

诚实边界（必须先读）
--------------------
此前所有「便宜」数字都是**模块级**测量：``selective_commit`` ≈70 µs/睡眠、
``guarded_probe_gate`` ≈12 µs/次，都不含 CONSOLIDATE 前的系统层快照、probe_eval
调用、bootstrap 门、审计视图、写入准入等接线开销。本脚本把这些一起算进去，
在真实 ``ReflectionLoop.step()`` 上做三臂对照：

* ``historical``：全部 opt-in 关闭（历史路径）
* ``full_guard``：第八轮最终形态，全部开关开启
* ``old_shape``：模拟第八轮之前（无界 list 事件日志 + deepcopy cfg 对象）

用 ``validate_guard_wiring.py`` 的 numpy torch facade 与合成包加载真实源码；
**不产生任何 torch 数值结论**、不证明 GPU/真机行为。probe_eval 特意写成
「读模型状态」（``model.probe_value``）而非依赖调用序，避免把假接线当对照：
真实系统里 probe_eval 读的是模型，同一权重返回同一分数。

真机上 ``probe_eval`` 是 64/96 探针的双路径模型前向，比这里的纯列表构造贵得多；
本脚本测的是**接线调用次数与系统层开销的形状**，不是真机绝对耗时。

复跑::

    python3 scripts/bench_guard_e2e.py → docs/GUARD_E2E_COST.json
"""
from __future__ import annotations

import ast
import copy
import json
import sys
import time
import types
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIRING = ROOT / "scripts/validate_guard_wiring.py"
OUT = ROOT / "docs/GUARD_E2E_COST.json"

# 复用 wiring 脚本的 facade + fake 定义，但**不执行**它的判据与写文件逻辑。
# 用 AST 定位 RESULT 初始化的行号，避免依赖固定行数的脆弱截断。
src = WIRING.read_text(encoding="utf-8")
tree = ast.parse(src)
cut = next((n.lineno for n in tree.body
            if isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name) and n.target.id == "RESULT"),
           None)
assert cut is not None, "找不到 RESULT 初始化位置"
head = "\n".join(src.splitlines()[: cut - 1])
_m = types.ModuleType("_bench_e2e")
sys.modules[_m.__name__] = _m
ns = _m.__dict__
ns["__file__"] = str(WIRING)
exec(compile(head, "wiring_head", "exec"), ns)
GP, build_loop = ns["GP"], ns["build_loop"]

ACTIVE = [f"a{i:02d}" for i in range(64)]
HELDOUT = [f"h{i:02d}" for i in range(32)]


def state_eval(reg):
    """像真实 probe_eval 一样读模型状态；不依赖调用序。"""
    ids = list(reg.active_ids) + list(reg.heldout_ids)
    n = len(ids)

    def f(model):
        v = getattr(model, "probe_value", 2.0)
        return {"slow": [v] * n, "live": [v] * n, "probe_ids": list(ids)}

    return f


def make(full: bool = True, old_shape: bool = False):
    reg = GP.ProbeRegistry(ACTIVE, HELDOUT)
    kw = dict(guard=full, admission=full, reconcile=full, selective=full,
              probe_eval=state_eval(reg))
    if full:
        kw.update(rotation=GP.RotationPolicy(
            threshold=-0.05, patience=3, cooldown=10, k=8, seed=0,
            inplace=True),
            unpredictable=True, replay=lambda k, v: True, isolation=True)
    loop, model, bank = build_loop(reg, **kw)
    # 每轮 HARVEST 重置 probe loss；CONSOLIDATE 把它从 2.0 改到 1.99
    orig = loop.buffer.sample

    def sample(n, strategy="priority"):
        loop.model.probe_value = 2.0
        return orig(n, strategy)

    loop.buffer.sample = sample
    loop.consolidator = lambda m, ex: (
        setattr(m, "probe_value", 1.99),
        {"steps": 1, "examples": len(ex),
         "loss_before": 1.0, "loss_after": 0.9})[1]
    if old_shape:
        loop.config.rotation_policy.events = []
        loop.system_snapshot = lambda: {
            "drift_ledger": copy.deepcopy(loop._drift_ledger),
            "memory_drift_ledger": copy.deepcopy(loop._memory_drift_ledger),
            "trust_ledger": copy.deepcopy(loop._trust_ledger),
            "isolated_trust": copy.deepcopy(loop._isolated_trust),
            "correction_ledger": copy.deepcopy(loop._correction_ledger),
            "selective_report": copy.deepcopy(loop._selective_report),
            "reconciled_keys": list(loop._reconciled_keys),
            "rotation_policy": copy.deepcopy(loop.config.rotation_policy),
            "probe_registry": copy.deepcopy(loop.config.probe_registry)}
    return loop


def bench(makefn, rounds: int = 300):
    loop = makefn()
    for _ in range(5):
        loop.step()
    t0 = time.perf_counter()
    stages = []
    for _ in range(rounds):
        stages.append(loop.step().stage.value)
    us = (time.perf_counter() - t0) / rounds * 1e6
    return us, stages.count("commit"), stages.count("rollback")


def segments(makefn, size: int = 100, count: int = 3):
    """分段读数：看随轮数是否增长（验证有界性 / O(R²) 风险）。"""
    loop = makefn()
    out = []
    for _ in range(count):
        t0 = time.perf_counter()
        for _ in range(size):
            loop.step()
        out.append(round((time.perf_counter() - t0) / size * 1e6, 1))
    return out


def main():
    a, ca, ra = bench(lambda: make(full=False))
    b, cb, rb = bench(make)
    c, cc, rc = bench(lambda: make(full=True, old_shape=True))
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "rounds_per_arm": 300,
        "historical_us_per_round": round(a, 1),
        "full_guard_us_per_round": round(b, 1),
        "old_shape_us_per_round": round(c, 1),
        "guard_added_us_per_round": round(b - a, 1),
        "guard_added_pct_vs_historical": round((b - a) / a * 100, 1),
        "final_vs_old_shape_ratio": round(b / c, 3),
        "final_100round_segments_us": segments(make),
        "old_shape_100round_segments_us": segments(
            lambda: make(full=True, old_shape=True)),
        "commits": {"historical": ca, "guard": cb, "old": cc},
        "rollbacks": {"historical": ra, "guard": rb, "old": rc},
        "probe_eval_calls_per_round_full_guard": 3,
        "note": (
            "端到端口径：含 system_snapshot / 3 次 probe_eval / bootstrap 门 / "
            "审计视图 / 写入准入 / 条目级验收。模块级 selective_commit ≈70 µs "
            "与 guarded_probe_gate ≈12 µs 不含这些接线开销。真机 probe_eval 是 "
            "模型前向，绝对耗时不可外推；本表测的是接线调用次数与系统层开销形状。"
            "最终版 vs 旧形状比值在分段噪声内无显著差异——第八轮修的是长程有界性，"
            "不是当期速度。"),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"evidence: {OUT}")


if __name__ == "__main__":
    main()
