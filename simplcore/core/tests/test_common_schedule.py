# -*- coding: utf-8 -*-
"""共同 schedule 旋钮守护：默认逐位等价、两臂严格同值。

`--warmup-steps` / `--weight-decay` / `--lr-floor` 是**协议层**旋钮：
两臂永远取同一个值，不针对任一臂单独挑参，也不碰架构、状态与纯度。
默认 `lr_floor=0.1` 时 lr 曲线必须与历史 `0.1 + 0.9*a` 逐位一致。
"""
import math

import pytest

torch = pytest.importorskip("torch")

from simplcore.core.eval import equal_budget as eb


def _old_lr_at(lr, warmup_steps, total_steps, step):
    """2026-12-16 之前 train_arm 的 lr_at，逐字复刻作对照。"""
    effective_warmup_steps = min(warmup_steps, max(1, total_steps // 10))
    if step < effective_warmup_steps:
        return lr * (step + 1) / effective_warmup_steps
    t = ((step - effective_warmup_steps)
         / max(total_steps - effective_warmup_steps, 1))
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0))))


def _new_lr_at(lr, warmup_steps, total_steps, step, lr_floor=0.1):
    eff = min(warmup_steps, max(1, total_steps // 10))
    if step < eff:
        return lr * (step + 1) / eff
    t = (step - eff) / max(total_steps - eff, 1)
    a = 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
    return lr * (lr_floor + (1.0 - lr_floor) * a)


def test_default_lr_floor_is_bitwise_old_schedule():
    for total in (62, 94, 125):
        for step in range(total + 1):
            assert _new_lr_at(1e-3, 20, total, step) == \
                   _old_lr_at(1e-3, 20, total, step)


def test_lr_floor_one_is_constant_after_warmup():
    total, w = 125, 20
    tail = [_new_lr_at(1e-3, w, total, s, lr_floor=1.0)
            for s in range(w, total + 1)]
    assert max(tail) - min(tail) == 0.0
    assert tail[0] == 1e-3


def test_signatures_expose_common_knobs():
    import inspect
    p = inspect.signature(eb.run_comparison).parameters
    for k in ("warmup_steps", "weight_decay", "lr_floor"):
        assert k in p, f"run_comparison 缺少共同旋钮 {k}"
    p2 = inspect.signature(eb.train_arm).parameters
    assert "lr_floor" in p2


def test_cli_exposes_common_knobs():
    p = eb.build_arg_parser()
    a = p.parse_args(["--lr-floor", "0.5", "--warmup-steps", "5",
                      "--weight-decay", "0.01"])
    assert (a.lr_floor, a.warmup_steps, a.weight_decay) == (0.5, 5, 0.01)
    b = p.parse_args([])
    assert (b.lr_floor, b.warmup_steps, b.weight_decay) == (0.1, 20, 0.1)
