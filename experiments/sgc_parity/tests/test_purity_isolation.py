# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""分支纪律测试：实验可以碰 attention，产品线一刻也不能。

这四条断言是 ``exp/sgc-purity-parity`` 的存在前提。少任何一条，
"在完全 SGC 纯度下追平 attention"就会退化成"偷偷 hybrid 一下"。
"""
from __future__ import annotations

import json

import pytest

from experiments.sgc_parity import ladder, protocol


def _report(ppl_ratio: float, ci_hi: float, *, thr_ratio: float = 1.0,
            equal: bool = True, param_dev: float = 0.01) -> dict:
    return {
        "mode": "equal_token",
        "preset": "smoke",
        "baseline": "transformer",
        "seed": 1234,
        "gates": {
            "X-equal-budget": {"passed": equal},
            "X-param-budget": {"actual_deviation": param_dev},
        },
        "budget": {
            "simplcore": {"tokens_trained": 12000,
                          "wall_seconds": 12.0 / thr_ratio},
            "transformer": {"tokens_trained": 12000, "wall_seconds": 12.0},
        },
        "paired": {
            "ppl_simplcore": 10.0 * ppl_ratio,
            "ppl_baseline": 10.0,
            "ppl_ratio_sc_over_baseline": ppl_ratio,
            "mean_loss_diff_sc_minus_baseline": ci_hi - 0.05,
            "ci95_diff": [ci_hi - 0.1, ci_hi],
            "n_windows": 16,
            "sc_wins": 8,
            "ts_wins": 8,
        },
    }


PURE = {"attention_free": True, "asserted": ["assert_pure_config",
                                             "assert_attention_free"]}


@pytest.mark.parametrize("rung", ladder.RUNGS, ids=[r.name for r in ladder.RUNGS])
def test_every_rung_is_pure(rung):
    """每一档都必须同时过配置白名单与实例级 attention_free。"""
    evidence = ladder.student_purity("smoke", rung.overrides)
    assert evidence["attention_free"] is True
    assert evidence["mixer"] not in ("attn", "hybrid", "hybrid-gqa", "hybrid-yarn")


@pytest.mark.parametrize("rung", ladder.RETIRED_RUNGS,
                         ids=[r.name for r in ladder.RETIRED_RUNGS])
def test_retired_rungs_are_explicitly_rejected(rung):
    """退役档必须被明确拒绝，不能静默忽略或悄悄构造出旧 mixer。

    L2–L6 用到的 path_gate / sgc-r / sgc-bind 已证伪并移出主干；
    定义留在 ``RETIRED_RUNGS`` 作证据链，但主干必须抛错。
    """
    with pytest.raises(ValueError) as exc:
        ladder.student_purity("smoke", rung.overrides)
    msg = str(exc.value)
    assert "retired" in msg or "unknown mixer" in msg, msg


def test_retired_rungs_not_in_active_rungs_or_name_lookup():
    """活跃阶梯与名字查表都不得包含退役档。"""
    assert {r.name for r in ladder.RUNGS}.isdisjoint(
        {r.name for r in ladder.RETIRED_RUNGS})
    assert len(ladder.RETIRED_RUNGS) == 5
    with pytest.raises(ValueError, match="已退役"):
        ladder.rungs_by_name(["L6-bind"])


def test_core_never_exports_attention():
    """产品线模型包里不允许出现 attention 符号；注册表里也不允许。"""
    from simplcore.core.arch import purity
    from simplcore.core.arch.registry import mixer_kinds
    from simplcore.core import model as core_model

    assert not (set(mixer_kinds()) & purity.ATTENTION_MIXERS)
    for name in dir(core_model):
        assert "attention" not in name.lower(), f"core.model 导出 {name}"
        assert "attn" not in name.lower(), f"core.model 导出 {name}"


def test_transformer_baseline_is_eval_only():
    """教师只能呆在评测模块，产品线 import 不到它。"""
    from simplcore.core.eval import equal_budget
    from simplcore.core import model as core_model

    assert hasattr(equal_budget, "TransformerBaseline")
    assert not hasattr(core_model, "TransformerBaseline")


def test_judge_requires_purity_evidence():
    """没有纯度证据的漂亮数字一律 invalid —— 这是本分支最硬的一条。"""
    verdict = protocol.judge(_report(1.00, 0.0), purity=None)
    assert verdict["verdict"] == "invalid"
    assert verdict["checks"]["purity"]["passed"] is False


def test_judge_parity_requires_both_tolerance_and_ci():
    ok = protocol.judge(_report(1.01, -0.05), purity=PURE)
    assert ok["verdict"] == "parity"

    worse = protocol.judge(_report(1.01, 0.02), purity=PURE)
    assert worse["verdict"] == "not_yet"
    assert "paired_ci_not_worse" in worse["reasons"][0]


def test_judge_cost_floor_can_veto():
    """靠时间堆出来的追平不算追平。"""
    slow = protocol.judge(_report(1.00, -0.05, thr_ratio=0.4), purity=PURE)
    assert slow["verdict"] == "not_yet"
    assert slow["checks"]["throughput_floor"]["passed"] is False


def test_judge_invalid_when_budget_breaks():
    broken = protocol.judge(_report(1.00, -0.05, equal=False), purity=PURE)
    assert broken["verdict"] == "invalid"


def test_rung_dry_run_writes_record(tmp_path):
    """dry_run 只验流水线接线：不训练、不评判，落一份可解析记录。"""
    rec = ladder.run_rung(
        ladder.RUNGS[0], preset="smoke", token_budget=12000, dry_run=True,
        out_dir=tmp_path, ledger_path=tmp_path / "ledger.jsonl")
    assert rec["purity"]["attention_free"] is True
    assert rec["verdict"]["verdict"] == "invalid"      # dry_run 无配对评估
    payload = json.loads((tmp_path / "L0-native.json").read_text(encoding="utf-8"))
    assert payload["report"]["mode"] == "equal_token"
    lines = (tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["rung"] == "L0-native"
