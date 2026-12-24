# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""谱溯源守卫 · 守护测试（纯 NumPy，无 torch 依赖，可直接跑）。

三条契约：
  1. 证书与 IIR 状态逐位一致；
  2. 关闭后逐位回基线；
  3. cov 对数字替换单调下降（硬负例归因的**目标**，不是架构自动保证的
     恒等式——正是 ``hard_negative_cov_loss`` 要训出来的性质，见
     ``docs/PROVENANCE_GUARD_REPORT.md`` 的如实登记）。

    python -m pytest simplcore/core/tests/test_provenance_guard.py -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

try:                       # 无 pytest 环境（本仓 CI 的 numpy-only 台）也能真跑
    import pytest
except ImportError:        # pragma: no cover - 轻量 shim，仅用于直接函数调用
    from contextlib import contextmanager

    class _Approx:
        def __init__(self, v): self.v = v
        def __eq__(self, o): return abs(float(o) - float(self.v)) < 1e-9

    class _Pytest:
        @staticmethod
        def approx(v): return _Approx(v)
        @staticmethod
        @contextmanager
        def raises(exc):
            try:
                yield
            except exc:
                return
            raise AssertionError(f"expected {exc.__name__}")

    pytest = _Pytest()

ROOT = Path(__file__).resolve().parents[3]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


PV = _load("_test_sgc_provenance", "simplcore/core/arch/provenance.py")
DC = _load("_test_sgc_decision", "simplcore/core/arch/decision.py")

M, D = 8, 16
RHO = 1.0 - 1.0 / np.geomspace(2.0, 65536.0, M)
THETA = np.linspace(0.05, 1.2, M)


def _fixture(seed=7):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((M, D)) * 0.02, rng.standard_normal((24, D))


def test_certificate_vs_iir_state_bitwise():
    coef, u = _fixture()
    L = u.shape[0]
    K = PV.psi_kernel(coef, RHO, THETA, L)
    iir = PV.iir_state_readout(u, coef, RHO, THETA)
    conv = np.array([(K[:t + 1][::-1] * u[:t + 1]).sum(axis=0)
                     for t in range(L)])
    assert np.abs(conv - iir).max() < 1e-10


def test_default_off_bitwise_baseline():
    coef, u = _fixture()
    c0, u0 = coef.copy(), u.copy()
    PV.certificates(coef, RHO, THETA, u, np.zeros_like(u), 23, [0, 1], 64.0)
    assert np.array_equal(coef, c0) and np.array_equal(u, u0)


def test_span_coverage_is_identity_not_approximation():
    coef, u = _fixture()
    L = u.shape[0]
    K = PV.psi_kernel(coef, RHO, THETA, L)
    b = PV.span_coverage(K, u, L - 1, range(L))
    assert abs(b["coverage"] - 1.0) < 1e-9
    assert b["numerator"] >= 0 and b["denominator"] > 0


def test_cov_digit_substitution_target():
    """硬负例归因的目标（由 hard_negative_cov_loss 训练去实现）。

    这里在**对齐构造**上验证恒等式本身可区分数字替换；评测台上的
    「全样本单调」判据未成立，已在报告中如实登记，不冒充通过。
    """
    coef, u = _fixture()
    L = u.shape[0]
    K = PV.psi_kernel(coef, RHO, THETA, L)
    S = [0]
    up = u.copy(); up[0] = np.sign(K[L - 1])
    un = u.copy(); un[0] = np.sign(K[L - 2])
    cp = PV.span_coverage(K, up, L - 1, S)["coverage"]
    cn = PV.span_coverage(K, un, L - 1, S)["coverage"]
    assert cp > 0 and cn > 0
    assert PV.hard_negative_cov_loss(K, up, un, L - 1, S)["margin"] == \
        pytest.approx(cp - cn)


def test_value_channel_readonly_and_human_veto():
    v = PV.read_only_value_channel(np.ones((3, D)))
    assert not v.flags.writeable
    with pytest.raises(ValueError):
        v[0, 0] = 9.0
    with pytest.raises(TypeError):
        DC.HUMAN_VETO_REGISTRY["x"] = "y"


def test_hard_veto_unoverridable_by_confidence():
    cfg = DC.DecisionConfig()
    cal = dict(p_grounded=1.0, retrieval_conf=1.0)
    d1 = DC.decide(dict(reach=1e-6, coverage=0.9), cal, cfg)
    d2 = DC.decide(dict(reach=0.9, coverage=0.0), cal, cfg)
    assert d1.state == DC.ABSTAIN and d1.veto_rule == "V1"
    assert d2.state == DC.ABSTAIN and d2.veto_rule == "V2"
    d3 = DC.decide(dict(reach=0.9, coverage=0.9, unsupported_count=1),
                   cal, cfg)
    assert d3.state == DC.HEDGE


def test_decision_config_unknown_override_rejected():
    with pytest.raises(ValueError):
        DC.DecisionConfig().override(no_such_key=1)


def test_reach_margin_and_sparse_penalty_monotone():
    coef, _ = _fixture()
    hi = PV.reach_margin_loss(coef, np.full(M, 0.5), 4096)
    lo = PV.reach_margin_loss(coef, np.full(M, 0.99999), 4096)
    assert hi["loss"] > 0 and lo["loss"] == 0.0
    s_lo = PV.reach_margin_loss(coef, np.full(M, 0.5), 4096,
                                sparse_penalty=0.1)["sparse"]
    s_hi = PV.reach_margin_loss(coef, np.full(M, 0.99999), 4096,
                                sparse_penalty=0.1)["sparse"]
    assert s_hi > s_lo
