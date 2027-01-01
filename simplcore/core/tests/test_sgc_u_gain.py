# -*- coding: utf-8 -*-
"""sgc_u_gain_unit 守护：默认关闭逐位等价、开启不改不变量。

诊断依据（docs/ALL_GATES_UNIFIED.md §1.5 / docs/FIX_GAIN.md §2.2）：
历史 ``mask_bank`` 尺度 0.02 与零初始化 ``inject`` 相乘，使注入项幅度
≈ inject·0.04·||x||；AdamW 每步更新受 lr 限制，中/长训练里通路几乎打不开，
统一档退化成纯 SGC，表现为 ≥96k 预算档被 RoPE Transformer 反超。
"""
import pytest

torch = pytest.importorskip("torch")

from simplcore.core.arch.sgc_u import UnifiedSGC
from simplcore.core.arch.registry import build_mixer
from simplcore.core.model.config import SimplCoreConfig


def _cfg(**kw):
    base = dict(mixer="sgc", dim=32, num_bases=8,
                sgc_u_trapezoid=True, sgc_u_phase=True,
                sgc_u_mimo_rank=4)
    base.update(kw)
    return SimplCoreConfig(**base)


def _make(seed=0, **kw):
    torch.manual_seed(seed)
    return UnifiedSGC(dim=32, num_bases=8,
                      init_mode="linear", kernel_norm="analytic_l2", **kw)


def test_gain_off_bitwise_identical_to_history():
    """gain_unit=False 时构造与历史逐位相同（掩码尺度仍为 0.02）。"""
    a = _make(seed=7, trapezoid=True, phase=True, mimo_rank=4,
              gain_unit=False)
    b = _make(seed=7, trapezoid=True, phase=True, mimo_rank=4)
    assert not a.u_gain_unit and not b.u_gain_unit
    assert torch.equal(a.mask_bank, b.mask_bank)
    assert float(a.mask_bank.std()) == pytest.approx(0.02, abs=0.005)
    x = torch.randn(2, 11, 32)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.equal(ya, yb)


def test_gain_on_scales_mask_without_changing_params_or_state():
    """gain_unit=True 只改掩码尺度：参数数量、O(1) 状态字节均不变。"""
    a = _make(seed=7, trapezoid=True, phase=True, mimo_rank=4,
              gain_unit=False)
    b = _make(seed=7, trapezoid=True, phase=True, mimo_rank=4,
              gain_unit=True)
    assert b.u_gain_unit
    assert sum(p.numel() for p in a.parameters()) == \
           sum(p.numel() for p in b.parameters())
    assert a.streaming_state_bytes(1) == b.streaming_state_bytes(1)
    # 1/sqrt(R) = 0.5 (R=4)，相对历史放大 25×
    assert float(b.mask_bank.std()) == pytest.approx(0.5, abs=0.1)
    # 随机序列未被改动，只是整体乘了常数
    assert torch.allclose(b.mask_bank / 0.5, a.mask_bank / 0.02,
                          atol=1e-6)


def test_gain_on_injection_can_open():
    """放大掩码后 inject 只需 O(1) 量级即可产生与残差同阶的注入。"""
    m = _make(seed=3, trapezoid=True, phase=True, mimo_rank=4,
              gain_unit=True)
    x = torch.randn(2, 11, 32)
    with torch.no_grad():
        m.inject.fill_(1.0)
        o, _, _ = m._u_apply(m._project_content(x) if hasattr(m, "_project_content") else x,
                             *m._u_state(2, x.device))
    assert torch.isfinite(o).all()
    assert float(o.abs().max()) > 0.01, "增益修复后注入项应显著非零"


def test_config_and_registry_wire():
    """config 字段经 registry 正确透传，默认 False。"""
    c = _cfg()
    assert c.sgc_u_gain_unit is False
    m = build_mixer(c)
    assert isinstance(m, UnifiedSGC) and not m.u_gain_unit
    c.sgc_u_gain_unit = True
    m2 = build_mixer(c)
    assert isinstance(m2, UnifiedSGC) and m2.u_gain_unit


def test_purity_guard_still_passes():
    """增益旋钮不引入任何 attention / softmax 打分 / 位置表。"""
    from simplcore.core.arch.purity import assert_attention_free
    m = _make(seed=1, trapezoid=True, phase=True, mimo_rank=4,
              gain_unit=True)
    assert_attention_free(m)


def test_inject_init_default_is_zero_and_bitwise_equivalent():
    """inject_init 默认 0.0 ⇒ 与历史构造逐位等价。"""
    a = _make(seed=11, trapezoid=True, phase=True, mimo_rank=4)
    b = _make(seed=11, trapezoid=True, phase=True, mimo_rank=4,
              inject_init=0.0)
    assert float(a.inject) == 0.0 and float(b.inject) == 0.0
    assert torch.equal(a.mask_bank, b.mask_bank)
    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        assert torch.equal(a(x), b(x))


def test_inject_init_nonzero_opens_path_without_changing_invariants():
    """非零初值让注入通路起步即有效；参数量 / O(1) 状态 / 纯度均不变。"""
    a = _make(seed=11, trapezoid=True, phase=True, mimo_rank=4)
    b = _make(seed=11, trapezoid=True, phase=True, mimo_rank=4,
              inject_init=1.0)
    assert float(b.inject) == 1.0 and b.u_inject_init == 1.0
    assert sum(p.numel() for p in a.parameters()) == \
           sum(p.numel() for p in b.parameters())
    assert a.streaming_state_bytes(1) == b.streaming_state_bytes(1)
    x = torch.randn(2, 9, 32)
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.isfinite(yb).all()
    assert float((ya - yb).abs().max()) > 0.0, "非零初值应改变前向（通路被打开）"


def test_inject_init_wired_through_config_and_registry():
    c = _cfg()
    assert c.sgc_u_inject_init == 0.0
    m = build_mixer(c)
    assert isinstance(m, UnifiedSGC) and float(m.inject) == 0.0
    c.sgc_u_inject_init = 1.0
    m2 = build_mixer(c)
    assert isinstance(m2, UnifiedSGC) and float(m2.inject) == 1.0
    from simplcore.core.arch.purity import assert_attention_free
    assert_attention_free(m2)
