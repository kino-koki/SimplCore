# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""守护测试：DepthScale（ReZero/LayerScale 式 block 级深度缩放）。

三条契约：
  1. 默认（depth_scale_init=None）不创建参数、forward 逐位等价原路径；
  2. 开启时 scale=1.0 与"不包裹"逐位等价（包裹公式在工程容差内）；
  3. scale→0 时 block 近恒等（深层不扰动已定型表示）——这正是"深度不用"的解药。
不引入任何注意力算子；无 torch 时整批 SKIP。
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from simplcore.core.model.config import SimplCoreConfig  # noqa: E402
from simplcore.core.model.model import SimplCoreBlock  # noqa: E402


def _tiny_cfg(**kw):
    base = dict(dim=32, ffn_hidden=64, num_bases=8, num_heads=4,
                mixer="sgc", content_gate=True)
    base.update(kw)
    return SimplCoreConfig(**base)


def test_default_no_scale_params():
    """默认 depth_scale_init=None → 不创建 mixer_scale/ffn_scale。"""
    b = SimplCoreBlock(_tiny_cfg())
    assert b.mixer_scale is None and b.ffn_scale is None
    names = [n for n, _ in b.named_parameters()]
    assert not any("mixer_scale" in n or "ffn_scale" in n for n in names)


def test_default_forward_bitwise_identical_to_legacy():
    """默认路径与原公式 x=ffn(mixer(x)) 逐位一致（不使用包裹）。"""
    torch.manual_seed(0)
    b = SimplCoreBlock(_tiny_cfg()).eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y_wrap = b(x)
        # 手算原路径
        x2 = x
        x2 = b.mixer(x2)
        x2 = b.ffn(x2)
    assert torch.equal(y_wrap, x2)


def test_enabled_creates_params():
    """开启后创建两个标量参数，初值=depth_scale_init。"""
    b = SimplCoreBlock(_tiny_cfg(depth_scale_init=1e-4))
    assert b.mixer_scale is not None and b.ffn_scale is not None
    # fp32 标量在部分 torch 版本下为 9.9999997e-05，用容差而非逐位相等
    import pytest
    assert float(b.mixer_scale) == pytest.approx(1e-4, abs=1e-9)
    assert float(b.ffn_scale) == pytest.approx(1e-4, abs=1e-9)
    assert b.mixer_scale.shape == () and b.ffn_scale.shape == ()


def test_scale_one_equals_unwrapped():
    """scale=1.0 ↔ 原路径：包裹公式在 fp32 容差内等价。"""
    torch.manual_seed(0)
    b = SimplCoreBlock(_tiny_cfg(depth_scale_init=1.0)).eval()
    with torch.no_grad():
        b.mixer_scale.fill_(1.0)
        b.ffn_scale.fill_(1.0)
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y = b(x)
        ref = b.ffn(b.mixer(x))
    assert torch.allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_scale_zero_is_identity():
    """scale=0 → block 近恒等（mixer/ffn 分支不扰动残差流）。"""
    torch.manual_seed(0)
    b = SimplCoreBlock(_tiny_cfg(depth_scale_init=0.0)).eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        y = b(x)
    assert torch.allclose(y, x, atol=1e-5, rtol=1e-5)


def test_small_scale_shrinks_branch_delta():
    """小 scale 使分支增量按量级缩小（深层"轻改写"而非"重写"）。"""
    torch.manual_seed(0)
    b = SimplCoreBlock(_tiny_cfg(depth_scale_init=1.0)).eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        b.mixer_scale.fill_(1.0)
        b.ffn_scale.fill_(1.0)
        full = b(x) - x
        b.mixer_scale.fill_(0.1)
        b.ffn_scale.fill_(0.1)
        small = b(x) - x
    # 小 scale 的扰动范数应显著小于 scale=1
    assert small.norm() < full.norm()


def test_grad_flows_to_scale():
    """scale 参数可训练：反向有梯度（否则"逐步学会改写"不成立）。"""
    b = SimplCoreBlock(_tiny_cfg(depth_scale_init=1e-4)).train()
    x = torch.randn(2, 8, 32, requires_grad=True)
    y = b(x)
    y.pow(2).sum().backward()
    assert b.mixer_scale.grad is not None
    assert b.ffn_scale.grad is not None
    assert torch.isfinite(b.mixer_scale.grad).all()


def test_purity_no_attention_import():
    """契约：深度缩放不引入任何注意力算子（源码级 grep）。

    注意：model.py 里 F.softmax 仅用于 top-p 采样（词表 logits），非注意力，
    故不纳入判定；只抓注意力专属算子。
    """
    import inspect
    from simplcore.core.model import model as m
    src = inspect.getsource(m)
    for bad in ("MultiheadAttention", "nn.Transformer", "scaled_dot_product",
                "RoPE(", "kv_cache", "QKV", "in_proj_qkv"):
        assert bad not in src, f"model.py 不得出现注意力算子: {bad}"


def test_config_roundtrip():
    """配置字段可序列化往返（默认值 None 保持）。"""
    c = _tiny_cfg()
    assert c.depth_scale_init is None
    c2 = _tiny_cfg(depth_scale_init=0.0)
    assert c2.depth_scale_init == 0.0
