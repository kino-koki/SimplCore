# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-

"""容量利用（capacity）守护测试：损失方向性、门控缓存、模型级挂载、逐位等价。

无 torch 时整文件 SKIP（不记 FAIL）。核心不变量：
  * 默认 gate_cache 关闭 → mixer forward 逐位不变；
  * specialization：坍塌(全0.5)最大、分化更小；
  * balance：失衡大、均衡(贴近target)小；
  * 缓存 push/drain、attach/collect 生命周期正确；
  * 纯度不受影响（不引入 attention/KV/softmax路由）。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from simplcore.core.arch.capacity import (  # noqa: E402
    CapacityUtilizationLoss, GateCache, attach_gate_cache,
    bernoulli_entropy, balance_loss, collect_and_compute, collect_gates,
    specialization_loss,
)


def test_bernoulli_entropy_shape_and_extremes():
    g = torch.full((4, 8), 0.5)
    ent = bernoulli_entropy(g)
    assert ent.shape == (4, 8)
    # 0.5 处熵最大 = ln2
    assert torch.allclose(ent, torch.full_like(ent, __import__("math").log(2)), atol=1e-5)
    # 端点熵→0
    g2 = torch.tensor([[1e-6, 1 - 1e-6]])
    e2 = bernoulli_entropy(g2)
    assert e2.max().item() < 0.02


def test_specialization_collapse_gt_specialized():
    collapsed = torch.full((128, 16), 0.5)
    spec_g = torch.rand(128, 16) < 0.06          # 稀疏选择
    spec_g = spec_g.float() * 0.98 + 0.01
    assert specialization_loss(collapsed).item() > specialization_loss(spec_g).item()
    # 坍塌时恰为 ln2
    assert abs(specialization_loss(collapsed).item() - __import__("math").log(2)) < 1e-4


def test_balance_imbalanced_gt_balanced():
    imb = torch.full((64, 8), 0.02)
    imb[:, 0] = 0.95                              # 单基常开，其余近死
    bal = torch.full((64, 8), 0.5)                 # 每基平均贴 target
    assert balance_loss(imb).item() > balance_loss(bal).item()
    assert balance_loss(bal).item() < 1e-6


def test_loss_zero_when_disabled():
    fn = CapacityUtilizationLoss(specialization=0.0, balance=0.0)
    g = torch.rand(8, 4)
    out = fn(g)
    assert out.shape == ()
    assert out.item() == 0.0
    assert fn.terms(g) == {}


def test_loss_weighting_and_terms():
    fn = CapacityUtilizationLoss(specialization=1.0, balance=2.0, balance_target=0.5)
    g = torch.rand(16, 8)
    total = fn(g)
    terms = fn.terms(g)
    assert set(terms) == {"specialization", "balance"}
    expected = terms["specialization"] + 2.0 * terms["balance"]
    assert abs(total.item() - expected) < 1e-4


def test_gate_cache_push_drain_disabled_by_default():
    c = GateCache(enabled=False)
    c.push(torch.rand(2, 4))
    assert len(c) == 0                            # 未启用不收集
    assert c.drain() is None


def test_gate_cache_push_drain_enabled():
    c = GateCache(enabled=True)
    c.push(torch.rand(3, 4))
    c.push(torch.rand(5, 4))
    assert len(c) == 2
    got = c.drain()
    assert isinstance(got, torch.Tensor)
    assert got.shape[0] == 8                      # 沿 dim0 拼接
    assert len(c) == 0                            # drain 后清空


def _tiny_mixer(**kw):
    from simplcore.core.arch.sgc import SpectralGlobalConv
    args = dict(dim=16, num_bases=8, local_kernel=4)
    args.update(kw)
    return SpectralGlobalConv(**args)


def test_mixer_default_no_gate_cache_overhead():
    m = _tiny_mixer(content_gate=True)
    # 默认 gate_cache 关闭
    assert m.gate_cache.enabled is False
    x = torch.randn(2, 7, 16)
    y1 = m(x)
    y2 = m(x)
    # 关闭时 forward 确定、不收集门值
    assert len(m.gate_cache) == 0
    assert torch.allclose(y1, y2)


def test_mixer_gate_cache_collects_when_enabled():
    m = _tiny_mixer(content_gate=True)
    m.gate_cache.enabled = True
    x = torch.randn(2, 7, 16)
    m(x)
    assert len(m.gate_cache) >= 1
    got = m.gate_cache.drain()
    assert isinstance(got, torch.Tensor)
    # 门值在 (0,1)
    assert got.min().item() >= 0.0 and got.max().item() <= 1.0


def test_mixer_forward_bitwise_equivalent_cache_off():
    # 缓存关闭时，与"根本没有缓存逻辑"应逐位一致：同一输入两次前向一致
    m = _tiny_mixer(content_gate=True)
    x = torch.randn(2, 5, 16)
    m.eval()
    with torch.no_grad():
        a = m(x)
        b = m(x)
    assert torch.equal(a, b)


def test_attach_and_collect_model_level():
    import torch.nn as nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = _tiny_mixer()
            self.l2 = _tiny_mixer()

        def forward(self, x):
            return self.l2(self.l1(x))

    model = M()
    n = attach_gate_cache(model, True)
    assert n == 2
    x = torch.randn(2, 6, 16)
    model(x)
    fn = CapacityUtilizationLoss(specialization=0.1, balance=0.1)
    total, terms = collect_and_compute(model, fn)
    assert total is not None
    assert total.shape == ()
    assert "specialization" in terms and "balance" in terms
    # 摘下后不再收集
    attach_gate_cache(model, False)
    model(x)
    assert collect_gates(model) is None


def test_gate_init_spread_changes_init_only():
    a = _tiny_mixer(content_gate=True, gate_init_spread=None)
    b = _tiny_mixer(content_gate=True, gate_init_spread=0.5)
    # 两者结构一致；spread 只改初始化分布，不影响是否可前向
    x = torch.randn(1, 4, 16)
    assert a(x).shape == b(x).shape


def test_no_attention_purity_imports():
    # 纯度：capacity 模块不得引入 attention/KV/softmax 路由符号
    import inspect
    import simplcore.core.arch.capacity as cap
    src = inspect.getsource(cap)
    for bad in ("nn.MultiheadAttention", "softmax", "QKV", "kv_cache", "RoPE"):
        assert bad not in src, f"capacity 不应出现 {bad}"
