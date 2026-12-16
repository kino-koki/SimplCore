"""训练加速能力层守护：融合投影等价性、compile 降级、plan 缓存安全。

无 torch 时全部 SKIP（不算 FAIL）；有 torch 时验证：
* 融合投影与两次独立 Linear **数值等价**（容差内）；
* compile_forward=False 时 get_forward() 就是 forward 本身（逐位不变）；
* FftPlanCache 的核缓存/形状去重/FIFO 淘汰行为正确，且 get_plan 返回 None
  （当前无原生 cuFFT plan，调用方走 torch.fft）。
"""

import pytest

torch = pytest.importorskip("torch")


def _make_mixer(dim=16, **kw):
    from simplcore.core.arch.sgc import SpectralGlobalConv
    return SpectralGlobalConv(dim=dim, num_bases=8, **kw)


def test_fused_proj_equivalence():
    """fast_proj 打开时，_project_content 与「两次 Linear + sigmoid·mul」等价。"""
    torch.manual_seed(0)
    m = _make_mixer(dim=16, content_gate=True, fast_proj=True)
    assert m.fast_proj and m._fused_ig is not None, "fast_proj 应成功构建融合器"
    m.eval()
    h = torch.randn(3, 7, 16)
    with torch.no_grad():
        got = m._project_content(h)
        # 参考：原始两次 Linear 路径
        ref = m.in_proj(h) * torch.sigmoid(m.gate_proj(h))
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), \
        f"融合投影应与原路径数值等价，最大差 {(got - ref).abs().max().item()}"


def test_fastproj_off_bitwise_identical():
    """fast_proj 关闭（默认）时，_project_content 走原路径，与手算逐位一致。"""
    torch.manual_seed(1)
    m = _make_mixer(dim=16, content_gate=True, fast_proj=False)
    assert not m.fast_proj and m._fused_ig is None
    h = torch.randn(2, 5, 16)
    with torch.no_grad():
        got = m._project_content(h)
        ref = m.in_proj(h) * torch.sigmoid(m.gate_proj(h))
    assert torch.equal(got, ref), "关闭 fast_proj 时必须逐位等价"


def test_fastproj_no_content_gate_disabled():
    """content_gate=False 时 fast_proj 强制关闭（无 gate 可融合）。"""
    m = _make_mixer(dim=16, content_gate=False, fast_proj=True)
    assert not m.fast_proj


def test_get_forward_no_compile_is_identity():
    """compile_forward=False 时 get_forward() 返回原始 forward，无包装。

    注意：Python 每次访问实例方法都会新建 bound method 对象，
    ``m.get_forward() is m.forward`` 恒为 False（与实现无关），
    正确的同一性判据是 ``__func__`` 指向同一个函数对象。
    """
    m = _make_mixer(dim=16, compile_forward=False)
    assert m.get_forward() == m.forward
    assert m.get_forward().__func__ is m.forward.__func__


def test_compile_forward_flag_stored():
    """compile_forward=True 时标志被记录（不强制要求 compile 可用）。"""
    m = _make_mixer(dim=16, compile_forward=True)
    assert m.compile_forward is True


def test_forward_runs_with_fastproj():
    """fast_proj 打开时整段 forward 能跑通且形状正确。"""
    m = _make_mixer(dim=16, content_gate=True, fast_proj=True)
    m.eval()
    x = torch.randn(2, 9, 16)
    with torch.no_grad():
        y = m(x)
    assert y.shape == x.shape


def test_fft_plan_cache_behaviour():
    from simplcore.core.arch.fastpath import FftPlanCache
    c = FftPlanCache(max_entries=2)
    k1 = c.kernel_key(128, "cpu", "float32", 0)
    assert c.get_kernel(k1) is None
    c.set_kernel(k1, "CK1")
    assert c.get_kernel(k1) == "CK1"
    # 形状去重
    assert c.seen_shape(128, "float32", "cpu") is True
    assert c.seen_shape(128, "float32", "cpu") is False
    # FIFO 淘汰：超过 max_entries=2
    c.set_kernel(c.kernel_key(1, "cpu", "float32", 0), "A")
    c.set_kernel(c.kernel_key(2, "cpu", "float32", 0), "B")
    c.set_kernel(c.kernel_key(3, "cpu", "float32", 0), "C")
    assert len(c._kernels) <= 2
    # 当前无原生 plan
    assert c.get_plan(128, "float32", "cpu") is None
    c.clear()
    assert c.get_kernel(k1) is None


def test_compile_info_smoke():
    from simplcore.core.arch.fastpath import compile_info
    info = compile_info()
    assert "torch" in info and "torch_compile" in info
    assert info["torch"] is True  # 本文件在有 torch 时才加载
