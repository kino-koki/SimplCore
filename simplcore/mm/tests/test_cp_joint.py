# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""CP-R 联合核 / 共存路线的守护测试（CPU、小尺寸、秒级）。

逐条对应 docs/CP_JOINT_3D.md 的承诺：

* cp_rank=0 不注册新参数、逐位不变（融入不是覆盖）
* 参数账解析式 == 实际新增参数
* CP 项 = 张量积 3D 核的**精确**可分离实现（不是近似）
* 纯度审计通过（带负控）
* CP 参数梯度可达
* cp_t_causal / SGCWorldModel 行波不泄漏未来帧
* 分段 3D 视觉段与文本段零互相泄漏
"""
from __future__ import annotations

import torch

from simplcore.mm.bidir import (SpectralConv3D, SegmentSpectral3D,
                                cp_joint_params, fft_full_conv)
from simplcore.mm.mot import MoTConfig, SGCMoT
from simplcore.mm.omni import SGCWorldModel, WorldModelConfig
from simplcore.mm.purity import audit_purity


def _naive_3d(u: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """显式 3D lag 域卷积（零越界）。u:(B,T,H,W,D)；K:(2T-1,2H-1,2W-1,D)。"""
    B, T, H, W, D = u.shape
    o = (T - 1, H - 1, W - 1)
    out = torch.zeros_like(u)
    for i, j, k in torch.nonzero(K.abs().sum(-1) > 0).tolist():
        lt, lh, lw = i - o[0], j - o[1], k - o[2]
        for t in range(T):
            tt = t - lt
            if tt < 0 or tt >= T:
                continue
            for h in range(H):
                hh = h - lh
                if hh < 0 or hh >= H:
                    continue
                for w in range(W):
                    ww = w - lw
                    if ww < 0 or ww >= W:
                        continue
                    out[:, t, h, w] += K[i, j, k] * u[:, tt, hh, ww]
    return out


def test_cp_rank0_has_no_new_params_and_bit_identical():
    torch.manual_seed(10)
    a = SpectralConv3D(8, num_bases=8, local_kernel=3)
    b = SpectralConv3D(8, num_bases=8, local_kernel=3, cp_rank=0)
    b.load_state_dict(a.state_dict())
    assert a.cp is None and b.cp is None
    assert cp_joint_params(8, 0) == 0
    x = torch.randn(1, 2 * 3 * 4, 8)
    assert torch.equal(a(x, grid=(2, 3, 4)), b(x, grid=(2, 3, 4)))


def test_cp_params_accounting():
    for rank in (1, 2, 4):
        torch.manual_seed(rank)
        m = SpectralConv3D(8, num_bases=8, local_kernel=3, cp_rank=rank)
        base = SpectralConv3D(8, num_bases=8, local_kernel=3)
        delta = sum(p.numel() for p in m.parameters()) - sum(
            p.numel() for p in base.parameters())
        assert delta == cp_joint_params(8, rank)
        assert delta == int(m.cp.cp_mix.numel() + m.cp.cp_lambda.numel())


def test_cp_separable_branch_equals_tensor_product_3d_kernel():
    """逐轴依次 1D 卷积 == 张量积 3D 核的朴素卷积（fp64 机器精度）。"""
    torch.manual_seed(11)
    grid = (3, 3, 3)
    m = SpectralConv3D(4, num_bases=6, local_kernel=3, cp_rank=2,
                       cp_t_causal=False)
    u = torch.randn(1, 3 * 3 * 3, 4, dtype=torch.float64)
    with torch.no_grad():
        m.cp.cp_lambda.copy_(torch.tensor([0.7, -0.3], dtype=torch.float64))
    v = u.reshape(1, *grid, 4)
    ref = torch.zeros_like(v)
    got = m.cp(u, grid)
    for r in range(2):
        ks = [m.cp._kernel(grid[a], u.dtype, r, a).double() for a in range(3)]
        K = (ks[0][:, None, None, None] * ks[1][None, :, None, None]
             * ks[2][None, None, :, None])
        ref += m.cp.cp_lambda[r] * _naive_3d(v, K)
    err = (got.reshape(v.shape) - ref).abs().max() / (ref.abs().max() + 1e-12)
    assert err < 1e-10, f"separable impl rel err {err}"


def test_cp_purity_and_negative_control():
    m = SpectralConv3D(8, num_bases=8, local_kernel=3, cp_rank=2)
    assert audit_purity(m)["pure"] is True
    bad = torch.nn.MultiheadAttention(8, 1)
    assert audit_purity(bad)["pure"] is False


def test_cp_parameters_receive_gradient():
    torch.manual_seed(12)
    m = SpectralConv3D(8, num_bases=8, local_kernel=3, cp_rank=2)
    x = torch.randn(1, 2 * 3 * 4, 8, requires_grad=True)
    m(x, grid=(2, 3, 4)).sum().backward()
    assert m.cp.cp_mix.grad is not None and m.cp.cp_mix.grad.abs().sum() > 0
    assert m.cp.cp_lambda.grad is not None and m.cp.cp_lambda.grad.abs().sum() > 0
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_cp_t_causal_no_future_frame_leak():
    torch.manual_seed(13)
    grid = (4, 3, 3)
    m = SpectralConv3D(8, num_bases=8, local_kernel=3, cp_rank=2,
                       cp_t_causal=True, t_causal=True)
    u = torch.randn(1, 4 * 3 * 3, 8)
    with torch.no_grad():
        m.cp.cp_lambda.normal_(0, 0.5)
    y0 = m(u, grid)
    u2 = u.clone()
    u2[:, -9:] += 3.0                      # 只扰动最后一帧
    y1 = m(u2, grid)
    assert torch.allclose(y0[:, :-9], y1[:, :-9], atol=1e-6)


def test_world_model_traveling_wave_is_t_causal():
    torch.manual_seed(14)
    m = SGCWorldModel(WorldModelConfig(obs_channels=3, hidden=16, depth=2,
                                       num_bases=8, action_dim=4, cp_rank=2))
    obs = torch.randn(1, 3, 4, 3, 3)
    act = torch.randn(1, 4, 4)
    y0 = m(obs, act)
    obs2 = obs.clone()
    obs2[:, :, -1:] += 3.0
    y1 = m(obs2, act)
    assert torch.allclose(y0[:, :, :-1], y1[:, :, :-1], atol=1e-6)


def test_segment3d_isolation_and_grid_invariance():
    """多视觉段共存：段间零泄漏；换后段网格不改前段输出（核按段长物化）。"""
    torch.manual_seed(15)
    m = SegmentSpectral3D(8, num_bases=8, local_kernel=3, cp_rank=2)
    with torch.no_grad():
        m.cp.cp_lambda.normal_(0, 0.5)
    grid, grid2 = (2, 3, 3), (1, 6, 3)
    segs = [(0, 18, grid), (18, 36, grid2)]
    x = torch.randn(1, 36, 8)
    y0 = m(x, segments=segs)
    # 扰动第二段不改第一段
    x2 = x.clone(); x2[:, 18:] += 3.0
    y1 = m(x2, segments=segs)
    assert torch.allclose(y0[:, :18], y1[:, :18], atol=1e-7)
    # 扰动第一段不改第二段
    x3 = x.clone(); x3[:, :18] += 3.0
    y2 = m(x3, segments=segs)
    assert torch.allclose(y0[:, 18:], y2[:, 18:], atol=1e-7)
    # 换第二段网格，第一段逐位不变
    y3 = m(x, segments=[(0, 18, grid), (18, 36, (3, 2, 3))])
    assert torch.equal(y0[:, :18], y3[:, :18])


def test_mot_coexist_default_bit_identical_shape():
    """cp_rank=0 时 MoT 仍是原路径；>0 时形状与段语义不变。"""
    torch.manual_seed(16)
    cfg = MoTConfig(vocab_size=64, dim=16, depth=1, ffn=32,
                    num_bases=8, local_kernel=3)
    m0 = SGCMoT(cfg)
    ids = torch.randint(0, 64, (1, 5))
    logits, _ = m0(ids)
    assert logits.shape == (1, 5, 64)
    cfg1 = MoTConfig(vocab_size=64, dim=16, depth=1, ffn=32,
                     num_bases=8, local_kernel=3, cp_rank=2)
    m1 = SGCMoT(cfg1)
    logits1, vel = m1(ids, torch.randn(1, 16, 4, 4))
    assert logits1.shape == logits.shape
    assert vel.shape == (1, 16, 4, 4)
    assert audit_purity(m1)["pure"] is True
