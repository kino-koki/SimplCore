# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""SGC 增强（inst_nonlin / init_mode / kernel_norm）的守护测试。
已退役的 path_gate 归一化路由轴见 atlas/legacy_mixers/。

核心不变式：任一增强开启都不得破坏
1) FFT（并行）/ IIR（流式）双形式一致；
2) 严格因果性；
3) 架构纯洁性（无注意力）；
4) analytic_params 与实例参数量逐位一致。
"""
from __future__ import annotations

import math

import pytest
import torch

from simplcore.core.config import SimplCoreConfig, analytic_params
from simplcore.core.model import SimplCoreModel
from simplcore.core.purity import assert_attention_free, assert_pure_config
from simplcore.core.sgc import SpectralGlobalConv, _init_oscillator_grid


def _cfg(**kw) -> SimplCoreConfig:
    base = dict(vocab_size=64, dim=32, num_layers=2, num_bases=8,
                decay_max=128, local_kernel=3, num_heads=2, ffn_ratio=2.0,
                mixer="sgc")
    base.update(kw)
    return SimplCoreConfig(**base)


def _model(**kw) -> SimplCoreModel:
    torch.manual_seed(0)
    cfg = _cfg(**kw)
    assert_pure_config(cfg)
    return SimplCoreModel(cfg).eval()


# ---------------------------------------------------------------------------
# 双形式一致：并行前向 == 逐 token 流式
# ---------------------------------------------------------------------------
def _dual_form_check(m: SimplCoreModel):
    torch.manual_seed(42)
    idx = torch.randint(0, 64, (1, 24))
    with torch.no_grad():
        logits_par = m(idx)
        state = m.init_stream(1)
        logits_stream = None
        for t in range(idx.shape[1]):
            logits_stream, state = m.stream_step(idx[:, t], state)
    assert torch.allclose(logits_par[:, -1, :], logits_stream, atol=1e-4, rtol=1e-4)


def test_legacy_defaults_dual_form():
    _dual_form_check(_model())


def test_inst_nonlin_dual_form():
    _dual_form_check(_model(sgc_inst_nonlin=True))


def test_logfreq_init_dual_form():
    _dual_form_check(_model(sgc_init_mode="logfreq"))


def test_logfreq_grid_covers_low_and_high():
    rho, theta = _init_oscillator_grid(32, decay_max=4096.0, mode="logfreq")
    assert (theta > 0).all() and (theta < torch.pi / 2).all()
    assert theta.min() < torch.pi / 2048          # 最慢基的周期覆盖 decay_max 量级
    assert theta.max() > 1.0                       # 最快基是高频（局部细节）
    # rho 网格两 mode 共享同一公式（v1.2 起 legacy 构造被公共零点守护
    # 拒绝，对照用公式直算而非 legacy 构造路径）
    lam = torch.exp(torch.linspace(0.0, math.log(4096.0), 32))
    assert torch.allclose(rho, torch.exp(-1.0 / lam))


def test_logfreq_changes_initial_kernel():
    """init_mode 真实生效：logfreq 网格与 legacy 公式网格不同。v1.2 起
    legacy 因公共零点被构造期拒绝，对照锚点降为**公式级网格对象**——
    对照的是被弃用网格的数学，不是把它装进模型。"""
    torch.manual_seed(0)
    kw = dict(dim=32, num_bases=16, decay_max=256.0, local_kernel=2)
    m_log = SpectralGlobalConv(**kw, init_mode="logfreq")
    theta_leg = math.pi * (torch.arange(16, dtype=torch.float32) + 0.5) / 16
    theta_log = torch.sigmoid(m_log.raw_theta) * math.pi
    assert not torch.allclose(theta_log, theta_leg)
    # 同一 mode 下确定性：重复构造（固定种子）结果一致
    torch.manual_seed(0)
    m_log2 = SpectralGlobalConv(**kw, init_mode="logfreq")
    assert torch.equal(m_log.build_kernel(64), m_log2.build_kernel(64))


def test_bad_init_mode_rejected():
    # "linear" 自频率网格修复起是合法模式（见 test_linear_grid.py），
    # 不再用作非法值样本；换一个真正不存在的名字。
    with pytest.raises(ValueError):
        _init_oscillator_grid(8, 128.0, mode="not_a_real_grid")
    with pytest.raises(ValueError):
        m = _model(sgc_init_mode="bogus")
        m.validate if False else None
    cfg = _cfg(sgc_init_mode="bogus")
    with pytest.raises(ValueError):
        cfg.validate()


# ---------------------------------------------------------------------------
# 纯洁性与参数账目
# ---------------------------------------------------------------------------
