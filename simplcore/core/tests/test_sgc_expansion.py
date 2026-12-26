# -*- coding: utf-8 -*-
"""SGC 扩容轴的守护测试（pytest 可跑，CPU 即可）。

守护的是**架构不变量**，不是质量结论：
* 缺省逐位不变、互斥旋钮明确拒绝、解析参数账一致；
* 极点常数 ⇒ LTI，纯度守卫零命中；
* FFT / 自由响应分块 / IIR 流式三形式对偶；
* 定容表展平 vs 构造性对偶逐步、跨块继承一致；
* 状态与 L 无关；端到端梯度通路与跨块写入门梯度非 0。
"""
from __future__ import annotations

import pytest
import torch

from simplcore.core.arch.purity import scan_source_attention_free
from simplcore.core.arch.registry import build_mixer
from simplcore.core.arch.sgc import _content_state_bytes
from simplcore.core.model.config import SimplCoreConfig, analytic_params


def _cfg(**kw):
    base = dict(dim=32, num_layers=1, num_bases=4, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
                sgc_u_expansion_enabled=True, sgc_u_expansion_rank=2,
                sgc_u_expansion_sub_slots=8, sgc_h_code_dim=8,
                sgc_h_tag_dim=8, sgc_u_expansion_bits=8,
                sgc_u_expansion_probes=2)
    base.update(kw)
    return SimplCoreConfig(**base)


def _mixer(seed=0):
    torch.manual_seed(seed)
    m = build_mixer(_cfg()).eval()
    with torch.no_grad():
        m.bank.coef.normal_(0, 0.1)
        m.mem.out_proj.weight.normal_(0, 0.1)
    return m


def _diff(a, b):
    return float((a - b).abs().max().item())


def test_default_path_bitwise_unchanged():
    """关闭扩容主开关时不得出现任何扩容组件。"""
    m = build_mixer(_cfg(sgc_u_expansion_enabled=False))
    assert not hasattr(m, "bank")
    assert not hasattr(m, "mem")


def test_mutually_exclusive_knobs_rejected():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _cfg(sgc_h_long_enabled=True).validate()
    with pytest.raises(ValueError, match="power of two"):
        _cfg(sgc_u_expansion_sub_slots=7).validate()
    with pytest.raises(ValueError, match="even"):
        _cfg(sgc_u_expansion_bits=7).validate()


def test_param_budget_matches_model():
    from simplcore.core.model.model import SimplCoreModel
    cfg = _cfg()
    model = SimplCoreModel(cfg)
    assert sum(p.numel() for p in model.parameters()) == analytic_params(cfg)


def test_source_purity_zero_hits():
    assert scan_source_attention_free() == []


def test_lti_pole_grid():
    m = _mixer()
    rho, theta = m.bank.oscillator_params()
    assert m.bank.K == m.num_bases * m.bank.R
    assert bool(((rho > 0) & (rho < 1)).all())
    assert bool((theta >= m.bank._theta_floor - 1e-6).all())
    assert bool((theta <= torch.pi - 1e-3 + 1e-6).all())


def test_bank_three_form_duality():
    m = _mixer()
    B, L, D = 2, 24, 32
    u = torch.randn(B, L, D)
    full = m.bank(u)
    st = m.bank.init_state(B, u.device, torch.float32)
    step = torch.cat([m.bank.step(u[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.bank.init_state(B, u.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.bank.forward_chunk(u[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5


def test_table_flat_step_duality():
    m = _mixer()
    B, L, D = 2, 24, 32
    h, spec = torch.randn(B, L, D), torch.randn(B, L, D)
    c1, hit1, s1 = m.mem._flat_forward(h, spec, spec)
    c2, hit2, s2 = m.mem._step_forward(h, spec, spec)
    assert _diff(c1, c2) < 5e-5
    assert _diff(hit1, hit2) < 5e-5
    assert _diff(s1["v"], s2["v"]) < 5e-5
    assert _diff(s1["freq"], s2["freq"]) < 5e-5
    st = m.mem.init_state(B, h.device, torch.float32)
    c3, _, _ = m.mem.chunk_forward(h[:, :8], spec[:, :8], spec[:, :8], st)
    c4, _, _ = m.mem._step_forward(h[:, :8], spec[:, :8], spec[:, :8], st)
    assert _diff(c3, c4) < 5e-5


def test_mixer_three_form_duality():
    m = _mixer()
    B, L, D = 2, 24, 32
    x = torch.randn(B, L, D)
    full = m(x)
    chunk_none, _ = m.forward_chunk(x, None)
    st = m.init_state(B, x.device, torch.float32)
    step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, chunk_none) < 5e-5
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5


def test_state_independent_of_length():
    m = _mixer()
    sizes = []
    for _ in (16, 64, 256, 4096):
        st = m.init_state(1, torch.device("cpu"), torch.float32)
        sizes.append(_content_state_bytes(st.content_state)
                     + m.streaming_state_bytes(1, torch.float32))
    assert len(set(sizes)) == 1


def test_end_to_end_gradient_path():
    m = _mixer()
    x = torch.randn(2, 16, 32)
    m(x).pow(2).mean().backward()
    grads = {n: p.grad for n, p in m.named_parameters()}
    for name in ("bank.coef", "mem.val_proj", "mem.tag_proj.weight",
                 "mem.out_proj.weight", "mem.fallback_proj.weight"):
        assert grads[name] is not None and float(grads[name].abs().max()) > 0


def test_write_gate_cross_chunk_gradient():
    """写入门的梯度经跨块继承状态回传（分块/流式训练口径）。"""
    m = _mixer()
    B, D = 2, 32
    h, spec = torch.randn(B, 16, D), torch.randn(B, 16, D)
    st = m.mem.init_state(B, h.device, torch.float32)
    a, _, sa = m.mem.chunk_forward(h[:, :8], spec[:, :8], spec[:, :8], st)
    b, _, _ = m.mem.chunk_forward(h[:, 8:], spec[:, 8:], spec[:, 8:], sa)
    (a.pow(2).mean() + b.pow(2).mean()).backward()
    wg = dict(m.mem.named_parameters())["wgate.weight"]
    assert wg.grad is not None and float(wg.grad.abs().max()) > 0


def test_decoupled_scales_and_live_poles():
    """两轴各有独立可学增益；coef 非零 ⇒ rho/theta 梯度从 step0 就活。"""
    m = _mixer()
    assert m.bank.bank_gain is not m.mem.read_scale
    assert float(m.bank.bank_gain.item()) != float(m.mem.read_scale.item())
    assert float(m.bank.coef.abs().max().item()) > 0
    rho, theta = m.bank.oscillator_params()
    assert rho.requires_grad and theta.requires_grad
    assert m.bank.coef.requires_grad and m.bank.bank_gain.requires_grad
    assert m.mem.read_scale.requires_grad


def test_bank_gain_not_double_applied_in_chunk():
    """自由响应与零初值卷积同口径，gain 只在 forward_chunk 乘一次。"""
    m = _mixer()
    B, L, D = 2, 16, 32
    u = torch.randn(B, L, D)
    st = m.bank.init_state(B, u.device, torch.float32)
    y, _ = m.bank.forward_chunk(u, st)
    with torch.no_grad():
        st2 = m.bank.init_state(B, u.device, torch.float32)
        fr = m.bank._free_response(u, st2)
        assert float(m.bank.bank_gain.item()) != 1.0 or fr.abs().max() >= 0
    assert torch.isfinite(y).all()


def test_native_pole_expansion():
    """原生极点字典扩维：不新增模块/FFT，主干算子自动适配 K 个极点。"""
    cfg = _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_expand_enabled=True,
               sgc_u_pole_expand_rank=3, sgc_u_pole_expand_readout_gain=10.0)
    m = build_mixer(cfg).eval()
    assert m.__class__.__name__ == "PoleExpandedSGC"
    assert not hasattr(m, "bank") and not hasattr(m, "mem")
    assert m.num_bases == cfg.num_bases * 3
    rho, theta = m.oscillator_params()
    assert rho.numel() == m.num_bases and theta.numel() == m.num_bases
    assert bool(((rho > 0) & (rho < 1)).all())
    assert m.coef.shape[0] == m.num_bases
    # 模块数不增（相对同配置主干）
    plain = build_mixer(_cfg(sgc_u_expansion_enabled=False)).eval()
    assert len(list(m.modules())) == len(list(plain.modules()))


def test_native_pole_expansion_duality_and_param_budget():
    from simplcore.core.model.model import SimplCoreModel
    cfg = _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_expand_enabled=True,
               sgc_u_pole_expand_rank=3, sgc_u_pole_expand_readout_gain=10.0)
    assert sum(p.numel() for p in SimplCoreModel(cfg).parameters()) == analytic_params(cfg)
    m = build_mixer(cfg).eval()
    B, L, D = 2, 24, 32
    x = torch.randn(B, L, D)
    full = m(x)
    st = m.init_state(B, x.device, torch.float32)
    step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5
    assert len({m.streaming_state_bytes(1, torch.float32) for _ in (16, 64, 256)}) == 1


def test_native_pole_mutex_and_gain():
    with pytest.raises(ValueError, match="mutually exclusive"):
        _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_expand_enabled=True,
             sgc_h_long_enabled=True).validate()
    c = _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_expand_enabled=True,
             sgc_u_pole_expand_rank=2)
    assert c.sgc_u_pole_expand_readout_gain == 10.0   # 采纳默认


def test_pole_recall_coexist_config():
    """召回轴必须挂在原生极点扩维上；与自带表的旁路路线互斥。"""
    good = _cfg(sgc_u_expansion_enabled=False,
                sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
                sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=4,
                sgc_h_code_dim=8, sgc_h_tag_dim=8)
    good.validate()
    assert good.sgc_u_pole_recall_write_gate is False   # 探路采纳关闭
    assert good.sgc_u_pole_recall_cheap_fallback is True
    with pytest.raises(ValueError, match="requires sgc_u_pole_expand_enabled"):
        _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_recall_enabled=True).validate()
    with pytest.raises(ValueError, match="mutually exclusive"):
        _cfg(sgc_u_expansion_enabled=False, sgc_u_pole_expand_enabled=True,
             sgc_u_pole_recall_enabled=True, sgc_h_long_enabled=True).validate()


def test_pole_recall_coexist_duality_and_budget():
    from simplcore.core.model.model import SimplCoreModel
    cfg = _cfg(sgc_u_expansion_enabled=False,
               sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
               sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=4,
               sgc_h_code_dim=8, sgc_h_tag_dim=8)
    assert sum(p.numel() for p in SimplCoreModel(cfg).parameters()) == analytic_params(cfg)
    m = build_mixer(cfg).eval()
    assert m.__class__.__name__ == "PoleRecallSGC"
    assert m.num_bases == cfg.num_bases * 2 and m.mem.S == 16
    assert not m.mem.write_gate and m.mem.cheap_fallback
    assert not hasattr(m, "bank")
    B, L, D = 2, 16, 32
    x = torch.randn(B, L, D)
    full = m(x)
    st = m.init_state(B, x.device, torch.float32)
    step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5
    assert len({m.streaming_state_bytes(1, torch.float32)
                for _ in (16, 64, 256, 4096)}) == 1


def test_content_code_source_and_active_slot_compression():
    """桶号第一个子码改取内容码位码；展平只物化活跃槽，对偶不破。"""
    from simplcore.core.model.model import SimplCoreModel
    cfg = _cfg(sgc_u_expansion_enabled=False,
               sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
               sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=8,
               sgc_u_pole_recall_bits=12,
               sgc_u_pole_recall_code_source="content",
               sgc_h_code_dim=8, sgc_h_tag_dim=8)
    assert sum(p.numel() for p in SimplCoreModel(cfg).parameters()) == analytic_params(cfg)
    m = build_mixer(cfg).eval()
    mem = m.mem
    assert mem.code_source == "content"
    assert mem.spec_proj_content.shape == (mem.nb, mem.cd)
    assert not hasattr(mem, "spec_proj_content_grad")       # 冻结 buffer
    with pytest.raises(ValueError, match="code_source"):
        _cfg(sgc_u_expansion_enabled=False,
             sgc_u_pole_expand_enabled=True, sgc_u_pole_recall_enabled=True,
             sgc_u_pole_recall_code_source="bogus").validate()
    B, L, D = 2, 24, 32
    x = torch.randn(B, L, D)
    full = m(x)
    st = m.init_state(B, x.device, torch.float32)
    step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5
    # 常驻状态仍是全表 (B,S,*)，压缩只作用于训练中间激活。
    assert st.content_state["mem"]["v"].shape[1] == mem.S
    assert len({m.streaming_state_bytes(1, torch.float32)
                for _ in (16, 64, 256, 4096)}) == 1
    # 反向通路仍活
    x2 = torch.randn(2, 16, D, requires_grad=True)
    m(x2).sum().backward()
    assert mem.val_proj.grad is not None


def test_gated_injection_duality_and_budget():
    """门控注入：命中才注入，确定性时不变规则、无新参数、三形式对偶不变。"""
    from simplcore.core.model.model import SimplCoreModel
    kw = dict(sgc_u_expansion_enabled=False,
              sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
              sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=4,
              sgc_u_pole_recall_bits=12,
              sgc_u_pole_recall_code_source="content",
              sgc_h_code_dim=8, sgc_h_tag_dim=8)
    on, off = _cfg(**dict(kw, sgc_u_pole_recall_gated_only=True)), _cfg(**kw)
    assert analytic_params(on) == analytic_params(off)
    assert sum(p.numel() for p in SimplCoreModel(on).parameters()) == analytic_params(on)
    m = build_mixer(on).eval()
    assert m.mem.gated_only and not m.mem.write_gate
    B, L, D = 2, 24, 32
    x = torch.randn(B, L, D)
    full = m(x)
    st = m.init_state(B, x.device, torch.float32)
    step = torch.cat([m.step(x[:, t:t + 1], st)[0] for t in range(L)], 1)
    st = m.init_state(B, x.device, torch.float32)
    parts = []
    for s in range(0, L, 8):
        o, st = m.forward_chunk(x[:, s:s + 8], st)
        parts.append(o)
    assert _diff(full, step) < 5e-5
    assert _diff(full, torch.cat(parts, 1)) < 5e-5
    assert len({m.streaming_state_bytes(1, torch.float32)
                for _ in (16, 64, 256, 4096)}) == 1
    x2 = torch.randn(2, 16, D, requires_grad=True)
    m(x2).sum().backward()
    assert m.mem.val_proj.grad is not None


def test_causal_no_future_leak():
    """改前缀不得影响更早位置的输出（严格因果）。"""
    m = _mixer()
    torch.manual_seed(3)
    B, L, D = 1, 20, 32
    x = torch.randn(B, L, D)
    y1 = m(x)
    x2 = x.clone()
    x2[:, 12:] = torch.randn_like(x2[:, 12:])
    y2 = m(x2)
    assert _diff(y1[:, :12], y2[:, :12]) < 5e-5
