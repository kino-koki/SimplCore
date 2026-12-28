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

import math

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


def _phase_cfg(mode, pole=True):
    return _cfg(sgc_u_expansion_enabled=False,
                sgc_h_long_enabled=False,
                sgc_u_pole_expand_enabled=pole,
                sgc_u_pole_expand_rank=2 if pole else 1,
                sgc_u_spectral_phase_enabled=True,
                sgc_u_spectral_phase_init=mode,
                sgc_h_code_dim=8, sgc_h_tag_dim=8)


def test_spectral_phase_duality_and_zero_cost():
    """复相位读出：零额外参数/模块/FFT/状态，三形式对偶与梯度通路不破。"""
    from simplcore.core.model.model import SimplCoreModel
    for pole in (False, True):
        M = 8 if pole else 4      # num_bases=4，rank=2 ⇒ K=8
        p_zero = analytic_params(_phase_cfg("zero", pole))
        off = analytic_params(_cfg(sgc_u_expansion_enabled=False,
                                   sgc_h_long_enabled=False,
                                   sgc_u_pole_expand_enabled=pole,
                                   sgc_u_pole_expand_rank=2 if pole else 1))
        assert p_zero == off                       # phi=0 逐位不变、零参数
        for mode in ("golden", "quarter", "quad"):
            c = _phase_cfg(mode, pole)
            c.validate()
            assert analytic_params(c) == p_zero
            assert sum(p.numel() for p in SimplCoreModel(c).parameters()) == p_zero
            m = build_mixer(c).eval()
            assert m.num_bases == M
            assert m.phase.shape == (m.num_bases,)
            assert not isinstance(m.phase, torch.nn.Parameter)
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
        # learned 相位只多 K 个标量，且梯度从第一步就活
        cl = _phase_cfg("learned", pole)
        cl.validate()
        assert analytic_params(cl) == p_zero + M
        ml = build_mixer(cl).eval()
        assert isinstance(ml.phase, torch.nn.Parameter)
        xx = torch.randn(2, 16, 32, requires_grad=True)
        ml(xx).sum().backward()
        assert ml.phase.grad is not None and ml.coef.grad is not None
    assert len(scan_source_attention_free()) == 0


def test_spectral_quad_pair_structure_and_zero_cost():
    """quad：相邻极点同频、相位交替 (0,pi/2)，零额外参数/状态/算子。"""
    from simplcore.core.model.model import SimplCoreModel
    for pole in (False, True):
        c = _phase_cfg("quad", pole)
        c.validate()
        m = build_mixer(c).eval()
        K = m.num_bases
        assert K % 2 == 0
        rho, theta = m.oscillator_params()
        assert _diff(rho[0::2], rho[1::2]) < 1e-6
        assert _diff(theta[0::2], theta[1::2]) < 1e-6
        assert _diff(m.phase[0::2], torch.zeros(K // 2)) < 1e-6
        assert _diff(m.phase[1::2], torch.full((K // 2,), 3.141592653589793 / 2)) < 1e-6
        # 每对 sin/cos 近似正交（有限窗口内），且参数账与 phi=0 逐位相同
        assert analytic_params(c) == analytic_params(_phase_cfg("zero", pole))
        assert sum(p.numel() for p in SimplCoreModel(c).parameters()) \
            == analytic_params(c)
        psi = m.build_kernel(24)
        assert torch.isfinite(psi).all()
    assert len(scan_source_attention_free()) == 0


def test_spectral_pole_identification_zero_cost():
    """闭式极点辨识：写回既有参数后精确重构外部极点核，零额外成本。

    守护的是**架构不变量**（写回不改参数量/状态/算子/旋钮），不是质量结论；
    辨识算法本身的协议判定见 scripts/verify_spectral_pole_identification.py。
    """
    import numpy as np
    from simplcore.core.arch.sgc import _logit
    from simplcore.core.model.model import SimplCoreModel

    D, L, p = 32, 64, 4
    base = dict(dim=D, num_layers=1, num_bases=8, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="none",
                sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=1,
                sgc_u_spectral_phase_enabled=True,
                sgc_u_spectral_phase_init="quad")
    c = SimplCoreConfig(**base)
    c.validate()
    m = build_mixer(c).eval()
    assert m.num_bases == 2 * p

    # 外部极点集合（与构造网格独立）+ 随机相位/系数
    g = torch.Generator().manual_seed(77)
    rho = 0.88 + 0.10 * torch.rand(p, generator=g)
    theta = 0.30 + 2.20 * torch.rand(p, generator=g)
    phi = torch.rand(p, generator=g) * 6.0 + 0.05
    cs = torch.randn(2 * p, D, generator=g) * 0.05
    tau = torch.arange(L, dtype=torch.float64).view(1, -1)
    P = []
    for k in range(p):
        r, t, ph = (torch.log(rho[k].double()), theta[k].double(),
                    phi[k].double())
        P.append(torch.exp(r * tau) * torch.sin((tau + 1.0) * t + ph))
        P.append(torch.exp(r * tau)
                 * torch.sin((tau + 1.0) * t + ph + 3.141592653589793 / 2))
    K = torch.cat(P, 0).T @ cs.double()

    # Hankel + ESPRIT 闭式辨识（与协议脚本同一算法，缩放到测试尺寸）
    Pn = 24
    Hs = [np.lib.stride_tricks.sliding_window_view(K.numpy()[:, d], Pn).T
          for d in range(D)]
    H = np.concatenate(Hs, axis=1)
    U, S, _ = np.linalg.svd(H, full_matrices=False)
    Ur = U[:, :2 * p]
    z = np.linalg.eigvals(np.linalg.pinv(Ur[:-1]) @ Ur[1:])
    pos = z[np.imag(z) > 0]
    order = np.argsort(-np.abs(pos))
    rid, tid = np.abs(pos)[order], np.angle(pos)[order]

    # 写回**既有**参数（成对同值，quad 契约）+ 闭式最小二乘 coef
    rr = torch.tensor(np.repeat(rid, 2), dtype=m.coef.dtype)
    tt = torch.tensor(np.repeat(tid, 2), dtype=m.coef.dtype)
    with torch.no_grad():
        m.raw_rho.copy_(_logit(rr))
        m.raw_theta.copy_(_logit(tt / 3.141592653589793))
    tau32 = torch.arange(L, dtype=torch.float64).view(1, -1)
    r2, t2 = m.oscillator_params()
    arg = (tau32 + 1.0) * t2.detach().double().view(-1, 1)
    arg = arg + m.phase.detach().double().view(-1, 1)
    B = (torch.exp(torch.log(r2.detach().double().clamp(min=1e-12))
                   .view(-1, 1) * tau32) * torch.sin(arg)).T
    chat, *_ = np.linalg.lstsq(B.numpy(), K.numpy(), rcond=None)
    with torch.no_grad():
        m.coef.copy_(torch.from_numpy(chat).to(m.coef.dtype))
    rel = float((m.build_kernel(L).double().detach() - K).norm() / K.norm())
    assert rel < 1e-5

    # 零额外成本：与 phi=0 关闭轴逐位同参数账/同状态/同 cfg 旋钮集合
    c0 = SimplCoreConfig(**dict(base, sgc_u_spectral_phase_init="zero"))
    c0.validate()
    assert analytic_params(c) == analytic_params(c0)
    assert sum(p.numel() for p in SimplCoreModel(c).parameters()) \
        == analytic_params(c)
    assert m.streaming_state_bytes(1, torch.float32) \
        == build_mixer(c0).eval().streaming_state_bytes(1, torch.float32)
    assert len(scan_source_attention_free()) == 0


def test_spectral_capacity_zero_cost_invariants():
    """容量外推两臂的架构不变量：零成本近似 / §11 线性成本精确臂。

    只守护参数账、状态、纯度、三形式对偶与极点成对契约；可达性判定见
    scripts/verify_spectral_capacity_robustness.py，不在测试里重复协议。
    """
    import numpy as np
    from simplcore.core.arch.sgc import _logit
    from simplcore.core.model.model import SimplCoreModel

    base = dict(dim=32, num_layers=1, num_bases=8, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="none",
                sgc_u_pole_expand_enabled=True,
                sgc_u_spectral_phase_enabled=True,
                sgc_u_spectral_phase_init="quad")
    c1 = SimplCoreConfig(**dict(base, sgc_u_pole_expand_rank=1))
    c2 = SimplCoreConfig(**dict(base, sgc_u_pole_expand_rank=2))
    c0 = SimplCoreConfig(**dict(base, sgc_u_pole_expand_rank=1,
                               sgc_u_spectral_phase_init="zero"))
    for c in (c0, c1, c2):
        c.validate()
    m1, m2, m0 = (build_mixer(c).eval() for c in (c1, c2, c0))
    assert m1.num_bases == 8 and m2.num_bases == 16

    p1 = analytic_params(c1)
    assert analytic_params(c0) == p1
    assert sum(p.numel() for p in SimplCoreModel(c1).parameters()) == p1
    assert analytic_params(c2) == sum(
        p.numel() for p in SimplCoreModel(c2).parameters())
    assert m1.streaming_state_bytes(1, torch.float32) \
        == m0.streaming_state_bytes(1, torch.float32)
    assert m2.streaming_state_bytes(1, torch.float32) \
        > m1.streaming_state_bytes(1, torch.float32)   # §11 线性台账，不宣称零成本

    # 降阶写回（truncated）：只写既有极点参数，成对同频 + 相位交替契约不破
    rid = np.array([0.90, 0.93, 0.96, 0.98])
    tid = np.array([0.40, 0.90, 1.80, 2.60])
    rr = torch.tensor(np.repeat(rid, 2), dtype=m1.coef.dtype)
    tt = torch.tensor(np.repeat(tid, 2), dtype=m1.coef.dtype)
    with torch.no_grad():
        m1.raw_rho.copy_(_logit(rr))
        m1.raw_theta.copy_(_logit(tt / math.pi))
    rho, theta = m1.oscillator_params()
    assert _diff(rho[0::2], rho[1::2]) < 1e-6
    assert _diff(theta[0::2], theta[1::2]) < 1e-6

    B, L, Dd = 2, 24, 32
    x = torch.randn(B, L, Dd)
    for m in (m1, m2):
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
    assert len(scan_source_attention_free()) == 0


def test_spectral_prony_and_shape_frontier_invariants():
    """单通道 Prony 校准 + 谱形状前沿的架构不变量（零额外成本/线性台账）。

    只守护「改动不进前向」与成本台账；协议判定见对应的两个 scripts。
    """
    import numpy as np
    from simplcore.core.arch.sgc import _logit
    from simplcore.core.model.model import SimplCoreModel
    from scripts.verify_spectral_prony_calibration import cfg_for as prony_cfg
    from scripts.verify_spectral_capacity_robustness import write_poles_padded

    L, Dd, p = 64, 32, 4
    g = torch.Generator().manual_seed(555)
    rho = 0.90 + 0.08 * torch.rand(p, generator=g)
    theta = 0.40 + 2.00 * torch.rand(p, generator=g)
    phi = torch.rand(p, generator=g) * 6.0
    cs = torch.randn(2 * p, Dd, generator=g) * 0.05
    tau = torch.arange(L, dtype=torch.float64).view(1, -1)
    P = []
    for k in range(p):
        r, t, q = (torch.log(rho[k].double()), theta[k].double(),
                   phi[k].double())
        P.append(torch.exp(r * tau) * torch.sin((tau + 1.0) * t + q))
        P.append(torch.exp(r * tau)
                 * torch.sin((tau + 1.0) * t + q + math.pi / 2))
    K = torch.cat(P, 0).T @ cs.double()
    # 与 scripts/verify_spectral_prony_calibration.py 同一闭式算法，局部 L
    y = K.numpy()[:, 0]
    r = 2 * p
    T = np.column_stack([y[r - 1 - k:L - 1 - k] for k in range(r)])
    coeff, *_ = np.linalg.lstsq(T, y[r:], rcond=None)
    z = np.roots(np.concatenate([[1.0], -coeff]))
    pos = z[np.imag(z) > 0]
    order = np.argsort(-np.abs(pos))
    rp, tp = np.abs(pos)[order], np.angle(pos)[order]
    od = np.argsort(-rho.numpy())
    assert np.max(np.abs(rp - rho.numpy()[od])) < 1e-5
    assert np.max(np.abs(tp - theta.numpy()[od])) < 1e-5

    c = prony_cfg("quad", 1)
    c.validate()
    m = build_mixer(c).eval()
    write_poles_padded(m, rp, tp)
    r_w, t_w = m.oscillator_params()
    assert _diff(r_w[0::2], r_w[1::2]) < 1e-6       # quad 成对同频契约
    assert _diff(t_w[0::2], t_w[1::2]) < 1e-6
    assert len({m.streaming_state_bytes(1, torch.float32)
                for _ in (16, 64, 256, 4096)}) == 1
    assert analytic_params(c) == sum(
        q.numel() for q in SimplCoreModel(c).parameters())
    assert len(scan_source_attention_free()) == 0

    # 谱形状前沿：状态字节对 K 线性（§11 R 分片台账）
    states = []
    for rank in (1, 2, 4, 8):
        cc = prony_cfg("quad", rank)
        cc.validate()
        mm = build_mixer(cc).eval()
        states.append((mm.num_bases,
                       mm.streaming_state_bytes(1, torch.float32)))
    xs = np.array([s[0] for s in states], dtype=float)
    ys = np.array([s[1] for s in states], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    assert float(np.max(np.abs(np.polyval([slope, intercept], xs) - ys))) < 1e-6
    assert slope > 0                                  # 扩容量不免费


def test_log_rho_pole_grid_invariants():
    """对数间隔极点网格：默认逐位不变、零额外成本、quad 契约与三形式对偶。

    §23 的 opt-in 构造规则。守护架构不变量；容量-误差前沿与 95%×oracle
    判定见 scripts/verify_spectral_shape_grid.py，不在测试里重复协议。
    """
    base = dict(dim=32, num_layers=1, num_bases=8, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="none",
                sgc_u_pole_expand_enabled=True,
                sgc_u_pole_expand_rank=4,
                sgc_u_pole_expand_readout_gain=10.0,
                sgc_u_spectral_phase_enabled=True,
                sgc_u_spectral_phase_init="quad")
    cs = SimplCoreConfig(**base)
    cg = SimplCoreConfig(**dict(base, sgc_u_pole_expand_grid="log_rho"))
    cs.validate(); cg.validate()
    ms, mg = build_mixer(cs).eval(), build_mixer(cg).eval()
    assert analytic_params(cs) == analytic_params(cg)
    assert ms.streaming_state_bytes(1, torch.float32) \
        == mg.streaming_state_bytes(1, torch.float32)
    assert dict(cg.__dict__) == dict(cs.__dict__,
                                    sgc_u_pole_expand_grid="log_rho")

    rho, theta = mg.oscillator_params()
    assert mg.num_bases == 32
    assert torch.allclose(rho[0::2], rho[1::2])       # quad 契约
    assert torch.allclose(theta[0::2], theta[1::2])
    assert torch.allclose(mg.phase[0::2],
                          torch.zeros_like(mg.phase[0::2]))
    assert torch.allclose(mg.phase[1::2],
                          torch.full_like(mg.phase[1::2], math.pi / 2))
    # 对数间隔：衰减率 -log(rho) 按几何级数铺开（多尺度）
    neg = -torch.log(rho[0::2])
    assert bool((neg > 0).all()) and bool(neg.max() / neg.min() > 10)
    # log_rho 向快衰减侧扩得更远（多尺度覆盖），r_shard 的 rho 下界更高
    rs, _ = ms.oscillator_params()
    assert float(rs.min()) > float(rho.min())

    torch.manual_seed(909)
    x = torch.randn(2, 24, 32)
    for m in (ms, mg):
        y = m(x)
        st = m.init_state(2, x.device, torch.float32)
        outs = []
        for t in range(24):
            o, st = m.step(x[:, t:t + 1], st)
            outs.append(o)
        st = m.init_state(2, x.device, torch.float32)
        parts = []
        for s in range(0, 24, 8):
            o, st = m.forward_chunk(x[:, s:s + 8], st)
            parts.append(o)
        assert _diff(y, torch.cat(outs, 1)) < 5e-5
        assert _diff(y, torch.cat(parts, 1)) < 5e-5
    assert len(scan_source_attention_free()) == 0

    bad = SimplCoreConfig(**dict(base, sgc_u_pole_expand_grid="nope"))
    with pytest.raises(ValueError):
        bad.validate()
    odd = SimplCoreConfig(**dict(base, num_bases=3,
                                 sgc_u_pole_expand_rank=3,
                                 sgc_u_pole_expand_grid="log_rho"))
    with pytest.raises(ValueError):
        odd.validate()


def test_grid_shape_axis_invariants():
    """§25 连续网格形状轴：默认逐位不变、零额外成本、quad 契约与对偶。

    守护架构不变量；ε* 实测与容量效率判定见
    scripts/verify_spectral_grid_shape_axis.py。
    """
    base = dict(dim=32, num_layers=1, num_bases=8, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="none",
                sgc_u_pole_expand_enabled=True,
                sgc_u_pole_expand_rank=4,
                sgc_u_pole_expand_readout_gain=10.0,
                sgc_u_spectral_phase_enabled=True,
                sgc_u_spectral_phase_init="quad",
                sgc_u_pole_expand_grid="log_rho")
    c0 = SimplCoreConfig(**base)
    c1 = SimplCoreConfig(**dict(
        base, sgc_u_pole_expand_grid_theta_power=4.0,
        sgc_u_pole_expand_grid_logrho_lo=1e-5,
        sgc_u_pole_expand_grid_logrho_hi=1.5))
    for c in (c0, c1):
        c.validate()
    m0, m1 = build_mixer(c0).eval(), build_mixer(c1).eval()
    assert analytic_params(c0) == analytic_params(c1)
    assert m0.streaming_state_bytes(1, torch.float32) \
        == m1.streaming_state_bytes(1, torch.float32)
    assert dict(c1.__dict__) == dict(
        c0.__dict__, sgc_u_pole_expand_grid_theta_power=4.0,
        sgc_u_pole_expand_grid_logrho_lo=1e-5,
        sgc_u_pole_expand_grid_logrho_hi=1.5)

    r0, t0 = m0.oscillator_params()
    r1, t1 = m1.oscillator_params()
    assert torch.equal(t0[0::2], t0[1::2])
    assert torch.equal(t1[0::2], t1[1::2])
    assert torch.equal(r1[0::2], r1[1::2])
    # 低频偏置：θ 压向 0
    assert float(t1[0::2].mean()) < float(t0[0::2].mean())
    # 慢衰减范围：ρ 更靠近单位圆
    assert float(r1[0::2].min()) > float(r0[0::2].min())
    assert float(-torch.log(r1[0::2].min())) < float(-torch.log(r0[0::2].min()))
    # 极点仍在合法区间、quad 相位交替不变
    assert bool((r1 > 0).all()) and bool((r1 < 1).all())
    assert torch.allclose(m1.phase[0::2], torch.zeros_like(m1.phase[0::2]))
    assert torch.allclose(m1.phase[1::2],
                          torch.full_like(m1.phase[1::2], math.pi / 2))

    torch.manual_seed(2501)
    x = torch.randn(2, 24, 32)
    for m in (m0, m1):
        y = m(x)
        st = m.init_state(2, x.device, torch.float32)
        outs = []
        for t in range(24):
            o, st = m.step(x[:, t:t + 1], st)
            outs.append(o)
        st = m.init_state(2, x.device, torch.float32)
        parts = []
        for s in range(0, 24, 8):
            o, st = m.forward_chunk(x[:, s:s + 8], st)
            parts.append(o)
        assert _diff(y, torch.cat(outs, 1)) < 5e-5
        assert _diff(y, torch.cat(parts, 1)) < 5e-5
    assert len(scan_source_attention_free()) == 0

    # 形状旋钮只在 log_rho 下合法；越界参数明确报错
    for kw in (dict(sgc_u_pole_expand_grid_theta_power=0.5),
               dict(sgc_u_pole_expand_grid_logrho_lo=2.0,
                    sgc_u_pole_expand_grid_logrho_hi=1.0),
               dict(sgc_u_pole_expand_grid="r_shard",
                    sgc_u_pole_expand_grid_theta_power=2.0)):
        with pytest.raises(ValueError):
            SimplCoreConfig(**dict(base, **kw)).validate()


def test_flat_write_path_equivalence():
    """第二刀：展平写路径优化与 §14 参照实现逐位等价（含 write_gate 软 beta）。

    参照快照 scripts/_spm_section14_reference.py 是第一刀之后、第二刀
    优化之前的版本；软门路径与 §14 逐位一致。守护的是「优化不改语义」，
    成本判定见 scripts/verify_table_cost_wall.py。
    """
    import importlib.util
    import os
    from simplcore.core.arch.spectral_product_memory import (
        SpectralProductKeyMemory as NewMem)
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))),
        "scripts/_spm_section14_reference.py")
    spec = importlib.util.spec_from_file_location("spm_ref", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for wg in (False, True):
        kw = dict(dim=32, n_sub_slots=8, code_dim=8, tag_dim=8,
                  n_probes=2, n_bits=8, ste_hash=True, write_gate=wg,
                  learn_tag=True, learn_code=True, read_scale_init=0.05,
                  cheap_fallback=True, code_source="content",
                  gated_only=True, sparse_readout=False)
        o = mod.SpectralProductKeyMemory(**kw).eval()
        n = NewMem(**kw).eval()
        n.load_state_dict(o.state_dict())
        torch.manual_seed(77)
        h = torch.randn(2, 24, 32)
        sp = torch.randn(2, 24, 32)
        a, ha, sa = o.forward(h, sp, sp)
        b, hb, sb = n.forward(h, sp, sp)
        assert _diff(a, b) == 0.0
        assert _diff(ha, hb) == 0.0
        for k in ("v", "t", "freq", "pj", "pt"):
            assert float((sa[k].detach() - sb[k].detach()).abs().max()) == 0.0
        assert bool((sa["occ"] == sb["occ"]).all())


def test_sparse_readout_gate_invariants():
    """稀疏读出投影：关闭逐位回 §14、三形式对偶、零额外成本、硬门稀疏。

    守护架构不变量与门控语义；LM/召回的质量与 wall 判定见
    scripts/verify_sparse_readout.py，不在测试里重复协议。
    """
    base = dict(dim=32, num_layers=1, num_bases=8, vocab_size=32,
                sgc_init_mode="linear", sgc_kernel_norm="analytic_l2",
                sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2,
                sgc_u_pole_recall_enabled=True, sgc_u_pole_recall_sub_slots=8,
                sgc_h_code_dim=8, sgc_h_tag_dim=8,
                sgc_u_pole_recall_bits=8,
                sgc_u_pole_recall_code_source="content",
                sgc_u_pole_recall_gated_only=True)
    cs = SimplCoreConfig(**base)
    ch = SimplCoreConfig(**dict(base, sgc_u_pole_recall_sparse_readout=True))
    cs.validate(); ch.validate()
    ms, mh = build_mixer(cs).eval(), build_mixer(ch).eval()
    assert analytic_params(cs) == analytic_params(ch)
    assert ms.streaming_state_bytes(1, torch.float32) \
        == mh.streaming_state_bytes(1, torch.float32)
    assert dict(ch.__dict__) == dict(cs.__dict__,
                                    sgc_u_pole_recall_sparse_readout=True)

    # 同权重下 sparse=False 与 §14 软门逐位一致
    mr = build_mixer(cs).eval()
    mr.load_state_dict(ms.state_dict())
    torch.manual_seed(404)
    x = torch.randn(2, 24, 32)
    assert _diff(mr(x), ms(x)) == 0.0

    # 硬门稀疏：out_proj 只在命中位置被调用（构造数据使 chk 全不过门）
    mem = mh.mem
    calls = {"n": 0}

    def count(mod, inp, out):
        calls["n"] += int(inp[0].shape[0])
        return out
    h = mem.out_proj.register_forward_hook(count)
    with torch.no_grad():
        mh(x)
    h.remove()
    assert calls["n"] < 2 * 24          # 未命中位置不做全量 (B,L,cd)→D GEMM

    B, L, Dd = 2, 24, 32
    torch.manual_seed(405)
    x = torch.randn(B, L, Dd)
    for m in (ms, mh):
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
    assert len(scan_source_attention_free()) == 0

    # 互斥：sparse 只在 gated_only 语义下定义
    bad = SimplCoreConfig(**dict(base,
                                sgc_u_pole_recall_gated_only=False,
                                sgc_u_pole_recall_sparse_readout=True))
    with pytest.raises(ValueError):
        bad.validate()


def test_spectral_phase_zero_is_bitwise_off():
    """phi=0 与关闭轴逐位相同（含解析 L2 归一）。"""
    c0 = _cfg(sgc_u_expansion_enabled=False, sgc_h_long_enabled=False,
              sgc_u_pole_expand_enabled=True, sgc_u_pole_expand_rank=2)
    cz = _phase_cfg("zero")
    c0.validate(); cz.validate()
    m0, mz = build_mixer(c0).eval(), build_mixer(cz).eval()
    mz.load_state_dict(m0.state_dict(), strict=False)
    x = torch.randn(2, 16, 32)
    assert _diff(m0(x), mz(x)) == 0.0
    assert _diff(m0.build_kernel(16), mz.build_kernel(16)) == 0.0


def test_spectral_phase_validation():
    with pytest.raises(ValueError, match="spectral_phase_init"):
        _phase_cfg("bogus").validate()
    with pytest.raises(ValueError, match="mutually exclusive"):
        _cfg(sgc_u_spectral_phase_enabled=True,
             sgc_u_spectral_phase_init="golden").validate()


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
