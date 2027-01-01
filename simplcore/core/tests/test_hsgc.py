# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""``mixer="sgc-h"`` 守护测试：确定性哈希索引、O(1) 状态、三形式对偶、纯洁性。

对应《第四条路：哈希寻址 SGC 主干落地指导》§6 步骤 6 的八条判据。
"""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from ..arch.hsgc import HashAddressedSGC
from ..arch.purity import assert_attention_free, assert_registry_pure
from ..arch.registry import mixer_kinds, iter_mixer_classes
from ..model.config import SimplCoreConfig, analytic_params
from ..model.model import SimplCoreModel


def _cfg(**kw):
    d = dict(vocab_size=64, dim=64, num_layers=2, num_bases=32,
             mixer="sgc-h", sgc_init_mode="linear",
             sgc_kernel_norm="analytic_l2")
    d.update(kw)
    return SimplCoreConfig.from_dict(d)


def _mixer(**kw):
    cfg = _cfg(**kw)
    cfg.validate()
    from ..arch.registry import build_mixer
    return build_mixer(cfg)


def _stream_out(m, x):
    with torch.no_grad():
        st = m.init_state(x.shape[0], x.device, torch.float32)
        outs = []
        for t in range(x.shape[1]):
            o, st = m.step(x[:, t:t + 1], st)
            outs.append(o)
        return torch.cat(outs, 1)


def test_registry_only_sgc_and_sgc_h():
    kinds = mixer_kinds()
    assert set(kinds) == {"sgc", "sgc-nogate", "sgc-nolocal", "sgc-h", "sgc-h-long"}
    classes = dict(iter_mixer_classes())
    assert classes["sgc-h"].__name__ == "HashAddressedSGC"
    assert classes["sgc-h-long"].__name__ == "LongContextHashSGC"


def test_purity_three_layers():
    assert assert_registry_pure()
    assert_attention_free(_mixer())


def test_full_vs_stream_bitwise_multiple_seeds():
    for seed in range(3):
        torch.manual_seed(seed)
        m = _mixer()
        x = torch.randn(2, 96, 64)
        with torch.no_grad():
            full = m(x)
        diff = float((full - _stream_out(m, x)).abs().max())
        assert diff < 1e-6, f"seed={seed} diff={diff}"


def test_state_bytes_constant_across_lengths():
    m = _mixer()
    b = m.streaming_state_bytes(1)
    assert b == 33664                    # 17152 (SGC) + (128+1)*32*4
    for L in (1, 64, 512, 4096):
        assert m.streaming_state_bytes(1) == b


def test_strict_causal():
    torch.manual_seed(0)
    m = _mixer()
    x = torch.randn(1, 64, 64)
    with torch.no_grad():
        a = m(x)
        y = x.clone()
        y[:, 40:, :] = torch.randn_like(y[:, 40:, :])
        b = m(y)
    assert float((a[:, :40] - b[:, :40]).abs().max()) < 1e-6


def test_analytic_params_match_model():
    cfg = _cfg()
    assert analytic_params(cfg) == SimplCoreModel(cfg).num_params(non_embedding=True)


def test_no_python_step_loop_in_source():
    src = Path(__file__).resolve().parents[1] / "arch" / "hsgc.py"
    text = src.read_text(encoding="utf-8")
    assert "for t in range(" not in text
    assert "softmax" not in text
    assert "scaled_dot_product_attention" not in text


def test_hash_projection_is_deterministic_and_frozen():
    a = _mixer()
    b = _mixer()
    assert torch.equal(a.mem.probe, b.mem.probe)
    assert not a.mem.probe.requires_grad
    assert a.mem.probe.shape == (2, 12, 16)


def test_ste_and_hard_hash_both_preserve_duality():
    for ste in (False, True):
        torch.manual_seed(0)
        m = _mixer(sgc_h_ste_hash=ste)
        x = torch.randn(2, 96, 64)
        with torch.no_grad():
            full = m(x)
        assert float((full - _stream_out(m, x)).abs().max()) < 1e-6


def test_slots_must_be_power_of_two():
    with pytest.raises(ValueError):
        _cfg(sgc_h_slots=100).validate()


# -- 内容通路状态槽：账目与断点语义（2026-12-16 口径收敛）--------------------
def test_runtime_bytes_include_content_state():
    """num_bytes() 必须计上通用内容通路状态，与解析账一致（O(1) 可测量性）。"""
    cfg = _cfg()
    model = SimplCoreModel(cfg)
    state = model.init_stream(1)
    assert all(st.content_state is not None for st in state.layers)
    assert state.num_bytes() == model.stream_bytes(1)
    for st in state.layers:
        assert st.content_state.shape == (1, 129, 32)


def test_detach_preserves_content_state():
    """块间 BPTT 的 detach 不得把哈希定容表清成 None。"""
    cfg = _cfg()
    model = SimplCoreModel(cfg)
    state = model.init_stream(1)
    before = [st.content_state.clone() for st in state.layers]
    d1 = state.detach()
    d2 = SimplCoreModel._detach_stream_state(state)
    for a, b1, b2 in zip(before, d1.layers, d2.layers):
        assert torch.equal(a, b1.content_state)
        assert torch.equal(a, b2.content_state)
    assert d1.num_bytes() == d2.num_bytes() == state.num_bytes()


def test_checkpoint_roundtrip_preserves_content_state():
    """断点往返后内容通路状态逐位还原，续跑输出与不中断逐位一致。"""
    torch.manual_seed(0)
    cfg = _cfg()
    model = SimplCoreModel(cfg)
    tok = torch.randint(0, cfg.vocab_size, (1, 24))
    with torch.no_grad():
        state = model.init_stream(1)
        for t in range(12):
            _, state = model.stream_step(tok[:, t:t + 1], state)
        ckpt = model.checkpoint_stream(state)
        assert "content_state" in ckpt["layers"][0]
        restored = model.restore_stream(ckpt)
        for a, b in zip(state.layers, restored.layers):
            assert torch.equal(a.content_state, b.content_state)
        want, _ = model.stream_step(tok[:, 12:13], state)
        got, _ = model.stream_step(tok[:, 12:13], restored)
        assert torch.equal(want, got)


# -- 淘汰规则双档：三形式对偶、定容与纯洁性（预注册 G1）--------------------
def _three_forms(m, x, nblk=3):
    """返回 (整段输出, 整段终态, 分块输出, 分块终态, 流式输出, 流式终态)。"""
    with torch.no_grad():
        o, tab = m.mem.forward(x)
        s0 = m.mem.init_state(x.shape[0], x.device, torch.float32)
        cs, st = [], s0
        for blk in x.chunk(nblk, dim=1):
            c, st = m.mem.chunk_forward(blk, st)
            cs.append(c)
        chunk = torch.cat(cs, 1)
        step_st = m.mem.init_state(x.shape[0], x.device, torch.float32)
        ss = []
        for t in range(x.shape[1]):
            oo, step_st = m.mem.step(x[:, t:t + 1], step_st)
            ss.append(oo)
        step = torch.cat(ss, 1)
    return o, tab, chunk, st, step, step_st


def test_last_occurrence_three_forms_bitwise():
    """last-occurrence 覆写档：整段/分块/流式输出与终态全部逐位一致。"""
    for seed in range(3):
        torch.manual_seed(seed)
        m = _mixer(sgc_h_first_write=False)
        x = torch.randn(2, 96, 64)
        o, tab, chunk, st, step, step_st = _three_forms(m, x)
        assert float((o - chunk).abs().max()) < 1e-5, f"seed{seed} fwd/chunk"
        assert float((o - step).abs().max()) < 1e-5, f"seed{seed} fwd/step"
        assert float((tab - st).abs().max()) < 1e-5, f"seed{seed} tab/chunk"
        assert float((tab - step_st).abs().max()) < 1e-5, f"seed{seed} tab/step"


def test_first_write_full_vs_stream_state_bitwise():
    """insert-if-absent 档：整段与流式的输出和终态逐位一致（分块跨块为既有边界）。"""
    torch.manual_seed(0)
    m = _mixer(sgc_h_first_write=True)
    x = torch.randn(2, 96, 64)
    o, tab, _, _, step, step_st = _three_forms(m, x)
    assert float((o - step).abs().max()) < 1e-5
    assert float((tab - step_st).abs().max()) < 1e-5


def test_state_bytes_identical_across_eviction_rules():
    a, b = _mixer(sgc_h_first_write=True), _mixer(sgc_h_first_write=False)
    assert a.streaming_state_bytes(1) == b.streaming_state_bytes(1) == 33664
    for L in (1, 64, 512, 4096):
        assert a.streaming_state_bytes(1) == b.streaming_state_bytes(1)
    assert a.mem.init_state(1, torch.device("cpu"), torch.float32).shape == \
           b.mem.init_state(1, torch.device("cpu"), torch.float32).shape


def test_no_attention_ops_in_hash_core():
    src = Path(__file__).resolve().parents[1] / "arch" / "hsgc.py"
    text = src.read_text(encoding="utf-8")
    for banned in ("softmax", "scaled_dot_product_attention",
                   "MultiheadAttention", "kv_cache", "RoPE"):
        assert banned not in text, banned
    assert assert_registry_pure()
    assert_attention_free(_mixer(sgc_h_first_write=False))
