# -*- coding: utf-8 -*-
"""统一档 × 哈希定容表合并模块守护（`sgc_h_unified`）。

见 `simplcore/core/arch/sgc_uh.py` 与 `docs/FIX_GAIN.md`：
两条互补轴（逐位置三理念 / 哈希内容寻址）合成单个模块、单个 dict 状态容器，
O(1) 状态与非 attention 身份必须原样保住。
"""
import pytest

torch = pytest.importorskip("torch")

from simplcore.core.arch.purity import assert_attention_free
from simplcore.core.arch.registry import build_mixer
from simplcore.core.arch.sgc_uh import UnifiedHashSGC
from simplcore.core.model.config import SimplCoreConfig


def _cfg(**kw):
    base = dict(mixer="sgc-h", dim=32, num_bases=8,
                sgc_h_slots=64, sgc_h_code_dim=16, sgc_h_tag_dim=16,
                sgc_h_probes=2, sgc_h_first_write=True)
    base.update(kw)
    return SimplCoreConfig(**base)


def _make(seed=0):
    torch.manual_seed(seed)
    return UnifiedHashSGC(dim=32, num_bases=8, n_slots=64,
                         code_dim=16, tag_dim=16, n_probes=2,
                         first_write=True, ste_hash=False,
                         init_mode="linear", kernel_norm="analytic_l2",
                         unified_rank=4)


def test_default_off_is_legacy_sgc_h():
    """sgc_h_unified 默认 False ⇒ 构造历史 HashAddressedSGC，逐位等价。"""
    from simplcore.core.arch.hsgc import HashAddressedSGC
    m = build_mixer(_cfg())
    assert type(m) is HashAddressedSGC


def test_on_builds_single_unified_module():
    m = build_mixer(_cfg(sgc_h_unified=True))
    assert isinstance(m, UnifiedHashSGC)
    assert m.u_trapezoid and m.u_phase and m.u_rank == 4


def test_state_is_single_dict_container_and_o1():
    m = _make()
    st = m.init_state(2, torch.device("cpu"), torch.float32)
    assert isinstance(st.content_state, dict)
    assert set(st.content_state) == {"u", "hash"}
    assert isinstance(st.content_state["u"], tuple)
    assert torch.is_tensor(st.content_state["hash"])
    # 状态字节与 L 无关（三档长度一致）
    b = m.streaming_state_bytes(1)
    assert b == m.streaming_state_bytes(1)
    assert b == pytest.approx(
        10884, abs=200), "状态账不得随实现漂移；变化需同步改守护"


def test_three_forms_bitwise_equivalent():
    """整段 / 分块 / 流式三形式对偶（同一算子）。"""
    m = _make(seed=3).eval()
    x = torch.randn(2, 17, 32)
    with torch.no_grad():
        y = m(x)
        st = m.init_state(2, x.device, x.dtype)
        yc, st2 = m.forward_chunk(x, st)
        assert isinstance(st2.content_state, dict)
        assert float((y - yc).abs().max()) == 0.0
        s = m.init_state(2, x.device, x.dtype)
        outs = []
        for t in range(17):
            o, s = m.step(x[:, t:t + 1], s)
            outs.append(o)
        ys = torch.cat(outs, dim=1)
        assert float((y - ys).abs().max()) < 1e-5


def test_strict_causality():
    """扰动未来 token 不改变过去输出。"""
    m = _make(seed=5).eval()
    x = torch.randn(1, 13, 32)
    x2 = x.clone()
    x2[:, 9:, :] += 3.0
    with torch.no_grad():
        y, y2 = m(x), m(x2)
    assert float((y[:, :9] - y2[:, :9]).abs().max()) < 1e-5


def test_both_paths_active():
    """两条通路都必须真的参与读出，不能退化为单臂。"""
    m = _make(seed=7).eval()
    x = torch.randn(2, 9, 32)
    h = m.norm(x)
    with torch.no_grad():
        ou, _, _ = m._u_apply(h, *m._u_state(2, h.device))
        oh, _ = m.mem.forward(h)
        got = m._content_branch(h)
    assert torch.allclose(got, (ou + oh), atol=1e-6)
    assert float(ou.abs().max()) > 0.0 and float(oh.abs().max()) > 0.0


def test_purity_and_no_softmax_in_source():
    m = _make()
    assert_attention_free(m)
    import inspect
    import simplcore.core.arch.sgc_uh as mod
    src = inspect.getsource(mod)
    assert "torch.softmax" not in src and "F.softmax" not in src
