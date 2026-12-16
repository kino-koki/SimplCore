# -*- coding: utf-8 -*-
"""零依赖 C99 索引核心 vs PyTorch 路径的逐位对偶守护。

未构建 ``libhash_table_core.so`` 时整组 SKIP（缺前置，不是代码回归）。
构建：``bash scripts/build_hash_core.sh``。
"""
from __future__ import annotations

import math

import pytest
import torch

from simplcore.core.arch import htc
from simplcore.core.arch.hsgc import HashAddressedMemory

pytestmark = pytest.mark.skipif(
    not htc.available(), reason="缺 libhash_table_core.so（先跑 scripts/build_hash_core.sh）")

DIM, S, CD, TD, P, NB = 32, 128, 16, 16, 2, 12


def _mem() -> HashAddressedMemory:
    torch.manual_seed(7)
    return HashAddressedMemory(
        dim=DIM, n_slots=S, code_dim=CD, tag_dim=TD, n_probes=P,
        n_bits=NB, ste_hash=False, first_write=True, seed=0,
        check_gain=4.0, check_bias=0.0)


def _np(t):
    return t.detach().cpu().numpy()


def test_c_codes_match_torch():
    mem = _mem()
    h = torch.randn(2, 9, DIM)
    z = mem.vals(h)
    tag_raw = mem.tag_proj(z)
    probe = mem.probe
    j_c, tag_c = htc.codes(_np(z), _np(probe), _np(tag_raw),
                           n_bits=NB, n_slots=S, eps=mem.eps)
    j_p, tag_p = mem.codes(z)
    assert (j_c == _np(j_p)).all()
    assert abs(torch.from_numpy(tag_c) - tag_p).max().item() < 2e-6


def test_c_forward_matches_torch_table_and_readout():
    mem = _mem()
    torch.manual_seed(11)
    h = torch.randn(2, 9, DIM)
    B, L, _ = h.shape

    z = mem.vals(h)
    tag_raw = mem.tag_proj(z)
    probe = mem.probe
    j_c, tag_c = htc.codes(_np(z), _np(probe), _np(tag_raw),
                           n_bits=NB, n_slots=S, eps=mem.eps)
    zp = torch.cat([z.new_zeros(B, 1, CD), z[:, :-1]], dim=1)
    jw_c, tw_c = htc.codes(_np(zp), _np(probe), _np(mem.tag_proj(zp)),
                           n_bits=NB, n_slots=S, eps=mem.eps)

    out_c, table_c = htc.forward(
        _np(z), j_c, jw_c, tag_c, tw_c,
        check_gain=mem.check_gain, check_bias=mem.check_bias, n_slots=S)

    # PyTorch 侧：复用模块自己的公开钩子重建 out_proj 前的读出与最终表
    z_p, j_p, tag_p, jf, tw_p, N, Lp, beta = mem._events(h)
    acc = torch.ones(B, N, device=h.device)
    cm = mem._marks(h, jf, acc, N)
    last = mem._read_last(cm, Lp, P, j_p)
    outs = []
    for p in range(P):
        posf = last.gather(1, j_p[:, :, p].unsqueeze(1)).squeeze(1)
        tok, have = mem._decode_pos(posf, P)
        rd = z_p.gather(1, tok.unsqueeze(-1).expand(-1, -1, CD))
        tg = tw_p.gather(1, tok.unsqueeze(-1).expand(-1, -1, TD))
        outs.append(rd * (mem._check(tag_p, tg) * have.to(rd.dtype)).unsqueeze(-1))
    o_p = torch.stack(outs, 0).sum(0) / math.sqrt(P)

    finf = cm[:, :, -1]
    fin_ok = torch.isfinite(finf)
    ftok = (finf.masked_fill(~fin_ok, 1.0).long() - 1) // P
    tab_v = z_p.gather(1, ftok.clamp(min=0).unsqueeze(-1).expand(-1, -1, CD))
    tab_t = tw_p.gather(1, ftok.clamp(min=0).unsqueeze(-1).expand(-1, -1, TD))
    empty = (~fin_ok).unsqueeze(-1)
    tab_v = tab_v.masked_fill(empty, 0.0)
    tab_t = tab_t.masked_fill(empty, 0.0)
    prev = torch.cat([z_p[:, -1:], tag_p[:, -1:]], dim=-1)
    tab_p = torch.cat([torch.cat([tab_v, tab_t], -1), prev], dim=1)

    assert abs(torch.from_numpy(out_c) - o_p).max().item() < 3e-6
    assert abs(torch.from_numpy(table_c) - tab_p).max().item() < 3e-6


def test_c_state_bytes_independent_of_length():
    """状态是 (S+1)(cd+td) 个 float，与 L 无关；C 与 Python 账本一致。"""
    mem = _mem()
    expected = mem.state_bytes(1)
    assert expected == (S + 1) * (CD + TD) * 4
    for L in (1, 8, 4096):
        z = torch.zeros(1, L, CD)
        tag = torch.zeros(1, L, TD)
        j = torch.zeros(1, L, P, dtype=torch.long)
        _, table = htc.forward(htc._f(z.numpy()), htc._i(j.numpy()),
                               htc._i(j.reshape(1, L * P).numpy()),
                               htc._f(tag.numpy()), htc._f(tag.numpy()),
                               check_gain=4.0, check_bias=0.0, n_slots=S)
        assert table.nbytes == expected


@pytest.mark.parametrize("L", [1, 7, 64, 256, 1024, 4096])
def test_stream_core_bitwise_equivalent_to_full(L):
    """无 O(S*L) 物化的流式核心与整段核心逐位一致（含终态表）。"""
    mem = _mem()
    torch.manual_seed(L)
    h = torch.randn(1, L, DIM)
    z = mem.vals(h)
    tag_raw = mem.tag_proj(z)
    probe = mem.probe
    j_c, tag_c = htc.codes(_np(z), _np(probe), _np(tag_raw),
                           n_bits=NB, n_slots=S, eps=mem.eps)
    zp = torch.cat([z.new_zeros(1, 1, CD), z[:, :-1]], dim=1)
    jw_c, tw_c = htc.codes(_np(zp), _np(probe), _np(mem.tag_proj(zp)),
                           n_bits=NB, n_slots=S, eps=mem.eps)
    kw = dict(check_gain=mem.check_gain, check_bias=mem.check_bias, n_slots=S)
    out_f, tab_f = htc.forward(_np(z), j_c, jw_c, tag_c, tw_c, **kw)
    out_s, tab_s = htc.forward(_np(z), j_c, jw_c, tag_c, tw_c, stream=True, **kw)
    assert abs(torch.from_numpy(out_f - out_s)).max().item() == 0.0
    assert abs(torch.from_numpy(tab_f - tab_s)).max().item() == 0.0


def test_stream_state_bytes_independent_of_length():
    mem = _mem()
    expected = mem.state_bytes(1)
    for L in (1, 8, 4096):
        z = torch.zeros(1, L, CD)
        tag = torch.zeros(1, L, TD)
        j = torch.zeros(1, L, P, dtype=torch.long)
        _, table = htc.forward(htc._f(z.numpy()), htc._i(j.numpy()),
                               htc._i(j.reshape(1, L * P).numpy()),
                               htc._f(tag.numpy()), htc._f(tag.numpy()),
                               check_gain=4.0, check_bias=0.0, n_slots=S,
                               stream=True)
        assert table.nbytes == expected
