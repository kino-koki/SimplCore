# -*- coding: utf-8 -*-
"""C99 索引核心 vs PyTorch 张量算子的吞吐对照（同输入、同结果）。

只对比「确定性索引核心」：LSH 位码 + 开放寻址定容表 + 单槽 gather 读出。
不含 val_proj / tag_proj / out_proj 等可学习投影（两侧都不做）。
C 侧时间**含** torch→numpy→ctypes→numpy 的往返转换，是端到端口径，
不挑对 C 有利的算法片段。

用法：python scripts/bench_hash_core.py [--reps 5]
"""
from __future__ import annotations

import argparse
import math
import time

import torch

from simplcore.core.arch import htc
from simplcore.core.arch.hsgc import HashAddressedMemory

DIM, S, CD, TD, P, NB = 32, 128, 16, 16, 2, 12


def build():
    torch.manual_seed(7)
    return HashAddressedMemory(
        dim=DIM, n_slots=S, code_dim=CD, tag_dim=TD, n_probes=P,
        n_bits=NB, ste_hash=False, first_write=True, seed=0,
        check_gain=4.0, check_bias=0.0)


def torch_core(mem, z, probe):
    """等价 mem.forward 的索引部分（公开钩子重建）。"""
    B, L, _ = z.shape
    zp = torch.cat([z.new_zeros(B, 1, CD), z[:, :-1]], dim=1)
    # codes 的确定性部分由 mem.codes 承担（含归一化 + einsum + sign + pack）
    j, tag = mem.codes(z)
    jw, tw = mem.codes(zp)
    jf = jw.reshape(B, L * P)
    cm = mem._marks(z, jf, torch.ones(B, L * P, device=z.device), L * P)
    last = mem._read_last(cm, L, P, j)
    outs = []
    for p in range(P):
        posf = last.gather(1, j[:, :, p].unsqueeze(1)).squeeze(1)
        tok, have = mem._decode_pos(posf, P)
        rd = z.gather(1, tok.unsqueeze(-1).expand(-1, -1, CD))
        tg = tw.gather(1, tok.unsqueeze(-1).expand(-1, -1, TD))
        outs.append(rd * (mem._check(tag, tg) * have.to(rd.dtype)).unsqueeze(-1))
    return torch.stack(outs, 0).sum(0) / math.sqrt(P), cm


def c_core(mem, z, probe, stream=False):
    n = z.detach().cpu().numpy()
    pr = probe.detach().cpu().numpy()
    tr = mem.tag_proj(z).detach().cpu().numpy()
    j, tag = htc.codes(n, pr, tr, n_bits=NB, n_slots=S, eps=mem.eps)
    zp = torch.cat([z.new_zeros(z.shape[0], 1, CD), z[:, :-1]], dim=1)
    jw, tw = htc.codes(zp.detach().cpu().numpy(), pr,
                       mem.tag_proj(zp).detach().cpu().numpy(),
                       n_bits=NB, n_slots=S, eps=mem.eps)
    out, _ = htc.forward(n, j, jw, tag, tw,
                         check_gain=mem.check_gain, check_bias=mem.check_bias,
                         n_slots=S, stream=stream)
    return torch.from_numpy(out)


def timed(fn, reps):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    if not htc.available():
        raise SystemExit("先跑 bash scripts/build_hash_core.sh")
    mem = build()
    probe = mem.probe
    print(f"{'L':>6} {'torch(ms)':>12} {'C(ms)':>10} {'C-stream(ms)':>13} "
          f"{'stream-up':>10} {'max|diff|':>12}")
    for L in (64, 256, 1024, 4096):
        torch.manual_seed(L)
        z = torch.randn(1, L, CD)
        with torch.no_grad():
            ot, _ = torch_core(mem, z, probe)
            oc = c_core(mem, z, probe)
            os_ = c_core(mem, z, probe, stream=True)
            assert float((oc - os_).abs().max()) == 0.0, "stream 与整段核心不一致"
            diff = float((ot - oc).abs().max())
            tt = timed(lambda: torch_core(mem, z, probe), a.reps)
            tc = timed(lambda: c_core(mem, z, probe), a.reps)
            ts = timed(lambda: c_core(mem, z, probe, stream=True), a.reps)
        print(f"{L:>6} {tt:>12.3f} {tc:>10.3f} {ts:>13.3f} "
              f"{tt/ts:>9.2f}x {diff:>12.2e}")


if __name__ == "__main__":
    main()
