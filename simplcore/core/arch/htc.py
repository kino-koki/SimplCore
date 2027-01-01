# -*- coding: utf-8 -*-
"""``simplcore/csrc/libhash_table_core.so`` 的 ctypes 绑定。

零依赖 C99 索引核心（LSH 位码 + 开放寻址定容表 + 单槽 gather）的 Python 入口。
未构建共享库时 ``available()`` 返回 False，调用方应跳过而不是报错
（与本仓库「缺前置记 SKIP」的惯例一致）。

用 ``bash scripts/build_hash_core.sh`` 构建。
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

import numpy as np

_LIB: Optional[ctypes.CDLL] = None


def _load() -> Optional[ctypes.CDLL]:
    global _LIB
    if _LIB is not None:
        return _LIB
    p = Path(__file__).resolve().parents[2] / "csrc" / "libhash_table_core.so"
    if not p.is_file():
        return None
    lib = ctypes.CDLL(str(p))
    f64 = ctypes.c_longlong
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(f64)
    lib.htc_codes.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, fp, fp, fp, ip, fp, ctypes.c_float]
    lib.htc_codes.restype = ctypes.c_int
    lib.htc_forward.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, fp, ip, ip, fp, fp, ctypes.c_float, ctypes.c_float,
        fp, fp]
    lib.htc_forward.restype = ctypes.c_int
    lib.htc_forward_stream.argtypes = lib.htc_forward.argtypes
    lib.htc_forward_stream.restype = ctypes.c_int
    _LIB = lib
    return lib


def available() -> bool:
    return _load() is not None


def _f(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def _i(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int64)


def codes(z, probe, tag_raw, *, n_bits: int, n_slots: int, eps: float = 1e-6):
    """返回 (j (B,L,P), tag (B,L,td))，与 ``HashAddressedMemory.codes`` 对偶。"""
    lib = _load()
    if lib is None:
        raise RuntimeError("hash_table_core 未构建：bash scripts/build_hash_core.sh")
    z, probe, tag_raw = _f(z), _f(probe), _f(tag_raw)
    B, L, cd = z.shape
    P, nb, _ = probe.shape
    td = tag_raw.shape[-1]
    j = np.zeros((B, L, P), dtype=np.int64)
    tag = np.zeros((B, L, td), dtype=np.float32)
    rc = lib.htc_codes(B, L, P, nb, cd, n_slots, td,
                       z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       probe.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       tag_raw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       j.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
                       tag.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                       ctypes.c_float(eps))
    if rc:
        raise RuntimeError(f"htc_codes 参数错误 rc={rc}")
    return j, tag


def forward(z, jq, jw, tag, tw, *, check_gain: float, check_bias: float,
            n_slots: int, stream: bool = False):
    """返回 (out (B,L,cd), table (B,S+1,cd+td))，与 hsgc 表推进对偶。

    ``stream=True`` 走无 O(S*L) 物化的流式核心（逐 token 先读后写）。
    """
    lib = _load()
    if lib is None:
        raise RuntimeError("hash_table_core 未构建：bash scripts/build_hash_core.sh")
    z, tag, tw = _f(z), _f(tag), _f(tw)
    jq, jw = _i(jq), _i(jw)
    B, L, cd = z.shape
    P = jq.shape[-1]
    td = tag.shape[-1]
    out = np.zeros((B, L, cd), dtype=np.float32)
    table = np.zeros((B, n_slots + 1, cd + td), dtype=np.float32)
    jwf = np.ascontiguousarray(jw.reshape(B, L * P), dtype=np.int64)
    fp = ctypes.POINTER(ctypes.c_float)
    ip = ctypes.POINTER(ctypes.c_longlong)
    fn = lib.htc_forward_stream if stream else lib.htc_forward
    rc = fn(B, L, P, n_slots, cd, td,
                         z.ctypes.data_as(fp),
                         jq.ctypes.data_as(ip),
                         jwf.ctypes.data_as(ip),
                         tag.ctypes.data_as(fp), tw.ctypes.data_as(fp),
                         ctypes.c_float(check_gain), ctypes.c_float(check_bias),
                         out.ctypes.data_as(fp), table.ctypes.data_as(fp))
    if rc:
        raise RuntimeError(f"htc_forward 参数错误 rc={rc}")
    return out, table
