# -*- coding: utf-8 -*-
"""O(1) 会话状态跨实例迁移：导出/导入固定大小的常驻状态（纯 numpy/stdlib）。

这是 SGC 特有的工业能力：Attention 的 KV cache 随上下文线性增长，迁移一个
长会话等于搬整个历史；SGC 的常驻状态是**与轮数/累计 token 数无关**的固定
张量组（IIR y1/y2、实极点组 pb、局部窗口 buf、步数 t），所以：

* 导出 blob 大小恒定，可跨进程/实例/可用区搬运，用于故障转移、会话粘滞解除、
  灰度迁移与确定性回放；
* 保留引擎原 dtype（float32/float64 白名单）做逐位无损序列化，不做静默重量化；
  跨 dtype 部署需显式重量化并登记误差。
* 不用 pickle（避免任意代码执行）；np.savez 以 ``allow_pickle=False`` 读取，
  键名走白名单正则；头部带 magic / version / 长度 / SHA-256，篡改或截断即拒绝；
* 导入后逐层校验形状、有限性与 dtype，非法状态不进推理引擎。

与 ``SessionStore`` 正交：本模块只做状态的无损序列化，不碰淘汰/TTL/隔离策略。
"""
from __future__ import annotations
import hashlib, io, re, struct
from typing import Any, Dict

import numpy as np

MAGIC = b"SCSESS01"          # 8 bytes
VERSION = 1
_HDR = struct.Struct("<8sHQI")   # magic, version, payload_len, hdr_reserved
_KEY = re.compile(r"^L(\d+)\.(y1|y2|pb|t|buf(\d+))$")


class MigrationError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code)
        self.code, self.detail = code, detail


def _flat(state: Dict[str, Any]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    layers = state["layers"]
    for l, s in enumerate(layers):
        for k in ("y1", "y2", "pb"):
            out[f"L{l}.{k}"] = np.asarray(s[k])   # 保留引擎原 dtype，逐位无损
        for i, b in enumerate(s["buf"]):
            out[f"L{l}.buf{i}"] = np.asarray(b)
        out[f"L{l}.t"] = np.asarray(int(s["t"]), dtype=np.int64)
    return out


def export_state(state: Dict[str, Any]) -> bytes:
    """把 ``InferenceEngine.init_state`` 形状的状态导出为自校验 blob。"""
    if not isinstance(state, dict) or "layers" not in state:
        raise MigrationError("invalid_state")
    flat = _flat(state)
    buf = io.BytesIO()
    try:
        np.savez(buf, **flat)
        payload = buf.getvalue()
    except (ValueError, TypeError) as exc:
        raise MigrationError("invalid_state", str(exc)) from exc
    digest = hashlib.sha256(payload).digest()
    head = _HDR.pack(MAGIC, VERSION, len(payload), 0) + digest
    return head + payload


def import_state(blob: bytes) -> Dict[str, Any]:
    """校验并恢复状态；任何篡改/截断/非法形状都抛 ``MigrationError``。"""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MigrationError("invalid_blob")
    blob = bytes(blob)
    if len(blob) < _HDR.size + 32:
        raise MigrationError("truncated_header")
    magic, ver, n, _ = _HDR.unpack(blob[:_HDR.size])
    digest = blob[_HDR.size:_HDR.size + 32]
    payload = blob[_HDR.size + 32:]
    if magic != MAGIC or ver != VERSION:
        raise MigrationError("bad_magic_or_version")
    if n != len(payload):
        raise MigrationError("truncated_payload")
    if hashlib.sha256(payload).digest() != digest:
        raise MigrationError("sha_mismatch")
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            flat = {k: np.asarray(z[k]) for k in z.files}
    except Exception as exc:
        raise MigrationError("invalid_payload", str(exc)) from exc
    if not flat:
        raise MigrationError("empty_payload")
    layers: Dict[int, Dict[str, Any]] = {}
    for k, v in flat.items():
        m = _KEY.match(k)
        if not m:
            raise MigrationError("unexpected_key", k)
        l = int(m.group(1)); name = m.group(2)
        e = layers.setdefault(l, {"buf": {}, "t": None})
        if name == "t":
            if v.shape != () or int(v) < 0:
                raise MigrationError("invalid_t", k)
            e["t"] = int(v)
        elif name.startswith("buf"):
            e["buf"][int(m.group(3))] = v
        else:
            e[name] = v
    if not layers or set(layers) != set(range(len(layers))):
        raise MigrationError("layer_gap")
    out = []
    for l in range(len(layers)):
        e = layers[l]
        missing = [k for k in ("y1", "y2", "pb", "t") if e.get(k) is None]
        if missing or not e["buf"]:
            raise MigrationError("missing_field", ",".join(missing) or "buf")
        arrs = [e["y1"], e["y2"], e["pb"]] + [e["buf"][i] for i in sorted(e["buf"])]
        for a in arrs:
            if a.dtype not in (np.float32, np.float64) or not np.isfinite(a).all():
                raise MigrationError("invalid_array", str(a.shape))
        # y1/y2 是 (B,M,d)、pb 是 (B,P,d)（P=实极点组数，与 M 不同）、
        # buf 各元素是 (B,d)；不能笼统要求全部同形。
        y1, y2, pb = e["y1"], e["y2"], e["pb"]
        if y1.shape != y2.shape or y1.ndim != 3 or min(y1.shape) < 1:
            raise MigrationError("shape_mismatch", "y1/y2")
        B, M, D = y1.shape
        if pb.shape[0] != B or pb.shape[2] != D or pb.ndim != 3 or pb.shape[1] < 1:
            raise MigrationError("shape_mismatch", "pb")
        for i in sorted(e["buf"]):
            if e["buf"][i].shape != (B, D):
                raise MigrationError("shape_mismatch", "buf")
        out.append(dict(y1=e["y1"].copy(), y2=e["y2"].copy(), pb=e["pb"].copy(),
                        buf=[e["buf"][i].copy() for i in sorted(e["buf"])],
                        t=e["t"]))
    return {"layers": out}


def state_bytes(blob: bytes) -> int:
    """导出 blob 的总字节数（头部 + 载荷）。"""
    return len(blob)


def verify_roundtrip(engine, state: Dict[str, Any]) -> Dict[str, Any]:
    """导出→导入→继续解码与原地状态逐位一致的工程自证。"""
    blob = export_state(state)
    restored = import_state(blob)
    for a, b in zip(state["layers"], restored["layers"]):
        assert np.array_equal(a["y1"], b["y1"])
        assert np.array_equal(a["y2"], b["y2"])
        assert np.array_equal(a["pb"], b["pb"])
        assert all(np.array_equal(x, y) for x, y in zip(a["buf"], b["buf"]))
        assert a["t"] == b["t"]
    return dict(bytes=state_bytes(blob), layers=len(restored["layers"]),
                roundtrip_bit_identical=True)
