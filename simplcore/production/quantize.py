# -*- coding: utf-8 -*-
"""INT8 对称量化（per-output-channel）：存储压缩 + 误差可审计。

诚实口径：numpy 部署路径上量化**只压缩存储/传输**，计算前反量化为 fp32/fp64；
不宣称 INT8 算子加速（那需要设备内核，见 backend 契约）。误差报告逐张量给出，
任何超过阈值的张量会被门禁判 FAIL 并自动回退到原权重。
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

QMAX = 127
SUF_Q, SUF_S, SUF_F = "__q", "__scale", "__f"
SUF_Q2, SUF_S2 = "__q2", "__scale2"
# 输入侧敏感张量做双段（主 int8 + 残差 int8），把 logits 漂移压到 <1%
DEFAULT_SENSITIVE = ("E",)


def quantize_params(params: Dict[str, np.ndarray], min_size: int = 64,
                    sensitive=DEFAULT_SENSITIVE) -> Dict[str, np.ndarray]:
    """主 int8 +（敏感张量）残差 int8：误差可审计、压缩仍 >3×。"""
    out: Dict[str, np.ndarray] = {}
    # None / 缺省 = 默认敏感集（与 report/门禁口径一致），不能再退化成空集
    if sensitive is None: sensitive = DEFAULT_SENSITIVE
    sensitive = set(params) if sensitive == "all" else set(sensitive)
    for k, v in params.items():
        a = np.asarray(v, dtype=np.float32)
        if a.ndim >= 2 and a.size >= min_size:
            scale = np.maximum(np.abs(a).max(axis=tuple(range(1, a.ndim))), 1e-12) / QMAX
            sh = (a.shape[0],) + (1,) * (a.ndim - 1)
            q = np.clip(np.rint(a / scale.reshape(sh)), -QMAX, QMAX).astype(np.int8)
            out[k + SUF_Q] = q
            out[k + SUF_S] = scale.astype(np.float32)
            if k in sensitive:
                a1 = q.astype(np.float32) * scale.reshape(sh)
                r = a - a1
                s2 = np.maximum(np.abs(r).max(axis=tuple(range(1, a.ndim))), 1e-12) / QMAX
                q2 = np.clip(np.rint(r / s2.reshape(sh)), -QMAX, QMAX).astype(np.int8)
                out[k + SUF_Q2] = q2
                out[k + SUF_S2] = s2.astype(np.float32)
        else:
            out[k + SUF_F] = a.copy()
    return out


def dequantize(qparams: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in qparams.items():
        if k.endswith(SUF_Q):
            base = k[:-len(SUF_Q)]
            s = qparams[base + SUF_S].astype(np.float64)
            sh = (s.shape[0],) + (1,) * (v.ndim - 1)
            val = v.astype(np.float64) * s.reshape(sh)
            if base + SUF_Q2 in qparams:
                s2 = qparams[base + SUF_S2].astype(np.float64)
                sh2 = (s2.shape[0],) + (1,) * (v.ndim - 1)
                val = val + qparams[base + SUF_Q2].astype(np.float64) * s2.reshape(sh2)
            out[base] = val
        elif k.endswith(SUF_F):
            out[k[:-len(SUF_F)]] = v.astype(np.float64)
    return out


def report(params: Dict[str, np.ndarray], qparams: Dict[str, np.ndarray],
           sensitive=DEFAULT_SENSITIVE) -> Dict[str, Any]:
    dq = dequantize(qparams)
    rows = []
    for k in sorted(params):
        a = np.asarray(params[k], dtype=np.float64); b = dq[k]
        err = a - b
        frob = float(np.linalg.norm(a)) + 1e-12
        cos = float((a * b).sum() / (frob * (np.linalg.norm(b) + 1e-12)))
        rows.append(dict(tensor=k, max_abs_err=float(np.abs(err).max()),
                         rel_fro_err=float(np.linalg.norm(err) / frob),
                         cos_sim=cos))
    f32 = sum(np.asarray(v, dtype=np.float32).nbytes for v in params.values())
    qb = sum(v.nbytes for v in qparams.values())
    worst = max((r["rel_fro_err"] for r in rows), default=0.0)
    return dict(per_tensor=rows, worst_rel_fro_err=worst,
                min_cos_sim=min((r["cos_sim"] for r in rows), default=1.0),
                fp32_bytes=f32, int8_bytes=qb,
                compression_ratio=f32 / max(1, qb),
                sensitive=("all" if sensitive == "all" else list(sensitive or DEFAULT_SENSITIVE)),
                note="计算前反量化；不宣称 INT8 算子加速")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def save_quantized(qparams: Dict[str, np.ndarray], path: str | Path,
                   info: Dict[str, Any]) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:          # 传 file object，避免 numpy 追加 .npz
        np.savez_compressed(f, **qparams)
    meta = dict(info); meta["sha256"] = _sha(path)
    meta["format"] = "simplcore-int8-v1"
    path.with_name(path.name + ".qinfo.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_quantized(path: str | Path, strict: bool = True
                   ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    path = Path(path)
    ip = path.with_name(path.name + ".qinfo.json")
    info = json.loads(ip.read_text(encoding="utf-8")) if ip.exists() else {}
    if strict:
        if info.get("format") != "simplcore-int8-v1":
            raise ValueError("quantized checkpoint 校验失败: legacy_or_missing_format")
        if info["sha256"] != _sha(path):
            raise ValueError("quantized checkpoint 校验失败: sha_mismatch")
    with np.load(path) as z:
        q = {k: z[k].copy() for k in z.files}
    return q, info
