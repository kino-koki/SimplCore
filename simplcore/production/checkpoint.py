# -*- coding: utf-8 -*-
"""版本化 checkpoint：原子写、SHA-256 清单、完整性校验、resume。"""
from __future__ import annotations
import hashlib, json, os, tempfile, time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
import numpy as np

FORMAT = "simplcore-npz-v1"
MANIFEST_SUFFIX = ".manifest.json"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def fingerprint(params: Dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(params):
        h.update(k.encode()); h.update(str(params[k].shape).encode())
        h.update(np.ascontiguousarray(params[k], dtype=np.float64).tobytes())
    return h.hexdigest()


def save(params: Dict[str, np.ndarray], path: str | Path,
         meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """原子写：先写临时文件再 os.replace，避免半文件；同时落清单。"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        # 传 file object，避免 numpy 对非 .npz 文件名自动追加后缀
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **{k: np.asarray(v) for k, v in params.items()})
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    man = dict(format=FORMAT, file=path.name, sha256=_sha(path),
               fingerprint=fingerprint(params),
               tensors={k: dict(shape=list(v.shape), dtype=str(v.dtype))
                        for k, v in params.items()},
               n_params=int(sum(v.size for v in params.values())),
               bytes=int(path.stat().st_size),
               created=time.strftime("%Y-%m-%dT%H:%M:%S"),
               meta=meta or {})
    mp = path.with_name(path.name + MANIFEST_SUFFIX)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, mp)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
    return man


def verify(path: str | Path) -> Dict[str, Any]:
    path = Path(path); mp = path.with_name(path.name + MANIFEST_SUFFIX)
    if not path.exists(): return dict(ok=False, reason="missing_ckpt")
    if not mp.exists(): return dict(ok=False, reason="missing_manifest")
    man = json.loads(mp.read_text(encoding="utf-8"))
    if man.get("format") != FORMAT: return dict(ok=False, reason="format")
    if man.get("sha256") != _sha(path): return dict(ok=False, reason="sha_mismatch")
    with np.load(path) as z:
        params = {k: z[k] for k in z.files}
    if man.get("fingerprint") != fingerprint(params):
        return dict(ok=False, reason="fingerprint_mismatch")
    return dict(ok=True, format=FORMAT, n_params=man["n_params"],
                bytes=man["bytes"], tensors=len(params), meta=man.get("meta", {}))


def load(path: str | Path, strict: bool = True) -> Dict[str, np.ndarray]:
    v = verify(path)
    if strict and not v.get("ok"): raise ValueError(f"checkpoint 校验失败: {v['reason']}")
    with np.load(path) as z:
        return {k: z[k].astype(np.float64).copy() for k in z.files}


def write_manifest(entries: Iterable[Path], out: str | Path, root: Path) -> Dict[str, Any]:
    """发布清单：交付物逐文件 SHA-256（与 atlas/MANIFEST.sha256 同口径）。"""
    # 同一路径可能因「目录扫描 + 显式清单」重复出现；按路径去重保证
    # 清单幂等（否则每次跑门禁都会写回重复行，且后续交付核验必然失败）
    seen: Dict[str, Path] = {}
    for p in entries:
        if p.is_file():
            rel = str(p.relative_to(root))
            seen.setdefault(rel, p)
    rows = [dict(path=rel, sha256=_sha(p), bytes=p.stat().st_size)
            for rel, p in sorted(seen.items())]
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{r['sha256']}  {r['path']}" for r in rows]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dict(files=len(rows), out=str(out))
