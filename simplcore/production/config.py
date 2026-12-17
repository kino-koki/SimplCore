# -*- coding: utf-8 -*-
"""生产配置：单一真源、可校验、可环境变量覆盖、可序列化。"""
from __future__ import annotations
import json, os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_PATH = Path(__file__).with_name("defaults.json")


@dataclass
class ServeConfig:
    host: str = "0.0.0.0"
    port: int = 8080
    workers: int = 4
    max_concurrency: int = 32
    request_timeout_s: float = 30.0
    rate_limit_qps: float = 20.0
    max_prompt_chars: int = 8192
    max_new_tokens: int = 256
    ckpt: str = "runs/production/final.npz"
    quantized: bool = False
    guard_level: str = "standard"
    log_level: str = "INFO"
    metrics_enabled: bool = True
    trace_header: str = "X-Request-Id"
    log_file: str = ""
    log_max_bytes: int = 10_000_000
    log_backups: int = 5
    session_max: int = 1024
    session_ttl_s: float = 1800.0
    allow_bootstrap: bool = False  # 生产默认：缺权重直接拒绝启动，绝不跑随机权重

    def validate(self) -> None:
        assert 1 <= self.port <= 65535
        assert self.workers >= 1 and self.max_concurrency >= 1
        assert self.request_timeout_s > 0 and self.rate_limit_qps > 0
        assert 1 <= self.max_new_tokens <= 8192
        assert self.guard_level in ("strict", "standard", "relaxed")
        assert self.log_level in ("DEBUG", "INFO", "WARNING", "ERROR")
        assert self.log_max_bytes >= 1024 and 0 <= self.log_backups <= 20
        assert self.session_max >= 1 and self.session_ttl_s > 0

    @classmethod
    def load(cls, path: Optional[str] = None, env_prefix: str = "SIMPLCORE_") -> "ServeConfig":
        p = Path(path) if path else DEFAULT_PATH
        raw: Dict[str, Any] = {}
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            raw = json.loads(txt) if p.suffix == ".json" else _yaml(txt)
        # 环境变量覆盖（仅覆盖已声明字段，类型按默认值转换）
        d = cls()
        for k, v in raw.items():
            if hasattr(d, k): setattr(d, k, v)
        for k in asdict(d):
            ev = os.environ.get(env_prefix + k.upper())
            if ev is None: continue
            cur = getattr(d, k)
            setattr(d, k, type(cur)(ev) if not isinstance(cur, bool)
                    else ev.lower() in ("1", "true", "yes", "on"))
        d.validate()
        return d

    def to_dict(self) -> Dict[str, Any]: return asdict(self)


def _yaml(txt: str) -> Dict[str, Any]:
    import yaml
    return yaml.safe_load(txt) or {}
