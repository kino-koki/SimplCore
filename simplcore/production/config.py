# -*- coding: utf-8 -*-
"""生产配置：单一真源、可校验、可环境变量覆盖、可序列化。

所有校验用显式 raise，不依赖 assert —— `python -O` / `PYTHONOPTIMIZE=1`
下 assert 会被剥离，生产校验不能因此消失。
"""
from __future__ import annotations
import json, os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_PATH = Path(__file__).with_name("defaults.json")


class ConfigError(ValueError):
    """配置非法：启动时快速失败，带字段名与值，不做隐式兜底。"""


def _bad(field: str, val: Any, why: str) -> "ConfigError":
    return ConfigError(f"invalid {field}={val!r}: {why}")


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
    allow_bootstrap: bool = False
    socket_timeout_s: float = 5.0       # 防慢速/半开连接占住线程
    max_threads: int = 256              # HTTP 线程硬上限（背压）
    cors_origins: str = ""              # 逗号分隔白名单；空 = 不启用 CORS
    metrics_auth_required: bool = False

    def validate(self) -> None:
        def num(f, lo, hi):
            v = getattr(self, f)
            if not isinstance(v, (int, float)) or isinstance(v, bool) \
                    or not (lo <= v <= hi): raise _bad(f, v, f"must be in [{lo}, {hi}]")
        num("port", 1, 65535)
        num("workers", 1, 4096)
        num("max_concurrency", 1, 4096)
        num("request_timeout_s", 0.01, 3600)
        num("rate_limit_qps", 1e-6, 1e6)
        num("max_prompt_chars", 1, 1 << 20)
        num("max_new_tokens", 1, 8192)
        num("log_max_bytes", 1024, 1 << 30)
        num("log_backups", 0, 20)
        num("session_max", 1, 1_000_000)
        num("session_ttl_s", 0.01, 1e7)
        num("socket_timeout_s", 0.1, 600)
        num("max_threads", 1, 100_000)
        if self.guard_level not in ("strict", "standard", "relaxed"):
            raise _bad("guard_level", self.guard_level, "strict/standard/relaxed")
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise _bad("log_level", self.log_level, "DEBUG/INFO/WARNING/ERROR")
        for f in ("host", "ckpt", "log_file", "trace_header", "cors_origins"):
            v = getattr(self, f)
            if not isinstance(v, str) or "\r" in v or "\n" in v:
                raise _bad(f, v, "must be a str without CR/LF")
        if not (1 <= len(self.trace_header) <= 128):
            raise _bad("trace_header", self.trace_header, "1..128 chars")
        for f in ("quantized", "metrics_enabled", "allow_bootstrap",
                  "metrics_auth_required"):
            if not isinstance(getattr(self, f), bool): raise _bad(f, getattr(self, f), "bool")

    @classmethod
    def load(cls, path: Optional[str] = None, env_prefix: str = "SIMPLCORE_") -> "ServeConfig":
        p = Path(path) if path else DEFAULT_PATH
        raw: Dict[str, Any] = {}
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            raw = json.loads(txt) if p.suffix == ".json" else _yaml(txt)
        if not isinstance(raw, dict): raise ConfigError("config root must be a mapping")
        d = cls()
        for k, v in raw.items():
            if not hasattr(d, k): continue       # 未知键忽略，但记录可见性
            cur = getattr(d, k)
            setattr(d, k, _coerce(k, v, cur))
        for k in asdict(d):
            ev = os.environ.get(env_prefix + k.upper())
            if ev is None: continue
            setattr(d, k, _coerce(k, ev, getattr(d, k)))
        d.validate()
        return d

    def to_dict(self) -> Dict[str, Any]: return asdict(self)


def _coerce(field: str, val: Any, cur: Any) -> Any:
    """按字段声明类型转换；非法值抛 ConfigError（不用 assert）。"""
    try:
        if isinstance(cur, bool):
            if isinstance(val, bool): return val
            if isinstance(val, str) and val.lower() in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                return val.lower() in ("1", "true", "yes", "on")
            if isinstance(val, int) and val in (0, 1): return bool(val)
            raise ValueError("expected bool")
        if isinstance(cur, int):
            if isinstance(val, bool): raise ValueError("bool is not int")
            return int(val)
        if isinstance(cur, float): return float(val)
        if isinstance(cur, str): return val if isinstance(val, str) else str(val)
    except (TypeError, ValueError) as e:
        raise _bad(field, val, str(e)) from None
    return val


def _yaml(txt: str) -> Dict[str, Any]:
    import yaml
    return yaml.safe_load(txt) or {}
