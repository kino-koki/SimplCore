# -*- coding: utf-8 -*-
"""结构化日志 / Prometheus 指标 / trace id（纯 stdlib）。"""
from __future__ import annotations
import json, logging, logging.handlers, sys, threading, time, uuid
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, Optional

_RESERVED = {"msg", "args", "levelname", "levelno", "pathname", "filename",
             "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
             "created", "msecs", "relativeCreated", "thread", "threadName",
             "processName", "process", "name", "message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, rec: logging.LogRecord) -> str:
        d = {k: v for k, v in rec.__dict__.items() if k not in _RESERVED}
        d.update(ts=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(rec.created)),
                 level=rec.levelname, logger=rec.name, msg=rec.getMessage())
        if rec.exc_info: d["exc"] = self.formatException(rec.exc_info)
        return json.dumps(d, ensure_ascii=False, default=str)


def get_logger(name: str = "simplcore.serve", level: str = "INFO",
               stream=None, log_file: str = "", max_bytes: int = 10_000_000,
               backups: int = 5) -> logging.Logger:
    """结构化日志：stderr + 可选轮转文件（两者同为 JSON 行）。"""
    lg = logging.getLogger(name)
    if not lg.handlers:
        h = logging.StreamHandler(stream or sys.stderr)
        h.setFormatter(JsonFormatter()); lg.addHandler(h)
    if log_file and not any(isinstance(h, logging.handlers.RotatingFileHandler)
                            for h in lg.handlers):
        from logging.handlers import RotatingFileHandler
        fp = Path(log_file)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(fp, maxBytes=max_bytes, backupCount=backups,
                                 encoding="utf-8")
        fh.setFormatter(JsonFormatter()); lg.addHandler(fh)
    lg.setLevel(getattr(logging, level.upper(), logging.INFO))
    lg.propagate = False
    return lg


class Metrics:
    """线程安全计数器/直方图；render() 输出 Prometheus text exposition。"""
    def __init__(self):
        self._lock = threading.Lock()
        self.c: Dict[str, float] = defaultdict(float)
        self.h: Dict[str, list] = defaultdict(list)
        self.started = time.time()

    def inc(self, name: str, v: float = 1.0, **labels):
        with self._lock: self.c[(name, tuple(sorted(labels.items())))] += v

    def observe(self, name: str, v: float, **labels):
        with self._lock: self.h[(name, tuple(sorted(labels.items())))].append(float(v))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return dict(counters={str(k): v for k, v in self.c.items()},
                        histograms={str(k): list(v) for k, v in self.h.items()},
                        uptime_s=time.time() - self.started)

    @staticmethod
    def _lbl(k) -> str:
        if isinstance(k, str):  # ast.literal_eval 兼容 tuple 键
            import ast
            try: k = ast.literal_eval(k)
            except Exception: return ""
        if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], (tuple, list)):
            pairs = k[1]
        else: return ""
        if not pairs: return ""
        return "{" + ",".join(f'{a}="{b}"' for a, b in pairs) + "}"

    def render(self) -> str:
        s = self.snapshot(); lines = [
            "# HELP simplcore_uptime_seconds Service uptime",
            "# TYPE simplcore_uptime_seconds gauge",
            f"simplcore_uptime_seconds {s['uptime_s']:.3f}"]
        for k, v in s["counters"].items():
            name = k.split(",")[0].strip("('\"")
            lbl = self._lbl(k)
            lines += [f"# TYPE simplcore_{name} counter",
                      f"simplcore_{name}{lbl} {v}"]
        for k, vals in s["histograms"].items():
            name = k.split(",")[0].strip("('\"")
            lbl = self._lbl(k)
            n = len(vals); tot = sum(vals)
            lines += [f"# TYPE simplcore_{name}_count counter",
                      f"simplcore_{name}_count{lbl} {n}",
                      f"# TYPE simplcore_{name}_sum counter",
                      f"simplcore_{name}_sum{lbl} {tot:.6f}"]
            if vals:
                sv = sorted(vals)
                for q in (0.5, 0.95, 0.99):
                    x = sv[min(len(sv) - 1, int(q * len(sv)))]
                    lines.append(f'simplcore_{name}{lbl}{{quantile="{q}"}} {x:.6f}')
        return "\n".join(lines) + "\n"


def new_trace_id() -> str: return uuid.uuid4().hex[:16]


class Span:
    def __init__(self, metrics: Metrics, logger: logging.Logger, name: str,
                 trace: Optional[str] = None):
        self.m, self.log, self.name = metrics, logger, name
        self.trace = trace or new_trace_id(); self.t0 = time.perf_counter()

    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        dt = time.perf_counter() - self.t0
        self.m.observe("request_duration_seconds", dt, op=self.name)
        self.m.inc("requests_total", op=self.name,
                   status="error" if et else "ok")
        self.log.info("span", extra=dict(trace=self.trace, op=self.name,
                                         duration_ms=round(dt * 1000, 3),
                                         status="error" if et else "ok"))
        return False
