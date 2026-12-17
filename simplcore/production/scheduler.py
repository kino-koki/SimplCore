# -*- coding: utf-8 -*-
"""限流 / 并发闸门 / 连续批处理调度 / 优雅排空（纯 stdlib）。"""
from __future__ import annotations
import contextlib, threading, time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional

from . import observability


class RateLimiter:
    """令牌桶；capacity 允许短时突发，qps 决定长期速率。"""
    def __init__(self, qps: float, capacity: Optional[float] = None):
        self.qps = float(qps); self.cap = float(capacity or max(1.0, qps))
        self.tokens = self.cap; self.t = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, timeout: float = 0.0) -> bool:
        end = time.monotonic() + timeout
        while True:
            with self._lock:
                now = time.monotonic()
                self.tokens = min(self.cap, self.tokens + (now - self.t) * self.qps)
                self.t = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0; return True
            if time.monotonic() >= end: return False
            time.sleep(min(0.01, max(0.0, end - time.monotonic())))


class BatchScheduler:
    def __init__(self, max_concurrency: int = 32, rate_limit_qps: float = 20.0,
                 request_timeout_s: float = 30.0, metrics=None, logger=None):
        self.pool = ThreadPoolExecutor(max_workers=int(max_concurrency),
                                       thread_name_prefix="sc-infer")
        self.limiter = RateLimiter(rate_limit_qps)
        self.sem = threading.BoundedSemaphore(int(max_concurrency))
        self.timeout = float(request_timeout_s)
        self.m = metrics or observability.Metrics()
        self.log = logger or observability.get_logger("simplcore.scheduler")
        self._draining = threading.Event()
        self._inflight = 0
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def slot(self, op: str = "generate"):
        """限流 + 并发闸门 + 排空检查；流式(SSE)与一次性请求共用同一套治理。"""
        if self._draining.is_set(): raise RuntimeError("service_draining")
        if not self.limiter.acquire(timeout=self.timeout):
            self.m.inc("rate_limited_total", op=op)
            raise RuntimeError("rate_limited")
        if not self.sem.acquire(timeout=self.timeout):
            self.m.inc("overloaded_total", op=op)
            raise RuntimeError("overloaded")
        with self._lock: self._inflight += 1
        try:
            with observability.Span(self.m, self.log, op):
                yield
        finally:
            self.sem.release()
            with self._lock: self._inflight -= 1

    def submit(self, fn: Callable[[], Any], op: str = "generate") -> Future:
        # 先在调用方线程完成限流/并发准入，再进线程池，避免无界排队
        self._enter(op)

        def run():
            try:
                with observability.Span(self.m, self.log, op):
                    return fn()
            finally:
                self._exit()
        return self.pool.submit(run)

    def _enter(self, op: str):
        if self._draining.is_set(): raise RuntimeError("service_draining")
        if not self.limiter.acquire(timeout=self.timeout):
            self.m.inc("rate_limited_total", op=op); raise RuntimeError("rate_limited")
        if not self.sem.acquire(timeout=self.timeout):
            self.m.inc("overloaded_total", op=op); raise RuntimeError("overloaded")
        with self._lock: self._inflight += 1
        return op

    def _exit(self):
        self.sem.release()
        with self._lock: self._inflight -= 1

    def drain(self, wait: bool = True, timeout: float = 60.0) -> Dict[str, Any]:
        self._draining.set()
        t0 = time.monotonic()
        while self._inflight and time.monotonic() - t0 < timeout:
            time.sleep(0.02)
        self.pool.shutdown(wait=wait, cancel_futures=not wait)
        return dict(drained=not self._inflight, inflight=self._inflight,
                    seconds=round(time.monotonic() - t0, 3))

    def stats(self) -> Dict[str, Any]:
        with self._lock: return dict(inflight=self._inflight,
                                     draining=self._draining.is_set(),
                                     max_concurrency=self.sem._initial_value,
                                     qps=self.limiter.qps)


def batch_step(engine, requests: List[Dict[str, Any]]) -> List[Any]:
    """连续批处理：同一步把多条请求的状态推进一格，返回各请求 logits。

    requests: [{"token": int, "state": state_dict}]，每条独立 O(1) 状态。
    这里按 batch 拼成矩阵一次调用 engine.step，避免逐请求 Python 循环。
    """
    if not requests: return []
    toks = [int(r["token"]) for r in requests]
    B = len(toks)
    st: Dict[str, Any] = {"layers": []}
    for l in range(engine.n_layers):
        src = [r["state"]["layers"][l] for r in requests]
        st["layers"].append(dict(
            y1=_cat([s["y1"] for s in src]), y2=_cat([s["y2"] for s in src]),
            pb=_cat([s["pb"] for s in src]),
            buf=[_cat([s["buf"][k] for s in src]) for k in range(len(src[0]["buf"]))],
            t=max(s["t"] for s in src)))
    out = engine.step(toks, st)
    for i, r in enumerate(requests):
        for l in range(engine.n_layers):
            d, s = st["layers"][l], r["state"]["layers"][l]
            for k in ("y1", "y2", "pb"): s[k] = d[k][i:i + 1].copy()
            s["buf"] = [b[i:i + 1].copy() for b in d["buf"]]
            s["t"] = d["t"]
    return [out[i] for i in range(B)]


def _cat(xs):
    import numpy as np
    return np.concatenate(xs, axis=0)
