# -*- coding: utf-8 -*-
"""多轮会话状态仓库：每会话一份 O(1) 常驻状态，不随轮数/长度增长。

SGC 没有 KV cache，会话延续靠的是**复用常驻状态**（IIR/极点组/哈希表），
因此这里不是"缓存历史 token"，而是缓存固定大小的状态张量：
* `state_bytes` 与对话轮数、累计 token 数**无关**；
* 容量有上限 + TTL + LRU 淘汰，避免无限内存增长；
* 按调用方（API key 或 anon）隔离，禁止跨租户取用会话；
* 加锁，HTTP 线程池并发安全。
"""
from __future__ import annotations
import re, threading, time
from collections import OrderedDict
from typing import Any, Dict, Optional

_SID = re.compile(r"^[A-Za-z0-9_\-:.]{1,128}$")


class SessionError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code); self.code, self.detail = code, detail


class SessionStore:
    def __init__(self, engine, max_sessions: int = 1024, ttl_s: float = 1800.0):
        assert max_sessions >= 1 and ttl_s > 0
        self.engine = engine
        self.max_sessions = int(max_sessions)
        self.ttl = float(ttl_s)
        self._d: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.evicted = 0
        self.expired = 0

    @staticmethod
    def valid(sid: Any) -> bool:
        return isinstance(sid, str) and bool(_SID.match(sid))

    def _purge(self):
        now = time.time()
        for k in list(self._d):
            if now - self._d[k]["t"] > self.ttl:
                del self._d[k]; self.expired += 1

    def get(self, sid: str, owner: str = "anon") -> Dict[str, Any]:
        """取（或创建）会话状态；返回可原地更新的 state dict。"""
        if not self.valid(sid): raise SessionError("invalid_session_id")
        with self._lock:
            self._purge()
            ent = self._d.get(sid)
            if ent is not None:
                if ent["owner"] != owner: raise SessionError("session_forbidden")
                ent["t"] = time.time(); ent["turns"] += 1
                self._d.move_to_end(sid)
                return ent["state"]
            if len(self._d) >= self.max_sessions:
                self._d.popitem(last=False); self.evicted += 1
            ent = dict(state=self.engine.init_state(1), owner=owner,
                       t=time.time(), turns=1)
            self._d[sid] = ent
            return ent["state"]

    def clear(self, sid: str, owner: str = "anon") -> bool:
        if not self.valid(sid): raise SessionError("invalid_session_id")
        with self._lock:
            ent = self._d.get(sid)
            if ent is None: return False
            if ent["owner"] != owner: raise SessionError("session_forbidden")
            del self._d[sid]; return True

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            self._purge()
            return dict(active=len(self._d), max_sessions=self.max_sessions,
                        ttl_s=self.ttl, evicted=self.evicted,
                        expired=self.expired,
                        state_bytes_per_session=self.engine.state_bytes(1),
                        total_state_bytes=len(self._d) * self.engine.state_bytes(1))
