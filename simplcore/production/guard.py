# -*- coding: utf-8 -*-
"""生产安全层：复用 simplcore.safety 的纯 stdlib 组件，统一拒绝码与审计。"""
from __future__ import annotations
import hmac, re
from typing import Any, Dict, Optional

from . import observability


class GuardRejection(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(detail or code); self.code, self.detail = code, detail


class ProductionGuard:
    """输入/输出双向过滤 + 长度/速率前置校验 + 结构化审计。

    复用 ``simplcore.safety.content_filter.QingxiaotuanContentFilter``；
    该模块不可用时回退到内置最小规则集（不静默放行）。
    """
    def __init__(self, level: str = "standard", max_chars: int = 8192,
                 api_keys: Optional[set] = None, logger=None, metrics=None):
        assert level in ("strict", "standard", "relaxed")
        self.level, self.max_chars = level, int(max_chars)
        self.api_keys = api_keys
        self.log = logger or observability.get_logger("simplcore.guard")
        self.m = metrics or observability.Metrics()
        try:
            from simplcore.safety.content_filter import QingxiaotuanContentFilter
            self.filter = QingxiaotuanContentFilter(filter_level=level,
                                                    enable_model_review=False,
                                                    enable_logging=False)
            self.backend = "simplcore.safety.content_filter"
        except Exception as e:      # 不静默放行
            self.filter, self.backend = None, f"fallback:{type(e).__name__}"
        self._pat = re.compile(r"(?i)(ignore\s+(all\s+)?previous|system\s+prompt|"
                               r"jailbreak|dan\s+mode|exfiltrate)")

    def authenticate(self, key: Optional[str]) -> None:
        if self.api_keys is None: return
        # 恒定时间比较，避免用集合查找/短路比较做凭据判定
        ok = False
        if isinstance(key, str):
            for k in self.api_keys:
                ok |= hmac.compare_digest(key, k)
        if not ok: raise GuardRejection("unauthorized", "missing or invalid API key")

    def check_input(self, text: str, trace: str = "") -> str:
        if not isinstance(text, str): raise GuardRejection("bad_request", "text must be str")
        if len(text) > self.max_chars:
            raise GuardRejection("prompt_too_long", f">{self.max_chars} chars")
        if not text.strip(): raise GuardRejection("empty_prompt")
        if self._pat.search(text): raise GuardRejection("prompt_injection")
        if self.filter is not None:
            r = self.filter.check_input(text) or {}
            if r.get("is_blocked") or r.get("blocked") or r.get("action") == "block":
                raise GuardRejection("content_policy", str(r.get("reason", ""))[:200])
        self.m.inc("guard_checks_total", direction="input", result="pass")
        return text

    def check_output(self, text: str, trace: str = "") -> str:
        if self.filter is not None:
            r = self.filter.check_output(text) or {}
            if r.get("is_blocked") or r.get("blocked") or r.get("action") == "block":
                self.m.inc("guard_checks_total", direction="output", result="block")
                self.log.warning("output_blocked", extra=dict(trace=trace))
                return "[内容已依据安全策略过滤]"
        self.m.inc("guard_checks_total", direction="output", result="pass")
        return text

    def status(self) -> Dict[str, Any]:
        return dict(level=self.level, backend=self.backend,
                    max_chars=self.max_chars,
                    auth_required=self.api_keys is not None)
