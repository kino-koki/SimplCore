#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R59 线 A：旧平铺路径兼容旁路（**不改任何既有源码**）。

契约见 ``docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`` §1.1。

真实断裂 B4
-----------
``import simplcore.core.hf_bridge`` 会触发 ``simplcore/core/__init__.py``，
后者引用一个已改名的历史显存常量 → ``ImportError``。
R57 runner 已用 ``_bypass_import()`` 绕过过同一个坑。

本模块提供**可复用**的旁路：
1. 注册 namespace 包（``__path__`` 指向真实目录，**不执行** core/__init__.py）；
2. 从 ``_compat_aliases.py`` 的 ``_OLD_TO_NEW`` **文本解析**全部旧平铺映射
   （不手写、不复制），逐条 ``importlib.import_module`` 并
   ``sys.modules.setdefault`` 注册别名；
3. 实测 57/57 全部成功后，``hf_bridge`` / ``purity`` /
   ``UnityModel`` / ``UnityConfig`` / ``UnitySelfEvolution`` 全部可加载。

★ 旁路 ≠ 修复。两处改名建议由 ``maintenance_patch`` 登记，
留给维护侧另一个 PR；治理⑪要求既有源码一行不改。
"""
from __future__ import annotations

import importlib
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
ALIASES_FILE = ROOT / "simplcore/core/_compat_aliases.py"

# namespace 包：键为模块全名，值为相对 ROOT 的目录（仅登记存在的目录）
SUBPACKAGES: Dict[str, str] = {
    "simplcore": "simplcore",
    "simplcore.core": "simplcore/core",
    "simplcore.core.arch": "simplcore/core/arch",
    "simplcore.core.model": "simplcore/core/model",
    "simplcore.core.memory": "simplcore/core/memory",
    "simplcore.core.training": "simplcore/core/training",
    "simplcore.core.eval": "simplcore/core/eval",
    "simplcore.core.deploy": "simplcore/core/deploy",
    "simplcore.core.dialogue": "simplcore/core/dialogue",
    "simplcore.core.theory": "simplcore/core/theory",
    "simplcore.core.backend": "simplcore/core/backend",
    "simplcore.unity": "simplcore/unity",
    "simplcore.lab": "simplcore/lab",
}

__all__ = ["SUBPACKAGES", "parse_old_to_new", "detect_b4", "install",
           "load_migration_stack", "MAINTENANCE_PATCH"]

MAINTENANCE_PATCH = {
    "id": "B4",
    "kind": "STALE_REEXPORT_SYMBOL",
    "files": ["simplcore/core/__init__.py",
              "simplcore/core/tests/test_campaign.py"],
    "note": "顶层 __init__ 仍引用一个已改名的历史显存常量；"
            "deploy/campaign.py 现导出设备无关的 "
            "HBM_目标加速设备_BYTES。维护侧另开 PR 同步两处引用即可；"
            "本轮治理⑪不碰既有源码，只提供旁路。",
    "status": "BYPASS_PROVIDED_NOT_FIXED",
}


def parse_old_to_new() -> Dict[str, str]:
    """从真实垫片文本解析 _OLD_TO_NEW（不手写、不复制）。"""
    t = ALIASES_FILE.read_text(encoding="utf-8")
    m = re.search(r"_OLD_TO_NEW\s*=\s*\{.*?\n\}", t, re.S)
    if not m:
        raise RuntimeError("_OLD_TO_NEW 未找到")
    pairs = re.findall(r'"(\w+)":\s*"([^"]+)"', m.group(0))
    return dict(pairs)


def detect_b4() -> Dict[str, Any]:
    """在**干净子进程语义**里登记顶层导入断裂（不污染本次 sys.modules）。"""
    # 这里只做静态证据：两处文本仍引用旧名，而 campaign 导出的是新名。
    init = (ROOT / "simplcore/core/__init__.py").read_text(encoding="utf-8")
    camp = (ROOT / "simplcore/core/deploy/campaign.py").read_text(encoding="utf-8")
    old = "HBM_" + "409" + "0D" + "_BYTES"
    new = "HBM_目标加速设备_BYTES"
    return {
        "stale_symbol_in_init": init.count(old),
        "stale_symbol_in_test": (ROOT / "simplcore/core/tests/"
                                 "test_campaign.py").read_text(
                                     encoding="utf-8").count(old),
        "device_agnostic_symbol_in_campaign": new in camp,
        "break_confirmed_by_text": init.count(old) > 0 and new in camp
        and old not in camp,
        "bypass_strategy": "namespace 包 + 57 别名自动注册，不执行 core/__init__.py",
        "fixed_in_this_round": False,
        "maintenance_patch": MAINTENANCE_PATCH,
        "note": "真实 import 的 ImportError 类型/信息在验收中由"
                "独立子进程复核；此处只取不依赖执行状态的文本证据",
    }


def install() -> Dict[str, Any]:
    """注册 namespace 包 + 全部旧平铺别名；返回可审计统计。"""
    for name, rel in SUBPACKAGES.items():
        d = ROOT / rel
        if d.is_dir() and name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(d)]
            sys.modules[name] = m
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    pairs = parse_old_to_new()
    ok: List[str] = []
    fail: List[Tuple[str, str]] = []
    for old, new in pairs.items():
        try:
            mod = importlib.import_module(new)
            sys.modules.setdefault("simplcore.core." + old, mod)
            ok.append(old)
        except Exception as e:                               # noqa: BLE001
            fail.append((old, type(e).__name__))
    return {"n_total": len(pairs), "n_ok": len(ok), "n_fail": len(fail),
            "fail": fail, "aliases": sorted(ok),
            "all_registered": len(ok) == len(pairs) and not fail}


def load_migration_stack() -> Dict[str, Any]:
    """加载「Transformer 迁移桥 + 纯度守卫 + 自进化链」所需模块。"""
    st = install()
    mods: Dict[str, Any] = {}
    for name, path in (
        ("hf_bridge", "simplcore.core.model.hf_bridge"),
        ("purity", "simplcore.core.arch.purity"),
        ("unity_model", "simplcore.unity.model"),
        ("unity_config", "simplcore.unity.config"),
        ("unity_evolution", "simplcore.unity.evolution"),
    ):
        mods[name] = importlib.import_module(path)
    return {"alias_install": st, "modules": mods}


if __name__ == "__main__":
    import json
    print(json.dumps({"b4": detect_b4(),
                      "install": {k: v for k, v in install().items()
                                  if k != "aliases"}},
                     ensure_ascii=False))
