#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""独立验证器**子进程入口**：stdin JSON witness → stdout JSON verdict。

这是 V1 的物理隔离边界：本进程只加载 ``independent_verifier.py``，
**不加载** ``rsi_like_improver`` / ``endogenous_probe`` /
``l3_improver`` 等任何被验证对象。输入只走 stdin，输出只走 stdout。

    python3 scripts/verifier_entry.py < witness.json > verdict.json

也可被验收脚本 import 后调用 ``run_verifier(witness)``。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
VERIFIER = ROOT / "simplcore/core/memory/independent_verifier.py"


def _load():
    name = "simplcore_independent_verifier_entry"
    spec = importlib.util.spec_from_file_location(name, str(VERIFIER))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def run_verifier(witness: Dict[str, Any], timeout: int = 90) -> Dict[str, Any]:
    """在**独立 OS 进程**里跑验证器，返回 verdict dict。"""
    r = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        input=json.dumps(witness, ensure_ascii=False),
        capture_output=True, text=True, cwd=str(ROOT), timeout=timeout)
    if r.returncode != 0:
        return {"verdict": "REJECT", "reasons": [f"verifier process exit={r.returncode}"],
                "stderr": r.stderr.strip()[:300], "isolated_process": True}
    out = json.loads(r.stdout.strip())
    out.setdefault("isolated_process", True)
    return out


def _main() -> int:
    m = _load()
    w = json.loads(sys.stdin.read())
    v = m.verify_update(w)
    # 自证隔离：本进程里没有任何被验证对象
    banned = ("rsi_like_improver", "endogenous_probe", "l3_improver",
              "l2_ledger", "rsi_like", "endogenous")
    v["isolated_process"] = True
    v["improver_loaded"] = any(
        b in k for k in sys.modules for b in banned)
    v["verifier_module"] = str(VERIFIER.relative_to(ROOT))
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
