# Copyright 2026 (C) kino-kino
"""``python -m simplcore.core.train`` / ``torchrun -m ...`` 兼容入口。"""
from __future__ import annotations

from .main import main

raise SystemExit(main())
