#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""源码树薄包装：等价于 `simplcore-serve`（包内入口 simplcore/production/cli.py）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simplcore.production.cli import main

if __name__ == "__main__": main()
