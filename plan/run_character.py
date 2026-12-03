#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""开机就能跑的人物生成：有真权重走真模型，没有就明确报缺，不偷偷换假图.

用法：
  python3 plan/run_character.py --brief "一位穿风衣的中年男人，雨夜街头" --out runs/c1
  ZIMAGE_DIR=/w/z-image WAN22_DIR=/w/wan22 python3 plan/run_character.py ... --real
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.pipeline.backends import (ProceduralImageBackend,
                                         ProceduralVideoBackend,
                                         StaticTextBackend)
from simplcore.pipeline.char_flow import CharacterFlow


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", required=True)
    ap.add_argument("--style", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4, help="每轮投几张")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8, help="Z-Image-Turbo 官方推荐 8")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--real", action="store_true", help="用真权重（需 ZIMAGE_DIR/WAN22_DIR）")
    a = ap.parse_args(argv)

    if a.real:
        from simplcore.pipeline.backends import WanA14BBackend, ZImageTurboBackend
        image = ZImageTurboBackend(os.environ.get("ZIMAGE_DIR", ""))
        video = WanA14BBackend(os.environ.get("WAN22_DIR", ""))
    else:
        image = ProceduralImageBackend(a.out)
        video = ProceduralVideoBackend(a.out)
    flow = CharacterFlow(a.out, text=StaticTextBackend(), image=image, video=video,
                         n_candidates=a.n, max_rounds=a.rounds, size=a.size,
                         steps=a.steps, seconds=a.seconds, fps=a.fps)
    res = flow.run(a.brief, a.style)
    print(json.dumps({"ok": res.ok, "chosen": res.chosen and res.chosen["path"],
                      "video": res.video and res.video["path"],
                      "verdict": res.review and res.review["verdict"],
                      "total_ms": round(sum(s.ms for s in res.stages), 1),
                      "stages": [s.name for s in res.stages],
                      "manifest": res.manifest_path,
                      "notes": res.notes}, ensure_ascii=False, indent=2))
    return 0 if res.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
