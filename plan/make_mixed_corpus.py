#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把知识语料与人设语料按 epoch 权重合成一份，给 sft9b_gpu 用.

为什么不改训练器加 `--persona-epochs`：训练器只认一个 `--corpus`，改它就得动
已经跑通过的那条链路。语料层的"重复 N 次"等价于"多训 N 个 epoch"，还更可控——
想让知识占 2 份、人设占 1 份，就重复两次，行数一眼能数。
"""
from __future__ import annotations

import argparse
import json
import os


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knowledge", default="/root/qinai-knowledge-2026/corpus/sft/train.jsonl")
    ap.add_argument("--persona", default="/root/qinai-knowledge-2026/corpus/persona/train.jsonl")
    ap.add_argument("--authority", default="",
                    help="权威文本语料（规定/宪章/抗谄媚），逐字原文，权重单独给")
    ap.add_argument("--a-copies", type=int, default=4,
                    help="权威语料重复份数：它只有 4 万字，靠份数把权重抬到"
                         "和 1.6M token 的知识语料同一量级")
    ap.add_argument("--k-copies", type=int, default=1)
    ap.add_argument("--p-copies", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    k = [l for l in open(a.knowledge, encoding="utf-8") if l.strip()]
    p = ([l for l in open(a.persona, encoding="utf-8") if l.strip()]
         if a.p_copies > 0 and os.path.exists(a.persona) else [])
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    au = ([l for l in open(a.authority, encoding="utf-8") if l.strip()]
          if a.authority and os.path.exists(a.authority) else [])
    with open(a.out, "w", encoding="utf-8") as f:
        for _ in range(max(a.a_copies, 0)):
            f.writelines(au)
        for _ in range(max(a.k_copies, 0)):
            f.writelines(k)
        for _ in range(max(a.p_copies, 0)):
            f.writelines(p)
    def n(l):
        return len(json.loads(l)["messages"][-1]["content"])

    chars = (sum(n(l) for l in k) * a.k_copies
             + sum(n(l) for l in p) * a.p_copies
             + sum(n(l) for l in au) * max(a.a_copies, 0))
    print(json.dumps({"out": a.out,
                      "rows": (max(a.a_copies, 0) * len(au)
                               + max(a.k_copies, 0) * len(k)
                               + max(a.p_copies, 0) * len(p)),
                      "authority_rows": len(au) * max(a.a_copies, 0),
                      "knowledge_rows": len(k), "persona_rows": len(p),
                      "assistant_chars": chars,
                      "tokens_est": int(chars * 1.55)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
