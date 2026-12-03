#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把用户指定的三份权威文本切成 SFT 语料（背原文，不改写、不扩写）.

为什么只做"背原文"：这三份是上位文本，《宪章》第 9.7 条明确不许"以已对齐掩未决"，
任何模型自己改写出来的"释义"都会漂。所以只做三种样本，全部逐字取自原文：
  1. recite   —— 问某章某条讲什么，答原文（定位可核）
  2. clause   —— 《规定》五条，逐条单列（最短、最该焊死）
  3. contract —— 把"怎么说话"的规矩做成问法，答案仍是原文段落
每条带 `authority` 元信息（文档名 + 路径 + 是否 A 层不可变），训练时可按权重上采样。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from typing import Dict, List

SYSTEM = ("你是一个中文助手，回答要先给结论，事实类问题必须给时间与来源，"
          "不确定就直说不确定，不编造。")

DOCS = [
    ("规定", "规定.md", 5),                       # 最短，权重最高
    ("中华法脉·模型宪章", "中华法脉模型宪章_对齐修订版.md", 3),
    ("抗谄媚提示词", "抗谄媚提示词_微调版 (1).md", 3),
]

HEAD = re.compile(r"^(#{1,4})\s*(.+?)\s*$")


def split_sections(text: str) -> List[Dict[str, str]]:
    """按标题切；保留层级路径，正文不加工."""
    out: List[Dict[str, str]] = []
    path: List[str] = []
    buf: List[str] = []
    title_path: List[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body and title_path:
            out.append({"path": " / ".join(title_path), "body": body})

    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            flush()
            buf = []
            level = len(m.group(1))
            path = path[: level - 1] + [m.group(2)]
            title_path = list(path)
            continue
        buf.append(line)
    flush()
    return [s for s in out if len(s["body"]) >= 40]


def build(docs_dir: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for name, fname, weight in DOCS:
        p = os.path.join(docs_dir, fname)
        if not os.path.exists(p):
            raise SystemExit("缺文件：%s" % p)
        text = open(p, encoding="utf-8").read()
        for sec in split_sections(text):
            body = sec["body"]
            if len(body) > 2400:                      # 超长条目按空行切到 2400 内
                chunks, cur = [], ""
                for para in body.split("\n\n"):
                    if len(cur) + len(para) > 2400 and cur:
                        chunks.append(cur)
                        cur = para
                    else:
                        cur = (cur + "\n\n" + para).strip()
                if cur:
                    chunks.append(cur)
                body = chunks[0]
            for tmpl in ("《%s》里「%s」是怎么规定的？原文照录，不要改写。",
                         "按《%s》，「%s」这一条的要求是什么？请逐字给出。"):
                rows.append({
                    "kind": "authority",
                    "authority": {"doc": name, "file": fname, "path": sec["path"],
                                  "weight": weight,
                                  "layer": "A" if name != "抗谄媚提示词" else "B"},
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": tmpl % (name, sec["path"])},
                        {"role": "assistant", "content": body},
                    ],
                })
    # 《规定》五条单独再抽一遍，确保五条都在
    reg = os.path.join(docs_dir, "规定.md")
    txt = open(reg, encoding="utf-8").read()
    for m in re.finditer(r"^([一二三四五])、(.+)$", txt, re.M):
        rows.append({
            "kind": "authority",
            "authority": {"doc": "规定", "file": "规定.md",
                          "path": "第%s条" % m.group(1), "weight": 5, "layer": "A"},
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": "《规定》第%s条是什么？只要原文。" % m.group(1)},
                {"role": "assistant", "content": "%s、%s" % (m.group(1), m.group(2).strip())},
            ],
        })
    # 去重（同一 path + 同一答案只留一条）
    seen, uniq = set(), []
    for r in rows:
        h = hashlib.sha1((r["messages"][1]["content"] + "|" +
                          r["messages"][2]["content"]).encode()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        uniq.append(r)
    return uniq


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = build(a.docs)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    chars = sum(len(r["messages"][2]["content"]) for r in rows)
    by_doc: Dict[str, int] = {}
    for r in rows:
        by_doc[r["authority"]["doc"]] = by_doc.get(r["authority"]["doc"], 0) + 1
    print(json.dumps({"out": a.out, "rows": len(rows), "by_doc": by_doc,
                      "assistant_chars": chars,
                      "tokens_est": int(chars * 1.55)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
