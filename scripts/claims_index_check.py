#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""宣称状态索引的静态自证（纯 stdlib，不依赖 torch/GPU）。

    python3 scripts/claims_index_check.py

修的是信息架构问题：首屏胜利数字属「机制对照」，决定性判负结论散在长段落，
读者容易只带走前者。新增 docs/CLAIMS.md 一张状态表 + README 首屏导航块，
**不删 README 任何一行**（224 项门禁对 README 有 11 处硬断言）。

判据（产物前固定）：
  C1  CLAIMS.md 存在，表头 6 列且列名固定
  C2  每行 6 列齐全，状态在白名单内
  C3  每行证据文件真实存在
  C4  每行「关键读数」是所列证据文件里的**精确子串**（不用正则，避免
      `6.4164` 的 `.` 被当通配符误命中；本轮核查时确实踩到过这个坑）
  C5  README 首屏（前 30 行）有指向 CLAIMS.md 与 §9 的索引块
  C6  README 224 项门禁关键词回归（抽样覆盖各 c* 断言的关键串）
  C7  CLAIMS.md 不新增质量宣称（无 SOTA / 已超越 / 宣称超越）
  C8  首屏口径澄清含 NOT_EXECUTED 与 GPU 限定，且不改原句
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/CLAIMS_INDEX_CHECK.json"
HEADERS = ("宣称", "口径 / 区制", "状态", "关键读数（精确子串）", "证据文件", "最后核验")
STATES = ("已证·机制对照", "已证·tiny 真训", "已证·实现级等价", "部分成立",
          "判负", "未执行", "静态自证")
# 抽样覆盖 production_readiness_gate.py 对 README.md 的硬断言（c15/c48/c49/
# c70/c72/c?/c76/c78/c104 等），证明零删除式插入不破坏门禁。
GATE_KEYWORDS = (
    "只验证了机制正确性，没有验证规模化的质量", "诚实边界",
    "理念性质自证", "**224/224 PASS**", "224 项生产就绪门禁",
    "**这 224 项只覆盖", "轴 1", "轴 2", "轴 3", "不得冲抵", "零参数",
    "轴 4", "轴 5", "预算轴", "口径错觉", "生成质量",
    "公平仲裁", "偏袒", "同算力", "独立 seeds", "B2",
    "轴 7", "FFT", "并行 scan", "收益不对称", "B6",
    "口径修正（源码链核验", "构造性对偶", "未实跑", "并行通路",
    "训练走 FFT", "整段训练",
)


def clean(s):
    return s.strip().strip("`").strip()


def backticks(s):
    return re.findall(r"`([^`]+)`", s)


def main():
    gates, detail = {}, {}
    claims = (ROOT / "docs/CLAIMS.md")
    readme = (ROOT / "README.md")
    ctext = claims.read_text(encoding="utf-8") if claims.exists() else ""
    rtext = readme.read_text(encoding="utf-8")
    lines = ctext.splitlines()

    # C1 表头
    hdr = [l for l in lines if l.startswith("|") and "宣称" in l and "状态" in l
           and "证据文件" in l]
    c1 = len(hdr) >= 1 and all(h in hdr[0] for h in HEADERS)
    gates["C1"] = bool(c1)
    detail["C1"] = dict(header=hdr[0] if hdr else None, expected=list(HEADERS))

    # 取「## 表」到下一个二级标题之间的表格数据行
    try:
        i0 = lines.index("## 表")
    except ValueError:
        i0 = -1
    i1 = next((i for i in range(i0 + 1, len(lines))
               if lines[i].startswith("## ")), len(lines)) if i0 >= 0 else 0
    rows = []
    for l in lines[i0 + 1:i1]:
        if not l.startswith("|"): continue
        cells = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0].startswith("---") or set(cells[0]) <= set("-: "):
            continue
        if "宣称" in cells[0] and "状态" in cells[2]: continue
        rows.append(cells)

    # C2 状态白名单
    bad_state = [(r[0], clean(r[2])) for r in rows if clean(r[2]) not in STATES]
    c2 = bool(rows) and not bad_state and all(len(r) == 6 for r in rows)
    gates["C2"] = bool(c2)
    detail["C2"] = dict(rows=len(rows), states=sorted({clean(r[2]) for r in rows}),
                        bad=bad_state)

    # C3 证据文件存在
    missing, evmap = [], {}
    for r in rows:
        paths = backticks(r[4])
        evmap[r[0]] = paths
        for p in paths:
            if not (ROOT / p).is_file(): missing.append((r[0], p))
    c3 = bool(rows) and not missing
    gates["C3"] = bool(c3)
    detail["C3"] = dict(evidence_files=len({p for v in evmap.values() for p in v}),
                        missing=missing)

    # C4 精确子串（关键：故意不用正则）
    nomatch = []
    for r in rows:
        nums = backticks(r[3])
        if not nums: continue
        texts = [(ROOT / p).read_text(encoding="utf-8", errors="replace")
                 for p in evmap[r[0]]]
        for n in nums:
            if not any(n in t for t in texts): nomatch.append((r[0], n))
    c4 = bool(rows) and not nomatch
    gates["C4"] = bool(c4)
    detail["C4"] = dict(checked=sum(len(backticks(r[3])) for r in rows),
                        nomatch=nomatch, note="精确子串匹配，非正则")

    # C5 首屏索引块
    head = "\n".join(rtext.splitlines()[:30])
    c5 = ("docs/CLAIMS.md" in head and "§9" in head
          and "口径与证据索引" in head and "NOT_EXECUTED" in head)
    gates["C5"] = bool(c5)
    detail["C5"] = dict(first_30_lines=len(rtext.splitlines()[:30]))

    # C6 门禁关键词回归
    miss_kw = [k for k in GATE_KEYWORDS if k not in rtext]
    c6 = not miss_kw
    gates["C6"] = bool(c6)
    detail["C6"] = dict(checked=len(GATE_KEYWORDS), missing=miss_kw)

    # C7 不新增质量宣称
    banned = [b for b in ("SOTA", "已超越", "宣称超越", "全面超越") if b in ctext]
    c7 = not banned
    gates["C7"] = bool(c7)
    detail["C7"] = dict(banned_hits=banned)

    # C8 口径澄清 + 原句保留
    c8 = ("NOT_EXECUTED" in head and "GPU" in head
          and "训练走 FFT" in head and "训练走 FFT" in rtext
          and "不改动下方任何口径" in head)
    gates["C8"] = bool(c8)
    detail["C8"] = dict(original_sentence_intact="训练走 FFT" in rtext,
                        readme_lines=len(rtext.splitlines()),
                        readme_bytes=len(rtext.encode()))

    verdict = "PASS" if all(gates.values()) else "FAIL"
    d = dict(generated_by="scripts/claims_index_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=gates, detail=detail,
             note="纯静态/文档级自证：不训练、不测吞吐、不产生新质量宣称；"
                  "README 零删除式插入（+9 行），224 项门禁关键词零回归。",
             boundaries=["README 大幅瘦身会破坏 11 处门禁硬断言，故本轮不做",
                         "CLAIMS.md 是索引不是新证据，所有读数须精确出自既有文件",
                         "各台不得互相冲抵；§9 不撤销"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in gates.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"CLAIMS_INDEX_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (gates, detail)


if __name__ == "__main__":
    main()
