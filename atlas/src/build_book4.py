# -*- coding: utf-8 -*-
"""SimplCore 架构全景手册 · 30 页纯文本省墨版
- 纯黑 #000 / 纸白，零底色、零边框、零彩线、零图片
- A4 两栏，按块边界均衡分栏；偏满页自动切紧凑档
- 只收已成立的模块、定理、能力与结论性边界
"""
from __future__ import annotations
import html, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book4_data_a as A
import book4_data_b as B
import book4_data_c as C
import book4_supplement as S

PAGES = A.PAGES + B.PAGES + C.PAGES
assert len(PAGES) == 31, f"expected 31 (1 map + 30 sections), got {len(PAGES)}"
# 给偏薄的节追加实质材料（键 = 节号 = PAGES 下标，封面占 0）
for _k, _blocks in S.EXTRA.items():
    PAGES[_k]["blocks"].extend(_blocks)

def rich(s):
    s = str(s).replace("<strong>", "\x01").replace("</strong>", "\x02")
    s = html.escape(s, quote=False)
    return s.replace("\x01", "<b>").replace("\x02", "</b>")

def plain_len(h):
    return len(re.sub(r"<[^>]+>", "", h).replace("&nbsp;", " "))

TAG = {"plain": "〔白话〕", "edge": "〔边界〕", "key": "〔要点〕",
       "story": "〔场景〕", "void": "〔边界〕", "box2": "〔要点〕"}

def block_html(b):
    t = b["t"]
    if t in ("p", "note"):
        return f'<p>{rich(b["s"])}</p>'
    if t in ("h", "sub"):
        return f'<p class="sub">{rich(b["s"])}</p>'
    if t in TAG:
        title = b.get("title", "")
        lab = TAG[t] + ((" " + rich(title)) if title else "")
        return f'<p class="note"><span class="tag">{lab}</span>{rich(b["s"])}</p>'
    if t == "code":
        return f'<pre class="code">{html.escape(str(b["s"]), quote=False)}</pre>'
    if t == "table":
        cap = b.get("cap", "")
        out = [f'<p class="cap">{rich(cap)}</p>'] if cap else []
        for i, r in enumerate([b["head"]] + b["rows"]):
            cls = "row head" if i == 0 else "row"
            out.append(f'<p class="{cls}">' + " ｜ ".join(rich(x) for x in r) + "</p>")
        return "".join(out)
    if t in ("steps", "bullets"):
        return "".join(f'<p class="step">{i}. {rich(x)}</p>'
                       for i, x in enumerate(b["items"], 1))
    if t == "diagram":
        lines = []
        for i, layer in enumerate(b["layers"]):
            if i: lines.append("   ↓")
            lines.append(f'{layer["h"]}：' + " ｜ ".join(layer["nodes"]))
        return f'<pre class="code">{html.escape(chr(10).join(lines), quote=False)}</pre>'
    if t == "arch":
        return f'<p class="note"><span class="tag">〔架构层次〕</span>' + \
               " · ".join(rich(x) for x in b.get("layers", [])) + "</p>"
    raise ValueError(t)

CSS = r"""
@page { size: A4; margin: 0; }
*{ box-sizing:border-box; }
html,body{ margin:0; padding:0; color:#000; }
body{ font-family:"Noto Sans CJK SC","Noto Sans SC",sans-serif; }
.page{ width:210mm; height:297mm; padding:12.5mm 14mm 11mm; position:relative;
  overflow:hidden; color:#000; break-after:page; page-break-after:always;
  break-inside:avoid; page-break-inside:avoid; }
.hd{ display:flex; justify-content:space-between; align-items:baseline;
  font-size:7.8pt; margin-bottom:2.2mm; }
h1{ font-size:13.6pt; font-weight:600; line-height:1.36; margin:0 0 1.6mm; }
.lead{ font-size:9.7pt; line-height:1.6; margin:0 0 3mm; }
.cols{ display:flex; gap:6.5mm; align-items:flex-start; }
.col{ flex:1; min-width:0; }
p{ font-size:9.5pt; line-height:1.8; margin:0 0 2.4mm; text-align:justify;
  orphans:2; widows:2; }
b{ font-weight:600; }
.sub{ font-weight:600; margin-top:2.4mm; }
.note{ font-size:9.2pt; line-height:1.74; }
.tag{ font-weight:600; }
pre.code{ font-family:"Noto Sans Mono CJK SC",monospace; font-size:8.2pt;
  line-height:1.62; margin:0 0 2.2mm; white-space:pre-wrap; word-break:break-word;
  padding-left:2.4mm; }
.row{ font-size:9pt; line-height:1.66; margin:0 0 .85mm; }
.row.head{ font-weight:600; margin-bottom:1.2mm; }
.cap{ font-size:8.6pt; line-height:1.55; margin:0 0 1.2mm; }
.step{ font-size:9.3pt; line-height:1.72; margin:0 0 1.5mm; }
.take{ font-size:9.2pt; line-height:1.64; margin-top:2.6mm; }
.foot{ position:absolute; bottom:6mm; left:14mm; right:14mm;
  display:flex; justify-content:space-between; font-size:7.4pt; }
/* 偏满页：两档紧凑，仍不加任何装饰 */
.page.tight p{ font-size:9.2pt; line-height:1.62; margin-bottom:1.8mm; }
.page.tight pre.code{ font-size:7.9pt; line-height:1.48; }
.page.tight .row{ font-size:8.7pt; line-height:1.55; }
.page.tight h1{ font-size:13pt; }
.page.tight .lead{ font-size:9.3pt; margin-bottom:2.3mm; }
.page.ultra p{ font-size:8.2pt; line-height:1.39; margin-bottom:1.05mm; }
.page.ultra pre.code{ font-size:7.1pt; line-height:1.3; }
.page.ultra .row{ font-size:7.8pt; line-height:1.36; }
.page.ultra .cap, .page.ultra .step, .page.ultra .note{ font-size:8pt; }
.page.ultra h1{ font-size:12pt; }
.page.ultra .lead{ font-size:8.4pt; margin-bottom:1.9mm; }
.page.ultra .take{ font-size:8.2pt; margin-top:1.5mm; }
"""

def split_cols(blocks):
    """按块边界把内容均分到左右两栏，返回 (left_html, right_html)。"""
    total = sum(n for _, n in blocks)
    best_i, best_diff = 1, float("inf")
    acc = 0
    for i, (_, n) in enumerate(blocks[:-1], 1):
        acc += n
        diff = abs(acc - total / 2)
        if diff < best_diff:
            best_i, best_diff = i, diff
    return ("".join(h for h, _ in blocks[:best_i]),
            "".join(h for h, _ in blocks[best_i:]))

def page_html(i, p):
    blocks = [(block_html(b), plain_len(block_html(b))) for b in p["blocks"]]
    total = sum(n for _, n in blocks)
    l, r = split_cols(blocks)
    take = p.get("take", "")
    if take:
        r += f'<p class="take"><b>要点：</b>{rich(take)}</p>'
    cls = " tight" if total > 1500 else ""
    if total > 1900:
        cls = " ultra"
    kind = " cover" if p.get("kind") == "cover" else ""
    return (f'<section class="page{cls}{kind}">'
            f'<div class="hd"><span>{i:02d} / 31</span>'
            f'<span>SimplCore 架构全景 · 模块 / 定理 / 能力边界</span></div>'
            f'<h1>{html.escape(p["title"])}</h1>'
            f'<p class="lead">{rich(p["lead"])}</p>'
            f'<div class="cols"><div class="col">{l}</div>'
            f'<div class="col">{r}</div></div>'
            f'<div class="foot"><span>{html.escape(p["part"])} · {html.escape(p["kicker"])}</span>'
            f'<span>{i} / 31</span></div></section>')

def main():
    parts = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<title>SimplCore 架构全景 · 模块、定理与能力边界</title>',
             f'<style>{CSS}</style></head><body>']
    stats = []
    for i, p in enumerate(PAGES, 1):
        parts.append(page_html(i, p))
        n = sum(plain_len(block_html(b)) for b in p["blocks"])
        stats.append((i, n, p["title"]))
    parts.append('</body></html>')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "document_book4.html")
    open(out, "w", encoding="utf-8").write("\n".join(parts))
    print("pages:", len(PAGES), "| html:", out, "| bytes:", os.path.getsize(out))
    for i, n, t in stats:
        flag = "ULTRA" if n > 2550 else ("tight" if n > 2050 else "")
        print(f"  {i:02d}  {n:>5}  {flag:<5}  {t}")
    return out

if __name__ == "__main__":
    main()
