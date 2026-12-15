# -*- coding: utf-8 -*-
"""Anthropic 风格通读本：暖象牙纸底 + 思源宋体标题 + 赤陶细线 + 大量留白。
50 个固定 A4 页容器；每页末尾有一句「这一页带走」。
"""
from __future__ import annotations
import html, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book2_data_a as A
import book2_data_b as B
import book2_data_c as C
import book3_appendix as D

# 卷首 4 页（封面 / 目录 / 读法 / 完善版说明）+ 正文 50 讲 + 附录 7 篇
PAGES = A.PAGES[:3] + [D.FRONT] + A.PAGES[3:] + B.PAGES + C.PAGES + D.APPENDIX
assert len(PAGES) == 62, f"expected 62 (4 front + 50 chapters + 8 appendices), got {len(PAGES)}"

EXTRA_CSS = r"""
/* ---- 附录 A：一页架构图 ---- */
.dg{ margin:3mm 0; break-inside:avoid; page-break-inside:avoid; }
.dg-row{ display:flex; gap:2mm; align-items:stretch; }
.dg-label{ flex:0 0 27mm; background:var(--clay-l); color:var(--clay);
  font-family:var(--sans); font-size:8.4pt; font-weight:700; letter-spacing:.4px;
  display:inline-flex; align-items:center; justify-content:center; line-height:1;
  padding:2mm 1mm; text-align:center; }
.dg-nodes{ flex:1; display:flex; gap:1.6mm; padding:1.6mm 0; }
.dg-node{ flex:1; background:var(--card2); border:1px solid var(--line);
  border-bottom:2px solid var(--clay); font-size:8.6pt; padding:2.2mm 1.4mm;
  display:inline-flex; align-items:center; justify-content:center; line-height:1;
  text-align:center; }
.dg-arrow{ text-align:center; color:var(--clay); font-size:10pt; line-height:1;
  margin:.4mm 0; }
.report-page.dense .dg-node{ font-size:8.1pt; padding:1.8mm 1.2mm; }
.report-page.dense .dg-label{ font-size:8pt; }
.report-page.tight p{ font-size:9.5pt; line-height:1.62; margin:1.4mm 0; }
.report-page.tight .box{ font-size:9pt; line-height:1.58; padding:2mm 3.2mm 2mm 3.8mm; margin:1.8mm 0; }
.report-page.tight .box .bt{ font-size:7.8pt; margin-bottom:.8mm; }
.report-page.tight .code pre{ font-size:7.7pt; line-height:1.45; padding:2mm 3mm; }
.report-page.tight table.data{ font-size:8.5pt; margin:1.8mm 0; }
.report-page.tight table.data td{ padding:1.1mm 1.6mm 1.1mm 0; line-height:1.4; }
.report-page.tight ol.steps li{ font-size:9.1pt; line-height:1.55; margin:1.3mm 0; }
.report-page.tight h1.ptitle{ font-size:18.6pt; margin-bottom:1.8mm; }
.report-page.tight .lead{ font-size:10.2pt; margin-bottom:2.2mm; padding-bottom:2mm; }
.report-page.tight .take{ margin-top:1.8mm; padding-top:1.8mm; }
.report-page.tight .take .txt{ font-size:9.8pt; }
"""

def esc(s): return html.escape(str(s), quote=False)

def rich(s):
    s = str(s).replace("<strong>", "\x01").replace("</strong>", "\x02")
    s = html.escape(s, quote=False)
    return s.replace("\x01", "<strong>").replace("\x02", "</strong>")

CSS = r"""
@page { size: A4; margin: 0; }
@page cover { size: A4; margin: 0; }
:root{
  --paper:#FAF9F5;        /* 暖象牙纸 */
  --card:#F4F2EA;
  --card2:#F7F6F1;
  --void:#FBF1ED;
  --clay:#B85C38;         /* 赤陶 */
  --clay-l:#F3E4DA;
  --ink:#1E1D1A;
  --soft:#5D5A53;
  --faint:#858179;
  --line:#E2DED3;
  --serif:"Noto Serif CJK SC","Source Han Serif SC",serif;
  --sans:"Noto Sans CJK SC","Noto Sans SC",sans-serif;
  --mono:"JetBrains Mono","Noto Sans Mono CJK SC",monospace;
}
*{ box-sizing:border-box; }
html,body{ margin:0; padding:0; background:var(--paper); }
body{
  font-family:var(--sans); color:var(--ink); font-size:11.1pt; line-height:1.88;
  -webkit-print-color-adjust:exact; print-color-adjust:exact;
}
.report-page{
  page:cover; width:210mm; height:297mm; box-sizing:border-box; position:relative;
  padding:18mm 19mm 16mm 19mm; overflow:hidden; background:var(--paper);
  break-after:page; page-break-after:always; break-inside:avoid; page-break-inside:avoid;
}
.runhead{
  position:absolute; top:8mm; left:19mm; right:19mm;
  display:flex; justify-content:space-between; align-items:baseline;
  border-bottom:1px solid var(--line); padding-bottom:2mm;
  font-size:7.6pt; color:var(--faint); letter-spacing:.6px;
}
.runhead .l{ font-weight:700; color:var(--soft); }
.runhead .r{ color:var(--clay); font-weight:700; letter-spacing:1.2px; }
.runfoot{
  position:absolute; bottom:6.5mm; left:19mm; right:19mm;
  display:flex; justify-content:space-between; align-items:baseline;
  border-top:1px solid var(--line); padding-top:2mm;
  font-size:7.4pt; color:var(--faint);
}
.runfoot .pg{ color:var(--soft); font-variant-numeric:tabular-nums; font-weight:700; }
.body{ position:relative; height:100%; padding-top:10mm; }
.kicker{ font-family:var(--sans); font-size:7.8pt; font-weight:700; letter-spacing:1.6px;
  color:var(--clay); margin:0 0 2.4mm; }
h1.ptitle{
  font-family:var(--serif); font-size:21.6pt; line-height:1.34; font-weight:700;
  margin:0 0 2.6mm; color:var(--ink); letter-spacing:.2px; break-after:avoid;
}
.lead{
  font-family:var(--serif); font-size:11.8pt; line-height:1.7; color:var(--soft);
  margin:0 0 4mm; padding-bottom:3.4mm; border-bottom:1px solid var(--line);
}
p{ margin:2.7mm 0; text-align:justify; font-size:11pt; line-height:1.88; }
strong{ font-weight:700; color:var(--ink); border-bottom:1px solid var(--clay-l); }
h2.sec{ font-family:var(--serif); font-size:12.6pt; font-weight:700; margin:4.4mm 0 1.8mm;
  break-after:avoid; }
/* ---- 三种小框：细线 + 极浅底，不用深色块 ---- */
.box{ padding:3.3mm 4.2mm 3.3mm 4.8mm; margin:3.5mm 0; font-size:10.3pt; line-height:1.78;
  border-left:2px solid; break-inside:avoid; page-break-inside:avoid; }
.box .bt{ display:block; font-family:var(--sans); font-size:8.2pt; font-weight:700;
  letter-spacing:1px; margin-bottom:1.4mm; }
.box.story{ background:var(--card); border-color:var(--clay); }
.box.story .bt{ color:var(--clay); }
.box.plain{ background:var(--card2); border-color:#B9B4A7; }
.box.plain .bt{ color:var(--soft); }
.box.void{ background:var(--void); border-color:var(--clay); }
.box.void .bt{ color:var(--clay); }
.box.key{ background:var(--clay-l); border-color:var(--clay); }
.box.key .bt{ color:var(--clay); }
.box.center{ background:var(--card); border-color:var(--clay); text-align:center;
  font-family:var(--serif); font-size:11.4pt; padding:4mm; }
/* ---- 代码块：浅底细边 ---- */
.code{ background:var(--card2); border:1px solid var(--line); border-left:2px solid var(--clay);
  border-radius:2px; margin:3mm 0; break-inside:avoid; page-break-inside:avoid; overflow:hidden; }
.code .bar{ padding:1.4mm 3.4mm; border-bottom:1px solid var(--line);
  font-family:var(--sans); font-size:7.4pt; color:var(--faint); letter-spacing:.8px;
  display:flex; justify-content:space-between; }
.code .bar .lang{ color:var(--clay); font-weight:700; }
.code pre{ margin:0; padding:3mm 3.4mm; white-space:pre-wrap; word-break:break-word;
  font-family:var(--mono); font-size:8.9pt; line-height:1.68; color:#3A3833; }
/* ---- 表格：无深底 ---- */
table.data{ width:100%; border-collapse:collapse; margin:3.5mm 0; font-size:9.8pt;
  break-inside:avoid; page-break-inside:avoid; }
table.data caption{ caption-side:top; text-align:left; font-size:8pt; color:var(--faint);
  margin-bottom:1.6mm; }
table.data th{ text-align:left; padding:1.6mm 2mm 1.6mm 0; color:var(--clay);
  font-size:8.2pt; font-weight:700; letter-spacing:.6px; border-bottom:1px solid var(--clay); }
table.data td{ padding:2.1mm 2mm 2.1mm 0; border-bottom:1px solid var(--line);
  vertical-align:top; line-height:1.62; }
table.data tr:last-child td{ border-bottom:1px solid var(--line); }
/* ---- 编号步骤 ---- */
ol.steps{ list-style:none; margin:3.4mm 0; padding:0; counter-reset:st; }
ol.steps li{ counter-increment:st; display:flex; gap:3mm; margin:2.6mm 0;
  font-size:10.5pt; line-height:1.78; break-inside:avoid; }
ol.steps li::before{
  content:counter(st); flex:0 0 6.5mm; height:6.5mm; border:1px solid var(--clay);
  color:var(--clay); font-family:var(--sans); font-size:8pt; font-weight:700;
  display:inline-flex; align-items:center; justify-content:center; line-height:1;
  border-radius:50%; margin-top:.6mm;
}
ul.bul{ margin:2.4mm 0; padding-left:6mm; font-size:9.8pt; line-height:1.7; }
ul.bul li{ margin:1.4mm 0; }
/* ---- 每页带走 ---- */
.take{ margin-top:4mm; padding:2.6mm 0 0; border-top:1px solid var(--line);
  display:flex; gap:4mm; align-items:baseline; }
.take .lab{ flex:0 0 auto; font-size:7.8pt; font-weight:700; letter-spacing:1.2px;
  color:var(--clay); }
.take .txt{ font-family:var(--serif); font-size:10.8pt; line-height:1.65; color:var(--ink); }
/* ---- 内容密集页：回退到稍紧的字号，避免溢出 ---- */
.report-page.dense p{ font-size:10.2pt; line-height:1.74; margin:1.9mm 0; }
.report-page.dense .box{ font-size:9.5pt; line-height:1.68; padding:2.4mm 3.6mm 2.4mm 4.2mm; margin:2.4mm 0; }
.report-page.dense .code pre{ font-size:8.2pt; line-height:1.55; }
.report-page.dense table.data{ font-size:9pt; margin:2.4mm 0; }
.report-page.dense table.data td{ padding:1.4mm 2mm 1.4mm 0; line-height:1.48; }
.report-page.dense ol.steps li{ font-size:9.6pt; line-height:1.62; margin:1.7mm 0; }
.report-page.dense h1.ptitle{ font-size:20pt; }
.report-page.dense .lead{ font-size:11pt; margin-bottom:3mm; padding-bottom:2.6mm; }
.report-page.dense .take{ margin-top:2.6mm; }
/* ---- 封面 ---- */
.cover{ padding:26mm 20mm 18mm; }
.cover .rule{ width:52mm; height:2px; background:var(--clay); margin-bottom:12mm; }
.cover .eyebrow{ font-size:8.4pt; font-weight:700; letter-spacing:3px; color:var(--clay); }
.cover h1{ font-family:var(--serif); font-size:34pt; line-height:1.32; font-weight:700;
  margin:8mm 0 5mm; letter-spacing:.3px; }
.cover h1 em{ font-style:normal; color:var(--clay); }
.cover .sub{ font-family:var(--serif); font-size:13pt; color:var(--soft); line-height:1.7;
  margin:0 0 10mm; }
.cover .intro{ font-size:10.4pt; line-height:1.85; color:var(--ink); max-width:158mm;
  border-left:2px solid var(--clay); padding-left:6mm; margin:0 0 12mm; }
.cover .facts{ display:flex; gap:0; border-top:1px solid var(--line);
  border-bottom:1px solid var(--line); }
.cover .fact{ flex:1; padding:4mm 3mm 4mm 0; border-right:1px solid var(--line); }
.cover .fact:last-child{ border-right:none; }
.cover .fact .n{ font-family:var(--serif); font-size:17pt; color:var(--clay); line-height:1.2; }
.cover .fact .l{ font-size:8pt; color:var(--soft); line-height:1.5; margin-top:1.5mm; }
.cover .route{ margin-top:11mm; border-top:1px solid var(--line); padding-top:5mm; }
.cover .route .rh{ font-size:8pt; font-weight:700; letter-spacing:2px; color:var(--clay);
  margin-bottom:3mm; }
.cover .route .rr{ display:flex; gap:2mm; align-items:baseline; padding:1.6mm 0;
  border-bottom:1px solid var(--line); font-size:9.2pt; }
.cover .route .rr .rn{ flex:0 0 12mm; color:var(--clay); font-size:8pt; font-weight:700; }
.cover .route .rr .rt{ flex:1; color:var(--ink); }
.cover .route .rr .rp{ color:var(--faint); font-size:8pt; font-variant-numeric:tabular-nums; }
.cover .foot{ margin-top:9mm; font-size:8pt; color:var(--faint); letter-spacing:.6px;
  border-top:1px solid var(--line); padding-top:3mm; }
/* ---- 目录 ---- */
.toc h1{ font-family:var(--serif); font-size:22pt; font-weight:700; margin:0 0 3mm; }
.toc .intro{ font-family:var(--serif); font-size:10.4pt; color:var(--soft);
  line-height:1.8; margin:0 0 7mm; }
.toc .row{ display:flex; justify-content:space-between; align-items:baseline;
  border-bottom:1px solid var(--line); padding:3.6mm 0; }
.toc .row .n{ font-size:8pt; color:var(--clay); font-weight:700; letter-spacing:1px;
  flex:0 0 14mm; }
.toc .row .t{ font-family:var(--serif); font-size:12.4pt; flex:1; }
.toc .row .p{ font-size:9pt; color:var(--faint); font-variant-numeric:tabular-nums; }
.toc .sub{ font-size:8.8pt; color:var(--soft); line-height:1.7; padding:0 0 2mm 14mm; }
.toc .legend{ margin-top:9mm; border-top:1px solid var(--line); padding-top:5mm; }
.toc .legend .lh{ font-family:var(--serif); font-size:12pt; margin-bottom:3mm; }
.toc .legend .li{ display:flex; gap:3mm; padding:1.8mm 0; border-bottom:1px solid var(--line);
  font-size:9.2pt; line-height:1.6; }
.toc .legend .lk{ flex:0 0 30mm; font-size:8pt; font-weight:700; color:var(--clay);
  letter-spacing:.6px; padding-top:.6mm; }
.toc .legend .lv{ flex:1; color:var(--soft); }
"""


def render_block(b):
    t = b["t"]
    if t in ("p", "note"):  return f'<p>{rich(b["s"])}</p>'
    if t == "h":            return f'<h2 class="sec">{rich(b["s"])}</h2>'
    if t in ("story", "plain", "void", "key"):
        cls = t
        return (f'<div class="box {cls}"><span class="bt">{rich(b["title"])}</span>'
                f'{rich(b["s"])}</div>')
    if t == "box2":
        lab = (f'<span class="bt" style="color:var(--clay);font-size:8pt;'
               f'letter-spacing:1px;">{rich(b["title"])}</span>') if b.get("title") else ""
        return f'<div class="box center">{lab}{rich(b["s"])}</div>'
    if t == "bullets":
        return '<ul class="bul">' + "".join(f'<li>{rich(x)}</li>' for x in b["items"]) + '</ul>'
    if t == "steps":
        return '<ol class="steps">' + "".join(f'<li>{rich(x)}</li>' for x in b["items"]) + '</ol>'
    if t == "code":
        return (f'<div class="code"><div class="bar"><span class="lang">{esc(b.get("lang","说明"))}</span>'
                f'<span>LEDGER / SPEC</span></div><pre>{esc(b["s"])}</pre></div>')
    if t == "table":
        cap = f'<caption>{rich(b["cap"])}</caption>' if b.get("cap") else ""
        th = "".join(f"<th>{rich(x)}</th>" for x in b["head"])
        trs = "".join("<tr>" + "".join(f"<td>{rich(x)}</td>" for x in r) + "</tr>"
                      for r in b["rows"])
        return f'<table class="data">{cap}<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'
    if t == "arch":
        return '<div class="box story"><span class="bt">架构层次</span>' + \
               " · ".join(rich(x) for x in b.get("layers", [])) + '</div>'
    if t == "diagram":
        out = ['<div class="dg">']
        for i, layer in enumerate(b["layers"]):
            if i:
                out.append('<div class="dg-arrow">↓</div>')
            nodes = "".join(f'<span class="dg-node">{rich(x)}</span>'
                            for x in layer["nodes"])
            out.append(f'<div class="dg-row"><span class="dg-label">'
                       f'{rich(layer["h"])}</span>'
                       f'<div class="dg-nodes">{nodes}</div></div>')
        out.append('</div>')
        return "".join(out)
    raise ValueError("unknown block: " + t)


def cover_html():
    return '''<section class="report-page cover">
  <div class="rule"></div>
  <div class="eyebrow">A PLAIN-LANGUAGE BOOK · 通读本</div>
  <h1>一张永远不换的<br/><em>便签</em>，和它记不住的名字</h1>
  <p class="sub">SimplCore 架构全解 · 五十页 · 不要求任何预备知识</p>
  <div class="intro">这本书从「读到一句话时，脑子里留下了什么」讲起，
  一步一步把一台机器造出来：十六支会衰减摆动的音叉、一张固定大小的便签、
  训练与推理两套却必须分毫不差的算法。然后你会亲眼看到，为什么它极省，
  为什么它偏偏取不回一个旧值，以及我们怎样在系统层另开一扇窗，
  做到一个错都不猜。全部有效内容逐项拆开，被自己推翻的结论一律留档标红。</div>
  <div class="facts">
    <div class="fact"><div class="n">50</div><div class="l">页 · 六编<br/>按顺序读即可</div></div>
    <div class="fact"><div class="n">26</div><div class="l">轮独立检验<br/>R16 – R41</div></div>
    <div class="fact"><div class="n">36/36</div><div class="l">主干精确召回<br/>全部为否</div></div>
    <div class="fact"><div class="n">0</div><div class="l">系统通道错答<br/>结构性保证</div></div>
  </div>
  <div class="route">
    <div class="rh">六步，走到哪一步都有人接住你</div>
    <div class="rr"><span class="rn">01</span><span class="rt">从一个问题开始：便签上到底写了什么</span><span class="rp">讲 1–8</span></div>
    <div class="rr"><span class="rn">02</span><span class="rt">把机器一台台造出来：一支音叉到两层流水线</span><span class="rp">讲 9–21</span></div>
    <div class="rr"><span class="rn">03</span><span class="rt">定理只是把前面的话写正式</span><span class="rp">讲 22–33</span></div>
    <div class="rr"><span class="rn">04</span><span class="rt">它能做什么、不能做什么，以及那条绕开的路</span><span class="rp">讲 34–42</span></div>
    <div class="rr"><span class="rn">05</span><span class="rt">我们怎么知道自己没骗自己</span><span class="rp">讲 43–47</span></div>
    <div class="rr"><span class="rn">06</span><span class="rt">还差什么，以及合上书以后的三句话</span><span class="rp">讲 48–50</span></div>
  </div>
  <div class="foot">完善版 · 正文 50 讲 + 附录八篇　·　有效内容与作废留档同等可查　·　零编造数字　·　零凭据残留</div>
</section>'''


TOC = [
    ("从一个问题开始", "讲 1–8", "读一句话、两条路、便签上写什么、缺的不是容量、补一位、堆大没用、诚实契约、第一编小结"),
    ("把机器一台台造出来", "讲 9–21", "一支音叉 → 两拍 → 十六支 → 训练算法 → 推理算法 → 对音 → 因果 → 两层 → 四本账 → 纯度 → 对手 → 删减 → 画像"),
    ("定理只是把前面的话写正式", "讲 22–33", "定理 A 上下、位与深直角、结构紧界、K / J / L / H、折叠深度、时间差、编号体系、比例尺"),
    ("于是它能做什么、不能做什么", "讲 34–42", "能力全景、四项能、两项不能、系统层四个角色、整本路线图"),
    ("我们怎么知道自己没骗自己", "讲 43–47", "五道装置、三处翻车、触发门缺口、二十六轮时间线、为什么印出划痕"),
    ("还差什么，以及合上书以后", "讲 48–50", "八项未测、你自己怎么验、三句话讲给别人听"),
    ("附录 · 速查与工程线", "附录 A–H", "一页架构图、术语速查、自测十题与答案、两个仓库的工程线（上/下）、红线与数字溯源"),
]

def toc_html():
    out = ['<section class="report-page"><div class="runhead"><span class="l">全书目录</span>'
           '<span class="r">CONTENTS / SIX STEPS</span></div>'
           '<div class="body" style="padding-top:11mm"><div class="toc">'
           '<h1>目录</h1>'
           '<p class="intro">六步，五十页。第一步建立直觉，第二步把机器造出来，'
           '第三步才把前面说过的话写成定理，第四步逐项清点能力，'
           '第五步交代我们怎么确认自己没骗自己，第六步说还差什么。'
           '按顺序读，第三步会显得像在重复常识——那正是这本书想要的效果。'
           '书里三种小框：<strong>先讲个场景</strong>只帮你懂、<strong>白话注解</strong>当场解词、'
           '<strong>作废留档</strong>是被推翻的旧结论，绝不许引用；每讲末尾一句「这一页带走」。'
           '右边标的是<strong>正文讲号 1–50</strong>；卷首四页与末尾八篇附录都不占讲号。</p>']
    for i, (name, pg, subs) in enumerate(TOC, 1):
        out.append(f'<div class="row"><span class="n">{i:02d}</span>'
                   f'<span class="t">{esc(name)}</span><span class="p">{pg}</span></div>')
        out.append(f'<div class="sub">{esc(subs)}</div>')
    out.append('</div></div><div class="runfoot"><span>卷首 · 目录</span>'
               '<span class="pg">正文 50 讲 + 附录八篇</span></div></section>')
    return "".join(out)


def page_html(p, n):
    kind = p.get("kind", "page")
    if kind == "cover": return cover_html()
    if kind == "toc":   return toc_html()
    blocks = "".join(render_block(b) for b in p["blocks"])
    take = f'<div class="take"><span class="lab">这一页带走</span>' \
           f'<span class="txt">{rich(p["take"])}</span></div>' if p.get("take") else ""
    if n <= 4:
        foot_l, foot_r = "卷首 · 完善版", "正文 50 讲 + 附录八篇"
    elif n <= 54:
        foot_l, foot_r = "通读本 · 作废留档已标 · 数字均可溯源", f"讲 {n-4} / 50"
    else:
        foot_l = "附录 · 速查与工程线"
        foot_r = f"附录 {chr(ord('A') + n - 55)} / H"
    approx = len(p.get("lead", "")) + len(p.get("take", "")) + \
             sum(len(str(b)) for b in p["blocks"])
    cls = " dense" if approx > 980 else ""
    if n == 4 or (n >= 55 and approx > 1100):
        cls = " dense tight"
    return (f'<section class="report-page{cls}">'
            f'<div class="runhead"><span class="l">{esc(p["part"])}</span>'
            f'<span class="r">{esc(p["kicker"])}</span></div>'
            f'<div class="body">'
            f'<div class="kicker">{esc(p["kicker"])}</div>'
            f'<h1 class="ptitle">{rich(p["title"])}</h1>'
            f'<div class="lead">{rich(p["lead"])}</div>'
            f'{blocks}{take}</div>'
            f'<div class="runfoot"><span>{foot_l}</span>'
            f'<span class="pg">{foot_r}</span></div></section>')


def main():
    parts = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<title>一张永远不换的便签，和它记不住的名字</title>',
             f'<style>{CSS}{EXTRA_CSS}</style></head><body>']
    for i, p in enumerate(PAGES, 1):
        parts.append(page_html(p, i))
    parts.append('</body></html>')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "document3.html")
    open(out, "w", encoding="utf-8").write("\n".join(parts))
    chars = sum(len("".join(str(x) for x in
                [p.get("title",""), p.get("lead",""), p.get("take","")]
                + [str(b) for b in p.get("blocks",[])])) for p in PAGES)
    print("pages:", len(PAGES), "| html:", out, "| bytes:", os.path.getsize(out),
          "| approx chars:", chars)
    print("kinds:", {k: [q.get("kind","page") for q in PAGES].count(k)
                     for k in ("cover","toc","page")})
    return out

if __name__ == "__main__":
    main()
