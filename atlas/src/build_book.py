# -*- coding: utf-8 -*-
"""把 book_data_a/b/c 的 50 页内容渲染成 A4 HTML（固定页容器，避免自动切页）。
设计令牌照搬 特殊代码类/report.html：电光蓝 #2563ff + 荧光绿 #b6f000 + 近黑 #0a0a0a
+ 暖灰白 #f4f5f2 + 深蓝代码块；浅底为主，封面黑底。
"""
from __future__ import annotations
import html, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book_data_a as A
import book_data_b as B
import book_data_c as C

PAGES = A.PAGES + B.PAGES + C.PAGES
assert len(PAGES) == 50, f"expected 50 pages, got {len(PAGES)}"

def esc(s): return html.escape(str(s), quote=False)

def rich(s):
    """允许内容里手写 <strong>…</strong>，其余转义。"""
    s = str(s).replace("<strong>", "\x01").replace("</strong>", "\x02")
    s = html.escape(s, quote=False)
    return s.replace("\x01", "<strong>").replace("\x02", "</strong>")

CSS = r"""
@page { size: A4; margin: 0; }
@page cover { size: A4; margin: 0; }
:root{
  --ink:#0a0a0a; --ink-soft:#4b4b4b; --line:#e2e2e2; --black:#0a0a0a;
  --brand:#2563ff; --lime:#b6f000; --lime-deep:#7da800;
  --bg-soft:#f4f5f2; --bg-lime:#f2fad6; --bg-blue:#e8efff;
  --code-bg:#1e2433; --code-fg:#e6edf3;
  --warn:#b45309; --danger:#d11919; --ok:#3f8c00;
}
*{ box-sizing:border-box; }
html,body{ margin:0; padding:0; }
body{
  font-family:"Noto Sans CJK SC","Noto Sans SC","WenQuanYi Micro Hei","Inter",sans-serif;
  color:var(--ink); font-size:10pt; line-height:1.62;
  -webkit-print-color-adjust:exact; print-color-adjust:exact;
}
.report-page{
  width:210mm; height:297mm; box-sizing:border-box; position:relative;
  padding:17mm 18mm 15mm 18mm; overflow:hidden;
  break-after:page; page-break-after:always; break-inside:avoid; page-break-inside:avoid;
  background:#fff;
}
.runhead{
  position:absolute; top:7mm; left:18mm; right:18mm;
  display:flex; justify-content:space-between; align-items:center;
  border-bottom:1px solid var(--line); padding-bottom:2mm;
  font-size:7.8pt; color:var(--ink-soft); letter-spacing:.4px;
}
.runhead .l{ font-weight:800; color:var(--black); }
.runhead .r{ color:var(--brand); font-weight:700; }
.runfoot{
  position:absolute; bottom:6mm; left:18mm; right:18mm;
  display:flex; justify-content:space-between; align-items:center;
  border-top:1px solid var(--line); padding-top:2mm;
  font-size:7.6pt; color:var(--ink-soft);
}
.runfoot .pg{ font-weight:800; color:var(--black); font-variant-numeric:tabular-nums; }
.body{ position:relative; height:100%; }
.kicker{ font-size:7.8pt; font-weight:800; letter-spacing:2px; color:var(--brand); margin:0 0 1.5mm; }
h1.ptitle{
  font-size:19pt; line-height:1.18; font-weight:900; letter-spacing:-.4px;
  margin:0 0 2mm; padding:0 0 2mm 3.5mm; border-left:7px solid var(--lime);
  color:var(--black); break-after:avoid;
}
.lead{ font-size:9.5pt; color:var(--ink-soft); margin:0 0 3mm; line-height:1.55;
       padding-bottom:2mm; border-bottom:1px dashed var(--line); }
h2.sec{ font-size:11pt; font-weight:800; margin:3.2mm 0 1.4mm; padding-left:3mm;
        border-left:4px solid var(--brand); break-after:avoid; }
p{ margin:1.6mm 0; text-align:justify; font-size:9.8pt; line-height:1.62; }
strong{ color:var(--black); background:linear-gradient(transparent 58%, #b6f00088 58%); padding:0 1px; }
.box{ padding:2.4mm 3.2mm 2.4mm 3.6mm; margin:2.2mm 0; font-size:9.2pt;
      line-height:1.55; border-left:5px solid; break-inside:avoid; page-break-inside:avoid; }
.box .bt{ font-weight:800; display:block; margin-bottom:1mm; font-size:9.4pt; }
.box.note{ background:var(--bg-blue); border-color:var(--brand); }
.box.note .bt{ color:var(--brand); }
.box.warn{ background:var(--bg-lime); border-color:var(--lime-deep); }
.box.warn .bt{ color:var(--lime-deep); }
.box.danger{ background:#fdeaea; border-color:var(--danger); }
.box.danger .bt{ color:var(--danger); }
.box.ok{ background:var(--bg-lime); border-color:var(--ok); }
.box.ok .bt{ color:var(--ok); }
table.data{ width:100%; border-collapse:collapse; margin:2mm 0; font-size:8.5pt;
            break-inside:avoid; page-break-inside:avoid; }
table.data caption{ caption-side:top; text-align:left; font-size:7.9pt;
   color:var(--ink-soft); margin-bottom:1.2mm; font-weight:700; }
table.data th{ background:var(--black); color:var(--lime); padding:1.6mm 2mm;
   text-align:left; font-weight:800; border-bottom:2px solid var(--lime); font-size:8.3pt; }
table.data td{ padding:1.4mm 2mm; border-bottom:1px solid var(--line); vertical-align:top;
   line-height:1.42; }
table.data tr:nth-child(even) td{ background:var(--bg-soft); }
.code{ background:var(--code-bg); color:var(--code-fg); border-radius:5px; margin:2.2mm 0;
   font-family:"JetBrains Mono","Noto Sans CJK SC",monospace; font-size:8.1pt; line-height:1.5;
   break-inside:avoid; page-break-inside:avoid; overflow:hidden; }
.code .bar{ background:#161b27; color:#7d8aa3; padding:1.2mm 3mm; font-size:7.4pt;
   display:flex; justify-content:space-between; border-bottom:1px solid #2a3142; }
.code .bar .lang{ color:#5ad1c4; font-weight:800; letter-spacing:1px; }
.code pre{ margin:0; padding:2.4mm 3.2mm; white-space:pre-wrap; word-break:break-word; }
ul.bul{ margin:1.8mm 0; padding-left:6mm; font-size:9.4pt; line-height:1.55; }
ul.bul li{ margin:1mm 0; }
.arch{ border:2px solid var(--black); padding:2.6mm; margin:2.2mm 0; background:var(--bg-soft);
   break-inside:avoid; page-break-inside:avoid; }
.layer{ background:#fff; border:1.4px solid var(--black); padding:1.6mm 2.4mm; margin:1.4mm 0; }
.layer .lh{ font-weight:800; color:var(--black); font-size:8.8pt; margin-bottom:1.2mm; }
.nodes{ display:flex; gap:1.6mm; flex-wrap:wrap; }
.node{ flex:1; min-width:22mm; text-align:center; background:var(--lime); color:var(--black);
   border:1.4px solid var(--black); padding:1.4mm 1.2mm; font-size:8pt; font-weight:700;
   display:inline-flex; align-items:center; justify-content:center; line-height:1; }
.note-line{ margin-top:2.4mm; padding-top:1.8mm; border-top:1px solid var(--line);
   font-size:8.6pt; color:var(--ink-soft); font-weight:700; }
/* ---- 封面 ---- */
.cover{
  page:cover; width:210mm; height:297mm; box-sizing:border-box; position:relative;
  overflow:hidden; background:var(--black); color:#fff; padding:24mm 18mm 18mm;
  break-after:page; page-break-after:always; break-inside:avoid;
}
.cover .topbar{ height:10px; background:var(--lime); width:60%; }
.cover .kindrow{ margin-top:11mm; display:flex; align-items:center; gap:10px; }
.cover .doc-kind{ background:var(--lime); color:var(--black); font-weight:800;
  letter-spacing:4px; font-size:11pt; padding:4px 12px; display:inline-flex;
  align-items:center; justify-content:center; line-height:1; }
.cover .doc-kind.blue{ background:var(--brand); color:#fff; }
.cover h1{ font-size:37pt; line-height:1.1; margin:9mm 0 4mm; color:#fff; font-weight:900;
  letter-spacing:-1px; }
.cover h1 .hl{ color:var(--lime); }
.cover .subtitle{ font-size:13pt; color:#c9c9c9; margin:0 0 6mm; font-weight:500; }
.cover .module{ display:inline-flex; align-items:center; justify-content:center; line-height:1;
  font-size:9.6pt; color:var(--black); background:var(--lime); font-weight:800;
  letter-spacing:1px; padding:3px 10px; }
.cover .blurb{ margin-top:9mm; font-size:10pt; line-height:1.75; color:#d8d8d8; max-width:165mm; }
.cover .metrics{ display:flex; gap:3mm; margin-top:9mm; }
.cover .metric{ flex:1; border:1.5px solid var(--lime); background:#111; padding:3mm 2mm;
   text-align:center; display:flex; flex-direction:column; align-items:center;
   justify-content:center; line-height:1; }
.cover .metric .num{ font-size:19pt; font-weight:900; color:var(--lime); line-height:1; }
.cover .metric .lab{ font-size:7.8pt; color:#c9c9c9; margin-top:2mm; line-height:1.35; }
.cover .meta-card{ margin-top:auto; border:2px solid var(--lime); background:#111; }
.cover .meta-card table{ width:100%; border-collapse:collapse; font-size:9pt; }
.cover .meta-card td{ padding:2mm 4mm; border-bottom:1px solid #2a2a2a; color:#e8e8e8; }
.cover .meta-card tr:last-child td{ border-bottom:none; }
.cover .meta-card .k{ width:24%; background:#1c1c1c; color:var(--lime); font-weight:800; }
.cover .foot{ margin-top:5mm; font-size:7.8pt; color:#8a8a8a; letter-spacing:1px; }
/* ---- 目录 ---- */
.toc h1{ font-size:18pt; color:#fff; background:var(--black); padding:3mm 4mm;
  border-left:9px solid var(--lime); margin:0 0 5mm; }
.toc .l1{ font-weight:800; color:var(--black); margin-top:4mm; display:flex;
  justify-content:space-between; border-bottom:2px solid var(--black); padding-bottom:1mm;
  font-size:11pt; }
.toc .l1 .n{ color:var(--brand); margin-right:4mm; }
.toc .l2{ padding-left:7mm; color:var(--ink-soft); font-size:9.2pt; margin:1.4mm 0;
  display:flex; justify-content:space-between; }
.toc .pg{ color:var(--ink-soft); font-variant-numeric:tabular-nums; }
.toc .intro{ font-size:9.4pt; color:var(--ink-soft); line-height:1.7; margin:4mm 0; }
"""


def render_block(b):
    t = b["t"]
    if t == "p":   return f'<p>{rich(b["s"])}</p>'
    if t == "h":   return f'<h2 class="sec">{rich(b["s"])}</h2>'
    if t == "note":return f'<div class="note-line">{rich(b["s"])}</div>'
    if t == "box":
        return (f'<div class="box {b["k"]}"><span class="bt">{rich(b["title"])}</span>'
                f'{rich(b["s"])}</div>')
    if t == "bullets":
        return '<ul class="bul">' + "".join(f'<li>{rich(x)}</li>' for x in b["items"]) + '</ul>'
    if t == "code":
        return (f'<div class="code"><div class="bar"><span class="lang">{esc(b.get("lang","TEXT"))}</span>'
                f'<span>SPEC / LEDGER</span></div><pre>{esc(b["s"])}</pre></div>')
    if t == "table":
        cap = f'<caption>{rich(b["cap"])}</caption>' if b.get("cap") else ""
        th = "".join(f"<th>{rich(x)}</th>" for x in b["head"])
        trs = "".join("<tr>" + "".join(f"<td>{rich(x)}</td>" for x in r) + "</tr>"
                      for r in b["rows"])
        return f'<table class="data">{cap}<thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'
    if t == "arch":
        out = ['<div class="arch">']
        for l in b["layers"]:
            nodes = "".join(f'<span class="node">{rich(n)}</span>' for n in l["nodes"])
            out.append(f'<div class="layer"><div class="lh">{rich(l["h"])}</div>'
                       f'<div class="nodes">{nodes}</div></div>')
        out.append('</div>')
        return "".join(out)
    raise ValueError(t)


def cover_html(n):
    return f'''<section class="cover">
  <div class="topbar"></div>
  <div class="kindrow"><span class="doc-kind">ARCHITECTURE</span>
     <span class="doc-kind blue">DEEP DIVE</span></div>
  <h1>把便签、音叉与<span class="hl">快递柜</span><br/>拆成五十页</h1>
  <p class="subtitle">SimplCore 架构全解 · 核心定理 · 能力边界 · 二十六轮证伪账本</p>
  <span class="module">50 PAGES / FULL LOAD / 中文通俗版</span>
  <div class="blurb">一本书讲清三件事：为什么固定状态的谱主干能这么便宜；
  为什么它偏偏做不到精确长程召回；以及系统层那条「宁可弃答、绝不猜错」的
  按需通道是怎么把边界绕开的。全部有效内容逐项拆解，所有被自己推翻的结论
  一律红色留档，一个数字都不编。</div>
  <div class="metrics">
    <div class="metric"><span class="num">26</span><span class="lab">轮独立复现<br/>R16 – R41</span></div>
    <div class="metric"><span class="num">36/36</span><span class="lab">主干精确召回<br/>全部为 False</span></div>
    <div class="metric"><span class="num">0</span><span class="lab">按需通道错答<br/>定理 L 结构性</span></div>
    <div class="metric"><span class="num">16 B</span><span class="lab">冷存 HBM 热指针<br/>与 L、N 无关</span></div>
  </div>
  <div class="meta-card"><table>
    <tr><td class="k">主题</td><td>静态谱卷积 / O(1) 状态 / 输入侧信息界 / 按需检索</td></tr>
    <tr><td class="k">覆盖轮次</td><td>R16 – R41（26 轮独立复现与证伪）</td></tr>
    <tr><td class="k">核心定理</td><td>A · K · J · L · H · 零边界律 · 结构紧界</td></tr>
    <tr><td class="k">证据口径</td><td>CPU-only NumPy fp64 · SHA-256 清单 · 双进程严格隔离</td></tr>
    <tr><td class="k">判定基线</td><td>ALL_AXES_STRICT_DOMINATION = ILL_POSED</td></tr>
    <tr><td class="k">版本</td><td>通俗生动版 · 架构深度拆解 · 第 1 版</td></tr>
  </table></div>
  <div class="foot">有效内容与作废留档同等可查　·　零编造数字　·　零凭据残留</div>
</section>'''


TOC = [
    ("第一编 · 直觉开场", "P4–P9", [
        "读一句话要记住什么 / 点名册与调音台 / O(1) 便签",
        "最关键的一刀：状态太小还是输入缺比特",
        "图书馆、索引卡与快递柜 / 什么算有效内容"]),
    ("第二编 · 架构深度拆解", "P10–P21", [
        "全景四层账本 / make_basis 逐行 / 二阶递推",
        "FFT↔IIR 对偶 / 因果与 Toeplitz",
        "状态账 / 参数账 / 算力账 / 纯度 PURE",
        "SGC-2 forward 逐行 / 对照臂 / 最小充分集"]),
    ("第三编 · 核心定理全解", "P22–P33", [
        "定理 A（上下） / 位–深直角 / 两条结构紧界",
        "定理 K 平移等变 / 定理 J 记忆尺度 / 定理 L 零错答",
        "定理 H 与零边界律 / 深度闭式 / Δt 严格分离",
        "命名空间 / 所有界的必要不充分边界"]),
    ("第四编 · 能力地图与按需通道", "P34–P41", [
        "能力全景 / 四组件架构 / 冷存 WR 引导",
        "触发门 / 弃答契约 / R35 缺口被界定",
        "三项消融 / L 解耦"]),
    ("第五编 · 证伪账本", "P42–P47", [
        "26 轮时间线 / ILL_POSED / 长度外推翻车",
        "中间九轮 / 质量轴收窄链 / 七次假胜与三次撤回"]),
    ("第六编 · 边界、复现与继续", "P48–P50", [
        "NOT MEASURED 八项 / 怎么复现 / 下一步与最后一句"]),
]

def toc_html():
    out = ['<section class="report-page"><div class="runhead"><span class="l">全书目录</span>'
           '<span class="r">CONTENTS / 50 PAGES</span></div><div class="body" style="padding-top:9mm">'
           '<div class="toc"><h1>目录　CONTENTS</h1>'
           '<p class="intro">六编五十页。第二编拆机器，第三编拆定理，第四编拆能力，'
           '第五编拆被自己推翻的结论。建议按顺序读；若只想看架构，直接翻到 P10；'
           '只想看「到底哪些没做到」，翻到 P31 与 P48。</p>']
    for i, (name, pg, subs) in enumerate(TOC, 1):
        out.append(f'<div class="l1"><span><span class="n">{i:02d}</span>{esc(name)}</span>'
                   f'<span class="pg">{pg}</span></div>')
        for s in subs:
            out.append(f'<div class="l2"><span>{esc(s)}</span><span class="pg">　</span></div>')
    out.append('</div></div><div class="runfoot"><span>把便签、音叉与快递柜拆成五十页</span>'
               '<span class="pg">第 2 / 50 页</span></div></section>')
    return "".join(out)


def page_html(p, n):
    kind = p.get("kind", "page")
    if kind == "cover": return cover_html(n)
    if kind == "toc":   return toc_html()
    blocks = "".join(render_block(b) for b in p["blocks"])
    return (f'<section class="report-page">'
            f'<div class="runhead"><span class="l">{esc(p["part"])}</span>'
            f'<span class="r">{esc(p["kicker"])}</span></div>'
            f'<div class="body" style="padding-top:9mm">'
            f'<div class="kicker">{esc(p["kicker"])}</div>'
            f'<h1 class="ptitle">{rich(p["title"])}</h1>'
            f'<div class="lead">{rich(p["lead"])}</div>'
            f'{blocks}</div>'
            f'<div class="runfoot"><span>有效内容 · 作废留档已标 · 零编造数字</span>'
            f'<span class="pg">第 {n} / 50 页</span></div></section>')


def main():
    parts = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<title>把便签、音叉与快递柜拆成五十页</title>',
             f'<style>{CSS}</style></head><body>']
    for i, p in enumerate(PAGES, 1):
        parts.append(page_html(p, i))
    parts.append('</body></html>')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "document.html")
    open(out, "w", encoding="utf-8").write("\n".join(parts))
    # 统计
    chars = sum(len("".join(str(x) for x in [p.get("title",""), p.get("lead","")]
                 + [str(b) for b in p.get("blocks",[])])) for p in PAGES)
    print("pages:", len(PAGES), "| html:", out, "| bytes:", os.path.getsize(out),
          "| content chars(approx):", chars)
    kinds = [p.get("kind", "page") for p in PAGES]
    print("special:", {k: kinds.count(k) for k in set(kinds)})
    return out

if __name__ == "__main__":
    main()
