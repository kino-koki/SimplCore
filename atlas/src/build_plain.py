# -*- coding: utf-8 -*-
"""纯文本 · 省墨版
- 沿用完善版的几乎全部内容（正文 50 讲 + 八篇附录），重组成 20 节
- 纯黑 #000 / 纯白 #FFF，零底色、零边框、零彩色、零图片、零装饰线
- A4 两栏、9pt 级字号，尽量少墨、少纸
- 「作废留档」不再靠暖红色区分，改用纯文字标签〔作废·不得引用〕
"""
from __future__ import annotations
import html, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import book2_data_a as A
import book2_data_b as B
import book2_data_c as C
import book3_appendix as D

# 0 cover / 1 toc / 2 读法 / 3 完善版说明 / 4..53 讲1..50 / 54..61 附录A..H
SRC = A.PAGES[:3] + [D.FRONT] + A.PAGES[3:] + B.PAGES + C.PAGES + D.APPENDIX
assert len(SRC) == 62, len(SRC)

def ch(n): return 3 + n              # 讲 n
def ap(x): return 54 + ord(x) - ord("A")   # 附录 X

def rng(a, b): return list(range(a, b + 1))

# 按字符量均衡切成 20 段；顺序完全沿用原书，只是切点重排
SECTIONS = [
 ("读法与起点：读一句话时留下了什么",
  "不假设任何预备知识；术语当场解释，没测的写没测，作废的写作废。二十节按顺序读即可。",
  rng(2, 4)),
 ("两条路、余音、以及最关键的那一刀",
  "一条路把书摊开，一条路只带一张便签；便签上写的是余音，不是名字。",
  rng(5, 7)),
 ("补一位，以及先把规矩立好",
  "补够位就能精确；判据先定、先比瞎猜、不许偷看、便宜记账。",
  rng(8, 10)),
 ("第一编小结，与一支会忘事的音叉",
  "所有优点和缺点是同一张纸的两面；从「上一刻乘 ρ 再加这一下」开始造机器。",
  rng(11, 13)),
 ("十六支字典，与来一个字算一个",
  "短中长按对数铺开，字典零可学参数；推理只带两拍，不存历史。",
  rng(14, 16)),
 ("对音、因果、两层流水线",
  "两条路径必须逐位一致；改后一个字而前面全不变，才算真的没抄答案。",
  rng(17, 19)),
 ("四本账、纯度守卫、把对手喂饱",
  "参数、状态、乘加、纯度四联同时记；赢之前先确认对手没被绑住一只手。",
  rng(20, 22)),
 ("一路删到不能再删，与定理 A 上",
  "演化方向是删；同一串输入对应多个答案时，确定性机器必错其一。",
  rng(23, 25)),
 ("定理 A 下、位与深、两条紧界",
  "一位都不多要；位不够时堆层全白费，位给够后二阶与恰好 H 层同时达到。",
  rng(26, 28)),
 ("定理 K、J、L：尺度、信号、零错答",
  "尺度敏感性是参数化问题；长衰减只买到「还响着」；零错答是设计出来的。",
  rng(29, 31)),
 ("另一本账、折叠深度、时间差",
  "闭合面不改变边界；六十四趟可折成一张表；时间差进门不进系数。",
  rng(32, 34)),
 ("编号体系、比例尺、能力全景",
  "四条核心结果、零个「定理 B」；每张定理带比例尺；结构与学习两栏分开看。",
  rng(35, 37)),
 ("真有的四项能力",
  "不换便签、两套算法分毫不差、看见真实时间差、补位后立刻精确。",
  rng(38, 41)),
 ("两项不能，与系统层那扇窗",
  "主干取不回旧值；「全面胜过」是没出好的题；于是四个角色各干各的。",
  rng(42, 44)),
 ("路线图、五道装置、三处翻车、触发门",
  "基线、对手、指标各翻一次车；「学得会」依赖输入分布可分与否。",
  rng(45, 48)),
 ("二十六轮、划痕、八项未测",
  "构造 / 删减 / 作废三种动作交替；划痕不是污点，是证据链。",
  rng(49, 51)),
 ("自己验一遍、三句话、一页架构图",
  "预注册 + 冻结结果 + 哈希清单 + 另一工作目录的双进程；把五十讲折成一张纸。",
  rng(52, 54)),
 ("术语速查、自测十题与答案",
  "二十个词每个一句白话；答不出的那题，精确指出哪一节还该重读。",
  rng(55, 57)),
 ("工程线之一：SimplCore 与 TS2SC 上半",
  "实验阶段警告、实测定位、三层旁路；权重逐位搬、主干不回写、开关可证。",
  rng(58, 59)),
 ("工程线之二：下半、红线与数字溯源",
  "SMM 显式门禁、10M 只是配置加分支侧实跑、身份层整层退役；每句都带边界。",
  rng(60, 61)),
]
assert len(SECTIONS) == 20

# ---------------------------------------------------------------- 文本化
# 源稿里有几处描述彩色版式的话；本版无颜色，改成文字标签口径
ADAPT = [
 ("书里有三种小框。", "书里有三种文字标注。"),
 ("颜色偏暖红，里面写的数字", "用〔作废〕文字标签标出，里面写的数字"),
 ("不是删掉，是保留并标红。书里所有浅暖红框里的内容",
  "不是删掉，是保留并加一行文字标签。书里所有〔作废〕标注的内容"),
 ("红框在全书出现七十多次", "〔作废〕标注在全书出现七十多次"),
 ("标一行暖红『此层作废』", "标一行『此层作废』"),
 ("浅暖红框里的内容", "〔作废〕标注里的内容"),
 ("红框就是复查栏", "〔作废〕标签就是复查栏"),
 ("换个颜色", "换个标记"),
]

def adapt(s):
    for a, b in ADAPT:
        s = s.replace(a, b)
    return s

def rich(s):
    s = adapt(str(s)).replace("<strong>", "\x01").replace("</strong>", "\x02")
    s = html.escape(s, quote=False)
    return s.replace("\x01", "<b>").replace("\x02", "</b>")

def plain_len(h):
    return len(re.sub(r"<[^>]+>", "", h).replace("&nbsp;", " "))

# 保留优先级：数字小的更该留。p/void 最硬，story/box2 最先让位。
PRIO = {"p": 0, "void": 1, "code": 2, "table": 3, "steps": 4,
        "bullets": 4, "diagram": 5, "h": 6, "plain": 7, "story": 8,
        "key": 9, "box2": 9, "note": 0}

TAG = {"story": "〔场景〕", "plain": "〔白话〕", "void": "〔作废·不得引用〕",
       "key": "〔要点〕", "box2": "〔要点〕"}

def block_html(b):
    t = b["t"]
    if t in ("p", "note"):
        return f'<p>{rich(b["s"])}</p>'
    if t == "h":
        return f'<p class="sub">{rich(b["s"])}</p>'
    if t in TAG:
        title = b.get("title", "")
        lab = TAG[t] + ((" " + rich(title)) if title else "")
        return f'<p class="note"><span class="tag">{lab}</span>{rich(b["s"])}</p>'
    if t == "code":
        return f'<pre class="code">{html.escape(str(b["s"]), quote=False)}</pre>'
    if t == "table":
        cap = b.get("cap", "")
        rows = [b["head"]] + b["rows"]
        out = [f'<p class="cap">{rich(cap)}</p>'] if cap else []
        for i, r in enumerate(rows):
            cls = "row head" if i == 0 else "row"
            out.append(f'<p class="{cls}">' +
                       " ｜ ".join(rich(x) for x in r) + "</p>")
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


def collect(idxs, budget):
    """把若干源页的 blocks 线性化，按预算裁剪，返回 (items, take)。"""
    items = []   # (prio, order, html, len)
    order = 0
    for idx in idxs:
        p = SRC[idx]
        for b in p.get("blocks", []):
            h = block_html(b)
            items.append([PRIO.get(b["t"], 5), order, h, plain_len(h)])
            order += 1
    # 该段所有「这一页带走」压成一行，金句一句不丢
    takes = [SRC[i]["take"] for i in idxs if SRC[i].get("take")]
    take = " ／ ".join(dict.fromkeys(takes))
    # 超出预算：从优先级最低、且位置靠后的块开始删
    total = sum(x[3] for x in items)
    if total > budget:
        cand = sorted(range(len(items)),
                      key=lambda i: (-items[i][0], -items[i][1]))
        for i in cand:
            if total <= budget: break
            total -= items[i][3]
            items[i] = None
        items = [x for x in items if x]
    return items, take


BUDGET = 3050

def split_cols(items):
    total = sum(x[3] for x in items)
    left, right, acc = [], [], 0
    for x in items:
        if acc < total / 2:
            left.append(x[2]); acc += x[3]
        else:
            right.append(x[2])
    return "".join(left), "".join(right)

CSS = r"""
@page { size: A4; margin: 0; }
*{ box-sizing:border-box; }
html,body{ margin:0; padding:0; color:#000; }
body{ font-family:"Noto Sans CJK SC","Noto Sans SC",sans-serif; }
.page{ width:210mm; height:297mm; padding:13mm 14mm 11mm; position:relative;
  overflow:hidden; color:#000; break-after:page;
  page-break-after:always; break-inside:avoid; page-break-inside:avoid; }
.hd{ display:flex; justify-content:space-between; align-items:baseline;
  font-size:7.8pt; margin-bottom:2.4mm; }
.hd .n{ letter-spacing:1.2px; }
h1{ font-size:13.2pt; font-weight:600; line-height:1.35; margin:0 0 1.4mm;
  letter-spacing:.2px; }
.lead{ font-size:9.1pt; line-height:1.5; margin:0 0 3mm; }
.cols{ display:flex; gap:6.5mm; align-items:flex-start; }
.col{ flex:1; min-width:0; }
p{ font-size:9pt; line-height:1.52; margin:0 0 1.55mm; text-align:justify;
  orphans:2; widows:2; }
b{ font-weight:600; }
.sub{ font-weight:600; margin-top:1.6mm; }
.note{ font-size:8.8pt; line-height:1.5; }
.tag{ font-weight:600; }
pre.code{ font-family:"Noto Sans Mono CJK SC",monospace; font-size:7.8pt;
  line-height:1.42; margin:0 0 1.7mm; white-space:pre-wrap; word-break:break-word;
  padding-left:2.4mm; }
.row{ font-size:8.5pt; line-height:1.42; margin:0 0 .5mm; }
.row.head{ font-weight:600; margin-bottom:.9mm; }
.cap{ font-size:8.2pt; line-height:1.4; margin:0 0 .9mm; }
.step{ font-size:8.9pt; line-height:1.48; margin:0 0 1mm; }
.take{ font-size:8.7pt; line-height:1.46; margin-top:2mm; }
.foot{ position:absolute; bottom:6mm; left:14mm; right:14mm;
  display:flex; justify-content:space-between; font-size:7.4pt; }
/* 内容偏多的节：稍紧一点，仍不添加任何装饰 */
.page.tight p{ font-size:8.5pt; line-height:1.44; margin-bottom:1.2mm; }
.page.tight pre.code{ font-size:7.3pt; line-height:1.34; }
.page.tight .row{ font-size:8pt; }
.page.tight h1{ font-size:12.4pt; }
.page.tight .lead{ font-size:8.7pt; margin-bottom:2.2mm; }
"""

def page_html(i, title, lead, idxs):
    items, take = collect(idxs, BUDGET)
    l, r = split_cols(items)
    total = sum(x[3] for x in items)
    tight = " tight" if (total > 2150 or i == 15) else ""
    take_html = f'<p class="take"><b>要点：</b>{rich(take)}</p>' if take else ""
    return (f'<section class="page{tight}">'
            f'<div class="hd"><span class="n">{i:02d} / 20</span>'
            f'<span>一张永远不换的便签，和它记不住的名字</span></div>'
            f'<h1>{i:02d}　{html.escape(title)}</h1>'
            f'<p class="lead">{html.escape(lead)}</p>'
            f'<div class="cols"><div class="col">{l}</div>'
            f'<div class="col">{r}{take_html}</div></div>'
            f'<div class="foot"><span>纯文本省墨版</span>'
            f'<span>{i} / 20</span></div></section>')

def main():
    parts = ['<!DOCTYPE html><html lang="zh-CN"><head><meta charset="utf-8">',
             '<title>SimplCore 通读本 · 纯文本省墨版</title>',
             f'<style>{CSS}</style></head><body>']
    stats = []
    for i, (title, lead, idxs) in enumerate(SECTIONS, 1):
        parts.append(page_html(i, title, lead, idxs))
        items, _ = collect(idxs, BUDGET)
        stats.append((i, sum(x[3] for x in items), title))
    parts.append('</body></html>')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "document_plain.html")
    open(out, "w", encoding="utf-8").write("\n".join(parts))
    print("sections:", len(SECTIONS), "| html:", out, "| bytes:", os.path.getsize(out))
    for i, n, t in stats:
        print(f"  {i:02d}  {n:>5} chars  {t}")
    return out

if __name__ == "__main__":
    main()
