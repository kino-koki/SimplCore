"""从 results_main_gated_stress.json 绘制第十四轮复测总图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(OUT, "results_main_gated_stress.json"), encoding="utf-8"))
R = d["results"]

for cand in ["WenQuanYi Micro Hei", "Noto Sans CJK SC", "DejaVu Sans"]:
    if any(cand in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

# ---- 左：所有配置的配对 ΔNLL ----
ax = axes[0]
items = []
for cid in [str(i) for i in range(1, 11)]:
    r = R[cid]
    cfg = r["cfg"]
    for cp, blk in r["corpora"].items():
        if cp == "markov_shuffled":
            continue
        p = blk["pairs"]["gated_minus_original_attention"]
        items.append((cid, cp, cfg["name"], p["mean"], p["ci95"]))
labels, ys, los, his, cols = [], [], [], [], []
for cid, cp, name, m, ci in items:
    lab = f"{cid}.{name[:12]}\n  {cp}"
    labels.append(lab)
    ys.append(m); los.append(ci[0]); his.append(ci[1])
    cols.append("#c0392b" if cp == "real" else "#2980b9")
y = np.arange(len(items))
ax.errorbar(ys, y, xerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
            fmt="none", ecolor="#bdc3c7", capsize=0, linewidth=1, zorder=1)
ax.scatter(ys, y, c=cols, s=34, zorder=2)
ax.axvline(0, color="#7f8c8d", linestyle="--", linewidth=1.4)
ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=6.8)
ax.invert_yaxis()
ax.set_xlabel("ΔNLL = gated − 原始 softmax attention（负 = 赢）")
ax.set_title("① 规模 / 超参 / 多分量核：全部显著赢\n（8seeds, L=128, D=64, LR 三档, K=1..4）")
ax.grid(alpha=0.22, axis="x")
ax.text(0.98, 0.02, "红=real 蓝=markov", transform=ax.transAxes,
        ha="right", fontsize=7.5, color="#555")

# ---- 右：shuffled 归零 + 状态系数 ----
ax2 = axes[1]
p1 = R["1"]["corpora"]
groups = ["real\n(8seeds)", "markov\n(8seeds)", "markov_shuffled\n(8seeds)"]
vals = [p1[g.split("\n")[0]]["pairs"]["gated_minus_original_attention"]["mean"]
        for g in groups]
bars = ax2.bar(range(3), vals, color=["#c0392b", "#2980b9", "#7f8c8d"], alpha=0.9)
for b, v in zip(bars, vals):
    ax2.text(b.get_x() + b.get_width() / 2, v + (0.012 if v >= 0 else -0.028),
             f"{v:+.4f}", ha="center", fontsize=8.5)
ax2.axhline(0, color="#34495e", linewidth=1)
ax2.set_xticks(range(3)); ax2.set_xticklabels(groups, fontsize=8)
ax2.set_ylabel("ΔNLL")
ax2.set_ylim(-0.28, 0.06)
ax2.set_title("② 打乱语料后优势归零\n→ 赢的是顺序结构，不是普适门控")
ax2.grid(alpha=0.22, axis="y")
ax2.annotate("只剩 unigram\n优势消失", xy=(2, vals[2]), xytext=(1.35, -0.16),
             fontsize=8, color="#c0392b",
             arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))

fig.suptitle("第十四轮：主干是真赢，但边界被画得更精确（toy 等参配对）", fontsize=11.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(os.path.join(OUT, "main_gated_stress.png"), dpi=160)
print("-> main_gated_stress.png 已写出")
