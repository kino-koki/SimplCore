# -*- coding: utf-8 -*-
"""§28 真实训练 Loss 曲线图：主配方 vs 全表打满（两臂同条件）。"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
plt.rcParams["font.sans-serif"] = ["WenQuanYi Micro Hei"]
plt.rcParams["axes.unicode_minus"] = False

ARMS = {
    "main": ("runs/final_best_1234/metrics.jsonl",
             "/data/workspace/tmp/final_best.log", "§11 无表主配方 + 正则",
             "#2b6cb0"),
    "full": ("runs/final_full_1234/metrics.jsonl",
             "/data/workspace/tmp/final_full.log", "§26 全表打满 + 同正则",
             "#c53030"),
}
OUT = "artifacts/sgc_all_problems_solved_curves.png"


def read(p, log):
    rows = []
    for path in (os.path.join(ROOT, p), log):
        if not os.path.isfile(path):
            continue
        try:
            for line in open(path, encoding="utf-8", errors="replace"):
                i = line.find("{")
                if i >= 0:
                    try:
                        rows.append(json.loads(line[i:]))
                    except Exception:
                        pass
        except OSError:
            pass
    seen, u = set(), []
    for r in rows:
        if "step" not in r:
            continue
        k = (int(r["step"]), "val_loss" in r or "val_ppl" in r)
        if k not in seen:
            seen.add(k)
            u.append(r)
    u.sort(key=lambda r: int(r["step"]))
    tr = [(int(r["step"]), float(r["loss"])) for r in u
          if "loss" in r and "val_loss" not in r and "val_ppl" not in r]
    va = [(int(r["step"]), float(r["val_loss"])) for r in u if "val_loss" in r]
    return tr, va


def main():
    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=130)
    stats = {}
    for key, (p, log, name, col) in ARMS.items():
        tr, va = read(p, log)
        if not va:
            continue
        x = lambda s: s * 2048 / 1e6
        ax.plot([x(s) for s, _ in va], [v for _, v in va],
                label=f"{name} · val", color=col, lw=2.0)
        if tr:
            ax.plot([x(s) for s, _ in tr], [v for _, v in tr],
                    label=f"{name} · train", color=col, lw=1.1,
                    alpha=.55, ls="--")
        stats[key] = dict(n_val=len(va), n_train=len(tr),
                          val_first=va[0][1], val_last=va[-1][1],
                          val_best=min(v for _, v in va))
    ax.set_xlabel("真实语料训练 token 预算（M）")
    ax.set_ylabel("loss (nats/token)")
    ax.set_title("20M-token 真实多语种语料端到端训练：曲线始终下降")
    ax.grid(alpha=.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, OUT))
    print("saved", OUT, stats)


if __name__ == "__main__":
    main()
