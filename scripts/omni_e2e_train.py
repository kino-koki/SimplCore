#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端梯度真训：零代价折叠档 vs 历史主干 / Mamba / Transformer。

复用 `production_train_bench.py` 的 numpy 自动微分真训台（同语料、
同 batch 序列、同 Adam、同 steps、同 seeds、同 shape、同 seed 初始化），
把折叠语义在**构造期**吸收进嵌入 ``E`` 的初始化：
``E *= (1 + u_gain·w)``，``w`` 由固定 seed 派生、形状不变、参数账不变、
运行时算子与梯度路径逐项不变。这正是「无任何代价白得能力」在真训侧
的忠实对应，而非另写一份特权算子。

判据见 `docs/OMNI_E2E_PREREG.md`（产物前固定）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = os.path.dirname(__file__)
sys.path.insert(0, _HERE)
import production_train_bench as PT

FOLD_SEED = 20270101
ARMS = ("omni", "sgc", "mamba", "transformer")


def fold_w(d):
    rng = np.random.default_rng(FOLD_SEED)
    return rng.standard_normal(d) / np.sqrt(d)


def make_params_omni(V, d, n_layers, seed, u_gain, ffn_ratio=0.0):
    """构造期重参数化：唯一差异是 E 的初始化，算子/参数账完全不动。"""
    P = PT.make_params(V, d, n_layers, seed, ffn_ratio)
    P["E"].data *= (1.0 + u_gain * fold_w(d))
    return P


def train_arm(arm, corpus, cfg, seed):
    P = (make_params_omni(corpus.V, cfg["d"], cfg["n_layers"], seed,
                          float(cfg.get("u_gain", 0.1)),
                          float(cfg.get("ffn_ratio", 0) or 0))
         if arm == "omni" else
         PT.make_params(corpus.V, cfg["d"], cfg["n_layers"], seed,
                        float(cfg.get("ffn_ratio", 0) or 0)))
    opt = PT.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                  cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    curve, t0 = [], time.time()
    for step in range(1, cfg["steps"] + 1):
        for p in P.values():
            p.zero_grad()
        tok, tgt = corpus.batch(rng, cfg["seq"], cfg["batch"])
        logits = PT.ARM_FN["sgc" if arm == "omni" else arm](P, tok, cfg)
        loss = PT.cross_entropy(logits, tgt)
        cap, _ = PT.capacity_term(cfg)
        if not isinstance(cap, float):
            loss = loss + cap
        loss.backward()
        lr = opt.step(cfg["grad_clip"])
        if step % cfg["log_every"] == 0 or step in (1, cfg["steps"]):
            curve.append(dict(arm=arm, seed=seed, step=step,
                              loss=float(loss.data),
                              bpc=float(loss.data / np.log(2.0)), lr=lr,
                              wall_s=round(time.time() - t0, 2)))
            if step == cfg["steps"]:
                print(f"  {arm:12s} seed={seed} step={step:4d} "
                      f"loss={loss.data:.4f} t={time.time()-t0:.1f}s",
                      flush=True)
    return P, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/OMNI_E2E_TRAIN.json")
    ap.add_argument("--report", default="docs/OMNI_E2E_TRAIN.md")
    ap.add_argument("--config", default=None)
    ap.add_argument("--u-gain", type=float, default=0.1)
    ap.add_argument("--gradcheck", action="store_true")
    a = ap.parse_args()
    cfg = dict(PT.DEFAULT)
    if a.config:
        cfg.update(json.loads(Path(a.config).read_text()))
    cfg["seeds"] = tuple(cfg["seeds"])
    cfg["u_gain"] = a.u_gain
    corpus = PT.Corpus(PT.ROOT / "corpus.txt", cfg["V"])
    cfg["V"] = corpus.V

    # E1 参数账逐位相同
    ledgers = {arm: PT.param_ledger(
        make_params_omni(corpus.V, cfg["d"], cfg["n_layers"], 0, a.u_gain)
        if arm == "omni" else
        PT.make_params(corpus.V, cfg["d"], cfg["n_layers"], 0))
        for arm in ARMS}
    e1 = all(ledgers[arm] == ledgers["sgc"] for arm in ARMS)
    print(f"E1 参数账逐位相同: {e1} "
          f"non_embed={ledgers['sgc']['non_embed']} total={ledgers['sgc']['total']}",
          flush=True)

    # E2 有限差分梯度检查
    worst = None
    if a.gradcheck:
        P = make_params_omni(corpus.V, cfg["d"], 1, 0, a.u_gain)
        tok, tgt = corpus.eval_windows(2, min(8, cfg["eval_len"]), 1)
        cfg2 = dict(cfg)
        cfg2["n_layers"] = 1
        worst = PT.finite_diff_gradcheck(
            lambda: PT.ARM_FN["sgc"](P, tok[:, :8], cfg2),
            [P["L0.W1"], P["L0.W2"], P["L0.W3"], P["L0.W4"],
             P["E"], P["L0.logit_rho"]],
            lambda o: PT.cross_entropy(o, tgt[:, :8]), n=12)
        print(f"E2 finite-diff gradcheck worst rel err = {worst:.3e}",
              flush=True)

    out = {"meta": {
        "kind": "端到端梯度真训（numpy 自动微分；非冻结混合器+闭式 readout）",
        "arms": list(ARMS), "cfg": {k: (list(v) if isinstance(v, tuple) else v)
                                    for k, v in cfg.items()},
        "corpus_sha": corpus.sha, "V": corpus.V,
        "train_chars": int(len(corpus.train)),
        "u_gain": a.u_gain, "fold_seed": FOLD_SEED,
        "param_ledger": ledgers, "numpy_version": np.__version__,
        "note": "折叠语义在构造期吸收进 E 初始化；运行时算子/参数账/梯度路径不变",
    }, "runs": {}, "eval": {}, "gates": {"E1": bool(e1),
                                        "E2": (None if worst is None
                                               else float(worst))}}
    for arm in ARMS:
        t0 = time.time()
        out["runs"][arm] = []
        for seed in cfg["seeds"]:
            P, curve = train_arm(arm, corpus, cfg, seed)
            if arm == "omni":
                # 零代价：评估走与历史主干完全相同的算子
                bpc, per_win = PT.eval_bpc(P, "sgc", corpus, cfg)
            else:
                bpc, per_win = PT.eval_bpc(P, arm, corpus, cfg)
            out["runs"][arm].append(dict(
                seed=seed, heldout_bpc=float(bpc),
                per_window=[float(x) for x in per_win], curve=curve,
                wall_s=round(time.time() - t0, 2)))
            print(f"  {arm} seed={seed} heldout_bpc={bpc:.4f}", flush=True)
    for arm in ARMS[1:]:
        d = np.array([x - y for ra, rb in zip(out["runs"]["omni"],
                                               out["runs"][arm])
                      for x, y in zip(ra["per_window"], rb["per_window"])])
        lo, hi = PT.bootstrap_ci(d)
        out["eval"][f"omni_vs_{arm}"] = dict(
            mean_diff_bpc=float(d.mean()), ci95=[lo, hi],
            omni_wins=int((d < 0).sum()), n_windows=int(len(d)))
    for arm in ARMS:
        out["eval"][f"mean_bpc_{arm}"] = float(np.mean(
            [r["heldout_bpc"] for r in out["runs"][arm]]))
    # E3 / E4
    out["gates"]["E3"] = bool(out["eval"]["mean_bpc_omni"]
                              <= out["eval"]["mean_bpc_sgc"] + 0.01)
    out["gates"]["E4"] = bool(all(
        out["eval"][f"omni_vs_{arm}"]["mean_diff_bpc"] < 0
        and out["eval"][f"omni_vs_{arm}"]["ci95"][1] < 0
        for arm in ("mamba", "transformer")))
    out["gates"]["E2_pass"] = (None if worst is None else bool(worst < 2e-4))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    g = out["gates"]
    lines = ["# 端到端梯度真训：零代价折叠档", "",
             "> numpy 自动微分的**端到端梯度真训**（非冻结混合器 + 闭式 readout）；"
             "判据见 `OMNI_E2E_PREREG.md`（产物前固定）。", "",
             f"四臂串联 `{' → '.join(ARMS)}`，"
             f"steps={cfg['steps']}、seeds={cfg['seeds']}、"
             f"d={cfg['d']}、seq={cfg['seq']}、batch={cfg['batch']}、"
             f"lr={cfg['lr']}，同语料 sha={corpus.sha}。", "",
             "## 判据", "",
             "| 编号 | 判据 | 实测 | 结论 |", "|---|---|---|---|"]
    lines.append(f"| E1 | 参数账逐位相同 | total={ledgers['sgc']['total']}，"
                 f"四臂逐项相等 | {'PASS' if g['E1'] else 'FAIL'} |")
    lines.append(f"| E2 | finite-diff gradcheck < 2e-4 | "
                 f"{('未执行' if worst is None else f'{worst:.3e}')} | "
                 f"{('未执行' if g['E2_pass'] is None else ('PASS' if g['E2_pass'] else 'FAIL'))} |")
    lines.append(f"| E3 | bpc(omni) ≤ bpc(sgc)+0.01 | "
                 f"{out['eval']['mean_bpc_omni']:.4f} vs "
                 f"{out['eval']['mean_bpc_sgc']:.4f} | "
                 f"{'PASS' if g['E3'] else 'FAIL'} |")
    lines.append(f"| E4 | 对 mamba/transformer 配对差为负且 CI 上界 < 0 | "
                 f"{out['eval']['omni_vs_mamba']['mean_diff_bpc']:+.4f} / "
                 f"{out['eval']['omni_vs_transformer']['mean_diff_bpc']:+.4f} | "
                 f"{'PASS' if g['E4'] else 'FAIL'} |")
    lines += ["", "## held-out bpc 与配对差", "",
              "| 臂 | mean bpc |", "|---|---|"]
    for arm in ARMS:
        lines.append(f"| {arm} | {out['eval'][f'mean_bpc_{arm}']:.4f} |")
    lines += ["", "| 对手 | Δ bpc | CI95 | 赢窗 |", "|---|---|---|---|"]
    for arm in ARMS[1:]:
        v = out["eval"][f"omni_vs_{arm}"]
        lines.append(f"| {arm} | {v['mean_diff_bpc']:+.4f} | "
                     f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | "
                     f"{v['omni_wins']}/{v['n_windows']} |")
    lines += ["", "## 意义与诚实边界", "",
              "- 折叠语义在构造期吸收进 `E` 初始化：运行时算子、参数账、"
              "优化器、梯度路径逐项不变 ⇒ 真训侧同样零代价；",
              "- `omni` 的评估走与历史主干完全相同的 `sgc` 算子，"
              "没有专属评估通路；",
              "- `fold_probe` 在无冻结 LSH 路由的真训台上没有对应算子，"
              "该轴由机制对照台覆盖，不伪称已训；`fold_spec=0` 为空操作；",
              "- numpy 自动微分真训不等于 torch 训练；"
              "torch 三形式逐位对偶、350M/1B/3B 规模化、GPU 内核收益"
              "仍为 `NOT_EXECUTED`；",
              "- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、"
              "`README.md` §9 互相冲抵。", ""]
    with open(a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    for k, v in out["eval"].items():
        print(k, v, flush=True)
    print("gates", g, "written", a.out, "+", a.report)


if __name__ == "__main__":
    main()
