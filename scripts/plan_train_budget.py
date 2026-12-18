#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""预训练算力预算可复算器（纯 stdlib + PyYAML，无 torch / 无 GPU 依赖）。

公式与仓库同源：
* 参数账复刻 ``simplcore/core/model/config.py::analytic_params``（sgc-h 分支），
  与 ``docs/TRAINING.md`` 登记的 825.7M / 760.1M 核对；
* 每 token 训练 FLOPs 复刻 ``simplcore/core/eval/scaling.py`` 的
  ``train_flops_per_token`` = ``6·N_non_embed + 3·layers·long_range``，
  ``long_range`` = ``2·D·M + 10·D·log2(2L) + 6·D + 22·D``；
* 「不欠训」按 Chinchilla 算力最优下限 ``20 × N_total`` tokens 判定。

用法：
    python3 scripts/plan_train_budget.py                      # 1B / 15h / 1×BW1000
    python3 scripts/plan_train_budget.py --cards 8 --hours 15
    python3 scripts/plan_train_budget.py --config configs/pretrain/general-350m.yaml \
        --hours 20 --out /tmp/b350.json --md /tmp/b350.md
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def params_from_config(c: dict) -> dict:
    """复刻 analytic_params 的 sgc-h 分支（当前三份 pretrain 配方口径）。"""
    d = int(c["dim"]); L = int(c["num_layers"]); V = int(c["vocab_size"])
    M = int(c["num_bases"]); K = int(c["local_kernel"])
    h = int(c.get("ffn_hidden") or int(c["ffn_ratio"] * d))
    content_gate = bool(c.get("content_gate", True))
    out_gate = bool(c.get("out_gate", False))
    gate_ab = bool(c.get("gate_ab", False))
    per = 2 * d * d
    if content_gate: per += d * d
    if out_gate: per += d * d
    if gate_ab: per += 2 * d * d + 2 * d
    per += M * d + M * 2 + d          # coef / rho / theta / instantaneous feed
    per += d * K + 1                  # depthwise local conv + out_scale
    if c.get("mixer", "sgc") == "sgc-h":
        cd, td = int(c["sgc_h_code_dim"]), int(c["sgc_h_tag_dim"])
        per += d * cd + cd * td + cd * d + 4
    per += 3 * d * h + 2 * d         # SwiGLU + two norms
    total = V * d + L * per + d      # tied head + ln_f
    return dict(total=int(total), non_embed=int(total - V * d),
                embed=int(V * d), per_layer=int(per),
                dim=d, layers=L, vocab=V, bases=M, kernel=K, hidden=h,
                mixer=c.get("mixer", "sgc"))


def flops_per_token(p: dict, seq_len: int) -> dict:
    d, M, L = p["dim"], p["bases"], p["layers"]
    s = max(seq_len, 1)
    long_range = (2.0 * d * M + 10.0 * d * math.log2(max(2.0 * s, 2.0))
                  + 6.0 * d + 22.0 * d)
    base = 6.0 * p["non_embed"]
    mixer = 3.0 * long_range * L
    return dict(long_range_per_layer=long_range, base=base, mixer=mixer,
                total=base + mixer, seq_len=s,
                inference_flops_per_token=2.0 * p["non_embed"] + 5.0 * M * d * L)


def budget(p: dict, fpt: float, *, hours: float, tflops: float,
           mfu: float, cards: int, ratio: float,
           global_batch_tokens: int) -> dict:
    eff = tflops * 1e12 * mfu * cards
    flops = eff * hours * 3600.0
    tokens = flops / fpt
    need = ratio * p["total"]
    return dict(hours=hours, tflops=tflops, mfu=mfu, cards=cards,
                effective_flops_per_s=eff, budget_flops=flops,
                trainable_tokens=tokens, chinchilla_tokens=need,
                chinchilla_ratio=20.0 if ratio == 20 else ratio,
                coverage=tokens / need,
                shortfall_x=need / tokens,
                sufficient=bool(tokens >= need),
                card_hours_for_sufficiency=need * fpt / (tflops * 1e12 * mfu) / 3600.0,
                cards_for_sufficiency=math.ceil(need * fpt / (eff / max(cards, 1) * hours * 3600.0)),
                steps_at_budget=tokens / global_batch_tokens,
                global_batch_tokens=global_batch_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pretrain/general-1b.yaml")
    ap.add_argument("--hours", type=float, default=15.0)
    ap.add_argument("--tflops", type=float, default=480.0,
                    help="单卡峰值 TFLOPS（BW1000 fp16 ≈ 480）")
    ap.add_argument("--mfu", type=float, default=0.4)
    ap.add_argument("--cards", type=int, default=1)
    ap.add_argument("--ratio", type=float, default=20.0,
                    help="Chinchilla 算力最优 token/参数 比")
    ap.add_argument("--out", default="docs/TRAIN_BUDGET_PLAN.json")
    ap.add_argument("--md", default="docs/TRAIN_BUDGET_PLAN.md")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    p = params_from_config(cfg["model"])
    seq = int(cfg["train"]["seq_len"])
    f = flops_per_token(p, seq)
    b = budget(p, f["total"], hours=a.hours, tflops=a.tflops, mfu=a.mfu,
               cards=a.cards, ratio=a.ratio,
               global_batch_tokens=int(cfg["train"]["global_batch_tokens"]))
    # 与 docs/TRAINING.md 登记值核对（1B 配方）
    stated = dict(total=825.6508e6, non_embed=760.1148e6)
    dev = {k: abs(p[k] - v) / v for k, v in stated.items()}
    # 卡数扫描（同硬件、同 MFU、同 15h）
    grid = []
    for n in (1, 2, 4, 8, 16):
        g = budget(p, f["total"], hours=a.hours, tflops=a.tflops, mfu=a.mfu,
                   cards=n, ratio=a.ratio,
                   global_batch_tokens=int(cfg["train"]["global_batch_tokens"]))
        grid.append(dict(cards=n, tokens=g["trainable_tokens"],
                         coverage=g["coverage"], sufficient=g["sufficient"],
                         steps=g["steps_at_budget"]))
    # 时长扫描（单卡）
    hgrid = []
    for h in (15.0, 20.0, 40.0, 110.0):
        g = budget(p, f["total"], hours=h, tflops=a.tflops, mfu=a.mfu,
                   cards=1, ratio=a.ratio,
                   global_batch_tokens=int(cfg["train"]["global_batch_tokens"]))
        hgrid.append(dict(hours=h, tokens=g["trainable_tokens"],
                          coverage=g["coverage"], sufficient=g["sufficient"]))
    # 口径纠正的实数：350m 配方同口径复算 + 0.5B 线性插值估算（标注估算，不冒充实算）
    c350 = yaml.safe_load((ROOT / "configs/pretrain/general-350m.yaml").read_text(encoding="utf-8"))
    p350 = params_from_config(c350["model"])
    f350 = flops_per_token(p350, int(c350["train"]["seq_len"]))["total"]
    b350 = budget(p350, f350, hours=20.0, tflops=a.tflops, mfu=a.mfu,
                  cards=1, ratio=a.ratio,
                  global_batch_tokens=int(c350["train"]["global_batch_tokens"]))
    w = (0.5e9 - p350["total"]) / (p["total"] - p350["total"])
    f05 = f350 + (f["total"] - f350) * w
    eff1 = a.tflops * 1e12 * a.mfu
    tok05 = eff1 * 20 * 3600.0 / f05
    need05 = a.ratio * 0.5e9
    correction = dict(
        claim="上一轮称「BW1000 20h 跑 0.5B 绰绰有余」过于乐观",
        config_350m=dict(total=p350["total"], fpt=f350,
                         tokens_20h=b350["trainable_tokens"],
                         chinchilla=b350["chinchilla_tokens"],
                         coverage=b350["coverage"], sufficient=b350["sufficient"]),
        half_b_estimate=dict(fpt=f05, tokens_20h=tok05, chinchilla=need05,
                             coverage=tok05 / need05, shortfall_x=need05 / tok05,
                             method="350m/1b 两点线性插值估算，非 analytic_params 实算"),
        one_b_20h_coverage=hgrid[1]["tokens"] / (a.ratio * p["total"]),
        conclusion="显存装得下 != 喂得够：280M/20h 达标，0.5B/20h 欠训约 2x，1B/15h 欠训 7.3x",
    )
    out = dict(
        protocol="可复算算力预算（不训练；Chinchilla 20× 算力最优下限口径）",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        config=str(a.config), hardware="BW1000 (64GB HBM2e, fp16 480 TFLOPS)",
        params=p, flops=f, budget=b, card_grid=grid, hour_grid=hgrid,
        stated_params_deviation=dev, correction=correction,
        formula_source=["simplcore/core/model/config.py::analytic_params",
                        "simplcore/core/eval/scaling.py::train_flops_per_token"],
        note="MFU 与峰值算力是假设值，不是实测；真机需以实测吞吐回填",
    )
    (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    L = []
    A = L.append
    A("# 预训练算力预算与 15h 计划（可复算）")
    A("")
    A("> 由 `scripts/plan_train_budget.py` 生成，**本轮不训练、无 torch/GPU**。"
      "公式与 `analytic_params` / `train_flops_per_token` 同源；"
      "MFU 与峰值 TFLOPS 是假设值，真机需以实测吞吐回填。")
    A("")
    A("## 1. 输入与参数账")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 配方 | `{a.config}`（mixer `{p['mixer']}`） |")
    A(f"| 总参数 / 非嵌入 | {p['total']/1e6:.1f}M / {p['non_embed']/1e6:.1f}M |")
    A(f"| 形状 | d={p['dim']}, 层={p['layers']}, M={p['bases']}, V={p['vocab']}, seq={f['seq_len']} |")
    A(f"| 与 `docs/TRAINING.md` 登记值偏差 | total {dev['total']:.4%}, non-embed {dev['non_embed']:.4%} |")
    A(f"| 每 token 训练 FLOPs | {f['total']:.4e}（base {f['base']:.3e} + 长程 {f['mixer']:.3e}） |")
    A(f"| 硬件 / MFU / 卡数 / 时长 | {out['hardware']} / {a.mfu} / {a.cards} / {a.hours:.0f}h |")
    A("")
    A("## 2. 15h 预算结论")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 有效算力 | {b['effective_flops_per_s']:.3e} FLOP/s |")
    A(f"| 15h 可喂 token | **{b['trainable_tokens']/1e9:.3f}B** |")
    A(f"| Chinchilla 20× 需求 | **{b['chinchilla_tokens']/1e9:.2f}B** |")
    A(f"| 覆盖率 / 欠训倍数 | {b['coverage']*100:.1f}% / **{b['shortfall_x']:.2f}×** |")
    A(f"| 判定 | {'✅ 不欠训' if b['sufficient'] else '❌ 欠训（单片 15h 达不到算力最优）'} |")
    A(f"| 达成所需卡时 @MFU={a.mfu} | {b['card_hours_for_sufficiency']:.1f} 卡时 |")
    A(f"| 达成所需卡数 @15h | {b['cards_for_sufficiency']} 卡 |")
    A(f"| 预算对应步数 | {b['steps_at_budget']:.0f}（global_batch_tokens={b['global_batch_tokens']}） |")
    A("")
    A("## 3. 达成路径（同硬件 / 同 MFU / 15h）")
    A("")
    A("| 卡数 | 可喂 token | 20× 覆盖率 | 不欠训 |")
    A("|---|---|---|---|")
    for g in grid:
        A(f"| {g['cards']} | {g['tokens']/1e9:.2f}B | {g['coverage']*100:.0f}% | "
          f"{'✅' if g['sufficient'] else '❌'} |")
    A("")
    A("单卡时长扫描：" + "、".join(
        f"{int(g['hours'])}h→{g['tokens']/1e9:.2f}B({g['coverage']*100:.0f}%)"
        for g in hgrid))
    A("")
    A("## 4. 口径纠正（上一轮，全部实数可复算）")
    A("")
    A("上一轮答复称「BW1000 20h 跑 0.5B 绰绰有余」**过于乐观**。同一 20× 口径下：")
    A("")
    A("| 规模 | 20h 单片可喂 | 20× 需求 | 覆盖 | 判定 |")
    A("|---|---|---|---|---|")
    c = correction["config_350m"]
    A(f"| 280M（`general-350m.yaml`，实算） | {c['tokens_20h']/1e9:.2f}B | "
      f"{c['chinchilla']/1e9:.2f}B | {c['coverage']*100:.0f}% | ✅ over-train |")
    e = correction["half_b_estimate"]
    A(f"| 0.5B（插值估算） | {e['tokens_20h']/1e9:.2f}B | "
      f"{e['chinchilla']/1e9:.2f}B | {e['coverage']*100:.0f}% | "
      f"❌ 欠训 {e['shortfall_x']:.2f}× |")
    A(f"| 825.7M（1B 配方，实算） | {hgrid[1]['tokens']/1e9:.2f}B | "
      f"{a.ratio*p['total']/1e9:.2f}B | {correction['one_b_20h_coverage']*100:.0f}% | ❌ |")
    A("")
    A("0.5B 的 FLOPs/token 由 350m 与 1b 两点线性插值得来，**标注为估算**，"
      "不冒充 `analytic_params` 实算。上一轮把「显存装得下 / 微调 1 小时」的"
      "参考误当成「从零预训练到算力最优」；**显存够是容量问题，不欠训是 token 预算问题**。")
    A("")
    A("## 5. 边界")
    A("")
    A("- 20× 是**算力最优下限**参考；over-train 小模型（远超 20×）不叫欠训，"
      "但那是另一条路线，不能用它把「1B/15h/单片」说成已达标。")
    A("- 本轮**没有执行训练**：本地 2 vCPU / 无 GPU / 无 torch，"
      "复算器与计划是「可执行的数据」，不是已完成的实验。")
    A("- §9 诚实边界不撤销；本表不回答质量、不回答对齐，"
      "也不改变 tiny 真训与机制对照台各自的口径。")
    A("")
    (ROOT / a.md).write_text("\n".join(L), encoding="utf-8")
    print("written", a.out, a.md)
    print(f"params {p['total']/1e6:.1f}M fpt {f['total']:.4e} "
          f"tokens {b['trainable_tokens']/1e9:.3f}B need {b['chinchilla_tokens']/1e9:.2f}B "
          f"shortfall {b['shortfall_x']:.2f}x cards15h {b['cards_for_sufficiency']}")


if __name__ == "__main__":
    main()
