#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""0.5B / 10h / 单卡训练效率与硬边界可复算器（纯 stdlib + PyYAML，无 torch/GPU）。

回答三个问题，全部可复算、不训练：
1. 0.5B 稠密模型在单卡 BW1000 / 10h / 20× 口径下**为什么不可能**（6·N 下界）；
2. SGC 原生确定性哈希条件计算（每 token 激活比 r=1/E）把算力要求降到多少；
3. 达成的确切条件（r / MFU / 卡数 / 时长），以及哪些数是假设值。

公式与仓库同源：``plan_train_budget.py`` 的 ``params_from_config`` /
``flops_per_token``（即 ``analytic_params`` 与 ``train_flops_per_token`` 口径）。
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plan_train_budget import params_from_config, flops_per_token  # noqa: E402

TFLOPS = 480.0          # BW1000 fp16 峰值（假设值）
MFU = 0.4               # 假设值，真机需 --dry-run 实测回填
HOURS = 10.0
RATIO = 20.0            # Chinchilla 算力最优 token/参数 比


def nearest_half_b() -> tuple:
    """同源公式扫描，找最接近 0.5B 的 sgc-h 配方（实算，不是插值估算）。"""
    best = None
    for d in range(1536, 2049, 32):
        for L in range(9, 16):
            c = dict(dim=d, num_layers=L, vocab_size=32000, num_bases=128,
                     local_kernel=4, ffn_ratio=3.0, mixer="sgc-h",
                     sgc_h_code_dim=16, sgc_h_tag_dim=16)
            p = params_from_config(c)
            dev = abs(p["total"] - 0.5e9)
            if best is None or dev < best[0]:
                best = (dev, c, p)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=HOURS)
    ap.add_argument("--tflops", type=float, default=TFLOPS)
    ap.add_argument("--mfu", type=float, default=MFU)
    ap.add_argument("--ratio", type=float, default=RATIO)
    ap.add_argument("--out", default="docs/TRAIN_EFFICIENCY_PLAN.json")
    ap.add_argument("--md", default="docs/TRAIN_EFFICIENCY_PLAN.md")
    a = ap.parse_args()

    cfg, p = nearest_half_b()
    seq = int(yaml.safe_load((ROOT / "configs/pretrain/general-1b.yaml")
                             .read_text(encoding="utf-8"))["train"]["seq_len"])
    f = flops_per_token(p, seq)
    N = p["total"]
    need_tokens = a.ratio * N
    base = f["base"]                 # 6·N_non_embed（线性层，可被条件计算削减）
    long = f["mixer"]               # 长程 FFT/IIR 项，不路由
    flops_dense = need_tokens * f["total"]
    flops_6N = need_tokens * base    # 理论下界（连长程项都去掉）
    supply_ideal = a.tflops * 1e12 * a.hours * 3600.0       # MFU=100%
    supply = supply_ideal * a.mfu
    # 条件计算：fpt(r) = r·base + long；r=1/E，E 为冻结 LSH 硬路由专家组数
    rows = []
    for E in (1, 2, 4, 5, 8, 10, 16):
        r = 1.0 / E
        fpt = base * r + long
        cov = supply / fpt / need_tokens
        rows.append(dict(E=E, r=r, fpt=fpt, coverage=cov,
                         sufficient=bool(cov >= 1.0),
                         mfu_needed=need_tokens * fpt / supply_ideal,
                         cards_needed=max(1, math.ceil(need_tokens * fpt / supply))))
    hit = next((x for x in rows if x["sufficient"]), None)
    cards_dense = math.ceil(flops_dense / supply)
    out = dict(
        protocol="0.5B/10h/单卡 训练效率与 6·N 硬边界（可复算、不训练）",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        hardware="BW1000 (64GB HBM2e, fp16 峰值 480 TFLOPS — 假设)",
        assumptions=dict(tflops=a.tflops, mfu=a.mfu, hours=a.hours,
                         chinchilla_ratio=a.ratio, seq_len=seq,
                         note="MFU/峰值为假设；真机须 --dry-run 实测吞吐回填"),
        config_0_5b=dict(model=cfg, params=p),
        flops=dict(base_6N=base, long_range=long, total=f["total"],
                   long_range_share=long / f["total"]),
        budget=dict(need_tokens=need_tokens, flops_dense=flops_dense,
                    flops_6N_lower_bound=flops_6N,
                    supply_mfu_100=supply_ideal, supply_at_mfu=supply,
                    shortfall_mfu_100=flops_dense / supply_ideal,
                    shortfall_at_mfu=flops_dense / supply,
                    mfu_needed_for_6N_bound=flops_6N / supply_ideal,
                    cards_needed_dense=cards_dense),
        conditional_compute=dict(
            mechanism="冻结 LSH 位码 → 确定性桶号 → 每 token 只用 1/E 输入通道组；"
                      "无 softmax / 无成对打分 / 无可微路由 / 参数量不变（SGC 原生硬路由）",
            formula="fpt(r) = r·6·N_non_embed + long_range",
            rows=rows, first_sufficient=hit),
        formula_source=["scripts/plan_train_budget.py::params_from_config",
                        "scripts/plan_train_budget.py::flops_per_token",
                        "simplcore/core/model/config.py::analytic_params",
                        "simplcore/core/eval/scaling.py::train_flops_per_token"],
        note="本表只算算力与达成条件；条件计算的能力保持/超越尚未验证，"
             "tiny 三臂真训台为稠密口径、不得冲抵",
    )
    (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    L = []; A = L.append
    A("# 0.5B / 10h / 单卡：训练效率与硬边界（可复算）")
    A("")
    A("> `scripts/plan_train_efficiency.py` 生成，**本轮不训练、无 torch/GPU**。"
      "480 TFLOPS 与 MFU=0.4 是**假设值**，真机须 `--dry-run` 实测吞吐回填。")
    A("")
    A("## 1. 0.5B 配方（同源公式实算，不是插值估算）")
    A("")
    A(f"- 形状：d={p['dim']}, 层={p['layers']}, M={p['bases']}, V={p['vocab']}, seq={seq}")
    A(f"- 总参数 **{N/1e6:.1f}M** / 非嵌入 {p['non_embed']/1e6:.1f}M（偏差 "
      f"{abs(N-0.5e9)/0.5e9*100:.2f}%）；每 token 训练 FLOPs {f['total']:.4e}")
    A(f"- 其中线性层 `6·N` = {base:.4e}，长程 FFT/IIR 项 = {long:.4e}"
      f"（仅占 {long/f['total']*100:.3f}%）")
    A("")
    A("## 2. 硬边界：稠密模型为什么不可能")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 20× 不欠训需求 | {need_tokens/1e9:.2f}B token / {flops_dense:.4e} FLOPs |")
    A(f"| `6·N` 理论下界（去掉全部长程项） | {flops_6N:.4e} FLOPs |")
    A(f"| 单卡 10h 峰值供给（MFU=100%） | {supply_ideal:.4e} |")
    A(f"| 实际供给（MFU={a.mfu}） | {supply:.4e} |")
    A(f"| 即使 MFU=100% 仍缺 | **{out['budget']['shortfall_mfu_100']:.2f}×** |")
    A(f"| MFU={a.mfu} 时缺 | **{out['budget']['shortfall_at_mfu']:.2f}×** |")
    A(f"| 达成 6·N 下界所需 MFU | {out['budget']['mfu_needed_for_6N_bound']:.2f}（>1，物理不可能） |")
    A(f"| 稠密路线所需卡数 | {cards_dense} 卡 |")
    A("")
    A("**结论**：瓶颈不是软件、不是 FFT、不是显存——是 `6·N·20N` 的算术下界。"
      f"优化内核、提 MFU、砍长程项（只占 {long/f['total']*100:.2f}%）"
      f"都填不上 {out['budget']['shortfall_mfu_100']:.2f}× 的物理缺口。"
      "唯一出路是**降低每 token 的有效参数量**。")
    A("")
    A("## 3. SGC 原生解法：确定性哈希条件计算")
    A("")
    A("沿用 sgc-h 的冻结 LSH 位码：桶号 → 每 token 只用 1/E 输入通道组。"
      "**无 softmax、无成对打分、无可微路由权重、参数张量形状与总数不变**，"
      "只是每 token 激活 FLOPs 降为 1/E；ρ/θ 仍是常数（LTI），不引入 attention 或"
      "输入依赖状态转移。`fpt(r) = r·6·N + long_range`（长程项不路由）。")
    A("")
    A("| E（组数） | r | fpt | 10h 覆盖率 | 达标 | 所需 MFU |")
    A("|---|---|---|---|---|---|")
    for x in rows:
        A(f"| {x['E']} | {x['r']:.3f} | {x['fpt']:.3e} | {x['coverage']*100:.0f}% | "
          f"{'✅' if x['sufficient'] else '❌'} | {x['mfu_needed']:.2f} |")
    A("")
    if hit:
        A(f"**首个达标档：E={hit['E']}（r={hit['r']:.3f}）→ "
          f"{hit['coverage']*100:.0f}% 覆盖，MFU 只需 {hit['mfu_needed']:.2f}。**")
    A("")
    A("## 4. 边界")
    A("")
    A("- E 组硬路由是**架构假设 + 假设 MFU** 的算力结论；LM 建模等关键能力是否"
      "保持甚至超越尚未验证：本仓暂无条件计算真训台读数，"
      "tiny 三臂真训台（`docs/PRODUCTION_TRAIN_REPORT_V3.md`）是稠密口径，"
      "**不得冲抵、不得据此宣称条件计算的能力**。")
    A("- 参数量口径不变 ≠ 每 token FLOPs 口径不变；条件计算台与 v1/v2/v3 稠密台"
      "各自成立。")
    A("- §9 不撤销（诚实边界不因本表放宽）；本表不产出 350m/1b/3b 真训读数、不产出标准 benchmark。")
    A("")
    (ROOT / a.md).write_text("\n".join(L), encoding="utf-8")
    print("written", a.out, a.md)
    print(f"0.5B={N/1e6:.1f}M need={need_tokens/1e9:.2f}B "
          f"shortfall@MFU1={out['budget']['shortfall_mfu_100']:.2f}x "
          f"first_ok_E={hit['E'] if hit else None}")


if __name__ == "__main__":
    main()
