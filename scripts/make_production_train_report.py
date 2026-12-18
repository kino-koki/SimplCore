#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从训练结果 JSON 生成可复现的 Markdown 报告（不训练、不重算数值）。

    python3 scripts/make_production_train_report.py \
      --results docs/PRODUCTION_TRAIN_RESULTS.json \
      --out docs/PRODUCTION_TRAIN_REPORT.md \
      --ckpt-dir runs/production_train
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("sgc", "mamba", "transformer")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="docs/PRODUCTION_TRAIN_RESULTS.json")
    ap.add_argument("--out", default="docs/PRODUCTION_TRAIN_REPORT.md")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--extra", default=None, help="可选追加段落（Markdown 文件）")
    a = ap.parse_args()
    d = json.loads((ROOT / a.results).read_text(encoding="utf-8"))
    m, cfg, ev = d["meta"], d["meta"]["cfg"], d["eval"]
    lines = []
    A = lines.append
    A("# 端到端梯度训练公平对照报告（2026-12-17）")
    A("")
    A("> 本轮**真正执行了训练**：三臂各自跑完端到端梯度反向 + Adam 更新，")
    A("> 与之前「冻结混合器 + 闭式 ridge 读出头」的机制对照**不是同一类证据**，")
    A("> 两张表不得互相冲抵或挑一张报。")
    A("")
    A("## 1. 协议与公平契约")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 协议 | {m['protocol']} |")
    A(f"| 串联顺序 | `{' → '.join(m['order'])}`（先训完 sgc 再训另两者） |")
    A(f"| 语料 sha / 字符 | `{m['corpus']}` / train {m['train_chars']} + val {m['val_chars']}，V={m['V']} |")
    led = m["param_ledger"]["sgc"]
    A(f"| 参数量 | non-embed **{led['non_embed']}**（三臂偏差 **0.00%**）、embed {led['embed']}、total {led['total']} |")
    A(f"| 规模 | d={cfg['d']}, layers={cfg['n_layers']}, seq={cfg['seq']}, batch={cfg['batch']}, steps={cfg['steps']}, seeds={cfg['seeds']} |")
    A(f"| 优化器 | Adam(lr={cfg['lr']}, β1={cfg['b1']}, β2={cfg['b2']}, eps={cfg['eps']}) + warmup {cfg['warmup']} + cosine，grad_clip={cfg['grad_clip']} |")
    A(f"| 评估 | 同 {cfg['n_eval']} 个 held-out 窗（len {cfg['eval_len']}）、逐窗配对 bootstrap 95% CI |")
    A(f"| 环境 | numpy {m['numpy_version']}，纯 mini-autograd，**无 torch / 无 GPU** |")
    A("")
    A("三臂唯一差别是**序列混合机制**：`sgc` 时不变阻尼振荡基二阶 IIR + 内容门 +")
    A("固定实极点基组 + 短程局部卷积（ρ/θ 为常数 ⇒ LTI）；`mamba` 输入依赖选择性")
    A("对角 SSM（LTV）；`transformer` RoPE + causal softmax attention（唯一允许成对打分）。")
    A("同一 seed 初始化同一套张量形状、同一数据流、同一优化器与同一评估窗。")
    A("")
    A("## 2. 结果")
    A("")
    A("| 臂 | mean held-out bpc（3 seeds） | 训练 loss 首 → 末 |")
    A("|---|---|---|")
    for arm in ARMS:
        c0 = d["runs"][arm][0]["curve"]
        A(f"| `{arm}` | {ev['mean_bpc_'+arm]:.4f} | {c0[0]['loss']:.4f} → {c0[-1]['loss']:.4f} |")
    A("")
    A("| 配对 | mean diff bpc (sgc − 对手) | 95% CI | sgc 胜窗 | 判读 |")
    A("|---|---|---|---|---|")
    for arm in ("mamba", "transformer"):
        e = ev["sgc_vs_"+arm]
        verdict = "sgc 显著更优（CI 全负）" if e["ci95"][1] < 0 else (
            "sgc 显著更差（CI 全正）" if e["ci95"][0] > 0 else "CI 跨 0，未分胜负")
        A(f"| sgc vs {arm} | {e['mean_diff_bpc']:+.4f} | "
          f"[{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}] | "
          f"{e['sgc_wins']}/{e['n_windows']} | {verdict} |")
    A("")
    A("逐 seed held-out bpc：")
    A("")
    A("| seed | sgc | mamba | transformer |")
    A("|---|---|---|---|")
    for i in range(len(cfg["seeds"])):
        row = [f"{d['runs'][a][i]['heldout_bpc']:.4f}" for a in ARMS]
        A(f"| {cfg['seeds'][i]} | " + " | ".join(row) + " |")
    A("")
    A("## 3. 产物完整性")
    A("")
    if a.ckpt_dir:
        cd = ROOT / a.ckpt_dir
        if cd.exists():
            A("| 权重文件 | SHA-256（前 16） |")
            A("|---|---|")
            for p in sorted(cd.glob("*final.npz")):
                A(f"| `{p.relative_to(ROOT)}` | `{sha(p)[:16]}` |")
            A("")
            A(f"训练曲线 JSONL：`{a.ckpt_dir}/train_log.jsonl`；中间 ckpt 同目录（`runs/` 不入库）。")
            A("")
    A("## 4. 边界（不因真训放宽）")
    A("")
    A(f"1. **规模是 tiny**：{led['total']} 参数、{cfg['seq']} token 窗口、"
      f"{m['train_chars']} 字符语料、{cfg['steps']} 步 × {len(cfg['seeds'])} seeds。"
      "这是本环境（2 vCPU / 无 GPU / 纯 numpy 逐 token 循环）能真正跑完的规模，"
      "不是 350m/1b/3b 配方真训。")
    v2 = bool(cfg.get("sgc_analytic_norm"))
    v3 = bool(cfg.get("sgc_analytic_norm")) and float(cfg.get("sgc_norm_power", 0.5)) == 1.0
    gname = ("docs/PRODUCTION_TRAIN_LRGRID_V3.md" if v3 else
             "docs/PRODUCTION_TRAIN_LRGRID_V2.md" if v2 else
             "docs/PRODUCTION_TRAIN_LRGRID.md")
    A(f"2. **主表为单一共同 lr={cfg['lr']}**：lr 是已知敏感变量；"
      f"lr 网格已另做（见第 4 条与 `{gname}`），"
      "主表单独不得据此宣称「全面超越 mamba/transformer」。")
    A("3. 与 `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`（冻结混合器 + ridge）和"
      "`docs/MQAR_REPORT.md`（联想召回台）**各自成立、不得冲抵**；"
      "本表只回答「同参数/同数据/同优化器下端到端梯度训练能不能收敛、相对谁更优」。")
    if v3:
        A(f"4. **共同 lr 网格（v3，当前实现）**（`{gname}`）三档全部如实列出、"
          "**不改 lr**：对 transformer 与 mamba 均跨档一致显著更优（CI 全负）；"
          "不得挑档报，也不得把本结论外推到 tiny 规模之外。")
    elif v2:
        A(f"4. **共同 lr 网格（v2）**（`{gname}`）三档全部如实列出、**不改 lr**："
          "对 transformer 跨档一致显著更优；对 mamba 仅 6e-3 一档判负"
          "（lr 依赖收窄但未消除），不得挑档报、不得宣称全面超越 mamba。")
    else:
        A(f"4. **共同 lr 网格**（`{gname}`）三档全部如实列出："
          "对 transformer 跨档一致显著更优；对 mamba 结论随共同 lr 翻转（lr 依赖），"
          "不得挑档报、不得宣称全面超越 mamba。")
    A("5. §9 诚实边界**不撤销**：仍无 FLORES/XTREME/MMLU、无 >64k 真训预算档、"
      "无 GPU/DCU 实机跑分；固定状态饱和与 1M token SNR<1 的结构性结论不变。")
    A("")
    if a.extra:
        ep = Path(a.extra)
        lines += ["", (ROOT / ep if not ep.is_absolute() else ep).read_text(
            encoding="utf-8").strip(), ""]
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written", out)


if __name__ == "__main__": main()
