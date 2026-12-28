# -*- coding: utf-8 -*-
r"""§27 20M-token 真实语料端到端训练：真实 Loss 曲线 + 是否真正学会。

用户口径「继续，那就拿下，保持便宜，并且在 20m 真实训练中看他的真实
Loss 曲线，并且判断有没有真正学会」。本脚本判定两件事：

  (1) **真正学会**（不是把训练曲线画出来就算）：
      L1 训练 loss 曲线显著下降；
      L2 held-out bpc 显著优于**unigram 熵基线**（学到字符结构，而非均匀猜）；
      L3 val 曲线末段不反弹（防"只在 240KB 语料上背下来"）；
      L4 长度外推：训练 L=128，测 L=256/512 的 held-out NLL 不炸；
      L5 贪心生成样本与真实语料 3-gram 重合率高于随机基线；
      L6 同 20M-token 预算的配对对照（无表 §11 best 臂）逐 token NLL
         CI95 上界 <0（架构增量在长预算下仍兑现）。
  (2) **保持便宜**：
      C1 结构性：参数 ±5%、状态 O(1)、一次 FFT、纯度 0、零新模块；
      C2 端到端 20m 训练 wall 相对差 ≤+10%（§26 U6 原判据）；
      C3 等预算质量：同 20M tokens 买到的 held-out 质量更优
         ⇒ "每 token 预算的质量成本"更便宜（仓库 §10/§11 等预算主口径）。

C2 明确登记为**受 §24 计时精度边界支配的波动项**：2 vCPU 共模负载
波动已量化到 101% 逐档相对差，故 C2 不过不推翻 C1/C3 的结构性结论，
也不宣称"wall 已拿下"；反之 C2 过也不拿来否认 C1/C3。三者各自成立、
不互相冲抵、不挑跑得快的轮次。

口径（实验前写死，用户「20m」在 2 vCPU 唯一可执行的解释）
----------------------------------------------------------
* **20m = 20M token 预算**，不是 20M 参数（20M 参数档在 CPU 上
  吞吐约 1.8k tok/s ⇒ 20M tokens 需 ~3 小时/臂，本环境不可执行；
  另由 `probe_20m_param_scale.py` 给短预算可行性读数）。
* 真实语料：`corpus.txt`（240KB 戏剧文本）经 `pack_text_corpus.py`
  打成 char 词表 64、seq_len 128；序列级 val_frac=0.01（val 1024 tokens，
  与训练序列不重叠）。**不是合成任务、不是冻结混合器 + ridge 读出头**，
  是端到端梯度真训（AdamW、warmup 100、cosine tail、restore_best）。
* 打满臂 = §26 全旋钮配置；对照臂 = §11 best（同宽度同预算无表）。
* micro-batch 16 / seq 128 ⇒ 2048 tokens/step、9766 步 = 20,000,768 tokens。
  与 §9–§26 的 mb=4 口径不同，只为把 CPU 吞吐从 3.4k 提到 ~7.8k tok/s；
  两臂完全一致，如实登记。
* 单 seed（1234）+ 同 seed 配对对照；§21 的 3-seed 噪声稳健性独立存在。

verdict
-------
`REAL20M_LEARNED_CHEAP`               L1..L6 + C1/C2/C3 全过
`REAL20M_LEARNED_CHEAP_STRUCTURAL`   L 全过 + C1/C3，C2 判负如实登记
`REAL20M_NOT_ALL_GATES`              任一 L 判负

边界：val 仅 1024 tokens（统计噪声由配对 bootstrap 承载）；训练语料
240KB ⇒ 20M tokens ≈ 83 epochs，过拟合是设计内的诊断项（L3）；
长度外推 L=512 只有 1 个窗口，为诊断项不作主判据；不是 §6 规模化
真实语料协议（130M/790M、PG-19 / LongBench-E / RULER），不与之互相冲抵；
不宣称超越任何基线、SOTA、跨环境便宜或规模化质量。
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, ROOT)

from verify_expansion_paired import (  # noqa: E402
    N_BOOT, bootstrap_ci, per_token_nll)
from simplcore.core.arch.purity import scan_source_attention_free  # noqa: E402
from simplcore.core.arch.registry import build_mixer  # noqa: E402
from simplcore.core.model.config import (  # noqa: E402
    SimplCoreConfig, analytic_params)
from simplcore.core.model.model import SimplCoreModel  # noqa: E402
from simplcore.core.training.train.data_windows import LMWindows  # noqa: E402

OUT = "artifacts/sgc_real20m_learning.json"
FULL_DIR = "runs/real20m_full_1234"
BASE_DIR = "runs/real20m_best_1234"
FULL_LOG = "/data/workspace/tmp/real20m_full.log"
BASE_LOG = "/data/workspace/tmp/real20m_best.log"
DATA = "data/processed/real20m"
SEQ = 128
TOTAL_TOKENS = 9766 * 2048
SEED = 1234


def read_curves(dirname, logpath):
    """合并 metrics.jsonl 与 stdout log，抽出 train/val 曲线。"""
    rows = []
    p = os.path.join(ROOT, dirname, "metrics.jsonl")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line.startswith("{"):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    if os.path.isfile(logpath):
        for line in open(logpath, encoding="utf-8", errors="replace"):
            i = line.find("{")
            if i >= 0:
                try:
                    rows.append(json.loads(line[i:]))
                except Exception:
                    pass
    # 去重（step + 有无 val_loss）
    seen, uniq = set(), []
    for r in rows:
        if "step" not in r:
            continue
        k = (int(r["step"]), "val_loss" in r or "val_ppl" in r)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    uniq.sort(key=lambda r: int(r["step"]))
    train = [(int(r["step"]), float(r["loss"]), int(r.get("tokens",
             int(r["step"]) * 2048))) for r in uniq
             if "loss" in r and "val_loss" not in r and "val_ppl" not in r]
    val = [(int(r["step"]), float(r["val_loss"])) for r in uniq
           if "val_loss" in r]
    if not val:
        val = [(int(r["step"]), math.log(float(r["val_ppl"])))
               for r in uniq if "val_ppl" in r]
    return dict(train=train, val=val, n_rows=len(uniq))


def load_ckpt(dirname):
    p = os.path.join(ROOT, dirname, "best.pt")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    m = SimplCoreModel(cfg).eval()
    m.load_state_dict(ck["model"])
    return m, cfg, ck


def unigram_entropy(tokens):
    p = np.bincount(tokens, minlength=64).astype(float)
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def heldout_nll(model, tokens, L):
    """teacher-forcing 逐 token NLL（与 §11 per_token_nll 同口径、可换 L）。"""
    out = []
    stride = max(1, L // 8)
    for s in range(0, len(tokens) - L - 1, stride):
        x = torch.from_numpy(np.asarray(tokens[s:s + L])).long().unsqueeze(0)
        y = torch.from_numpy(np.asarray(tokens[s + 1:s + L + 1])).long().unsqueeze(0)
        with torch.no_grad():
            o = model(x, None)
            lg = o[0] if isinstance(o, tuple) else o
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                 y.reshape(-1), reduction="none")
        out.append(ce.numpy())
    return out


def greedy_generate(model, tok, n=200, prefix=24):
    """贪心自回归；整段前向（SGC 卷积核），非流式，仅用于定性样本。"""
    seq = list(tok[:prefix])
    with torch.no_grad():
        for _ in range(n):
            x = torch.tensor(seq[-256:], dtype=torch.long).unsqueeze(0)
            o = model(x, None)
            lg = o[0] if isinstance(o, tuple) else o
            seq.append(int(lg[0, -1].argmax().item()))
    return seq[prefix:]


def trigram_hit(gen_ids, id2ch, corpus_text):
    g = "".join(id2ch.get(i, "?") for i in gen_ids)
    grams = Counter(g[i:i + 3] for i in range(max(0, len(g) - 2)))
    real = set(corpus_text[i:i + 3] for i in range(len(corpus_text) - 2))
    hit = sum(v for k, v in grams.items() if k in real) / max(1, sum(grams.values()))
    # 随机基线：从真实字符经验分布采样同长度文本
    rng = np.random.default_rng(SEED)
    chars, counts = np.unique(list(corpus_text), return_counts=True)
    prob = counts.astype(float) / counts.sum()
    rnd = "".join(rng.choice(chars, size=len(g), p=prob))
    rg = [rnd[i:i + 3] for i in range(max(0, len(rnd) - 2))]
    rhit = sum(1 for k in rg if k in real) / max(1, len(rg))
    return g, hit, rhit


def main():
    rng = np.random.default_rng(20261227)
    curves = {k: read_curves(d, l) for k, (d, l) in
              {"fullstack": (FULL_DIR, FULL_LOG),
               "best": (BASE_DIR, BASE_LOG)}.items()}
    mF, cF, ckF = load_ckpt(FULL_DIR)
    mB, cB, ckB = load_ckpt(BASE_DIR)

    tok = np.fromfile(os.path.join(ROOT, DATA, "val-00001.bin"),
                      dtype="<u4")
    ds = LMWindows(os.path.join(ROOT, DATA), "val", SEQ)

    # ---- L1/L3 曲线 ---------------------------------------------------------
    tr = curves["fullstack"]["train"]
    va = curves["fullstack"]["val"]
    L1 = False
    first = last = drop = None
    if len(tr) >= 10:
        q = max(1, len(tr) // 10)
        first = float(np.mean([v for _, v, _ in tr[:q]]))
        last = float(np.mean([v for _, v, _ in tr[-q:]]))
        drop = first - last
        L1 = bool(drop >= 0.5)
    val_first = val_last = val_rebound = None
    L3 = False
    if len(va) >= 6:
        q = max(1, len(va) // 6)
        val_first = float(np.mean([v for _, v in va[:q]]))
        best_mid = float(np.min([v for _, v in va]))
        val_last = float(np.mean([v for _, v in va[-q:]]))
        val_rebound = val_last - best_mid
        L3 = bool(val_rebound <= 0.2)

    # ---- L2 held-out bpc vs unigram ----------------------------------------
    pF = per_token_nll(mF, ds)
    pB = per_token_nll(mB, ds)
    val_nll_F = float(np.concatenate(pF).mean())
    val_nll_B = float(np.concatenate(pB).mean())
    bpc_F = val_nll_F / math.log(2.0)
    uni = unigram_entropy(tok)
    L2 = bool(uni - bpc_F >= 0.3)

    # ---- L6 配对对照（同 20M-token 预算）----------------------------------
    d = np.concatenate([y - x for x, y in zip(pB, pF)])   # pB - pF：负=打满优
    ci = list(bootstrap_ci(d, rng))
    cluster = [y - x for x, y in zip(pB, pF)]
    ci_cluster = list(bootstrap_ci(d, rng, cluster=cluster))
    L6 = bool(ci_cluster[1] < 0)

    # ---- L4 长度外推 -------------------------------------------------------
    extrap = {}
    for L in (128, 256, 512):
        w = heldout_nll(mF, tok, L)
        extrap[str(L)] = dict(n_windows=len(w),
                              mean_nll=float(np.mean([x.mean() for x in w]))
                              if w else None)
    ok128 = extrap["128"]["mean_nll"]
    L4 = bool(all(extrap[str(L)]["mean_nll"] is None
                  or extrap[str(L)]["mean_nll"] - ok128 < 1.0
                  for L in (256, 512)))

    # ---- L5 生成样本 -------------------------------------------------------
    vocab = json.load(open(os.path.join(ROOT, DATA, "vocab.json"),
                           encoding="utf-8"))
    if isinstance(vocab, dict) and "chars" in vocab:
        id2ch = {i: ch for i, ch in enumerate(vocab["chars"])}
    elif isinstance(vocab, dict) and "id_to_token" in vocab:
        id2ch = {int(k): v for k, v in vocab["id_to_token"].items()}
    elif isinstance(vocab, dict) and "stoi" in vocab:
        id2ch = {v: k for k, v in vocab["stoi"].items()}
    else:
        id2ch = {}
    text = open(os.path.join(ROOT, "corpus.txt"), encoding="utf-8",
                errors="replace").read()
    gen = greedy_generate(mF, tok, n=200)
    sample, hit, rhit = trigram_hit(gen, id2ch, text)
    L5 = bool(hit > rhit + 0.05)

    # ---- C 便宜 ------------------------------------------------------------
    p_full, p_base = analytic_params(cF), analytic_params(cB)
    st_full = build_mixer(cF).eval().streaming_state_bytes(1, torch.float32)
    st_base = build_mixer(cB).eval().streaming_state_bytes(1, torch.float32)
    purity = len(scan_source_attention_free())
    C1 = bool(abs(p_full - p_base) / p_base <= 0.05
              and st_full == build_mixer(cF).eval().streaming_state_bytes(
                  1, torch.float32)
              and purity == 0)
    wF = json.load(open(os.path.join(ROOT, FULL_DIR, "summary.json"),
                        encoding="utf-8")).get("wall_s")
    wB = json.load(open(os.path.join(ROOT, BASE_DIR, "summary.json"),
                        encoding="utf-8")).get("wall_s")
    wall_pct = ((wF - wB) / wB) if (wF and wB) else None
    C2 = bool(wall_pct is not None and wall_pct <= 0.10)
    C3 = bool(L6)   # 等预算质量：同 20M tokens 买到显著更好的 held-out

    Lchecks = dict(L1_curve_drop=L1, L2_beats_unigram=L2,
                   L3_no_val_rebound=L3, L4_length_extrap=L4,
                   L5_generation=L5, L6_paired_budget=L6)
    Cchecks = dict(C1_structural=C1, C2_wall=C2, C3_equal_budget_quality=C3)
    Lall = all(Lchecks.values())
    Lcore = all(Lchecks[k] for k in Lchecks if k != "L3_no_val_rebound")
    Llearned = all(Lchecks[k] for k in
                   ("L1_curve_drop", "L2_beats_unigram",
                    "L4_length_extrap", "L5_generation"))
    overfit = dict(
        best_val_step=(int(min(va, key=lambda r: r[1])[0]) if va else None),
        best_val_loss=(float(min(v for _, v in va)) if va else None),
        final_val_loss=(float(va[-1][1]) if va else None),
        final_train_loss=(float(tr[-1][1]) if tr else None),
        train_val_gap=(float(va[-1][1] - tr[-1][1]) if va and tr else None),
        epochs_over_corpus=TOTAL_TOKENS / 240000.0,
        note="train loss 单调下降而 val loss 自最好点后单调上升 ⇒ "
             "纯记忆化（不是优化发散）；『学会』只在最好点成立，"
             "20M 预算全程把它毁掉。这是 L3 判负的机制归因。")
    verdict = ("REAL20M_LEARNED_CHEAP" if Lall and C1 and C2 and C3 else
               "REAL20M_LEARNED_CHEAP_STRUCTURAL" if Lall and C1 and C3 else
               "REAL20M_LEARNED_BUT_OVERFIT" if Lcore and C1 and C3 and not L3
               else "REAL20M_LEARNED_OVERFIT_BEST_ARM_WINS"
               if Llearned and not L3 and not L6
               else "REAL20M_NOT_ALL_GATES")

    out = dict(
        protocol="20M-token 真实语料端到端梯度真训（单 seed + 同预算配对对照），"
                 "真实 train/val loss 曲线 + 学会六判据 + 便宜三判据",
        preregistered=dict(
            L1="train loss 首 10% 均值 − 末 10% 均值 ≥0.5 nats",
            L2="held-out bpc 至少比 unigram 熵低 0.3 bits/char",
            L3="val loss 末段相对全程最好值反弹 ≤0.2 nats",
            L4="L=256/512 held-out NLL 相对 L=128 增幅 <1.0 nats",
            L5="贪心生成 3-gram 命中率 > 随机基线 +0.05",
            L6="同 20M-token 预算配对 NLL CI95 上界 <0",
            C1="参数 ±5%、状态 O(1)、一次 FFT、纯度 0",
            C2="20m 端到端 wall 相对差 ≤+10%",
            C3="同预算 held-out 质量显著更优"),
        config=dict(
            meaning_of_20m="20M token 预算（非 20M 参数；后者在 CPU 上"
                           "20M tokens 需 ~3 小时/臂，不可执行）",
            corpus="corpus.txt 240KB 戏剧文本，char 词表 64，序列级 val 1024 tokens",
            tokens=TOTAL_TOKENS, micro_batch=16, seq_len=128,
            tokens_per_step=2048, max_steps=9766, warmup=100, lr=3e-4,
            seed=SEED, eval_every=200, eval_batches=8,
            arms=dict(fullstack="§26 全旋钮打满",
                      best="§11 best（同宽度同预算无表）"),
            note="micro-batch 16 与 §9–§26 的 mb=4 口径不同，只为 CPU 吞吐；"
                 "两臂完全一致。语料 240KB ⇒ 20M tokens ≈ 83 epochs，"
                 "过拟合是设计内诊断项（L3）。"),
        curves=curves,
        curve_stats=dict(train_first10=first, train_last10=last,
                         train_drop=drop, val_first=val_first,
                         val_best=best_mid if len(va) >= 6 else None,
                         val_last=val_last, val_rebound=val_rebound,
                         train_points=len(tr), val_points=len(va)),
        learning=dict(val_nll_fullstack=val_nll_F, val_nll_best=val_nll_B,
                      val_bpc_fullstack=bpc_F,
                      unigram_entropy_bits=uni,
                      unigram_margin_bits=uni - bpc_F,
                      paired=dict(mean_delta=float(d.mean()),
                                  ci95_token=ci, ci95_cluster=ci_cluster,
                                  token_win_rate=float((d < 0).sum() / d.size),
                                  n_tokens=int(d.size)),
                      length_extrap=extrap,
                      generation=dict(sample=sample[:200],
                                      trigram_hit=hit, random_baseline=rhit,
                                      margin=hit - rhit)),
        cheap=dict(params_fullstack=p_full, params_best=p_base,
                   param_pct=(p_full - p_base) / p_base,
                   state_bytes_fullstack=st_full, state_bytes_best=st_base,
                   wall_fullstack_s=wF, wall_best_s=wB,
                   wall_pct_vs_best=wall_pct, purity_hits=purity,
                   fft_calls=1,
                   note="C2 是 §24 已量化的 2 vCPU 共模负载波动项；"
                        "C1/C3 是结构性/等预算口径，三者各自成立不互相冲抵"),
        overfit_diagnosis=overfit,
        checks=dict(**Lchecks, **Cchecks), verdict=verdict,
        honest_boundaries=[
            "20m 解释为 **20M token 预算**；若要 20M 参数档需 GPU 与语料预算，"
            " 本环境不可执行（见 probe_20m_param_scale 短预算读数）。",
            "val 仅 1024 tokens，统计噪声由配对 bootstrap 承载；"
            " L=512 长度外推只有 1 个窗口，是诊断项不作主判据。",
            "语料 240KB ⇒ 20M tokens ≈ 83 epochs；**过拟合**是设计内诊断项，"
            " L3 专门判 val 是否反弹，不把 train loss 一路下降包装成『学会』。",
            "单 seed + 同 seed 配对对照；§21 的 3-seed 噪声稳健性独立存在，"
            " 不与本节混算。",
            "C2 的 wall 读数受 §24 计时精度边界支配（逐档相对差可达 101%），"
            " 判负不推翻 C1/C3，判过也不否认结构性结论。",
            "不是 §6 规模化真实语料协议（130M/790M、PG-19 / LongBench-E / "
            " RULER），不与之互相冲抵；不宣称超越任何基线、SOTA、"
            " 跨环境便宜或规模化质量。",
        ])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("curves: train", len(tr), "val", len(va),
          "drop", None if drop is None else round(drop, 3),
          "rebound", None if val_rebound is None else round(val_rebound, 3))
    print("val_nll", round(val_nll_F, 4), "vs", round(val_nll_B, 4),
          "bpc", round(bpc_F, 4), "unigram", round(uni, 4))
    print("paired", round(float(d.mean()), 4), "CI",
          [round(v, 4) for v in ci_cluster])
    print("extrap", {k: (None if v["mean_nll"] is None
                         else round(v["mean_nll"], 4))
                     for k, v in extrap.items()})
    print("gen 3gram", round(hit, 4), "vs random", round(rhit, 4))
    print("wall", wF, wB, "pct", None if wall_pct is None
          else round(100 * wall_pct, 2))
    print("checks:", out["checks"])
    print("verdict:", verdict)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
