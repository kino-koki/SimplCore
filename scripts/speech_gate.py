# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""会说话闸门：把"模型会不会说话"变成可复现的读数，而不是感觉。

为什么需要这个脚本
------------------
"迁移成功后会说话"是最容易被自欺的一句话：看一眼采样输出觉得"像话"，
换个 seed 就崩；或者只在训练集上背答案。这里把判据固定成五项可计算的量：

1. ``ppl``         —— held-out 困惑度（越低越好，不是训练集）。
2. ``top1``        —— teacher-forced 下一 token 命中率（"预测"能力）。
3. ``unk_ratio``   —— 生成里 ``<unk>`` 的占比（词表外崩溃的直接指标）。
4. ``repeat4``     —— 生成里重复 4-gram 的比例（复读机指标）。
5. ``alpha_ratio`` —— 字母/空格/常用标点的占比（乱码指标）。

以及一个复合判定 ``verdict``：只有 3/4/5 同时达标才算 "readable"。
生成一律**贪心 + 禁 4-gram 重复**（确定性，可复现），prompt 取自 val 窗口。

用法::

    python scripts/speech_gate.py --ckpt runs/distill_ms/student.pt \\
        --vocab data/processed/demo/vocab.json --data-dir data/processed/demo
"""
from __future__ import annotations

import argparse
import json
import math
import os
import unicodedata
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.core.model import SimplCoreModel
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.model.tokenization import CharVocab
from simplcore.core.training.data.dataset import load_split

_ALPHA = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
             "0123456789 \n.,!?;:'\"-")

# 排版字符归一：语料里的弯引号/长破折号/省略号会让 "don’t" 被切成 "don"+"t"，
# 从而把 word_valid 无端压低。归一后再切词，判据才对得上"是不是真词"。
_PUNCT_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2010": "-", "\u2011": "-",
    "\u2026": ".", "\u00a0": " ", "\u2022": "\n", "\u2003": " ",
}


def _norm(text: str) -> str:
    """NFKC + 弯引号/破折号归一到 ASCII，用于统计口径（不改生成本身）。"""
    t = unicodedata.normalize("NFKC", text)
    return "".join(_PUNCT_MAP.get(ch, ch) for ch in t)


def _load(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    return model, cfg


@torch.no_grad()
def _ppl_top1(model, x: torch.Tensor, y: torch.Tensor, batch: int = 8):
    nll, hit, cnt = 0.0, 0.0, 0
    for i in range(0, x.shape[0], batch):
        xb = x[i:i + batch]
        yb = y[i:i + batch]
        lg = model(xb)
        nll += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                     yb.reshape(-1), reduction="sum"))
        hit += float((lg.argmax(-1) == yb).float().sum())
        cnt += int(yb.numel())
    return math.exp(nll / cnt), hit / cnt


def _block_repeats(logits: torch.Tensor, hist: List[int], n: int = 4) -> None:
    """把会形成已出现 4-gram 的候选 token 压到 -inf（确定性、无随机）。"""
    if len(hist) < n - 1:
        return
    prefix = tuple(hist[-(n - 1):])
    seen = set()
    for i in range(len(hist) - n + 1):
        if tuple(hist[i:i + n - 1]) == prefix:
            seen.add(hist[i + n - 1])
    for t in seen:
        logits[t] = float("-inf")


@torch.no_grad()
def _generate(model, prompt: List[int], max_new: int = 80,
              n_block: int = 4) -> List[int]:
    ids = list(prompt)
    for _ in range(max_new):
        lg = model(torch.tensor([ids], dtype=torch.long))[0, -1].float().clone()
        _block_repeats(lg, ids, n_block)
        nxt = int(lg.argmax(-1).item())
        ids.append(nxt)
    return ids


def _ngrams(seq: List[int], n: int) -> List[tuple]:
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def _words(text: str) -> List[str]:
    out, cur = [], []
    for ch in text.lower():
        if "a" <= ch <= "z" or ch == "'":
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


def _ref_vocab(windows: torch.Tensor, vocab: CharVocab,
               limit: int = 4000) -> set:
    """从 held-out 文本建参考词表 —— 生成里有多少"真词"的直接判据。"""
    counts: Dict[str, int] = {}
    for row in windows.tolist():
        for w in _words(_norm(vocab.decode(row))):
            counts[w] = counts.get(w, 0) + 1
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:limit]
    return {w for w, _ in top if len(w) >= 2}


def _text_metrics(gen: List[int], prompt_len: int,
                  vocab: CharVocab, ref: Optional[set] = None
                  ) -> Dict[str, float]:
    body = gen[prompt_len:]
    text = vocab.decode(body) if body else ""
    # 文档分隔符（私用区哨兵）不是乱码：它在语料里就是"段落边界"，渲染成换行
    text = text.replace("\ue000", "\n\n")
    text = _norm(text)
    unk = sum(1 for t in body if t == 0)
    alpha = sum(1 for ch in text if ch in _ALPHA)
    grams = _ngrams(gen, 4)
    repeat = 1.0 - (len(set(grams)) / len(grams)) if grams else 0.0
    words = [w for w in _words(text) if len(w) >= 2]
    valid = (sum(1 for w in words if w in ref) / len(words)) if (words and ref) else 0.0
    return {
        "word_valid": valid,
        "words": len(words),
        "chars": len(body),
        "unk_ratio": unk / max(len(body), 1),
        "alpha_ratio": alpha / max(len(text), 1),
        "repeat4": repeat,
        "text": text,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="会说话闸门")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--split", default="val", choices=("val", "test", "train"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    device = torch.device("cpu")
    model, cfg = _load(args.ckpt, device)
    vocab = CharVocab.load(args.vocab)
    if vocab.size() != cfg.vocab_size:
        print(f"[gate] WARN vocab {vocab.size()} != cfg {cfg.vocab_size}")

    x, y = _windows(args.data_dir, args.split, args.seq_len, args.eval_windows)
    ppl, top1 = _ppl_top1(model, x, y)

    ref = _ref_vocab(x, vocab)
    samples = []
    for i in range(min(args.prompts, x.shape[0])):
        prompt = x[i, :args.prompt_len].tolist()
        gen = _generate(model, prompt, max_new=args.max_new)
        m = _text_metrics(gen, len(prompt), vocab, ref)
        m["prompt"] = _norm(vocab.decode(prompt)).replace("\ue000", "\n")
        samples.append(m)

    agg = {
        "ppl": ppl,
        "top1": top1,
        "unk_ratio": float(np.mean([s["unk_ratio"] for s in samples])),
        "alpha_ratio": float(np.mean([s["alpha_ratio"] for s in samples])),
        "repeat4": float(np.mean([s["repeat4"] for s in samples])),
        "word_valid": float(np.mean([s["word_valid"] for s in samples])),
        "chars": int(np.mean([s["chars"] for s in samples])),
    }
    # 判据必须能抓住"字母合法但不像话"的情况：整词有效率是硬门。
    readable = (agg["unk_ratio"] < 0.05 and agg["alpha_ratio"] > 0.75
                and agg["repeat4"] < 0.20 and agg["word_valid"] > 0.55)
    verdict = "readable" if readable else "not-readable"
    report = {"ckpt": args.ckpt, "split": args.split, "config": {"dim": cfg.dim,
                                            "layers": cfg.num_layers,
                                            "mixer": cfg.mixer,
                                            "multi_scale": bool(
                                                getattr(cfg, "sgc_multi_scale",
                                                        False)),
                                            "scale_groups": int(
                                                getattr(cfg, "sgc_scale_groups",
                                                        1))},
              "metrics": agg, "verdict": verdict, "samples": samples}

    print(f"\n[gate] ckpt={args.ckpt}")
    print(f"[gate] ppl={ppl:.2f} top1={top1:.3f} "
          f"unk={agg['unk_ratio']:.3f} alpha={agg['alpha_ratio']:.3f} "
          f"repeat4={agg['repeat4']:.3f} word={agg['word_valid']:.3f}")
    print(f"[gate] verdict: {verdict}  "
          f"(readable 需 unk<.05, alpha>.75, repeat4<.20, word_valid>.55)")
    for s in samples[:3]:
        print(f"\n  prompt: {s['prompt']!r}\n  cont  : {s['text']!r}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\n[gate] wrote {args.json}")
    return 0


def _windows(root: str, split: str, seq_len: int, limit: int = 0):
    arr = load_split(root, split, seq_len=seq_len + 1)
    x = torch.from_numpy(arr[:, :-1].astype(np.int64))
    y = torch.from_numpy(arr[:, 1:].astype(np.int64))
    if limit:
        x, y = x[:limit], y[:limit]
    return x, y


if __name__ == "__main__":
    raise SystemExit(main())
