# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""身份"写进权重"的最小可证实验（CPU，几分钟）.

要回答的问题不是"模型会不会说这句身份"，而是：

    **在没见过的句式、甚至没见过的语言上，它还能不能把事实说对？**

如果能，说明事实被绑到了内部表征上；如果只能复述训练句，那换个问法就崩。

做法：
* 模型是**本架构**（SGC 谱全局卷积，零注意力）的极小版：dim 96、2 层、
  字符级词表。不是拿别的模型凑数——否则证明的不是我们的架构。
* 数据用 ``identity.corpus`` 的 train 划分（每种语言 45 条），评测用
  **留出答句框架**的 eval 划分（每种语言 30 条，句式训练时从未出现）。
* 两种设置：
  A. 12 语言都训练 → 评测看"换句式还认不认"；
  B. 只训练 9 语言，把 ja/ru/ar 整族留出 → 评测看"没学过的语言能不能
     把事实说出来"（真绑定会跨语言迁移，纯背诵会彻底失效）。
* 对照组：同模型**不训练**直接解码，证明分数不是解码器自带的。

产出：``data/identity/tiny_proof.json`` + 屏幕摘要。
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from simplcore.core.arch.sgc import SpectralGlobalConv

from .corpus import build_items
from .eval import check_answer

PAD, BOS = "\u0000", "\u0001"
HOLDOUT_LANGS = ("ja", "ru", "ar")


# ----------------------------------------------------------------- 模型

class Block(nn.Module):
    """pre-norm + SGC mixer + pre-norm + FFN。零注意力。"""

    def __init__(self, dim: int, num_bases: int = 16, ffn: int = 192) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(dim)
        self.mix = SpectralGlobalConv(dim, num_bases=num_bases, local_kernel=4,
                                      content_gate=True, kernel_norm="analytic_l2",
                                      init_mode="linear")
        self.n2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mix(self.n1(x))
        return x + self.ff(self.n2(x))


class TinySGCLM(nn.Module):
    def __init__(self, vocab: int, dim: int = 96, layers: int = 2,
                 max_len: int = 224, num_bases: int = 16) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.blocks = nn.ModuleList([Block(dim, num_bases) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.max_len = max_len

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ----------------------------------------------------------------- 数据

def build_vocab(items: Sequence) -> Tuple[Dict[str, int], List[str]]:
    chars = {PAD, BOS}
    for it in items:
        for m in it.messages:
            chars |= set(m["content"])
    # 模板用的结构性字符必须进词表，否则 encode 会在 'Q' / ':' 上报 KeyError
    chars |= set("Q: \nA: ")
    vocab = sorted(chars)
    return {c: i for i, c in enumerate(vocab)}, vocab


def encode(it, stoi: Dict[str, int], max_len: int) -> Tuple[List[int], List[int]]:
    q, a = it.messages[0]["content"], it.messages[1]["content"]
    prompt, ans = f"Q: {q}\nA: ", a + "\n"
    ids = [stoi[BOS]] + [stoi[c] for c in prompt + ans]
    lab = [-100] * (1 + len(prompt)) + [stoi[c] for c in ans]
    ids, lab = ids[:max_len], lab[:max_len]
    pad = max_len - len(ids)
    return ids + [stoi[PAD]] * pad, lab + [-100] * pad


def batches(items, stoi, max_len, bs, shuffle=True):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), bs):
        chunk = [items[j] for j in order[i:i + bs]]
        xs, ys = [], []
        for it in chunk:
            x, y = encode(it, stoi, max_len)
            xs.append(x)
            ys.append(y)
        yield (torch.tensor(xs, dtype=torch.long),
               torch.tensor(ys, dtype=torch.long))


# ----------------------------------------------------------------- 训练/解码

def train(model, items, stoi, max_len=224, epochs=30, bs=32, lr=3e-3,
          seed=0) -> List[float]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    model.train()
    for ep in range(epochs):
        tot, n = 0.0, 0
        for x, y in batches(items, stoi, max_len, bs):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss)
            n += 1
        sched.step()
        hist.append(tot / max(1, n))
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"  epoch {ep+1}/{epochs} loss={hist[-1]:.4f}", flush=True)
    return hist


@torch.no_grad()
def generate(model, prompts: Sequence[str], stoi, itos, max_new: int = 64,
             bs: int = 32) -> List[str]:
    model.eval()
    out: List[str] = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        ids = [[stoi[BOS]] + [stoi[c] for c in f"Q: {p}\nA: "] for p in chunk]
        T = max(len(x) for x in ids)
        cur = torch.tensor([[stoi[PAD]] * (T - len(x)) + x for x in ids],
                           dtype=torch.long)          # 左侧补齐，末尾永远是真 token
        lens = [len(x) for x in ids]
        done = [False] * len(chunk)
        texts = [""] * len(chunk)
        for _ in range(max_new):
            logits = model(cur)[:, -1]
            nxt = logits.argmax(-1)
            for b, t in enumerate(nxt.tolist()):
                if done[b]:
                    continue
                ch = itos[t]
                if ch == "\n":
                    done[b] = True
                    continue
                texts[b] += ch
            if all(done):
                break
            cur = torch.cat([cur, nxt[:, None]], dim=1)
            if cur.shape[1] > model.max_len:
                cur = cur[:, -model.max_len:]
        out.extend(texts)
    return out


# ----------------------------------------------------------------- 评测

def score(preds: Sequence[str], items: Sequence, train_answers: Dict[str, List[str]]
          ) -> Dict[str, object]:
    per: Dict[str, Dict[str, float]] = {}
    for text, it in zip(preds, items):
        lang = it.lang
        c = check_answer(text, lang, train_answers.get(lang, []),
                         verbatim_limit=0.60)
        ref = set(it.answer)
        got = set(text)
        f1 = 2 * len(ref & got) / max(1, len(ref) + len(got))
        row = per.setdefault(lang, {"n": 0, "ok": 0, "f1": 0.0, "vb": 0.0})
        row["n"] += 1
        row["ok"] += int(c.ok)
        row["f1"] += f1
        row["vb"] = max(row["vb"], c.verbatim)
    for v in per.values():
        v["rate"] = round(v["ok"] / max(1, v["n"]), 3)
        v["f1"] = round(v["f1"] / max(1, v["n"]), 3)
    rates = [v["rate"] for v in per.values()]
    return {"per_lang": per,
            "overall_rate": round(sum(v["ok"] for v in per.values())
                                  / max(1, sum(v["n"] for v in per.values())), 3),
            "mean_lang_rate": round(sum(rates) / max(1, len(rates)), 3),
            "min_lang_rate": round(min(rates) if rates else 0.0, 3)}


def run(langs_train: Sequence[str], langs_eval: Sequence[str], tag: str,
        epochs: int = 30, max_len: int = 224, seed: int = 0) -> Dict[str, object]:
    train_items = [it for l in langs_train for it in build_items(l, seed)
                   if it.split == "train"]
    eval_items = [it for l in langs_eval for it in build_items(l, seed)
                  if it.split == "eval"]
    stoi, itos = build_vocab(train_items + eval_items)
    model = TinySGCLM(len(stoi), dim=96, layers=2, max_len=max_len)
    train_answers: Dict[str, List[str]] = {}
    for it in train_items:
        train_answers.setdefault(it.lang, []).append(it.answer)

    prompts = [it.prompt for it in eval_items]
    # 对照：未训练
    base_preds = generate(model, prompts, stoi, itos)
    base = score(base_preds, eval_items, train_answers)
    t0 = time.perf_counter()
    hist = train(model, train_items, stoi, max_len=max_len, epochs=epochs)
    train_s = time.perf_counter() - t0
    preds = generate(model, prompts, stoi, itos)
    trained = score(preds, eval_items, train_answers)
    return {"tag": tag, "params": model.n_params(),
            "train_items": len(train_items), "eval_items": len(eval_items),
            "epochs": epochs, "train_seconds": round(train_s, 1),
            "final_loss": round(hist[-1], 4) if hist else None,
            "untrained": base, "trained": trained,
            "samples": [{"lang": it.lang, "q": it.prompt, "gold": it.answer,
                         "pred": p} for it, p in list(zip(eval_items, preds))[:6]]}


def main() -> None:
    os.makedirs("data/identity", exist_ok=True)
    all_langs = [l for l in ("zh", "en", "ja", "ko", "es", "fr", "de", "ru", "ar",
                            "pt", "vi", "id")]
    seen = [l for l in all_langs if l not in HOLDOUT_LANGS]
    out = {"config": {"dim": 96, "layers": 2, "arch": "SGC zero-attention",
                      "holdout_langs": list(HOLDOUT_LANGS)}}
    a = run(all_langs, all_langs, "A_all12_heldout_templates")
    out["A"] = a
    b = run(seen, list(HOLDOUT_LANGS), "B_crosslingual_unseen_langs")
    out["B"] = b
    path = "data/identity/tiny_proof.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    for key, label in (("A", "A 全 12 语言训练 / 留出句式"),
                       ("B", "B 9 语言训练 / 3 语言未见")):
        r = out[key]
        print(f"\n== {label} ==  params={r['params']:,} "
              f"train={r['train_items']} eval={r['eval_items']} "
              f"loss={r['final_loss']} {r['train_seconds']}s")
        print(f"   untrained : overall={r['untrained']['overall_rate']} "
              f"mean_lang={r['untrained']['mean_lang_rate']}")
        print(f"   trained   : overall={r['trained']['overall_rate']} "
              f"mean_lang={r['trained']['mean_lang_rate']} "
              f"min_lang={r['trained']['min_lang_rate']}")
    print("\nsamples (A):")
    for s in out["A"]["samples"][:4]:
        print(f"  [{s['lang']}] Q={s['q']}\n    pred={s['pred']!r}")
    print(f"\nwritten -> {path}")


if __name__ == "__main__":
    main()
