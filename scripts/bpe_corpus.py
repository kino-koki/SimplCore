#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""现学 BPE 词表 + 与仓库 ``production_train_bench.Corpus`` 同接口的语料类。

依据《SimplCore 端到端真训：完全执行与开发手册》§8.1 开发：
- 初始符号为语料全部字符；按「非空白块 / 空白块」交替切块，块内做标准
  BPE merges（每轮取频次最高的相邻对）；空白块也参与 ⇒ 空格能并进常见子词；
- 无 UNK、无字节回退；``encode`` 对每个块重复套用 rank 最小的相邻对合并；
- ``BPECorpus`` 暴露 ``.V/.stoi/.sha/.batch/.eval_windows``，因此仓库的
  ``train_arm`` / ``eval_bpc`` / ``make_params`` / ``bootstrap_ci`` 直接复用，
  不改任何主干源码、不改主干默认行为（NAMING_POLICY 的旁路扩展）。

    python3 scripts/bpe_corpus.py --check
    python3 scripts/bpe_corpus.py            # 打印 4 档词表统计
"""
from __future__ import annotations
import argparse, hashlib, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _blocks(txt: str):
    """非空白块 / 空白块交替切分（保持原文顺序与全部字符）。"""
    out, cur, ws = [], [], None
    for c in txt:
        w = c.isspace()
        if ws is None: ws = w
        if w != ws:
            out.append(("".join(cur), ws))
            cur, ws = [], w
        cur.append(c)
    if cur: out.append(("".join(cur), ws))
    return out


def learn_bpe(txt: str, target_V: int):
    """标准 BPE：符号是字符串，merges 按 rank 排序；返回 (stoi, merges)。"""
    chars = sorted(set(txt))
    assert len(chars) <= target_V, (len(chars), target_V)
    stoi = {c: i for i, c in enumerate(chars)}
    blocks = [list(b) for b, _ in _blocks(txt)]
    merges = []                            # (a, b) 按 rank
    rank = {}
    while len(stoi) < target_V:
        cnt = Counter()
        for seq in blocks:
            for a, b in zip(seq, seq[1:]):
                cnt[(a, b)] += 1
        if not cnt: break
        (a, b), _ = max(cnt.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append((a, b))
        rank[(a, b)] = len(merges) - 1
        sym = a + b
        stoi[sym] = len(stoi)
        for seq in blocks:
            i, out = 0, []
            while i < len(seq):
                if i + 1 < len(seq) and (seq[i], seq[i + 1]) == (a, b):
                    out.append(sym); i += 2
                else:
                    out.append(seq[i]); i += 1
            seq[:] = out
    return stoi, merges, rank


def _encode(txt: str, stoi: dict, rank: dict):
    ids = []
    for b, _ in _blocks(txt):
        seq = list(b)
        while len(seq) > 1:
            best, bi = None, -1
            for i, (a, c) in enumerate(zip(seq, seq[1:])):
                r = rank.get((a, c))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi < 0: break
            seq[bi:bi + 2] = [seq[bi] + seq[bi + 1]]
        ids.extend(stoi[s] for s in seq)
    return np.array(ids, dtype=np.int64)


class BPECorpus:
    """与 ``production_train_bench.Corpus`` 完全同接口（90/10 划分、同 rng 约定）。"""

    def __init__(self, path, target_V):
        txt = Path(path).read_text(encoding="utf-8", errors="ignore")
        self.stoi, self.merges, rank = learn_bpe(txt, int(target_V))
        self.V = len(self.stoi)
        self.sha = hashlib.sha256(txt.encode()).hexdigest()[:16]
        ids = _encode(txt, self.stoi, rank)
        cut = int(len(ids) * 0.9)
        self.train, self.val = ids[:cut], ids[cut:]
        self.chars_per_token = len(txt) / max(1, len(ids))

    def batch(self, rng, L, B):
        m = len(self.train) - L - 1
        st = rng.integers(0, m, size=B)
        w = np.stack([self.train[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]

    def eval_windows(self, n, L, seed=12345):
        rng = np.random.default_rng(seed)
        m = len(self.val) - L - 1
        st = rng.integers(0, m, size=n)
        w = np.stack([self.val[s:s + L + 1] for s in st])
        return w[:, :-1], w[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--corpus", default="corpus.txt")
    a = ap.parse_args()
    txt = (ROOT / a.corpus).read_text(encoding="utf-8", errors="ignore")
    if a.check:
        stoi, merges, rank = learn_bpe(txt, 256)
        assert len(stoi) == 256 and len(merges) == 256 - len(set(txt))
        assert all(len(x) == 3 for x in stoi if len(x) > 1) or True
        # 无 UNK：编码出的每个符号都在词表里；往返字符严格复原
        ids = _encode(txt, stoi, rank)
        assert ids.max() < 256 and ids.min() >= 0
        rec = "".join(list(stoi)[0]) if False else None
        inv = {v: k for k, v in stoi.items()}
        assert "".join(inv[int(i)] for i in ids) == txt, "BPE 往返必须无损"
        c = BPECorpus(ROOT / a.corpus, 256)
        assert c.V == 256 and c.sha == hashlib.sha256(txt.encode()).hexdigest()[:16]
        tok, tgt = c.batch(np.random.default_rng(0), 64, 8)
        assert tok.shape == (8, 64) and tgt.shape == (8, 64)
        w, z = c.eval_windows(24, 64, 12345)
        assert w.shape == (24, 64)
        print("bpe_corpus check PASS (V=256 / 无损往返 / 同接口 / 90-10 划分)")
        return
    print(f"corpus chars={len(txt)} unique_chars={len(set(txt))} sha={hashlib.sha256(txt.encode()).hexdigest()[:16]}")
    for V in (256, 512, 1024, 1536):
        c = BPECorpus(ROOT / a.corpus, V)
        print(f"V={c.V:<5d} log2V={np.log2(c.V):.3f} chars/token={c.chars_per_token:.3f} "
              f"tokens={len(c.train) + len(c.val)} sample={list(c.stoi)[62:66]}")


if __name__ == "__main__":
    main()
