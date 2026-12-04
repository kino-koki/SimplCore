# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""给 SimplUnity 拟合三蜂之间的连接件（词表嵌入空间闭式对齐）.

为什么用嵌入空间而不是深层隐层
------------------------------
深层对齐要三份模型的完整前向、同一批 token 的三套中间激活，单卡要来回换人
（34+18+8.9 GB），时间不在 2 小时预算里。嵌入空间是**唯一能在同一张卡上一次算完**
的共同空间：只读 `embed_tokens`（bf16 保留下来的那张表），不跑前向。

诚实边界：这是**词级**对齐，句子级/指令级语义对齐没有验证。它保证"同一个词在
三个模型的向量里指向相近的方向"，不保证"同一段推理在三边等价"。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from simplcore.swarm.unity import Link  # noqa: E402

SENTS = [
    "北京是中华人民共和国的首都。", "把第三行的数字改成 2026。", "点开设置里的网络选项。",
    "这个函数的作用是把列表反转。", "视频里一个人在桌前敲键盘。", "请用一句话总结这段话。",
    "合同第八条约定三十日内交付。", "今天天气晴朗，适合出门。",
    "机器狗在草地上走了三步。", "屏幕上出现了确认按钮。",
]


def embed_of(dir_: str | Path) -> tuple[torch.Tensor, object]:
    """读 embed_tokens（fp8 目录里它是 bf16）与 tokenizer."""
    from transformers import AutoTokenizer
    d = Path(dir_)
    wmap = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"] \
        if (d / "model.safetensors.index.json").exists() else None
    fn = wmap["model.embed_tokens.weight"] if wmap else "model.safetensors"
    from safetensors.torch import load_file
    sd = load_file(str(d / fn))
    key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in sd else \
        next(k for k in sd if k.endswith("embed_tokens.weight"))
    return sd[key].float(), AutoTokenizer.from_pretrained(str(d), trust_remote_code=True)


def sent_matrix(emb: torch.Tensor, tok, sents: list[str]) -> torch.Tensor:
    rows = []
    for s in sents:
        ids = tok(s, add_special_tokens=False).input_ids
        ids = [i for i in ids if 0 <= i < emb.shape[0]]
        rows.append(emb[ids].mean(0) if ids else torch.zeros(emb.shape[1]))
    return torch.stack(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", default="/home/user/models/Nanbeige4.3-33B-fp8")
    ap.add_argument("--loop", default="/home/user/models/sn9b_sgc")
    ap.add_argument("--gui", default="/home/user/models/gui-owl-1.5-4b")
    ap.add_argument("--out", default="/home/user/models/Nanbeige4.3-33B-sgc/unity")
    ap.add_argument("--ridge", type=float, default=0.1)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)

    if a.dry:
        torch.manual_seed(0)
        A = torch.randn(len(SENTS), 64)
        B = A[:, :32] @ torch.randn(32, 32) * 0.1 + torch.randn(len(SENTS), 32) * 0.01
        lk = Link.fit(A, B, a.ridge)
        print(f"[dry] Link 拟合残差 {lk.residual(A, B):.4f}（直连截断残差 "
              f"{float((A[:, :32] - B).norm() / B.norm()):.4f}）")
        return 0

    pl = {}
    emb_nb, tok_nb = embed_of(a.nb)
    X_nb = sent_matrix(emb_nb, tok_nb, SENTS)
    del emb_nb
    for name, path, other in (("loop-9b", a.loop, "nanbeige-33b"),
                              ("gui-owl-1.5-4b", a.gui, "nanbeige-33b")):
        emb, tok = embed_of(path)
        X = sent_matrix(emb, tok, SENTS)
        del emb
        if X.shape[0] != X_nb.shape[0]:
            raise SystemExit(f"[links] {name} 样本数不一致")
        lk = Link.fit(X_nb, X, a.ridge)
        pl[(other, name)] = lk
        print(f"[links] {other}->{name} 残差 {lk.residual(X_nb, X):.4f}"
              f"（维 {X_nb.shape[1]}→{X.shape[1]}）", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({f"{x}->{y}": {"W": lk.W, "mu_a": lk.mu_a, "mu_b": lk.mu_b}
                for (x, y), lk in pl.items()}, out / "links.pt")
    (out / "links.json").write_text(json.dumps(
        {"pairs": [f"{x}->{y}" for (x, y) in pl],
         "space": "embed_tokens 词表嵌入，句子均值配对",
         "not_verified": "句子级/指令级语义对齐未验证；只保证词级方向一致",
         "sentences": len(SENTS), "ridge": a.ridge}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"[links] 存 {out / 'links.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
