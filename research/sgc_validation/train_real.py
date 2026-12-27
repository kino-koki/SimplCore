"""真训入口（交接包，当前沙盒未执行）。

用法（需 torch + GPU + 打包语料）：

    python train_real.py --data-dir data/processed/demo \
        --config configs/pretrain/general-350m.yaml \
        --seeds 1234 1235 1236 --out runs/realtrain.json

预注册判据见 PREREG_REALTRAIN.md；本脚本只负责产生读数，不判定胜负。
口径隔离：冻结混合器 + 闭式 ridge 的机制对照读数不得与本文件产出互相冲抵。
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from sgc_torch import SGCConfig, SGCModel


def load_packed(data_dir: str):
    """读取 pack_text_corpus.py 产出：*.bin + index.json + vocab.json。"""
    import glob
    import os
    idx = json.load(open(os.path.join(data_dir, "index.json")))
    vocab = json.load(open(os.path.join(data_dir, "vocab.json")))
    files = sorted(glob.glob(os.path.join(data_dir, "*.bin")))
    arrays = [np.fromfile(f, dtype=idx.get("dtype", "uint16")) for f in files]
    return np.concatenate(arrays), vocab, idx


def held_out_bpc(model, tokens, seq_len, device, amp=True):
    """整段 held-out bpc：与 README 的逐窗配对口径一致（窗长 seq_len）。"""
    model.eval()
    bits = []
    with torch.no_grad():
        for s in range(0, len(tokens) - seq_len - 1, seq_len):
            chunk = torch.as_tensor(tokens[s:s + seq_len + 1], dtype=torch.long, device=device)[None]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(chunk[:, :-1])
            z = logits[0].float()
            lp = torch.log_softmax(z, dim=-1)
            bits.append((-lp[torch.arange(seq_len), chunk[0, 1:]] / math.log(2)).cpu().numpy())
    return np.concatenate(bits)


def paired_bootstrap(d, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=np.float64)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {"mean": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p_negative": float((means < 0).mean())}


def train_one(seed, tokens, vocab, cfg, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.vocab_size = len(vocab)
    model = SGCModel(cfg).to(device)

    # 数值约束（E25）：谱态/隐状态 fp32；输入与激活可 bf16
    # PyTorch AMP 只影响算子的输入/输出 dtype，buffer 与 state 保持 fp32
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1,
                            betas=(0.9, 0.95))
    n = len(tokens) - args.seq_len - 1
    tr_end = int(n * 0.9)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    losses = []
    for step in range(args.steps):
        s = int(rng.integers(0, tr_end))
        chunk = torch.as_tensor(tokens[s:s + args.seq_len + 1], dtype=torch.long, device=device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(chunk[:, :-1])
            loss = F.cross_entropy(logits[0].float().reshape(-1, cfg.vocab_size),
                                   chunk[0, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0:
            losses.append(float(loss.detach()))
    eval_tokens = tokens[tr_end:]
    bits = held_out_bpc(model, eval_tokens, args.seq_len, device)
    return {"seed": seed, "final_train_loss": losses[-1] if losses else None,
            "held_out_bpc": float(bits.mean()), "per_token_bits": bits,
            "state_bytes": 2 * cfg.num_bases * cfg.d_model * 4 * cfg.num_layers,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": time.perf_counter() - t0,
            "note": "端到端梯度真训；谱核与旁路可训练，状态转移仍 LTI"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--config", default="configs/pretrain/general-350m.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234, 1235, 1236])
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--out", default="runs/realtrain.json")
    # §1.1 收口后融入（P3 要判的就是这一档；不显式给则逐位回到原 sgc）
    ap.add_argument("--sgc-h-long-enabled", action="store_true")
    ap.add_argument("--sgc-h-long-sgc-blend", type=float, default=None)
    ap.add_argument("--sgc-h-long-local-read-k", type=int, default=None)
    ap.add_argument("--sgc-h-long-local-read-gain", type=float, default=None)
    ap.add_argument("--sgc-h-long-pole-bank-gain", type=float, default=None)
    args = ap.parse_args()

    tokens, vocab, idx = load_packed(args.data_dir)
    cfg = SGCConfig()
    # 规模只由 config 决定（README §4）：这里只做最小映射，不内置规模表
    import re
    txt = open(args.config).read()
    m = re.search(r"d_model:\s*(\d+)", txt)
    if m:
        cfg.d_model = int(m.group(1))
    m = re.search(r"n_layers?:\s*(\d+)", txt)
    if m:
        cfg.num_layers = int(m.group(1))
    # 旋钮来自 YAML（唯一真源）或 CLI 显式覆盖；两台互斥由调用方按预注册选，不自动挑
    def pick(key, cli, default, cast):
        m = re.search(rf"{key}:\s*([^\s#]+)", txt)
        return cast(cli if cli is not None else (m.group(1) if m else default))
    cfg.sgc_h_long_enabled = args.sgc_h_long_enabled or \
        pick("sgc_h_long_enabled", None, "false", lambda s: str(s).lower() in ("true", "1"))
    cfg.sgc_h_long_sgc_blend = pick("sgc_h_long_sgc_blend", args.sgc_h_long_sgc_blend, 0.1, float)
    cfg.sgc_h_long_local_read_k = pick("sgc_h_long_local_read_k", args.sgc_h_long_local_read_k, 4, int)
    cfg.sgc_h_long_local_read_gain = pick("sgc_h_long_local_read_gain", args.sgc_h_long_local_read_gain, 4.0, float)
    cfg.sgc_h_long_pole_bank_gain = pick("sgc_h_long_pole_bank_gain", args.sgc_h_long_pole_bank_gain, 24.0, float)

    rows = [train_one(sd, tokens, vocab, cfg, args) for sd in args.seeds]
    out = {"config": args.config, "data_dir": args.data_dir,
           "seq_len": args.seq_len, "steps": args.steps,
           "sgc_h_long_enabled": cfg.sgc_h_long_enabled,
           "sgc_h_long_sgc_blend": cfg.sgc_h_long_sgc_blend,
           "sgc_h_long_local_read_k": cfg.sgc_h_long_local_read_k,
           "sgc_h_long_local_read_gain": cfg.sgc_h_long_local_read_gain,
           "sgc_h_long_pole_bank_gain": cfg.sgc_h_long_pole_bank_gain,
           "rows": rows,
           "mean_bpc": float(np.mean([r["held_out_bpc"] for r in rows])),
           "prereg": "见 PREREG_REALTRAIN.md；本文件不判定胜负",
           "torch_version": torch.__version__,
           "cuda": torch.cuda.is_available()}
    json.dump({k: v for k, v in out.items() if k != "rows"} |
              {"rows": [{k: v for k, v in r.items() if k != "per_token_bits"} for r in rows]},
              open(args.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out["mean_bpc"], indent=2))


if __name__ == "__main__":
    main()
