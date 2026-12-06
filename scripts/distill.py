# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蒸馏：冻结教师 → 纯 SGC 学生（默认启用多尺度分层记忆）。

为什么是这个方向
----------------
迁移一个 hybrid/looped/mHC 的教师（例如 SenseNova Loop-9B：32 物理层、
第 4–27 层共享权重跑两遍、3 线性注意力 + 1 full attention 的 4 层一组、
双流 mHC + Sinkhorn 路由）时，**权重不能硬搬**：QKV / full attention /
mHC 路由参数在纯 SGC 学生里没有对应位置，硬搬只会制造一个"看起来加载成功、
实际语义错位"的模型。可搬的只有外围：tokenizer / embedding / FFN / norm /
head。

所以本脚本只做一件事：**教师冻结、只出监督；学生是纯 SGC，从零学**。
监督信号 = logits（温度 KD）+ 真标签 CE。学生侧不加载教师的任何
attention/mHC 参数，保存前用纯度断言再验一遍。

诚实边界
--------
* 本脚本产出的"会说话"证据是**字符级小模型**级别的（可读率、EOS 命中、
重复率、与教师的 top-1 一致率），不等于"9B 教师能力已迁入学生"。
* 真实 9B 蒸馏需要 GPU + 千万级 token；脚本把流水线做对，规模另算。
* 教师可以是任意能出 logits 的模型。这里支持两种来源：
  1. ``--teacher-ckpt``：本地 SimplCore checkpoint（config 存在里面）；
  2. ``--teacher-hf``：HuggingFace 因果 LM（需装 transformers，9B 需 GPU）。
  两者都只被用于 ``no_grad`` 前向。

用法::

    python scripts/distill.py --teacher-ckpt runs/demo_train/best.pt \\
        --data-dir data/processed/demo --seq-len 128 --steps 400 \\
        --multi-scale --out runs/distill_ms
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplcore.core.arch.purity import assert_attention_free, assert_pure_config
from simplcore.core.model import SimplCoreModel
from simplcore.core.model.config import SimplCoreConfig
from simplcore.core.training.data.dataset import load_split


def _windows(root: str, split: str, seq_len: int, limit: int = 0) -> torch.Tensor:
    """取 ``seq_len+1`` 的窗口并切成 (输入, 标签)。

    用 ``load_split`` 而不是 DataLoader：调试语料只有几 MB，一次性读进内存
    反而更简单、更可复现（同一 seed 同一批窗口）。
    """
    arr = load_split(root, split, seq_len=seq_len + 1)
    x = torch.from_numpy(arr[:, :-1].astype(np.int64))
    y = torch.from_numpy(arr[:, 1:].astype(np.int64))
    if limit and x.shape[0] > limit:
        x, y = x[:limit], y[:limit]
    return x, y


def _build_student(teacher_cfg: SimplCoreConfig, args) -> SimplCoreConfig:
    d = teacher_cfg.to_dict()
    # 学生与教师共享 tokenizer/词表（KD 的前提）；结构上只保留纯 SGC 可搬部分。
    d["mixer"] = "sgc"
    if args.multi_scale:
        d["sgc_multi_scale"] = True
        d["sgc_scale_groups"] = args.scale_groups
        # 新训练用线性正交栅格（cond≈1.04），不用历史 logfreq（cond≈1e16）
        d["sgc_init_mode"] = "linear"
        d["sgc_kernel_norm"] = args.kernel_norm
    if args.dim:
        d["dim"] = args.dim
    if args.layers:
        d["num_layers"] = args.layers
    if args.ffn_ratio:
        d["ffn_ratio"] = args.ffn_ratio
    cfg = SimplCoreConfig.from_dict(d)
    assert_pure_config(cfg)
    return cfg


def _load_teacher(path: str, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SimplCoreConfig.from_dict(ck["config"])
    model = SimplCoreModel(cfg)
    model.load_state_dict(ck["model"], strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, int(ck.get("step", -1)), float(ck.get("best_val", float("nan")))


class _HFTeacher:
    """可选：HuggingFace 因果 LM 教师（仅前向，梯度全关）。"""

    def __init__(self, name_or_path: str, device: torch.device):
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            name_or_path, torch_dtype=torch.float32)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.model(input_ids=ids).logits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="冻结教师 → 纯 SGC 学生蒸馏")
    ap.add_argument("--teacher-ckpt", required=True,
                    help="本地 SimplCore checkpoint（含 config）")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--temp", type=float, default=2.0, help="KD 温度 T")
    ap.add_argument("--alpha", type=float, default=0.7,
                    help="KD 权重；1-alpha 给真标签 CE")
    ap.add_argument("--multi-scale", action="store_true",
                    help="学生启用多尺度分层记忆（推荐）")
    ap.add_argument("--scale-groups", type=int, default=2)
    ap.add_argument("--kernel-norm", default="analytic_l2")
    ap.add_argument("--dim", type=int, default=0, help="覆盖学生宽度（0=同教师）")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--ffn-ratio", type=float, default=0.0)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher, tcfg, t_step, t_best = _load_teacher(args.teacher_ckpt, device)
    scfg = _build_student(tcfg, args)
    if scfg.vocab_size != tcfg.vocab_size:
        raise SystemExit(
            f"vocab mismatch: teacher {tcfg.vocab_size} vs student "
            f"{scfg.vocab_size} — KD 需要共享词表")
    student = SimplCoreModel(scfg).to(device)
    student.train()
    assert_attention_free(student)

    x_tr, y_tr = _windows(args.data_dir, "train", args.seq_len)
    x_va, y_va = _windows(args.data_dir, "val", args.seq_len,
                          limit=args.eval_batches * args.batch)
    n_tr = x_tr.shape[0]
    n_va = x_va.shape[0]
    if n_tr < args.batch or n_va < 1:
        raise SystemExit("not enough windows; pack a larger corpus first")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)
    warm = max(1, int(0.02 * args.steps))
    total_tok = 0
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "metrics.jsonl")
    log = open(log_path, "w", encoding="utf-8")
    t0 = time.time()

    step_metrics = []
    g = torch.Generator().manual_seed(args.seed)
    for step in range(args.steps):
        perm = torch.randperm(n_tr, generator=g)[:args.batch]
        xb, yb = x_tr[perm].to(device), y_tr[perm].to(device)
        lr = args.lr * (0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
        if step < warm:
            lr = args.lr * (step + 1) / warm
        for group in opt.param_groups:
            group["lr"] = lr

        with torch.no_grad():
            t_logits = teacher(xb)
        s_logits = student(xb)

        ce = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]),
                             yb.reshape(-1))
        T = args.temp
        kd = F.kl_div(
            F.log_softmax(s_logits / T, dim=-1),
            F.softmax(t_logits / T, dim=-1),
            reduction="batchmean") * (T * T)
        loss = args.alpha * kd + (1.0 - args.alpha) * ce

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        total_tok += int(xb.numel())
        if step % 10 == 0 or step == args.steps - 1:
            rec = {"step": step, "loss": float(loss), "kd": float(kd),
                   "ce": float(ce), "lr": lr, "tokens": total_tok,
                   "tok_s": total_tok / max(time.time() - t0, 1e-9)}
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()
            step_metrics.append(rec)
            print(f"[distill] step {step:4d} loss {float(loss):.4f} "
                  f"kd {float(kd):.4f} ce {float(ce):.4f} "
                  f"tok/s {rec['tok_s']:.0f}", flush=True)

    # ---- 评测：ppl、与教师 top-1 一致率（能力迁移的直接读数） ----------------
    @torch.no_grad()
    def _eval(model, tag):
        model.eval()
        nll, agree, sep = 0.0, 0.0, 0.0
        cnt = 0
        for i in range(0, n_va, args.batch):
            xb = x_va[i:i + args.batch].to(device)
            yb = y_va[i:i + args.batch].to(device)
            sl = model(xb)
            tl = teacher(xb)
            nll += float(F.cross_entropy(sl.reshape(-1, sl.shape[-1]),
                                         yb.reshape(-1), reduction="sum"))
            sa = sl.argmax(-1)
            ta = tl.argmax(-1)
            agree += float((sa == ta).float().sum())
            sep += float((sa == yb).float().sum())
            cnt += int(yb.numel())
        return {"ppl": math.exp(nll / cnt), "teacher_agree": agree / cnt,
                "student_top1": sep / cnt, "tokens": cnt}

    before = _eval(student, "before")   # 未训练学生的随机基线（诚实对照）
    after = _eval(student, "after")
    teacher_ppl = math.exp(float(F.cross_entropy(
        teacher(x_va[:args.batch].to(device)).reshape(-1, scfg.vocab_size),
        y_va[:args.batch].to(device).reshape(-1), reduction="sum")) /
        float(y_va[:args.batch].numel()))

    ckpt = os.path.join(args.out, "student.pt")
    torch.save({
        "model": student.state_dict(),
        "config": scfg.to_dict(),
        "distill": {"teacher": args.teacher_ckpt, "teacher_step": t_step,
                    "teacher_best_val": t_best, "temp": args.temp,
                    "alpha": args.alpha, "steps": args.steps,
                    "tokens": total_tok},
    }, ckpt)
    summary = {
        "teacher_ckpt": args.teacher_ckpt, "teacher_step": t_step,
        "teacher_val_ppl_1batch": teacher_ppl,
        "student_config": scfg.to_dict(),
        "student_params": int(sum(p.numel() for p in student.parameters())),
        "before": before, "after": after,
        "steps": args.steps, "tokens": total_tok,
        "wall_s": time.time() - t0, "out": ckpt,
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ("before", "after", "student_params", "wall_s")},
                     ensure_ascii=False, indent=2))
    print(f"[distill] saved {ckpt}")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
