#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态统一训练命令行入口（SGC 原生，无注意力）.

把 simplcore.mm.omni_train 的 OmniTrainer 包成一条命令，五条可训练通路
（tts / duplex / world / latent_world / vocoder）共用一个入口。image/video
走 mm.dit + mm.train（flow-matching），不在此重复。

用法示例
--------
# 造一份合成小数据（冒烟，不通真实音频/视频）
python scripts/train_omni.py --kind tts --synthetic --max-steps 50 --out-dir runs/tts_demo

# 挂真实数据集（omni_data.py 的 Dataset；--data-dir 指向预处理目录）
python scripts/train_omni.py --kind tts --data-dir data/omni/tts --max-steps 5000 \
    --lr 2e-4 --dtype bfloat16 --out-dir runs/tts

# 覆盖模型配置（透传给 Config 类）
python scripts/train_omni.py --kind world --synthetic --cfg hidden=128,depth=4,num_bases=16

纯 SGC：本脚本只调度 omni_train / omni / omni_data，不引入任何注意力算子。
无 torch 时给出清晰报错而非静默崩。
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _parse_kv(pairs):
    """把 ['k=v', 'k2=v2'] 解析成 dict，值做轻量类型推断。"""
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise ValueError(f"--cfg 项需为 key=value，得到: {p}")
        k, v = p.split("=", 1)
        out[k] = _coerce(v)
    return out


def _coerce(v):
    """字符串→bool/int/float，尽量贴合 dataclass 字段类型。"""
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _build_synthetic(kind, cfg, device, n=8):
    """造一份极小合成数据集，冒烟用（不用于质量结论）。返回 (dataset, collate)。"""
    from torch.utils.data import Dataset
    import torch

    hidden = int(cfg.get("hidden", 32))

    class _Syn(Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            g = torch.Generator().manual_seed(i)
            if kind == "tts":
                T = 10 + (i % 5)
                return {"phonemes": torch.randint(1, 200, (T,), generator=g),
                        "durations": torch.randint(1, 4, (T,), generator=g),
                        "mel": torch.randn(80, 4 * T, generator=g),
                        "stop": torch.randint(0, 2, (4 * T,), generator=g).float()}
            if kind == "vocoder":
                return {"mel": torch.randn(80, 100, generator=g),
                        "wave": torch.randn(12800, generator=g)}
            if kind == "duplex":
                T = 40 + (i % 10)
                return {"audio": torch.randn(80, T, generator=g),
                        "asr_targets": torch.randint(1, 50, (4,), generator=g),
                        "vad": torch.randint(0, 2, (T,), generator=g).float(),
                        "phonemes": torch.randint(1, 100, (6,), generator=g),
                        "durations": torch.randint(1, 4, (6,), generator=g),
                        "talk_mel": torch.randn(80, 12, generator=g)}
            if kind == "world":
                return {"obs": torch.randn(3, 4, 8, 8, generator=g),
                        "actions": torch.randn(4, 4, generator=g)}
            if kind == "foundation":
                return _build_synthetic_foundation(cfg, n)
            if kind == "latent_world":
                return {"latent": torch.randn(4, 6, 6, generator=g),
                        "actions": torch.randn(4, 4, generator=g)}
            raise KeyError(kind)

    def collate(batch):
        keys = batch[0].keys()
        out = {}
        for k in keys:
            vals = [b[k] for b in batch]
            if k in ("phonemes", "durations", "asr_targets", "stop"):
                # 变长：pad 到最长
                maxlen = max(v.shape[-1] for v in vals)
                pad = torch.zeros(len(vals), maxlen, dtype=vals[0].dtype) \
                    if vals[0].dim() == 1 else torch.zeros(
                    len(vals), vals[0].shape[0], maxlen, dtype=vals[0].dtype)
                for j, v in enumerate(vals):
                    if v.dim() == 1:
                        pad[j, :v.shape[-1]] = v
                    else:
                        pad[j, :, :v.shape[-1]] = v
                out[k] = pad
            else:
                out[k] = torch.stack(vals, dim=0)
        return out

    return _Syn(), collate


def _build_synthetic_foundation(cfg, n):
    """foundation：一个 batch 里混合多种模态（嵌套 dict），走共享 SGC 骨干。"""
    import torch as _t
    D = int(cfg.get("dim", 32))
    vocab = int(cfg.get("vocab", 50))
    ds = [_t.randint(0, vocab, (_t.randint(4, 8).item(),)) for _ in range(n)]
    def collate(items):
        B = len(items)
        def pad_seq(t):
            T = max(x.shape[0] for x in t)
            out = t.new_zeros(len(t), T)
            for i, x in enumerate(t): out[i, :x.shape[0]] = x
            return out
        txt = pad_seq(items)
        return {
            "text": {"x": txt[:, :-1], "target": txt[:, 1:]},
            "audio": {"x": _t.randn(B, 8, 80), "target": _t.randn(B, 8, 80)},
            "image": {"x": _t.randn(B, 3, 16, 16), "target": _t.randn(B, 3, 16, 16)},
            "video": {"x": _t.randn(B, 3, 3, 16, 16), "target": _t.randn(B, 3, 3, 16, 16)},
            "action": {"x": _t.randn(B, 4, 7), "target": _t.randn(B, 4, 7)},
        }
    return ds, collate

def _build_real(kind, data_dir):
    """挂真实数据：优先用 omni_data.py 的 Dataset；缺失则清晰报错。"""
    from simplcore.mm import omni_data
    name = {"tts": "TTSDataset", "duplex": "DuplexDataset",
            "world": "WorldModelDataset"}.get(kind)
    if name is None or not hasattr(omni_data, name):
        raise SystemExit(
            f"[train_omni] kind={kind} 暂无真实 Dataset（omni_data.{name} 未实现）；"
            f"可用 --synthetic 冒烟，或先在 omni_data.py 补 {name}")
    ds = getattr(omni_data, name)(data_dir)
    collate = getattr(omni_data, name.replace("Dataset", "Collate"),
                       getattr(omni_data, "default_collate", None))
    return ds, collate


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="train_omni",
        description="SimplCore 全模态统一训练入口（SGC 原生，无注意力）")
    ap.add_argument("--kind", required=True,
                    choices=["tts", "duplex", "world", "latent_world", "vocoder", "foundation"],
                    help="训练哪条通路")
    ap.add_argument("--data-dir", default=None,
                    help="真实数据目录（omni_data Dataset）")
    ap.add_argument("--synthetic", action="store_true",
                    help="用合成小数据冒烟（不用于质量结论）")
    ap.add_argument("--cfg", default=None, nargs="*",
                    help="模型配置覆盖，key=value 可多个，如 hidden=128,depth=4")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float32"])
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--ckpt-every", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", default="runs/omni")
    ap.add_argument("--resume", default=None, help="续训 checkpoint 路径")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    try:
        import torch
        from torch.utils.data import DataLoader
        from simplcore.mm.omni_train import OmniConfig, OmniTrainer, load_checkpoint
    except Exception as e:  # 无 torch 等
        raise SystemExit(
            f"[train_omni] 需要 torch（未安装或导入失败）: {e}\n"
            f"本脚本只做调度，请在有 torch 的环境运行。")

    torch.manual_seed(args.seed)
    cfg_overrides = _parse_kv(args.cfg) if args.cfg else {}

    if args.synthetic or not args.data_dir:
        if not args.synthetic:
            print("[train_omni] 未给 --data-dir，自动用 --synthetic 冒烟数据")
        ds, collate = _build_synthetic(args.kind, cfg_overrides,
                                       torch.device("cpu"))
    else:
        ds, collate = _build_real(args.kind, args.data_dir)

    loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                        num_workers=args.num_workers,
                        collate_fn=collate, drop_last=True)
    oc = OmniConfig(kind=args.kind, cfg=cfg_overrides, lr=args.lr,
                    weight_decay=args.weight_decay, grad_clip=args.grad_clip,
                    dtype=args.dtype, max_steps=args.max_steps,
                    log_every=args.log_every, ckpt_every=args.ckpt_every,
                    out_dir=args.out_dir)
    trainer = OmniTrainer(oc)
    if args.resume:
        load_checkpoint(trainer.model, args.resume, opt=trainer.opt)
        print(f"[train_omni] 续训自 {args.resume}")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "omni_args.json"), "w",
              encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"[train_omni] kind={args.kind} dtype={args.dtype} "
          f"steps={args.max_steps} batch={args.batch} → {args.out_dir}")
    final = trainer.train(loader)
    print("[train_omni] 完成，末步统计:", final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
