#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态推理命令行入口（SGC 原生，无注意力）.

加载 train_omni.py 训出的 checkpoint，跑一段推理，把输出落到磁盘：

* tts        : 音素 id 序列 → mel (.pt)，可再过 vocoder 出波形
* vocoder    : mel → 波形 (.wav，需 torchaudio；缺则落 .pt)
* duplex     : 一段 log-mel → ASR logits + VAD 概率
* world      : 观测+动作 → 下一观测 latent
* latent_world: latent+动作 → 下一 latent

用法
----
python scripts/infer_omni.py --kind tts --ckpt runs/tts/ckpt_tts_final.pt \
    --phonemes 12,45,67,8 --out out/tts_mel.pt
python scripts/infer_omni.py --kind vocoder --ckpt runs/voc/ckpt_vocoder_final.pt \
    --mel out/tts_mel.pt --out out/speech.wav

纯 SGC：只调 omni_train.infer / omni 模型，不引入任何注意力算子。
"""
from __future__ import annotations

import argparse
import os
import sys


def _load_tensor(path):
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "mel" in obj:
        return obj["mel"]
    if isinstance(obj, dict) and "latent" in obj:
        return obj["latent"]
    if isinstance(obj, dict) and "obs" in obj:
        return obj["obs"]
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="infer_omni",
        description="SimplCore 全模态推理入口（SGC 原生，无注意力）")
    ap.add_argument("--kind", required=True,
                    choices=["tts", "duplex", "world", "latent_world", "vocoder"])
    ap.add_argument("--ckpt", required=True, help="checkpoint 路径(.pt)")
    ap.add_argument("--phonemes", default=None, help="tts: 逗号分隔音素 id")
    ap.add_argument("--mel", default=None, help="vocoder: mel 张量路径(.pt)")
    ap.add_argument("--audio", default=None, help="duplex: log-mel 张量路径(.pt)")
    ap.add_argument("--obs", default=None, help="world: 观测张量路径(.pt)")
    ap.add_argument("--latent", default=None,
                    help="latent_world: latent 张量路径(.pt)")
    ap.add_argument("--actions", default=None, help="动作张量路径(.pt，world 系)")
    ap.add_argument("--out", default="out/omni_out.pt")
    ap.add_argument("--cfg", default=None, nargs="*",
                    help="模型配置覆盖 key=value（须与训练时一致，否则权重对不上）")
    args = ap.parse_args(argv)

    try:
        import torch
        from simplcore.mm.omni_train import (build_model, load_checkpoint,
                                             OmniConfig, infer)
    except Exception as e:
        raise SystemExit(f"[infer_omni] 需要 torch（导入失败）: {e}")

    # 配置须与训练一致；checkpoint 里带 config，优先用它重建
    payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    saved_cfg = {}
    if isinstance(payload, dict) and isinstance(payload.get("config"), dict):
        saved_cfg = payload["config"].get("cfg", {}) or {}
    if args.cfg:
        from scripts.train_omni import _parse_kv
        saved_cfg.update(_parse_kv(args.cfg))
    model = build_model(args.kind, saved_cfg)
    load_checkpoint(model, args.ckpt, opt=None)
    model.eval()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with torch.no_grad():
        if args.kind == "tts":
            if not args.phonemes:
                raise SystemExit("[infer_omni] tts 需要 --phonemes 1,2,3")
            ids = [int(x) for x in args.phonemes.split(",") if x.strip()]
            ph = torch.tensor([ids], dtype=torch.long)
            mel = infer("tts", model, phonemes=ph)
            torch.save({"mel": mel}, args.out)
            print(f"[infer_omni] tts mel → {args.out} shape={tuple(mel.shape)}")
        elif args.kind == "vocoder":
            if not args.mel:
                raise SystemExit("[infer_omni] vocoder 需要 --mel path.pt")
            mel = _load_tensor(args.mel).unsqueeze(0)
            wav = infer("vocoder", model, mel=mel).squeeze(0).cpu()
            try:
                import torchaudio
                torchaudio.save(args.out, wav.unsqueeze(0).cpu(), 16000)
                print(f"[infer_omni] vocoder wav → {args.out}")
            except Exception:
                torch.save({"wave": wav}, args.out)
                print(f"[infer_omni] 无 torchaudio，波形落 .pt → {args.out}")
        elif args.kind == "duplex":
            if not args.audio:
                raise SystemExit("[infer_omni] duplex 需要 --audio path.pt")
            au = _load_tensor(args.audio).unsqueeze(0)
            out = infer("duplex", model, audio=au)
            torch.save({k: v.cpu() for k, v in out.items()}, args.out)
            print(f"[infer_omni] duplex → {args.out}")
        elif args.kind == "world":
            obs = _load_tensor(args.obs).unsqueeze(0)
            act = _load_tensor(args.actions).unsqueeze(0)
            nxt = infer("world", model, obs=obs, actions=act)
            torch.save({"next_obs": nxt}, args.out)
            print(f"[infer_omni] world next_obs → {args.out} "
                  f"shape={tuple(nxt.shape)}")
        elif args.kind == "latent_world":
            lat = _load_tensor(args.latent).unsqueeze(0)
            act = _load_tensor(args.actions).unsqueeze(0)
            nxt = infer("latent_world", model, latent=lat, actions=act)
            torch.save({"next_latent": nxt}, args.out)
            print(f"[infer_omni] latent_world → {args.out} "
                  f"shape={tuple(nxt.shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
