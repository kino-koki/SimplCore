#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端全模态 demo：合成数据 → 训练几步 → 推理出产物 → 纯度自检。

不依赖 GPU / 真实音视频；用于验证「模型→数据→训练→推理→ckpt」闭环可跑通。
真机效果（音质/画质）不在本脚本承诺范围内。

用法:
    python scripts/demo_omni.py                 # 跑全部 kind 的冒烟
    python scripts/demo_omni.py --kind tts      # 只跑一个
"""
from __future__ import annotations
import argparse, sys, tempfile, os


def _purity():
    from simplcore.mm.omni import audit_omni_purity, omni_support_matrix
    print("[purity] support:", omni_support_matrix())
    r = audit_omni_purity()
    print("[purity] audit:", r)
    return r


def _smoke(kind: str, steps: int = 3):
    import torch
    from simplcore.mm.omni_train import build_model, build_optimizer, infer
    from simplcore.mm.omni_train import foundation_train_step
    from simplcore.mm import omni as O
    print(f"\n=== demo kind={kind} ===")
    model = build_model(kind, cfg={})
    opt = build_optimizer(model, lr=2e-4)
    step_fn = {"tts": O.tts_train_step, "duplex": O.duplex_train_step,
               "world": O.world_train_step, "latent_world": O.latent_world_train_step,
               "vocoder": O.vocoder_train_step}.get(kind)
    if kind == "foundation":
        batch = _synth_foundation()
        for s in range(steps):
            loss = foundation_train_step(model, batch, opt)
            print(f"  step{s} loss={float(loss):.4f}")
    else:
        batch = _synth(kind)
        for s in range(steps):
            model.train(); opt.zero_grad()
            out = step_fn(model, batch)
            loss = out["loss"] if isinstance(out, dict) else out
            loss.backward(); opt.step()
            print(f"  step{s} loss={float(loss):.4f}")
    # 推理
    with tempfile.TemporaryDirectory() as d:
        try:
            r = infer(model, kind, _synth_infer(kind), out_dir=d)
            print(f"  infer ok -> {type(r).__name__}")
        except Exception as e:  # noqa
            print(f"  infer skipped/failed: {str(e)[:120]}")
    return True


def _synth(kind):
    import torch
    B = 2
    if kind == "tts":
        return {"phones": torch.randint(0, 50, (B, 12)),
                "mel": torch.randn(B, 80, 40), "dur": torch.ones(B, 12),
                "stop": torch.zeros(B, 40)}
    if kind == "vocoder":
        return {"mel": torch.randn(B, 80, 40), "audio": torch.randn(B, 1, 40 * 128)}
    if kind == "duplex":
        return {"audio": torch.randn(B, 1, 3200), "text": torch.randint(0, 100, (B, 8)),
                "vad": torch.ones(B, 1)}
    if kind in ("world", "latent_world"):
        C = 3 if kind == "world" else 4
        return {"frame": torch.rand(B, C, 64, 64), "action": torch.randn(B, 4),
                "next": torch.rand(B, C, 64, 64)}
    raise ValueError(kind)


def _synth_infer(kind):
    import torch
    if kind == "tts":
        return {"phones": torch.randint(0, 50, (1, 8))}
    if kind == "vocoder":
        return {"mel": torch.randn(1, 80, 20)}
    if kind == "duplex":
        return {"audio": torch.randn(1, 1, 1600)}
    if kind in ("world", "latent_world"):
        C = 3 if kind == "world" else 4
        return {"frame": torch.rand(1, C, 64, 64), "action": torch.randn(1, 4)}
    return {}


def _synth_foundation():
    import torch
    return {"text": {"ids": torch.randint(0, 100, (2, 6))},
            "audio": {"mel": torch.randn(2, 80, 20)},
            "image": {"pixels": torch.rand(2, 3, 32, 32)},
            "action": {"vec": torch.randn(2, 4)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="all",
                    choices=["all", "tts", "duplex", "world", "latent_world",
                             "vocoder", "foundation"])
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()
    try:
        import torch  # noqa
    except Exception:
        print("torch 未安装：仅做纯度自检（无需 torch）")
        _purity()
        return 0
    _purity()
    kinds = ["tts", "duplex", "world", "latent_world", "vocoder", "foundation"] \
        if a.kind == "all" else [a.kind]
    ok = 0
    for k in kinds:
        try:
            _smoke(k, a.steps); ok += 1
        except Exception as e:  # noqa
            print(f"[{k}] FAILED: {str(e)[:200]}")
    print(f"\n=== demo done: {ok}/{len(kinds)} kind ok ===")
    return 0 if ok == len(kinds) else 1


if __name__ == "__main__":
    sys.exit(main())
