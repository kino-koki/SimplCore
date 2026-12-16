# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""omni_train 编排器守护测试：build/train_step 分派、checkpoint 往返、推理入口。

无 torch 时整文件 SKIP。有 torch 时用极小配置跑通 build→一步→save/load→infer，
确认五条可训练通路都能被统一编排，且不引入注意力。
"""
import pytest

torch = pytest.importorskip("torch")

import os
import tempfile

from ..omni_train import (  # noqa: E402
    OmniConfig, OmniTrainer, build_model, build_optimizer,
    save_checkpoint, load_checkpoint, infer, KIND_REGISTRY,
)
from ..purity import audit_purity  # noqa: E402

# 极小配置，保证 CPU 秒级
_TINY = {
    "tts":          {"hidden": 32, "ffn": 64, "depth": 2, "num_bases": 8},
    "duplex":       {"hidden": 32, "ffn": 64, "depth": 2, "num_bases": 8},
    "world":        {"hidden": 32, "depth": 2, "num_bases": 8,
                     "obs_channels": 3, "action_dim": 4},
    "latent_world": {"latent_ch": 4, "hidden": 32, "depth": 2, "num_bases": 8,
                     "action_dim": 4},
    "vocoder":      {"hidden": 32, "depth": 2, "num_bases": 8},
}


def test_registry_five_kinds():
    reg = KIND_REGISTRY or None
    from ..omni_train import _get_registry
    reg = _get_registry()
    for k in ("tts", "duplex", "world", "latent_world", "vocoder"):
        assert k in reg, f"{k} 未在注册表"
        assert len(reg[k]) == 3      # (model_cls, cfg_cls, train_step)


@pytest.mark.parametrize("kind", ["tts", "world", "latent_world", "vocoder"])
def test_build_model_forward(kind):
    m = build_model(kind, _TINY.get(kind, {}))
    assert sum(p.numel() for p in m.parameters()) > 0


def test_unknown_kind_raises():
    with pytest.raises(KeyError):
        build_model("no_such_kind", {})


def test_checkpoint_roundtrip():
    m = build_model("tts", _TINY["tts"])
    opt = build_optimizer(m, OmniConfig(kind="tts"))
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ckpt.pt")
        save_checkpoint(m, opt, 7, OmniConfig(kind="tts"), p)
        assert os.path.exists(p) and os.path.exists(p + ".json")
        step = load_checkpoint(m, p, opt=opt)
        assert step == 7


def test_trainer_runs_one_step_tts():
    from ..omni_data import TTSDataset
    # 造一个极小内存 dataloader
    ds = _MemTTS()
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=2, collate_fn=_MemTTS.collate)
    oc = OmniConfig(kind="tts", dtype="float32", max_steps=2,
                    log_every=1, ckpt_every=0,
                    cfg=_TINY["tts"])
    trainer = OmniTrainer(oc)
    hist = trainer.train(dl, max_steps=2)
    assert trainer.step == 2
    assert isinstance(hist, dict)


def test_infer_dispatch():
    m = build_model("tts", _TINY["tts"])
    mel = infer("tts", m, phonemes=torch.randint(1, 100, (1, 6)))
    assert mel.shape[0] == 1 and mel.shape[1] == 80


def test_purity_all_kinds():
    for kind, overrides in _TINY.items():
        m = build_model(kind, overrides)
        r = audit_purity(m)
        assert r["pure"], f"{kind} 纯度违规: {r['violations']}"


# ---- 极小程序内存数据集（不依赖磁盘/真实音频）----
class _MemTTS:
    def __init__(self, n=4):
        self.n = n
        import torch
        self.data = [{"phonemes": torch.randint(1, 100, (8,)),
                      "durations": torch.randint(1, 4, (8,)),
                      "mel": torch.randn(80, 16),
                      "stop": torch.randint(0, 2, (16,)).float()}
                     for _ in range(n)]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.data[i]

    @staticmethod
    def collate(batch):
        import torch
        T = max(b["phonemes"].shape[0] for b in batch)
        M = max(b["mel"].shape[1] for b in batch)
        ph = torch.zeros(len(batch), T, dtype=torch.long)
        du = torch.zeros(len(batch), T, dtype=torch.long)
        mel = torch.zeros(len(batch), 80, M)
        stop = torch.zeros(len(batch), M)
        for i, b in enumerate(batch):
            ph[i, :b["phonemes"].shape[0]] = b["phonemes"]
            du[i, :b["durations"].shape[0]] = b["durations"]
            mel[i, :, :b["mel"].shape[1]] = b["mel"]
            stop[i, :b["stop"].shape[0]] = b["stop"]
        return {"phonemes": ph, "durations": du, "mel": mel, "stop": stop}
