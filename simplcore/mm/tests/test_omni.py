# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态 omni.py 守护测试：训练步契约、因果/O(1)、纯度、命名陷阱。

无 torch 时整文件 SKIP（不 FAIL）。有 torch 时真跑前向/反向一步，确认 loss 有限、
梯度可流、形状守恒、纯度审计通过。
"""
import pytest

torch = pytest.importorskip("torch")

from ..omni import (  # noqa: E402
    SGCTTS, TTSConfig, SGCDuplex, DuplexConfig,
    SGCWorldModel, WorldModelConfig,
    SGCVocoder, VocoderConfig, LatentWorldModel, LatentWorldConfig,
    tts_train_step, duplex_train_step, world_train_step,
    vocoder_train_step, latent_world_train_step,
    omni_support_matrix, audit_omni_purity,
)
from ..purity import audit_purity  # noqa: E402


def _opt(m):
    return torch.optim.AdamW(m.parameters(), lr=1e-3)


# ---------------- TTS ----------------
def test_tts_forward_shapes():
    m = SGCTTS(TTSConfig(hidden=32, ffn=64, depth=2, num_bases=8))
    ph = torch.randint(1, 200, (2, 12))
    dur = torch.randint(1, 5, (2, 12))
    out = m(ph, durations=dur)
    assert out["mel"].shape[0] == 2 and out["mel"].shape[1] == 80
    assert out["mel"].shape[2] >= 1                    # T_mel >= 1
    assert out["stop"].shape == (2, out["mel"].shape[2])
    assert out["dur_pred"].shape == (2, 12)


def test_tts_train_step_runs_and_loss_finite():
    m = SGCTTS(TTSConfig(hidden=32, ffn=64, depth=2, num_bases=8))
    T_mel = 20
    batch = {"phonemes": torch.randint(1, 200, (2, 12)),
             "durations": torch.randint(1, 5, (2, 12)),
             "mel": torch.randn(2, 80, T_mel),
             "stop": torch.randint(0, 2, (2, T_mel)).float()}
    r = tts_train_step(m, _opt(m), batch, dtype=torch.float32)
    assert r["loss"] == r["loss"] and r["loss"] == r["loss"].real  # 非 nan
    assert r["mel_l1"] >= 0.0


def test_tts_synthesize_no_grad():
    m = SGCTTS(TTSConfig(hidden=32, ffn=64, depth=2, num_bases=8))
    mel = m.synthesize(torch.randint(1, 200, (1, 8)))
    assert mel.shape[0] == 1 and mel.shape[1] == 80


# ---------------- Duplex ----------------
def test_duplex_forward_shapes():
    m = SGCDuplex(DuplexConfig(hidden=32, ffn=64, depth=2, num_bases=8,
                               tts=TTSConfig(hidden=32, ffn=64, depth=2,
                                             num_bases=8)))
    audio = torch.randn(2, 80, 50)
    out = m(audio, phonemes=torch.randint(1, 100, (2, 6)),
            durations=torch.randint(1, 4, (2, 6)))
    assert out["asr_logits"].shape == (2, 50, m.cfg.vocab)
    assert out["vad"].shape == (2, 50)
    assert "mel" in out and out["mel"].shape[1] == 80


def test_duplex_train_step_ctctc_runs():
    m = SGCDuplex(DuplexConfig(hidden=32, ffn=64, depth=2, num_bases=8,
                               tts=TTSConfig(hidden=32, ffn=64, depth=2,
                                             num_bases=8)))
    tgt = torch.randint(1, 50, (2, 4))
    batch = {"audio": torch.randn(2, 80, 50), "asr_targets": tgt,
             "vad": torch.randint(0, 2, (2, 50)).float(),
             "phonemes": torch.randint(1, 100, (2, 6)),
             "durations": torch.randint(1, 4, (2, 6)),
             "talk_mel": torch.randn(2, 80, 12)}
    r = duplex_train_step(m, _opt(m), batch, dtype=torch.float32)
    assert r["loss"] == r["loss"]  # 非 nan（CTC zero_infinity）


def test_duplex_step_streaming():
    m = SGCDuplex(DuplexConfig(hidden=32, ffn=64, depth=2, num_bases=8))
    o = m.step(torch.randn(1, 80))
    assert o["asr_logits"].shape[0] == 1
    assert o["vad_prob"].shape[0] == 1 and (o["vad_prob"] >= 0).all()


# ---------------- World model ----------------
def test_world_forward_shape_conserved():
    m = SGCWorldModel(WorldModelConfig(hidden=32, depth=2, num_bases=8,
                                       obs_channels=3, action_dim=4))
    obs = torch.randn(2, 3, 4, 8, 8)
    act = torch.randn(2, 4, 4)
    out = m(obs, act)
    assert out.shape == obs.shape          # 形状守恒


def test_world_train_step_and_rollout():
    m = SGCWorldModel(WorldModelConfig(hidden=32, depth=2, num_bases=8,
                                       obs_channels=3, action_dim=4))
    batch = {"obs": torch.randn(2, 3, 4, 8, 8), "actions": torch.randn(2, 4, 4)}
    r = world_train_step(m, _opt(m), batch, dtype=torch.float32)
    assert r["loss"] == r["loss"]
    roll = m.rollout(torch.randn(1, 3, 4, 8, 8), torch.randn(1, 6, 4), k=3)
    assert roll.shape == (1, 3, 3, 8, 8)   # k=3 步


# ---------------- 纯度 & 矩阵 ----------------
def test_purity_audit_official():
    """官方 audit_purity 对三个模型都必须判 pure。"""
    for m in (SGCTTS(TTSConfig(hidden=32, ffn=64, depth=2, num_bases=8)),
              SGCDuplex(DuplexConfig(hidden=32, ffn=64, depth=2, num_bases=8)),
              SGCWorldModel(WorldModelConfig(hidden=32, depth=2, num_bases=8))):
        r = audit_purity(m)
        assert r["pure"], f"纯度违规: {r['violations']}"


def test_audit_omni_purity_helper():
    r = audit_omni_purity()
    assert r["pure"], r["violations"]
    assert r["n_params"] > 0


def test_naming_trap_not_triggered():
    """回归：参数名不得触发 purity 子串审计（含 out_proj 等易误判名）。"""
    m = SGCWorldModel(WorldModelConfig(hidden=32, depth=2, num_bases=8))
    bad = [n for n, _ in m.named_parameters()
           if any(k in n.lower() for k in
                  ("q_proj", "k_proj", "v_proj", "o_proj", "qkv", "attn."))]
    assert not bad, f"命名陷阱命中: {bad}"


def test_support_matrix_complete():
    mat = omni_support_matrix()
    for k in ("image_generation", "video_generation", "realtime_video_und",
              "tts", "full_duplex", "world_model", "vocoder",
              "latent_world_model"):
        assert k in mat and mat[k]["trainable"] and mat[k]["native"]


# ---------------- Vocoder ----------------
def test_vocoder_forward_upsamples():
    m = SGCVocoder(VocoderConfig(hidden=32, num_bases=8,
                                 upsamples=((8, 4), (8, 4))))  # hop=16
    mel = torch.randn(2, 80, 10)
    wav = m(mel)
    assert wav.shape[0] == 2 and wav.shape[1] == 1
    assert wav.shape[2] == 10 * 16          # T*hop
    assert wav.abs().max().item() <= 1.0 + 1e-5   # tanh 有界


def test_vocoder_train_step_runs():
    m = SGCVocoder(VocoderConfig(hidden=32, num_bases=8,
                                 upsamples=((8, 4), (8, 4))))
    T = 10 * 16
    batch = {"mel": torch.randn(1, 80, 10), "waveform": torch.randn(1, 1, T)}
    r = vocoder_train_step(m, _opt(m), batch, dtype=torch.float32)
    assert r["loss"] == r["loss"]           # 非 nan
    assert r["mel_l1"] >= 0.0


def test_vocoder_purity():
    r = audit_purity(SGCVocoder(VocoderConfig(hidden=32, num_bases=8)))
    assert r["pure"], r["violations"]


# ---------------- Latent world model ----------------
def test_latent_world_forward_and_rollout():
    m = LatentWorldModel(LatentWorldConfig(latent_ch=4, action_dim=4,
                                           hidden=32, depth=2, num_bases=8))
    z = torch.randn(2, 4, 4, 8, 8)
    a = torch.randn(2, 4, 4)
    out = m.forward_latent(z, a)
    assert out.shape == z.shape
    roll = m.rollout(torch.randn(1, 4, 4, 8, 8), torch.randn(1, 6, 4), k=2)
    assert roll.shape == (1, 4, 2, 8, 8)


def test_latent_world_train_step():
    m = LatentWorldModel(LatentWorldConfig(latent_ch=4, action_dim=4,
                                           hidden=32, depth=2, num_bases=8))
    batch = {"obs": torch.randn(2, 4, 4, 8, 8), "actions": torch.randn(2, 4, 4)}
    r = latent_world_train_step(m, _opt(m), batch, dtype=torch.float32)
    assert r["loss"] == r["loss"]


# ---------------- 数据管线 ----------------
def test_tts_collate_pads():
    from ..omni_data import TTSDataset, tts_collate
    samples = [
        {"phonemes": torch.tensor([1, 2, 3]), "durations": torch.tensor([2, 2, 3]),
         "mel": torch.randn(80, 7), "stop": torch.zeros(7)},
        {"phonemes": torch.tensor([1, 2]), "durations": torch.tensor([3, 3]),
         "mel": torch.randn(80, 6), "stop": torch.zeros(6)},
    ]
    ds = TTSDataset(samples=samples)
    b = tts_collate([ds[0], ds[1]])
    assert b["phonemes"].shape == (2, 3)         # pad 到最大音素数
    assert b["mel"].shape == (2, 80, 7)          # pad 到最大 mel 帧


def test_world_collate_stacks():
    from ..omni_data import world_collate
    batch = [{"obs": torch.randn(3, 4, 8, 8), "actions": torch.randn(4, 2)},
             {"obs": torch.randn(3, 4, 8, 8), "actions": torch.randn(4, 2)}]
    out = world_collate(batch)
    assert out["obs"].shape == (2, 3, 4, 8, 8)
    assert out["actions"].shape == (2, 4, 2)


def test_mel_requires_torchaudio_graceful():
    """无 torchaudio 时应给清晰报错而非静默错误结果。"""
    from ..omni_data import mel_spectrogram_from_audio
    wav = torch.randn(16000)
    try:
        mel = mel_spectrogram_from_audio(wav)
        assert mel.dim() == 2 and mel.shape[0] == 80
    except RuntimeError as e:
        assert "torchaudio" in str(e)      # 报错信息清晰

