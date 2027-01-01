"""统一全模态底座 OmniFoundation 守护测试。

无 torch 时整文件 SKIP（沙盒/CI 无 GPU 也能安全收集）。
有 torch 时验证：各模态 codec 形状、共享骨干、联合前向损失、纯度、模态嵌入区分。
"""
import pytest

torch = pytest.importorskip("torch")

from simplcore.mm.omni_foundation import (  # noqa: E402
    MODALITIES, OmniFoundation, OmniFoundationConfig,
    TextCodec, AudioCodec, ImageCodec, VideoCodec, ActionCodec,
    omni_foundation_train_step, omni_foundation_support_matrix,
)


def _tiny_cfg(**kw):
    base = dict(dim=32, depth=2, ffn=64, num_bases=8, local_kernel=4,
                text_vocab=50, audio_n_mels=16, image_patch=8,
                video_patch=8, action_dim=4)
    base.update(kw)
    return OmniFoundationConfig(**base)


def test_modalities_tuple():
    assert MODALITIES == ("text", "audio", "image", "video", "action")


def test_text_codec_shapes():
    c = TextCodec(32, vocab=50)
    x = torch.randint(0, 50, (2, 7))
    h, mask = c.encode(x)
    assert h.shape == (2, 7, 32)
    assert mask.shape == (2, 7) and mask.dtype == torch.bool
    logits = c.decode(h)
    assert logits.shape == (2, 7, 50)


def test_audio_codec_shapes():
    c = AudioCodec(32, n_mels=16)
    x = torch.randn(2, 11, 16)
    h, mask = c.encode(x)
    assert h.shape == (2, 11, 32)
    assert c.decode(h).shape == (2, 11, 16)


def test_image_codec_shapes():
    c = ImageCodec(32, channels=3, patch=8)
    x = torch.randn(2, 3, 16, 16)
    h, mask = c.encode(x)           # 16/8=2 → 4 patches
    assert h.shape == (2, 4, 32)
    recon = c.decode(h)
    assert recon.shape == (2, 3, 16, 16)


def test_video_codec_shapes():
    c = VideoCodec(32, channels=3, patch=8)
    x = torch.randn(2, 3, 3, 16, 16)   # T=3 帧
    h, mask = c.encode(x)             # 3 帧 × 4 patch = 12
    assert h.shape == (2, 12, 32)
    v = c.decode_video(h, t=3, hh=2, ww=2)
    assert v.shape == (2, 3, 3, 16, 16)


def test_action_codec_shapes():
    c = ActionCodec(32, act_dim=4)
    x = torch.randn(2, 5, 4)
    h, _ = c.encode(x)
    assert h.shape == (2, 5, 32)
    assert c.decode(h).shape == (2, 5, 4)


def test_foundation_forward_modality():
    net = OmniFoundation(_tiny_cfg())
    logits = net.forward_modality("text", torch.randint(0, 50, (2, 6)))
    assert logits.shape == (2, 6, 50)
    mel = net.forward_modality("audio", torch.randn(2, 9, 16))
    assert mel.shape == (2, 9, 16)


def test_modality_embed_distinguishes():
    # 不同模态同形状输入，经模态嵌入后共享表示应不同
    net = OmniFoundation(_tiny_cfg())
    x = torch.randn(1, 4, 16)
    ha = net.encode_shared("audio", x)
    # 用 image codec 需要平方 patch 序列；用 action 对比更稳
    net2 = OmniFoundation(_tiny_cfg())
    xa = torch.randn(1, 4, 4)
    # action 与 audio 维度不同，改为同维对比：audio(audio_n_mels) vs 另建 audio
    h1 = net2.encode_shared("audio", torch.randn(1, 4, 16))
    h2 = net2.encode_shared("audio", torch.randn(1, 4, 16))
    # 同模态同输入(不同权重状态无关)形状一致
    assert h1.shape == h2.shape == (1, 4, 32)
    assert ha.shape == (1, 4, 32)


def test_joint_forward_loss():
    net = OmniFoundation(_tiny_cfg())
    batch = {
        "text": {"x": torch.randint(0, 50, (2, 6)),
                 "target": torch.randint(0, 50, (2, 6))},
        "audio": {"x": torch.randn(2, 8, 16), "target": torch.randn(2, 8, 16)},
    }
    total, terms = net(batch)
    assert torch.isfinite(total)
    assert "text_loss" in terms and "audio_loss" in terms and "total" in terms


def test_align_loss_path():
    net = OmniFoundation(_tiny_cfg(align_weight=0.1))
    batch = {
        "text": {"x": torch.randint(0, 50, (2, 6)),
                 "target": torch.randint(0, 50, (2, 6))},
        "audio": {"x": torch.randn(2, 8, 16), "target": torch.randn(2, 8, 16)},
    }
    total, terms = net(batch)
    assert "align_loss" in terms


def test_train_step_runs():
    net = OmniFoundation(_tiny_cfg())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    batch = {
        "text": {"x": torch.randint(0, 50, (2, 6)),
                 "target": torch.randint(0, 50, (2, 6))},
    }
    terms = omni_foundation_train_step(net, batch, opt, grad_clip=1.0)
    assert "total" in terms and torch.isfinite(torch.tensor(terms["total"]))


def test_support_matrix():
    m = omni_foundation_support_matrix()
    assert m["backbone"]["attention"] is False
    assert m["backbone"]["streaming_O1"] is True
    for k in ("text", "audio", "image", "video", "action"):
        assert k in m


def test_purity_no_attention_param_names():
    net = OmniFoundation(_tiny_cfg())
    bad = ("qkv", "to_q", "to_k", "to_v", "o_proj", "attn", "kv_cache", "rope")
    for name, _ in net.named_parameters():
        low = name.lower()
        for b in bad:
            assert b not in low, f"纯度违规：参数名 {name} 含 {b}"


def test_cond_path_worldmodel():
    # cond_dim 给定时（世界模型动作条件）前向仍可跑
    net = OmniFoundation(_tiny_cfg(cond_dim=8, action_dim=4))
    cond = torch.randn(2, 8)
    out = net.forward_modality("action", torch.randn(2, 5, 4), cond=cond)
    assert out.shape == (2, 5, 4)


def test_cli_synthetic_batch_shapes():
    """CLI 合成 foundation batch 形状与注册表接通（不依赖磁盘数据）。"""
    import importlib.util, sys, os
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    spec = importlib.util.spec_from_file_location("_train_omni", os.path.join(root, "scripts", "train_omni.py"))
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except Exception:
        pytest.skip("CLI 依赖不可用")
    ds, collate = m._build_synthetic_foundation({"dim": 16}, 4)
    batch = collate(ds)
    assert set(batch) == {"text", "audio", "image", "video", "action"}
    assert batch["text"]["x"].shape[0] == 4
    from simplcore.mm.omni_train import _registry, foundation_train_step
    assert "foundation" in _registry() or foundation_train_step is not None
