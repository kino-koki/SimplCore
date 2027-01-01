# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""全模态 CLI 入口守护测试：参数解析、合成数据构造、纯度。

无 torch 时依赖 torch 的用例 SKIP；纯函数（_parse_kv/_coerce）无 torch 也测。
"""
import os
import sys

import pytest

# scripts/ 不在包内，按路径导入
REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
SCRIPTS = os.path.join(REPO, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)


def _import_cli():
    import importlib.util
    path = os.path.join(SCRIPTS, "train_omni.py")
    spec = importlib.util.spec_from_file_location("train_omni", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_kv_basic():
    cli = _import_cli()
    d = cli._parse_kv(["hidden=128", "depth=4", "num_bases=16"])
    assert d == {"hidden": 128, "depth": 4, "num_bases": 16}


def test_parse_kv_types():
    cli = _import_cli()
    d = cli._parse_kv(["flag=true", "off=false", "nothing=none",
                       "s=hello", "x=1.5"])
    assert d["flag"] is True and d["off"] is False and d["nothing"] is None
    assert d["s"] == "hello" and abs(d["x"] - 1.5) < 1e-9


def test_parse_kv_bad():
    cli = _import_cli()
    with pytest.raises(ValueError):
        cli._parse_kv(["no_equals_sign"])


@pytest.mark.skipif(os.environ.get("NO_TORCH"), reason="无 torch")
def test_synthetic_dataset_shapes():
    torch = pytest.importorskip("torch")
    cli = _import_cli()
    for kind in ("tts", "vocoder", "duplex", "world", "latent_world"):
        ds, collate = cli._build_synthetic(kind, {"hidden": 16},
                                           torch.device("cpu"), n=4)
        batch = collate([ds[i] for i in range(4)])
        assert isinstance(batch, dict) and len(batch) > 0, f"{kind} 空 batch"
        # 每个值都是张量且 batch 维=4
        for k, v in batch.items():
            assert isinstance(v, torch.Tensor), f"{kind}.{k} 非张量"
            assert v.shape[0] == 4, f"{kind}.{k} batch 维错"


@pytest.mark.skipif(os.environ.get("NO_TORCH"), reason="无 torch")
def test_cli_help_runs():
    """--help 不崩（argparse 正常）。"""
    cli = _import_cli()
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0


@pytest.mark.skipif(os.environ.get("NO_TORCH"), reason="无 torch")
def test_cli_synthetic_smoke_train(tmp_path):
    """真跑几步合成训练，确认 build→train→ckpt 闭环不崩。"""
    cli = _import_cli()
    out = str(tmp_path / "omni_smoke")
    rc = cli.main(["--kind", "tts", "--synthetic", "--max-steps", "4",
                   "--log-every", "2", "--ckpt-every", "0",
                   "--batch", "2", "--cfg", "hidden=16,depth=1,num_bases=8",
                   "--out-dir", out])
    assert rc == 0
    # 落了最终 ckpt
    assert os.path.exists(os.path.join(out, "ckpt_tts_final.pt")) or \
        os.path.exists(os.path.join(out, "ckpt_tts_final.pt.json"))


def test_cli_purity_no_attention_token():
    """CLI 源码不含注意力专属算子调用（纯度静态检查）。"""
    path = os.path.join(SCRIPTS, "train_omni.py")
    src = open(path, encoding="utf-8").read().lower()
    for bad in ("multiheadattention", "flashattention", "scaled_dot_product",
                "torch.nn.transformer", "rope("):
        assert bad not in src, f"train_omni.py 出现注意力算子: {bad}"
