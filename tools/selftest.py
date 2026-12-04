# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""开机前的地面自测（不需要 GPU、不需要权重、不需要 transformers）.

跑这一份的意义：把"能在本地验的全部验掉"，机器一开就只剩真跑。
任何一项 FAIL，boot_nb43.sh 的第 3 步都会白跑 40 分钟，所以先在这里拦。
"""
from __future__ import annotations

import sys
import tempfile
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "migration"))

import torch

RESULT: list[tuple[str, bool, str]] = []


def case(name: str):
    def deco(fn):
        try:
            detail = fn() or ""
            RESULT.append((name, True, str(detail)[:120]))
        except Exception as exc:
            RESULT.append((name, False, f"{type(exc).__name__}: {exc}"[:160]))
        return fn
    return deco


@case("登记表：三蜂齐、10M、无 KV")
def _roster():
    from simplcore.swarm.roster import ROSTER, check_coverage
    c = check_coverage()
    assert c["ok"], c["missing"]
    assert all(e.ctx == 10 ** 7 for e in ROSTER)
    assert all(e.no_kv for e in ROSTER if e.key in ("nanbeige-33b", "loop-9b"))
    return f"{[e.key for e in ROSTER]}"


@case("驻留：三蜂同驻 63.5/64 且能算清")
def _residency():
    from simplcore.swarm.residency import Resident, plan
    cur = [Resident("nanbeige-33b", 35.5, 0, True), Resident("loop-9b", 18.0, 0, True)]
    p = plan(cur, "gui-owl-1.5-4b", ctx=10 ** 7)
    assert p.ok and p.peak_gb <= 64, p.summary()
    return p.summary()


@case("黏合层：路由/交棒/连接件")
def _unity():
    from simplcore.swarm.unity import selfcheck
    r = selfcheck()
    assert r["link_residual"] < r["naive_residual"] / 10
    assert r["gui_route"] == "gui-owl-1.5-4b"
    return f"link 残差 {r['link_residual']} vs 直连 {r['naive_residual']}"


@case("上下文：10M 策略两套机制都在")
def _ctx():
    from simplcore.swarm.ctxpolicy import all_policies
    p = all_policies()
    assert p["nanbeige-33b"]["mechanism"] == "multiscale_fir"
    assert p["gui-owl-1.5-4b"]["mechanism"] == "ring_kv+summary"
    return p["nanbeige-33b"]["note"][:80]


@case("谱核：因果 + 流式一致 + 10M 跨度")
def _fir():
    from qwen4_sgc import fit_causal_fir, SGCConvMixer
    torch.manual_seed(0)
    d, n = 128, 256
    x = torch.randn(n, d)
    sp = fit_causal_fir(x, torch.roll(x, 3, dims=0) * 0.5, rank=32, taps=12)
    m = SGCConvMixer(d, sp["kern"], sp["proj"], 12, scales=1)
    y = m(x.unsqueeze(0))[0]
    x2 = x.clone(); x2[-1] += 1.0
    y2 = m(x2.unsqueeze(0))[0]
    leak = float((y[0, :-1] - y2[0, :-1]).abs().max())
    assert leak == 0.0, f"因果泄漏 {leak}"
    m6 = SGCConvMixer(d, sp["kern"], sp["proj"], 12, scales=6, factor=16)
    assert m6._msf.span() > 10 ** 7
    st = None; outs = []
    for t in range(64):
        o, st = m6.step(x[t:t + 1], st); outs.append(o)
    whole = m6(x[:64].unsqueeze(0))[0]
    diff = float((torch.cat(outs, 0) - whole[0]).abs().max())
    assert diff < 1e-4, diff
    return f"泄漏 0，流式差 {diff:.1e}，跨度 {m6._msf.span() / 1e6:.1f}M"


@case("多速率状态：长程仍有影响（10M 不是空话）")
def _span():
    from simplcore.sgc.context import MultiScaleFIR
    torch.manual_seed(0)
    d, r, L = 64, 16, 4
    f = MultiScaleFIR(torch.randn(L, r, d) * 0.05, torch.randn(d, r), L, scales=4, factor=4)

    def run(x):
        st = f.init_state(1)
        return torch.cat([f.push(x[t:t + 1], st)[0] for t in range(x.shape[0])], 0)

    x = torch.randn(256, d); a = run(x)
    x2 = x.clone(); x2[2] += 1.0; b = run(x2)
    d_ = (a - b).abs().amax(-1)
    assert float(d_[:2].max()) == 0.0            # 未来不受影响
    far = float(d_[200:].max())
    assert far > 0, "远端完全无影响 → 长程记忆是假的"
    return f"t≥200 仍有 {far:.4f} 影响"


@case("FP8：压缩后张量齐、norm 保持 bf16")
def _fp8():
    from safetensors.torch import load_file, save_file
    src = Path(tempfile.mkdtemp()) / "s"; src.mkdir()
    sd = {"model.layers.0.mlp.up_proj.weight": torch.randn(64, 32),
          "model.norm.weight": torch.randn(32),
          "model.embed_tokens.weight": torch.randn(64, 32)}
    save_file(sd, str(src / "model.safetensors"))
    (src / "config.json").write_text("{}")
    import subprocess
    dst = src.parent / "d"
    rc = subprocess.run([sys.executable, "tools/quant_fp8.py", "--src", str(src), "--dst", str(dst)],
                        capture_output=True).returncode
    assert rc == 0, "quant_fp8 退出码非 0"
    q = load_file(str(dst / "model.safetensors"))
    s = load_file(str(dst / "model.safetensors.scales"))
    assert q["model.norm.weight"].dtype == torch.bfloat16
    w = q["model.layers.0.mlp.up_proj.weight"].to(torch.bfloat16).float() * s["model.layers.0.mlp.up_proj.weight"]
    err = float((w - sd["model.layers.0.mlp.up_proj.weight"]).norm() / sd["model.layers.0.mlp.up_proj.weight"].norm())
    assert err < 0.05, err
    return f"相对误差 {err:.3f}"


@case("视觉塔：24 块 dry 装配与流式一致")
def _tower():
    from simplcore.mm.video_tower import SGCVideoTower, SGCBlock
    from migration.attach_tower import synth_frames
    torch.manual_seed(0)
    blocks = []
    for _ in range(3):
        x = torch.randn(64, 32)
        sp = __import__("qwen4_sgc").fit_causal_fir(x, torch.roll(x, 1, 0), rank=8, taps=8, causal=False)
        blocks.append(SGCBlock(32, sp["kern"], sp["proj"], 8))
    t = SGCVideoTower(dim=32, depth=3, patch=16, out_dim=128, taps=8)
    t.set_blocks(blocks)
    vid = synth_frames(4, 64)
    out, st = t(vid)
    assert out.shape == (4 * 16, 128), out.shape
    st2 = None; parts = []
    for f in vid:
        o, st2 = t(f.unsqueeze(0), st2); parts.append(o)
    assert float((torch.cat(parts) - out).abs().max()) == 0.0
    return f"{tuple(out.shape)}，逐帧与整段一致"


def main() -> int:
    w = max(len(n) for n, _, _ in RESULT) + 1
    bad = 0
    for n, ok, d in RESULT:
        print(f"{'PASS' if ok else 'FAIL'}  {n:<{w}} {d}")
        bad += 0 if ok else 1
    print(f"\n{len(RESULT) - bad}/{len(RESULT)} 通过" + ("" if not bad else f"；{bad} 项失败"))
    return 0 if not bad else 6


if __name__ == "__main__":
    sys.exit(main())
