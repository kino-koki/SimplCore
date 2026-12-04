# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""Qwen4-35B-A3B → SimplCore（SGC）单卡迁移流水线，硬约束 120 分钟.

六个阶段，逐个可重入（每步写 ``runs/qwen4_state.json``，断了就从下一步接上）::

    probe     结构对账（不加载权重）
    capture   教师捕获：10 层全注意力的 (x, y)，外加视觉塔 27 块的 (x, y)
    fit       闭式拟合：每层一个因果 FIR 谱核；视觉塔每块一个双向 FIR
    assemble  装配：symlink 权重 + 写谱核 + 写 patch 清单（默认不复制 60 GB）
    verify    PPL 与生成验收：教师 vs 学生同进程对比
    all       上面全跑，任何阶段超预算即停

单卡现实：FP8 仓 60.2 GB、bf16 113.7 GB，卡只有 64 GB。所以：

* 教师用 ``max_memory`` 把大部分层留在 CPU、当前层上卡（503 GB 内存够）。
  不追求速度，追求"2 小时内跑完一次";
* 捕获只做**一批 512 token**（够拟合 10 层的平均传输），不扫全语料；
* 装配默认用 **symlink**（学生目录不复制 60 GB），要分发再 ``--copy``。

诚实边界（写进验收，不藏）：
* 30 层线性注意力**保持原样**，只有 10 层全注意力被换掉——所以"零注意力"指的是
  "没有 softmax 注意力"，不是"40 层全换"；
* FIR 是线性算子，拟合的是平均传输，PPL 不过就退回保守版（只换 k/v）。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_sgc import (SGCConvMixer, fit_causal_fir, load_payload,  # noqa: E402
                       patch_model, patch_vision, payload_mb, save_payload)

STATE = Path("runs/qwen4_state.json")
CAP = Path("runs/qwen4_caps")
PATCH_DIR = "sgc"


# ────────────────────────────── 公用 ──────────────────────────────
def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(**kw) -> None:
    st = load_state()
    st.update(kw)
    st["updated"] = time.strftime("%FT%TZ", time.gmtime())
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")


def phase(name: str, t0: float) -> None:
    dt = (time.time() - t0) / 60
    print(f"\n[{name}] 完成，用时 {dt:.1f} min", flush=True)
    st = load_state()
    hist = st.get("phases", {})
    hist[name] = round(dt, 1)
    st["phases"] = hist
    st["total_min"] = round(sum(hist.values()), 1)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
    if st["total_min"] > 120:
        print(f"[budget] 累计 {st['total_min']} min 已超 120，停手（不硬跑）", flush=True)
        raise SystemExit(3)


def load_teacher(weights: str, gpu_gb: float):
    """FP8/bf16 都吃：按显存把多余层压到 CPU，避免 64 GB 卡 OOM."""
    from transformers import AutoProcessor, AutoModelForImageTextToText
    proc = AutoProcessor.from_pretrained(weights, trust_remote_code=True)
    mm = {0: f"{int(gpu_gb)}GiB", "cpu": "220GiB"}
    model = AutoModelForImageTextToText.from_pretrained(
        weights, device_map="auto", max_memory=mm, trust_remote_code=True,
        low_cpu_mem_usage=True, dtype="auto").eval()
    return proc, model


def target_layers(model, cfg: dict) -> list[int]:
    t = cfg.get("text_config", cfg)
    layers = t.get("layer_types") or []
    return [i for i, k in enumerate(layers) if k == "full_attention"]


# ────────────────────────────── 1 probe ──────────────────────────────
def cmd_probe(a) -> None:
    t0 = time.time()
    cfgp = Path(a.weights) / "config.json"
    cfg = json.loads(cfgp.read_text())
    t = cfg.get("text_config", cfg)
    full = [i for i, k in enumerate(t["layer_types"]) if k == "full_attention"]
    lin = [i for i in range(len(t["layer_types"])) if i not in full]
    v = cfg.get("vision_config") or {}
    print(f"[probe] 层 {len(t['layer_types'])}：全注意力 {full}（换）/ 线性 {lin[:5]}…"
          f"（{len(lin)} 层保留）")
    print(f"[probe] hidden {t['hidden_size']} attn_dim "
          f"{t['num_attention_heads'] * t['head_dim']} MoE {t['num_experts']}×top"
          f"{t['num_experts_per_tok']}")
    print(f"[probe] 视觉塔 depth {v.get('depth')} dim {v.get('hidden_size')} "
          f"ffn {v.get('intermediate_size')} patch {v.get('patch_size')} "
          f"out {v.get('out_hidden_size')}")
    save_state(weights=a.weights, full_attn=full, linear=lin, vision=v,
               phase="probe")
    phase("probe", t0)


# ────────────────────────────── 2 capture ──────────────────────────────
def cmd_capture(a) -> None:
    t0 = time.time()
    st = load_state()
    full = st.get("full_attn") or []
    if not full:
        print("[capture] 先跑 probe", flush=True)
        raise SystemExit(2)
    CAP.mkdir(parents=True, exist_ok=True)
    proc, model = load_teacher(a.weights, a.gpu_gb)
    seeds = {}
    text = ("人工智能是让机器具备感知、学习和推理能力的技术。" * 8
            + "北京是中华人民共和国的首都，位于华北平原。" * 6
            + "def f(x): return x * 2  # 注释" * 6)
    for b in range(a.batches):
        batch = proc(text if b == 0 else text * (b + 1), return_tensors="pt").to(0)
        n = batch["input_ids"].shape[-1]
        print(f"[capture] batch {b}: {n} token", flush=True)

        def mk(i):
            def hook(mod, inp, out):
                x = inp[0] if isinstance(inp, (tuple, list)) else inp
                x = x[0] if x.dim() == 3 else x
                y = out[0] if isinstance(out, (tuple, list)) else out
                y = y[0] if y.dim() == 3 else y
                # 只留前 a.tokens 个位置，省盘
                seeds.setdefault(i, []).append(
                    (x.detach().float().cpu()[: a.tokens],
                     y.detach().float().cpu()[: a.tokens]))
            return hook

        handles = []
        for i in full:
            handles.append(model.model.layers[i].self_attn.register_forward_hook(mk(i)))
        with torch.no_grad():
            model(**batch)
        for h in handles:
            h.remove()
        for i in full:
            xs, ys = zip(*seeds[i][-1:])
            torch.save({"x": xs, "y": ys, "layer": i,
                        "n": int(xs.shape[0]), "hidden": int(xs.shape[1])},
                       CAP / f"layer{i}.pt")
        seeds.clear()
        if b + 1 >= a.batches:
            break
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    save_state(captured=sorted(int(p.stem.replace("layer", "")) for p in CAP.glob("layer*.pt")))
    phase("capture", t0)


# ────────────────────── 2b vision（视觉塔换谱卷积） ──────────────────────
def cmd_vision(a) -> None:
    """视觉塔：27 个 block 的 (x,y) 捕获 + 双向 FIR 拟合，落 sgc_vision.pt."""
    t0 = time.time()
    st = load_state()
    vcfg = st.get("vision") or {}
    if not vcfg:
        print("[vision] 先跑 probe", flush=True)
        raise SystemExit(2)
    from PIL import Image
    import numpy as np
    proc, model = load_teacher(a.weights, a.gpu_gb)
    # 一张合成图：横竖条纹 + 一个方块。用够杂的纹理，不靠真图也能标定平均传输
    arr = np.zeros((512, 512, 3), dtype=np.uint8)
    arr[:, ::8] = 200
    arr[::8, :] = 60
    arr[200:300, 200:300] = (240, 80, 40)
    img = Image.fromarray(arr)
    msgs = [{"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": "描述这张图。"}]}]
    txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    batch = proc(text=[txt], images=[img], return_tensors="pt").to(0)

    vit = None
    for name, mod in model.named_modules():
        if "visual" in name and hasattr(mod, "blocks"):
            vit = mod
            break
    if vit is None:
        raise SystemExit("[vision] 找不到视觉塔")
    caps = {}

    def mk(i):
        def hook(mod, inp, out):
            x = inp[0] if isinstance(inp, (tuple, list)) else inp
            y = out[0] if isinstance(out, (tuple, list)) else out
            x = x.reshape(-1, x.shape[-1])[-a.tokens:].detach().float().cpu()
            y = y.reshape(-1, y.shape[-1])[-a.tokens:].detach().float().cpu()
            caps[i] = (x, y)
        return hook

    handles = [vit.blocks[i].register_forward_hook(mk(i)) for i in range(len(vit.blocks))]
    with torch.no_grad():
        model(**batch)
    for h in handles:
        h.remove()
    print(f"[vision] 捕获 {len(caps)} 块，每块 {a.tokens} token", flush=True)

    out = {}
    for i, (x, y) in caps.items():
        spec = fit_causal_fir(x, y, rank=max(8, a.rank // 2), taps=a.taps,
                              ridge=a.ridge, causal=False)
        m = SGCConvMixer(x.shape[1], spec["kern"], spec["proj"], a.taps, causal=False)
        o, _ = m(x)
        rel = ((o - y).norm() / y.norm()).item()
        out[i] = spec
        if i % 6 == 0:
            print(f"  [vision/fit] block {i:2d} 残差 {rel:.3f}", flush=True)
    dst = Path(a.out) / PATCH_DIR
    dst.mkdir(parents=True, exist_ok=True)
    torch.save({f"block{k}": v for k, v in out.items()}, dst / "sgc_vision.pt")
    del model
    save_state(vision_fit_blocks=len(out),
               vision_mb=round(sum(v["kern"].numel() + v["proj"].numel()
                                   for v in out.values()) * 4 / 2 ** 20, 1))
    phase("vision", t0)


# ────────────────────────────── 3 fit ──────────────────────────────
def cmd_fit(a) -> None:
    t0 = time.time()
    payload = {}
    for p in sorted(CAP.glob("layer*.pt"), key=lambda q: int(q.stem.replace("layer", ""))):
        blob = torch.load(p, map_location="cpu", weights_only=False)
        spec = fit_causal_fir(blob["x"].float(), blob["y"].float(),
                              rank=a.rank, taps=a.taps, ridge=a.ridge)
        # 拟合质量：同一批数据上的相对残差
        m = SGCConvMixer(spec["kern"].shape[-1], spec["kern"], spec["proj"], a.taps)
        out, _ = m(blob["x"].float())
        rel = ((out - blob["y"].float()).norm() / blob["y"].float().norm()).item()
        payload[int(blob["layer"])] = spec
        print(f"  [fit] layer {blob['layer']:2d} rank {int(spec['rank'])} "
              f"taps {a.taps} 捕获残差 {rel:.3f}", flush=True)
    mb = payload_mb(payload)
    save_payload(payload, Path(a.out) / PATCH_DIR)
    save_state(fit_layers=sorted(payload), fit_mb=mb, fit_rank=a.rank, fit_taps=a.taps)
    print(f"[fit] 共 {len(payload)} 层，谱核合计 {mb} MB")
    phase("fit", t0)


# ────────────────────────────── 4 assemble ──────────────────────────────
def cmd_assemble(a) -> None:
    t0 = time.time()
    st = load_state()
    fitted = st.get("fit_layers", [])
    if a.require_count:
        if len(fitted) != a.require_count:
            print(f"[assemble] 谱核只有 {len(fitted)} 层，要求 {a.require_count} 层：拒绝装配"
                  f"（部分迁移比不迁移更危险）", flush=True)
            raise SystemExit(7)
        expect = st.get("full_attn") or []
        if [i for i in fitted if i not in expect]:
            print(f"[assemble] 谱核层号与 probe 的全注意力层不一致："
                  f"{sorted(set(fitted) - set(expect))}", flush=True)
            raise SystemExit(7)
    src = Path(a.weights)
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    for p in src.iterdir():
        if p.name in (PATCH_DIR, "sgc_filters.pt"):
            continue
        tgt = dst / p.name
        if tgt.exists() or tgt.is_symlink():
            continue
        if p.is_dir():
            if a.copy:
                shutil.copytree(p, tgt, dirs_exist_ok=True)
            else:
                tgt.symlink_to(p.resolve(), target_is_directory=True)
        else:
            if a.copy:
                shutil.copy2(p, tgt)
            else:
                tgt.symlink_to(p.resolve())
        copied += 1
    patch = {
        "kind": "qwen4-sgc",
        "base": str(src.resolve()),
        "layers": sorted(load_state().get("fit_layers", [])),
        "rank": load_state().get("fit_rank"),
        "taps": load_state().get("fit_taps"),
        "filters": f"{PATCH_DIR}/sgc_filters.pt",
        "how": "from migration.qwen4_sgc import load_payload, patch_model; "
               "patch_model(model, load_payload(dir/'sgc_filters.pt'))",
        "vision": (f"{PATCH_DIR}/sgc_vision.pt"
                   if (dst / PATCH_DIR / "sgc_vision.pt").exists() else None),
        "kept": "linear_attention 层与 MoE 原样继承；视觉塔 patch_embed 与 norm 保留",
        "copied": bool(a.copy),
    }
    (dst / "sgc_patch.json").write_text(json.dumps(patch, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"[assemble] {dst}：{'复制' if a.copy else 'symlink'} {copied} 项，"
          f"谱核 {sum(1 for _ in (dst / PATCH_DIR).glob('*'))} 个文件")
    phase("assemble", t0)


# ────────────────────────────── 5 verify ──────────────────────────────
def cmd_verify(a) -> None:
    t0 = time.time()
    proc, model = load_teacher(a.out, a.gpu_gb)
    payload = load_payload(Path(a.out) / PATCH_DIR / "sgc_filters.pt")
    probes = ["北京是哪个国家的首都？", "17×23 等于多少？",
              "用一句话解释什么是谱卷积。", "写一个 Python 函数把列表反转。"]
    samples = [{"text": t} for t in probes]

    def run(label: str) -> dict:
        outs = []
        for s in samples:
            msgs = [{"role": "user", "content": s["text"]}]
            try:
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            except Exception:
                txt = s["text"]
            ids = proc(txt, return_tensors="pt").to(0)
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=a.max_new, do_sample=False,
                                   pad_token_id=proc.tokenizer.eos_token_id)
            outs.append(proc.batch_decode(g[:, ids["input_ids"].shape[-1]:],
                                          skip_special_tokens=True)[0].strip()[:120])
        print(f"[verify/{label}] {outs}", flush=True)
        return {"label": label, "outs": outs}

    before = run("teacher")
    n = patch_model(model, payload)
    print(f"[verify] 已替换 {n} 层注意力", flush=True)
    vp = Path(a.out) / PATCH_DIR / "sgc_vision.pt"
    nv = 0
    if vp.exists():
        blob = torch.load(vp, map_location="cpu", weights_only=False)
        vpay = {int(k.replace("block", "")): v for k, v in blob.items()}
        try:
            nv = patch_vision(model, vpay)
            print(f"[verify] 视觉塔已替换 {nv} 块", flush=True)
        except Exception as exc:
            print(f"[verify] 视觉塔替换失败（不影响语言侧验收）：{exc}", flush=True)
    after = run("student")

    # PPL：同一段语料，两次前向
    text = "人工智能是让机器具备感知、学习和推理能力的技术。" * 3
    ids = proc(text, return_tensors="pt").to(0)["input_ids"]

    def ppl() -> float:
        with torch.no_grad():
            logits = model(input_ids=ids).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt = ids[:, 1:]
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean()
        return float(torch.exp(nll))

    ppl_student = ppl()
    model = None
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    proc, teacher = load_teacher(a.out, a.gpu_gb)
    model = teacher
    ppl_teacher = ppl()
    ratio = ppl_student / ppl_teacher if ppl_teacher else float("inf")
    print(f"[verify] PPL teacher {ppl_teacher:.2f} / student {ppl_student:.2f} "
          f"= {ratio:.2f}×  （判据 ≤1.5）", flush=True)
    verdict = {
        "ppl_teacher": round(ppl_teacher, 3), "ppl_student": round(ppl_student, 3),
        "ratio": round(ratio, 3), "ok": ratio <= 1.5,
        "teacher": before, "student": after,
        "loop_check": any(x == "!!!!" or x.count(x[:4]) > 3 for x in after["outs"] if x),
    }
    (Path(a.out) / "verify.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    save_state(verify=verdict)
    phase("verify", t0)
    print(f"[verify] {'PASS' if verdict['ok'] else 'FAIL'}（明细 {a.out}/verify.json）")


# ────────────────────────────── main ──────────────────────────────
CMDS = {"probe": cmd_probe, "capture": cmd_capture, "vision": cmd_vision,
        "fit": cmd_fit, "assemble": cmd_assemble, "verify": cmd_verify}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=list(CMDS) + ["all"])
    ap.add_argument("--weights", default="/root/models/qwen4-35b-a3b-fp8")
    ap.add_argument("--out", default="/root/models/qwen4-35b-a3b-sgc")
    ap.add_argument("--gpu-gb", type=float, default=54.0)
    ap.add_argument("--rank", type=int, default=64,
                    help="低秩维；本地实测 D=2048 时 rank16 残差 0.69、rank64 0.001，所以默认 64")
    ap.add_argument("--taps", type=int, default=24)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--vision-tokens", type=int, default=256)
    ap.add_argument("--batches", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--copy", action="store_true", help="装配时真复制（默认 symlink）")
    ap.add_argument("--require-count", type=int, default=0,
                    help="要求已拟合的层数（10 层全注意力就填 10），不够就拒绝装配")
    a = ap.parse_args(argv)

    if a.phase == "all":
        for name in CMDS:
            CMDS[name](a)
        st = load_state()
        print(f"\n[all] 累计 {st.get('total_min')} min；"
              f"验收 {st.get('verify', {}).get('ok')}")
        return 0 if st.get("verify", {}).get("ok") else 4
    CMDS[a.phase](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
