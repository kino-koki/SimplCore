# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""Nanbeige4.3-33B（稠密 Llama 骨架）→ 完全 SimplCore（SGC）单卡迁移，死线 120 分钟.

与 qwen4 版的关键差别
---------------------
Nanbeige 是**稠密 52 层全 softmax 注意力**，没有线性注意力层、没有 MoE。
所以这里不再有"只换 10 层、30 层保留"的折扣：**52 层全部换成因果低秩 FIR 谱卷积**，
隐层与 FFN 原样继承。这才是"完全成为 SimplCore 模型"的字面做法。

显存现实：bf16 66.3 GB 装不进 64 GB 卡 → 先 `tools/quant_fp8.py` 压到 ~34 GB，
教师/学生都用 `tools.fp8_runtime.load_fp8_causal`（fp8 常驻、前向反量化）。

阶段（各自可重入，状态写 ``runs/nb43_state.json``）::

    probe     结构对账 + 120 分钟预算表（不加载权重）
    capture   52 层 self_attn 的 (x, y) 捕获，512 token / 层
    fit       逐层闭式岭回归拟合因果 FIR
    assemble  symlink 权重 + 写 sgc_filters.pt + sgc_patch.json
    verify    同进程 教师→学生：PPL 比、4 条生成、流式 step 一致性
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4_sgc import (SGCConvMixer, fit_causal_fir, load_payload,  # noqa: E402
                       patch_model, payload_mb, save_payload)

STATE = Path("runs/nb43_state.json")
CAP = Path("runs/nb43_caps")
PATCH_DIR = "sgc"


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


# ────────────────────────────── 加载 ──────────────────────────────
def load_model(weights: str, gpu_gb: float, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    """有 QUANT.json 就走 fp8 直读（省一半显存），否则 bf16 + device_map."""
    w = Path(weights)
    if (w / "QUANT.json").exists():
        from transformers import AutoTokenizer
        from tools.fp8_runtime import load_fp8_causal
        tok = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
        return tok, load_fp8_causal(w, device=device)  # fp8 直读，峰值≈fp8 体积
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
    mm = {0: f"{int(gpu_gb)}GiB", "cpu": "260GiB"}
    model = AutoModelForCausalLM.from_pretrained(
        weights, device_map="auto", max_memory=mm, trust_remote_code=True,
        low_cpu_mem_usage=True, dtype="auto").eval()
    return tok, model


def text_layers(model) -> list:
    m = getattr(model, "model", model)
    return getattr(m, "layers", None) or getattr(m, "h", None)


def attn_of(layer):
    return getattr(layer, "self_attn", None) or getattr(layer, "attn", None)


# ────────────────────────────── 1 probe ──────────────────────────────
def cmd_probe(a) -> None:
    t0 = time.time()
    cfg = json.loads((Path(a.weights) / "config.json").read_text())
    t = cfg.get("text_config", cfg)
    n = t["num_hidden_layers"]
    h, ffn = t["hidden_size"], t.get("intermediate_size")
    nq = t["num_attention_heads"]
    hd = t.get("head_dim", h // nq)
    kv = t.get("num_key_value_heads", nq)
    print(f"[probe] {t.get('model_type')}：{n} 层、hidden {h}、head {nq}×{hd}、KV 头 {kv}、"
          f"ffn {ffn}、vocab {t['vocab_size']}、ctx {t.get('max_position_embeddings')}")
    print(f"[probe] 全 softmax 注意力 {n} 层 → **{n} 层全部换谱卷积**（真·零注意力）")
    gb = (Path(a.weights) / "QUANT.json")
    fp8 = gb.exists()
    est = (json.loads(gb.read_text())["gb"] if fp8 else
           round(sum(p.stat().st_size for p in Path(a.weights).glob('*.safetensors')) / 2 ** 30, 1))
    kvgb = 2 * n * kv * hd * a.tokens * 2 / 2 ** 30
    print(f"[probe] 权重 {'FP8 ' if fp8 else 'bf16 '}{est} GB；"
          f"KV@{a.tokens}≈{kvgb:.2f} GB（{n} 层都带 KV，这是稠密的代价）")
    if not fp8 and est > a.gpu_gb:
        print(f"[probe] 警告：bf16 {est} GB > 预算 {a.gpu_gb} GB，必须先跑 "
              f"`tools/quant_fp8.py --src {a.weights} --dst {str(a.weights).rstrip('/')}_fp8`")
    kern_mb = a.taps * a.rank * h * 2 / 2 ** 20
    print(f"[probe] 单层谱核 {kern_mb:.1f} MB（rank {a.rank}/taps {a.taps}/bf16），"
          f"{n} 层合计 {kern_mb * n / 1024:.2f} GB")
    table = [("capture", 6.0), ("fit", 3.0), ("assemble", 0.5), ("verify", 4.0)]
    total = sum(x[1] for x in table)
    print("[probe] 2h 预算：" + "、".join(f"{k} {v:.0f}m" for k, v in table)
          + f" = {total:.0f} min（余量 {120 - total:.0f} min；下载/量化另计，见脚本）")
    save_state(weights=str(a.weights), layers=n, hidden=h, kv_heads=kv, head_dim=hd,
               fp8=fp8, weight_gb=est, targets=list(range(n)), phase="probe")
    phase("probe", t0)


# ────────────────────────────── 2 capture ──────────────────────────────
def cmd_capture(a) -> None:
    t0 = time.time()
    st = load_state()
    targets = st.get("targets") or []
    if not targets:
        print("[capture] 先跑 probe", flush=True)
        raise SystemExit(2)
    CAP.mkdir(parents=True, exist_ok=True)
    tok, model = load_model(a.weights, a.gpu_gb)
    dev = next(model.parameters()).device
    text = ("人工智能是让机器具备感知、学习和推理能力的技术。" * 8
            + "北京是中华人民共和国的首都，位于华北平原。" * 6
            + "def f(x): return x * 2  # 注释，变量名与缩进" * 6
            + "合同第八条约定，乙方应在三十日内完成交付。" * 5)
    ids = tok(text, return_tensors="pt").input_ids.to(dev)[:, : a.tokens]
    print(f"[capture] {ids.shape[-1]} token → {len(targets)} 层", flush=True)

    seeds: dict[int, tuple] = {}
    handles = []
    for i in targets:
        mod = attn_of(text_layers(model)[i])
        if mod is None:
            raise SystemExit(f"[capture] 第 {i} 层找不到 attention 模块")
        handles.append(mod.register_forward_hook(_mk_hook(seeds, i), with_kwargs=True))
    with torch.no_grad():
        model(input_ids=ids)
    for h in handles:
        h.remove()
    miss = [i for i in targets if i not in seeds]
    if miss:
        raise SystemExit(f"[capture] 有 {len(miss)} 层没抓到（{miss[:5]}），拒绝继续")
    d, kept = None, 0
    for i, (x, y) in seeds.items():
        torch.save({"x": x, "y": y, "layer": i, "hidden": x.shape[1]},
                   CAP / f"layer{i}.pt")
        d, kept = x.shape[1], kept + 1
    print(f"[capture] 落盘 {kept} 层，hidden {d}", flush=True)
    save_state(captured=sorted(seeds), capture_hidden=d)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    phase("capture", t0)


def _mk_hook(seeds: dict, i: int):
    """transformers 5.x 的 attention 可能把 hidden_states 走 kwargs，两种都兜."""

    def hook(mod, args, kwargs, out):
        x = None
        if isinstance(args, (tuple, list)) and args:
            x = args[0]
        elif kwargs:
            x = kwargs.get("hidden_states")
        if x is None:
            raise RuntimeError(f"第 {i} 层 hook 拿不到 hidden_states")
        x = x[0] if x.dim() == 3 else x
        y = out[0] if isinstance(out, (tuple, list)) else out
        y = y[0] if y.dim() == 3 else y
        seeds[i] = (x.detach().to(torch.bfloat16).cpu(), y.detach().to(torch.bfloat16).cpu())
    return hook


# ────────────────────────────── 3 fit ──────────────────────────────
def cmd_fit(a) -> None:
    t0 = time.time()
    payload, worst = {}, 0.0
    for p in sorted(CAP.glob("layer*.pt"), key=lambda q: int(q.stem.replace("layer", ""))):
        blob = torch.load(p, map_location="cpu", weights_only=False)
        spec = fit_causal_fir(blob["x"].float(), blob["y"].float(),
                              rank=a.rank, taps=a.taps, ridge=a.ridge)
        m = SGCConvMixer(blob["hidden"], spec["kern"], spec["proj"], a.taps)
        o, _ = m(blob["x"].float().unsqueeze(0))
        rel = ((o[0] - blob["y"].float()).norm() / blob["y"].float().norm()).item()
        worst = max(worst, rel)
        payload[int(blob["layer"])] = {**spec, "kern": spec["kern"].to(torch.bfloat16),
                                       "proj": spec["proj"].to(torch.bfloat16)}
        if int(blob["layer"]) % 8 == 0:
            print(f"  [fit] layer {blob['layer']:2d} 捕获残差 {rel:.3f}"
                  f"（rank {int(spec['rank'])}/taps {a.taps}）", flush=True)
    mb = payload_mb(payload)
    save_payload(payload, Path(a.out) / PATCH_DIR)
    save_state(fit_layers=sorted(payload), fit_mb=mb, fit_rank=a.rank,
               fit_taps=a.taps, worst_capture_residual=round(worst, 4))
    print(f"[fit] {len(payload)} 层，谱核 {mb} MB，最差捕获残差 {worst:.3f}")
    phase("fit", t0)


# ────────────────────────────── 4 assemble ──────────────────────────────
def cmd_assemble(a) -> None:
    t0 = time.time()
    st = load_state()
    fitted = st.get("fit_layers", [])
    expect = st.get("targets") or []
    if a.require_count and len(fitted) != a.require_count:
        print(f"[assemble] 只有 {len(fitted)} 层谱核，要求 {a.require_count}：拒绝装配"
              f"（部分迁移比不迁移更危险）", flush=True)
        raise SystemExit(7)
    if sorted(fitted) != sorted(expect):
        print(f"[assemble] 谱核层号 {sorted(set(fitted) ^ set(expect))} 与 probe 不一致", flush=True)
        raise SystemExit(7)
    src, dst = Path(a.weights), Path(a.out)
    dst.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in src.iterdir():
        if p.name in (PATCH_DIR, "sgc_patch.json"):
            continue
        tgt = dst / p.name
        if tgt.exists() or tgt.is_symlink():
            continue
        if p.is_dir():
            (shutil.copytree if a.copy else
             (lambda s, d: d.symlink_to(s.resolve(), target_is_directory=True)))(p, tgt)
        else:
            (shutil.copy2 if a.copy else (lambda s, d: d.symlink_to(s.resolve())))(p, tgt)
        moved += 1
    patch = {
        "kind": "nb43-sgc-dense",
        "base": str(src.resolve()),
        "layers": sorted(fitted),
        "rank": st.get("fit_rank"), "taps": st.get("fit_taps"),
        "filters": f"{PATCH_DIR}/sgc_filters.pt",
        "how": ("from migration.qwen4_sgc import load_payload, patch_model; "
                "patch_model(model, load_payload(dir/'sgc_filters.pt'))"),
        "kept": "FFN/embed/lm_head/norm 原样继承；52 层 softmax 注意力全部替换",
        "copied": bool(a.copy),
        "note": "谱核以 bf16 存；装配后必须跑 verify，PPL >1.5× 判失败",
    }
    (dst / "sgc_patch.json").write_text(json.dumps(patch, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    print(f"[assemble] {dst}：{'复制' if a.copy else 'symlink'} {moved} 项，"
          f"谱核 {len(fitted)} 层")
    phase("assemble", t0)


# ────────────────────────────── 5 verify ──────────────────────────────
def cmd_verify(a) -> None:
    t0 = time.time()
    tok, model = load_model(a.weights, a.gpu_gb)
    payload = load_payload(Path(a.out) / PATCH_DIR / "sgc_filters.pt")
    dev = next(model.parameters()).device
    probes = ["北京是哪个国家的首都？", "17×23 等于多少？",
              "用一句话解释什么是谱卷积。", "写一个 Python 函数把列表反转。"]

    def run(tag: str) -> list:
        outs = []
        for q in probes:
            ids = tok(q, return_tensors="pt").input_ids.to(dev)
            with torch.no_grad():
                g = model.generate(input_ids=ids, max_new_tokens=a.max_new, do_sample=False,
                                   pad_token_id=(tok.eos_token_id or 0))
            outs.append(tok.decode(g[0, ids.shape[-1]:], skip_special_tokens=True).strip()[:120])
        print(f"[verify/{tag}] {outs}", flush=True)
        return outs

    before = run("teacher")
    n = patch_model(model, payload, arity=a.arity, verbose=False)
    print(f"[verify] 已替换 {n} 层（arity={a.arity}）", flush=True)
    try:
        after = run("student")
    except ValueError as exc:
        if "unpack" not in str(exc):
            raise
        print(f"[verify] attention 返回元数不对（{exc}），换 arity=3 重试", flush=True)
        n = patch_model(model, payload, arity=3, verbose=False)
        after = run("student")

    text = "人工智能是让机器具备感知、学习和推理能力的技术。" * 3
    ids = tok(text, return_tensors="pt").input_ids.to(dev)[:, :512]

    def ppl_of(m) -> float:
        with torch.no_grad():
            lg = m(input_ids=ids).logits.float()
        lp = torch.log_softmax(lg[:, :-1], -1)
        return float(torch.exp(-lp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1).mean()))

    # 学生态已替换；教师态重开一份，保证同语料同 tokenizer
    ppl_student = ppl_of(model)
    ratio = float("nan")
    ppl_teacher = None
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    _, fresh = load_model(a.weights, a.gpu_gb)
    ppl_teacher = ppl_of(fresh)

    # 流式一致性：随便取一层的谱核，整段 vs 逐 token
    spec = next(iter(payload.values()))
    m = SGCConvMixer(spec["kern"].shape[-1], spec["kern"].float(), spec["proj"].float(), a.taps)
    x = torch.randn(1, 64, spec["kern"].shape[-1])
    whole = m(x)[0]
    st, outs = None, []
    for t in range(64):
        o, st = m.step(x[0, t:t + 1], st)
        outs.append(o)
    step_diff = float((torch.cat(outs, 0) - whole[0]).abs().max())

    ratio = ppl_student / ppl_teacher if ppl_teacher else float("inf")
    print(f"[verify] PPL teacher {ppl_teacher:.2f} / student {ppl_student:.2f} = {ratio:.2f}×"
          f"（判据 ≤1.5）；流式差 {step_diff:.2e}", flush=True)
    verdict = {"ppl_teacher": round(ppl_teacher, 3), "ppl_student": round(ppl_student, 3),
               "ratio": round(ratio, 3), "ok": ratio <= 1.5,
               "student_step_diff": step_diff, "arity": a.arity,
               "teacher": before, "student": after,
               "degenerate": any((not x) or (x.count(x[:6]) > 3 and len(x) > 12) for x in after)}
    (Path(a.out) / "verify.json").write_text(json.dumps(verdict, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    save_state(verify=verdict)
    phase("verify", t0)
    print(f"[verify] {'PASS' if verdict['ok'] else 'FAIL'}（明细 {a.out}/verify.json）")


CMDS = {"probe": cmd_probe, "capture": cmd_capture, "fit": cmd_fit,
        "assemble": cmd_assemble, "verify": cmd_verify}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=list(CMDS) + ["all"])
    ap.add_argument("--weights", default="/home/user/models/Nanbeige4.3-33B-fp8")
    ap.add_argument("--out", default="/home/user/models/Nanbeige4.3-33B-sgc")
    ap.add_argument("--gpu-gb", type=float, default=58.0)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--taps", type=int, default=16)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--arity", type=int, default=2)
    ap.add_argument("--copy", action="store_true")
    ap.add_argument("--require-count", type=int, default=0)
    a = ap.parse_args(argv)
    if a.phase == "all":
        for name in CMDS:
            CMDS[name](a)
        st = load_state()
        print(f"\n[all] 累计 {st.get('total_min')} min，验收 {st.get('verify', {}).get('ok')}")
        return 0 if st.get("verify", {}).get("ok") else 4
    CMDS[a.phase](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
