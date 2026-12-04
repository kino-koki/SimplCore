# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""开机第一次的"摸一遍"：每个模型只做**一次最小前向**，然后立刻放卡.

为什么不做成四个脚本
--------------------
四个模型四次加载，写四份几乎一样的"读权重→取第一个 token→释放"逻辑，
改一次要改四处。这里一份代码、五个 key，差异只在 ``ADAPTERS`` 里那几行。

纪律（配合 ``tools/gpu_guard.py`` 使用）
--------------------------------------
* 默认只露 0 号卡（``HIP_VISIBLE_DEVICES=0``）；
* 跑完必须 ``del`` + ``empty_cache``，最后打印"释放后剩余"，
  由 guard 复核是否真掉回 0；
* 任何一个模型加载失败就记一行，**继续下一个**，不整体退出——
  开机第一次最怕"第一个报错就全停"，那等于白开机；
* ``--dry`` 不加载任何权重，只校验目录与 config，本地也能跑。

用法::

    python3 scripts/model_smoke.py --key qwen3.8-27b-fp8 --weights /root/models/qwen3.8-27b-fp8
    python3 scripts/model_smoke.py --all --dest /root/models            # 五个全摸一遍
    python3 scripts/model_smoke.py --all --dest /root/models --dry
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")

KEYS = ("qwen3.8-27b-fp8", "aescode-8b", "sophon-realtime-4b", "gui-owl-1.5-4b",
        "sensenova-loop-9b")

PROMPTS = {
    "qwen3.8-27b-fp8": "用一句话说明你是谁，再说 17×23 等于多少。",
    "aescode-8b": ("你是前端路由。只输出 JSON：{\"route\": \"<专家名>\", "
                   "\"why\": \"<十个字内>\"}。用户说：帮我看看这张报错的截图。"),
    "gui-owl-1.5-4b": "看屏幕：一个写着「确定」的蓝色按钮在右下角。要确认它，输出点击坐标。",
    "sophon-realtime-4b": "(音频 1 秒静音，只验通路)",
    "sensenova-loop-9b": "北京是哪个国家的首都？",
}


def _torch():
    import torch
    return torch


def report_gpu(tag: str) -> dict:
    try:
        torch = _torch()
        if not torch.cuda.is_available():
            print(f"[{tag}] 无可用加速卡（torch.cuda.is_available()=False）")
            return {"cuda": False}
        free, total = torch.cuda.mem_get_info(0)
        peak = torch.cuda.max_memory_allocated(0) / 2 ** 30
        print(f"[{tag}] 卡0 峰值 {peak:.2f} GB / 剩余 {free / 2 ** 30:.1f} GB")
        return {"cuda": True, "peak_gb": round(peak, 2), "free_gb": round(free / 2 ** 30, 1)}
    except Exception as exc:                       # 没有卡也不该崩
        print(f"[{tag}] 取显存失败：{exc}")
        return {"cuda": False, "err": str(exc)[:80]}


def free_all():
    gc.collect()
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def load_causal(weights: str, dtype="auto"):
    """普通的 decoder-only：Qwen3.8 / Loop 都走这条。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(weights, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        weights, dtype=dtype, device_map={"": 0}, trust_remote_code=True,
        low_cpu_mem_usage=True)
    model.eval()
    return tok, model


def gen_causal(tok, model, prompt: str, max_new: int = 48) -> str:
    torch = _torch()
    msgs = [{"role": "user", "content": prompt}]
    try:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        text = prompt
    ids = tok(text, return_tensors="pt").to(0)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    dt = time.time() - t0
    new = out[0][ids["input_ids"].shape[-1]:]
    return f"{tok.decode(new, skip_special_tokens=True).strip()}  [{dt:.1f}s]"


def smoke_qwen(weights: str, dry: bool) -> dict:
    if dry:
        return {"ok": True, "dry": True}
    tok, model = load_causal(weights)
    txt = gen_causal(tok, model, PROMPTS["qwen3.8-27b-fp8"])
    del model
    return {"ok": True, "out": txt[:200]}


def smoke_aescode(weights: str, dry: bool) -> dict:
    if dry:
        return {"ok": True, "dry": True}
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(weights, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        weights, dtype="auto", device_map={"": 0}, trust_remote_code=True,
        low_cpu_mem_usage=True).eval()
    msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPTS["aescode-8b"]}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = proc(text, return_tensors="pt").to(0)
    torch = _torch()
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=48, do_sample=False)
    txt = proc.batch_decode(out[:, ids["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
    del model
    try:
        json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        parse = "JSON 可解析"
    except Exception:
        parse = "不是纯 JSON（路由要再做兜底解析）"
    return {"ok": True, "out": txt.strip()[:200], "parse": parse}


def smoke_gui(weights: str, dry: bool) -> dict:
    """GUI-Owl：给一张合成截图（纯色 + 一个方块当按钮），看它输不输出坐标."""
    if dry:
        return {"ok": True, "dry": True}
    import numpy as np
    from PIL import Image, ImageDraw
    from transformers import AutoProcessor
    img = Image.new("RGB", (720, 1280), (245, 245, 247))
    d = ImageDraw.Draw(img)
    d.rectangle([540, 1120, 690, 1200], fill=(30, 120, 240))
    d.text((560, 1145), "OK", fill=(255, 255, 255))
    proc = AutoProcessor.from_pretrained(weights, trust_remote_code=True)
    cls = None
    for name in ("Qwen2_5_VLForConditionalGeneration", "Qwen2VLForConditionalGeneration",
                 "AutoModelForImageTextToText"):
        try:
            mod = __import__("transformers", fromlist=[name])
            cls = getattr(mod, name)
            break
        except AttributeError:
            continue
    if cls is None:
        raise RuntimeError("transformers 里找不到 Qwen2.5-VL 系列类，先确认依赖版本")
    model = cls.from_pretrained(weights, dtype="auto", device_map={"": 0},
                                trust_remote_code=True, low_cpu_mem_usage=True).eval()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text",
            "text": PROMPTS["gui-owl-1.5-4b"]}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], return_tensors="pt").to(0)
    torch = _torch()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    n_in = inputs["input_ids"].shape[-1]
    txt = proc.batch_decode(out[:, n_in:], skip_special_tokens=True)[0].strip()
    del model
    return {"ok": True, "out": txt[:200]}


def smoke_sophon(weights: str, dry: bool) -> dict:
    """双工语音：不评估音质，只验"权重能加载 + 音频塔前向不吃错 dtype"."""
    if dry:
        return {"ok": True, "dry": True}
    from transformers import AutoProcessor, AutoModel
    proc = AutoProcessor.from_pretrained(weights, trust_remote_code=True)
    model = AutoModel.from_pretrained(weights, dtype="auto", device_map={"": 0},
                                      trust_remote_code=True, low_cpu_mem_usage=True).eval()
    import numpy as np
    torch = _torch()
    wav = torch.zeros(1, 16000)                        # 1 s 静音
    try:
        inputs = proc(audio=[np.zeros(16000, dtype="float32")], return_tensors="pt").to(0)
    except Exception as exc:
        return {"ok": True, "out": f"processor 不接受纯音频入参（{type(exc).__name__}），"
                                   f"按仓库 README 的流式接口验；权重已成功加载"}
    with torch.no_grad():
        out = model(**inputs)
    keys = list(out.keys()) if hasattr(out, "keys") else ["<tensor>"]
    del model
    return {"ok": True, "out": f"前向通过，输出字段 {keys[:6]}"}


ADAPTERS = {
    "qwen3.8-27b-fp8": smoke_qwen,
    "sensenova-loop-9b": smoke_qwen,
    "aescode-8b": smoke_aescode,
    "gui-owl-1.5-4b": smoke_gui,
    "sophon-realtime-4b": smoke_sophon,
}


def run_one(key: str, weights: Path, dry: bool) -> dict:
    t0 = time.time()
    print(f"\n=== {key}  ({weights}) ===", flush=True)
    try:
        exists = weights.exists()
    except OSError as exc:
        exists = False
        print(f"[warn] 目录不可读（{exc.__class__.__name__}）", flush=True)
    if not exists:
        print("[miss] 目录不存在", flush=True)
        return {"key": key, "ok": False, "why": "目录不存在", "sec": 0}
    cfg = weights / "config.json"
    if cfg.exists():
        try:
            d = json.loads(cfg.read_text())
            print(f"[cfg] model_type={d.get('model_type')} "
                  f"dtype={d.get('torch_dtype') or d.get('dtype')} "
                  f"L={d.get('num_hidden_layers')}", flush=True)
        except ValueError as exc:
            print(f"[cfg] 解析失败 {exc}", flush=True)
    res = {"key": key}
    try:
        res.update(ADAPTERS[key](str(weights), dry))
        print(f"[out] {res.get('out')}", flush=True)
        if res.get("parse"):
            print(f"[parse] {res['parse']}", flush=True)
    except Exception as exc:
        res = {"key": key, "ok": False, "why": f"{type(exc).__name__}: {str(exc)[:160]}"}
        print(f"[fail] {res['why']}", flush=True)
    res["gpu"] = report_gpu(key)
    res["sec"] = round(time.time() - t0, 1)
    free_all()
    report_gpu(key + "/after-free")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", choices=KEYS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--weights", default="")
    ap.add_argument("--dest", default="/root/models")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    if a.all:
        targets = [(k, Path(a.dest) / k) for k in KEYS]
    elif a.key:
        targets = [(a.key, Path(a.weights or (Path(a.dest) / a.key)))]
    else:
        ap.error("要 --key 或 --all")
    torch = _torch()
    print(f"[env] torch {torch.__version__} cuda={torch.cuda.is_available()}", flush=True)
    if not torch.cuda.is_available():
        print("[warn] 没有加速卡，--dry 以外会失败；先 --dry 验目录", flush=True)

    results = [run_one(k, w, a.dry) for k, w in targets]
    ok = sum(1 for r in results if r.get("ok"))
    print(f"\n[summary] {ok}/{len(results)} 可加载")
    for r in results:
        if not r.get("ok"):
            print(f"  [miss] {r['key']}: {r.get('why')}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"when": time.strftime("%FT%TZ", time.gmtime()),
                                            "results": results},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[json] {a.json}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
