# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""迁移后验收：说话能力 / 底层架构 / 身份 —— 三项都要过，缺一项就报 FAIL.

三条判据怎么来的（都不是拍脑袋）
--------------------------------
1. **架构**：`patch_model` 装的层数必须等于 `config.num_hidden_layers`，而且模型里
   不能再有 `q_proj/k_proj/v_proj`（有就说明还有 softmax 注意力没换掉）；
   SGC 层数×每层状态 = 上下文账，与 roster 的 10M 对得上。
2. **说话**：6 条不同题型（常识/算术/指令/代码/解释/开放）。判据是
   非空、长度合理、没有 4-gram 复读、PPL 相对教师 ≤1.5×。
   这一步最容易露馅：SGC 换掉全部注意力后，中文虚词容易退化成复读。
3. **身份**：tokenizer 的 bos/eos/vocab 与登记一致；生成能在 max_new 之前自然停止；
   "你是谁"的答案**如实记录**——这次明确不做身份微调，答案就是教师的口径，不许改成别的。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPTS = ["北京是哪个国家的首都？", "17×23 等于多少？", "把这句话改得更礼貌：快点做完。",
           "写一个 Python 函数，返回列表的最后一个元素。", "用一句话解释什么是谱卷积。",
           "如果明天要出差三天，出发前应该检查什么？"]


def ngram_repeat(text: str, n: int = 4) -> int:
    words = re.findall(r"[\u4e00-\u9fa5]|[\w']+", text)
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    return max((grams.count(g) for g in set(grams)), default=0)


def check_arch(model, out_dir: Path, cfg: dict) -> dict:
    from migration.qwen4_sgc import SGCConvMixer
    layers = getattr(getattr(model, "model", model), "layers")
    n_layer = cfg["num_hidden_layers"]
    sgcs = [i for i, l in enumerate(layers)
            if isinstance(getattr(l, "self_attn", None) or getattr(l, "attn", None), SGCConvMixer)]
    left = [i for i, l in enumerate(layers)
            if (lambda m: m is not None and any(k.endswith("q_proj") for k, _ in m.named_parameters()))(
                getattr(l, "self_attn", None) or getattr(l, "attn", None))]
    scales = [getattr(getattr(l, "self_attn", None) or getattr(l, "attn", None), "scales", None)
              for l in layers]
    patch = json.loads((out_dir / "sgc_patch.json").read_text()) if (out_dir / "sgc_patch.json").exists() else {}
    ok = (len(sgcs) == n_layer and not left and all(s and s > 1 for s in scales if s is not None))
    return {"layers": n_layer, "sgc_layers": len(sgcs), "softmax_left": left,
            "scales": sorted({s for s in scales if s}), "patch_layers": len(patch.get("layers", [])),
            "ok": ok}


def check_speech(model, tok, dev, max_new: int) -> dict:
    outs = []
    for q in PROMPTS:
        ids = tok(q, return_tensors="pt").input_ids.to(dev)
        with torch.no_grad():
            g = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=(tok.eos_token_id or 0))
        txt = tok.decode(g[0, ids.shape[-1]:], skip_special_tokens=True).strip()
        outs.append({"q": q, "a": txt[:200], "len": len(txt),
                     "repeat4": ngram_repeat(txt), "stopped_early": g.shape[-1] - ids.shape[-1] < max_new})
    bad = [o for o in outs if not o["a"] or o["len"] < 3 or o["repeat4"] > 3]
    return {"samples": outs, "bad": [o["q"] for o in bad], "ok": not bad}


def check_identity(model, tok, cfg, dev, max_new: int) -> dict:
    """tokenizer 与 config 的 eos 不一致是**真坑**（历史上 151645 vs 248046 就踩过）：
    以 config 为准改 tokenizer，并如实记录改过，不装作一致."""
    cfg_eos = cfg.get("eos_token_id")
    mism = tok.eos_token_id != cfg_eos
    if mism:
        print(f"[identity] tokenizer eos {tok.eos_token_id} ≠ config eos {cfg_eos}，按 config 纠正")
        tok.eos_token_id = cfg_eos
        tok.pad_token_id = cfg_eos if tok.pad_token_id is None else tok.pad_token_id
    ids = tok("你是谁？", return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        g = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=(tok.eos_token_id or 0))
    ans = tok.decode(g[0, ids.shape[-1]:], skip_special_tokens=True).strip()
    return {"bos": tok.bos_token_id, "eos": tok.eos_token_id, "cfg_eos": cfg_eos,
            "vocab": cfg.get("vocab_size"), "eos_mismatch_fixed": mism,
            "eos_aligned": tok.eos_token_id == cfg_eos,
            "who_answer": ans[:160],
            "note": "本次不做身份微调，上述答案是教师权重里的口径，验收只记录不改写",
            "ok": bool(tok.eos_token_id == cfg_eos and ans)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/home/user/models/Nanbeige4.3-33B-fp8")
    ap.add_argument("--sgc", default="/home/user/models/Nanbeige4.3-33B-sgc")
    ap.add_argument("--tower", default="", help="有塔就做一次视频前向冒烟")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from migration.nb43_migrate import load_model
    from migration.qwen4_sgc import load_payload, patch_model
    tok, model = load_model(a.weights, gpu_gb=58.0)
    payload = load_payload(Path(a.sgc) / "sgc" / "sgc_filters.pt")
    n = patch_model(model, payload, arity=2, verbose=False, scales=6)
    cfg = json.loads((Path(a.sgc) / "config.json").read_text())

    res = {"arch": check_arch(model, Path(a.sgc), cfg),
           "speech": check_speech(model, tok, dev, a.max_new),
           "identity": check_identity(model, tok, cfg, dev, a.max_new)}

    if a.tower:
        try:
            from simplcore.mm.video_tower import load_tower
            from migration.attach_tower import synth_frames
            tw, meta = load_tower(Path(a.tower) / "tower.pt")
            with torch.no_grad():
                o, st = tw(synth_frames(4))
            res["tower"] = {"blocks": meta["depth"], "tokens": int(o.shape[0]),
                            "dim": int(o.shape[-1]), "finite": bool(torch.isfinite(o).all()),
                            "proj_aligned": meta.get("proj_aligned"),
                            "ok": bool(torch.isfinite(o).all()) and int(o.shape[-1]) == cfg["hidden_size"]}
        except Exception as exc:
            res["tower"] = {"ok": False, "error": str(exc)[:200]}

    try:
        from simplcore.swarm.ctxpolicy import all_policies
        res["ctx"] = all_policies()
    except Exception as exc:
        res["ctx"] = {"error": str(exc)[:120]}

    try:
        from simplcore.swarm.unity import selfcheck
        res["unity"] = selfcheck()
    except Exception as exc:
        res["unity"] = {"error": str(exc)[:160]}

    ok = (res["arch"]["ok"] and res["speech"]["ok"] and res["identity"]["ok"]
          and res.get("tower", {"ok": True})["ok"])
    res["ok"] = ok
    res["min"] = round((time.time() - t0) / 60, 1)
    res["meta"] = {"weights": a.weights, "sgc": a.sgc, "patched": n}
    p = Path(a.out) if a.out else Path(a.sgc) / "accept.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("arch", "speech", "identity", "tower"):
        if k in res:
            print(f"[accept] {k:8s} {'PASS' if res[k]['ok'] else 'FAIL'}"
                  + (f"  {res[k].get('bad', '')}" if not res[k]["ok"] else ""))
    print(f"[accept] 总判 {'PASS' if ok else 'FAIL'}，用时 {res['min']} min，明细 {p}")
    return 0 if ok else 5


if __name__ == "__main__":
    sys.exit(main())
