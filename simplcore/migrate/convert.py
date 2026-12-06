"""A2.0 stages ①②: convert a real Qwen / Llama / Qwen4-MoE checkpoint.

NO TRAINING IN THIS MODULE — BUT TRAINING IS REQUIRED AFTER IT.
=============================================================
This module is gradient-free (`stage_1_2_gradient_steps = 0`) and pulls the
FULL teacher tensor inventory through deterministic tensor algebra
(see migrate/ts2sc.py):

  * verbatim: embed / norms / router / all experts / shared expert / lm_head
  * qkv->CAMM: GQA-folded q,k,v,o + biases + q_norm/k_norm
  * attn->spectral: eig(Wv@Wo) -> {r,w,c,z}, W_mix = normalize(Wo@Wv)
  * loop: analytic contraction gates from the spectral radius

The output is a BARE INITIALISATION: 86.6% of teacher weights are bitwise
copies and round-0 loop is the teacher path, but upstream A2.0 measured bare
end-to-end cosine ~0.057. It does NOT reliably speak yet. Stage ③
(`migrate/activation_distill.py`) and stage ④ (`migrate/capability.py`)
are MANDATORY. The report says so in four separate fields.

Pipeline
  1. read the REAL config.json -> SimplCoreConfig (no guessed dimensions)
  2. stream model.safetensors shard by shard, so a 35B model never has to fit
     in host RAM at once; --progress makes cloud runs resumable
  3. copy / fold / derive every tensor; unknown tensors are a HARD ERROR
  4. write config.json (auto_map), tokenizer files, TS2SC manifest + report

CLI
  python -m simplcore convert --teacher $CKPT --out $OUT --dry-run
  python -m simplcore convert --teacher $CKPT --out $OUT \
      --loop-mode additive --loop-recurrence 4 --precision exact \
      --ts2sc-tau 2.0 --ts2sc-mix-scale 1.0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import defaultdict

import numpy as np

from ..config import SimplCoreConfig
from ..functional import build_params
from ..loop import loop_init_plan, describe as loop_describe
from ..purity import (assert_state_dict_clean, assert_conversion_clean,
                      compatibility_contract)
from ..retrieval import cost_report
from .qwen_spec import load_hf_config, config_from_hf
from .weight_map import classify, dest_shape
from .ts2sc import ts2sc_layer, ts2sc_manifest


def _to_f32(a) -> np.ndarray:
    """fp16 / bf16 / fp32 -> float32 (ml_dtypes.bfloat16 safe)."""
    arr = np.asarray(a)
    dt = arr.dtype
    if dt == np.float32:
        return arr
    if dt == np.float16:
        return arr.astype(np.float32)
    if "bfloat" in str(dt):
        u = arr.view(np.uint16).astype(np.uint32)
        return (u << np.uint32(16)).view(np.float32)
    try:
        return arr.astype(np.float32)
    except Exception:
        u = arr.view(np.uint16).astype(np.uint32)
        return (u << np.uint32(16)).view(np.float32)


def _iter_shards(teacher_dir: str, progress: dict):
    """Yield (shard_name, [(name, array)]) lazily; resume skips done shards."""
    from safetensors.numpy import load_file
    idx = os.path.join(teacher_dir, "model.safetensors.index.json")
    done = set(progress.get("done_shards", []))
    if os.path.exists(idx):
        with open(idx, "r", encoding="utf-8") as fh:
            wmap = json.load(fh)["weight_map"]
        by_file = defaultdict(list)
        for name, fn in wmap.items():
            by_file[fn].append(name)
        for fn in sorted(by_file):
            if fn in done:
                continue
            tensors = load_file(os.path.join(teacher_dir, fn))
            yield fn, [(n, tensors[n]) for n in by_file[fn] if n in tensors]
            del tensors
            progress["done_shards"].append(fn)
    else:
        single = os.path.join(teacher_dir, "model.safetensors")
        if not os.path.exists(single):
            raise FileNotFoundError(
                f"no model.safetensors(.index.json) in {teacher_dir}")
        if "single" not in done:
            tensors = load_file(single)
            yield "single", list(tensors.items())
            progress["done_shards"].append("single")


def _flatten(params: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in params.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, np.ndarray):
            out[key] = np.ascontiguousarray(v)
    return out


def _blk_dest(parts: list) -> tuple[str, list]:
    """Split 'blocks.0.<...>' into (top_key, remaining_parts)."""
    return f"{parts[0]}.{parts[1]}", parts[2:]


def unflatten(flat: dict) -> dict:
    """Rebuild the parameter container used by functional.py.

    Convention (shared with build_params / _flatten):
      * top-level keys stay flat: "embed.weight", "loop.gate"
      * block keys are "blocks.N"; inside a block, norm keys stay flat
        ("ln1.weight") while mixer/moe/memory are nested dicts.
    This mirrors write_map destinations exactly, so a converted checkpoint
    loads without a single rename.
    """
    out = {}
    for key, arr in flat.items():
        parts = key.split(".")
        if parts[0] == "blocks" and len(parts) >= 3:
            top, rest = _blk_dest(parts)
            blk = out.setdefault(top, {})
            if len(rest) == 2 and rest[0] in ("ln1", "ln2"):
                blk[f"{rest[0]}.{rest[1]}"] = arr
            else:
                node = blk
                for p in rest[:-1]:
                    node = node.setdefault(p, {})
                node[rest[-1]] = arr
        else:
            out[key] = arr
    return out


def _assign(params, dest, arr):
    parts = dest.split(".")
    if parts[0] == "blocks" and len(parts) >= 3:
        top, rest = _blk_dest(parts)
        blk = params.setdefault(top, {})
        flat_key = ".".join(rest)
        if flat_key in blk or (len(rest) == 2 and rest[0] in ("ln1", "ln2")):
            blk[flat_key] = arr
        else:
            node = blk
            for p in rest[:-1]:
                node = node.setdefault(p, {})
            node[rest[-1]] = arr
    else:
        params[dest] = arr


def _assign_expert(params, base, j, arr):
    parts = base.split(".")
    blk = params[f"{parts[0]}.{parts[1]}"]
    kind = parts[3]
    buf = blk["moe"].get(kind)
    if not isinstance(buf, np.ndarray):
        E = params["_num_experts"]
        I, D = params["_moe_I"], params["_hidden"]
        shape = (E, D, I) if kind == "down" else (E, I, D)
        buf = np.zeros(shape, dtype=np.float32)
        blk["moe"][kind] = buf
    buf[j] = arr


def _merge_attention(groups, cfg):
    """cycle mode folds several teacher layers onto one physical block.
    Deterministic reduction only (first / mean / last) — no optimisation."""
    out = {}
    for block, items in groups.items():
        items.sort(key=lambda x: x[0])
        strat = cfg.loop_init_from_teacher
        if strat == "first":
            chosen = dict(items[0][1])
        elif strat == "last":
            chosen = dict(items[-1][1])
        else:
            keys = set().union(*(set(d) for _, d in items))
            chosen = {}
            for k in keys:
                vals = [d[k] for _, d in items if k in d]
                if vals and all(v.shape == vals[0].shape for v in vals):
                    chosen[k] = np.mean(np.stack(vals), axis=0)
                elif vals:
                    chosen[k] = vals[0]
        out[block] = chosen
    return out


def convert(teacher_dir: str, out_dir: str, dtype: str = "float16",
            dry_run: bool = False, shard_gb: float = 4.0,
            overrides: dict | None = None, seed: int = 0,
            progress_path: str | None = None) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    hf = load_hf_config(teacher_dir)
    cfg = config_from_hf(hf, **(overrides or {}))
    params = build_params(cfg, seed=seed)
    params["_num_experts"] = cfg.num_experts
    params["_moe_I"] = cfg.moe_intermediate_size
    params["_hidden"] = cfg.hidden_size

    loop_plan = loop_init_plan(cfg)
    report = {
        "method": "TS2SC/A2.0",
        "a2_stages": {"1_architecture_mapping": "complete",
                      "2_kernel_fitting": "complete",
                      "3_real_activation_distill": "REQUIRED",
                      "4_capability_verification": "pending",
                      "5_simplunity_fusion": "planned"},
        "bare_migration": True,
        "usable_model": False,
        "requires_activation_distill": cfg.a2_requires_distill,
        "stage_1_2_gradient_steps": 0,
        "stage_3_is_training": cfg.a2_activation_distill,
        "upstream_bare_warning": "A2.0 measured bare end-to-end cosine ~0.057; "
                                 "mixer cosine 0.1024 -> 0.6659 @195 steps",
        "model_family": cfg.model_family,
        "architectures": cfg.architectures,
        "kernel_fit": cfg.a2_kernel_fit,
        "teacher": teacher_dir,
        "teacher_name": hf.get("_name_or_path", cfg.teacher_name),
        "model_type": hf.get("model_type", ""),
        "provisional": cfg.provisional,
        "dtype": dtype, "dry_run": dry_run,
        "accepted": [], "converted": [], "dropped": [], "unknown": [],
        "shape_mismatch": [], "attention_bias_preserved": [],
        "ts2sc_layers": [], "accepted_count": 0,
        "output_tensors": 0, "output_params": 0,
        "loop": {"plan": loop_plan, "describe": loop_describe(cfg)},
        "cost": cost_report(cfg, 8192),
        "compatibility": compatibility_contract(cfg),
        "fold_only": loop_plan["fold_only"],
        "precision": cfg.mem_precision,
    }

    progress = {"done_shards": []}
    if progress_path and os.path.exists(progress_path):
        with open(progress_path, "r", encoding="utf-8") as fh:
            progress = json.load(fh)

    attn_groups = defaultdict(list)     # block -> [(src_layer, tensors)]
    expert = defaultdict(list)          # (base, j) -> [(src_layer, array)]
    direct = defaultdict(list)          # dest     -> [(src_layer, array)]
    folding = bool(loop_plan["folded"])

    for shard_name, items in _iter_shards(teacher_dir, progress):
        for name, tensor in items:
            cat, dest = classify(name, cfg)
            if cat in ("dropped", "unknown"):
                report[cat].append(name)
                continue
            if cat == "converted":
                m = re.match(r"blocks\.(\d+)\.memory\.(\w+)$", dest or "")
                if not m:
                    report["unknown"].append(name)
                    continue
                block, kind = int(m.group(1)), m.group(2)
                src = int(re.search(r"layers\.(\d+)\.", name).group(1))
                entry = next((d for l, d in attn_groups[block] if l == src), None)
                if entry is None:
                    entry = {}
                    attn_groups[block].append((src, entry))
                entry[kind] = _to_f32(tensor)
                if kind.endswith("_bias"):
                    report["attention_bias_preserved"].append(name)
                report["converted"].append({"name": name, "dest": dest})
                continue

            arr = _to_f32(tensor)
            if dest.endswith("moe.shared_gate_coef"):
                arr = arr.reshape(-1)[:1]
            expected = dest_shape(dest, cfg)
            if expected is not None and tuple(arr.shape) != tuple(expected):
                report["shape_mismatch"].append(
                    {"name": name, "dest": dest, "got": list(arr.shape),
                     "expected": list(expected)})
                continue
            report["accepted_count"] += 1
            report["accepted"].append({"name": name, "dest": dest,
                                       "shape": list(arr.shape)})
            lm = re.search(r"layers\.(\d+)\.", name)
            src_layer = int(lm.group(1)) if lm else 0
            m = re.match(r"(blocks\.\d+\.moe\.(?:gate|up|down))\[(\d+)\]$", dest)
            if m:
                expert[(m.group(1), int(m.group(2)))].append((src_layer, arr))
                continue
            if not dry_run:
                if folding and dest.startswith("blocks."):
                    direct[dest].append((src_layer, arr))
                else:
                    _assign(params, dest, arr)
        if progress_path:
            with open(progress_path, "w", encoding="utf-8") as fh:
                json.dump(progress, fh)

    if not dry_run:
        def _reduce(items):
            items = sorted(items, key=lambda x: x[0])
            if cfg.loop_init_from_teacher == "first":
                return items[0][1]
            if cfg.loop_init_from_teacher == "last":
                return items[-1][1]
            if all(a.shape == items[0][1].shape for _, a in items):
                return np.mean(np.stack([a for _, a in items]), axis=0)
            return items[0][1]

        for (base, j), items in expert.items():
            _assign_expert(params, base, j, _reduce(items))
        for dest, items in direct.items():
            _assign(params, dest, _reduce(items))

        merged = _merge_attention(attn_groups, cfg)
        gate_logits = []
        for block, t in merged.items():
            if not all(k in t for k in ("q_proj", "k_proj", "v_proj", "o_proj")):
                report["shape_mismatch"].append(
                    {"block": block, "error": "incomplete attention tensors",
                     "present": sorted(t)})
                continue
            # ---- TS2SC: three analytic moves in one call -------------------
            out = ts2sc_layer(t, cfg, seed=seed + block)
            params[f"blocks.{block}"]["mixer"] = out["mixer"]
            params[f"blocks.{block}"]["memory"] = out["memory"]
            gate_logits.append(out["loop_gate_logits"])
            report["ts2sc_layers"].append({
                "block": block, "meta": out["meta"],
                "pole_source": "eig(Wv@Wo)", "gradient_steps": 0})
        if gate_logits:
            params["loop.gate"] = np.mean(np.stack(gate_logits), axis=0)
        if cfg.tie_word_embeddings:
            params["lm_head.weight"] = params["embed.weight"]
        for k in ("_num_experts", "_moe_I", "_hidden"):
            params.pop(k, None)

    flat = _flatten({k: v for k, v in params.items() if not k.startswith("_")})
    if cfg.tie_word_embeddings:
        flat.pop("lm_head.weight", None)      # reconstructed at load time
        report["tied_lm_head_stored_once"] = True

    dests = {a["dest"] for a in report["accepted"]}
    missing = [c for c in ("embed.weight", "final_norm.weight")
               if c not in dests]
    if missing:
        report["shape_mismatch"].append(
            {"error": "missing critical teacher tensors", "missing": missing})
    assert_state_dict_clean(flat)
    assert_conversion_clean(report, strict=True)
    report["output_tensors"] = len(flat)
    report["output_params"] = int(sum(a.size for a in flat.values()))

    layer_meta = report["ts2sc_layers"][0]["meta"] if report["ts2sc_layers"] else {}
    report["ts2sc_manifest"] = ts2sc_manifest(cfg, layer_meta, loop_plan)

    if not dry_run:
        _save_checkpoint(flat, out_dir, dtype, shard_gb)
        cfg.save(os.path.join(out_dir, "config.json"))
        report["tokenizer_files"] = _copy_tokenizer(teacher_dir, out_dir)
        report["config"] = cfg.to_dict()
        with open(os.path.join(out_dir, "ts2sc_manifest.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(report["ts2sc_manifest"], fh, ensure_ascii=False, indent=2)
        with open(os.path.join(out_dir, "compatibility_manifest.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"method": "TS2SC", "gradient_steps": 0,
                       "compatibility": report["compatibility"],
                       "loop": report["loop"],
                       "cost": report["cost"]}, fh, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "conversion_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    return report


def _save_checkpoint(flat: dict, out_dir: str, dtype: str, shard_gb: float):
    from safetensors.numpy import save_file
    cast = (lambda a: a.astype(np.float16)) if dtype == "float16" else \
           (lambda a: a.astype(np.float32))
    max_bytes = int(shard_gb * (1 << 30))
    shards, cur, size = [], {}, 0
    for name, a in flat.items():
        b = np.ascontiguousarray(cast(a))
        if cur and size + b.nbytes > max_bytes:
            shards.append(cur)
            cur, size = {}, 0
        cur[name] = b
        size += b.nbytes
    if cur:
        shards.append(cur)
    index = {}
    for i, sh in enumerate(shards):
        fn = "model.safetensors" if len(shards) == 1 else \
             f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(sh, os.path.join(out_dir, fn),
                  metadata={"format": "np", "simplcore": "0.4-ts2sc"})
        for k in sh:
            index[k] = fn
    if len(shards) > 1:
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w",
                  encoding="utf-8") as fh:
            json.dump({"metadata": {"total_size": sum(
                a.nbytes for sh in shards for a in sh.values())},
                       "weight_map": index}, fh, indent=2)


def _copy_tokenizer(teacher_dir: str, out_dir: str):
    names = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
             "merges.txt", "special_tokens_map.json", "generation_config.json",
             "added_tokens.json", "chat_template.jinja", "tokenizer.model")
    copied = []
    for n in names:
        src = os.path.join(teacher_dir, n)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir, n))
            copied.append(n)
    return copied


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="simplcore convert (A2.0 stages ①②)",
        description="Gradient-free TS2SC migration. Output is a BARE "
                    "initialisation; stage ③ real-activation distillation "
                    "is MANDATORY before use.")
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--dry-run", action="store_true",
                    help="tensor audit only, no weights written")
    ap.add_argument("--full-q", action="store_true",
                    help="keep full n_q*head_dim query width")
    ap.add_argument("--position-mode", default="none",
                    choices=["none", "alibi_like", "rotary_replay"])
    ap.add_argument("--loop-mode", default="additive",
                    choices=["none", "additive", "cycle"])
    ap.add_argument("--loop-recurrence", type=int, default=2)
    ap.add_argument("--loop-physical-blocks", type=int, default=0)
    ap.add_argument("--loop-init", default="first",
                    choices=["first", "mean", "last"])
    ap.add_argument("--precision", default="exact",
                    choices=["exact", "balanced", "cheap"])
    ap.add_argument("--enable-copy", action="store_true",
                    help="enable hard pointer logits (TS2SC copy scale)")
    ap.add_argument("--copy-scale", type=float, default=0.0)
    ap.add_argument("--ts2sc-tau", type=float, default=2.0)
    ap.add_argument("--ts2sc-mix-scale", type=float, default=1.0)
    ap.add_argument("--ts2sc-loop-gate", type=float, default=1.0)
    ap.add_argument("--shard-gb", type=float, default=4.0)
    ap.add_argument("--progress", default="")
    a = ap.parse_args(argv)
    ov = {
        "proj_reduce": "full" if a.full_q else "group_mean",
        "position_mode": a.position_mode,
        "loop_mode": a.loop_mode,
        "loop_enabled": a.loop_mode != "none",
        "loop_recurrence": a.loop_recurrence,
        "loop_physical_blocks": a.loop_physical_blocks,
        "loop_init_from_teacher": a.loop_init,
        "mem_precision": a.precision,
        "mem_copy_scale": a.copy_scale if a.enable_copy else 0.0,
        "ts2sc_pole_tau": a.ts2sc_tau,
        "ts2sc_mix_scale": a.ts2sc_mix_scale,
        "ts2sc_loop_gate": a.ts2sc_loop_gate,
        "ts2sc_copy_scale": a.copy_scale if a.enable_copy else 0.0,
    }
    r = convert(a.teacher, a.out, dtype=a.dtype, dry_run=a.dry_run,
                overrides=ov, progress_path=a.progress or None)
    print(json.dumps({
        "method": r["method"], "a2_stages_1_2_gradient_steps": 0,
        "bare_migration": True, "usable_model": False,
        "next": "python -m simplcore cache / distill / capability",
        "accepted": r["accepted_count"],
        "converted": len(r["converted"]),
        "ts2sc_layers": len(r["ts2sc_layers"]),
        "dropped": len(r["dropped"]), "unknown": len(r["unknown"]),
        "shape_mismatch": len(r["shape_mismatch"]),
        "output_params": r["output_params"], "fold_only": r["fold_only"],
    }, indent=2))


if __name__ == "__main__":
    main()
