"""SimplCore CLI — A2.0 full-stack TS2SC migration.

  ① + ② (gradient-free)
    python -m simplcore doctor
    python -m simplcore preflight --teacher $CKPT --out $OUT
    python -m simplcore convert   --teacher $CKPT --out $OUT [options]
    python -m simplcore verify    --out $OUT

  ③ real-activation distillation (TRAINING, MANDATORY)
    python -m simplcore cache     --teacher $CKPT --out $OUT
    python -m simplcore distill   --out $OUT [--layers all] [--steps 400]
    python -m simplcore eval      --out $OUT

  ④ capability verification
    python -m simplcore capability --out $OUT

  serving
    python -m simplcore chat      --out $OUT --prompt "..."
    python -m simplcore cost      --L 8192 --target qwen4-35b-a3b

A bare `convert` output is NOT a usable model (A2.0: end-to-end cosine
~0.057). Only `capability --out $OUT` with T5 passing counts.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _doctor() -> dict:
    out = {"python": sys.version.split()[0], "deps": {}}
    for name in ("numpy", "scipy", "safetensors", "autograd", "torch",
                 "transformers"):
        try:
            mod = __import__(name)
            out["deps"][name] = getattr(mod, "__version__", "ok")
        except Exception as e:
            out["deps"][name] = f"missing ({type(e).__name__})"
    out["cuda"] = False
    try:
        import torch
        out["cuda"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    out["method"] = "TS2SC/A2.0"
    out["stages"] = {"1_mapping": "gradient-free",
                     "2_kernel_fit": "gradient-free",
                     "3_activation_distill": "TRAINING (required)",
                     "4_capability": "evaluation (required)"}
    return out


def _out_of(args: list) -> str:
    for i, x in enumerate(args):
        if x == "--out" and i + 1 < len(args):
            return args[i + 1]
        if x.startswith("--out="):
            return x.split("=", 1)[1]
    return "."


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]

    if cmd == "version":
        from . import __version__
        print(json.dumps({"version": __version__, "method": "TS2SC/A2.0",
                          "bare_migration_is_usable": False,
                          "required_stage": "③ real-activation distillation"},
                         indent=2))
        return 0

    if cmd == "doctor":
        print(json.dumps(_doctor(), indent=2))
        return 0

    if cmd == "preflight":
        ap = argparse.ArgumentParser(prog="simplcore preflight")
        ap.add_argument("--teacher", required=True)
        ap.add_argument("--out", default="")
        ap.add_argument("--loop-recurrence", type=int, default=2)
        ap.add_argument("--precision", default="exact")
        a = ap.parse_args(rest)
        from .migrate.ts2sc_verify import preflight
        r = preflight(a.teacher, {"loop_recurrence": a.loop_recurrence,
                                  "mem_precision": a.precision})
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            with open(os.path.join(a.out, "preflight.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(r, fh, ensure_ascii=False, indent=2)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0

    if cmd == "convert":
        from .migrate.convert import main as convert_main
        convert_main(rest)
        return 0

    if cmd == "verify":
        ap = argparse.ArgumentParser(prog="simplcore verify")
        ap.add_argument("--out", required=True)
        a = ap.parse_args(rest)
        from .migrate.ts2sc_verify import (audit_conversion_report,
                                           audit_checkpoint,
                                           equivalence_contract)
        rep_path = os.path.join(a.out, "conversion_report.json")
        result = {"a2_stages_audited": "①② only",
                  "stage_3_required": True, "method": "TS2SC/A2.0"}
        if os.path.exists(rep_path):
            with open(rep_path, "r", encoding="utf-8") as fh:
                result["conversion"] = audit_conversion_report(json.load(fh))
        if os.path.exists(os.path.join(a.out, "config.json")):
            result["checkpoint"] = audit_checkpoint(a.out)
        result["cloud_equivalence_contract"] = equivalence_contract()
        result["ok"] = all(v.get("ok", True) for v in result.values()
                           if isinstance(v, dict) and "ok" in v)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["ok"] else 1

    if cmd in ("cache", "distill", "eval", "capability"):
        from .config import SimplCoreConfig
        with open(os.path.join(_out_of(rest), "config.json"), "r",
                  encoding="utf-8") as fh:
            cfg = SimplCoreConfig.from_dict(json.load(fh))

        if cmd == "cache":
            from .migrate.activation_distill import cache_real_activations
            ap = argparse.ArgumentParser(prog="simplcore cache")
            ap.add_argument("--teacher", required=True)
            ap.add_argument("--out", required=True)
            ap.add_argument("--corpus", default="")
            ap.add_argument("--layers", default="all")
            ap.add_argument("--seq-len", type=int, default=0)
            ap.add_argument("--batch", type=int, default=0)
            ap.add_argument("--device", default="")
            a = ap.parse_args(rest)
            r = cache_real_activations(
                a.teacher, a.out, cfg, corpus_path=a.corpus,
                layers=a.layers, seq_len=a.seq_len or None,
                batch=a.batch or None, device=a.device or None)
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0

        if cmd == "distill":
            from .migrate.activation_distill import distill_all
            ap = argparse.ArgumentParser(prog="simplcore distill")
            ap.add_argument("--out", required=True)
            ap.add_argument("--layers", default="")
            ap.add_argument("--steps", type=int, default=0)
            ap.add_argument("--mode", default="residual",
                            choices=["residual", "direct"])
            ap.add_argument("--device", default="")
            a = ap.parse_args(rest)
            r = distill_all(a.out, cfg, layers=a.layers or None,
                            steps=a.steps or None, mode=a.mode,
                            device=a.device or None)
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0

        if cmd == "eval":
            from .migrate.activation_distill import evaluate_distill
            ap = argparse.ArgumentParser(prog="simplcore eval")
            ap.add_argument("--out", required=True)
            ap.add_argument("--mode", default="residual")
            a = ap.parse_args(rest)
            r = evaluate_distill(a.out, cfg, mode=a.mode)
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0

        if cmd == "capability":
            from .migrate.capability import run_all
            ap = argparse.ArgumentParser(prog="simplcore capability")
            ap.add_argument("--out", required=True)
            ap.add_argument("--teacher", default="")
            ap.add_argument("--full", action="store_true")
            a = ap.parse_args(rest)
            r = run_all(a.out, cfg, teacher_dir=a.teacher, quick=not a.full)
            print(json.dumps(r, ensure_ascii=False, indent=2))
            return 0 if r["usable"] else 1

    if cmd == "chat":
        ap = argparse.ArgumentParser(prog="simplcore chat")
        ap.add_argument("--out", required=True)
        ap.add_argument("--prompt", required=True)
        ap.add_argument("--system", default="")
        ap.add_argument("--max-new-tokens", type=int, default=128)
        ap.add_argument("--temperature", type=float, default=0.7)
        ap.add_argument("--prefill", default="auto")
        a = ap.parse_args(rest)
        from .modeling_simplcore import SimplCoreForCausalLM
        model = SimplCoreForCausalLM.from_pretrained(a.out)
        r = model.chat(a.prompt, tokenizer_path=a.out,
                       system=a.system or None,
                       max_new_tokens=a.max_new_tokens,
                       temperature=a.temperature,
                       prefill_mode=a.prefill)
        print(r.get("text") or r["token_ids"])
        return 0

    if cmd == "cost":
        ap = argparse.ArgumentParser(prog="simplcore cost")
        ap.add_argument("--L", type=int, default=8192)
        ap.add_argument("--target", default="qwen3-30b-a3b")
        a = ap.parse_args(rest)
        from .config import SimplCoreConfig
        from .retrieval import cost_report
        cfg = SimplCoreConfig.from_qwen_moe(a.target)
        print(json.dumps({"target": a.target, "provisional": cfg.provisional,
                          "L": a.L, "ledger": cost_report(cfg, a.L),
                          "stage_1_2_gradient_steps": 0,
                          "stage_3_required": True}, indent=2))
        return 0

    print(f"unknown command: {cmd}\n")
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
