# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""开机第一次跑之前，先离线把账对完（不占卡、不烧额度）.

check 四件事：

1. 权重齐不齐：按 manifest 的 ``size_gb`` 与 ``verify`` 通配对每个目录；
2. 配置可解析：``config.json`` 读得出、``model_type`` 认得（判断是不是 fp8/fp16）；
3. 显存排得下：调 ``residency.plan`` 走一遍典型序列（对话 → 点屏幕 → 语音），
   把"要踢谁、换入几秒"打出来；
4. 打印下一步实跑命令（每条都套 ``gpu_guard``，带死线）。

用法::

    python3 tools/preflight.py                       # 默认 /root/models
    python3 tools/preflight.py --dest /root/models --json runs/preflight.json
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simplcore.swarm.residency import Resident, plan          # noqa: E402
from simplcore.swarm.roster import BUDGET_GB, ROSTER, get    # noqa: E402


def files_of(d: Path) -> list[Path]:
    try:
        return [p for p in d.rglob("*") if p.is_file()]
    except OSError:
        return []


def check_weights(dest: Path, specs: dict) -> list[dict]:
    out = []
    for key, sp in specs.items():
        d = dest / key
        fs = files_of(d)
        gb = sum(p.stat().st_size for p in fs) / 2 ** 30 if fs else 0.0
        exp = float(sp.get("size_gb", 0) or 0)
        missing_pat = []
        names = [p.as_posix() for p in fs]
        for pat in sp.get("verify", []):
            hit = any(fnmatch.fnmatch(n, pat) or fnmatch.fnmatch(n, "*/" + pat)
                      for n in names)
            if not hit:
                missing_pat.append(pat)
        ok = bool(fs) and (exp == 0 or gb >= exp * 0.98) and not missing_pat
        out.append({"key": key, "dir": str(d), "gb": round(gb, 2), "expect": exp,
                    "files": len(fs), "missing": missing_pat, "ok": ok})
    return out


def check_configs(specs: dict, dest: Path) -> list[dict]:
    out = []
    for key in specs:
        cfg = dest / key / "config.json"
        try:
            d = json.loads(cfg.read_text())
        except (OSError, ValueError) as exc:
            out.append({"key": key, "ok": False, "why": str(exc)[:80]})
            continue
        out.append({"key": key, "ok": True,
                    "model_type": d.get("model_type"),
                    "dtype": d.get("torch_dtype") or d.get("dtype"),
                    "layers": d.get("num_hidden_layers"),
                    "hidden": d.get("hidden_size")})
    return out


def residency_walk(ctx: int = 8192) -> list[str]:
    """典型序列：对话(27B) → 路由(AesCode) → 点屏幕(GUI-Owl) → 语音(Sophon) → 回对话."""
    cur = []
    lines = []
    def tick(i):
        for r in cur:
            r.last_used = r.last_used or i
    seq = ["qwen3.8-27b", "aescode-8b", "gui-owl-1.5-4b", "sophon-realtime-4b", "qwen3.8-27b"]
    for i, want in enumerate(seq, 1):
        p = plan(cur, want, ctx=ctx, tick=i)
        lines.append(f"  {i}. {want:22s} {p.summary()}")
        for k in p.evict:
            cur = [r for r in cur if r.key != k]
        for k in p.load:
            e = get(k)
            cur.append(Resident(k, e.gb(), i, k in ("sensenova-loop-9b", "qwen3.8-27b")))
        lines += ["       " + n for n in p.notes]
    lines.append(f"  [budget] 单卡 {BUDGET_GB:.0f} GB；全驻留需 "
                 f"{sum(e.gb() for e in ROSTER):.1f} GB")
    return lines


def next_commands(dest: Path) -> list[str]:
    d = str(dest)
    return [
        "python3 tools/gpu_guard.py --check                      # 卡空才开跑",
        f"python3 tools/gpu_guard.py --budget-min 8 -- python3 scripts/model_smoke.py "
        f"--key qwen3.8-27b-fp8 --dest {d}",
        f"python3 tools/gpu_guard.py --budget-min 6 -- python3 scripts/model_smoke.py "
        f"--key aescode-8b --dest {d}",
        f"python3 tools/gpu_guard.py --budget-min 6 -- python3 scripts/model_smoke.py "
        f"--key gui-owl-1.5-4b --dest {d}",
        f"python3 tools/gpu_guard.py --budget-min 6 -- python3 scripts/model_smoke.py "
        f"--key sophon-realtime-4b --dest {d}",
        "python3 migration/assemble_sgc.py --blocks /root/sn9bwork/blocks_gpu6 "
        "--teacher /root/models/sn9b --out /root/models/sn9b_sgc_student --dry-run",
        "python3 tools/gpu_guard.py --ledger                     # 跑完看账，确认已放卡",
    ]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="/root/models")
    ap.add_argument("--manifest", default=str(ROOT / "modelzoo" / "manifest.json"))
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    dest = Path(a.dest)
    doc = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    specs = {k: v for k, v in doc["models"].items()
             if k in doc.get("tiers", {}).get("core", [])}

    print(f"[preflight] 目标 {dest}，检查 core {len(specs)} 个权重")
    w = check_weights(dest, specs)
    for r in w:
        print(f"  {'OK ' if r['ok'] else 'MISS'} {r['key']:20s} {r['gb']:6.2f}/{r['expect']:6.1f} GB "
              f"files={r['files']}" + (f" 缺 {r['missing']}" if r["missing"] else ""))
    c = check_configs(specs, dest)
    for r in c:
        print(f"  {'OK ' if r['ok'] else 'MISS'} cfg {r['key']:18s}"
              + (f" {r.get('model_type')} dtype={r.get('dtype')} L={r.get('layers')}" if r["ok"]
                 else f" {r['why']}"))

    print("[preflight] 驻留序列（ctx=8k）")
    for line in residency_walk():
        print(line)

    print("[preflight] 下一步（每条都有死线，跑完自动放卡）")
    for cmd in next_commands(dest):
        print("  " + cmd)

    bad = [r["key"] for r in w if not r["ok"]]
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps({"weights": w, "configs": c, "missing": bad},
                                           ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[preflight] 报告 {a.json}")
    print(f"[preflight] 结论：{'权重齐了，可以开跑' if not bad else f'还缺 {bad}（先跑 modelzoo/pull_models.py --tier core）'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
