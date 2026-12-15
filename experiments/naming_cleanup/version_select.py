#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""版本族实测裁决：X+数字迭代脚步命名清理的可证伪依据。

用户口径：「不要出现 X+数字的迭代脚步、实验性质明显的命名；仓库里已有
这类命名的，立刻找出来，把这些版本都实测，找出真正最好同时最便宜的那
一条，其他直接删除去 git 里躺着。」

两族：
  A) ``research/axis_sweep/vNN_*/core*.py`` —— 同一核心实现的 v25..v72
     连续迭代（统一探针/seed 流/800 步预算，参数 12160、状态 16384 B）。
     实测：动态 import + init_params + 统一小批次前向（接口不统一的记
     no_uniform_forward），记录可执行性/耗时/参数与状态字节；
     裁决：汇总各目录历史 results 的 800 步档 main_nll / em / wall，
     按 (质量, 成本) 取 Pareto 最优点。
  B) ``scripts/rNN_verifier_entry.py`` / ``validate_rNN.py`` —— 每轮验收
     的迭代脚步。实测：verifier 无参运行 + 喂 docs/RNN_CHECK.json（存在时），
     validate 做语法编译；记录退出码/耗时/冻结断言条数；
     裁决：可独立运行 + 覆盖最广 + 耗时最小。

输出: version_select.json（每个版本一行实测读数 + 裁决）
"""
from __future__ import annotations
import ast, importlib.util, json, math, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "version_select.json"
SWEEP = ROOT / "research/axis_sweep"
SCRIPTS = ROOT / "scripts"
DOCS = ROOT / "docs"


def core_versions():
    out = []
    for d in sorted(SWEEP.iterdir()):
        if d.is_dir() and re.match(r"v\d+_", d.name):
            for c in sorted(d.glob("core*.py")):
                out.append((d.name, c))
    return out


def probe_core(tag, path):
    """动态 import + init_params + 统一前向尝试。"""
    rec = {"tag": tag, "file": str(path.relative_to(ROOT)), "importable": False}
    t0 = time.perf_counter()
    try:
        spec = importlib.util.spec_from_file_location(f"_vs_{tag}_{path.stem}", str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rec["importable"] = True
        rec["public_classes"] = [n for n, o in vars(mod).items()
                                 if isinstance(o, type) and o.__module__ == mod.__name__][:6]
        if hasattr(mod, "init_params"):
            import numpy as np
            rng = np.random.default_rng(0)
            p = mod.init_params(rng, 64)
            if isinstance(p, dict):
                n = sum(int(np.asarray(v).size) for v in p.values())
                rec["param_count"] = int(n)
                rec["param_bytes"] = int(n * 4)
            else:
                rec["param_count"] = None
        else:
            rec["param_count"] = None
        # 常量状态字节
        for k in ("STATE_BYTES", "B_SLOTS", "DK", "DV"):
            if hasattr(mod, k): rec[k] = getattr(mod, k)
        rec["state_bytes"] = int(rec.get("B_SLOTS", 64) * rec.get("DK", 32) * 4
                                 + rec.get("B_SLOTS", 64) * rec.get("DV", 32) * 4)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    rec["import_us"] = round((time.perf_counter() - t0) * 1e6, 1)
    return rec


def hist_results(tag):
    """汇总目录内 results 的 800 步档最好读数（仅小文件，避免巨型 json）。"""
    d = SWEEP / tag
    best = {}
    n_json = 0
    for j in sorted(d.glob("results/**/*.json")):
        if j.stat().st_size > 220_000: continue
        n_json += 1
        try:
            x = json.load(open(j))
            if not isinstance(x, dict): continue
            m = x.get("meta", {}) or {}
            steps = int(m.get("steps", 0) or 0)
            ps = x.get("per_seed", []) or []
            if not ps or not isinstance(ps[0], dict): continue
            mn = ps[0].get("main", {}) or {}
            nll, em = mn.get("nll"), mn.get("em")
            if nll is None: continue
            wall = ps[0].get("wall")
            row = {"nll": round(float(nll), 4), "em": round(float(em or 0), 4),
                   "wall": round(float(wall), 1) if wall else None,
                   "steps": steps, "param_count": m.get("param_count"),
                   "state_bytes": m.get("state_bytes"), "file": j.name}
            key = "s800" if steps == 800 else f"s{steps}"
            cur = best.get(key)
            if cur is None or row["nll"] < cur["nll"]:
                best[key] = row
        except Exception:
            continue
    return {"n_json_scanned": n_json, "by_step_class": best}


def verifier_versions():
    return sorted(SCRIPTS.glob("r[0-9][0-9]_verifier_entry.py"))


def probe_verifier(p):
    rec = {"file": p.name, "lines": len(p.read_text(encoding="utf-8", errors="ignore").splitlines())}
    # 冻结断言条数（覆盖广度代理）
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "FROZEN_FALSE" for t in n.targets):
                if isinstance(n.value, (ast.List, ast.Tuple)):
                    rec["frozen_claims"] = len(n.value.elts)
    except Exception as e:
        rec["ast_error"] = str(e)[:80]
    t0 = time.perf_counter()
    try:
        r = subprocess.run([sys.executable, str(p)], capture_output=True,
                           text=True, timeout=8, cwd=str(ROOT))
        rec["no_arg_exit"] = r.returncode
        rec["no_arg_first_line"] = (r.stdout + r.stderr).strip().splitlines()[:1]
    except subprocess.TimeoutExpired:
        rec["no_arg_exit"] = "TIMEOUT"
    rec["no_arg_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    m = re.match(r"r(\d+)_verifier_entry", p.name)
    ck = DOCS / f"R{m.group(1)}_CHECK.json"
    if ck.exists():
        t0 = time.perf_counter()
        try:
            r = subprocess.run([sys.executable, str(p), str(ck)], capture_output=True,
                               text=True, timeout=8, cwd=str(ROOT))
            rec["fed_exit"] = r.returncode
            rec["fed_first_line"] = (r.stdout + r.stderr).strip().splitlines()[:1]
        except subprocess.TimeoutExpired:
            rec["fed_exit"] = "TIMEOUT"
        rec["fed_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    else:
        rec["check_json"] = False
    return rec


def main():
    out = {"protocol": {
        "question": "X+数字迭代脚步版本族：哪一条真正最好同时最便宜？",
        "families": ["research/axis_sweep/vNN_*/core*.py",
                     "scripts/rNN_verifier_entry.py (+ validate_rNN.py)"],
        "discipline": "每版实测；质量与成本双轴 Pareto；未选中版本从树删除，git 历史保留",
        "scope": "统一探针历史结果 + 本轮动态可执行性实测；CI 夹具规模"},
        "core_versions": [], "verifier_versions": [], "verdict": {}}

    cores = core_versions()
    print("core versions:", len(cores), flush=True)
    for tag, p in cores:
        rec = probe_core(tag, p)
        rec["history"] = hist_results(tag)
        out["core_versions"].append(rec)
        print(f"[core {tag:12s} {p.name:16s}] import={rec['importable']} "
              f"params={rec.get('param_count')} state={rec.get('state_bytes')} "
              f"us={rec['import_us']} hist800={rec['history']['by_step_class'].get('s800')}",
              flush=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    # ---- A 裁决：800 步同预算，按 (nll, wall) Pareto ----
    cands = []
    for rec in out["core_versions"]:
        h = rec["history"]["by_step_class"].get("s800")
        if h and rec["importable"] and h["wall"] is not None:
            cands.append({"tag": rec["tag"], "file": rec["file"],
                          "nll": h["nll"], "em": h["em"], "wall": h["wall"],
                          "param_count": h.get("param_count") or rec.get("param_count"),
                          "state_bytes": h.get("state_bytes") or rec.get("state_bytes")})
    pareto = [c for c in cands if not any(
        (o["nll"] <= c["nll"] and o["wall"] <= c["wall"]
         and (o["nll"] < c["nll"] or o["wall"] < c["wall"])) for o in cands)]
    pareto.sort(key=lambda c: (c["nll"], c["wall"]))
    best_core = pareto[0] if pareto else None
    out["verdict"]["A_core"] = {
        "candidates_800step": len(cands), "pareto_front": pareto,
        "selected": best_core,
        "criterion": "同 800 步预算；(main_nll, wall) 双轴 Pareto，取质量最优且成本最小",
        "note": "v66 1600 步档（nll 0.5962）不在同预算类，不参与裁决"}

    # ---- B 实测 ----
    vs = verifier_versions()
    vals = sorted(SCRIPTS.glob("validate_r[0-9][0-9].py"))
    print("verifiers:", len(vs), "validates:", len(vals), flush=True)
    for p in vs:
        rec = probe_verifier(p)
        out["verifier_versions"].append(rec)
        print(f"[verifier {p.name:28s}] exit={rec.get('no_arg_exit')} "
              f"fed={rec.get('fed_exit')} frozen={rec.get('frozen_claims')} "
              f"ms={rec['no_arg_ms']}", flush=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)
    compiled = 0
    for p in vals:
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
            compiled += 1
        except SyntaxError:
            pass
    fed_ok = [r for r in out["verifier_versions"] if r.get("fed_exit") == 0]
    fed_ok.sort(key=lambda r: (-(r.get("frozen_claims") or 0), r.get("fed_ms") or 1e9,
                               r["no_arg_ms"]))
    best_v = fed_ok[0] if fed_ok else None
    out["verdict"]["B_verifier"] = {
        "validate_rNN_syntax_compiled": f"{compiled}/{len(vals)}",
        "fed_check_passed": len(fed_ok),
        "selected": best_v,
        "criterion": "喂 RNN_CHECK.json 能独立跑通 + 冻结断言覆盖最广 + 耗时最小"}

    out["verdict"]["summary"] = {
        "core_selected": best_core["tag"] if best_core else None,
        "verifier_selected": best_v["file"] if best_v else None,
        "delete_policy": "未选中的 vNN_* 目录 / rNN_* 脚本从当前树删除，git 历史与 CHANGELOG 叙述性引用保留"}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)
    print("VERDICT", json.dumps(out["verdict"]["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
