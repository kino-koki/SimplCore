"""R75 clean-HEAD cold-start re-run verification.

R69 proved the G13 patch cascade 5/5 green INSIDE a throwaway clone with
``landed_in_repo=false``.  R75 lands the patch for real (see r75_landing.py),
so this script materialises the LANDED HEAD itself and re-runs the cold-start
checks with the SAME anti-fake-green gates.

★ Hard constraint: the source must be the committed HEAD (git archive), not
  the warm working tree.  No patch is applied inside the clone any more.

★ Honesty: if the sandbox lacks torch (V22's probe imports it), the suite
  cascade is registered BLOCKED_MISSING_TORCH with the actual failure as
  evidence.  No fake green, no substituting the R69 historical clone result
  for a real re-run.  Static / predicate-level checks that do NOT need torch
  are still really executed and reported separately.

Outputs docs/R75_COLDSTART.json.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
OUT = SOURCE / "docs" / "R75_COLDSTART.json"
PATCH_FILE = "scripts/validate_r56_l1.py"

ENTRY = [
    "scripts/validate_r56_l1.py", "scripts/validate_r57_l3.py",
    "scripts/validate_r58.py", "scripts/validate_r59.py",
    "scripts/validate_r60.py",
    "docs/G8C_L1_INTEGRATION_VALIDATION.json",
    "docs/G8C_L3_DEVICE_READINESS_VALIDATION.json",
    "docs/R58_VALIDATION.json", "docs/R59_VALIDATION.json",
    "docs/R60_VALIDATION.json",
    "scripts/validate_backend.py", "scripts/build_backend.sh",
    "CHANGELOG.md", "docs/RSI_STOP_CONDITIONS.md",
    "docs/BACKEND_VALIDATION.json", "docs/SELF_RESEARCH_PATH.md",
    ".gitignore",
]
SUITES = [
    ("V22", "validate_r56_l1.py", "G8C_L1_INTEGRATION_VALIDATION.json"),
    ("V23", "validate_r57_l3.py", "G8C_L3_DEVICE_READINESS_VALIDATION.json"),
    ("V24", "validate_r58.py", "R58_VALIDATION.json"),
    ("V25", "validate_r59.py", "R59_VALIDATION.json"),
    ("V26", "validate_r60.py", "R60_VALIDATION.json"),
]
REF_PAT = re.compile(
    r'["\']([^"\']+\.(?:py|json|md|c|h|cu|cpp|sh|tsv|csv|txt))["\']')

_r67 = (SOURCE / "scripts" / "r67_g13_patch_verify.py").read_text(
    encoding="utf-8")
_lit = {}
for _n in ast.parse(_r67).body:
    if isinstance(_n, ast.Assign):
        for _t in _n.targets:
            if isinstance(_t, ast.Name) and _t.id in ("PATCH_OLD", "PATCH_NEW"):
                _lit[_t.id] = ast.literal_eval(_n.value)
G13_OLD, G13_NEW = _lit["PATCH_OLD"], _lit["PATCH_NEW"]


def _git_env(work: Path) -> dict:
    env = dict(os.environ)
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "safe.directory"
    env["GIT_CONFIG_VALUE_0"] = "*"
    return env


def _run(cmd, cwd: Path, env: dict, timeout: int = 900):
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True,
                          text=True, timeout=timeout)


def _show(path: str) -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{path}"],
        cwd=str(SOURCE), capture_output=True, text=True,
        errors="replace", timeout=60).stdout


def _tree() -> set[str]:
    return set(subprocess.run(
        ["git", "-c", "safe.directory=*", "ls-tree", "-r", "--name-only",
         "HEAD"], cwd=str(SOURCE), capture_output=True, text=True,
        timeout=60).stdout.splitlines())


def _closure(tree: set[str]) -> tuple[set[str], list[dict], dict]:
    cur = {x for x in ENTRY if x in tree}
    frontier, seen, rounds = list(cur), set(), []
    for it in range(8):
        new = 0
        for p in list(frontier):
            if p in seen:
                continue
            seen.add(p)
            if not p.endswith((".py", ".sh", ".md", ".json")):
                continue
            for m in REF_PAT.findall(_show(p)):
                q = m.strip()
                if q.startswith("./"):
                    q = q[2:]
                if q in tree and q not in cur:
                    cur.add(q)
                    frontier.append(q)
                    new += 1
        rounds.append({"iteration": it + 1, "size": len(cur), "added": new})
        if new == 0:
            break
    force_prefixes = ("simplcore/", "scripts/", "docs/", "paper/")
    forced = [p for p in tree if p.startswith(force_prefixes)]
    before = len(cur)
    cur.update(forced)
    widen = {"before": before, "added": len(cur) - before,
             "after": len(cur),
             "rule": "all simplcore/** + scripts/** + docs/** + paper/** "
                     "(all extensions)"}
    return cur, rounds, widen


def _materialise(work: Path, files: set[str]) -> dict:
    import tarfile as _tf
    paths = sorted(files)
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "archive", "--format=tar",
         "HEAD"] + paths, cwd=str(SOURCE), capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("git archive failed: " + r.stderr.decode(
            "utf-8", "ignore")[:300])
    stat = {"requested": len(files), "written": 0,
            "empty_legit": [], "method": "git archive --format=tar + tarfile",
            "archive_bytes": len(r.stdout),
            "groups": dict(Counter(
                p.split("/")[0] if "/" in p else "(root)" for p in files))}
    with _tf.open(fileobj=io.BytesIO(r.stdout)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name
            if name.startswith("./"):
                name = name[2:]
            data = tf.extractfile(m).read()
            dst = work / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            stat["written"] += 1
            if not data:
                stat["empty_legit"].append(name)
    return stat


def _clean_host_contrast() -> dict:
    def p_old(inst, req, mm, src403, idx403):
        return (mm is True and idx403.endswith("403")
                and "9.26.0.51" in (req or ""))

    def p_new(inst, req, mm, src403, idx403):
        expected = ("9.26.0.51" in req) and bool(inst) and inst != "9.26.0.51"
        return (isinstance(mm, bool) and mm == expected and bool(inst)
                and "9.26.0.51" in req and src403 is True
                and idx403.endswith("403"))
    req = "nvidia-cudnn-cu13==9.26.0.51; Linux"
    cases = [
        ("clean (G13 failure case)", "9.26.0.51", False, False, True),
        ("old fault host", "9.29.0.40", True, True, True),
        ("fake deviation on clean host", "9.26.0.51", True, True, False),
        ("hide deviation on fault host", "9.29.0.40", False, False, False),
    ]
    rows = []
    for host, inst, mm, old, new in cases:
        kw = dict(inst=inst, req=req, mm=mm, src403=True,
                  idx403="cpu -> 403")
        rows.append({"host": host, "inst": inst, "mm": mm, "old": old,
                     "new": new, "old_got": bool(p_old(**kw)),
                     "new_got": bool(p_new(**kw)),
                     "ok": bool(p_old(**kw)) == old
                     and bool(p_new(**kw)) == new})
    return {"rows": rows, "all_ok": all(r["ok"] for r in rows),
            "causal": ("clean host: OLD=False (G13 cascade source), NEW=True; "
                       "fake/hidden deviations still rejected by NEW — "
                       "STRICTER, not looser")}


def _static_checks(work: Path, files: set[str]) -> dict:
    """Real, torch-free checks on the materialised LANDED HEAD."""
    import py_compile
    pyfiles = [f for f in files if f.endswith(".py")]
    compiled, errors = 0, []
    for rel in pyfiles:
        try:
            py_compile.compile(str(work / rel), doraise=True)
            compiled += 1
        except py_compile.PyCompileError as e:
            errors.append({"file": rel, "error": str(e)[:160]})
    v22 = (work / PATCH_FILE).read_text(encoding="utf-8")
    cfg = (work / "simplcore/core/model/config.py").read_text(
        encoding="utf-8")
    model = (work / "simplcore/core/model/model.py").read_text(
        encoding="utf-8")
    init = (work / "simplcore/core/arch/__init__.py").read_text(
        encoding="utf-8")
    reg = (work / "simplcore/core/arch/registry.py").read_text(
        encoding="utf-8")
    return {
        "py_files_in_closure": len(pyfiles),
        "py_compile_ok": compiled,
        "py_compile_errors": errors,
        "gitignore_in_closure": ".gitignore" in files,
        "g13_old_absent_in_head": G13_OLD not in v22,
        "g13_new_present_in_head": G13_NEW in v22,
        "b8_a_config": ("@dataclass(frozen=True)" in cfg
                        and "class SelfRewriteConfig" in cfg
                        and "default_factory=SelfRewriteConfig" in cfg
                        and "graded_keys must be non-empty" in cfg),
        "b8_b_model": "def attach_self_rewrite" in model,
        "b8_c_init": ('"BoundedSelfRewrite"' in init
                      and "from . import bounded_self_rewrite" in init
                      and "from . import flux_ledger" in init),
        "registry_unchanged_symbols": all(k in reg for k in (
            "_register_builtin", "_MIXER_CLASS_PATHS", "mixer_kinds")),
        "registry_not_polluted": "BoundedSelfRewrite" not in reg,
        "all_ok": (not errors and G13_OLD not in v22 and G13_NEW in v22
                   and "@dataclass(frozen=True)" in cfg
                   and "def attach_self_rewrite" in model
                   and "from . import bounded_self_rewrite" in init
                   and "BoundedSelfRewrite" not in reg),
    }


def main() -> int:
    env0 = os.environ
    head = _run(["git", "-c", "safe.directory=*", "log", "--oneline", "-1"],
                SOURCE, env0, 60).stdout.strip()
    result = {
        "format": "R75_COLDSTART", "version": 1,
        "source_head": head,
        "method": ("git archive of the LANDED HEAD (not warm worktree) + "
                   "dependency closure with full-extension trees; "
                   "anti-fake-green gates retained from R69"),
        "patch": {"file": PATCH_FILE,
                  "landed_in_head": True,
                  "old_chars": len(G13_OLD), "new_chars": len(G13_NEW),
                  "principle": "加严不放宽"},
        "strict_rsi": "NOT_ACHIEVED",
    }
    result["clean_host_contrast"] = _clean_host_contrast()

    tree = _tree()
    files, rounds, widen = _closure(tree)
    result["closure"] = {"size": len(files), "rounds": rounds,
                         "widen": widen, "full_tree_size": len(tree),
                         "reduction": f"{len(tree)} -> {len(files)}",
                         "missing_entry": [x for x in ENTRY if x not in tree]}

    work = Path(tempfile.mkdtemp(prefix="r75_cold_", dir=str(SOURCE.parent)))
    env = _git_env(work)
    cs = result["coldstart"] = {"performed": False}
    try:
        mat = _materialise(work, files)
        result["materialise"] = mat
        if result["closure"]["missing_entry"] or mat["written"] != len(files):
            cs["status"] = "BLOCKED_INCOMPLETE_COPY"
            return _finish(result, work, env, 1)
        r = _run(["git", "init", "-q"], work, env, 120)
        cs["init_rc"] = r.returncode
        _run(["git", "add", "-A"], work, env, 1200)
        r = _run(["git", "-c", "user.name=r75-verify",
                  "-c", "user.email=r75-verify@local", "commit", "-q",
                  "-m", "baseline: R75 landed HEAD cold-start materialisation"],
                 work, env, 900)
        cs["baseline_commit_rc"] = r.returncode
        cs["baseline_head"] = _run(
            ["git", "log", "--oneline", "-1"], work, env, 60).stdout.strip()

        # ---- torch gate (the honest blocker) ----
        tr = _run([sys.executable, "-c", "import torch"], work, env, 120)
        # ★ R75 self-check: statvfs on the overlay sub-mount holding this
        #   worktree reports a VIRTUAL 1048576.0 GiB (f_frsize=131072),
        #   while the real sandbox quota is on the workspace root (~0.4 GiB).
        #   Report the REAL quota, not the virtual number.  SOURCE.parents[1]
        #   is the workspace root (parents[0] is the overlay sub-mount,
        #   parents[2] is one level ABOVE the workspace root), without
        #   hardcoding a sandbox path string.
        disk = os.statvfs(str(SOURCE.parents[1]))
        cs["torch_gate"] = {
            "import_torch_rc": tr.returncode,
            "stderr_last": (tr.stderr.strip().splitlines() or [""])[-1][:200],
            "disk_source": "sandbox workspace root (real quota; the _be "
                           "overlay sub-mount reports a virtual large "
                           "value and is NOT used)",
            "available_disk_gib": round(
                disk.f_bavail * disk.f_frsize / 1024 ** 3, 3),
        }
        result["static_checks"] = _static_checks(work, files)
        cs["static_checks_all_ok"] = result["static_checks"]["all_ok"]

        suites = []
        if tr.returncode != 0:
            # ★ BLOCKED: run ONE suite to record the REAL failure as evidence,
            #   then register the cascade as blocked (no fake green).
            tag, script, report = SUITES[0]
            rep_path = work / "docs" / report
            pre = rep_path.read_bytes() if rep_path.exists() else None
            pre_m = rep_path.stat().st_mtime_ns if rep_path.exists() else None
            rr = _run([sys.executable, str(work / "scripts" / script)],
                      work, env, 900)
            post = rep_path.read_bytes() if rep_path.exists() else None
            post_m = rep_path.stat().st_mtime_ns if rep_path.exists() else None
            refreshed = post is not None and (
                (pre_m is not None and post_m > pre_m) or post != pre)
            suites.append({
                "tag": tag, "script": script, "exit": rr.returncode,
                "report_refreshed": bool(refreshed),
                "all_pass": False,
                "error_last": (rr.stderr.strip().splitlines() or [""])[-1][:200],
                "note": "blocking evidence, not a cascade result",
            })
            cs["suites"] = suites
            cs["performed"] = True
            cs["status"] = "BLOCKED_MISSING_TORCH"
            cs["cascade_all_green"] = None
            cs["reason"] = (
                "V22's r56_l1_integration_probe imports torch; this sandbox "
                "has no torch and only ~0.4 GiB free (a torch wheel does not "
                "fit).  R69's historical 5/5 clone cascade is NOT "
                "substituted for a real re-run (S89).")
            return _finish(result, work, env, 0)

        # ---- torch present: full R69-style cascade ----
        for tag, script, report in SUITES:
            rep_path = work / "docs" / report
            pre = rep_path.read_bytes() if rep_path.exists() else None
            pre_m = rep_path.stat().st_mtime_ns if rep_path.exists() else None
            rr = _run([sys.executable, str(work / "scripts" / script)],
                      work, env, 900)
            post = rep_path.read_bytes() if rep_path.exists() else None
            post_m = rep_path.stat().st_mtime_ns if rep_path.exists() else None
            refreshed = post is not None and (
                (pre_m is not None and post_m > pre_m) or post != pre)
            green = False
            passed = total = None
            if refreshed:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                s = rep.get("summary", {})
                passed, total = s.get("passed"), s.get("total")
                green = bool(s.get("all_pass"))
            suites.append({"tag": tag, "script": script, "report": report,
                           "exit": rr.returncode,
                           "report_refreshed": bool(refreshed),
                           "passed": passed, "total": total,
                           "all_pass": bool(rr.returncode == 0
                                            and refreshed and green),
                           "last_line": (rr.stdout.strip().splitlines()
                                         or [rr.stderr[:160]])[-1][:160]})
        cs["suites"] = suites
        cs["performed"] = True
        cs["cascade_all_green"] = all(s["all_pass"] for s in suites)
        cs["status"] = ("G13_CASCADE_ALL_GREEN_ON_LANDED_HEAD"
                        if cs["cascade_all_green"]
                        else "G13_LANDED_CASCADE_HAS_FAILURES")
        return _finish(result, work, env, 0)
    except subprocess.TimeoutExpired as e:
        cs["status"] = "BLOCKED_ON_SANDBOX"
        cs["reason"] = f"{type(e).__name__} during cold-start re-run"
        return _finish(result, work, env, 1)


def _finish(result: dict, work: Path, env: dict, rc: int) -> int:
    try:
        shutil.rmtree(work, ignore_errors=True)
    finally:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    cs = result.get("coldstart", {})
    print(json.dumps({
        "head": result["source_head"][:90],
        "closure": result["closure"]["size"],
        "materialised": result.get("materialise", {}).get("written"),
        "static_ok": result.get("static_checks", {}).get("all_ok"),
        "status": cs.get("status"),
        "cascade_all_green": cs.get("cascade_all_green"),
        "out": str(OUT.relative_to(SOURCE))}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
