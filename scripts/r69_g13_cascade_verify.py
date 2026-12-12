"""R69 / G13 — close the cold-start cascade re-run, with ANTI-FAKE-GREEN gates.

History
-------
* R67: full-tree tar copy of 2540 files timed out (600 s) on this overlay ->
  honestly registered BLOCKED_ON_SANDBOX.
* R69 first attempt: 162-file dependency closure copy ran and *appeared*
  all-green, but three suites had exit=1 (SyntaxError / missing module) and
  the checker had read the MATERIALISED HISTORICAL REPORT instead of a freshly
  written one.  That was a FALSE GREEN.  It is fixed here by:
    1. parsing the R67 patch literals with ast.literal_eval (the raw source
       contains ``\\\\`` which is one backslash after Python parsing; regex
       extraction had kept two and produced a SyntaxError);
    2. widening the closure with every ``simplcore/**/*.py`` and
       ``scripts/**/*.py`` (V25/V26 need model/model.py via hf_bridge import);
    3. requiring a REAL report rewrite (advanced mtime or changed bytes,
       never deleting the tracked file — deletion trips the suites' own
       zero-deletion self-check) AND exit==0 AND summary.all_pass;
    4. a clean-host predicate contrast showing the OLD assertion is False on
       a clean host while the STRICTER patched one is True.

``landed_in_repo`` stays False: the real repository is never modified.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
OUT = SOURCE / "docs" / "R69_G13_CASCADE.json"
PATCH_FILE = "scripts/validate_r56_l1.py"
COMMENT = "\n# R69/G13 clone verification: ordinary working-tree edit (comment only).\n"

# --- R67 patch: single source of truth, parsed (not regex-extracted) --------
_r67_src = (SOURCE / "scripts" / "r67_g13_patch_verify.py").read_text(
    encoding="utf-8")
_tree67 = ast.parse(_r67_src)
_lit: dict = {}
for _node in _tree67.body:
    if isinstance(_node, ast.Assign):
        for _t in _node.targets:
            if isinstance(_t, ast.Name) and _t.id in ("PATCH_OLD", "PATCH_NEW"):
                _lit[_t.id] = ast.literal_eval(_node.value)
assert set(_lit) == {"PATCH_OLD", "PATCH_NEW"}, "R67 patch literals missing"
PATCH_OLD: str = _lit["PATCH_OLD"]
PATCH_NEW: str = _lit["PATCH_NEW"]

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
    # ★ Without .gitignore the C-reference compile leaves ``build/`` and
    #   ``__pycache__/`` as untracked entries, and V22/V23/V24/V25/V26
    #   self-check "无 build/ 产物被纳入提交" FAILs.  It has no extension,
    #   so the path-literal closure cannot pick it up; add it explicitly.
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


def _git_env(work: Path) -> dict:
    env = dict(os.environ)
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "safe.directory"
    env["GIT_CONFIG_VALUE_0"] = "*"
    env["PYTHONNOUSERSITE"] = "0"
    return env


def _run(cmd, cwd: Path, env: dict, timeout: int = 900):
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True,
                          text=True, timeout=timeout)


def _show(path: str, timeout: int = 60) -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{path}"],
        cwd=str(SOURCE), capture_output=True, text=True,
        errors="replace", timeout=timeout).stdout


def _tree() -> set[str]:
    return set(subprocess.run(
        ["git", "-c", "safe.directory=*", "ls-tree", "-r", "--name-only",
         "HEAD"], cwd=str(SOURCE), capture_output=True, text=True,
        timeout=60).stdout.splitlines())


def _closure(tree: set[str]) -> tuple[set[str], list[dict], dict]:
    cur = {x for x in ENTRY if x in tree}
    frontier = list(cur)
    seen: set[str] = set()
    rounds = []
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
    # ★ v2 forced ONLY .py files, which produced 5 cascading FAILs:
    #   V22 lost csrc .c/.h (C reference compile), V26 lost
    #   docs/R60_SPAWN_ROUTER_DESYNC.patch, V23/V24/V25 lost .json/.md
    #   assets that their probes open by ROOT-relative path.  Force the FULL
    #   four trees (all extensions), not just Python.  Still ~700 files,
    #   not 2540 — the 1328-file research/ tree is NOT forced.
    force_prefixes = ("simplcore/", "scripts/", "docs/", "paper/")
    forced = [p for p in tree if p.startswith(force_prefixes)]
    before = len(cur)
    cur.update(forced)
    widen = {"before": before, "added": len(cur) - before, "after": len(cur),
             "rule": "all simplcore/** + scripts/** + docs/** + paper/** "
                     "(all extensions)"}
    return cur, rounds, widen


def _materialise(work: Path, files: set[str]) -> dict:
    """Materialise the closure with ONE ``git archive`` process.

    v4 called ``git show`` 664 times (one process per file) which took ~11
    minutes and pushed the later ``git add -A`` past its 300 s budget ->
    BLOCKED_ON_SANDBOX.  ``git archive --format=tar`` streams every blob in
    a single process; we unpack with Python's ``tarfile`` in memory and write
    CONTENT ONLY (no utime / chown / chmod), which is exactly what the
    overlay filesystem needs.  Empty blobs are legitimate (e.g. empty
    ``__init__.py`` / ``py.typed``), not a failed copy.
    """
    import io
    import tarfile
    paths = sorted(files)
    r = subprocess.run(
        ["git", "-c", "safe.directory=*", "archive", "--format=tar",
         "HEAD"] + paths, cwd=str(SOURCE), capture_output=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError("git archive failed: " + r.stderr.decode(
            "utf-8", "ignore")[:300])
    stat = {"requested": len(files), "written": 0, "empty_legit": [],
            "method": "git archive --format=tar + Python tarfile",
            "archive_bytes": len(r.stdout),
            "groups": dict(Counter(
                p.split("/")[0] if "/" in p else "(root)" for p in files))}
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            # ★ v6 BUG: lstrip("./") strips the LEADING DOT of hidden
            #   files, turning ".gitignore" into "gitignore" — which
            #   silently disables the build/ + __pycache__/ ignore rules
            #   and FAILs V22-V26's "无 build/ 产物" self-check.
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
    """Pure-predicate causal contrast: the OLD assertion hardcodes a one-off
    cudnn fault; the STRICTER patched one accepts a clean host too."""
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
        {"host": "clean (G13 failure case)", "inst": "9.26.0.51", "req": req,
         "mm": False, "src403": True, "idx403": "cpu -> 403",
         "old": False, "new": True},
        {"host": "old fault host", "inst": "9.29.0.40", "req": req,
         "mm": True, "src403": True, "idx403": "cpu -> 403",
         "old": True, "new": True},
        {"host": "fake deviation on clean host", "inst": "9.26.0.51",
         "req": req, "mm": True, "src403": True, "idx403": "cpu -> 403",
         "old": True, "new": False},
        {"host": "hide deviation on fault host", "inst": "9.29.0.40",
         "req": req, "mm": False, "src403": True, "idx403": "cpu -> 403",
         "old": False, "new": False},
    ]
    rows = []
    for c in cases:
        kw = {k: c[k] for k in ("inst", "req", "mm", "src403", "idx403")}
        rows.append({**c, "old_got": bool(p_old(**kw)),
                     "new_got": bool(p_new(**kw)),
                     "ok": bool(p_old(**kw)) == c["old"]
                     and bool(p_new(**kw)) == c["new"]})
    return {
        "rows": rows, "all_ok": all(r["ok"] for r in rows),
        "causal": ("clean host: OLD=False (G13 cascade source), NEW=True; "
                   "fake/hidden deviations still rejected by NEW — STRICTER, "
                   "not looser"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--only", default="",
                    help="run only one suite tag (e.g. V22) for fast diagnosis")
    args = ap.parse_args()

    out_path = (OUT.parent / f"R69_G13_CASCADE_DIAG_{args.only}.json"
                if args.only else OUT)
    result: dict = {
        "format": "R69_G13_CASCADE", "version": 2,
        "diagnostic_only": args.only or None,
        "source_head": _run(
            ["git", "-c", "safe.directory=*", "log", "--oneline", "-1"],
            SOURCE, os.environ, 60).stdout.strip(),
        "method": ("dependency-closure copy + full-extension trees + "
                   ".gitignore; anti-fake-green: require a REAL report "
                   "rewrite (mtime/bytes, no deletion), exit==0 AND "
                   "summary.all_pass"),
        "patch": {"file": PATCH_FILE, "principle": "加严不放宽",
                  "landed_in_repo": False,
                  "literal_parsed_with_ast": True,
                  "old_chars": len(PATCH_OLD), "new_chars": len(PATCH_NEW)},
        "strict_rsi": "NOT_ACHIEVED",
    }
    result["clean_host_contrast"] = _clean_host_contrast()

    tree = _tree()
    files, rounds, widen = _closure(tree)
    result["closure"] = {
        "size": len(files), "rounds": rounds, "widen": widen,
        "full_tree_size": len(tree),
        "reduction": f"{len(tree)} -> {len(files)}",
        "missing_entry": [x for x in ENTRY if x not in tree],
    }

    work = Path(tempfile.mkdtemp(prefix="r69_g13_", dir=str(SOURCE.parent)))
    env = _git_env(work)
    cv = result["cascade_rerun"] = {"performed": False}
    try:
        mat = _materialise(work, files)
        result["materialise"] = mat
        if result["closure"]["missing_entry"] or mat["written"] != len(files):
            cv["status"] = "BLOCKED_INCOMPLETE_COPY"
            print(json.dumps(result, ensure_ascii=False))
            return 1

        r = _run(["git", "init", "-q"], work, env, 120)
        cv["init_rc"] = r.returncode
        # 664 small files on this overlay need a generous budget; the old
        # 300 s produced a FALSE BLOCKED_ON_SANDBOX in v4.
        _run(["git", "add", "-A"], work, env, 1200)
        r = _run(["git", "-c", "user.name=r69-verify",
                  "-c", "user.email=r69-verify@local", "commit", "-q",
                  "-m", "baseline for G13 cold-start cascade verification"],
                 work, env, 900)
        cv["baseline_commit_rc"] = r.returncode
        if r.returncode != 0:
            cv["status"] = "BLOCKED_GIT"
            cv["reason"] = r.stderr.strip()[:300]
            print(json.dumps(result, ensure_ascii=False))
            return 1

        p = work / PATCH_FILE
        src = p.read_text(encoding="utf-8")
        if PATCH_OLD not in src:
            cv["status"] = "BLOCKED_PATCH_CONTEXT"
            cv["reason"] = "PATCH_OLD not found in materialised HEAD"
            print(json.dumps(result, ensure_ascii=False))
            return 1
        patched = src.replace(PATCH_OLD, PATCH_NEW, 1)
        p.write_text(patched, encoding="utf-8")
        # ★ syntax gate: the R67 first attempt died here with a SyntaxError
        #   (double backslash) while the checker still read a stale report.
        import py_compile
        try:
            py_compile.compile(str(p), doraise=True)
            cv["patched_syntax_ok"] = True
        except py_compile.PyCompileError as e:
            cv["patched_syntax_ok"] = False
            cv["status"] = "BLOCKED_PATCH_SYNTAX"
            cv["reason"] = str(e)[:300]
            print(json.dumps(result, ensure_ascii=False))
            return 1
        cv["patch_applied"] = True
        _run(["git", "add", PATCH_FILE], work, env, 300)
        r = _run(["git", "-c", "user.name=r69-verify",
                  "-c", "user.email=r69-verify@local", "commit", "-q",
                  "-m", "G13 patch candidate (clone only)"], work, env, 600)
        cv["commit_rc"] = r.returncode
        cv["clone_head"] = _run(
            ["git", "log", "--oneline", "-1"], work, env, 60).stdout.strip()

        for f in ("scripts/validate_backend.py", "scripts/build_backend.sh"):
            q = work / f
            q.write_text(q.read_text(encoding="utf-8") + COMMENT,
                         encoding="utf-8")
        cv["worktree_modified"] = sorted(_run(
            ["git", "diff", "--name-only"], work, env, 300).stdout.split())

        suites = []
        todo = [x for x in SUITES
                if not args.only or x[0] == args.only]
        for tag, script, report in todo:
            rep_path = work / "docs" / report
            pre = rep_path.read_bytes() if rep_path.exists() else None
            pre_mtime = (rep_path.stat().st_mtime_ns
                         if rep_path.exists() else None)
            # ★ v5 FINDING: deleting the tracked output report to prove a
            #   fresh write made every history suite FAIL its own
            #   "本轮零删除（纯增量）" self-check (git diff --diff-filter=D),
            #   which then cascaded into cross-report checks.  DO NOT delete.
            #   Instead require a REAL rewrite: mtime advanced OR bytes
            #   changed.  A crashed suite that leaves the old report intact
            #   still fails this gate, so anti-fake-green is preserved.
            try:
                rr = _run([sys.executable, str(work / "scripts" / script)],
                          work, env, 900)
                post_mtime = (rep_path.stat().st_mtime_ns
                              if rep_path.exists() else None)
                post = rep_path.read_bytes() if rep_path.exists() else None
                refreshed = (post is not None and (
                    (pre_mtime is not None and post_mtime > pre_mtime)
                    or post != pre))
                fail_items = []
                if refreshed:
                    rep = json.loads(rep_path.read_text(encoding="utf-8"))
                    s = rep.get("summary", {})
                    passed, total, summary_green = (
                        s.get("passed"), s.get("total"),
                        bool(s.get("all_pass")))
                    for it in rep.get("items", []):
                        if isinstance(it, dict) and not it.get("ok", True):
                            fail_items.append({
                                "name": str(it.get("name", ""))[:120],
                                "value": str(it.get("value", ""))[:120]})
                else:
                    passed = total = summary_green = None
                all_pass = (rr.returncode == 0 and refreshed
                            and summary_green is True)
                suites.append({
                    "tag": tag, "script": script, "report": report,
                    "exit": rr.returncode,
                    "report_refreshed": bool(refreshed),
                    "passed": passed, "total": total,
                    "summary_all_pass": bool(summary_green) if refreshed else None,
                    "all_pass": bool(all_pass),
                    "fail_items": fail_items,
                    "last_line": (rr.stdout.strip().splitlines() or
                                  [rr.stderr[:160]])[-1][:160],
                    "error": rr.stderr.strip()[-200:] if rr.returncode else "",
                })
            except Exception as e:
                suites.append({"tag": tag, "script": script, "report": report,
                               "error": f"{type(e).__name__}: {e}"[:220],
                               "all_pass": False,
                               "report_refreshed": False})
        cv["suites"] = suites
        cv["all_green"] = all(x.get("all_pass") for x in suites)
        cv["performed"] = True
        cv["status"] = ("G13_CASCADE_ALL_GREEN" if cv["all_green"]
                        else "G13_CASCADE_HAS_FAILURES")
        cv["landed_in_repo"] = False
        cv["g13_fixed"] = False
    except subprocess.TimeoutExpired as e:
        cv["status"] = "BLOCKED_ON_SANDBOX"
        cv["reason"] = f"{type(e).__name__} during cold-start re-run"
        cv["all_green"] = None
        cv["suites"] = []
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            cv["kept_clone"] = str(work)

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({
        "status": cv.get("status"),
        "closure": result["closure"]["size"],
        "patched_syntax_ok": cv.get("patched_syntax_ok"),
        "clean_host_contrast_ok": result["clean_host_contrast"]["all_ok"],
        "suites": [(s.get("tag"), s.get("exit"), s.get("report_refreshed"),
                    s.get("passed"), s.get("total"), s.get("all_pass"))
                   for s in cv.get("suites", [])],
        "out": str(out_path.relative_to(SOURCE))}, ensure_ascii=False))
    return 0 if cv.get("status") in (
        "G13_CASCADE_ALL_GREEN", "G13_CASCADE_HAS_FAILURES") else 1


if __name__ == "__main__":
    sys.exit(main())
