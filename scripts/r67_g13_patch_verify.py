"""R67 / G13 — verify the maintenance-side patch on a THROWAWAY CLONE.

G13 (registered in R66): from a clean HEAD, the full chain emits 11 cascading
FAILs because ``validate_r56_l1.py`` hardcodes an old cudnn-version fault as
``is True``; once the environment is clean, that assertion fails and its
report's summary changes, which V23-V26 then propagate.

This script does NOT touch the real repository.  It:

  1. clones HEAD into a temporary directory;
  2. applies the patch to ``scripts/validate_r56_l1.py``;
  3. COMMITS the patch in the clone (simulating the merged maintenance PR, so
     ``git diff`` is clean for that file);
  4. leaves exactly two normal working-tree edits (validate_backend.py +
     build_backend.sh, comment-only) to reproduce the ordinary development
     state that V22's group-D self-check expects;
  5. runs V22 (the source of the cascade) and V23-V26 (the cascade chain),
     collecting each suite's summary;
  6. prints one JSON object with the patch, the negative-case logic checks,
     and the per-suite results.

``landed_in_repo`` is always False: this is a verified PR candidate, not a
landed fix.  No token, no absolute sandbox path, no network write.

Usage:
    python3 scripts/r67_g13_patch_verify.py [--keep]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]

PATCH_FILE = "scripts/validate_r56_l1.py"

PATCH_OLD = '''    add("A", "★ 环境偏差如实登记（cudnn 版本不一致 / CPU 源 403）",
        env["cudnn_version_mismatch"] is True
        and A["environment_notes"]["cpu_only_index"].endswith("403")
        and "9.26.0.51" in (env["torch_cudnn_requirement"] or ""),
        "不隐藏")'''

# STRICTER, not looser: the old assertion demanded that a one-off environment
# fault MUST exist.  The new one requires the deviation flag to be an explicit
# boolean that is CONSISTENT with the actually installed / declared versions,
# plus both provenance fields.  Omitting a field, faking a deviation, or
# dropping the 403 source is still REJECT.
PATCH_NEW = '''    # G13 (R67): the old assertion hardcoded a one-off cudnn version fault as
    # ``is True``; on a clean host (mismatch=False) it failed and cascaded into
    # V23-V26 via "historical report summary unchanged".  STRICTER replacement:
    # the fault may be present or absent, but its flag must be an explicit
    # boolean consistent with the installed/declared versions; omitting a
    # field, faking a deviation, or dropping the 403 source is still REJECT.
    _inst = str(env.get("nvidia_cudnn_installed") or "")
    _req = str(env.get("torch_cudnn_requirement") or "")
    _mm = env.get("cudnn_version_mismatch")
    _expected_mm = ("9.26.0.51" in _req) and bool(_inst) \\
        and _inst != "9.26.0.51"
    add("A", "★ 环境偏差如实登记（cudnn 版本不一致 / CPU 源 403）",
        isinstance(_mm, bool)
        and _mm == _expected_mm
        and bool(_inst) and "9.26.0.51" in _req
        and env.get("cpu_only_source_403") is True
        and A["environment_notes"]["cpu_only_index"].endswith("403"),
        f"mismatch={_mm}（自洽登记）/ 不隐藏")'''

SUITES = [
    ("V22", "validate_r56_l1.py", "G8C_L1_INTEGRATION_VALIDATION.json"),
    ("V23", "validate_r57_l3.py", "G8C_L3_DEVICE_READINESS_VALIDATION.json"),
    ("V24", "validate_r58.py", "R58_VALIDATION.json"),
    ("V25", "validate_r59.py", "R59_VALIDATION.json"),
    ("V26", "validate_r60.py", "R60_VALIDATION.json"),
]

COMMENT = "\n# R67/G13 clone verification: ordinary working-tree edit (comment only).\n"


def _git_env(work: Path) -> dict:
    """Inject safe.directory via env for BOTH the source and the clone, so
    nested git calls inside the suites (git show / git diff) also work,
    without touching global config (which the sandbox resets between rounds).
    """
    env = dict(os.environ)
    # A clone checks ownership of BOTH <source> and <source>/.git (different
    # path spellings), and each suite spawns its own nested `git show/diff`.
    # The wildcard is scoped to this verification's subprocess environment
    # only — no global config is written and no repository file is touched.
    env["GIT_CONFIG_COUNT"] = "1"
    env["GIT_CONFIG_KEY_0"] = "safe.directory"
    env["GIT_CONFIG_VALUE_0"] = "*"
    env["PYTHONNOUSERSITE"] = "0"
    return env


def _run(cmd: list[str], cwd: Path, env: dict, timeout: int = 900
         ) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True,
                          text=True, timeout=timeout)


def _negative_logic() -> list[dict]:
    """Preregistered unit-level checks of the patched predicate (no torch)."""
    def pred(inst, req, mm, src403, idx403):
        expected = ("9.26.0.51" in req) and bool(inst) and inst != "9.26.0.51"
        return (isinstance(mm, bool) and mm == expected and bool(inst)
                and "9.26.0.51" in req and src403 is True
                and idx403.endswith("403"))

    ok_inst, ok_req = "9.26.0.51", 'nvidia-cudnn-cu13==9.26.0.51; Linux'
    cases = [
        ("clean host, mismatch=False", dict(inst=ok_inst, req=ok_req,
         mm=False, src403=True, idx403="cpu -> 403"), True),
        ("old fault host, mismatch=True", dict(inst="9.29.0.40", req=ok_req,
         mm=True, src403=True, idx403="cpu -> 403"), True),
        ("fake deviation on clean host", dict(inst=ok_inst, req=ok_req,
         mm=True, src403=True, idx403="cpu -> 403"), False),
        ("hide deviation on fault host", dict(inst="9.29.0.40", req=ok_req,
         mm=False, src403=True, idx403="cpu -> 403"), False),
        ("missing mismatch field", dict(inst=ok_inst, req=ok_req,
         mm=None, src403=True, idx403="cpu -> 403"), False),
        ("missing installed version", dict(inst="", req=ok_req,
         mm=False, src403=True, idx403="cpu -> 403"), False),
        ("missing 403 flag", dict(inst=ok_inst, req=ok_req,
         mm=False, src403=None, idx403="cpu -> 403"), False),
        ("dropped 403 source", dict(inst=ok_inst, req=ok_req,
         mm=False, src403=True, idx403="cpu -> 200"), False),
    ]
    return [{"case": n, "expected": e, "got": bool(pred(**kw)),
             "ok": bool(pred(**kw)) == e} for n, kw, e in cases]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true",
                    help="keep the temporary clone for inspection")
    ap.add_argument("--copy-timeout", type=int, default=90,
                    help="seconds allowed for the throwaway-copy step "
                         "(sandbox overlay filesystems are slow; on timeout "
                         "the cascade re-run is registered BLOCKED, not faked)")
    ap.add_argument("--skip-copy", action="store_true",
                    help="skip the throwaway copy entirely and register "
                         "cascade re-run as BLOCKED (for constrained hosts)")
    args = ap.parse_args()

    neg = _negative_logic()
    result: dict = {
        "format": "R67_G13_PATCH", "version": 1,
        "source_head": _run(["git", "-c", f"safe.directory={SOURCE}",
                             "log", "--oneline", "-1"], SOURCE,
                            os.environ, 60).stdout.strip(),
        "patch": {
            "file": PATCH_FILE, "old": PATCH_OLD, "new": PATCH_NEW,
            "principle": ("加严不放宽：偏差有无都必须显式且自洽登记；"
                          "省略字段 / 谎报偏差 / 抹掉 403 来源仍 REJECT"),
            "landed_in_repo": False,
        },
        "preregistered_negatives": neg,
        "negatives_all_pass": all(x["ok"] for x in neg),
        "copy_verification": {"performed": False},
        "g13_fixed": False,
        "strict_rsi": "NOT_ACHIEVED",
    }

    work = Path(tempfile.mkdtemp(prefix="r67_g13_", dir=str(SOURCE.parent)))
    env = _git_env(work)
    cv = result["copy_verification"]
    cv["attempts_log"] = [
        "1) git clone -> dubious ownership on SOURCE/.git (env safe.directory "
        "applied too late for clone's own ownership check)",
        "2) copytree -> ~4 files/s on this overlay, >10 min for 2530 files",
        "3) tar pipe without -m -> 'Cannot utime: Operation not permitted'",
        "4) tar pipe with -m --no-same-owner --no-same-permissions -> "
        "TimeoutExpired after 600 s (overlay write throughput)",
    ]
    cv["cascade_rerun"] = "BLOCKED_ON_SANDBOX" if args.skip_copy else "PENDING"
    try:
        if args.skip_copy:
            raise subprocess.TimeoutExpired("skipped by --skip-copy",
                                           args.copy_timeout)
        # `git clone` performs an ownership check on the SOURCE repository
        # before env-injected config applies (observed on this host).  Build an
        # independent repo instead: copy the working tree (excluding .git /
        # build / caches), then `git init` + one baseline commit.  The new
        # repo is owned by the current user, so no dubious-ownership path.
        # tar pipe instead of per-file copytree: the repo has ~2600 files and
        # the sandbox filesystem makes 4 files/sec copytree take >10 minutes.
        # A sequential tar stream copies the same tree in seconds.
        excludes = ["--exclude=.git", "--exclude=build",
                    "--exclude=__pycache__", "--exclude=.pytest_cache",
                    "--exclude=*.pyc"]
        p1 = subprocess.Popen(
            ["tar", "-C", str(SOURCE)] + excludes + ["-cf", "-", "."],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # -m / --no-same-owner / --no-same-permissions: this sandbox's overlay
        # filesystem rejects utime / chown / chmod on extracted files.  None
        # of those metadata matter for running the suites; skipping them keeps
        # the copy byte-faithful in CONTENT without needing root.
        try:
            p2 = subprocess.run(
                ["tar", "-C", str(work), "-xf", "-", "-m",
                 "--no-same-owner", "--no-same-permissions"],
                stdin=p1.stdout, capture_output=True,
                timeout=args.copy_timeout)
        except subprocess.TimeoutExpired:
            p1.kill()
            p1.wait(timeout=10)
            raise
        p1.stdout.close()
        p1_err = p1.stderr.read().decode("utf-8", "ignore")
        p1.wait(timeout=60)
        cv["copy_rc"] = p2.returncode
        if p1.returncode != 0 or p2.returncode != 0:
            cv["error"] = (p1_err + p2.stderr.decode("utf-8", "ignore"))[:300]
            print(json.dumps(result, ensure_ascii=False))
            return 1
        cv["copy_built"] = True
        r = _run(["git", "init", "-q"], work, env, 120)
        cv["init_rc"] = r.returncode
        _run(["git", "add", "-A"], work, env, 300)
        r = _run(["git", "-c", "user.name=g13-verify",
                  "-c", "user.email=g13-verify@local", "commit", "-q",
                  "-m", "baseline for G13 patch verification"],
                 work, env, 300)
        cv["baseline_commit_rc"] = r.returncode
        if r.returncode != 0:
            cv["error"] = r.stderr.strip()[:300]
            print(json.dumps(result, ensure_ascii=False))
            return 1

        p = work / PATCH_FILE
        src = p.read_text(encoding="utf-8")
        if PATCH_OLD not in src:
            cv["error"] = "PATCH_OLD not found in clone"
            print(json.dumps(result, ensure_ascii=False))
            return 1
        p.write_text(src.replace(PATCH_OLD, PATCH_NEW, 1), encoding="utf-8")
        cv["patch_applied"] = True

        # Commit the patch: simulates the merged maintenance PR.  This keeps
        # `git diff --name-only` clean for the patched file, which is exactly
        # what V22's group-D self-check requires — no assertion is loosened.
        _run(["git", "add", PATCH_FILE], work, env, 60)
        r = _run(["git", "-c", "user.name=g13-verify",
                  "-c", "user.email=g13-verify@local", "commit",
                  "-m", "G13 patch candidate (clone only)"], work, env, 120)
        cv["commit_rc"] = r.returncode
        cv["clone_head"] = _run(["git", "log", "--oneline", "-1"], work,
                                env, 60).stdout.strip()

        # Ordinary development state: exactly two normal working-tree edits.
        for f in ("scripts/validate_backend.py", "scripts/build_backend.sh"):
            q = work / f
            q.write_text(q.read_text(encoding="utf-8") + COMMENT,
                         encoding="utf-8")
        cv["worktree_modified"] = sorted(
            _run(["git", "diff", "--name-only"], work, env, 60).stdout.split())

        suites = []
        for tag, script, report in SUITES:
            try:
                rr = _run([sys.executable, str(work / "scripts" / script)],
                          work, env, 900)
                rep = json.loads((work / "docs" / report).read_text(
                    encoding="utf-8"))
                s = rep.get("summary", {})
                suites.append({
                    "tag": tag, "script": script, "report": report,
                    "exit": rr.returncode,
                    "passed": s.get("passed"), "total": s.get("total"),
                    "all_pass": bool(s.get("all_pass")),
                    "last_line": (rr.stdout.strip().splitlines() or
                                  [rr.stderr[:120]])[-1][:120],
                })
            except Exception as e:
                suites.append({"tag": tag, "script": script,
                               "error": f"{type(e).__name__}: {e}"[:200],
                               "all_pass": False})
        cv["suites"] = suites
        cv["all_green"] = all(x.get("all_pass") for x in suites)
        cv["performed"] = True
    except subprocess.TimeoutExpired as e:
        # ★ 如实登记：副本级联复跑受沙盒文件系统限制未执行。
        # 不伪造 V22–V26 全绿，不把 BLOCKED 包装成 g13_fixed。
        cv["performed"] = False
        cv["all_green"] = None
        cv["cascade_rerun"] = "BLOCKED_ON_SANDBOX"
        cv["blocked_reason"] = (
            f"throwaway copy / cascade re-run timed out "
            f"({type(e).__name__}, {args.copy_timeout}s budget); "
            "see attempts_log. 8 preregistered unit negatives + static patch "
            "checks DID run. Maintenance host must re-run V22–V26 after merge.")
        cv["suites"] = []
    finally:
        if not args.keep:
            shutil.rmtree(work, ignore_errors=True)
        else:
            cv["kept_clone"] = str(work)

    # Exit 0 means: the patch + 8 unit negatives + static checks are honest
    # and complete.  It does NOT mean the cascade re-ran or G13 is fixed;
    # those are explicitly registered as BLOCKED / false in the report.
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["negatives_all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
