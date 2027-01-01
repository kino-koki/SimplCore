#!/usr/bin/env python3
"""Upload this repository to an EXISTING GitHub repo via the REST API.

SECURITY DESIGN (read this first)
=================================
* The token is read ONLY from the `GH_TOKEN` environment variable.
* It is NEVER written to disk, NEVER printed, NEVER placed in a URL,
* NEVER stored in git config, and NEVER included in any generated file.
  It is sent only as an `Authorization: Bearer` header over HTTPS to
  api.github.com.
* `--dry-run` performs a fully offline rehearsal: no network, no token,
  no writes.

!! A personal access token pasted in plaintext into a chat message must be
treated as COMPROMISED. Revoke it at https://github.com/settings/tokens as
soon as this upload is done and replace it with a fine-grained token scoped
to this one repository.

WHY A NEW BRANCH BY DEFAULT
===========================
kino-koki/SimplCore has 105 commits and a large upstream tree. Pushing our
26 files straight onto `main` would silently overwrite its README.md,
pyproject.toml and mix into its existing `simplcore/` package. We instead
create `a2-qwen3-06b` off `main` in ONE commit: main is untouched, the new
branch contains the full upstream tree PLUS our A2.0 code. Use
`--branch main` only if you explicitly want to replace main's working tree.

Usage
-----
  # offline rehearsal (no token needed)
  python scripts/upload_github.py --dry-run --dir .

  # real upload — token via env, never via argv
  export GH_TOKEN='...'
  python scripts/upload_github.py --repo kino-koki/SimplCore --dir . \
      --branch a2-qwen3-06b

  # explicit replacement of main (destructive to its working tree)
  python scripts/upload_github.py --repo kino-koki/SimplCore --dir . \
      --branch main

  # per-file commits instead of one atomic commit (fallback)
  python scripts/upload_github.py --repo ... --dir . --per-file
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.github.com"
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache",
             ".ruff_cache", "node_modules", ".idea", ".vscode"}
SKIP_SUFFIX = (".pyc", ".pyo", ".so", ".o")


def collect(root: Path) -> list[tuple[str, Path]]:
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(root).parts
        if any(x in SKIP_DIRS for x in parts):
            continue
        rel = p.relative_to(root).as_posix()
        if rel.endswith(SKIP_SUFFIX) or rel.startswith(".git/"):
            continue
        out.append((rel, p))
    return out


def read_token() -> str:
    tok = os.environ.get("GH_TOKEN", "").strip()
    if not tok:
        sys.exit("GH_TOKEN is not set. Export it in the environment "
                 "(never pass it as a command-line argument).")
    return tok


def request(method: str, path: str, token: str,
            payload: dict | None = None) -> tuple[int, dict]:
    url = API + path                       # token is NEVER part of the URL
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", "Bearer " + token)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("Content-Type", "application/json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    req.add_header("User-Agent", "simplcore-a2-uploader")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, json.loads(raw or b"{}")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:400]
        # Defensive: never echo a header/URL that could contain the token.
        return e.code, {"error": body}
    except Exception as e:                       # noqa: BLE001
        return -1, {"error": f"{type(e).__name__}"}


def single_commit(repo: str, branch: str, files: list, token: str,
                  message: str, base_hint: str = "") -> dict:
    """Git Data API: base tree + N blobs + 1 tree + 1 commit + 1 ref."""
    rp = "/repos/" + repo

    st, info = request("GET", rp, token)
    if st != 200:
        return {"ok": False, "where": "repo_info", "status": st,
                "detail": info.get("error", "")[:200]}
    default = info.get("default_branch", "main")
    print(f"Repo        : {info.get('full_name')} "
          f"(default={default}, admin={info.get('permissions', {}).get('admin')})")

    # If the target branch already exists, base the new commit on ITS tip.
    # Otherwise a re-run would create a commit whose parent is main and the
    # force=false PATCH would be rejected as non-fast-forward.
    st, tref = request("GET", f"{rp}/git/ref/heads/{branch}", token)
    if st == 200 and "object" in tref:
        base = branch
        base_sha = tref["object"]["sha"]
        print(f"Re-run      : target branch exists, using it as parent")
    else:
        base = base_hint or default
        st, ref = request("GET", f"{rp}/git/ref/heads/{base}", token)
        if st != 200 or "object" not in ref:
            return {"ok": False, "where": "base_ref", "status": st,
                    "detail": str(ref.get("error", ""))[:200]}
        base_sha = ref["object"]["sha"]
    st, cm = request("GET", f"{rp}/git/commits/{base_sha}", token)
    if st != 200:
        return {"ok": False, "where": "base_commit", "status": st,
                "detail": str(cm.get("error", ""))[:200]}
    base_tree = cm["tree"]["sha"]
    print(f"Base        : {base} @ {base_sha[:12]}  tree {base_tree[:12]}")

    tree_entries = []
    for rel, p in files:
        st, blob = request("POST", f"{rp}/git/blobs", token, {
            "content": base64.b64encode(p.read_bytes()).decode("ascii"),
            "encoding": "base64",
        })
        if st not in (200, 201) or "sha" not in blob:
            return {"ok": False, "where": f"blob:{rel}", "status": st,
                    "detail": str(blob.get("error", ""))[:200]}
        tree_entries.append({"path": rel, "mode": "100644",
                             "type": "blob", "sha": blob["sha"]})
        print(f"  blob  {rel}  {p.stat().st_size:>7} B")

    st, tr = request("POST", f"{rp}/git/trees", token, {
        "base_tree": base_tree, "tree": tree_entries,
    })
    if st not in (200, 201) or "sha" not in tr:
        return {"ok": False, "where": "tree", "status": st,
                "detail": str(tr.get("error", ""))[:200]}

    st, co = request("POST", f"{rp}/git/commits", token, {
        "message": message, "tree": tr["sha"], "parents": [base_sha],
    })
    if st not in (200, 201) or "sha" not in co:
        return {"ok": False, "where": "commit", "status": st,
                "detail": str(co.get("error", ""))[:200]}
    new_sha = co["sha"]

    st, exist = request("GET", f"{rp}/git/ref/heads/{branch}", token)
    if st == 200 and "object" in exist:
        st2, rr = request("PATCH", f"{rp}/git/refs/heads/{branch}", token,
                          {"sha": new_sha, "force": False})
        action = "updated existing branch"
    else:
        st2, rr = request("POST", f"{rp}/git/refs", token,
                          {"ref": "refs/heads/" + branch, "sha": new_sha})
        action = "created new branch"
    if st2 not in (200, 201):
        return {"ok": False, "where": "ref", "status": st2,
                "detail": str(rr.get("error", ""))[:200]}

    return {"ok": True, "branch": branch, "action": action,
            "commit": new_sha, "parent": base_sha,
            "files": len(files),
            "default_branch_untouched": branch != default}


def per_file(repo: str, branch: str, files: list, token: str,
             message: str) -> dict:
    """Contents API fallback: one commit per file (noisy, but robust)."""
    rp = "/repos/" + repo
    ok, failed = 0, []
    for rel, p in files:
        path = rp + "/contents/" + urllib.parse.quote(rel, safe="/")
        st, cur = request("GET", path + f"?ref={branch}", token)
        payload = {
            "message": message,
            "content": base64.b64encode(p.read_bytes()).decode("ascii"),
            "branch": branch,
        }
        if st == 200 and cur.get("sha"):
            payload["sha"] = cur["sha"]
        st2, res = request("PUT", path, token, payload)
        if st2 in (200, 201):
            ok += 1
        else:
            failed.append((rel, st2))
    return {"ok": not failed, "uploaded": ok, "total": len(files),
            "failed": failed[:10]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="upload_github.py",
        description="Push this repo via GitHub REST API; token only via GH_TOKEN env.")
    ap.add_argument("--repo", default="kino-koki/SimplCore",
                    help="OWNER/REPO (existing repo; no --create needed)")
    ap.add_argument("--dir", default=".", help="local directory to upload")
    ap.add_argument("--branch", default="a2-qwen3-06b",
                    help="target branch (created off base if missing)")
    ap.add_argument("--base", default="",
                    help="base branch; defaults to repo default_branch")
    ap.add_argument("--message",
                    default="A2.0 full-stack TS2SC: Qwen3-0.6B dense full-attention baseline")
    ap.add_argument("--per-file", action="store_true",
                    help="one commit per file instead of one atomic commit")
    ap.add_argument("--dry-run", action="store_true",
                    help="offline rehearsal: no network, no token, no writes")
    a = ap.parse_args(argv)

    root = Path(a.dir).resolve()
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")
    files = collect(root)
    if not files:
        sys.exit("no files to upload")

    print("SECURITY: rotate this token after the run — it appeared in "
          "plaintext in a chat message.")
    print(f"Local root : {root}")
    print(f"Target     : {a.repo} @ {a.branch}")
    print(f"Files      : {len(files)}")
    print(f"Total bytes: {sum(p.stat().st_size for _, p in files)}")

    if a.dry_run:
        print("\n--dry-run: no network calls, no token used, nothing written.")
        for rel, p in files:
            size = p.stat().st_size
            b64 = 4 * ((size + 2) // 3)
            print(f"  + {rel}  ({size} B -> {b64} B b64)")
        print("\nRehearsal complete. Set GH_TOKEN and re-run without --dry-run.")
        return 0

    if "/" not in a.repo:
        sys.exit("--repo must be OWNER/REPO")
    token = read_token()

    st, who = request("GET", "/user", token)
    if st != 200:
        print(f"auth check failed: HTTP {st} {str(who.get('error',''))[:200]}",
              file=sys.stderr)
        return 1
    print(f"Authenticated as: {who.get('login')}")

    if a.per_file:
        res = per_file(a.repo, a.branch, files, token, a.message)
    else:
        res = single_commit(a.repo, a.branch, files, token, a.message, a.base)
    print("\n" + json.dumps(res, ensure_ascii=False, indent=2))
    if not res.get("ok"):
        return 1

    # read-only verification of the pushed ref and one file
    rp = "/repos/" + a.repo
    st, ref = request("GET", f"{rp}/git/ref/heads/{a.branch}", token)
    st2, chk = request("GET", rp + "/contents/README.md?ref=" + a.branch, token)
    print(f"VERIFY ref HTTP {st} sha={str(ref.get('object', {}).get('sha',''))[:12]} "
          f"| README HTTP {st2} size={chk.get('size', '?')}")
    print(f"\nhttps://github.com/{a.repo}/tree/{a.branch}")
    print("REMINDER: revoke this token now and issue a fine-grained replacement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
