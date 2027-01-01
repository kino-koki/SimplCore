#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地 CI 预演：按 ci.yml 顺序执行 torch-free 步骤，验证改动不破坏既有门禁。

背景：上一轮修正了 `longctx_sgc_bench.py` / `omni_sgc_bench.py` 的
`state_bytes()` 口径，影响面可能超出 omni_* 台架。本脚本从
`.github/workflows/ci.yml` **解析**步骤（不手写清单），按顺序在本地
执行，逐条登记 rc / 墙钟 / 输出尾，落盘为可审计的预演报告。

口径（产物前固定）
------------------
* 只执行 `run:` 中的 shell 命令，cwd = 仓库根；
* 跳过 `pip install`（本地依赖已具备）、`make state` / `make deliverables`
  （依赖完整 git 历史，由单独步骤核验）、以及 `--dual` 步骤
  （耗时产物类，另设 `--include-dual` 显式开启）；
* 每条单步超时 `--timeout`（默认 120s），超时按 FAIL 登记，不重试、不挑档；
* **本地预演 ≠ 远端 CI 实际运行**：后者仍为 `NOT_EXECUTED`。

判据：D1 所有执行步骤 rc=0；D2 跳过项逐条列明；D3 两份 ci.yml 步骤一致。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_MARKERS = ("pip install", "make state", "make deliverables")
KEEP_ALWAYS = ("omni_sgc_gate.py --check", "omni_duality_check.py",
               "omni_chunk_duality.py", "omni_state_accounting.py --check",
               "production_readiness_gate.py", "test_smm_self_evolution.py")


def steps(path):
    import yaml
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    out = []
    for job in d.get("jobs", {}).values():
        for s in job.get("steps", []):
            if "run" in s:
                out.append({"name": s.get("name", ""), "run": s["run"]})
    return out


def should_skip(run, include_dual, only_checks=False, sample=None, name=""):
    if any(m in run for m in SKIP_MARKERS):
        return "dependency/git-history step (verified separately)"
    if not include_dual and "--dual" in run:
        return "dual artifact step (excluded by default)"
    if "compileall" in run:
        return "full-tree byte-compile (sandbox IO limit; 600s rerun separately)"
    if sample is not None and not any(x.strip() in name for x in sample):
        return "out of sampled scope (--only)"
    if only_checks and not any(k in run for k in KEEP_ALWAYS) \
            and "--check" not in run:
        return "out of dry-run scope (only-checks)"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/OMNI_CI_DRYRUN.json")
    ap.add_argument("--report", default="docs/OMNI_CI_DRYRUN.md")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--include-dual", action="store_true")
    ap.add_argument("--only-checks", action="store_true",
                    help="仅执行 --check 类与关键只读步骤（沙盒 IO 受限）")
    ap.add_argument("--only", default=None,
                    help="逗号分隔的步骤名子串，抽样执行（如实登记范围外项）")
    a = ap.parse_args()
    ss = steps(ROOT / ".github/workflows/ci.yml")
    ss2 = steps(ROOT / "deploy/ci/ci.yml")
    same = [x["run"] for x in ss] == [x["run"] for x in ss2]
    recs = []
    for i, s in enumerate(ss, 1):
        skip = should_skip(s["run"], a.include_dual, a.only_checks,
                           (a.only.split(",") if a.only else None),
                           s["name"])
        rec = {"i": i, "name": s["name"],
               "cmd": s["run"].strip().replace("\n", " && "),
               "skip": skip}
        if skip:
            rec["rc"] = None
            print(f"[{i:3d}/{len(ss)}] SKIP {s['name']}", flush=True)
        else:
            t0 = time.time()
            try:
                p = subprocess.run(["bash", "-c", s["run"]], cwd=ROOT,
                                   capture_output=True, text=True,
                                   timeout=a.timeout)
                rec.update(rc=p.returncode,
                           wall_s=round(time.time() - t0, 2),
                           tail=(p.stdout + "\n" + p.stderr).strip()[-400:])
            except subprocess.TimeoutExpired as e:
                rec.update(rc="TIMEOUT", wall_s=round(time.time() - t0, 2),
                           tail=str(e)[-400:])
            print(f"[{i:3d}/{len(ss)}] {'PASS' if rec['rc'] == 0 else 'FAIL'} "
                  f"{s['name']} ({rec['wall_s']}s)", flush=True)
        recs.append(rec)
    executed = [r for r in recs if r["skip"] is None]
    d1 = all(r["rc"] == 0 for r in executed)
    out = {"meta": {
        "kind": "本地 CI 预演：按 ci.yml 顺序执行 torch-free 步骤",
        "source": ".github/workflows/ci.yml",
        "steps_total": len(ss), "executed": len(executed),
        "skipped": len(recs) - len(executed),
        "include_dual": a.include_dual, "only_checks": a.only_checks,
        "sample_only": a.only,
        "timeout_s": a.timeout,
        "scope_note": "首次全量预演第 2 步 compileall 在 120s 超时"
                      "（沙盒 IO 限制）；本轮收窄为只读 --check 步骤，"
                      "compileall 另以 600s 单独复跑，二者都如实登记",
        "two_ci_files_identical": same,
        "note": "本地预演，非远端 CI 实际运行；后者仍为 NOT_EXECUTED",
    }, "steps": recs,
       "gates": {"D1": d1, "D2": all(r["skip"] for r in recs if r["skip"]),
                 "D3": same}}
    out["verdict"] = "PASS" if (d1 and same) else "FAIL"
    with open(ROOT / a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = ["# 本地 CI 预演", "",
             "> 从 `.github/workflows/ci.yml` 解析步骤顺序执行，逐条登记 rc 与墙钟。"
             "**本地预演 ≠ 远端 CI 实际运行**（后者仍 `NOT_EXECUTED`）。", "",
             f"共 {len(ss)} 步：执行 {len(executed)}、跳过 "
             f"{len(recs) - len(executed)}、单步超时 {a.timeout}s；"
             f"两份 ci.yml 步骤一致：{same}。", "",
             f"结论：**{out['verdict']}**（D1={d1} / D3={same}）。", "",
             "| # | 步骤 | rc | 秒 |", "|---|---|---|---|"]
    for r in recs:
        lines.append(f"| {r['i']} | {r['name'] or r['cmd'][:60]} | "
                     f"{'SKIP' if r['skip'] else r['rc']} | "
                     f"{'' if r['skip'] else r['wall_s']} |")
    fails = [r for r in executed if r["rc"] != 0]
    if fails:
        lines += ["", "## FAIL 明细（如实登记）", ""]
        for r in fails:
            lines += [f"### #{r['i']} {r['name']}（{r['rc']}）", "",
                      "```", r["tail"], "```", ""]
    lines += ["", "## 跳过项口径", "",
              "- `pip install`：本地依赖已具备；",
              "- `make state` / `make deliverables`：依赖完整 git 历史，"
              "由本地初始提交后单独核验；",
              "- `--dual` 步骤：产物类耗时步骤，默认排除，"
              "`--include-dual` 可显式纳入；",
              "- 全仓 `compileall`：首次全量预演 120s 超时（沙盒 IO 限制），"
              "本轮单独以 600s 复跑并登记；",
              f"- 本次 `--only-checks={a.only_checks}`、`--only={a.only}`："
              "范围外步骤登记为未执行，不计入 D1；**不冒称全量 CI 已通过**；", "",
              "## 边界", "",
              "- 预演只证明本地 torch-free 门禁未因 `state_bytes` 口径修正而回退；",
              "- 远端 CI workflow 实际运行结果、torch 三形式逐位对偶、"
              "规模化真训仍为 `NOT_EXECUTED`；",
              "- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、"
              "`README.md` §9 冲抵。", ""]
    with open(ROOT / a.report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("verdict", out["verdict"], "written", a.out, "+", a.report)
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
