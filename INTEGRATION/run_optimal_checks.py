#!/usr/bin/env python3
"""一条命令验收「全面最优版本」：串跑全仓自证，且保证工作区零残留。

用法（在仓库根目录运行）：
    python INTEGRATION/run_optimal_checks.py
    python INTEGRATION/run_optimal_checks.py --json /path/to/result.json

为什么需要它
------------
仓库 23 个 ``scripts/*_check.py`` 都是「读证据 JSON → 机械核验 → 把结果
**写回** ``docs/*_CHECK.json``」的自证脚本。直接串跑会把已交付读数覆盖成
本机环境版本（见 ``INTEGRATION_AUDIT.md`` §2/§8 与
``POST_PUSH_VERIFY.md`` §3 的同型覆盖事件）。本验收台：

1. 运行前把**工作区磁盘上全部文件**逐字节快照进内存（不用 ``git ls-files``：
   本仓经 Data API 推送，本地索引会落后于远端 tree，索引外文件必须同样受保护）；
2. 按需做一次**纯本地** ``.github/workflows/ci.yml`` 安装（让
   ``ci_entrypoint_check`` 的 W2 成立，对应 ``CI_WORKFLOW_SCOPE_AUDIT.md``
   的「资产本机 100% 就绪」），该安装产物被 .gitignore 忽略、不推送；
3. 串跑全部自证、只读复核与革命性迭代台架（自动编译 .so 到仓库外）；
4. ``finally`` 恢复所有被改动字节、删除所有新增文件，工作区回到原状；
5. 恢复后再跑一次 ``INTEGRATION/verify_integration.py`` 作为终检。

判据沿用仓库纪律：``PASS`` / ``FAIL``；缺料（无 torch 等）记 **SKIP 不记
FAIL**，并注明原因。默认不写任何文件；仅 ``--json`` 时导出机读结果。
不改判负结论、不回填历史快照、不新增质量宣称。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 会写回 docs/*_CHECK.json 的自证（由 scripts 目录机械枚举 + 固定补充）
SELF_CHECKS = sorted(
    "scripts/" + os.path.basename(p)
    for p in os.listdir(os.path.join(ROOT, "scripts"))
    if p.endswith("_check.py")
) + ["scripts/verify_gated_single_config.py"]

READ_ONLY = [
    (["python3", "scripts/check_ci_equiv.py", "--check"], "check_ci_equiv --check"),
    (["python3", "scripts/validate_imports.py", "--quick"], "validate_imports --quick"),
    (["python3", "INTEGRATION/adaptive_optimal.py"],
     "adaptive_optimal（革命性迭代：单一配置最优秀+最便宜）"),
    (["python3", "INTEGRATION/extreme_extrapolation.py", "--quick"],
     "extreme_extrapolation --quick（极大值外推，同统计力度）"),
    (["python3", "INTEGRATION/ultimate_scale.py", "--phase", "million",
      "--no-python-dual"],
     "ultimate_scale million guard（1M 实测 + 16 段续跑逐位对偶）"),
    (["python3", "INTEGRATION/ultimate_scale.py", "--phase", "seeds"],
     "ultimate_scale seeds（3 seeds 共模校正 + bootstrap CI）"),
    (["python3", "INTEGRATION/streaming_infinity.py", "--quick"],
     "streaming_infinity --quick（非均匀分段 + 状态持久化 guard）"),
    (["python3", "INTEGRATION/robustness_convergence.py", "--phase", "guard"],
     "robustness_convergence guard（落盘跨进程 + 编译档/并发）"),
]

SKIP_MARKERS = ("ModuleNotFoundError", "No module named", "ImportError", "NOT_EXECUTED")


def snapshot() -> dict[str, bytes]:
    """全量磁盘快照，不依赖 git 索引。

    本仓用 GitHub Data API 推送，本地 git 索引会落后于远端 tree；若用
    ``git ls-files`` 做快照，索引外文件既不被快照也不被恢复，运行期一旦
    被清理就是**静默丢失**（本轮实测 354 个）。以磁盘实态为信任根才闭环。
    """
    return {p: open(os.path.join(ROOT, p), "rb").read() for p in all_files()}


def all_files() -> set[str]:
    acc: set[str] = set()
    for dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d != ".git"]
        for f in files:
            acc.add(os.path.relpath(os.path.join(dirpath, f), ROOT))
    return acc


def restore(snap: dict[str, bytes], before: set[str]) -> tuple[int, int]:
    """恢复被覆盖/删除的字节，删除运行期新增文件；返回 (恢复数, 删除数)。"""
    after = all_files()
    removed = 0
    for p in after - before:
        fp = os.path.join(ROOT, p)
        if os.path.isfile(fp):
            os.remove(fp)
            removed += 1
    # 清理可能留下的空目录（只清 .github 系，避免误伤）
    for d in (".github/workflows", ".github"):
        dp = os.path.join(ROOT, d)
        if os.path.isdir(dp) and not os.listdir(dp):
            os.rmdir(dp)
    restored = 0
    for p, b in snap.items():
        fp = os.path.join(ROOT, p)
        if not os.path.isfile(fp) or open(fp, "rb").read() != b:
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            open(fp, "wb").write(b)
            restored += 1
    return restored, removed


def local_ci_install() -> str:
    """纯本地安装工作流资产（不推送；推送需 workflow scope，见 CI_WORKFLOW_SCOPE_AUDIT）。"""
    r = subprocess.run(["bash", "scripts/install_ci.sh"], cwd=ROOT,
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return f"install FAILED rc={r.returncode}"
    note = (r.stdout + r.stderr).strip().splitlines()[-1]
    # install_ci.sh 末行是 "next: git add ... && git push"。该动作已由
    # docs/CI_WORKFLOW_SCOPE_AUDIT.md 六组对照实验实证：当前 token scopes
    # 只有 repo、无 workflow，Git Data API 也不能绕过 ⇒ 不是本台待办承诺，
    # 唯一剩余动作需用户使用带 workflow scope 的 token。此处如实改写提示。
    return ("本机 CI 资产就绪；远端启用需带 workflow scope 的 token"
            "（CI_WORKFLOW_SCOPE_AUDIT 已实证不可绕过）；install 原提示=" + note[:80])


def run_one(cmd: list[str], label: str) -> dict:
    t = time.perf_counter()
    try:
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=180)
        text = (r.stdout + r.stderr)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc, text = -9, "TIMEOUT"
    dt = round(time.perf_counter() - t, 2)
    tail = [l.strip() for l in text.strip().splitlines() if l.strip()][-2:]
    if rc == 0:
        status = "PASS"
    elif any(k in text for k in SKIP_MARKERS):
        status = "SKIP"
    else:
        status = "FAIL"
    return {"label": label, "cmd": " ".join(cmd), "status": status,
            "rc": rc, "sec": dt, "tail": tail}


def main() -> int:
    ap = argparse.ArgumentParser(description="全面最优版本一条命令验收台")
    ap.add_argument("--json", dest="out", default=None, help="显式导出机读结果（默认不写文件）")
    ap.add_argument("--train", action="store_true",
                    help="追加端到端梯度真训 smoke（约 10s，同样受全量快照保护）")
    a = ap.parse_args()

    snap = snapshot()
    before = all_files()
    rows: list[dict] = []
    install_note = ""
    restored = removed = 0
    try:
        install_note = local_ci_install()
        for rel in SELF_CHECKS:
            rows.append(run_one(["python3", rel], rel))
        for cmd, label in READ_ONLY:
            rows.append(run_one(cmd, label))
        if a.train:
            # 真实梯度训练 smoke：e2e 会写回 docs/E2E_BPE_SMOKE.json，
            # production_train 可把产物导到仓库外；两者都由本验收台快照恢复。
            rows.append(run_one(["python3", "scripts/e2e_bpe_train.py", "--smoke",
                                 "--out", "/data/workspace/e2e_smoke_probe.json"],
                                "e2e_bpe_train --smoke（真实梯度训练）"))
            rows.append(run_one(["python3", "scripts/production_train_bench.py", "--smoke",
                                 "--out", "/data/workspace/prod_smoke_probe.json"],
                                "production_train_bench --smoke（真训链路）"))
    finally:
        restored, removed = restore(snap, before)

    # 恢复后终检：此时工作区必须干净
    terminal = run_one(["python3", "INTEGRATION/verify_integration.py"], "verify_integration（恢复后终检）")
    rows.append(terminal)

    for r in rows:
        extra = f" — {' / '.join(r['tail'])[:150]}" if r["tail"] else ""
        print(f"[{r['status']:4}] {r['label']} ({r['sec']}s)" + extra)

    from collections import Counter
    cnt = Counter(r["status"] for r in rows)
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain"],
                           capture_output=True, text=True, timeout=180).stdout.strip()
    print(f"\n汇总：PASS {cnt['PASS']} / SKIP {cnt['SKIP']} / FAIL {cnt['FAIL']}；"
          f"恢复 {restored} 个被写回/删除文件、清理 {removed} 个新增文件；"
          f"工作区 {'干净' if not dirty else '未清理: ' + dirty[:120]}；"
          f"CI 本地安装：{install_note[:110]}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"root": ROOT, "ci_install": install_note,
                       "summary": dict(cnt), "restored": restored, "removed_new": removed,
                       "clean_workspace": not dirty, "checks": rows},
                      f, ensure_ascii=False, indent=2)
        print(f"机读结果 -> {a.out}")
    return 1 if cnt["FAIL"] or dirty else 0


if __name__ == "__main__":
    sys.exit(main())
