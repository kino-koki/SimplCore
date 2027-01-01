#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标准 CI 入口就绪状态与 scope 拦截实证的静态自证（纯 stdlib + yaml）。

    python3 scripts/ci_entrypoint_check.py

判据（产物前固定，共 8 项）：
  W1  deploy/ci/ci.yml 是合法 YAML 且含 core/package/full 三 job
  W2  .github/workflows/ci.yml 本地安装产物与源资产逐位一致（sha256）
  W3  .gitignore 明确忽略该路径（本地安装产物不入库的仓库设计）
  W4  check_ci_equiv.build() 通过：80/4/4 条 run 命令全部被认领
  W5  pytest.ini 与 simplcore/core/tests 存在（标准测试入口已具备）
  W6  证据文件保留历史基线 scopes=repo，且 activation 记录 repo+workflow
  W7  六组历史对照实验齐备自洽；push_attempt.verdict 按启用后代次为 ENABLED
  W8  口径一致性：本地 git 索引含该路径（c20 的 ci_enabled_remote 与远端实态一致）
"""
from __future__ import annotations
import hashlib, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/CI_ENTRYPOINT_CHECK.json"
sys.path.insert(0, str(ROOT / "scripts"))
import yaml
import check_ci_equiv

EVID = ROOT / "docs/CI_WORKFLOW_SCOPE_EVIDENCE.json"
SRC = ROOT / "deploy/ci/ci.yml"
DST = ROOT / ".github/workflows/ci.yml"
PATH = ".github/workflows/ci.yml"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    g, detail = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}

    # W1 源资产 YAML
    ci = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    jobs = set(ci.get("jobs", {}))
    g["W1"] = isinstance(ci, dict) and {"core", "package", "full"} <= jobs
    detail["W1"] = dict(jobs=sorted(jobs), permissions=ci.get("permissions"),
                        on=ci.get("on") if "on" in ci else ci.get(True))

    # W2 逐位一致
    same = SRC.is_file() and DST.is_file() and SRC.read_bytes() == DST.read_bytes()
    g["W2"] = bool(same)
    detail["W2"] = dict(source_sha=sha(SRC) if SRC.is_file() else None,
                        installed_sha=sha(DST) if DST.is_file() else None)

    # W3 gitignore 规则
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    hit = [l for l in gi if l.strip() == PATH]
    g["W3"] = bool(hit)
    detail["W3"] = dict(rule=hit[0] if hit else None,
                        line=gi.index(hit[0]) + 1 if hit else None)

    # W4 CI 静态等价
    try:
        eq = check_ci_equiv.build()
        steps = {k: v["run_steps"] for k, v in eq["jobs"].items()}
        g["W4"] = bool(eq["all_run_commands_claimed"] and eq["install_ci_guarded"]
                       and steps == {"core": 80, "package": 4, "full": 4})
        detail["W4"] = dict(run_steps=steps, all_claimed=eq["all_run_commands_claimed"])
    except Exception as e:
        g["W4"] = False; detail["W4"] = dict(error=str(e)[:200])

    # W5 标准测试入口
    pi = ROOT / "pytest.ini"
    tp = [ROOT / p for p in re.findall(r"^\s{4}([\w./-]+)",
                                     pi.read_text(encoding="utf-8"), re.M)]
    exist = [str(p.relative_to(ROOT)) for p in tp if p.is_dir()]
    g["W5"] = pi.is_file() and "simplcore/core/tests" in exist
    detail["W5"] = dict(testpaths_configured=[str(p.relative_to(ROOT)) for p in tp],
                        existing_dirs=exist)

    # W6 token scopes（历史基线 + 启用代次）
    sc = ev.get("token_scopes", [])
    act = ev.get("activation", {})
    g["W6"] = (sc == ["repo"] and "workflow" not in sc
               and act.get("token_scopes") == ["repo", "workflow"])
    detail["W6"] = dict(historical_scopes=sc, activation_scopes=act.get("token_scopes"))

    # W7 对照实验齐备且自洽
    ex = ev.get("control_experiments", [])
    by = {e["label"]: e for e in ex}
    ok = (len(ex) == 6 and by.get("A", {}).get("http") == 422
          and by.get("C", {}).get("http") == 201
          and by.get("D", {}).get("http") == 201
          and by.get("E", {}).get("http") == 404
          and by.get("F", {}).get("http") == 200
          and ev.get("push_attempt", {}).get("verdict") == "ENABLED"
          and act.get("workflow_path_http") == 201)
    g["W7"] = bool(ok)
    detail["W7"] = dict(experiments={k: v["http"] for k, v in by.items()},
                        push_verdict=ev.get("push_attempt", {}).get("verdict"),
                        activation_workflow_path_http=act.get("workflow_path_http"))

    # W8 口径一致性（启用后代次）
    tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-files"],
                                 capture_output=True, text=True).stdout.splitlines())
    in_index = PATH in tracked
    g["W8"] = in_index and act.get("remote_tree_has_path") is True
    detail["W8"] = dict(in_local_index=in_index,
                        remote_has_path=act.get("remote_tree_has_path"),
                        note="c20 的 ci_enabled_remote 读 git ls-files；启用后本地索引与远端 tree 均含该路径 ⇒ 实态一致。installed_local.in_local_git_index 是历史决定，按纪律不回填")

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/ci_entrypoint_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=detail,
             conclusion="CI 资产与标准测试入口就绪；历史 repo-only 基线下远端启用被 404 拦截（六组对照实验保留），"
                        "现已用带 workflow scope 的 token 在远端启用标准 CI，判据按启用后代次同步，"
                        "本地索引与远端 tree 实态一致。",
             boundaries=["纯静态自证：不训练、不测吞吐、不产生新质量宣称",
                         "不修改门禁判据、不改 EXPECTED_GATES、不改 .gitignore",
                         "§9 不撤销；门禁 100% ≠ 整体生产可用度 100%"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"CI_ENTRYPOINT_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, detail)


if __name__ == "__main__":
    main()
