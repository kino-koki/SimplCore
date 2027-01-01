#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""干净 checkout 第三方复现的静态自证（纯 stdlib，只读入库的证据与资产）。

    python3 scripts/fresh_checkout_check.py

判据（产物前固定，共 8 项）：
  F1  证据文件存在且记录源 commit / 归档 sha256 / 提取文件数
  F2  如实登记干净 checkout 下 ci_entrypoint_check 的 W2 断裂（installed_sha=None）
  F3  ci.yml 含前置安装命令串（修复项，可读入库存资产）
  F4  check_ci_equiv.py 含该命令串的覆盖断言
  F5  干净环境 224/224、deliverables untracked_entries=[] 均已登记
  F6  主工作区残缺索引（1005）与干净索引（1912）的对比已登记
  F7  修复后干净环境 8/8 PASS 与 ci_equiv 64/3/4 已登记
  F8  边界声明（§9 不撤销 / 不冲抵 / 非质量证据）齐备
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVID = ROOT / "docs/FRESH_CHECKOUT_EVIDENCE.json"
OUT = ROOT / "docs/FRESH_CHECKOUT_CHECK.json"
CMD = "bash scripts/install_ci.sh && python scripts/ci_entrypoint_check.py"


def main():
    g, detail = {}, {}
    ev = json.loads(EVID.read_text(encoding="utf-8")) if EVID.is_file() else {}

    src = ev.get("source", {})
    g["F1"] = (src.get("commit") == "0f4beaa3d5782073968a209f18be3ed8f40c2c26"
               and len(src.get("archive_sha256", "")) == 64
               and src.get("extracted_files") == 2053)
    detail["F1"] = dict(commit=src.get("commit"), archive_bytes=src.get("archive_bytes"),
                        extracted_files=src.get("extracted_files"))

    fs = ev.get("findings", [])
    p1 = next((x for x in fs if x.get("id") == "P1"), {})
    g["F2"] = (p1.get("severity") == "真实缺陷"
               and "installed_sha': None" in p1.get("evidence", "")
               and "W2=False" in p1.get("evidence", ""))
    detail["F2"] = dict(title=p1.get("title"), verdict_after_fix=p1.get("verdict_after_fix"))

    ci = (ROOT / "deploy/ci/ci.yml").read_text(encoding="utf-8")
    g["F3"] = CMD in ci
    detail["F3"] = dict(command=CMD, present=CMD in ci)

    ce = (ROOT / "scripts/check_ci_equiv.py").read_text(encoding="utf-8")
    g["F4"] = CMD in ce and "core 缺 CI 资产前置安装" in ce
    detail["F4"] = dict(assertion_present="core 缺 CI 资产前置安装" in ce)

    res = ev.get("clean_environment_results", {})
    g["F5"] = ("224/224 PASS" in res.get("production_readiness_gate", "")
               and "untracked_entries=[]" in res.get("deliverables", ""))
    detail["F5"] = dict(gate=res.get("production_readiness_gate"),
                        deliverables=res.get("deliverables")[:80])

    g["F6"] = (ev.get("clean_index", {}).get("tracked_files") == 1912
               and ev.get("main_workspace_index", {}).get("tracked_files") == 1005)
    detail["F6"] = dict(clean=ev.get("clean_index", {}).get("tracked_files"),
                        main=ev.get("main_workspace_index", {}).get("tracked_files"))

    g["F7"] = ("8/8 PASS" in res.get("ci_entrypoint_check_after_fix", "")
               and "'core': 64" in res.get("check_ci_equiv", ""))
    detail["F7"] = dict(after_fix=res.get("ci_entrypoint_check_after_fix"),
                        ci_equiv=res.get("check_ci_equiv"))

    bd = ev.get("boundaries", [])
    g["F8"] = all(any(k in b for b in bd) for k in
                  ("§9 不撤销", "不冲抵", "不是质量证据"))
    detail["F8"] = dict(boundaries=len(bd))

    verdict = "PASS" if all(g.values()) else "FAIL"
    d = dict(generated_by="scripts/fresh_checkout_check.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict=verdict, gates=g, detail=detail,
             note="只读入库证据与资产，不依赖 .github/workflows/ci.yml 安装产物、"
                  "不依赖本地 git 索引完整性 ⇒ 在干净 checkout 的 CI 环境同样可跑",
             boundaries=["静态自证：不训练、不测吞吐、不产生新质量宣称",
                         "不修改门禁判据、不改 EXPECTED_GATES、不改 .gitignore",
                         "§9 不撤销；门禁 100% ≠ 整体生产可用度 100%"])
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in g.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"FRESH_CHECKOUT_CHECK {verdict} -> {OUT}", flush=True)
    assert verdict == "PASS", (g, detail)


if __name__ == "__main__":
    main()
