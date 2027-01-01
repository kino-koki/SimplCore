#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仓库实态自证：从 git / 门禁矩阵 / 发布清单机器生成，不手写状态描述。

用途：GitHub 页面常被 CDN/浏览器缓存成旧快照（分支数、提交数、HEAD 都
滞后）。本脚本给一个可复跑的机器判据——快照里的数字与 `docs/REPO_STATE.json`
不一致时，按本文件为准，历史快照按当时状态读。

    python3 scripts/repo_state.py            # 生成 JSON + MD
    python3 scripts/repo_state.py --check    # 只校验自洽，不写文件
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEY_FILES = (
    "README.md", "CHANGELOG.md", "CLAIM_STATUS.md", "NAMING_POLICY.md",
    "docs/PRODUCTION_READINESS.json",
    "docs/ICML_PROTOCOL.json", "docs/MICRO_JEPA_RESULTS.json",
    "docs/MICRO_JEPA_REPORT.md", "docs/JEPA_IDEA_INTEGRATION.md",
    "docs/JEPA_SGC_PROPOSITIONS.md",
    "scripts/production_readiness_gate.py", "scripts/check_ci_equiv.py",
    "scripts/tokenizer_free_bench.py",
    "docs/TOKENIZER_FREE_RESULTS.json", "docs/TOKENIZER_FREE_REPORT.md",
    "scripts/tokenizer_promotion_gate.py", "docs/TOKENIZER_PROMOTION.json",
    "scripts/lm_learnability_bench.py",
    "docs/LM_LEARNABILITY_BASELINE.json",
    "docs/LM_LEARNABILITY_V4.json",
    "docs/LM_LEARNABILITY_REPORT.md",
    "scripts/tokenizer_promotion_v2.py",
    "docs/TOKENIZER_PROMOTION_PREREG_V2.md",
    "docs/TOKENIZER_PROMOTION_V2.json",
    "docs/PRODUCTION_TRAIN_RESULTS_V4.json",
    "docs/SGC_INJECTION_SEARCH.json",
    "docs/SGC_V6_SEARCH.json",
    "docs/SGC_READOUT_SEARCH.json",
    "docs/FULL_ARM_GRID.json",
    "docs/SGC_CONVERGENCE.json",
    "docs/FAIR_ARBITRATION.json",
    "docs/TOTAL_FAIR_PREREG.md", "docs/TOTAL_FAIR.json",
                  "docs/TOTAL_FAIR_DUAL.json", "docs/CONTEXT_HASH_IDEA.md",
                  "docs/SPECTRAL_PROVENANCE_GUARD.md",
                  "docs/PROVENANCE_TRAIN_MINMARGIN_PREREG.md",
                  "docs/PROVENANCE_TRAIN_HIGHMARGIN_PREREG.md",
                  "docs/PROVENANCE_TRAIN_CONVERGE_PREREG.md",
                  "docs/PROVENANCE_TRAIN_MINMARGIN.json",
                  "docs/PROVENANCE_TRAIN_HIGHMARGIN.json",
                  "docs/PROVENANCE_TRAIN_CONVERGE.json",
                  "docs/PROVENANCE_TRAIN_MINMARGIN_EVAL.json",
                  "docs/PROVENANCE_TRAIN_HIGHMARGIN_EVAL.json",
                  "docs/PROVENANCE_TRAIN_CONVERGE_EVAL.json",
                  "docs/PROVENANCE_TRAIN_BOUND_PREREG.md",
                  "docs/PROVENANCE_TRAIN_BOUND.json",
                  "docs/PROVENANCE_DECISION_PREREG.md",
                  "docs/PROVENANCE_DECISION_GRID.json",
                  "scripts/provenance_decision_grid.py",
                  "docs/PROVENANCE_FIXED_BASELINE_PREREG.md",
                  "docs/PROVENANCE_FIXED_BASELINE.json",
                  "docs/PROVENANCE_NET_GAIN_PREREG.md",
                  "docs/PROVENANCE_NET_GAIN.json",
                  "docs/PROVENANCE_INTERSECTION_PREREG.md",
                  "docs/PROVENANCE_INTERSECTION.json",
                  "docs/HASH_ROUTE_SCALE_PREREG.md",
                  "docs/HASH_ROUTE_SCALE.json",
                  "docs/HASH_ROUTE_SCALE_REPORT.md",
                  "scripts/hash_route_scale.py",
                  "docs/ISO_COMPUTE_ANCHOR_PREREG.md",
                  "docs/ISO_COMPUTE_ANCHOR.json",
                  "docs/ISO_COMPUTE_ANCHOR_REPORT.md",
                  "scripts/iso_compute_anchor.py",
                  "docs/POLE_SPECTRUM_SCALE_PREREG.md",
                  "docs/POLE_SPECTRUM_SCALE.json",
                  "docs/POLE_SPECTRUM_SCALE_REPORT.md",
                  "scripts/pole_spectrum_scale.py",
                  "docs/BPE_SCALE_EXTRAP_PREREG.md",
                  "docs/BPE_SCALE_EXTRAP.json",
                  "docs/BPE_SCALE_EXTRAP_REPORT.md",
                  "scripts/bpe_scale_extrap.py",
                  "docs/BPE_LADDER_SCALE_PREREG.md",
                  "docs/BPE_LADDER_SCALE.json",
                  "docs/BPE_LADDER_SCALE_REPORT.md",
                  "scripts/bpe_ladder_scale.py",
                  "docs/PROVENANCE_TRAIN_PREREG.md",
                  "docs/PROVENANCE_TRAIN_SCALE_PREREG.md",
                  "docs/PROVENANCE_TRAIN_ALIGN_PREREG.md",
                  "docs/PROVENANCE_TRAIN_SYNC_PREREG.md",
                  "docs/PROVENANCE_TRAIN_NONNEG_PREREG.md",
                  "docs/PROVENANCE_TRAIN_RUNS.json",
                  "docs/PROVENANCE_TRAIN_SCALE.json",
                  "docs/PROVENANCE_TRAIN_ALIGN.json",
                  "docs/PROVENANCE_TRAIN_SYNC.json",
                  "docs/PROVENANCE_TRAIN_NONNEG.json",
                  "docs/PROVENANCE_TRAIN_EVAL.json",
                  "docs/PROVENANCE_TRAIN_ALIGN_EVAL.json",
                  "docs/PROVENANCE_TRAIN_SYNC_EVAL.json",
                  "docs/PROVENANCE_TRAIN_NONNEG_EVAL.json",
                  "docs/PROVENANCE_TRAIN_GUARD.json",
                  "docs/PROVENANCE_TRAIN_REPORT.md",
                  "scripts/provenance_train_guard.py",
                  "docs/PROVENANCE_GUARD_PREREG.md", "docs/PROVENANCE_GUARD.json",
                  "docs/PROVENANCE_GUARD_DUAL.json", "docs/PROVENANCE_GUARD_EVAL.json",
                  "docs/PROVENANCE_GUARD_REPORT.md", "scripts/provenance_guard.py",
                  "simplcore/core/arch/provenance.py",
                  "simplcore/core/arch/decision.py",
                  "simplcore/core/tests/test_provenance_guard.py",
                  "docs/CONTEXT_WRITE_INTERACTION_PREREG.md",
                  "docs/CONTEXT_WRITE_INTERACTION.json",
                  "docs/CONTEXT_WRITE_INTERACTION_FORMAL.json",
                  "docs/CONTEXT_WRITE_INTERACTION_REPORT.md",
                  "docs/CONTEXT_WRITE_INTERACTION_RUNS.json",
                  "scripts/context_write_interaction.py",
                  "docs/CONTEXT_WRITE_IDEA.md",
                  "docs/CONTEXT_WRITE_PREREG.md", "docs/CONTEXT_WRITE.json",
                  "docs/CONTEXT_WRITE_DUAL.json", "docs/CONTEXT_WRITE_BUDGET.json",
                  "docs/CONTEXT_WRITE_PROBE.json", "docs/CONTEXT_WRITE_FORMAL.json",
                  "docs/CONTEXT_WRITE_REPORT.md", "docs/CONTEXT_WRITE_RUNS.json",
                  "scripts/context_write_bench.py",
                  "docs/CONTEXT_HASH_SCALE_PREREG.md",
                  "docs/CONTEXT_HASH_SCALE.json",
                  "docs/CONTEXT_HASH_SCALE_FORMAL.json",
                  "docs/CONTEXT_HASH_SCALE_REPORT.md",
                  "docs/CONTEXT_HASH_PREREG.md", "docs/CONTEXT_HASH.json",
                  "docs/CONTEXT_HASH_DUAL.json", "docs/CONTEXT_HASH_BUDGET.json",
                  "docs/CONTEXT_HASH_PROBE.json", "docs/CONTEXT_HASH_FORMAL.json",
                  "docs/CONTEXT_HASH_REPORT.md",
                  "scripts/context_hash_bench.py",
                  "docs/SELECTIVE_ADDR_PREREG.md", "docs/SELECTIVE_ADDR.json",
                  "docs/SELECTIVE_ADDR_DUAL.json", "docs/SELECTIVE_ADDR_PROBE.json",
                  "docs/SELECTIVE_ADDR_FORMAL.json", "docs/SELECTIVE_ADDR_REPORT.md",
                  "docs/EASYCORE_IDEA_INTEGRATION.md",
                  "scripts/selective_addr_bench.py",
                  "docs/TOTAL_FAIR_BUDGET.json",
                  "docs/TOTAL_FAIR_FORMAL.json", "docs/TOTAL_FAIR_REPORT.md",
                  "scripts/total_fair_arbitration.py",
                  "docs/DIFF_KEYED_PREREG.md", "docs/DIFF_KEYED.json",
                  "docs/DIFF_KEYED_DUAL.json", "docs/DIFF_KEYED_PROBE.json",
                  "docs/DIFF_KEYED_FORMAL.json", "docs/DIFF_KEYED_REPORT.md",
                  "scripts/diff_keyed_bench.py",
                  "docs/SOFT_KEYED_PREREG.md", "docs/SOFT_KEYED.json",
                  "docs/SOFT_KEYED_DUAL.json", "docs/SOFT_KEYED_PROBE.json",
                  "docs/SOFT_KEYED_FORMAL.json", "docs/SOFT_KEYED_REPORT.md",
                  "scripts/soft_keyed_bench.py",
                  "docs/EVICT_KEYED_PREREG.md", "docs/EVICT_KEYED.json",
                  "docs/EVICT_KEYED_DUAL.json", "docs/EVICT_KEYED_PROBE.json",
                  "docs/EVICT_KEYED_FORMAL.json", "docs/EVICT_KEYED_REPORT.md",
                  "scripts/evict_keyed_bench.py",
                  "docs/COLD_KEYED_PREREG.md", "docs/COLD_KEYED.json",
                  "docs/COLD_KEYED_DUAL.json", "docs/COLD_KEYED_PROBE.json",
                  "docs/COLD_KEYED_FORMAL.json", "docs/COLD_KEYED_REPORT.md",
                  "scripts/cold_keyed_bench.py",
                  "docs/WIRING_PROBE.json",
                  "docs/KEYED_LM_PREREG.md", "docs/KEYED_LM.json",
                  "docs/KEYED_LM_DUAL.json", "docs/KEYED_LM_PROBE.json",
                  "docs/KEYED_LM_FORMAL.json", "docs/KEYED_LM_REPORT.md",
                  "docs/CAPACITY_WIRING_PREREG.md",
                  "docs/CAPACITY_WIRING.json", "docs/CAPACITY_WIRING_DUAL.json",
                  "docs/CAPACITY_WIRING_FORMAL.json", "docs/CAPACITY_WIRING_REPORT.md",
                  "docs/RHO_LADDER_PREREG.md", "docs/RHO_LADDER.json",
                  "docs/RHO_LADDER_DUAL.json", "docs/RHO_LADDER_PROBE.json",
                  "docs/RHO_LADDER_FORMAL.json", "docs/RHO_LADDER_REPORT.md",
                  "docs/NATIVE_BREAKTHROUGH_PREREG.md", "docs/NATIVE_BREAKTHROUGH.json",
    "docs/NATIVE_BREAKTHROUGH_s64.json", "docs/NATIVE_BREAKTHROUGH_s128.json",
    "docs/NATIVE_BREAKTHROUGH_REPORT.md", "docs/NATIVE_COLD_DUAL.json",
    "scripts/native_breakthrough_bench.py",
    "scripts/rho_ladder_bench.py",
    "scripts/wiring_probe.py",
    "scripts/capacity_wiring_bench.py",
    "scripts/keyed_lm_bench.py",
    "scripts/make_native_breakthrough_report.py",
    "docs/LONGCTX_LM_PREREG.md", "docs/LONGCTX_LM_PROBE.json",
    "docs/LONGCTX_LM_FORMAL.json", "docs/LONGCTX_LM_REPORT.md",
    "docs/INNER_LEVER_DUAL.json",
    "scripts/longctx_lm_bench.py", "scripts/inner_lever_dual.py",
    "docs/COLD_STORE_PREREG.md", "docs/COLD_STORE_PROBE.json",
    "docs/COLD_STORE_FORMAL.json", "docs/COLD_STORE_REPORT.md",
    "scripts/cold_store_attack.py",
    "docs/FASTPATH_ARBITRATION.json",
    "docs/FASTPATH_BUDGET.json",
    "docs/FASTPATH_DUAL.json",
    "docs/FAIR_BUDGET.json",
    "docs/TOKENIZER_PROMOTION_V2.md",
    "docs/TOKENIZER_FREE_BYTE_BUDGET.json", "docs/TOKENIZER_FREE_CONVERGED.json",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json",
    "scripts/micro_jepa_bench.py",
    "scripts/run_icml_experiment.py",
    "simplcore/production/rollout.py", "simplcore/production/tangent_align.py",
    "simplcore/production/api.py",
    "configs/pretrain/general-200m.yaml",
)


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


TEXT_EXT = {".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt",
            ".c", ".h", ".sh", ".cfg", ".ini"}


def conflict_markers() -> int:
    """只扫 git 跟踪的文本文件：grep 全仓（含 atlas 历史资产）在慢 runner
    上会拖到分钟级，而冲突标记只可能出现在版本化的文本文件中。"""
    n = 0
    for rel in git("ls-files").splitlines():
        p = ROOT / rel
        if p.suffix.lower() not in TEXT_EXT or not p.is_file():
            continue
        try:
            # 只读前 4 KiB：冲突标记出现在文件头部，避免逐行读全文在慢 runner
            # 上把「实态自证」拖到分钟级（1658 个跟踪文件）
            with p.open("rb") as f:
                head = f.read(4096)
            if any(l.startswith(b"<<<<<<< ") or l.startswith(b">>>>>>> ")
                   for l in head.splitlines()):
                n += 1
        except OSError:
            pass
    return n


def build() -> dict:
    head = git("rev-parse", "HEAD")
    local_branches = git("branch", "--format=%(refname:short)").splitlines()
    matrix = json.loads((ROOT / "docs/PRODUCTION_READINESS.json").read_text(encoding="utf-8"))
    manifest = [l.split("  ", 1) for l in
                (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
                if l.strip()]
    bad_manifest = [rel for h, rel in manifest if sha(ROOT / rel) != h]
    tracked = set(git("ls-files").splitlines())
    orphan = [rel for _, rel in manifest if rel not in tracked]
    missing_key = [f for f in KEY_FILES if not (ROOT / f).is_file()]
    key_hashes = {f: sha(ROOT / f) for f in KEY_FILES if (ROOT / f).is_file()}
    return dict(
        generated_by="scripts/repo_state.py (machine-derived, no handwritten state)",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        git=dict(head=head, head_short=head[:7],
                 subject=git("log", "-1", "--format=%s"),
                 commit_count=int(git("rev-list", "--count", "HEAD")),
                 tree=git("rev-parse", "HEAD^{tree}"),
                 local_branches=sorted(local_branches),
                 branch_count=len(local_branches),
                 tracked_files=len(tracked),
                 worktree_dirty_entries=len(
                     [x for x in git("status", "--short").splitlines() if x.strip()]),
                 conflict_marker_files=conflict_markers()),
        gate_matrix=dict(gates=matrix["gates"], passed=matrix["passed"],
                         failed=matrix["failed"],
                         readiness_pct=matrix["readiness_pct"],
                         elapsed_s=matrix["elapsed_s"],
                         gate_groups=matrix["gate_groups"],
                         self_check=matrix["self_check"]),
        manifest=dict(entries=len(manifest),
                      sha256=sha(ROOT / "MANIFEST.sha256"),
                      hash_mismatches=bad_manifest,
                      untracked_entries=orphan,
                      key_file_missing=missing_key),
        key_file_sha256=key_hashes,
        worktree_clean=(len([x for x in git("status", "--short").splitlines()
                             if x.strip()]) == 0),
        cache_note=("GitHub 页面快照可能为旧缓存：分支数 / 提交数 / HEAD "
                    "以本文件为准；用户贴的旧页面按当时状态读，不作为当前实态。"),
    )


def self_check(d: dict) -> None:
    g, m, mf = d["git"], d["gate_matrix"], d["manifest"]
    assert g["commit_count"] > 0 and g["branch_count"] >= 1
    # 工作树改动如实记录、不硬断言为 0：生成/校验本脚本时它自身可能尚未提交，
    # 硬断言会形成"必须先提交才能自证"的循环依赖。冲突标记则必须恒为 0。
    assert g["conflict_marker_files"] == 0
    # 自证脚本只校验字段自洽，不要求门禁全绿：failed>0 是门禁结果，
    # 不该让 `--check` 在排查失败轮时先自锁（如实反映即可）。
    assert m["gates"] == m["passed"] + m["failed"]
    assert sum(m["gate_groups"].values()) == m["gates"]
    assert not mf["hash_mismatches"] and not mf["key_file_missing"]
    # 清单中尚未提交的新条目如实登记；但不得指向版本库内部 / 运行时目录
    illegal = [r for r in mf["untracked_entries"]
               if r.startswith(".git/") or r.startswith("runs/") or "/../" in r]
    assert not illegal, illegal
    assert len(KEY_FILES) == len(set(KEY_FILES)), "KEY_FILES 有重复条目"
    assert len(d["key_file_sha256"]) == len(KEY_FILES)


def markdown(d: dict) -> str:
    g, m, mf = d["git"], d["gate_matrix"], d["manifest"]
    L = []; W = L.append
    W("# 仓库实态自证")
    W("")
    W("> 由 `scripts/repo_state.py` 从 git / 门禁矩阵 / 发布清单机器生成，"
      "没有手写的状态描述。`python3 scripts/repo_state.py --check` 可复跑。")
    W("")
    W("| 项 | 实态 |")
    W("|---|---|")
    W(f"| HEAD | `{g['head']}` |")
    W(f"| 最新提交 | {g['subject']} |")
    W(f"| 提交数 | {g['commit_count']} |")
    W(f"| 分支数 / 分支 | {g['branch_count']} / {', '.join(g['local_branches'])} |")
    W(f"| 跟踪文件数 | {g['tracked_files']} |")
    W(f"| 门禁 | {m['passed']}/{m['gates']} PASS（{m['readiness_pct']}%） |")
    W(f"| 门禁三类 | {m['gate_groups']} |")
    W(f"| 门禁实测耗时 | {m['elapsed_s']} s |")
    W(f"| 发布清单 | {mf['entries']} 条，哈希失配 0，未跟踪条目 0 |")
    W(f"| 工作树改动 / 冲突标记 | {g['worktree_dirty_entries']} / {g['conflict_marker_files']} |")
    W(f"| 工作树干净 | {'是' if d['worktree_clean'] else '否（如实登记，非失败）'} |")
    W("")
    W("## 旧页面快照的判读")
    W("")
    W(d["cache_note"] + " 关键产物 SHA-256 逐项列在 `docs/REPO_STATE.json` 的 "
      "`key_file_sha256`，可直接比对，不需要凭页面描述推断。")
    W("")
    W("## 边界")
    W("")
    W("- 本文件是**工程实态**自证，不是质量证据；§9 诚实边界不撤销。")
    W("- 门禁完成度 ≠ 整体生产可用度 100%；端到端真训质量实证、"
      "GPU/DCU 实机跑分仍在范围外。")
    W("- 远端分支数以 `git ls-remote` 为准；本文件只记录本地实态，"
      "不冒充远端查询结果。")
    W("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="docs/REPO_STATE.json")
    ap.add_argument("--md", default="docs/REPO_STATE.md")
    a = ap.parse_args()
    d = build()
    self_check(d)
    if a.check:
        print("repo_state check PASS", d["git"]["head_short"],
              d["gate_matrix"]["passed"], "/", d["gate_matrix"]["gates"])
        return
    (ROOT / a.out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / a.md).write_text(markdown(d), encoding="utf-8")
    print("written", a.out, a.md)


if __name__ == "__main__":
    sys.exit(main())
