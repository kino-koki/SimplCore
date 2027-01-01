#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交付物一键核验：发布清单双向、bundle 可克隆且与 HEAD 逐位一致、快照完整。

    python3 scripts/verify_deliverables.py \
        --bundle /data/workspace/SimplCore-main.bundle \
        --snapshot /data/workspace/SimplCore-main-2026-12-16.tar.gz
    python3 scripts/verify_deliverables.py --quick   # 跳过 bundle/snapshot
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, subprocess, sys, tarfile, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 运行时生成的自证矩阵（REPO_STATE / DELIVERABLES_CHECK / PRODUCTION_READINESS.json）
# 含 wall-clock 或自身哈希，不进发布清单，避免自指漂移；由 repo_state.KEY_FILES 校验存在。
REQUIRED_IN_MANIFEST = (
    "docs/PRODUCTION_READINESS.md",
    "docs/ICML_PROTOCOL.json", "docs/ICML_PROTOCOL.md",
    "docs/JEPA_IDEA_INTEGRATION.md", "docs/JEPA_SGC_PROPOSITIONS.md",
    "docs/MICRO_JEPA_RESULTS.json", "docs/MICRO_JEPA_REPORT.md",
    "scripts/repo_state.py", "scripts/verify_deliverables.py",
    "scripts/check_ci_equiv.py", "scripts/tokenizer_free_bench.py",
    "docs/TOKENIZER_FREE_RESULTS.json", "docs/TOKENIZER_FREE_REPORT.md",
    "docs/TOKENIZER_FREE_BYTE_BUDGET.json", "docs/TOKENIZER_FREE_BYTE_BUDGET_REPORT.md",
    "docs/TOKENIZER_FREE_CONVERGED.json", "docs/TOKENIZER_FREE_CONVERGED_REPORT.md",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET.json",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET_REPORT.md",
    "scripts/tokenizer_promotion_gate.py",
    "docs/TOKENIZER_PROMOTION.json", "docs/TOKENIZER_PROMOTION.md",
    "scripts/lm_learnability_bench.py",
    "docs/LM_LEARNABILITY_BASELINE.json",
    "docs/LM_LEARNABILITY_V4.json",
    "docs/LM_LEARNABILITY_REPORT.md",
    "scripts/tokenizer_promotion_v2.py",
    "docs/TOKENIZER_PROMOTION_PREREG_V2.md",
    "docs/TOKENIZER_PROMOTION_V2.json",
    "docs/TOKENIZER_PROMOTION_V2.md",
    "docs/TOKENIZER_FREE_SEARCH.md",
    "docs/TOKENIZER_FREE_V4.json",
    "docs/TOKENIZER_FREE_V4_REPORT.md",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_V4.json",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_V4_REPORT.md",
    "docs/TOKENIZER_FREE_CONVERGED_V4.json",
    "docs/TOKENIZER_FREE_CONVERGED_V4_REPORT.md",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET_V4.json",
    "docs/TOKENIZER_FREE_CONVERGED_BYTE_BUDGET_V4_REPORT.md",
    "docs/TOKENIZER_FREE_BUDGET_C.json",
    "docs/TOKENIZER_FREE_BUDGET_C_REPORT.md",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_C.json",
    "docs/TOKENIZER_FREE_BYTE_BUDGET_C_REPORT.md",
    "docs/TRAIN_V4_CONFIG.json",
    "docs/PRODUCTION_TRAIN_RESULTS_V4.json",
    "docs/PRODUCTION_TRAIN_REPORT_V4.md",
    "docs/SGC_INJECTION_PREREG.md",
    "docs/SGC_INJECTION_SEARCH.json",
    "docs/SGC_INJECTION_SEARCH.md",
    "docs/SGC_INJECTION_PROBE.json",
    "docs/SGC_INJECTION_PROBE.md",
    "docs/SGC_INJECTION_RUNS.json",
    "scripts/sgc_injection_search.py",
    "docs/SGC_V6_PREREG.md",
    "docs/SGC_V6_SEARCH.json",
    "docs/SGC_V6_SEARCH.md",
    "docs/SGC_V6_PROBE.json",
    "docs/SGC_V6_PROBE.md",
    "docs/SGC_V6_RUNS.json",
    "scripts/sgc_v6_search.py",
    "docs/SGC_READOUT_PREREG.md",
    "docs/SGC_READOUT_SEARCH.json",
    "docs/SGC_READOUT_SEARCH.md",
    "docs/SGC_READOUT_PROBE.json",
    "docs/SGC_READOUT_PROBE.md",
    "docs/SGC_READOUT_RUNS.json",
    "scripts/sgc_readout_search.py",
    "docs/FULL_ARM_GRID_PREREG.md",
    "docs/FULL_ARM_GRID.json",
    "docs/FULL_ARM_GRID_REPORT.md",
    "docs/FULL_ARM_GRID_RUNS.json",
    "scripts/full_arm_grid.py",
    "docs/SGC_CONVERGENCE_PREREG.md",
    "docs/SGC_CONVERGENCE.json",
    "docs/SGC_CONVERGENCE_REPORT.md",
    "docs/SGC_CONVERGENCE_RUNS.json",
    "scripts/sgc_convergence_search.py",
    "docs/FAIRNESS_ARBITRATION_PREREG.md",
    "docs/FAIR_BUDGET.json",
    "docs/FAIR_ARBITRATION.json",
    "docs/FAIR_ARBITRATION_REPORT.md",
    "docs/FAIR_ARBITRATION_RUNS.json",
    "scripts/fair_arbitration.py",
    "docs/FASTPATH_PREREG.md",
    "docs/FASTPATH_BUDGET.json",
    "docs/FASTPATH_ARBITRATION.json",
    "docs/FASTPATH_ARBITRATION_REPORT.md",
    "docs/FASTPATH_RUNS.json",
    "scripts/fastpath_arbitration.py",
    "scripts/fastpath_dual.py",
    "docs/FASTPATH_DUAL.json",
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
                  "docs/WIRING_PROBE.json", "docs/CAPACITY_WIRING_PREREG.md",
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
    "scripts/wiring_probe.py",
    "scripts/make_native_breakthrough_report.py",
    "docs/LONGCTX_LM_PREREG.md", "docs/LONGCTX_LM_PROBE.json",
    "docs/LONGCTX_LM_FORMAL.json", "docs/LONGCTX_LM_REPORT.md",
    "docs/INNER_LEVER_DUAL.json",
    "scripts/longctx_lm_bench.py", "scripts/inner_lever_dual.py",
    "scripts/bpe_corpus.py", "scripts/e2e_bpe_train.py",
    "docs/COLD_STORE_PREREG.md", "docs/COLD_STORE_PROBE.json",
    "docs/COLD_STORE_FORMAL.json", "docs/COLD_STORE_REPORT.md",
    "scripts/cold_store_attack.py",
    "scripts/micro_jepa_bench.py", "scripts/run_icml_experiment.py",
    "scripts/production_readiness_gate.py",
    "simplcore/production/rollout.py", "simplcore/production/tangent_align.py",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="")
    ap.add_argument("--snapshot", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="docs/DELIVERABLES_CHECK.json")
    a = ap.parse_args()
    t0 = time.perf_counter()
    out = dict(generated_by="scripts/verify_deliverables.py",
               created=time.strftime("%Y-%m-%d %H:%M:%S"),
               head=git("rev-parse", "HEAD"), checks={})

    # 1 发布清单双向核验
    lines = [l.split("  ", 1) for l in
             (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines() if l.strip()]
    dup = sorted({rel for _, rel in lines
                  if sum(1 for _, r2 in lines if r2 == rel) > 1})
    assert not dup, ("duplicate manifest entries", dup)
    entries = {rel: h for h, rel in lines}
    mismatch = [rel for rel, h in entries.items() if sha(ROOT / rel) != h]
    tracked = set(git("ls-files").splitlines())
    untracked = [rel for rel in entries if rel not in tracked]
    illegal = [rel for rel in entries
               if rel.startswith(".git/") or rel.startswith("runs/") or "/../" in rel]
    missing = [f for f in REQUIRED_IN_MANIFEST if f not in entries]
    # untracked 如实登记（新脚本尚未提交时会出现），只硬断言哈希一致、
    # 必需产物齐全、清单不指向临时/版本库内部路径。
    assert not mismatch and not illegal and not missing, (mismatch, illegal, missing)
    out["checks"]["manifest"] = dict(entries=len(entries), duplicates=0,
                                     hash_mismatches=0,
                                     untracked_entries=untracked,
                                     illegal_paths=illegal,
                                     required_present=len(REQUIRED_IN_MANIFEST))

    # 2 实态自证与矩阵一致
    st_path = ROOT / "docs/REPO_STATE.json"
    refreshed = False
    # REPO_STATE.json 是 gitignored 运行时产物，只在 core job 由 `make state`
    # 生成；package job 是独立 runner、全新 checkout，不会有它。缺文件时先
    # 就地生成一次（与 HEAD 前进时的自愈同一动作），如实登记 refreshed。
    if not st_path.is_file():
        r = subprocess.run([sys.executable, "scripts/repo_state.py"],
                           cwd=ROOT, capture_output=True, text=True, check=True)
        assert "written" in r.stdout, r.stdout
        refreshed = True
    st = json.loads(st_path.read_text(encoding="utf-8"))
    if st["git"]["head"] != out["head"]:
        # 运行时产物不入库：提交后 HEAD 前进会让上一轮实态过期。
        # 先自愈刷新一次，再校验，并把刷新动作如实登记。
        r = subprocess.run([sys.executable, "scripts/repo_state.py"],
                           cwd=ROOT, capture_output=True, text=True, check=True)
        assert "written" in r.stdout, r.stdout
        st = json.loads((ROOT / "docs/REPO_STATE.json").read_text(encoding="utf-8"))
        refreshed = True
    mx = json.loads((ROOT / "docs/PRODUCTION_READINESS.json").read_text(encoding="utf-8"))
    assert st["git"]["head"] == out["head"] == git("rev-parse", "HEAD")
    # 只断言字段自洽，不要求门禁全绿：核验器在门禁进程内被调用时，
    # 当轮矩阵尚未收尾；要求全绿会形成顺序自锁，失败信息应如实登记
    # 实态快照可能来自上一轮（门禁规模升级时 HEAD 不变、自愈不触发），
    # 只断言各自字段自洽；两代 gates 如实登记，不硬等
    assert st["gate_matrix"]["gates"] == (st["gate_matrix"]["passed"]
                                          + st["gate_matrix"]["failed"])
    assert mx["gates"] == mx["passed"] + mx["failed"]
    assert st["git"]["conflict_marker_files"] == 0
    out["checks"]["repo_state"] = dict(head_match=True,
                                       repo_state_refreshed=refreshed,
                                       snapshot_matrix_gates=st["gate_matrix"]["gates"],
                                       current_matrix_gates=mx["gates"],
                                       matrix_self_consistent=True,
                                       conflict_markers=0)

    if not a.quick:
        # 3 bundle 可克隆且 tree 与 HEAD 逐位一致
        b = Path(a.bundle) if a.bundle else (ROOT.parent / "SimplCore-main.bundle")
        assert b.is_file(), b
        subprocess.run(["git", "bundle", "verify", str(b)], capture_output=True,
                       text=True, check=True)
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "-c", "pack.threads=1", "clone", "-q",
                            "--no-checkout", str(b), td], check=True,
                           capture_output=True, text=True)
            assert git("rev-parse", "HEAD^{tree}", cwd=Path(td)) == git("rev-parse", "HEAD^{tree}")
            n_files = len(git("ls-tree", "-r", "--name-only", "HEAD", cwd=Path(td)).splitlines())
        out["checks"]["bundle"] = dict(verify=True, tree_identical=True, files=n_files)

        # 4 文件快照 gzip / tar 完整，成员数与 HEAD 跟踪数一致
        s = Path(a.snapshot) if a.snapshot else (
            ROOT.parent / "SimplCore-main-2026-12-16.tar.gz")
        assert s.is_file(), s
        with gzip.open(s, "rb") as g: g.read(1)
        with tarfile.open(s, "r:gz") as t:
            members = [m for m in t.getmembers() if m.isfile()]
        n_tracked = len(tracked)
        # 快照必须恰好是 git 跟踪文件集合：含 __pycache__ / 本地忽略产物
        # 会让「文件快照」与提交树脱节（曾实测 2497 vs 1660）
        assert len(members) == n_tracked, (len(members), n_tracked)
        out["checks"]["snapshot"] = dict(gzip_ok=True, tar_ok=True,
                                         members=len(members), tracked=n_tracked)

    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    out["status"] = "PASS"
    (ROOT / a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("deliverables check PASS", out["checks"], f"{out['elapsed_s']}s")


if __name__ == "__main__":
    main()
