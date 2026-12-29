#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CI 资产静态等价核验：把 deploy/ci/ci.yml 的每条 run 命令映射到本地实体。

不递归执行门禁自身、不依赖 torch/GPU。目的是让「CI 加了一步、本地核验
没跟上」立刻暴露，而不是静默忽略：
  - 每条 run 必须被一个 handler 认领（unclaimed 视为失败）
  - `make X` 必须在 Makefile 里有同名 target
  - `python scripts/x.py` / `python -m ...` 的脚本路径必须存在
  - core / package / full 三个 job 的依赖顺序与触发条件可判

    python3 scripts/check_ci_equiv.py             # 输出 docs/CI_EQUIV.json
    python3 scripts/check_ci_equiv.py --check     # 只校验，不写文件
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def build() -> dict:
    ci = yaml.safe_load((ROOT / "deploy/ci/ci.yml").read_text(encoding="utf-8"))
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([A-Za-z][\w-]*):", mk, re.M))
    jobs = {}
    for name, job in ci["jobs"].items():
        steps = job.get("steps", [])
        runs = [s["run"] for s in steps if isinstance(s, dict) and "run" in s]
        uses = [s["uses"] for s in steps if isinstance(s, dict) and "uses" in s]
        claims, unclaimed = [], []
        for cmd in runs:
            kind, ref = None, ""
            if cmd.strip().startswith("make "):
                t = cmd.strip().split()[1]
                kind, ref = "make", t
                assert t in targets, f"CI job {name}: Makefile 缺 target {t}"
            elif re.search(r"python[3]?\s+([\w./-]+\.py)", cmd):
                ref = re.search(r"python[3]?\s+([\w./-]+\.py)", cmd).group(1)
                kind = "script"
                assert (ROOT / ref).is_file(), f"CI job {name}: 缺脚本 {ref}"
            elif "pip install" in cmd:
                kind, ref = "deps", "pip"
            elif "python -m " in cmd or "python3 -m " in cmd:
                kind, ref = "module", cmd.strip().split("-m ", 1)[1].split()[0]
            elif "python -c" in cmd or "python3 -c" in cmd:
                kind, ref = "inline", cmd.strip()[:80]
            elif cmd.strip().startswith("#") or not cmd.strip():
                kind, ref = "comment", ""
            if kind is None:
                unclaimed.append(cmd.strip()[:120])
            else:
                claims.append(dict(kind=kind, ref=ref))
        assert not unclaimed, f"CI job {name} 有未认领 run 命令: {unclaimed}"
        jobs[name] = dict(run_steps=len(runs), uses=uses, claims=claims,
                          unclaimed=unclaimed, needs=job.get("needs"),
                          trigger_if=job.get("if"),
                          timeout_minutes=job.get("timeout-minutes"))
    assert set(jobs) >= {"core", "package", "full"}
    assert jobs["package"]["needs"] == "core"
    assert jobs["full"]["needs"] == "core"
    assert jobs["full"]["trigger_if"] == "github.event_name == 'workflow_dispatch'"
    assert any(c["ref"] == "state" for c in jobs["core"]["claims"])
    assert any(c["ref"] == "deliverables" for c in jobs["core"]["claims"])
    assert any(c["kind"] == "script" and "longctx_lm_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖两轴攻坚只读复跑"
    assert any(c["kind"] == "script" and "inner_lever_dual" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖内部杠杆双对偶"
    assert any(c["kind"] == "script" and "cold_store_attack" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖冷存攻坚只读复跑"
    assert any(c["kind"] == "script" and "native_breakthrough_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖原生突破只读复跑"
    assert any(c["kind"] == "script" and "rho_ladder_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖 ρ 阶梯只读复跑"
    assert any(c["kind"] == "script" and "wiring_probe" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖源码链核验"
    assert any(c["kind"] == "script" and "capacity_wiring_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖容量 A/B 只读复跑"
    assert any(c["kind"] == "script" and "cold_keyed_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖冷存旁路只读复跑"
    assert any(c["kind"] == "script" and "evict_keyed_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖表饱和攻坚只读复跑"
    assert any(c["kind"] == "script" and "soft_keyed_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖匹配连续化只读复跑"
    assert any(c["kind"] == "script" and "diff_keyed_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖可微槽内容只读复跑"
    assert any(c["kind"] == "script" and "total_fair_arbitration" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖总仲裁只读复跑"
    assert any(c["kind"] == "script" and "selective_addr_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖选择性寻址只读复跑"
    assert any(c["kind"] == "script" and "context_hash_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖局部上下文哈希只读复跑"
    assert any(c["kind"] == "script" and "context_write_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖写端注入只读复跑"
    assert any(c["kind"] == "script" and "context_write_interaction" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖符号反转归因只读复跑"
    assert any(c["kind"] == "script" and "provenance_guard" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖谱溯源守卫只读复跑"
    assert any(c["kind"] == "script" and "provenance_train_guard" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖训练侧补齐只读复跑"
    assert any(c["kind"] == "script" and "provenance_decision_grid" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖决策层网格只读复跑"
    ci_tx = (ROOT / "deploy/ci/ci.yml").read_text(encoding="utf-8")
    assert "provenance_decision_grid.py --check-fixed" in ci_tx, \
        "core 未覆盖固定基线只读复跑"
    assert "provenance_decision_grid.py --check-net" in ci_tx, \
        "core 未覆盖净增量只读复跑"
    assert "provenance_decision_grid.py --check-inter" in ci_tx, \
        "core 未覆盖交集只读复跑"
    assert "bpe_ladder_scale.py --check" in ci_tx, \
        "core 未覆盖 BPE 尺度阶梯只读复跑"
    assert "bpe_scale_extrap.py --check" in ci_tx, \
        "core 未覆盖大 V 外推只读复跑"
    assert "pole_spectrum_scale.py --check" in ci_tx, \
        "core 未覆盖极点谱扩展只读复跑"
    assert "iso_compute_anchor.py --check" in ci_tx, \
        "core 未覆盖等算力锚定只读复跑"
    assert "hash_route_scale.py --check" in ci_tx, \
        "core 未覆盖冻结 LSH 硬路由只读复跑"
    assert sum(1 for c in jobs["core"]["claims"]
               if c["ref"] == "scripts/provenance_decision_grid.py") >= 3
    assert any(c["kind"] == "script" and "keyed_lm_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖长程信号语料只读复跑"
    assert any(c["kind"] == "script" and "wiring_probe" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖源码接线静态核验"
    assert any(c["kind"] == "script" and "verify_deliverables" in c["ref"]
               for c in jobs["package"]["claims"])
    assert not any(c["kind"] == "inline" for c in jobs["package"]["claims"]), \
        "package job 仍有不可维护的 python -c 单行"
    assert any(c["kind"] == "script" and "tokenizer_free_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖无 tokenizer 消融 quick"
    assert any(c["kind"] == "script" and "tokenizer_promotion_gate" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖转正判据只读复跑"
    assert any(c["kind"] == "script" and "lm_learnability_bench" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖学内容诊断"
    assert any(c["kind"] == "script" and "tokenizer_promotion_v2" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖转正判据 V2"
    assert any(c["kind"] == "script" and "sgc_injection_search" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖注入归一网格只读复跑"
    assert any(c["kind"] == "script" and "sgc_v6_search" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖零参数网格只读复跑"
    assert any(c["kind"] == "script" and "sgc_readout_search" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖读出侧网格只读复跑"
    assert any(c["kind"] == "script" and "full_arm_grid" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖完整三臂网格只读复跑"
    assert any(c["kind"] == "script" and "sgc_convergence_search" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖收敛轴网格只读复跑"
    assert any(c["kind"] == "script" and "fair_arbitration" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖公平仲裁只读复跑"
    assert any(c["kind"] == "script" and "fastpath_arbitration" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖并行实现轴只读复跑"
    assert any(c["kind"] == "script" and "fastpath_dual" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖双重对偶只读复跑"
    # 新增自证/诊断脚本必须被 core 只读复跑认领（防止「加了自证、CI 没跟上」）
    NEW_SELFCHECKS = ("claims_index_check", "fastpath_wiring_check",
                      "ci_entrypoint_check", "ltv_expressivity_probe",
                      "fresh_checkout_check", "complex_gradcheck", "vardelay_check", "damp2_lm_check", "wallclock_check", "fixedstep_check", "final_aligned_check", "strict_equal_check", "semantic_assoc_check", "turnaround_check", "complex_pole_check", "burst_stream_check", "stream_core_check", "concurrent_serving_check")
    for kw in NEW_SELFCHECKS:
        assert any(c["kind"] == "script" and kw in c["ref"]
                   for c in jobs["core"]["claims"]), f"core 未覆盖 {kw} 静态复跑"
    assert any(c["kind"] == "script" and "check_ci_equiv" in c["ref"]
               for c in jobs["core"]["claims"]), "core 未覆盖静态等价显式复跑"
    assert "bash scripts/install_ci.sh && python scripts/ci_entrypoint_check.py" \
        in ci_tx, "core 缺 CI 资产前置安装：干净 checkout 下 W2 会因安装产物缺失而 FAIL"
    inst = (ROOT / "scripts/install_ci.sh").read_text(encoding="utf-8")
    for kw in ("set -euo pipefail", "yaml.safe_load", "cmp -s", "workflow"):
        assert kw in inst, f"install_ci.sh 缺守卫: {kw}"
    return dict(generated_by="scripts/check_ci_equiv.py",
                created=time.strftime("%Y-%m-%d %H:%M:%S"),
                source="deploy/ci/ci.yml", make_targets=sorted(targets),
                jobs=jobs,
                all_run_commands_claimed=True,
                install_ci_guarded=True,
                note="静态等价核验：不递归执行门禁自身，不依赖 torch/GPU；"
                     "真机 full job 仍仅 workflow_dispatch 触发")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="docs/CI_EQUIV.json")
    a = ap.parse_args()
    d = build()
    if a.check:
        print("ci_equiv check PASS", {k: v["run_steps"] for k, v in d["jobs"].items()})
        return
    (ROOT / a.out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written", a.out)


if __name__ == "__main__":
    sys.exit(main())
