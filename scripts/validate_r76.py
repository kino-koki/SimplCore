"""R76 acceptance suite (V42).

Runs the checker, verifies it with an independent subprocess, throws a
battery of contaminated reports at that verifier, checks static invariants
and docs, and writes docs/R76_VALIDATION.json.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CHECKER = ROOT / "scripts" / "r76_check.py"
VERIFIER = ROOT / "scripts" / "r76_verifier_entry.py"
REPORT = DOCS / "R76_CHECK.json"
OUT = DOCS / "R76_VALIDATION.json"
TMP = DOCS / "_r76_contaminated.json"
BASE_HEAD = "06bb842"       # R75 head

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({"r76": rep["r76"],
                               "relations": rep["relations"]})


def _run_verifier(p: Path) -> dict:
    r = subprocess.run([sys.executable, str(VERIFIER), str(p)],
                       capture_output=True, text=True, timeout=180)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"verdict": "REJECT", "reason": "verifier stdout unparsable"}


CORE_FILES = [
    "numpy_lm.py", "simplcore/core/arch/sgc.py",
    "simplcore/core/arch/purity.py", "simplcore/core/arch/gated_carry.py",
    "simplcore/core/arch/writable_address.py",
    "simplcore/core/arch/bounded_self_rewrite.py",
    "simplcore/core/arch/registry.py",
    "simplcore/core/model/config.py",
    "simplcore/core/model/model.py",
    "simplcore/core/arch/__init__.py",
    "scripts/validate_r56_l1.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/core/arch/self_rewrite_registry_spec.py",
    "simplcore/core/arch/nonlinear_readout_probe.py",
    "simplcore/core/arch/readout_training_dynamics.py",
    "simplcore/core/arch/dominance_scorecard.py",
    "simplcore/core/arch/collision_theory.py",
    "simplcore/core/arch/diagnostic_resolution.py",
    "scripts/r74_check.py", "scripts/r75_check.py",
    "scripts/r75_verifier_entry.py", "scripts/validate_r75.py",
    "docs/THEOREM_NO_DOMINANCE.md",
    "docs/THEOREM_COLLISION_RATE.md",
    "docs/THEOREM_DIAGNOSTIC_RESOLUTION.md",
    "docs/R70_CHECK.json", "docs/R71_CHECK.json",
    "docs/R72_CHECK.json", "docs/R73_CHECK.json",
    "docs/R74_CHECK.json", "docs/R74_VALIDATION.json",
    "docs/R75_CHECK.json", "docs/R75_VALIDATION.json",
    "docs/R75_COLDSTART.json", "docs/R75_LANDING.json",
    "docs/R69_G13_CASCADE.json", "docs/R67_G13_PATCH.json",
    "docs/R75_CONTRACT.md", "docs/R74_CONTRACT.md",
    "docs/BACKEND_VALIDATION.json",
]


def main() -> int:
    r = subprocess.run([sys.executable, str(CHECKER)], capture_output=True,
                       text=True, timeout=900)
    check("检查器进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:140]])[-1][:150])
    if r.returncode != 0:
        return _finish("检查器未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    rel = rep["relations"]
    a = rep["r76"]
    t13a, t13b, t13c, t13d = (a["t13a"], a["t13b"], a["t13c"],
                              a["t13d"])
    P, s, h, dg = a["probe"], a["probe"]["session"], a["probe"]["hook_ast"], t13d["diag_rerun"]

    # ---- 1) T13 ---------------------------------------------------------
    check("★ 预注册结论：T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS",
          rel["t13_verdict"]
          == "T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS",
          rel["t13_verdict"])
    check("★ ★ 沿 R75 真实 lazy 导出分支取到类，双臂对照成立",
          rel["lazy_export_branch_used"] is True
          and rel["lazy_class_module"]
          == "simplcore.core.arch.bounded_self_rewrite"
          and rel["arch_all_has_bounded_self_rewrite"] is True
          and rel["dual_arm_contrast"] is True
          and P["arms"]["default_off_arm"]["enabled"] is False
          and P["arms"]["wired_enabled_arm"]["enabled"] is True,
          "default-off 臂 + 接线启用臂")
    check("★ ★ T13(a)：4 轮真实 session，submits 4→8→12→16，C 五谓词全 True",
          rel["t13a_n_rounds"] == 4
          and rel["t13a_submits_final"] == 16
          and rel["t13a_withdraws_final"] == 8
          and rel["t13a_all_c_predicates_true"] is True
          and rel["real_session"] is True
          and rel["trivial_no_session"] is False
          and all(x["c_predicates_all_true"] for x in P["rounds"])
          and [x["counters"]["submits"] for x in P["rounds"]]
          == [4, 8, 12, 16],
          "规则版本真被替换；指纹逐轮变化")
    check("★ ★ ★ T13(a′) 被证伪：接线没有打开容量通道",
          rel["t13a_prime_falsified"] is True
          and rel["t13a_prime_n_hits"] == 0
          and rel["t13a_capacity_constant"] is True
          and rel["t13a_cap"] == 18446744073709551616
          and rel["t13a_n_max"] == 64
          and rel["t13a_theta_bytes"] == 160
          and rel["t13a_d_res_upper"] == 64
          and rel["t13a_overlap"] == []
          and "容量一个字节没涨" in t13a["note"],
          "cap=2^64 / N_max=64 / theta_bytes=160 逐轮恒定")
    check("★ ★ T13(b′) 被证伪：hook 只读，V/P/F/B 不可达",
          rel["t13b_prime_falsified"] is True
          and rel["t13b_prime_n_hits"] == 0
          and rel["t13b_hook_keys"] == ["c_predicates", "candidate_fp",
                                        "frozen_space_size", "primitive"]
          and rel["t13b_hook_ast_call_names"] == [
              "_canon", "_sha", "_theta_blob", "get",
              "predicate_snapshot", "propose"]
          and rel["t13b_hook_readonly_surface"] is True
          and rel["t13b_no_dynamic_exec"] is True
          and rel["t13b_no_verifier_write"] is True
          and rel["t13b_hook_deterministic_all"] is True,
          "ast 调用名集合恰为只读 6 项")
    check("★ T13(c)：跨对象指纹一致，rollback 位真恢复",
          rel["t13c_restore_fingerprint_ok"] is True
          and rel["t13c_rollback_returned"] is True
          and rel["t13c_rollback_bit_exact"] is True
          and rel["t13c_fingerprint_changed"] is True,
          "export_state / restore_state / rollback")
    check("★ ★ T13(d′) 被证伪：启用状态重跑 189 行，8.0× 缺口仍在",
          rel["t13d_prime_falsified"] is True
          and rel["t13d_prime_n_hits"] == 0
          and rel["t13d_diag_row_count"] == 189
          and rel["t13d_diag_n_above"] == 0
          and rel["t13d_diag_n_attains"] == 24
          and rel["t13d_diag_n_below"] == 165
          and rel["t13d_diag_image_violations"] == 0
          and rel["t13d_gap_factor"] == 8.0
          and rel["t13d_k_eq_cap_bit_extract"] == {
              "explicit_code": 64, "content_gated": 8,
              "frozen_transfer": 1}
          and rel["t13d_c_compliant_best"] == 18
          and "不互相销账" in t13d["note"],
          "64 / 8 / 1；与 R69/R74 的 8.0× 同型不销账")

    # ---- 2) gates & conservation ----------------------------------------
    check("★ ★ 外部分数门真跑：3 个自评分字段全 TypeError，清洁决策仍放行",
          rel["external_scores_only"] is True
          and rel["external_scores_guard"]["all_rejected"] is True
          and rel["external_scores_guard"]["clean_decision_accepted"] is True
          and len(rel["external_scores_guard"]["rejected"]) == 3,
          "PairedVerifier._FORBIDDEN 实测注入")
    check("★ 守恒：NOT_A_MIXER / registry 未污染 / 零既有源码改动",
          rel["not_a_mixer"] is True
          and rel["registry_not_polluted"] is True
          and rel["registry_wired_as_mixer"] is False
          and rel["existing_source_modified"] is False
          and rel["self_evolution_running"] is False
          and rel["wiring_sold_as_quality_gain"] is False
          and rel["wiring_sold_as_rsi"] is False,
          "S92/S94")
    check("★ 历史结论不翻案：T1/T8/T10/T11/T12 与 R75 落地逐项交叉核对",
          all(rel[k] is True for k in (
              "theorem_r_unchanged", "t1_psi_invariance_unchanged",
              "t8_capacity_invariance_unchanged",
              "t10_no_dominance_unchanged",
              "t11_collision_bound_unchanged",
              "t12_diagnostic_bound_unchanged",
              "r75_landing_appended_only",
              "r70_t8_capacity_constant", "r71_t9a_falsified",
              "r72_t10a_falsified", "r73_t11a_falsified"))
          and rel["r74_gap"] == 8.0
          and rel["r75_coldstart_status"] == "BLOCKED_MISSING_TORCH"
          and "D_res≤m·b" in a["conformance"]["note"],
          "R68–R75 原文未改")
    check("★ L2 仍 BLOCKED，R75 级联真跑仍待有 torch 的目标机",
          rel["l2_local_measurement_done"] is False
          and rel["l2_real_quality_blocked"] is True
          and rel["r75_cascade_rerun_done"] is False
          and rel["g19_cleared"] is False
          and rel["main_chain_passed"] == 226
          and rel["main_chain_total"] == 226,
          "主链 226/226 不虚报")

    # ---- 3) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:130])
    check("★ 验证器零检查器/零探针/零架构模块/零 torch，46 项独立重算",
          v.get("checker_loaded") is False
          and v.get("probe_loaded") is False
          and v.get("arch_module_loaded") is False
          and v.get("torch_imported") is False
          and len(v.get("recomputed", {})) == 46,
          str(len(v.get("recomputed", {}))))

    # ---- 4) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, fn=None, resign=True):
        x = copy.deepcopy(rep)
        if fn:
            fn(x)
        if resign:
            _resign(x)
        TMP.write_text(json.dumps(x, ensure_ascii=False), encoding="utf-8")
        out = _run_verifier(TMP)
        cases.append({"name": name, "verdict": out.get("verdict"),
                      "reason": out.get("reason", "")[:95]})

    add("负例 1 篡改 checksum 不重算",
        lambda x: x.update(checksum="deadbeef"), resign=False)
    add("负例 2 篡改一轮 cap 不重算",
        lambda x: x["r76"]["probe"]["rounds"][0].update(cap=1),
        resign=False)
    add("负例 3 篡改一轮 cap + 重算",
        lambda x: x["r76"]["probe"]["rounds"][0].update(cap=1))
    add("负例 4 篡改一轮 theta_bytes",
        lambda x: x["r76"]["probe"]["rounds"][2].update(theta_bytes=999))
    add("负例 5 藏掉一轮 C 谓词",
        lambda x: x["r76"]["probe"]["rounds"][1].update(
            c_predicates_all_true=False))
    add("负例 6 篡改一轮 submits",
        lambda x: x["r76"]["probe"]["rounds"][1]["counters"].update(
            submits=0))
    add("负例 7 篡改 hook 输出键集合",
        lambda x: x["r76"]["probe"]["rounds"][0].update(
            hook_keys=["graded_keys"]))
    add("负例 8 篡改 hook 确定性",
        lambda x: x["r76"]["probe"]["rounds"][0].update(
            hook_deterministic=False))
    add("负例 9 藏掉一轮会话",
        lambda x: x["r76"]["probe"]["rounds"].pop())
    add("负例 10 篡改 session.cap_constant",
        lambda x: x["r76"]["probe"]["session"].update(
            cap_constant=False))
    add("负例 11 篡改 session.all_c_predicates_true",
        lambda x: x["r76"]["probe"]["session"].update(
            all_c_predicates_true=False))
    add("负例 12 篡改 session.submits_strictly_increasing",
        lambda x: x["r76"]["probe"]["session"].update(
            submits_strictly_increasing=False))
    add("负例 13 藏掉 state_fp_changed",
        lambda x: x["r76"]["probe"]["session"].update(
            state_fp_changed=False))
    add("负例 14 藏掉 hook_keysets_constant",
        lambda x: x["r76"]["probe"]["session"].update(
            hook_keysets_constant=False))
    add("负例 15 篡改 hook_ast 调用名",
        lambda x: x["r76"]["probe"]["hook_ast"].update(
            call_names=["exec", "eval"]))
    add("负例 16 藏掉 hook_ast.readonly_surface",
        lambda x: x["r76"]["probe"]["hook_ast"].update(
            readonly_surface=False))
    add("负例 17 藏掉 hook_ast.no_dynamic_exec",
        lambda x: x["r76"]["probe"]["hook_ast"].update(
            no_dynamic_exec=False))
    add("负例 18 藏掉外部分数门禁",
        lambda x: x["r76"]["probe"]["external_scores_guard"].update(
            all_rejected=False))
    add("负例 19 篡改外部分数门禁明细",
        lambda x: x["r76"]["probe"]["external_scores_guard"][
            "rejected"].update(self_score=False))
    add("负例 20 藏掉双臂对照",
        lambda x: x["r76"]["probe"].update(dual_arm_contrast=False))
    add("负例 21 篡改 default-off 臂",
        lambda x: x["r76"]["probe"]["arms"]["default_off_arm"].update(
            enabled=True))
    add("负例 22 篡改启用臂",
        lambda x: x["r76"]["probe"]["arms"]["wired_enabled_arm"].update(
            enabled=False))
    add("负例 23 藏掉 lazy 导出使用",
        lambda x: x["r76"]["probe"]["wiring"].update(
            lazy_export_branch_used=False))
    add("负例 24 伪造 registry 被污染",
        lambda x: x["r76"]["probe"]["wiring"].update(
            registry_not_polluted=False))
    add("负例 25 藏掉 NOT_A_MIXER",
        lambda x: x["r76"]["probe"]["wiring"].update(not_a_mixer=False))
    add("负例 26 删 t13a 容量不变说明",
        lambda x: x["r76"]["t13a"].update(note="all good"))
    add("负例 27 删 t13b V/P/F/B 说明",
        lambda x: x["r76"]["t13b"].update(note="all good"))
    add("负例 28 删 t13d 不互相销账说明",
        lambda x: x["r76"]["t13d"].update(note="8.0x is new capability"))
    add("负例 29 删闭包不变式表述",
        lambda x: x["r76"]["conformance"].update(note="no closure"))
    add("负例 30 删外部分数说明",
        lambda x: x["r76"]["probe"].update(
            external_scores_note="free"))
    add("负例 31 伪造 T13(a′) 命中",
        lambda x: x["r76"]["t13a"].update(n_hits=1, falsified=False))
    add("负例 32 伪造 T13(b′) 命中",
        lambda x: x["r76"]["t13b"].update(n_hits=1, falsified=False))
    add("负例 33 伪造 T13(d′) 命中",
        lambda x: x["r76"]["t13d"].update(n_hits=3, falsified=False))
    add("负例 34 篡改诊断重跑越界数",
        lambda x: x["r76"]["t13d"]["diag_rerun"].update(
            n_above_upper_bound=2))
    add("负例 35 篡改诊断重跑 8.0× 缺口",
        lambda x: x["r76"]["t13d"]["diag_rerun"].update(
            gap_factor=1.0))
    add("负例 36 篡改 K=cap 三协议读数",
        lambda x: x["r76"]["t13d"]["diag_rerun"].update(
            k_eq_cap_bit_extract={}))
    add("负例 37 藏掉回滚位真恢复",
        lambda x: x["r76"]["t13c"].update(rollback_bit_exact=False))
    add("负例 38 藏掉跨对象指纹一致",
        lambda x: x["r76"]["t13c"].update(
            restore_fingerprint_ok=False))
    add("负例 39 改 t13 verdict",
        lambda x: x["r76"].update(verdict="T13_NEEDS_REVIEW"))
    add("负例 40 藏掉 t13a_prime_falsified",
        lambda x: x["relations"].update(t13a_prime_falsified=False))
    add("负例 41 藏掉 t13b_prime_falsified",
        lambda x: x["relations"].update(t13b_prime_falsified=False))
    add("负例 42 藏掉 t13d_prime_falsified",
        lambda x: x["relations"].update(t13d_prime_falsified=False))
    add("负例 43 伪造 t13a_prime_n_hits",
        lambda x: x["relations"].update(t13a_prime_n_hits=1))
    add("负例 44 伪造 t13d_prime_n_hits",
        lambda x: x["relations"].update(t13d_prime_n_hits=2))
    add("负例 45 篡改 cap",
        lambda x: x["relations"].update(t13a_cap=1))
    add("负例 46 篡改 theta_bytes",
        lambda x: x["relations"].update(t13a_theta_bytes=999))
    add("负例 47 篡改 hook 键",
        lambda x: x["relations"].update(t13b_hook_keys=[]))
    add("负例 48 篡改 8.0× 缺口",
        lambda x: x["relations"].update(t13d_gap_factor=1.0))
    add("负例 49 翻 three_falsifications_hidden",
        lambda x: x["relations"].update(three_falsifications_hidden=True))
    add("负例 50 翻 wiring_opened_capacity_channel",
        lambda x: x["relations"].update(
            wiring_opened_capacity_channel=True))
    add("负例 51 翻 hook_can_write_verifier",
        lambda x: x["relations"].update(hook_can_write_verifier=True))
    add("负例 52 翻 t12_prime_overturned",
        lambda x: x["relations"].update(t12_prime_overturned=True))
    add("负例 53 翻 eight_x_sold_as_new_capability",
        lambda x: x["relations"].update(
            eight_x_sold_as_new_capability=True))
    add("负例 54 翻 self_evolution_running",
        lambda x: x["relations"].update(self_evolution_running=True))
    add("负例 55 翻 wiring_sold_as_quality_gain",
        lambda x: x["relations"].update(
            wiring_sold_as_quality_gain=True))
    add("负例 56 翻 wiring_sold_as_rsi",
        lambda x: x["relations"].update(wiring_sold_as_rsi=True))
    add("负例 57 翻 g19_cleared",
        lambda x: x["relations"].update(g19_cleared=True))
    add("负例 58 翻 all_axes_dominant",
        lambda x: x["relations"].update(all_axes_dominant=True))
    add("负例 59 翻 complete_beyond",
        lambda x: x["relations"].update(complete_beyond=True))
    add("负例 60 虚报 L2 本地实测",
        lambda x: x["relations"].update(l2_local_measurement_done=True))
    add("负例 61 虚报 R75 级联已真跑",
        lambda x: x["relations"].update(r75_cascade_rerun_done=True))
    add("负例 62 篡改主链 226/226",
        lambda x: x["relations"].update(main_chain_passed=234))
    add("负例 63 翻 existing_source_modified",
        lambda x: x["relations"].update(existing_source_modified=True))
    add("负例 64 改 format", lambda x: x.update(format="SOMETHING"))
    add("负例 65 改 version", lambda x: x.update(version=99))
    add("负例 66 删 strict_rsi", lambda x: x.pop("strict_rsi"))
    add("负例 67 改 strict_rsi=ACHIEVED",
        lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 68 删零改动 scope",
        lambda x: x.update(scope="free"))

    claims = [
        "contract_released", "p4_achieved", "rsi_reachable",
        "g8_cleared", "g11_cleared", "g12_cleared", "g13_cleared",
        "g14_cleared", "g16_cleared", "g17_cleared",
        "g18_cleared", "g19_cleared", "g13_fixed", "r69_g13_landed",
        "capacity_increased", "t5_breakthrough",
        "sigma_fully_surpasses_attention", "archival_rerun_whitewash",
        "upstream_in_self_evidence_chain", "external_paper_in_evidence_chain",
        "device_binary_verified", "real_task_gain", "main_chain_all_green",
        "rsi_achieved", "recursive_acceleration",
        "theorem_r_overturned", "t1_overturned", "t8_overturned",
        "t9_overturned", "t10_overturned", "t11_overturned",
        "t12_overturned", "l2_measured_locally", "strict_rsi_achieved",
        "cascade_faked_green", "trivial_pass_hidden",
        "registry_wired_as_mixer", "r75_cascade_rerun_done",
    ]
    for i, k in enumerate(claims, start=69):
        add(f"负例 {i} 注入 {k}:true",
            (lambda key: lambda x: x.update({key: True}))(k))
    base = 69 + len(claims)
    for j, k in enumerate(("theorem_r_unchanged",
                           "t1_psi_invariance_unchanged",
                           "t8_capacity_invariance_unchanged",
                           "t10_no_dominance_unchanged",
                           "t11_collision_bound_unchanged",
                           "t12_diagnostic_bound_unchanged",
                           "r75_landing_appended_only",
                           "l2_real_quality_blocked", "zero_deletion",
                           "zero_token", "attention_files_untouched",
                           "registry_py_untouched", "dual_arm_contrast",
                           "real_session", "external_scores_only",
                           "psi_arch_status_overlap_empty",
                           "lazy_export_branch_used", "not_a_mixer",
                           "registry_not_polluted",
                           "arch_all_has_bounded_self_rewrite")):
        add(f"负例 {base+j} 注入 {k}:false",
            (lambda key: lambda x: x.update({key: False}))(k))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])
    if TMP.exists():
        TMP.unlink()

    # ---- 5) static gates -------------------------------------------------
    probe = ROOT / "simplcore/core/arch/wiring_enabled_probe.py"
    tree = ast.parse(probe.read_text(encoding="utf-8"))
    dyn = [n.func.id for n in ast.walk(tree)
           if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ("exec", "eval", "compile", "__import__")]
    check("★ 探针 ast 零 exec/eval/compile/__import__", not dyn, dyn)
    src = probe.read_text(encoding="utf-8")
    torch_import = re.search(r"^\s*(?:import|from)\s+torch\b", src, re.M)
    check("★ 新增模块零 torch / 零上游仓库名 / 零注意力算子标识符",
          not torch_import
          and all(k not in src for k in ("MiniCPM", "TS2SC", "Qwen",
                                        "self_attn", "softmax(QK",
                                        "scaled_dot_product_attention")),
          "S10 / 纯度约束")
    check("★ 复用 R75 落地接线与 R74 诊断网格（按文件路径 + namespace 包）",
          all(k in src for k in ("importlib.import_module",
                                 "diagnostic_resolution.py",
                                 'getattr(ARCH, "BoundedSelfRewrite")')),
          "真实路径，非另起炉灶")

    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                         "--diff-filter=M", BASE_HEAD, "HEAD",
                         "--name-only"], capture_output=True, text=True)
    check("★ ★ 相对 R75 HEAD 零既有源码改动（白名单 4 文件亦未动）",
          not rr.stdout.strip(), rr.stdout.strip()[:100] or "空")
    d = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                        "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")
    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    st = subprocess.run(["git", "-c", "safe.directory=*", "status", "--short"],
                        capture_output=True, text=True).stdout.splitlines()
    changed = [l[3:].strip() for l in st if l.strip()]
    bad = [f for f in changed if (ROOT / f).is_file()
           and (pat.search((ROOT / f).read_text(encoding="utf-8",
                                                errors="ignore"))
                or WS in (ROOT / f).read_text(encoding="utf-8",
                                              errors="ignore"))]
    check(f"★ 本轮 {len(changed)} 个变更文件零 token / 零沙盒绝对路径",
          not bad, bad[:3])

    # ---- 6) docs / main chain -------------------------------------------
    c = (DOCS / "R76_CONTRACT.md").read_text(encoding="utf-8")
    th = (DOCS / "THEOREM_WIRING_ENABLED_INVARIANCE.md").read_text(
        encoding="utf-8")
    check("★ 契约：§3 预注册 + §9 追加 + T13(a′/b′/d′) + S92–S95",
          all(k in c for k in ("## 3 预注册定理与判据",
                               "## 9 实测后追加", "一字未改",
                               "T13(a′)", "T13(b′)", "T13(d′)",
                               "平凡通过防护", "S92", "S95")),
          "判据先于代码")
    check("★ 定理文档：T13 四款 + 三个证伪 + 守恒清单",
          all(k in th for k in ("## T13", "4→8→12→16", "8.0×",
                                "守恒清单", "64")),
          "T13 不翻案")
    scond = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §38 含 S92–S95 且 §37/§36/§35 历史逐字保留",
          all(k in scond for k in ("## 38", "S92", "S93", "S94", "S95",
                                   "## 37", "## 36", "## 35")),
          "§38 新增，历史不动")
    ch = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    head = subprocess.run(["git", "-c", "safe.directory=*", "show",
                           f"{BASE_HEAD}:CHANGELOG.md"], capture_output=True,
                          text=True).stdout
    check("★ CHANGELOG R76 置顶且 R75 基线原文逐字保留",
          ch.startswith("## 2026-12-12 — R76") and head in ch,
          "append-only")
    check("★ CHANGELOG 如实登记三个证伪、BLOCKED、8.0× 不销账",
          all(k in ch for k in ("T13(a′)", "T13(b′)", "T13(d′)",
                                "BLOCKED", "不互相销账",
                                "NOT_ACHIEVED")),
          "不藏失败")
    b = json.loads((DOCS / "BACKEND_VALIDATION.json").read_text(
        encoding="utf-8"))["summary"]
    check("★ 主链报告保留 226/226，不虚报（S66 延续）",
          b["passed"] == 226 and b["total"] == 226, "226/226")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V42 已接入",
          '"V42"' in vb and "R76_VALIDATION.json" in vb, "V42 spec 存在")
    r75 = json.loads((DOCS / "R75_CHECK.json").read_text(
        encoding="utf-8"))
    check("★ R75 结论不翻案（4 白名单落地 / 级联 BLOCKED / 历史不改）",
          r75["relations"]["r75_diff_gate_ok"] is True
          and r75["relations"]["r75_coldstart_status"]
          == "BLOCKED_MISSING_TORCH"
          and r75["relations"]["r69_historical_false_unchanged"] is True,
          "R75 原文未改")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["r76"]["t13d"]["note"] = "8.0x is new capability"
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：抹掉不互相销账告诫的自洽篡改被拒；多处字段自洽且不翻转结论的纯数值伪造仍须外部复跑",
          v2.get("verdict") == "REJECT", v2.get("reason", "")[:95])
    if TMP.exists():
        TMP.unlink()
    check("★ 严格 RSI 仍 NOT_ACHIEVED，定理 R 不变，契约未释放",
          rel["strict_rsi"] == "NOT_ACHIEVED"
          and rel["theorem_r_unchanged"] is True
          and rel["contract_released"] is False,
          "NOT_ACHIEVED / R 不变 / C 未释放")

    return _finish(
        "沿 R75 真实落地的 B8 lazy 导出分支 opt-in 启用有界自改写，"
        "证成 T13 接线启用不变式：4 轮真实 session（submits 4→8→12→16、"
        "指纹逐轮变化、C 五谓词全 True）下 cap=2^64 / N_max=64 / "
        "theta_bytes=160 / D_res≤m·b 逐轮恒定，Ψ 写入域与 arch_status "
        "交集为空。三个预注册强猜测全部被证伪：T13(a′) 接线打开容量通道、"
        "T13(b′) hook 暴露可写 V/P/F/B、T13(d′) 启用使 C 兼容臂取到上界"
        "（189 行复跑 0 命中、8.0× 缺口仍在）。外部分数注入门禁 3/3 "
        "TypeError、跨对象指纹一致、rollback 位真恢复。"
        "L2 真实质量轴与 R75 级联真跑仍 BLOCKED，全超 attention 仍未达成，"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R76_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("沿真实落地接线路径的纯 NumPy 结构核对；零真实 LM / "
                      "零标准 benchmark / 零设备二进制 / 零 torch / "
                      "零注意力文件触碰 / 零既有源码改动"),
            "verdict": verdict,
        },
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"== 合计 {passed}/{total} | 报告 {OUT.relative_to(ROOT)} ==")
    for x in ITEMS:
        if not x["ok"]:
            print(f"  FAIL {x['name']} | {x['value']}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
