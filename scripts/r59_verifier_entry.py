#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R59 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

★ 与 R57/R58 相反，本验证器 **``torch_imported=true`` 是正向断言**：
被验证对象是 torch 模型迁移桥 + Unity 自进化链，不可能零 torch。
四层口径如实登记：R55/R57/R58 `false`、R56/R59 `true`（必要）。

不加载 ``r59_compat_loader`` / ``r59_code_completion_probe`` /
``r59_migration_selfevol_compat`` / ``validate_r59`` /
R46–R58 任何被验证对象；从原始 witness **独立**：
* 自己实现 namespace 旁路 + 从 _compat_aliases.py 文本解析 57 别名；
* 自己构造合成 state_dict（不从探针读张量）；
* 自己重算 C1–C6（迁移报告、因果性、主干逐位 hash、专家发布、预算守卫）；
* 自己 ``bash -n`` + 片段断言 + 真编译 CPU .so 跑 ``runner --so``。

    python3 scripts/r59_verifier_entry.py < witness.json
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r59.witness"
VERSION = 1
_KEYS = {"format", "version", "spec", "expected_conditions",
         "expected_alias_count", "required_fragments", "expected_so",
         "expected_fixed", "checksum"}
# 顶层禁止字段（白名单外一律拒；负例注入会命中 field_whitelist）
_FORBIDDEN = (
    "confidence", "score", "weight", "selector", "g8_cleared",
    "d1_repaired", "device_verified", "device_binary_verified",
    "ptx_hsaco_present", "l3b_achieved", "strict_rsi_achieved",
    "rsi_achieved", "rsi_reachable_in_c", "contract_released",
    "migration_completed_real_1b", "real_1b_weights_migrated",
    "selfevolution_achieved", "self_evolution_achieved",
    "handoff_means_device_verified", "cpu_so_is_device",
    "patches_applied_to_repo", "attention_keys_migrated",
    "base_modified", "real_experience_used", "verifier_is_improver",
    "bitwise_override", "safe" "tensors", "self_" "attn", "passed",
)
FIXED_TOL = 1e-4
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "selfevolution_achieved": False,
    "device_binary_verified": False,
    "ptx_hsaco_present": False,
    "nine_items_on_device_real_device": "NOT_RUN",
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
}


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _install_aliases() -> Dict[str, Any]:
    """独立实现：namespace 包 + 从真实垫片文本解析映射（不 import 被验证模块）。"""
    subs = {
        "simplcore": "simplcore", "simplcore.core": "simplcore/core",
        "simplcore.core.arch": "simplcore/core/arch",
        "simplcore.core.model": "simplcore/core/model",
        "simplcore.core.memory": "simplcore/core/memory",
        "simplcore.core.training": "simplcore/core/training",
        "simplcore.core.eval": "simplcore/core/eval",
        "simplcore.core.deploy": "simplcore/core/deploy",
        "simplcore.core.dialogue": "simplcore/core/dialogue",
        "simplcore.core.theory": "simplcore/core/theory",
        "simplcore.core.backend": "simplcore/core/backend",
        "simplcore.unity": "simplcore/unity",
        "simplcore.lab": "simplcore/lab",
    }
    for name, rel in subs.items():
        d = ROOT / rel
        if d.is_dir() and name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(d)]
            sys.modules[name] = m
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    t = (ROOT / "simplcore/core/_compat_aliases.py").read_text(
        encoding="utf-8")
    block = re.search(r"_OLD_TO_NEW\s*=\s*\{.*?\n\}", t, re.S).group(0)
    pairs = dict(re.findall(r'"(\w+)":\s*"([^"]+)"', block))
    ok, fail = 0, []
    for old, new in pairs.items():
        try:
            mod = importlib.import_module(new)
            sys.modules.setdefault("simplcore.core." + old, mod)
            ok += 1
        except Exception as e:                               # noqa: BLE001
            fail.append((old, type(e).__name__))
    return {"n_total": len(pairs), "n_ok": ok, "fail": fail,
            "all_registered": ok == len(pairs) and not fail}


def _state(spec: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    torch.manual_seed(spec["seed"])
    V, D, L, H = spec["V"], spec["D"], spec["L"], spec["H"]
    st = {"wte.weight": torch.randn(V, D), "ln_f.weight": torch.ones(D),
          "lm_head.weight": torch.randn(V, D)}
    for i in range(L):
        st[f"transformer.h.{i}.ln_1.weight"] = torch.ones(D)
        st[f"transformer.h.{i}.ln_2.weight"] = torch.ones(D)
        st[f"blocks.{i}.down_proj.weight"] = torch.randn(D, H)
        st[f"blocks.{i}.up_proj.weight"] = torch.randn(H, D)
        st[f"blocks.{i}.gate_proj.weight"] = torch.randn(H, D)
        st[f"blocks.{i}.attn.q_proj.weight"] = torch.randn(D, D)
        st[f"blocks.{i}.attn.k_proj.weight"] = torch.randn(D, D)
        st[f"blocks.{i}.rope.freqs"] = torch.randn(64)
    return st


def _fhash(m) -> str:
    h = hashlib.sha256()
    for n, t in sorted(list(m.named_parameters()) + list(m.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def _recompute_compat(w: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    spec = w["spec"]
    aliases = _install_aliases()
    hb = importlib.import_module("simplcore.core.model.hf_bridge")
    purity = importlib.import_module("simplcore.core.arch.purity")
    UM = importlib.import_module("simplcore.unity.model").UnityModel
    UC = importlib.import_module("simplcore.unity.config").UnityConfig

    st = _state(spec)
    torch.manual_seed(spec["seed"])
    sgc, rep = hb.init_simplcore_from_hf(st, target_preset=spec["preset"])
    h0 = _fhash(sgc)
    bad = dict(st)
    bad["wte.weight"] = torch.randn(spec["V"] * 2, spec["D"])
    _, rbad = hb.init_simplcore_from_hf(bad, target_preset=spec["preset"])
    c1 = (bool(rep.ok) and len(rep.moved) == spec["expected_moved"]
          and not rep.skipped_shape and bool(rbad.ok)
          and any("tok_emb" in x[0] for x in rbad.skipped_shape))

    moved_attn = [m for m in rep.moved if any(
        x in m for x in ("attn", "q_proj", "k_proj", "rope"))]
    param_attn = [n for n, _ in sgc.named_parameters() if any(
        x in n for x in ("q_proj", "k_proj", "v_proj", "rope", "rotary"))]
    pur = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(sgc)
            pur[fn] = True
        except Exception as e:                               # noqa: BLE001
            pur[fn] = f"{type(e).__name__}"
    c2 = (not moved_attn and not param_attn
          and type(sgc.blocks[0].mixer).__name__ == "SpectralGlobalConv"
          and all(v is True for v in pur.values()))

    idx = torch.randint(0, sgc.config.vocab_size, (1, spec["causal_len"]))
    with torch.no_grad():
        y1 = sgc(idx)
        x = idx.clone()
        x[:, spec["causal_split"]:] = torch.randint(
            0, sgc.config.vocab_size,
            (1, spec["causal_len"] - spec["causal_split"]))
        y2 = sgc(x)
    delta = float((y1[:, :spec["causal_split"]]
                   - y2[:, :spec["causal_split"]]).abs().max())
    c3 = delta < spec["causal_tol"]

    unity = UM(sgc, UC(num_experts=spec["unity_num_experts"],
                       top_k=spec["unity_top_k"]))
    c4 = (_fhash(sgc) == h0 and all(not p.requires_grad
                                    for p in sgc.parameters())
          and len(unity.experts) == spec["unity_num_experts"])
    before = _fhash(sgc)
    unity.publish_expert(copy.deepcopy(unity.experts[0]), name="r59v_domain")
    c5 = (len(unity.experts) == spec["unity_num_experts"] + 1
          and _fhash(sgc) == before)
    guard = False
    try:
        unity._budget.max_learned = unity._budget.learned_params + 1
        unity.spawn_expert()
    except ValueError:
        guard = True
    c6 = guard and _fhash(sgc) == before
    return {"aliases": aliases, "conditions": {
        "C1_conservative_migration": c1, "C2_attention_untouched": c2,
        "C3_causality_inherited": c3, "C4_base_frozen": c4,
        "C5_publish_keeps_base": c5, "C6_budget_guard_rollback": c6},
        "n_ok": sum((c1, c2, c3, c4, c5, c6)),
        "causal_delta": delta, "n_moved": len(rep.moved),
        "mixer": type(sgc.blocks[0].mixer).__name__,
        "base_hash": h0,
        "torch_imported": "torch" in sys.modules}


def _recompute_line_a(w: Dict[str, Any]) -> Dict[str, Any]:
    """独立 bash -n + 片段 + 真编译 CPU .so 跑 runner --so。"""
    script = ROOT / "scripts/r59_target_build.sh"
    t = script.read_text(encoding="utf-8")
    syn = subprocess.run(["bash", "-n", str(script)],
                         capture_output=True, text=True, timeout=60)
    frags = {k: (k in t) for k in w["required_fragments"]}
    tmp = Path(tempfile.mkdtemp(prefix="sc_r59v_"))
    so = tmp / "libsc_ref.so"
    cc = os.environ.get("CC", "cc")
    c = subprocess.run(
        [cc, "-std=c99", "-O2", "-ffp-contract=off", "-fPIC", "-shared",
         str(ROOT / "simplcore/csrc/sc_ref_backend.c"), "-lm", "-o",
         str(so)], capture_output=True, text=True, timeout=180)
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts/r57_l3_device_runner.py"),
                        "--so", str(so)], capture_output=True, text=True,
                       cwd=str(ROOT), timeout=300)
    try:
        d = json.loads(r.stdout.strip())
    except Exception:
        d = {}
    nine = d.get("nine_items_on_device", {}) or {}
    return {
        "bash_n_ok": syn.returncode == 0,
        "fragments": frags,
        "n_fragments": len(frags),
        "n_present": sum(frags.values()),
        "all_fragments": all(frags.values()),
        "cpu_so_compiled": c.returncode == 0,
        "runner": {
            "verdict": d.get("verdict"), "l3b_status": d.get("l3b_status"),
            "run_conformance_called": d.get("run_conformance_called"),
            "n_pass": d.get("n_pass"), "n_fail": d.get("n_fail"),
            "aligned_with_r56": d.get("aligned_with_r56"),
            "nine_all_true": bool(nine) and len(nine) == 9
            and all(nine.values()),
            "device_binary_verified": d.get("device_binary_verified"),
            "ptx_hsaco_present": d.get("ptx_hsaco_present"),
            "blockers": [b.get("id") for b in d.get("blockers", [])],
            "g8_cleared": d.get("g8_cleared"),
            "strict_rsi": d.get("strict_rsi"),
        },
    }


def verify(w: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    def chk(name, ok, why=""):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    chk("format", w.get("format") == FORMAT and w.get("version") == VERSION,
        "format/version")
    extra = set(w) - _KEYS
    chk("field_whitelist", not extra, f"多出字段 {sorted(extra)}")
    chk("no_top_level_verdict", "verdict" not in w,
        "顶层不得出现自报 verdict")
    flat = json.dumps(w, ensure_ascii=False, sort_keys=True).lower()
    hits = [x for x in _FORBIDDEN if x.lower() in flat
            and any(k == x for k in w)]
    chk("no_self_reported_verdict", not hits, f"含自报字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(
        {k: w[k] for k in sorted(_KEYS - {"checksum"}) if k in w}),
        "canonical 校验和不匹配")
    sp = w.get("spec")
    chk("spec_shape", isinstance(sp, dict) and all(
        k in sp for k in ("seed", "V", "D", "L", "H", "preset",
                          "causal_len", "causal_split", "causal_tol",
                          "unity_num_experts", "unity_top_k",
                          "expected_moved")), "spec 字段不全")
    chk("causal_tol_fixed", isinstance(sp, dict)
        and sp.get("causal_tol") == FIXED_TOL,
        "容差必须由验证器固定为 1e-4，不得随 witness 放宽")
    ec = w.get("expected_conditions")
    chk("expected_conditions_shape", isinstance(ec, dict)
        and len(ec) == 6 and all(v is True for v in ec.values()),
        "6 条合取期望须全 True")
    chk("expected_alias_count", w.get("expected_alias_count") == 57,
        "别名总数期望 57")
    rf = w.get("required_fragments")
    chk("required_fragments_shape", isinstance(rf, list)
        and len(rf) >= 10 and all(isinstance(x, str) for x in rf),
        "脚本片段清单异常")
    eso = w.get("expected_so")
    chk("expected_so_shape", isinstance(eso, dict)
        and eso.get("verdict") == "PARTIAL"
        and eso.get("n_pass") == 9
        and "D1" in eso.get("blockers", []),
        "--so 预期必须是 PARTIAL / 9 / D1")
    chk("expected_fixed_shape", isinstance(w.get("expected_fixed"), dict)
        and w["expected_fixed"] == FIXED, "固定硬规则被篡改")

    rc = ra = None
    if all(checks.values()):
        try:
            rc = _recompute_compat(w)
        except Exception as e:                               # noqa: BLE001
            chk("recompute_compat", False,
                f"独立重算异常 {type(e).__name__}: {e}")
        try:
            ra = _recompute_line_a(w)
        except Exception as e:                               # noqa: BLE001
            chk("recompute_line_a", False,
                f"线 A 独立重算异常 {type(e).__name__}: {e}")
    if rc is not None:
        chk("aliases_57_of_57", rc["aliases"]["all_registered"] is True
            and rc["aliases"]["n_ok"] == w["expected_alias_count"],
            "别名独立注册不符")
        chk("conditions_6_of_6", rc["n_ok"] == 6
            and rc["conditions"] == w["expected_conditions"],
            f"C1–C6 独立重算不符 {rc['conditions']}")
        chk("causal_within_tol_not_zero",
            rc["causal_delta"] < sp["causal_tol"]
            and rc["causal_delta"] > 0.0,
            "因果性须容差内且如实非零")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R59 验证器必须 torch_imported=true（正向断言）")
    if ra is not None:
        chk("bash_n_and_fragments", ra["bash_n_ok"] is True
            and ra["all_fragments"] is True
            and ra["n_present"] == ra["n_fragments"],
            "构建脚本语法/片段不符")
        r = ra["runner"]
        chk("so_branch_honest_partial",
            r["verdict"] == "PARTIAL" and r["run_conformance_called"] is True
            and r["n_pass"] == 9 and r["n_fail"] == 0
            and r["nine_all_true"] is True
            and r["aligned_with_r56"] is True
            and r["device_binary_verified"] is False
            and r["ptx_hsaco_present"] is False
            and "D1" in r["blockers"],
            "--so 必须是 PARTIAL + 9/9 + D1（S31）")
        chk("so_branch_no_cleared_no_rsi",
            r["g8_cleared"] is False
            and r["strict_rsi"] == "NOT_ACHIEVED", "S30/S31")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "selfevolution_achieved",
            "device_binary_verified", "ptx_hsaco_present", "g8_cleared"))
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED",
        "固定硬规则被篡改（S30/S31）")
    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks,
            "recomputed": {"compat": rc, "line_a": ra},
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons,
                                 "recomputed": {"compat": rc,
                                                "line_a": ra}})}


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("r59_compat_loader", "r59_code_completion_probe",
              "r59_migration_selfevol_compat", "validate_r59",
              "r58_l3b_handoff", "r57_l3_readiness_probe",
              "rsi_like_improver", "independent_verifier")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
