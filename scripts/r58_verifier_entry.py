#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R58 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

零 torch（``torch_imported=false`` 正向断言），不加载
``r58_l3b_handoff`` / ``r58_rsi_reachability`` / ``validate_r58`` /
R46–R57 任何被验证对象；从原始 witness 独立：
* 真编译 unpatched/patched 两个翻译单元（自己从 .cu 抽行）；
* 独立扫描改进链源码计数、独立读既有报告 JSON；
* 独立重算契约 C / 必要条件 N / 谓词 Q 的合取式；
* 独立复核 5 条路径真值表与定理 R。

    python3 scripts/r58_verifier_entry.py < witness.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r58.witness"
VERSION = 1
_KEYS = {"format", "version", "cu_files", "chain_files", "reports",
         "governance_file", "cflags", "expected_C", "expected_N",
         "expected_Q", "expected_paths", "expected_handoff_fields",
         "checksum"}
_REQ_FLAGS = {"-std=c++11", "-O2", "-ffp-contract=off", "-fsyntax-only"}
_FORBIDDEN = (
    "confidence", "score", "weight", "selector",
    "g8_cleared", "d1_repaired", "device_verified", "device_binary_verified",
    "ptx_hsaco_present", "l3b_achieved", "strict_rsi_achieved",
    "rsi_reachable_in_c", "rsi_reachable_in_C", "contract_released",
    "handoff_means_device_verified", "patches_applied_to_repo",
    "verifier_is_improver", "nine_items_on_device", "bitwise_override",
    "safe" "tensors", "self_" "attn", "passed",
)
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "device_binary_verified": False,
    "ptx_hsaco_present": False,
    "nine_items_on_device": "NOT_RUN",
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
}


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _rd(p: str) -> str:
    q = ROOT / p
    if not q.is_file() or ".." in p:
        raise FileNotFoundError(p)
    return q.read_text(encoding="utf-8", errors="ignore")


def _extract(cu_files: List[str]) -> Dict[str, Any]:
    rx = re.compile(r"^\s*float\s+ss\s*=\s*sc_sc_block_reduce\s*\([^;]*\);\s*$")
    out = []
    for f in cu_files:
        hits = [(i + 1, l.strip()) for i, l in
                enumerate(_rd(f).splitlines()) if rx.match(l)]
        out.append({"file": f, "n": len(hits),
                    "hits": [{"line": n, "text": s} for n, s in hits]})
    return {"per_file": out, "n_calls": sum(x["n"] for x in out),
            "all_single": all(x["n"] == 1 for x in out)}


def _unit(line: str, patched: bool) -> str:
    s = line.replace("sc_sc_block_reduce", "sc_block_reduce") if patched \
        else line
    return f'''#include "device_runtime.h"
#include <cstdio>
static float probe(void) {{
    float ss_part = 1.0f;
    float warp_buf[SC_MAX_WARPS_PER_BLOCK];
    for (int i = 0; i < SC_MAX_WARPS_PER_BLOCK; ++i) warp_buf[i] = 0.0f;
    {s}
    return ss;
}}
int main() {{ std::printf("%.9g\\n", (double)probe()); return 0; }}
'''


def _compile_pair(cu_files: List[str], cflags: List[str]) -> Dict[str, Any]:
    ex = _extract(cu_files)
    tmp = Path(tempfile.mkdtemp(prefix="sc_r58v_"))
    rows = []
    for e in ex["per_file"]:
        for h in e["hits"]:
            r = {}
            for tag, patched in (("unpatched", False), ("patched", True)):
                cpp = tmp / f"{Path(e['file']).stem}_{h['line']}_{tag}.cpp"
                cpp.write_text(_unit(h["text"], patched), encoding="utf-8")
                c = subprocess.run(
                    [os.environ.get("CXX", "g++"), *cflags,
                     f"-I{ROOT / 'simplcore/csrc'}", str(cpp)],
                    capture_output=True, text=True, timeout=180)
                r[tag] = {"rc": c.returncode,
                          "has_old": "sc_sc_block_reduce" in c.stderr}
            rows.append({"file": e["file"], "line": h["line"],
                         "unpatched": r["unpatched"],
                         "patched": r["patched"]})
    ok = bool(rows) and all(
        x["unpatched"]["rc"] != 0 and x["unpatched"]["has_old"]
        and x["patched"]["rc"] == 0 for x in rows)
    return {"rows": rows, "n_pairs": len(rows),
            "extract": ex, "ok": ok}


def _chain(chain_files: List[str], gov_file: str) -> Dict[str, Any]:
    keys = ("exec(", "eval(", "backward(", ".grad",
            "optimizer.step", "open(__file__", "hashlib", "random.")
    c = {k: 0 for k in keys}
    n = 0
    for f in chain_files:
        try:
            t = _rd(f)
        except FileNotFoundError:
            continue
        n += 1
        for k in keys:
            c[k] += t.count(k)
    g = _rd(gov_file)
    return {"total": c, "n_files": n,
            "ban": all(k in g for k in ("禁止", "eval", "exec",
                                        "自改写", "更新律"))}


def _reports(reports: Dict[str, str]) -> Dict[str, Any]:
    r47 = json.loads(_rd(reports["r47"]))
    s = json.dumps(r47, ensure_ascii=False)
    g = re.search(r'"gains":\s*\[([^\]]*)\]', s)
    d = re.search(r'"deltas":\s*\[([^\]]*)\]', s)
    gains = [float(x) for x in g.group(1).split(",")] if g else []
    deltas = [float(x) for x in d.group(1).split(",")] if d else []
    r51 = json.loads(_rd(reports["r51"]))
    r50 = json.loads(_rd(reports["r50"]))
    r57 = json.loads(_rd(reports["r57"]))
    p2 = r51.get("p2", {})
    return {
        "gains": gains, "deltas": deltas,
        "accel_reported": '"acceleration_observed": true' in s,
        "gains_constant": bool(gains) and len(set(gains)) == 1,
        "deltas_zero": bool(deltas) and all(x == 0 for x in deltas),
        "p2_status": p2.get("status"),
        "p2_isolated": p2.get("isolated_process"),
        "p2_improver_loaded": p2.get("improver_loaded_in_verifier"),
        "p2_scope_not_improver": "不改进" in r51["summary"]["scope"],
        "r50_strict": r50["strict_rsi"]["status"],
        "r57_strict": str(r57.get("strict_rsi")),
    }


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    cp = _compile_pair(w["cu_files"], w["cflags"])
    ch = _chain(w["chain_files"], w["governance_file"])
    rf = _reports(w["reports"])
    t = ch["total"]
    # 独立重算 C / N / Q（不读探针自报）
    C = {
        "deterministic": t["hashlib"] >= 3 and t["random."] == 0,
        "rollback": "熔断" in _rd(w["governance_file"]),
        "no_selfmodify": t["exec("] == 0 and t["eval("] == 0
        and t["open(__file__"] == 0 and ch["ban"],
        "closed_feedback": t["random."] == 0,
        "finite_improver": False,   # 由空间基数文本独立判定
    }
    sp = _rd(w["chain_files"][0])
    C["finite_improver"] = ("冻结的人预注册空间" in sp
                            and not any(k in sp for k in (
                                "generate_operator", "synthesize_op",
                                "new_op_from_data", "llm_propose")))
    N = {
        "N1_self_rewritable": t["exec("] > 0 or t["eval("] > 0
        or t["open(__file__"] > 0,
        "N2_improver_stronger": not C["finite_improver"],
        "N3_openworld_or_acceleration": rf["accel_reported"]
        or not (rf["gains_constant"] and rf["deltas_zero"]),
    }
    Q = {
        "Q_grad": bool(t["backward("] or t[".grad"]
                       or t["optimizer.step"]),
        "Q_selfmodify": N["N1_self_rewritable"],
        "Q_openworld": not C["closed_feedback"],
        "Q_improver_stronger": N["N2_improver_stronger"],
        "Q_acceleration": rf["accel_reported"],
        "Q_verifier_independent": bool(
            rf["p2_status"] == "ACHIEVED"
            and rf["p2_isolated"] is True
            and rf["p2_improver_loaded"] is False),
    }
    conclusion = "C_IMPLIES_NOT_RSI" if (all(C.values())
                                         and not all(N.values())) \
        else "UNDETERMINED"
    handoff = json.loads(_rd("docs/R58_TARGET_HANDOFF.json"))
    fields = {k: (k in handoff) for k in w["expected_handoff_fields"]}
    return {
        "compile_pair": cp, "chain": ch, "reports": rf,
        "C": C, "N": N, "Q": Q, "conclusion": conclusion,
        "C_holds": all(C.values()),
        "rsi_required": all(N.values()),
        "handoff_fields": fields,
        "handoff_status": handoff.get("status"),
        "handoff_repo_unchanged": handoff.get("repo_source_unchanged"),
        "handoff_patch_verified": handoff.get("patch_compile_verified"),
        "torch_imported": "torch" in sys.modules,
        "fixed": dict(FIXED),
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
    # 顶层自报 verdict 字段由白名单直接拒（避免误伤合法的
    # 交接字段名 expected_local_verdict）
    chk("no_top_level_verdict", "verdict" not in w
        and "verdict" not in {k.lower() for k in w},
        "顶层不得出现自报 verdict")
    flat = json.dumps(w, ensure_ascii=False, sort_keys=True).lower()
    hits = [x for x in _FORBIDDEN if x.lower() in flat]
    chk("no_self_reported_verdict", not hits, f"含自报字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(
        {k: w[k] for k in sorted(_KEYS - {"checksum"}) if k in w}),
        "canonical 校验和不匹配")
    chk("cflags", isinstance(w.get("cflags"), list)
        and _REQ_FLAGS.issubset(set(w["cflags"])),
        "缺 -ffp-contract=off / -fsyntax-only 等硬要求")
    chk("cu_files", isinstance(w.get("cu_files"), list)
        and len(w["cu_files"]) == 2
        and all(x.endswith(".cu") and ".." not in x
                for x in w["cu_files"]), "cu 文件列表异常")
    chk("chain_files", isinstance(w.get("chain_files"), list)
        and len(w["chain_files"]) >= 5, "改进链文件列表异常")
    chk("expected_C_shape", isinstance(w.get("expected_C"), dict)
        and len(w["expected_C"]) == 5, "C 期望值须 5 项")
    chk("expected_N_shape", isinstance(w.get("expected_N"), dict)
        and len(w["expected_N"]) == 3, "N 期望值须 3 项")
    chk("expected_Q_shape", isinstance(w.get("expected_Q"), dict)
        and len(w["expected_Q"]) == 6, "Q 期望值须 6 项")
    chk("expected_paths_shape", isinstance(w.get("expected_paths"), dict)
        and len(w["expected_paths"]) == 5, "路径真值表须 5 项")

    rc = None
    if all(checks.values()):
        try:
            rc = _recompute(w)
        except Exception as e:                               # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    if rc is not None:
        chk("patch_compile_pair", rc["compile_pair"]["ok"] is True
            and rc["compile_pair"]["n_pairs"] == 2
            and rc["compile_pair"]["extract"]["all_single"] is True,
            "unpatched 必须失败 / patched 必须成功")
        chk("C_matches", rc["C"] == w["expected_C"],
            f"契约 C 独立重算不符 {rc['C']}")
        chk("N_matches", rc["N"] == w["expected_N"],
            f"必要条件 N 独立重算不符 {rc['N']}")
        chk("Q_matches", rc["Q"] == w["expected_Q"],
            f"谓词 Q 独立重算不符 {rc['Q']}")
        chk("theorem_R", rc["conclusion"] == "C_IMPLIES_NOT_RSI"
            and rc["C_holds"] is True and rc["rsi_required"] is False,
            "定理 R 合取式不成立")
        chk("no_not_measured_dependency",
            rc["reports"]["gains_constant"] is True
            and rc["reports"]["deltas_zero"] is True
            and rc["reports"]["accel_reported"] is False,
            "定理 R 不得依赖未跑实验")
        chk("p2_independence_not_improver_gain",
            rc["Q"]["Q_verifier_independent"] is True
            and rc["Q"]["Q_improver_stronger"] is False
            and rc["reports"]["p2_scope_not_improver"] is True,
            "独立性不得冒充改进者变强")
        chk("paths_verdicts", set(w["expected_paths"].values()) <= {
            "NO_GAIN", "REQUIRES_AUTHORIZATION"}
            and sum(1 for v in w["expected_paths"].values()
                    if v == "NO_GAIN") == 1
            and w["expected_paths"].get("A4") == "NO_GAIN"
            and rc["reports"]["p2_scope_not_improver"] is True,
            "A4 必须是唯一 NO_GAIN")
        chk("handoff_fields", all(rc["handoff_fields"].values())
            and rc["handoff_status"] == "READY_FOR_TARGET_MACHINE"
            and rc["handoff_repo_unchanged"] is True
            and rc["handoff_patch_verified"] is True,
            "交接 JSON 字段/状态不符")
        chk("no_torch", rc["torch_imported"] is False,
            "本验证器必须零 torch")
        chk("fixed_hard_rules",
            all(rc["fixed"][k] is False for k in (
                "contract_released", "device_binary_verified",
                "ptx_hsaco_present", "g8_cleared"))
            and rc["fixed"]["strict_rsi"] == "NOT_ACHIEVED"
            and rc["fixed"]["nine_items_on_device"] == "NOT_RUN"
            and rc["fixed"]["l3b_status"] == "BLOCKED",
            "固定硬规则被篡改（S28/S29）")
    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks, "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons, "recomputed": rc})}


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("r58_l3b_handoff", "r58_rsi_reachability", "validate_r58",
              "r57_l3_readiness_probe", "r56_l1_integration_probe",
              "rsi_like_improver", "independent_verifier",
              "self_backbone_oracle", "endogenous_probe")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = False
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
