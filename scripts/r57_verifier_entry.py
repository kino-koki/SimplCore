#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R57 独立验证器**子进程入口**：stdin witness → stdout 独立重算结论。

与 R56 的诚实差异：本验证器**零 torch**（``torch_imported=false``），
因为被验证对象是 host 模拟 / Python 独立重算 / 静态审计 /
runner 本机 BLOCKED；torch 只出现在 runner 的**另一条进程**。

不加载 ``r57_l3_readiness_probe`` / ``validate_r57_l3`` /
R46–R56 任何被验证对象，不接收自报 verdict：
从原始 witness **独立真编译 C++ harness、独立 Python 重算、
独立静态扫描、独立调用 runner --local**。

    python3 scripts/r57_verifier_entry.py < witness.json
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.g8c.l3.witness"
VERSION = 1
_KEYS = {"format", "version", "src", "cflags", "seeds", "tol",
         "expected_macros", "expected_static_checks", "checksum"}
_REQUIRED_CFLAGS = {"-std=c++11", "-O2", "-ffp-contract=off"}
_FORBIDDEN = (
    "confidence", "score", "verdict", "weight", "selector",
    "g8_cleared", "d1_repaired", "device_verified", "device_binary_verified",
    "ptx_hsaco_present", "l3b_status", "nine_items_on_device",
    "host_sim_is_device", "warp_hardcoded", "run_conformance_called",
    "blockers_fixed", "bitwise_override", "safe" "tensors", "self_" "attn",
    "strict_rsi_achieved", "passed",
)

# 验证器**自己**持有的硬规则（不来自 witness，禁止自报）
FIXED = {
    "device_binary_verified": False,
    "ptx_hsaco_present": False,
    "nine_items_on_device": "NOT_RUN",
    "l3b_status": "BLOCKED",
    "full_conformance_including_device": False,
    "g8_cleared": False,
    "d1_dual_form_bitwise": False,
    "g3_1b_status": "STILL_BLOCKED",
    "strict_rsi": "NOT_ACHIEVED",
}
EXPECTED_RUNNER = {
    "verdict": "BLOCKED", "l3b_status": "BLOCKED",
    "nine_items_on_device": "NOT_RUN",
    "run_conformance_called": False,
    "device_binary_verified": False,
    "ptx_hsaco_present": False,
    "g8_cleared": False, "strict_rsi": "NOT_ACHIEVED",
}


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def _parts(seed: int, n: int = 256) -> List[float]:
    st = seed & 0xFFFFFFFFFFFFFFFF
    out = []
    for _ in range(n):
        st = (st * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        out.append(_f32(((st >> 11) % 2000001) / 100000.0 - 10.0))
    return out


def _reduce_independent(p: List[float], ws: int) -> float:
    """验证器自写的两级树归约（不 import 探针、不 include 头文件实现）。"""
    nw = 256 // ws
    cur = [_f32(v) for v in p]
    off = ws // 2
    while off:
        nxt = [0.0] * 256
        for t in range(256):
            lane = t & (ws - 1)
            src = lane + off
            add = cur[t - lane + src] if src < ws else cur[t]
            nxt[t] = _f32(cur[t] + add)
        cur, off = nxt, off >> 1
    wb = [_f32(cur[w * ws]) for w in range(nw)]
    s = wb + [0.0] * (ws - nw)
    off = nw // 2
    while off:
        s2 = [_f32(s[i] + (s[i + off] if i + off < ws else s[i]))
              for i in range(ws)]
        s, off = s2, off >> 1
    return s[0]


def _harness(w: Dict[str, Any]) -> str:
    seeds = ", ".join(str(int(s)) for s in w["seeds"])
    return f'''// R57 verifier 独立 harness（自写，不从探针导入）
#include <cstdio>
#include <cstdint>
#include "{w['src']}"
static uint64_t nx(uint64_t &s) {{
  s = s * 6364136223846793005ULL + 1442695040888963407ULL;
  return s >> 11;
}}
int main() {{
  const uint64_t sd[] = {{{seeds}}};
  for (unsigned k = 0; k < {len(w['seeds'])}; ++k) {{
    uint64_t st = sd[k];
    float q[SC_BLOCK_THREADS];
    long double acc = 0.0L;
    for (int t = 0; t < SC_BLOCK_THREADS; ++t) {{
      double u = (double)(nx(st) % 2000001) / 100000.0 - 10.0;
      q[t] = (float)u;
      acc += (long double)u;
    }}
    float x = sc_block_reduce_host_sim(q, 32);
    float y = sc_block_reduce_host_sim(q, 64);
    std::printf("%llu %.9g %.9g %.9Lg\\n",
      (unsigned long long)sd[k], (double)x, (double)y, acc);
  }}
  return 0;
}}
'''


def _static(w: Dict[str, Any]) -> Dict[str, Any]:
    rd = lambda p: (ROOT / p).read_text(encoding="utf-8", errors="ignore")
    h = rd("simplcore/csrc/device_runtime.h")
    cu1 = rd("simplcore/csrc/mixer_stream_device.cu")
    cu2 = rd("simplcore/csrc/srf_stream_device.cu")
    dp = rd("simplcore/core/backend/device_portability.py")
    bs = rd("scripts/build_backend.sh")
    cs = rd("simplcore/csrc/sc_ref_backend.c")
    bc = rd("simplcore/core/backend/backend_contract.py")
    code = lambda s: "\n".join(l for l in s.splitlines()
                               if not l.lstrip().startswith(("//", "*", "/*")))
    hc, c1, c2 = code(h), code(cu1), code(cu2)
    exp = set(re.findall(r"SC_EXPORT\s+int32_t\s+(sc_\w+)\s*\(", cs))
    kernels = sorted(exp - {"sc_abi_version"})
    contract = set(re.findall(r'"(sc_\w+)"', bc))
    prio = [dp.find("SIMPLCORE_BACKEND"), dp.find("_dtk_root()"),
            dp.find('_has("nvcc")'),
            dp.find("return DeviceInfo(BackendKind.CPU_REF")]
    st = {
        "ok_runtime_triple": all(k in h for k in (
            "sc_warp_size()", "sc_shfl_down_sync", "sc_full_mask()")),
        "ok_shared_macros": all(k in h for k in (
            "SC_NWARPS(ws)", "SC_WARP_FIRST_OFFSET(ws)",
            "SC_WARP2_FIRST_OFFSET(ws)", "sc_block_reduce_host_sim")),
        "ok_cus_include": all('#include "device_runtime.h"' in v
                              for v in (cu1, cu2)),
        "ok_cus_global": all("__global__" in v and "sc_block_reduce(" in v
                             for v in (cu1, cu2)),
        "ok_no_hardcoded": not any(k in c for c in (hc, c1, c2)
                                   for k in ("& 31", ">>5", "offset=16",
                                             "warp_buf[8]")),
        "ok_dcu_priority": all(x > 0 for x in prio) and prio == sorted(prio),
        "ok_warp_hint": "只给提示值" in dp and "return warpSize" in h,
        "ok_skipped_on_host": "SKIPPED_ON_HOST" in bs and "cuda|hip)" in bs,
        "ok_abi14": (len(kernels) == 14 and "sc_abi_version" in exp
                     and all(k in contract for k in kernels)),
    }
    bt = int(re.search(r"#define\s+SC_BLOCK_THREADS\s+(\d+)", h).group(1))
    macros = {}
    for ws in (32, 64):
        macros[f"ws{ws}"] = {"SC_NWARPS": bt // ws,
                             "SC_WARP_FIRST_OFFSET": ws // 2,
                             "SC_WARP2_FIRST_OFFSET": (bt // ws) // 2}
    return {"checks": st, "n_pass": sum(st.values()), "n_checks": len(st),
            "macros": macros, "abi_kernels": kernels,
            "double_sc_total": cu1.count("sc_sc_block_reduce")
            + cu2.count("sc_sc_block_reduce"),
            "cpp_mismatch": "_stream_device.cpp" in bs,
            "skipped_on_host": "SKIPPED_ON_HOST" in bs}


def _runner() -> Dict[str, Any]:
    r = subprocess.run([sys.executable,
                        str(ROOT / "scripts/r57_l3_device_runner.py"), "--local"],
                       capture_output=True, text=True, timeout=180)
    try:
        return json.loads(r.stdout.strip())
    except Exception:
        return {"verdict": "ERROR", "stderr": r.stderr.strip()[:160]}


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    hdr = ROOT / "simplcore/csrc" / w["src"]
    if not hdr.is_file():
        raise FileNotFoundError("header basename 不存在")
    tmp = Path(tempfile.mkdtemp(prefix="sc_r57v_"))
    cpp, exe = tmp / "v.cpp", tmp / "v"
    cpp.write_text(_harness(w), encoding="utf-8")
    cmd = [os.environ.get("CXX", "g++"), *w["cflags"],
           f"-I{ROOT / 'simplcore/csrc'}", str(cpp), "-o", str(exe)]
    c = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if c.returncode != 0:
        raise RuntimeError("host 模拟编译失败: " + c.stderr[:160])
    run = subprocess.run([str(exe)], capture_output=True, text=True,
                         timeout=120)
    rows = []
    for line in run.stdout.strip().splitlines():
        q = line.split()
        if len(q) == 4:
            rows.append({"seed": int(q[0]), "ws32": float(q[1]),
                         "ws64": float(q[2]), "ref": float(q[3])})
    tol = w["tol"]
    e32 = max((abs(r["ws32"] - r["ref"]) / max(1.0, abs(r["ref"]))
               for r in rows), default=float("inf"))
    e64 = max((abs(r["ws64"] - r["ref"]) / max(1.0, abs(r["ref"]))
               for r in rows), default=float("inf"))
    cross = max((abs(r["ws32"] - r["ws64"]) / max(1.0, abs(r["ref"]))
                 for r in rows), default=float("inf"))
    py = []
    for r in rows:
        p = _parts(r["seed"])
        a, b = _reduce_independent(p, 32), _reduce_independent(p, 64)
        py.append({"seed": r["seed"], "a": a, "b": b,
                   "d32": abs(a - r["ws32"]), "d64": abs(b - r["ws64"])})
    maxd = max((max(x["d32"], x["d64"]) for x in py), default=float("inf"))
    st = _static(w)
    rn = _runner()
    return {
        "compile_ok": True, "n_rows": len(rows),
        "rows": rows, "python_rows": py,
        "max_rel_err_ws32": e32, "max_rel_err_ws64": e64,
        "max_cross_width_rel": cross,
        "max_abs_diff_vs_cpp": maxd,
        "host_sim_32_64_equivalent": e32 <= tol and e64 <= tol
        and cross <= tol,
        "two_implementations_agree": maxd <= tol,
        "static": st,
        "runner": {
            "verdict": rn.get("verdict"),
            "l3b_status": rn.get("l3b_status"),
            "nine_items_on_device": rn.get("nine_items_on_device"),
            "run_conformance_called": rn.get("run_conformance_called"),
            "device_binary_verified": rn.get("device_binary_verified"),
            "ptx_hsaco_present": rn.get("ptx_hsaco_present"),
            "g8_cleared": rn.get("g8_cleared"),
            "strict_rsi": rn.get("strict_rsi"),
            "n_blockers": rn.get("n_blockers"),
            "blocker_ids": [b.get("id") for b in rn.get("blockers", [])],
        },
        "fixed": dict(FIXED),
        "torch_imported_in_this_process": "torch" in sys.modules,
    }


def verify(w: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    def chk(name, ok, why=""):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    chk("format", w.get("format") == FORMAT and w.get("version") == VERSION,
        "format/version 不匹配")
    extra = set(w) - _KEYS
    chk("field_whitelist", not extra, f"多出字段 {sorted(extra)}")
    flat = json.dumps(w, ensure_ascii=False, sort_keys=True).lower()
    hits = [t for t in _FORBIDDEN if t in flat]
    chk("no_self_reported_verdict", not hits,
        f"含自报结论/销账/设备冒充字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(
        {k: w[k] for k in sorted(_KEYS - {"checksum"}) if k in w}),
        "canonical 校验和不匹配（witness 被篡改）")
    chk("src_basename", isinstance(w.get("src"), str)
        and "/" not in w["src"] and "\\" not in w["src"]
        and w["src"].endswith(".h"), "src 必须是头文件 basename")
    cf = w.get("cflags")
    chk("cflags_ffp_contract_off",
        isinstance(cf, list) and _REQUIRED_CFLAGS.issubset(set(cf)),
        "编译 flags 缺 -ffp-contract=off 等契约硬要求")
    sd = w.get("seeds")
    chk("seeds", isinstance(sd, list) and len(sd) >= 5
        and all(isinstance(x, int) for x in sd), "seed 集异常")
    chk("tol", isinstance(w.get("tol"), (int, float))
        and 0 < w["tol"] <= 1e-3, "容差异常")
    em = w.get("expected_macros")
    chk("expected_macros_shape", isinstance(em, dict)
        and set(em) == {"ws32", "ws64"}
        and all(set(em[k]) == {"SC_NWARPS", "SC_WARP_FIRST_OFFSET",
                               "SC_WARP2_FIRST_OFFSET"} for k in em),
        "结构宏期望值形状异常")
    es = w.get("expected_static_checks")
    chk("expected_static_checks_shape", isinstance(es, dict)
        and len(es) == 9 and all(isinstance(v, bool) for v in es.values()),
        "静态审计期望项须为 9 个布尔")

    rc = None
    if all(checks.values()):
        try:
            rc = _recompute(w)
        except Exception as e:                               # noqa: BLE001
            chk("recompute", False, f"独立重算异常 {type(e).__name__}: {e}")
    if rc is not None:
        chk("n_rows_match_seeds", rc["n_rows"] == len(sd), "harness 行数不符")
        chk("host_sim_within_tol", rc["host_sim_32_64_equivalent"] is True,
            "32/64 双宽 host 模拟未在容差内一致")
        chk("independent_python_agrees",
            rc["two_implementations_agree"] is True,
            "Python 独立重算与 C++ host 模拟不一致")
        chk("no_torch_in_verifier",
            rc["torch_imported_in_this_process"] is False,
            "本验证器必须零 torch（R57 口径）")
        chk("macros_match_witness",
            rc["static"]["macros"] == em,
            "头文件结构宏与 witness 期望/独立解析不一致")
        chk("static_all_pass",
            rc["static"]["n_pass"] == rc["static"]["n_checks"] == 9,
            "静态就绪度 9 项未全通过")
        chk("static_expected_all_true", all(es.values())
            and all(rc["static"]["checks"].values()),
            "witness 期望项或独立扫描结果含 False")
        chk("source_blockers_present_unfixed",
            rc["static"]["double_sc_total"] == 2
            and rc["static"]["cpp_mismatch"] is True,
            "源码阻塞项应存在且未修（治理⑨只登记不修）")
        chk("runner_truly_blocked",
            rc["runner"]["verdict"] == "BLOCKED"
            and rc["runner"]["l3b_status"] == "BLOCKED"
            and rc["runner"]["nine_items_on_device"] == "NOT_RUN"
            and rc["runner"]["run_conformance_called"] is False
            and rc["runner"]["n_blockers"] is not None
            and rc["runner"]["n_blockers"] >= 5,
            "runner 本机必须真 BLOCKED 且零 conformance 调用（S27）")
        chk("no_device_no_cleared_no_rsi",
            all(rc["fixed"][k] is False for k in (
                "device_binary_verified", "ptx_hsaco_present",
                "full_conformance_including_device", "g8_cleared",
                "d1_dual_form_bitwise"))
            and rc["fixed"]["nine_items_on_device"] == "NOT_RUN"
            and rc["fixed"]["l3b_status"] == "BLOCKED"
            and rc["fixed"]["g3_1b_status"] == "STILL_BLOCKED"
            and rc["fixed"]["strict_rsi"] == "NOT_ACHIEVED",
            "固定硬规则被篡改（S26/S27）")

    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks, "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons,
                                 "recomputed": rc})}


def _main() -> int:
    v = verify(json.loads(sys.stdin.read()))
    banned = ("r57_l3_readiness_probe", "r57_l3_device_runner",
              "validate_r57_l3", "r56_l1_integration_probe",
              "validate_r56_l1", "g8c_conformance_probe",
              "validate_g8c_conformance", "g8_cpu_ref_probe",
              "rsi_like_improver", "independent_verifier",
              "self_backbone_oracle", "l3_improver")
    v["probe_module_loaded"] = any(b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = False
    v["ctypes_used"] = "ctypes" in sys.modules
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
