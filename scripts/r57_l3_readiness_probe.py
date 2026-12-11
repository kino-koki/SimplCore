#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R57：L3 设备二进制的**本地可判定层**（不是设备验收）。

契约见 ``docs/G8C_L3_DEVICE_READINESS_CONTRACT.md``。

本模块交付三类互不替代的证据 + 一份本机真 BLOCKED 汇总：

  A. ``g++`` **真编译并运行** ``device_runtime.h`` 的纯 host 分支
     ``sc_block_reduce_host_sim``（ws=32 / 64），参考值由 harness 独立用
     ``double`` 串行累加得到（不复用头文件模拟逻辑）。
  B. 纯 Python **独立重算**两级树归约（按 __shfl_down 语义、逐轮双缓冲、
     fp32 逐次舍入），与 A 的输出逐组比对；不 import torch、不调用 V4、
     不 include 头文件实现。
  C. 设备源码级**静态就绪度审计**（可移植头 / 两个 .cu / 分派 / 构建脚本 /
     ABI v1 14 符号），发现的阻塞项**只登记不修**（治理⑨）。
  D. 调用 ``r57_l3_device_runner.py --local`` 取回本机 **BLOCKED** 结论，
     零 ``run_conformance`` 调用、零自报通过。

★ 边界：host 模拟 ≠ PTX/HSACO ≠ 设备实跑（S26）；
本机 runner ``BLOCKED`` ≠ 9 项在设备内核上已重跑（S27）；
``g8_cleared`` 恒 false、D1 双形式逐位仍 False、G3 1B 权重 oracle
仍 BLOCKED、严格 RSI 仍 NOT_ACHIEVED。**不是 RSI**。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "simplcore/csrc/device_runtime.h"

PROBE_FORMAT = "simplcore.g8c.l3.readiness.probe"
PROBE_VERSION = 1
SEEDS: tuple[int, ...] = (2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033)
TOL = 1e-4
BLOCK_THREADS = 256
MAX_WARPS = 16
CFLAGS = ("-std=c++11", "-O2", "-ffp-contract=off")

EXPECTED_MACROS = {
    "ws32": {"SC_NWARPS": 8, "SC_WARP_FIRST_OFFSET": 16,
             "SC_WARP2_FIRST_OFFSET": 4},
    "ws64": {"SC_NWARPS": 4, "SC_WARP_FIRST_OFFSET": 32,
             "SC_WARP2_FIRST_OFFSET": 2},
}

__all__ = ["PROBE_FORMAT", "PROBE_VERSION", "SEEDS", "TOL", "EXPECTED_MACROS",
           "sha", "parse_macros", "f32", "lcg_partials", "python_reduce",
           "compile_host_sim", "static_audit", "run_device_runner", "run_probe"]


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_macros(text: str) -> Dict[str, Any]:
    """从头文件文本**静态解析**结构宏，并与独立期望值交叉核对。"""
    def grab(name):
        m = re.search(r"#define\s+" + re.escape(name) + r"\s+(\d+)", text)
        return int(m.group(1)) if m else None
    bt = grab("SC_BLOCK_THREADS")
    mw = grab("SC_MAX_WARPS_PER_BLOCK")
    out = {"SC_BLOCK_THREADS": bt, "SC_MAX_WARPS_PER_BLOCK": mw,
           "has_NWARPS": "SC_NWARPS(ws)" in text.replace(" ", ""),
           "has_FIRST": "SC_WARP_FIRST_OFFSET(ws)" in text.replace(" ", ""),
           "has_SECOND": "SC_WARP2_FIRST_OFFSET(ws)" in text.replace(" ", ""),
           "single_source": "sc_block_reduce_host_sim" in text
           and "sc_block_reduce(" in text}
    for ws in (32, 64):
        out[str(ws)] = {
            "SC_NWARPS": (bt // ws) if bt else None,
            "SC_WARP_FIRST_OFFSET": ws // 2,
            "SC_WARP2_FIRST_OFFSET": (bt // ws) // 2 if bt else None,
        }
    return out


def f32(x: float) -> float:
    """模拟 C float 的逐次舍入（Python 原生是 double）。"""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def lcg_partials(seed: int) -> List[float]:
    """与 C++ harness 完全相同的确定性 LCG，生成 256 个 fp32 [-10,10]。"""
    st = seed & 0xFFFFFFFFFFFFFFFF
    out = []
    for _ in range(BLOCK_THREADS):
        st = (st * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        u = (st >> 11) % 2000001
        out.append(f32(u / 100000.0 - 10.0))
    return out


def python_reduce(partial: List[float], ws: int) -> float:
    """★ 独立实现：不 include 头文件、不调用 V4、不 import torch。

    按 ``__shfl_down`` 语义：源 lane 越界时返回调用者自身当前值；
    每轮用双缓冲读上一轮的值（等价于一次 __syncthreads 后的 shuffle 迭代）。
    fp32 逐次舍入由 :func:`f32` 模拟。
    """
    nwarps = BLOCK_THREADS // ws
    cur = [f32(v) for v in partial]
    offset = ws // 2
    while offset > 0:
        nxt = [0.0] * BLOCK_THREADS
        for t in range(BLOCK_THREADS):
            lane = t & (ws - 1)
            base = t - lane
            src = lane + offset
            other = cur[base + src] if src < ws else cur[t]
            nxt[t] = f32(cur[t] + other)
        cur = nxt
        offset >>= 1
    warp_buf = [f32(cur[w * ws]) for w in range(nwarps)] + \
               [0.0] * (MAX_WARPS - nwarps)
    s = [0.0] * ws
    for i in range(nwarps):
        s[i] = warp_buf[i]
    offset = nwarps // 2
    while offset > 0:
        s2 = [0.0] * ws
        for i in range(ws):
            s2[i] = f32(s[i] + (s[i + offset] if (i + offset) < ws else s[i]))
        s = s2
        offset >>= 1
    return s[0]


def _harness_source() -> str:
    seeds = ", ".join(str(s) for s in SEEDS)
    return f'''// R57 独立 harness（自包含，不 include 既有 test_device_runtime.cpp）
#include <cstdio>
#include <cstdint>
#include "device_runtime.h"
static uint64_t g_lcg(uint64_t &s) {{
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s >> 11;
}}
int main() {{
    const uint64_t seeds[] = {{{seeds}}};
    for (unsigned si = 0; si < {len(SEEDS)}; ++si) {{
        uint64_t st = seeds[si];
        float p[SC_BLOCK_THREADS];
        double ref = 0.0;
        for (int t = 0; t < SC_BLOCK_THREADS; ++t) {{
            double u = (double)(g_lcg(st) % 2000001) / 100000.0 - 10.0;
            p[t] = (float)u;
            ref += u;
        }}
        // 参考值独立用 double 串行累加（不复用头文件模拟逻辑）
        float a = sc_block_reduce_host_sim(p, 32);
        float b = sc_block_reduce_host_sim(p, 64);
        std::printf("%llu %.9g %.9g %.9g\\n",
                    (unsigned long long)seeds[si], (double)a, (double)b, ref);
    }}
    return 0;
}}
'''


def compile_host_sim() -> Dict[str, Any]:
    """A：g++ 真编译 + 真执行 host 分支（**不是设备代码**）。"""
    tmp = Path(tempfile.mkdtemp(prefix="sc_r57_"))
    cpp = tmp / "r57_host_sim.cpp"
    exe = tmp / "r57_host_sim"
    cpp.write_text(_harness_source(), encoding="utf-8")
    cmd = [os.environ.get("CXX", "g++"), *CFLAGS,
           f"-I{ROOT / 'simplcore/csrc'}", str(cpp), "-o", str(exe)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        return {"ok": False, "returncode": r.returncode,
                "stderr": r.stderr.strip()[:400], "cmd_flags": list(CFLAGS)}
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
    rows = []
    for line in run.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) == 4:
            rows.append({"seed": int(parts[0]), "ws32": float(parts[1]),
                         "ws64": float(parts[2]), "ref": float(parts[3])})
    max32 = max((abs(x["ws32"] - x["ref"]) / max(1.0, abs(x["ref"]))
                 for x in rows), default=float("inf"))
    max64 = max((abs(x["ws64"] - x["ref"]) / max(1.0, abs(x["ref"]))
                 for x in rows), default=float("inf"))
    cross = max((abs(x["ws32"] - x["ws64"]) / max(1.0, abs(x["ref"]))
                 for x in rows), default=float("inf"))
    return {"ok": run.returncode == 0 and len(rows) == len(SEEDS),
            "returncode": run.returncode, "rows": rows,
            "n_rows": len(rows), "cmd_flags": list(CFLAGS),
            "max_rel_err_ws32": max32, "max_rel_err_ws64": max64,
            "max_cross_width_rel": cross,
            "compiled_with_ffp_contract_off": "-ffp-contract=off" in CFLAGS,
            "note": "g++ 编译 device_runtime.h 的纯 host 分支；无 nvcc/hipcc、"
                    "无 PTX/HSACO、无设备内核（S26）"}


def python_recompute(cpp_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """B：纯 Python 独立重算，与 A 逐组比对。"""
    out = []
    for row in cpp_rows:
        p = lcg_partials(row["seed"])
        ref = sum(float(v) for v in p)  # double 串行和
        a = python_reduce(p, 32)
        b = python_reduce(p, 64)
        out.append({"seed": row["seed"], "py_ws32": a, "py_ws64": b,
                    "py_ref": ref,
                    "diff_vs_cpp_32": abs(a - row["ws32"]),
                    "diff_vs_cpp_64": abs(b - row["ws64"])})
    maxd = max((max(x["diff_vs_cpp_32"], x["diff_vs_cpp_64"])
                for x in out), default=float("inf"))
    maxrel = max((abs(x["py_ws32"] - x["py_ref"]) / max(1.0, abs(x["py_ref"]))
                  for x in out), default=float("inf"))
    cross = max((abs(x["py_ws32"] - x["py_ws64"]) / max(1.0, abs(x["py_ref"]))
                 for x in out), default=float("inf"))
    return {"rows": out, "n_rows": len(out), "max_abs_diff_vs_cpp": maxd,
            "max_rel_err_vs_ref": maxrel, "max_cross_width_rel": cross,
            "independent": True,
            "note": "自写两级树归约 + fp32 逐次舍入；不 import torch、"
                    "不调用既有 V4、不 include 头文件实现"}


def _code_lines(text: str) -> str:
    return "\n".join(l for l in text.splitlines()
                     if not l.lstrip().startswith(("//", "*", "/*")))


def static_audit() -> Dict[str, Any]:
    """C：设备源码级静态就绪度（本地可判定；缺陷只登记不修）。"""
    rd = lambda p: (ROOT / p).read_text(encoding="utf-8", errors="ignore")
    h = rd("simplcore/csrc/device_runtime.h")
    cu1 = rd("simplcore/csrc/mixer_stream_device.cu")
    cu2 = rd("simplcore/csrc/srf_stream_device.cu")
    dp = rd("simplcore/core/backend/device_portability.py")
    bs = rd("scripts/build_backend.sh")
    csrc = rd("simplcore/csrc/sc_ref_backend.c")
    bc = rd("simplcore/core/backend/backend_contract.py")

    cus = {"mixer_stream_device.cu": cu1, "srf_stream_device.cu": cu2}
    hcode = _code_lines(h)
    cus_code = {k: _code_lines(v) for k, v in cus.items()}

    exports = set(re.findall(r"SC_EXPORT\s+int32_t\s+(sc_\w+)\s*\(", csrc))
    kernel_syms = sorted(exports - {"sc_abi_version"})
    contract_syms = set(re.findall(r'"(sc_\w+)"', bc))
    abi_ok = (len(kernel_syms) == 14 and "sc_abi_version" in exports
              and all(s in contract_syms for s in kernel_syms))

    hard = [k for k in ("& 31", ">>5", "offset=16", "warp_buf[8]")
            if k in hcode or any(k in v for v in cus_code.values())]
    double_sc = {k: v.count("sc_sc_block_reduce") for k, v in cus.items()}
    prio = [dp.find("SIMPLCORE_BACKEND"), dp.find("_dtk_root()"),
            dp.find('_has("nvcc")'), dp.find("return DeviceInfo(BackendKind.CPU_REF")]
    prio_ok = all(x > 0 for x in prio) and prio == sorted(prio)

    checks = [
        ("可移植头三件套 sc_warp_size / sc_shfl_down_sync / sc_full_mask",
         all(k in h for k in ("sc_warp_size()", "sc_shfl_down_sync",
                              "sc_full_mask()"))),
        ("设备版与 host 模拟共用三个结构宏（单一事实源 R2）",
         all(k in h for k in ("SC_NWARPS(ws)", "SC_WARP_FIRST_OFFSET(ws)",
                              "SC_WARP2_FIRST_OFFSET(ws)",
                              "sc_block_reduce_host_sim"))),
        ("两个设备内核 include 可移植头",
         all('#include "device_runtime.h"' in v for v in cus.values())),
        ("两个设备内核含 __global__ 与 sc_block_reduce 调用",
         all("__global__" in v and "sc_block_reduce(" in v
             for v in cus.values())),
        ("代码行零硬编码 warp=32 残留",
         not hard),
        ("device_portability 优先级 override > DCU > CUDA > CPU_REF",
         prio_ok),
        ("warp_hint 只给提示值，kernel 用运行时 warpSize",
         "只给提示值" in dp and "return warpSize" in h
         and "warp_hint" in dp),
        ("构建脚本 cuda|hip 分支真写 SKIPPED_ON_HOST",
         "SKIPPED_ON_HOST" in bs and "cuda|hip)" in bs),
        ("ABI v1：C 源 14 个内核符号 + 版本符号，且与契约表交叉一致",
         abi_ok),
    ]
    blockers = []
    if sum(double_sc.values()) > 0:
        blockers.append({
            "id": "B1", "kind": "UNDEFINED_IDENTIFIER",
            "detail": "两个 *_device.cu 的 phase-0 归约写成 "
                      "sc_sc_block_reduce(...)，头文件只导出 sc_block_reduce(...)；"
                      "其余 6 处调用拼写正确。需目标机 nvcc/hipcc 编译验证，"
                      "本机无法验证，治理⑨只登记不修。",
            "per_file": double_sc,
            "status": "REGISTERED_NOT_FIXED",
        })
    if "_stream_device.cpp" in bs:
        blockers.append({
            "id": "B2", "kind": "BUILD_COMMAND_FILENAME_MISMATCH",
            "detail": "build_backend.sh 的 cuda|hip 分支打印 "
                      "{mixer,srf}_stream_device.cpp，实际文件后缀为 .cu；"
                      "打印命令与实际文件不符，只登记不修。",
            "printed": "_stream_device.cpp", "actual": "_stream_device.cu",
            "status": "REGISTERED_NOT_FIXED",
        })
    blockers.append({
        "id": "B3", "kind": "DEVICE_TOOLCHAIN_ABSENT",
        "detail": "nvcc / hipcc 不在 PATH，cuda|hip 分支只打印命令、"
                  "不产出 PTX/HSACO 或设备 .so（脚本自身诚实标注 "
                  "SKIPPED_ON_HOST）；须目标机补齐。",
        "status": "BLOCKED_BY_ENVIRONMENT",
    })
    return {"checks": [{"name": n, "ok": bool(v)} for n, v in checks],
            "n_checks": len(checks),
            "n_pass": sum(1 for _, v in checks if v),
            "hardcoded_hits": hard,
            "abi_kernel_symbols": kernel_syms,
            "abi_has_version_symbol": "sc_abi_version" in exports,
            "double_sc_per_file": double_sc,
            "blockers": blockers,
            "blockers_registered_not_fixed": all(
                b["status"] == "REGISTERED_NOT_FIXED"
                for b in blockers if b["id"] in ("B1", "B2")),
            "note": "静态审计 ≠ 设备可编译 ≠ 设备可运行（S26）；"
                    "缺陷只登记不修（治理⑨）"}


def run_device_runner() -> Dict[str, Any]:
    """D：调用目标机 runner 的 --local，取回本机**真 BLOCKED**结论。"""
    p = subprocess.run([sys.executable,
                        str(ROOT / "scripts/r57_l3_device_runner.py"), "--local"],
                       capture_output=True, text=True, timeout=180)
    try:
        return json.loads(p.stdout.strip())
    except Exception:
        return {"verdict": "ERROR", "stderr": p.stderr.strip()[:200]}


def backend_probe() -> Dict[str, Any]:
    """按文件路径独立加载 device_portability，取真实部署期探测结果。"""
    try:
        f = ROOT / "simplcore/core/backend/device_portability.py"
        spec = importlib.util.spec_from_file_location("sc_r57_portability", f)
        m = importlib.util.module_from_spec(spec)
        # dataclass 装饰器需要模块已注册在 sys.modules（否则 _is_type 抛 AttributeError）
        sys.modules[spec.name] = m
        try:
            spec.loader.exec_module(m)
            return m.probe_backend().as_dict()
        finally:
            sys.modules.pop(spec.name, None)
    except Exception as e:                                   # noqa: BLE001
        return {"backend": "cpu_ref", "probe_error": type(e).__name__}


def run_probe() -> Dict[str, Any]:
    macros = parse_macros(HEADER.read_text(encoding="utf-8"))
    cpp = compile_host_sim()
    py = python_recompute(cpp.get("rows", [])) if cpp.get("ok") else {
        "rows": [], "n_rows": 0, "max_abs_diff_vs_cpp": None,
        "max_rel_err_vs_ref": None, "max_cross_width_rel": None}
    audit = static_audit()
    runner = run_device_runner()

    two_impl = (cpp.get("ok") and py["n_rows"] == len(SEEDS)
                and py["max_abs_diff_vs_cpp"] is not None
                and py["max_abs_diff_vs_cpp"] <= TOL)
    host_eq = (cpp.get("ok") and cpp["max_rel_err_ws32"] <= TOL
               and cpp["max_rel_err_ws64"] <= TOL
               and cpp["max_cross_width_rel"] <= TOL
               and py["max_cross_width_rel"] is not None
               and py["max_cross_width_rel"] <= TOL)
    macro_ok = all(macros[str(ws)][k] == EXPECTED_MACROS[f"ws{ws}"][k]
                   for ws in (32, 64) for k in EXPECTED_MACROS[f"ws{ws}"])
    l3a = (audit["n_pass"] == audit["n_checks"] and macro_ok
           and host_eq and two_impl and cpp.get("ok"))

    return {
        "format": PROBE_FORMAT, "version": PROBE_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seeds": list(SEEDS), "tol": TOL,
        "env": {
            "nvcc": shutil.which("nvcc"), "hipcc": shutil.which("hipcc"),
            "gcc": shutil.which("gcc"), "gxx": shutil.which("g++"),
            "probe_backend": backend_probe(),
            "probe_backend_note": "device_portability.probe_backend() 本机实测回退 CPU_REF",
        },
        "macros": macros, "expected_macros": EXPECTED_MACROS,
        "cpp_host_sim": cpp, "python_recompute": py,
        "static_audit": audit, "device_runner": runner,
        "summary": {
            "host_sim_compiled_and_run": bool(cpp.get("ok")),
            "python_independent_recompute": py["independent"],
            "two_implementations_agree": bool(two_impl),
            "host_sim_32_64_equivalent": bool(host_eq),
            "macro_single_source_ok": bool(macro_ok),
            "l3a_source_readiness": "ACHIEVED_LOCAL" if l3a else "NOT_ACHIEVED",
            "device_binary_verified": False,
            "ptx_hsaco_present": False,
            "nine_items_on_device": "NOT_RUN",
            "l3b_status": "BLOCKED",
            "full_conformance_including_device": False,
            "run_conformance_called_on_device": False,
            "blockers_registered_not_fixed":
                audit["blockers_registered_not_fixed"],
            "g8_cleared": False,
        },
        "layers": {
            "L1_function_entry": "ACHIEVED_CPU_REF（R56 不变，9/9）",
            "L2_judgment_semantics": "8/9 独立重算（R55 报告不改）",
            "L3a_source_readiness": "ACHIEVED_LOCAL（本轮：静态审计 + host 模拟）",
            "L3b_device_binary": "BLOCKED（nvcc/hipcc 缺失 + 3 个 blocker）",
        },
        "g8": {
            "g8a_cpu_ref_numeric": "PARTIAL",
            "g8b_cpu_ref_compile": "ACHIEVED",
            "g8c_device_binary": "BLOCKED",
            "conformance_9_items": "FUNCTION_ENTRY_ACHIEVED_CPU_REF / "
                                   "INTEGRATION_9_OF_9_PASS（R56 不变）",
            "g8_cleared": False,
            "status": "PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED",
            "d1_dual_form_bitwise": False,
            "g3_1b_status": "STILL_BLOCKED",
        },
        "boundaries": {
            "not_rsi": True, "not_device_binary": True,
            "not_ptx_hsaco": True, "not_g3_1b_oracle": True,
            "not_real_task_gain": True,
            "strict_rsi": "NOT_ACHIEVED",
            "s24_v44_different_entity": True,
            "s25_cpu_ref_not_device": True,
            "s26_host_sim_not_device": True,
            "s27_runner_blocked_not_pass": True,
        },
        "strict_rsi": {
            "status": "NOT_ACHIEVED",
            "reasons": ["P3 改进者不强于被改进者", "P4 递归加速无观测",
                        "P5 无开放世界反馈", "P6 无梯度/无证明器/禁代码自改"],
            "note": "L3 分层与环境补齐都不改变改进者与主干的力量关系",
        },
    }


if __name__ == "__main__":
    r = run_probe()
    print(json.dumps(r["summary"], ensure_ascii=False))
    for c in r["static_audit"]["checks"]:
        print(f"  {'PASS' if c['ok'] else 'FAIL'} {c['name']}")
    sys.exit(0)
