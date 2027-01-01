#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""G3 · 零贡献不变量的 **logits 逐位 oracle** 可复跑协议。

⚠️ **本脚本默认不允许在沙盒里"跑通"**：真正的 oracle 需要 torch +
transformers + safetensors + 2.013 GiB 权重。沙盒缺 torch、磁盘仅 436 MiB
可用（沿挂载点祖先链 `df -B1` 取最保守值；clone 子目录会谎报 1 PiB），
**物理上装不下**。所以本脚本有三种模式，判据互不冒充：

    python3 scripts/oracle_logits_bitwise.py --status
        打印环境能力与 G3 状态；不改任何结论。

    python3 scripts/oracle_logits_bitwise.py --self-test
        纯 numpy 验**判定器本身**（正例 + 4 类负例）。验的是「比较逻辑能
        正确区分」，**不是** 1B 模型 logits。输出 scope 字段明写这一点。

    python3 scripts/oracle_logits_bitwise.py --run \
        --weights /path/to/MiniCPM5-1B-TS2SC --device cuda:0
        目标机真跑。缺依赖/缺权重即非零退出并写 machine-readable 失败记录，
        **绝不降级成模拟数据后报绿**。

判据（目标机）::

    y_off = T(x)                      # master=0 / 全关 / early-return
    y_on  = T(x) + 1[master]*Σ s_f Δ_f(x)
    I0: bitwise(y_off, T(x)) == True 且 NOT bitwise(y_off, y_on)（当 Δ≠0）

三层证据不得互相冒充（见 docs/G3_LOGITS_ORACLE_PROTOCOL.md）：
  E1 权重字节级 COPY 219/219      —— 仓库已宣称，不是 logits
  E2 结构律 y ≡ T(x)（early-return）—— 仓库 SWITCH_LAW.md 已写，不是实测 logits
  E3 真实 logits 逐位              —— 本脚本 --run，目标机，**当前未做**

架构错配警告：MiniCPM5-1B-TS2SC 的 219 张量里 96 个是
``self_attn.*``（attention-based teacher）；SimplCore 是**无注意力**主干。
本脚本验的是「TS2SC 融合臂零贡献」，**不能**冒充「SimplCore 主干零贡献」。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_INDEX_TOTAL_SIZE = 2_161_265_664   # 来自 index.json metadata（2.013 GiB）
WEIGHT_TENSOR_COUNT = 219
SELF_ATTN_TENSOR_COUNT = 96
UPSTREAM_REPO = "kino-koki/MiniCPM5-1B-TS2SC"
UPSTREAM_INDEX_SHA256 = ""  # --run 时按实际文件算，不作为预置结论


# ---------------------------------------------------------------------------
# 判定器：真正的「逐位」，比 np.array_equal 与 torch.equal 都更严
# ---------------------------------------------------------------------------
def bitwise_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """shape + dtype + 原始字节逐位一致。

    与 ``np.array_equal`` 的差异：区分 ``-0.0`` / ``+0.0``，且不把 NaN
    当"相等"（torch.equal 对 NaN 也返回 False）。与 ``torch.equal`` 的差异：
    torch.equal 允许 dtype 不同时抛错/隐式比较；这里把 dtype 也算进去。
    """
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        return False
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return a.tobytes() == b.tobytes()


def compare_logits(y_off: np.ndarray, y_ref: np.ndarray) -> Dict[str, Any]:
    """完整判定报告（目标机与自检共用同一份逻辑）。"""
    bw = bitwise_equal(y_off, y_ref)
    return {
        "bitwise": bool(bw),
        "shape": list(y_off.shape),
        "dtype": str(y_off.dtype),
        "sha256_off": hashlib.sha256(np.ascontiguousarray(y_off).tobytes()).hexdigest(),
        "sha256_ref": hashlib.sha256(np.ascontiguousarray(y_ref).tobytes()).hexdigest(),
        "array_equal": bool(np.array_equal(y_off, y_ref)),
        "max_abs_diff": float(np.max(np.abs(y_off.astype("float64")
                                            - y_ref.astype("float64"))))
                        if y_off.shape == y_ref.shape else None,
        # 目标机上另算 torch.equal；NaN 场景下与 bitwise 会分歧，两者都要求通过
        "note": "torch.equal 另测；NaN / -0.0 场景以 bitwise 为准",
    }


def digest_report(rep: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(rep, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 环境能力（真实探测，不猜）
# ---------------------------------------------------------------------------
def probe_environment() -> Dict[str, Any]:
    mods = {}
    for m in ("torch", "transformers", "safetensors", "huggingface_hub"):
        try:
            mods[m] = bool(importlib.util.find_spec(m))
        except Exception:
            mods[m] = False
    # 跨挂载点保守配额探测。沙盒实测：工作区根是 500 MiB 配额挂载（df 报约 457 MiB 可用），但 clone 子目录落在
    # 另一个 1 PiB 的虚拟挂载上，三个 API 会**一致地谎报**。只探脚本目录会
    # 把「装不下 2.013 GiB 权重」误判成「装得下」，--run 的硬闸门形同虚设。
    # 故沿 ROOT 的祖先链逐层 df，取所有样本的最小值，并如实记录全部样本。
    samples: Dict[str, int] = {}
    cur = Path(ROOT).resolve()
    # 结果要能入库公开复核，因此 key 只记层级编号，不写本机绝对路径。
    for level, pth in enumerate([cur] + list(cur.parents)):
        try:
            lines = subprocess.run(["df", "-B1", str(pth)], capture_output=True,
                                   text=True, timeout=10).stdout.strip().splitlines()
            if len(lines) >= 2:
                samples[f"df:L{level}"] = int(lines[1].split()[3])
        except Exception:
            pass
        if str(pth) == "/":
            break
    try:
        samples["shutil:root"] = shutil.disk_usage(str(cur)).free
        st = os.statvfs(str(cur))
        samples["statvfs:root"] = st.f_bavail * st.f_frsize
    except Exception:
        pass
    free = min(samples.values()) if samples else 0
    disagree = len(set(samples.values())) > 1
    return {
        "python": sys.version.split()[0],
        "modules": mods,
        "disk_free_bytes": free,
        "disk_free_gib": round(free / 1024 ** 3, 3),
        "disk_sources_bytes": samples,
        "disk_sources_disagree": bool(disagree),
        "disk_source_used": "min(df 祖先链 + shutil + statvfs) 最保守值",
        "weight_total_bytes": WEIGHT_INDEX_TOTAL_SIZE,
        "weight_total_gib": round(WEIGHT_INDEX_TOTAL_SIZE / 1024 ** 3, 3),
        "disk_can_hold_weights": free >= WEIGHT_INDEX_TOTAL_SIZE,
        "weight_tensor_count": WEIGHT_TENSOR_COUNT,
        "self_attn_tensor_count": SELF_ATTN_TENSOR_COUNT,
        "g3_status": "protocol_delivered / logits_unverified",
    }


def can_run() -> bool:
    e = probe_environment()
    return (all(e["modules"].values()) and e["disk_can_hold_weights"])


# ---------------------------------------------------------------------------
# 判定器自检：验「比较逻辑」，不验模型
# ---------------------------------------------------------------------------
def self_test() -> Dict[str, Any]:
    """正例 + 4 类负例。负例是防「恒真假胜」的核心。"""
    base = np.array([[0.1, -0.2, 0.3], [1.5, 2.5, -3.5]], dtype=np.float32)
    cases = []

    # 正例：完全相同的副本
    same = base.copy()
    cases.append(("正例：逐字节相同", bitwise_equal(base, same), True,
                  compare_logits(base, same)))

    # 负例 1：1 ULP fp32 扰动（必须判 False）
    ulp = base.copy(); ulp[0, 0] = np.nextafter(ulp[0, 0], np.float32(1.0))
    cases.append(("负例1：1 ULP fp32 差异", bitwise_equal(base, ulp), False,
                  compare_logits(base, ulp)))

    # 负例 2：-0.0 vs +0.0（array_equal 会说 True，逐位必须 False）
    zero = np.array([0.0, -0.0], dtype=np.float32)
    negz = np.array([-0.0, 0.0], dtype=np.float32)
    cases.append(("负例2：-0.0/+0.0 位模式不同", bitwise_equal(zero, negz), False,
                  compare_logits(zero, negz)))

    # 负例 3：shape 不同
    cases.append(("负例3：shape 不同", bitwise_equal(base, base[:1]), False, None))

    # 负例 4：dtype 不同但数值可比较
    f16 = base.astype(np.float16)
    cases.append(("负例4：dtype 不同", bitwise_equal(base, f16), False, None))

    # 记录 array_equal 的宽松性（说明为什么必须用 tobytes）
    strictness = {
        "array_equal_on_negz": bool(np.array_equal(zero, negz)),
        "bitwise_on_negz": bool(bitwise_equal(zero, negz)),
    }

    passed = all(got == want for _, got, want, _ in cases)
    rep = {
        "scope": "判定器自检（numpy 合成数组），不是 1B 模型 logits 验证",
        "verifies_model": False,
        "g3_status": "protocol_delivered / logits_unverified",
        "cases": [{"name": n, "got": bool(g), "expected": bool(w),
                   "ok": bool(g == w)} for n, g, w, _ in cases],
        "strictness": strictness,
        "self_test_passed": bool(passed),
        "checksum": "",
    }
    rep["checksum"] = digest_report({k: v for k, v in rep.items() if k != "checksum"})
    return rep


# ---------------------------------------------------------------------------
# 目标机真跑（沙盒必然失败；失败必须显式，不得降级模拟）
# ---------------------------------------------------------------------------
def run_oracle(weights: Path, device: str, out: Path) -> Dict[str, Any]:
    e = probe_environment()
    missing = [k for k, v in e["modules"].items() if not v]
    rep: Dict[str, Any] = {
        "mode": "run", "timestamp": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights), "device": device,
        "environment": e, "status": "",
    }
    # 硬闸门：缺依赖 / 权重不存在 / 磁盘装不下 → 直接失败，不造模拟数据
    reasons = []
    if missing:
        reasons.append("缺少依赖模块：" + ", ".join(missing))
    if not weights.exists():
        reasons.append(f"权重路径不存在：{weights}")
    if not e["disk_can_hold_weights"]:
        reasons.append(f"磁盘可用 {e['disk_free_gib']} GiB < 权重 "
                       f"{e['weight_total_gib']} GiB")
    if reasons:
        rep["status"] = "BLOCKED"
        rep["reasons"] = reasons
        rep["verifies_model"] = False
        rep["g3_status"] = "protocol_delivered / logits_unverified"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        return rep

    # --- 以下只在目标机执行：加载 teacher，跑两臂，逐位比较 ---
    import torch  # noqa: F401  (仅目标机)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(weights), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(weights), torch_dtype=torch.float32, trust_remote_code=True).to(device).eval()
    prompts = [
        "The capital of France is",
        "def fibonacci(n):",
        "In causal spectral convolution, the state size is",
        "你好，请解释 O(1) 流式状态：",
    ]
    results = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt").to(device)
            # 参考臂：纯 teacher T(x)（master=0 / early-return）
            y_ref = model(**ids, use_sidecar=False).logits.detach().cpu().numpy()
            # 关闭臂：显式 all_off()，结构律要求与 T(x) 逐位相同
            y_off = model(**ids, use_sidecar=True, sidecar_all_off=True).logits \
                         .detach().cpu().numpy()
            c = compare_logits(y_off, y_ref)
            c["prompt"] = p
            c["torch_equal"] = bool(torch.equal(
                torch.from_numpy(y_off), torch.from_numpy(y_ref)))
            results.append(c)
    all_ok = all(c["bitwise"] and c["torch_equal"] for c in results)
    rep.update({"status": "PASS" if all_ok else "FAIL", "results": results,
                "verifies_model": True,
                "g3_status": "logits_verified" if all_ok else "logits_mismatch",
                "judgement": "零贡献不变量在真实 logits 上逐位成立"
                             if all_ok else "逐位不一致，I0 在 LM 上被证伪"})
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--status", action="store_true", help="环境能力与 G3 状态")
    g.add_argument("--self-test", action="store_true", help="判定器自检（非模型验证）")
    g.add_argument("--run", action="store_true", help="目标机真跑 logits oracle")
    ap.add_argument("--weights", default="", help="权重目录（--run 必填）")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="docs/G3_LOGITS_ORACLE_RESULT.json")
    a = ap.parse_args()

    if a.status:
        e = probe_environment()
        print(json.dumps(e, ensure_ascii=False, indent=2))
        print("\nG3 状态：协议已交付；真实 logits 逐位验证须目标机，当前未做。")
        print("架构错配：上游 219 张量含", SELF_ATTN_TENSOR_COUNT,
              "个 self_attn；验的是融合臂零贡献，不是 SimplCore 无注意力主干。")
        return 0

    if a.self_test:
        rep = self_test()
        out = ROOT / "docs/G3_ORACLE_SELFTEST.json"
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        for c in rep["cases"]:
            print(f"  {'PASS' if c['ok'] else 'FAIL'} {c['name']:<34} "
                  f"got={c['got']} expected={c['expected']}")
        print(f"\n  判定器自检 {sum(c['ok'] for c in rep['cases'])}/{len(rep['cases'])}")
        print("  scope:", rep["scope"])
        print("  ⚠️ 这不是 1B 模型 logits 验证；G3 仍为 logits_unverified。")
        return 0 if rep["self_test_passed"] else 1

    # --run
    out = ROOT / a.out
    rep = run_oracle(Path(a.weights) if a.weights else Path("__missing__"),
                     a.device, out)
    print(json.dumps({"status": rep["status"],
                      "reasons": rep.get("reasons", []),
                      "g3_status": rep["g3_status"]}, ensure_ascii=False, indent=2))
    if rep["status"] == "BLOCKED":
        print("\n沙盒/环境不具备条件，已写 machine-readable 失败记录；"
              "不降级为模拟数据、不报绿。详见", out)
        return 2
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
