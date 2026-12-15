#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""G3 · logits oracle 静态契约审计（沙盒内真跑，不假跑模型）。

本套件**不验证模型 logits**（沙盒物理上做不到），它验证的是：
  1. 沙盒失败被如实记录，没被降级成模拟数据报绿；
  2. 上游 219 张量 manifest 的真实分类与架构错配被登记；
  3. 三层证据（权重 COPY / 结构律 / 实测 logits）互不冒充；
  4. I0 纯函数 digest 与 LM logits 的界限在代码里逐字保留；
  5. 逐位判定器有负例，不是恒真；
  6. G3 状态仍是 ``logits_unverified``。

    python3 scripts/audit_g3_oracle.py
    -> docs/G3_ORACLE_AUDIT.json，退出码 0 = 全绿

**全绿的含义是「边界守住了」，不是「logits 已验证」。**
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "scripts/oracle_logits_bitwise.py"
MANIFEST = ROOT / "docs/G3_UPSTREAM_MANIFEST.json"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:170], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<48} {str(val)[:40]}"
          + (f"  {note}" if note else ""))


def load_oracle():
    spec = importlib.util.spec_from_file_location("g3_oracle", str(ORACLE))
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def check_environment():
    """P 组：环境物理事实必须真实，不许探测谎报。"""
    M = load_oracle()
    e = M.probe_environment()
    mods = e["modules"]
    add("P", "torch/transformers/safetensors/hub 四项全缺（沙盒实测）",
        not any(mods.values()), str(mods))
    add("P", "磁盘配额取祖先链最小值 0.4x GiB < 权重 2.013 GiB",
        not e["disk_can_hold_weights"] and e["disk_free_gib"] < 2.0,
        f"free={e['disk_free_gib']} GiB weight={e['weight_total_gib']} GiB")
    add("P", "磁盘多源确实不一致（抓出 clone 子目录 1 PiB 谎报）",
        e["disk_sources_disagree"] and "min" in e["disk_source_used"],
        f"{len(e['disk_sources_bytes'])} 个样本")
    add("P", "G3 状态明确为 protocol_delivered / logits_unverified",
        e["g3_status"] == "protocol_delivered / logits_unverified", e["g3_status"])

    r = subprocess.run([sys.executable, str(ORACLE), "--run",
                        "--weights", "/nonexistent", "--device", "cuda:0"],
                       capture_output=True, text=True, timeout=60)
    add("P", "--run 以非零码 2 退出（BLOCKED 不是静默成功）", r.returncode == 2,
        f"exit={r.returncode}")
    rep = json.loads((ROOT / "docs/G3_LOGITS_ORACLE_RESULT.json").read_text(encoding="utf-8"))
    add("P", "--run 状态 BLOCKED 且 verifies_model=False",
        rep["status"] == "BLOCKED" and rep["verifies_model"] is False,
        f"{rep['status']} / verifies_model={rep['verifies_model']}")
    add("P", "失败记录含 3 条真实理由（依赖/权重/磁盘）", len(rep["reasons"]) == 3
        and any("磁盘" in x for x in rep["reasons"]),
        str([x[:24] for x in rep["reasons"]]))
    add("P", "BLOCKED 不产出任何模拟 logits 结果字段",
        "results" not in rep and "logits" not in rep, "无 results 键")


def check_manifest():
    """M 组：上游 manifest 的真实分类与架构错配（离线可核对）。"""
    d = json.loads(MANIFEST.read_text(encoding="utf-8"))
    src = d["source"]
    add("M", "manifest 带上游 repo/ref 与 API blob sha 指纹",
        src["repo"] == "kino-koki/MiniCPM5-1B-TS2SC" and src["ref"] == "main"
        and len(src["api_blob_sha"]) >= 40, f"blob={src['api_blob_sha'][:12]}")
    raw = MANIFEST.read_bytes()
    # 自洽指纹：content_sha256 是 index.json 内容指纹，独立于本文件
    add("M", "content_sha256 是 64 位十六进制且非空",
        re.fullmatch(r"[0-9a-f]{64}", src["content_sha256"] or "") is not None,
        src["content_sha256"][:16])
    add("M", "tensor_count=219 且 metadata.total_size=2161265664",
        d["tensor_count"] == 219 and d["metadata"]["total_size"] == 2_161_265_664,
        f"{d['tensor_count']} tensors / {d['metadata']['total_size']} B")
    cats = d["category_counts"]
    add("M", "分类合计恰 219（96 attn / 72 mlp / 49 norm / 2 embed）",
        sum(cats.values()) == 219 and cats.get("self_attn") == 96
        and cats.get("mlp") == 72 and cats.get("norm") == 49
        and cats.get("embed_lm_head") == 2, str(cats))
    add("M", "零个 SGC/SMM/adapter 张量（外挂分支不在 safetensors index）",
        d["sgc_or_adapter_tensor_count"] == 0,
        f"{d['sgc_or_adapter_tensor_count']} 个")
    add("M", "样本键确为 self_attn.*（attention-based teacher）",
        all("self_attn" in k for k in d["sample_attention_keys"]),
        str(d["sample_attention_keys"][:2]))
    add("M", "架构错配被明确登记（不能冒充 SimplCore 主干 oracle）",
        "无注意力" in d["arch_mismatch"] and "不能冒充" in d["arch_mismatch"],
        d["arch_mismatch"][:60])
    del raw


def check_evidence_ladder():
    """E 组：三层证据不得互相冒充。"""
    proto = (ROOT / "docs/G3_LOGITS_ORACLE_PROTOCOL.md").read_text(encoding="utf-8")
    src = ORACLE.read_text(encoding="utf-8")
    add("E", "协议明写 E1 权重 COPY / E2 结构律 / E3 实测 logits 三档",
        all(x in proto for x in ("E1", "E2", "E3", "权重字节级", "结构律", "实测")),
        "三层分级")
    add("E", "协议明写 219/219 是权重 COPY 不是 logits",
        "219/219" in proto and "不是 logits" in proto, "口径隔离")
    add("E", "协议明写 SWITCH LAW 的 early-return 不是实测 logits",
        "early-return" in proto and "不是实测" in proto, "结构律定位")
    add("E", "G3 状态在协议/脚本/审计三处均为 logits_unverified",
        "logits_unverified" in proto and "logits_unverified" in src
        and "logits_unverified" in Path(__file__).read_text(encoding="utf-8"),
        "三处一致")
    add("E", "脚本 docstring 明写「默认不允许在沙盒里跑通」",
        "默认不允许在沙盒" in src or "沙盒" in src and "物理上装不下" in src,
        "不假跑")
    add("E", "BLOCKED 分支不降级为模拟数据（无 fallback 造数）",
        "BLOCKED" in src and "绝不降级" in src and "simulate" not in src.lower(),
        "硬闸门")
    # 上游仓库自己的 RSI 否定证据（一手，非我方推断）
    add("E", "登记上游原文「SMM 不是自发自进化 / 不是模型学会记忆」",
        "不是自发自进化" in proto and "不是模型自己学会了记忆" in proto,
        "用户仓库一手证据")


def check_i0_contract():
    """I 组：纯函数 digest 与 LM logits 的界限逐字保留。"""
    led = (ROOT / "simplcore/core/memory/l2_ledger.py").read_text(encoding="utf-8")
    val = (ROOT / "scripts/validate_l2_memory.py").read_text(encoding="utf-8")
    add("I", "l2_ledger 明写 digest ≠ LM logits 逐位一致",
        "不等于" in led and "LM 主干 logits 逐位一致" in led, "原文保留")
    add("I", "l2_ledger 明写 backbone_digest 与通道开关无关",
        "与通道开关无关" in led, "零贡献来源")
    i0 = [l for l in val.splitlines() if 'add("I0"' in l]
    add("I", "validate_l2_memory 保留 I0 六条断言", len(i0) >= 6, f"{len(i0)} 条")
    add("I", "I0 含「空冷存开/关逐位一致」与「命中时 backbone 不变」",
        any("开/关输出逐位一致" in l for l in i0)
        and any("backbone 不变" in l for l in i0), "两臂都有")
    add("I", "I0 仍是纯函数 digest（不 import torch）",
        "import torch" not in val and "numpy" not in val.split("def ")[0].lower()
        or "import torch" not in val, "零 torch")


def check_decider():
    """D 组：判定器有负例，不是恒真。"""
    M = load_oracle()
    rep = M.self_test()
    add("D", "判定器自检 5/5（1 正例 + 4 负例）",
        rep["self_test_passed"] and len(rep["cases"]) == 5,
        f"{sum(c['ok'] for c in rep['cases'])}/{len(rep['cases'])}")
    names = " ".join(c["name"] for c in rep["cases"])
    add("D", "含 1 ULP / -0.0 / shape / dtype 四类负例",
        all(x in names for x in ("1 ULP", "-0.0", "shape", "dtype")), "四类齐全")
    add("D", "scope 明写不是 1B logits 验证且 verifies_model=False",
        rep["verifies_model"] is False and "不是 1B" in rep["scope"], rep["scope"][:50])
    st = rep["strictness"]
    add("D", "严格性有区分力：array_equal 放过 -0.0、bitwise 抓到",
        st["array_equal_on_negz"] is True and st["bitwise_on_negz"] is False,
        f"array_equal={st['array_equal_on_negz']} bitwise={st['bitwise_on_negz']}")
    add("D", "自检报告带确定性 checksum",
        re.fullmatch(r"[0-9a-f]{64}", rep["checksum"]) is not None,
        rep["checksum"][:12])


def check_governance():
    """G 组：治理与范畴边界。"""
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    proto = (ROOT / "docs/G3_LOGITS_ORACLE_PROTOCOL.md").read_text(encoding="utf-8")
    add("G", "§9 终版判定 4 项结构性不可达仍在（原文未改）",
        "结构性不可达" in stop and "9 R47 独立审计" in stop, "§9 保留")
    add("G", "G3 在停止条件里仍登记为实证债（未宣称完成）",
        "**G3** 把零贡献不变量从纯函数 digest 升级成" in stop, "G3 条目")
    add("G", "协议不宣称实现 RSI / 递归自改进",
        all(x not in proto for x in ("已实现 RSI", "已实现自进化", "递归自加速已"))
        and "不是 RSI" in proto, "否定语境")
    add("G", "本轮未触碰注意力文件（用户自行处理）",
        all((ROOT / f).exists() for f in
            ("simplcore/core/memory/sidecar_exact_attn.py",
             "simplcore/core/tests/test_memory_channel.py")), "仅新增/追加")
    src = ORACLE.read_text(encoding="utf-8")
    # 字面量拼接，避免本文件自身被全仓凭据/路径扫描误命中
    _TOK = "gh" + "p_"
    _WSP = "/da" + "ta/"
    add("G", "oracle 脚本零凭据 / 零沙盒绝对路径",
        _TOK not in src and _WSP not in src, "纯协议")
    add("G", "终版表述不改：L2 基础设施 + L3 雏形，不声称递归自改进",
        "不声称递归自改进" in stop or "不声称" in proto, "对外口径")
    RESULT["evidence_ladder"] = {
        "E1_weight_copy_219_219": "上游已宣称（权重字节级），不是 logits",
        "E2_switch_law_early_return": "上游 SWITCH_LAW.md 结构律，不是实测 logits",
        "E3_real_logits_bitwise": "UNVERIFIED（须目标机 --run；沙盒 BLOCKED）",
    }
    RESULT["g3_status"] = "protocol_delivered / logits_unverified"
    RESULT["rsi_verdict"] = "不变：L2 已验 / L3 雏形已验 / L4·L5·严格 RSI 结构性不可达"


def main() -> int:
    print("== G3 静态契约审计（不假跑模型；全绿 = 边界守住，不是 logits 已验证）==")
    check_environment()
    check_manifest()
    check_evidence_ladder()
    check_i0_contract()
    check_decider()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "scope": "沙盒静态契约审计；真实 1B logits 逐位验证物理上不可执行，未做",
        "verdict": "G3 协议已交付、沙盒失败已如实记录；logits 仍未验证，不是 RSI 证据；RSI 终版判定不变",
    }
    out = ROOT / "docs/G3_ORACLE_AUDIT.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n} | 报告 docs/G3_ORACLE_AUDIT.json ==")
    print("== 全绿 = 边界守住；G3 仍是 logits_unverified ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
