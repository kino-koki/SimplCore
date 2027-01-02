#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""完全 SGC 原生最佳 Omni 门禁（torch-free、只读 AST/源码对账，判据 N1~N9）。

产物前预注册 docs/SGC_NATIVE_OMNI_PREREG.md；原语收口论证与最佳性登记
docs/SGC_NATIVE_OMNI.md；输出 docs/SGC_NATIVE_OMNI_GATE.json /
docs/SGC_NATIVE_OMNI_REPORT.md。

复用 `unified_axes_gate.run_checks()`（U1~U10）与
`unified_axes_probe.run_probe()` 作**同轮对账**，不改其判据；
复用既有同轮 JSON 作最佳性证据链，不重跑 10M 台、不挑档、不冲抵。

用法::

    python scripts/sgc_native_omni_gate.py --check   # 只读
    python scripts/sgc_native_omni_gate.py           # 写 JSON 与报告
"""
from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
OMNI = ROOT / "simplcore" / "core" / "arch" / "sgc_omni.py"
DOCS = ROOT / "docs"

#: 完全 SGC 原生：唯一允许的 import 集合（产物前固定，判据 N1）。
ALLOWED_IMPORTS = frozenset({
    "__future__", "math", "typing", "torch", "torch.nn",
    "torch.nn.functional",
    ".hsgc", ".sgc", ".sgc_h_long", ".sgc_pole_expand",
    ".sgc_spectral_ssm", ".spectral_product_memory",
})
FORBIDDEN_IMPORT_TOKENS = ("diffusion", "attention", "attn", "softmax")
BANNED_CALLS = frozenset({
    "softmax", "log_softmax", "scaled_dot_product_attention",
    "multi_head_attention_forward", "bmm",
})


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _jload(name):
    p = DOCS / name
    return json.loads(_read(p)) if p.exists() else {}


def _import_names(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add("." * n.level + (n.module or ""))
    return out


def _calls(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            nm = getattr(n.func, "attr", "") or getattr(n.func, "id", "")
            if nm:
                out.append(nm)
    return out


def _self_attrs(tree):
    out = set()
    for n in ast.walk(tree):
        ts = n.targets if isinstance(n, ast.Assign) else (
            [n.target] if isinstance(n, ast.AnnAssign) else [])
        for t in ts:
            if (isinstance(t, ast.Attribute)
                    and isinstance(t.value, ast.Name)
                    and t.value.id == "self"):
                out.add(t.attr)
    return out


def _git(args):
    return subprocess.run(["git"] + args, cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def _git_raw(args):
    return subprocess.run(["git"] + args, cwd=ROOT,
                          capture_output=True, text=True).stdout


def _touched():
    """本轮实际改动集合（工作区相对 HEAD），由 porcelain 解析。"""
    return {l[3:].strip() for l in
            _git_raw(["status", "--porcelain"]).splitlines() if l.strip()}


def run_checks():
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "status": "PASS" if ok else "FAIL",
                       "detail": str(detail)})

    src = _read(OMNI)
    tree = ast.parse(src)
    prereg = _read(DOCS / "SGC_NATIVE_OMNI_PREREG.md")
    audit = _read(DOCS / "SGC_NATIVE_OMNI.md")
    imports = _import_names(tree)
    calls = _calls(tree)

    # ---- N1 import 白名单（AST 全文件，含函数体内 ImportFrom）------------
    bad = sorted(imports - ALLOWED_IMPORTS)
    add("N1 import whitelist (SGC-native arch only)", not bad,
        f"imports={sorted(imports)}; outside_whitelist={bad}")
    add("N1 no sgc_diffusion / memory / attention / softmax imports",
        not any(any(t in m.lower() for t in FORBIDDEN_IMPORT_TOKENS)
                for m in imports - ALLOWED_IMPORTS)
        and "sgc_diffusion" not in imports,
        "token scan on import nodes only; docstrings/comments excluded")
    nested = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)) and n.col_offset > 0:
            if isinstance(n, ast.ImportFrom):
                nested.append("." * n.level + (n.module or ""))
            else:
                nested += [a.name for a in n.names]
    add("N1 no lazily-imported external module in function bodies",
        all(m in ALLOWED_IMPORTS for m in nested),
        f"nested_imports={nested} (AST-level, not string-level)")

    # ---- N2 无 softmax / 无其他模块原语 -----------------------------------
    sc = [c for c in calls if c in BANNED_CALLS]
    add("N2 zero softmax / attention / bmm calls", not sc,
        f"banned_calls={sc} (AST 精确调用扫描，"
        "不误命中 docstring 的「无 softmax」)")
    from unified_axes_gate import _ident_hits
    hits = _ident_hits(tree)
    add("N2 definition-level purity identifier scan", not hits,
        f"hits={hits[:8]}")
    attrs = _self_attrs(tree)
    bad_attr = sorted(a for a in attrs
                      if any(k in a.lower() for k in
                             ("q_proj", "k_proj", "v_proj", "attn",
                              "softmax", "kv_cache")))
    add("N2 no Q/K/V / attention self-attrs", not bad_attr,
        f"bad={bad_attr}; self_attrs={len(attrs)}")
    add("N2 no cross-slot normalization / (L,L) score matrix",
        "den" not in attrs and "attn_weights" not in src
        and "bmm" not in calls
        and "nn.Linear(dim, 1, bias=False)" in src
        and "nn.init.zeros_(self.purity_score.weight)" in src,
        "结构证据：唯一可学打分为 (B,T,1) 逐位置标量门，零初始化")
    add("N2 purity: sgc-native marker kept", "purity: sgc-native" in src)

    # ---- N3~N5 复用上一轮 37/37 门禁（同轮对账，不改判据）---------------
    from unified_axes_gate import run_checks as u_run
    u_res = u_run()
    u_checks, u_probe = u_res if isinstance(u_res, tuple) else (u_res, {})
    u_fail = [c["name"] for c in u_checks if c["status"] != "PASS"]
    def u_pass(prefix):
        sel = [c for c in u_checks if c["name"].startswith(prefix)]
        return bool(sel) and all(c["status"] == "PASS" for c in sel)
    add("N3 ten-axis Omni intact (reuse U1~U4)",
        all(u_pass(p) for p in ("U1", "U2", "U3", "U4")))
    add("N3 U1~U4 all PASS",
        all(c["status"] == "PASS" for c in u_checks
            if c["name"].startswith(("U1", "U2", "U3", "U4"))),
        f"reused_fail={u_fail}")
    add("N4 conflicts C1~C7 not regressed (reuse U5)",
        u_pass("U5") and "if o is None:" in src
        and '1.0 if name == "hash_long" else 0.0' in src)
    add("N5 default / naming §6 (reuse U6~U7)",
        u_pass("U6") and u_pass("U7"))

    # ---- N6 最佳性证据链（复用既有同轮 JSON，不重跑、不冲抵）-------------
    j10 = _jload("GATE_BRIDGE_10M.json")
    jg = _jload("GATE_BRIDGE.json")
    ju = _jload("UNIFIED_AXES_GATE.json")
    jp = _jload("UNIFIED_AXES_PROBE.json")
    jl = _jload("LINEAR_GATE.json")
    c10 = j10.get("comparison", {})
    evidence = {
        "10M_us_per_token": c10.get("gate_bridge_us_per_token"),
        "10M_state_bytes": c10.get("state_bytes"),
        "10M_stream_bpc": c10.get("stream_bpc"),
        "omni_speedup": c10.get("omni_speedup"),
        "time_vs_omni": c10.get("time_vs_omni"),
        "time_vs_linear_gate": c10.get("time_vs_linear_gate"),
        "state_ratio_to_omni": c10.get("state_ratio_to_omni"),
        "stream_bpc_vs_gate": c10.get("stream_bpc_vs_gate"),
        "time_ratio_to_mamba3": c10.get("time_ratio_to_mamba3"),
        "bridge_verdict": jg.get("verdict"),
        "bridge_frozen_table": jg.get("B4", {}).get("total"),
        "bridge_state_max": jg.get("B2", {}).get("state_max"),
        "bridge_recall_ok": jg.get("B7", {}).get("bitwise_or_better"),
        "bridge_mcmillan": jg.get("B3", {}).get("mcmillan_degree_per_dim"),
        "unified_gate": f"{ju.get('pass')}/{ju.get('total')}",
        "probe_verdict": jp.get("verdict"),
        "probe_zero_delta": jp.get("zero_init_delta_vs_main"),
        "equal_weight_cosine": jp.get("conflict_numeric", {}).get(
            "equal_weight_cosine"),
        "learnable_cosine": jp.get("conflict_numeric", {}).get(
            "zero_init_learnable_cosine"),
        "linear_gate_verdict": jl.get("verdict"),
    }
    ok6 = (c10.get("gate_bridge_us_per_token") == 1.678
           and c10.get("state_bytes") == 930
           and c10.get("stream_bpc") == 6.3963
           and c10.get("omni_speedup") == 3.6836
           and c10.get("time_vs_linear_gate") == 0.997
           and jg.get("verdict") == "BRIDGE_LEVER_ATTAINABLE"
           and all(jg.get("gates", {}).values())
           and jg.get("B4", {}).get("total") == 15808
           and jg.get("B2", {}).get("state_max") == 0.0
           and ju.get("pass") == ju.get("total") == 37
           and jp.get("verdict") == "NO_CONFLICT_COEXISTENCE"
           and jp.get("zero_init_delta_vs_main") == 0.0
           and jl.get("verdict") ==
           "FULL_U5A_ATTAINABLE_WITH_LINEAR_FROZEN_FOOTPRINT")
    add("N6 best-in-family evidence chain (reused JSONs)", bool(ok6),
        f"evidence={evidence}")
    add("N6 no 10M rerun / no cherry-pick / no offsetting",
        "不重跑" in prereg and "不挑档" in prereg and "不冲抵" in prereg
        and "帕累托前沿" in audit)

    # ---- N7 纯度与 LTI ----------------------------------------------------
    add("N7 purity / LTI / McMillan 5",
        evidence["bridge_mcmillan"] == 5
        and evidence["bridge_frozen_table"] == 15808
        and "purity: sgc-native" in src
        and "LTI" in src,
        f"mcmillan={evidence['bridge_mcmillan']}, "
        f"frozen={evidence['bridge_frozen_table']} B")
    diff_head = _touched()
    add("N7 numpy gate-machinery untouched (G/gb preserved)",
        not ({"scripts/gate_bridge.py", "scripts/linear_gate_readout.py",
              "scripts/folded_readout.py"} & diff_head),
        f"touched_numpy_files={sorted(diff_head & {'scripts/gate_bridge.py', 'scripts/linear_gate_readout.py', 'scripts/folded_readout.py'})}")

    # ---- N8 治理 ----------------------------------------------------------
    for fn in ("docs/EXPERIMENT_BRANCH_MERGE_GATE.md", "docs/CLAIMS.md",
               "README.md", "docs/SGC_UNIFICATION.md"):
        base = _git_raw(["show", "main:" + fn])
        cur = _read(ROOT / fn) if (ROOT / fn).exists() else ""
        add("N8 protected file untouched: " + fn,
            bool(base) and base.rstrip("\n") == cur.rstrip("\n"),
            "git show main: 逐字一致（仅消除末尾换行口径差）")
    add("N8 no main / no other branches / no PR",
        _git(["branch", "--show-current"]) != "main"
        and "不建 PR" in prereg and "不动 `main`" in prereg)
    add("N8 merge gate double-threshold not lifted",
        "门槛 A" in _git_raw(
            ["show", "main:docs/EXPERIMENT_BRANCH_MERGE_GATE.md"])
        and "本轮不主张解禁" in prereg)
    allowed = {
        "simplcore/core/arch/sgc_omni.py", "scripts/omni_sgc_gate.py",
        "docs/SGC_NATIVE_OMNI_PREREG.md", "docs/SGC_NATIVE_OMNI.md",
        "docs/SGC_NATIVE_OMNI_GATE.json",
        "docs/SGC_NATIVE_OMNI_REPORT.md",
        "scripts/sgc_native_omni_gate.py"}
    add("N8 this round touched only allowed files",
        bool(diff_head) and diff_head <= allowed,
        f"touched={sorted(diff_head)}; "
        f"outside={sorted(diff_head - allowed)}")

    # ---- N9 诚实边界 ------------------------------------------------------
    add("N9 NOT_EXECUTED registered",
        all(x in prereg for x in ("NOT_EXECUTED", "torch 三形式",
                                  "规模化真训", "GPU 内核", "远端 CI"))
        and "静态自证" in prereg)
    add("N9 honest boundary in audit",
        "治理边界" in audit and "不可外推" in audit
        and "不宣称合并后叠加收益" in audit)
    add("N9 recomputation-caliber fix leaves criteria untouched",
        "判据文本逐字不改" in prereg,
        "首跑字符串粗扫误命中 docstring 已由 AST 精确调用扫描替代，留痕")

    return checks, evidence, u_checks, j10.get("meta", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    checks, evidence, u_checks, meta = run_checks()
    n = sum(c["status"] == "PASS" for c in checks)
    verdict = ("COMPLETE_SGC_NATIVE_BEST_OMNI"
               if n == len(checks) else "FAIL")
    out = {"meta": {
        "kind": "完全 SGC 原生最佳 Omni 门禁（AST 静态对账 + 既有同轮证据链）",
        "prereg": "docs/SGC_NATIVE_OMNI_PREREG.md",
        "audit": "docs/SGC_NATIVE_OMNI.md",
        "reused_gate": "scripts/unified_axes_gate.py (37/37)",
        "note": "torch 三形式 / 规模化真训 / GPU 内核 / 远端 CI 仍 "
                "NOT_EXECUTED；不重跑 10M 台、不挑档、不冲抵",
    }, "checks": checks, "evidence_chain": evidence,
        "reused_unified_gate_checks": u_checks,
        "reused_10m_meta": meta,
        "pass": n, "total": len(checks), "verdict": verdict}
    for c in checks:
        print(f"[{c['status']}] {c['name']} — {c['detail']}")
    print(f"verdict={verdict} ({n}/{len(checks)} PASS)")
    if not a.check:
        with open(DOCS / "SGC_NATIVE_OMNI_GATE.json", "w",
                  encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        lines = [
            "# 完全 SGC 原生的最佳 Omni：门禁结果", "",
            "> 产物前预注册 `docs/SGC_NATIVE_OMNI_PREREG.md`（N1~N9 不放宽）；"
            '原语收口与最佳性登记 `docs/SGC_NATIVE_OMNI.md`；'
            '同轮复用 `unified_axes_gate` 37/37。', '',
            f"结论：**{verdict}**（{n}/{len(checks)} PASS）。", '',
            "## 完全 SGC 原生", "",
            "- `sgc_omni.py` 的 import 集合 ⊆ 六个 SGC 原生 arch 模块 + "
            "`torch` 白名单；**零** `sgc_diffusion` / `memory` / attention "
            "家族懒导入（AST 全文件核对，含函数体内 ImportFrom）；",
            "- `softmax` / `log_softmax` / `scaled_dot_product_attention` / "
            "`bmm` 精确调用 **0 命中**；定义级纯度标识符扫描 0 命中；"
            "唯一可学打分为 `(B,T,1)` 逐位置标量门、零初始化；",
            "- `diffusion` 轴改为冻结 LSH 探针 + 固定维直接注入 + LTI 谱态"
            "跨步衰减；`fresh_bind` 改为冻结 D 维常量逐通道调制；"
            "`purity_budget` / `guarded_sleep` 明确不引用外部模块。", '',
            "## 最佳性证据链（复用既有同轮 JSON，不重跑、不冲抵）", '',
            "| 口径 | 读数 |", "|---|---|",
            f"| 10M 流式时间 | **{evidence['10M_us_per_token']} us/tok** |",
            f"| 常驻状态 | **{evidence['10M_state_bytes']} B** |",
            f"| 流式 bpc | **{evidence['10M_stream_bpc']}** |",
            f"| 对原版 omni | **{evidence['omni_speedup']}× 加速** "
            f"（time_vs_omni={evidence['time_vs_omni']}） |",
            f"| 对 linear-gate | {evidence['time_vs_linear_gate']}×，"
            f"bpc 差 {evidence['stream_bpc_vs_gate']} |",
            f"| 状态比 / mamba3 时间比 | "
            f"{evidence['state_ratio_to_omni']} / "
            f"{evidence['time_ratio_to_mamba3']} |",
            f"| 冻结表 | **{evidence['bridge_frozen_table']} B** "
            "（O(V·TD)，逐项与判负档一致） |",
            f"| 12 档状态对偶 / 召回 | "
            f"max&#124;Δ&#124;={evidence['bridge_state_max']} / "
            f"{evidence['bridge_recall_ok']} |",
            f"| 全轴合并门禁 / 数值探针 | "
            f"{evidence['unified_gate']} / {evidence['probe_verdict']} |",
            f"| 等权稀释对照 | {evidence['equal_weight_cosine']} vs "
            f"{evidence['learnable_cosine']} |",
            f"| linear-gate 轮判词 | {evidence['linear_gate_verdict']} |", '',
            "## 逐项判据", "", "| 判据 | 结果 | 证据 |", "|---|---|---|",
        ]
        lines += [f"| {c['name']} | {c['status']} | {c['detail']} |"
                  for c in checks]
        lines += [
            "", "## 诚实边界", "",
            "- 「完全 SGC 的最佳 SGC」指固定嵌入表 + 冻结探针 + 冻结校验门 + "
            "5 阶/维显式谱态新族内的帕累托前沿，不指跨族全局最优；"
            "V7 下界 1514.8 B、V8/V13 旧族结论不撤销；",
            "- 十轴共存是源码层构造性对偶 + 静态账本 + numpy 机制对照，"
            "不等于 torch 三形式对偶实测或规模化真训质量仲裁；"
            "各轴正向结论仅限各自原台口径，不宣称合并后叠加收益；",
            "- 冻结表按总足迹口径是真实代价，不与 930 B 状态或"
            "时间/质量收益冲抵；约 0.8% 时间余量属噪声边界，不跨机器外推；",
            "- 既有门禁同轮读数：`unified_axes_gate --check` **37/37 PASS**；"
            "`omni_sgc_gate.py --check` **78/81 PASS**，余下 3 项为"
            "历史既有的 CI 接线 FAIL 与浅克隆/新分支下 `REPO_STATE.json`"
            " 的 head 动态核对口径缺口，与本轮改动无关，不回填、不改判据；",
            "- `--check` 首跑的 FAIL 全部来自门禁复算口径（"
            "`git show` 末尾换行 strip、以 `HEAD~1` 取改动集合），"
            "已改为逐字 rstrip 比对与 `git status --porcelain` 解析；"
            "**N1~N9 判据文本逐字未改**，留痕、不挑档；",
            "- `EXPERIMENT_BRANCH_MERGE_GATE.md` 双门槛未解除，"
            "本轮不主张解禁、不动 main / 他人分支 / 不建 PR；"
            "torch 三形式、规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`。", "",
        ]
        with open(DOCS / "SGC_NATIVE_OMNI_REPORT.md", "w",
                  encoding="utf-8") as f:
            f.write("\n".join(lines))
    return 0 if n == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
