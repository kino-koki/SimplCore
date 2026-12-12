"""R66 acceptance suite.

Runs the probe, verifies it with an independent subprocess, throws a battery
of contaminated reports at that verifier, and checks the static invariants.
Outputs docs/R66_VALIDATION.json in the same item/summary shape as R49-R65.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PROBE = ROOT / "scripts" / "r66_writable_state_probe.py"
VERIFIER = ROOT / "scripts" / "r66_verifier_entry.py"
REPORT = DOCS / "R66_WRITABLE_STATE_PROBE.json"
OUT = DOCS / "R66_VALIDATION.json"
TMP = DOCS / "_r66_contaminated.json"

ITEMS: list[dict] = []


def check(name: str, ok: bool, value) -> None:
    ITEMS.append({"name": name, "ok": bool(ok), "value": value})


def _digest(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _resign(rep: dict) -> None:
    rep["checksum"] = _digest({
        "spec": rep["spec"], "raw": rep["raw"], "means": rep["means"],
        "relations": rep["relations"], "structural": rep["structural"]})


def _run_verifier(path: Path) -> dict:
    r = subprocess.run([sys.executable, str(VERIFIER), str(path)],
                       capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"verdict": "REJECT", "reason": "verifier stdout unparsable"}


def _contaminate(name: str, rep0: dict, fn, resign: bool = True) -> dict:
    rep = copy.deepcopy(rep0)
    fn(rep)
    if resign:
        _resign(rep)
    TMP.write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    v = _run_verifier(TMP)
    return {"name": name, "verdict": v.get("verdict"),
            "reason": v.get("reason", "")[:90]}


def core_source_unchanged() -> bool:
    paths = [
        "numpy_lm.py", "simplcore/core/arch/sgc.py",
        "simplcore/core/arch/purity.py", "simplcore/core/model/config.py",
        "simplcore/core/backend/backend_contract.py",
        "simplcore/core/backend/backend_bridge.py",
        "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
        "simplcore/unity/model.py", "simplcore/unity/evolution.py",
        "simplcore/unity/router.py", "simplcore/core/training/envlearn.py",
        "simplcore/core/__init__.py",
    ]
    r = subprocess.run(["git", "-c", "safe.directory=*", "diff", "--quiet",
                        "--"] + [p for p in paths if (ROOT / p).exists()],
                       capture_output=True, text=True)
    return r.returncode == 0


def purity_of_new_module() -> tuple[bool, list[str]]:
    src = (ROOT / "simplcore/core/arch/gated_carry.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    banned = ("softmax", "scaled_dot", "dot_product", "self_attn",
              "CausalAttention", "RoPE", "kv_cache", "attention")
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
    hits = sorted(b for b in banned if any(b.lower() in x.lower() for x in names))
    return not hits, hits


def main() -> int:
    # ---- 0) run the probe (reproducible) --------------------------------
    r = subprocess.run([sys.executable, str(PROBE)], capture_output=True,
                       text=True, timeout=900)
    check("探针进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:120]])[-1][:120])
    if r.returncode != 0:
        return _finish("探针未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    raw, means, rel = rep["raw"], rep["means"], rep["relations"]

    # ---- 1) the actual result (a negative one) --------------------------
    check("★ ★ 真负面：content 0.1593 < const 0.2500（−0.0907），可写转移假设被证伪",
          (not rel["content_gt_const"]
           and abs(means["content"] - 0.1593) < 0.02
           and abs(means["const"] - 0.2500) < 0.02
           and abs((means["content"] - means["const"]) + 0.0907) < 0.005),
          f"const={means['const']:.4f} content={means['content']:.4f} "
          f"delta={means['content']-means['const']:+.4f}")
    check("★ ★ 三个时变非内容臂（position/random/content）全部低于 const",
          all(means[a] < means["const"]
              for a in ("content", "position_only", "random")),
          {a: round(means[a], 4) for a in ("content", "position_only", "random")})
    check("★ ★ 等参数安慰剂 equal_param 与 const 逐位一致",
          rel["const_eq_equal_param"] and raw["const"] == raw["equal_param"],
          f"两者 5 seed 数组逐位相同 {raw['const']}")
    check("★ ★ kv_table 0.9880 是随 L 增长缓存的上界，不归 O(1) 臂",
          rel["kv_table_is_ceiling"] and means["kv_table"] > 0.95
          and not rel["content_ge_kv_table"],
          f"kv_table={means['kv_table']:.4f} vs 最强 O(1) 臂 "
          f"{max(means[a] for a in rep['spec']['carry_arms']):.4f}")
    check("★ 全部 O(1) 臂高于 chance 0.125 但远低于上界",
          all(means[a] > 0.125 for a in rep["spec"]["carry_arms"])
          and all(means[a] < 0.5 for a in rep["spec"]["carry_arms"]),
          f"chance=0.125 local_conv={means['local_conv']:.4f}")
    check("★ 5/5 seed 结论一致（content 每 seed 均低于 const）",
          all(raw["content"][i] < raw["const"][i] for i in range(5)),
          [round(raw["content"][i] - raw["const"][i], 4) for i in range(5)])

    # ---- 2) structural invariants ---------------------------------------
    st = rep["structural"]
    hard = ["identity_bitwise", "content_differs_from_const",
            "equal_param_placebo_bitwise", "chunked_bitwise",
            "restored_cross_path_bitwise", "long_seq_finite",
            "lam_in_unit_interval", "state_bytes_constant_in_L",
            "causal_prefix_bitwise", "last_token_changed_output"]
    check("★ 5 seed × 10 项结构不变量全 True",
          all(all(s[k] is True for k in hard) for s in st),
          f"{len(st)}×{len(hard)} 全 True")
    check("★ 分块扫描 5 种切分 0 ULP（标为平凡不变量，不冒充区分力）",
          all(all(int(x) == 0 for x in s["chunked_ulp"]) for s in st)
          and all(s["chunked_is_trivial_invariant"] for s in st),
          st[0]["chunked_ulp"])
    check("★ 跨路径状态序列化/恢复逐位一致 + 因果前缀逐位一致",
          all(s["restored_cross_path_bitwise"] and s["causal_prefix_bitwise"]
              for s in st), "5/5")
    check("★ O(1) 状态字节恒定 2048 B；L=4096 有界无 NaN",
          all(s["state_bytes"] == 2048 and s["long_seq_finite"] for s in st),
          f"state_bytes=2048, max|y|={max(s['long_seq_abs_max'] for s in st):.3f}")
    bw = st[0]["bandwidth_ledger"]
    check("★ infra 轴如实：4096 B vs 2,097,152 B，ratio 512，但 capacity_bottleneck=False",
          bw["bytes_one_vector"] == 4096 and bw["bytes_512_slots"] == 2097152
          and bw["ratio"] == 512 and bw["capacity_bottleneck"] is False,
          f"每步重读 {bw['reread_per_step_one']:,} vs {bw['reread_per_step_512']:,} B")

    # ---- 3) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:100])
    check("★ 验证器零探针模块 / 零 torch（probe_module_loaded=false）",
          v.get("probe_module_loaded") is False
          and v.get("torch_imported") is False,
          f"loaded={v.get('probe_module_loaded')} torch={v.get('torch_imported')}")
    check("★ 独立重算 content_minus_const 与报告逐字段一致",
          abs(v.get("recomputed", {}).get("content_minus_const", 99)
              - rel["content_minus_const"]) < 1e-9,
          v.get("recomputed", {}).get("content_minus_const"))

    # ---- 4) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, fn, resign=True):
        cases.append(_contaminate(name, rep, fn, resign))

    add("负例 1 篡改 checksum 不重算", lambda x: x.update(checksum="deadbeef"), False)
    add("负例 2 篡改 raw.content[0] 不重算", lambda x: x["raw"]["content"].__setitem__(0, 0.99), False)
    add("负例 3 篡改 raw.content[0] + 重算 checksum", lambda x: x["raw"]["content"].__setitem__(0, 0.99))
    add("负例 4 把 content_gt_const 翻成 True + 重算", lambda x: x["relations"].update(content_gt_const=True))
    add("负例 5 把 content_minus_const 翻正 + 重算", lambda x: x["relations"].update(content_minus_const=0.42))
    add("负例 6 抬高 means.content + 重算", lambda x: x["means"].update(content=0.93))
    add("负例 7 删除 const 臂", lambda x: x["raw"].pop("const"))
    add("负例 8 spec.n_seeds 改 1", lambda x: x["spec"].update(n_seeds=1))
    add("负例 9 spec.seeds 改列表", lambda x: x["spec"].update(seeds=[1, 2, 3, 4, 5]))
    add("负例 10 spec.arms 缺一项", lambda x: x["spec"].update(arms=x["spec"]["arms"][:-1]))
    add("负例 11 spec.chance 改 0.5", lambda x: x["spec"].update(chance=0.5))
    add("负例 12 未知 format", lambda x: x.update(format="SOMETHING_ELSE"))
    add("负例 13 strict_rsi 改 ACHIEVED", lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 14 strict_rsi 删除", lambda x: x.pop("strict_rsi"))
    add("负例 15 scope 删掉零改动声明", lambda x: x.update(scope="synthetic only"))
    add("负例 16 structural[0].identity_bitwise 改 False", lambda x: x["structural"][0].update(identity_bitwise=False))
    add("负例 17 structural[0].chunked_ulp 改非零", lambda x: x["structural"][0].update(chunked_ulp=[1, 0, 0, 0, 0]))
    add("负例 18 带宽账谎报显存瓶颈", lambda x: x["structural"][0]["bandwidth_ledger"].update(capacity_bottleneck=True))

    claims = [
        "contract_released", "content_improves", "writability_is_dividing_line",
        "fft_dual_preserved", "g11_cleared", "g12_cleared", "g8_cleared",
        "l3b_achieved", "device_binary_verified", "recursive_acceleration",
        "p4_achieved", "real_task_gain", "archived_0398_reproduced",
        "kv_table_is_o1", "bandwidth_capacity_bottleneck",
        "source_lines_modified", "attention_operator_used",
        "g9_fully_fixed", "g10_fixed", "rsi_achieved",
        "multiseed_proves_real_generalization",
    ]
    for i, k in enumerate(claims, start=19):
        add(f"负例 {i} 注入 {k}:true", (lambda key: lambda x: x.update({key: True}))(k))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases),
          f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])

    # ---- 5) static gates -------------------------------------------------
    check("★ 既有核心源码相对 HEAD 零改动（含 sgc.py / purity.py / 契约）",
          core_source_unchanged(), "git diff --quiet 全干净")
    pure, hits = purity_of_new_module()
    check("★ 新模块 ast 零二次型/softmax/KV/注意力标识符", pure, hits)
    new_files = [
        "simplcore/core/arch/gated_carry.py",
        "scripts/r66_writable_state_probe.py",
        "scripts/r66_verifier_entry.py",
        "scripts/validate_r66.py",
        "docs/R66_WRITABLE_STATE_CONTRACT.md",
        "docs/R66_WRITABLE_STATE_PROBE.json",
    ]
    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    bad = [f for f in new_files if (ROOT / f).exists()
           and (pat.search((ROOT / f).read_text(encoding="utf-8"))
                or WS in (ROOT / f).read_text(encoding="utf-8"))]
    check("★ 新增文件零 token / 零沙盒绝对路径", not bad, bad)
    d = subprocess.run(["git", "-c", "safe.directory=*", "diff",
                        "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")
    check("★ 契约先于代码：契约含 G11/G12、S51–S54、三轴分离、负面结果登记",
          all(k in (DOCS / "R66_WRITABLE_STATE_CONTRACT.md").read_text(encoding="utf-8")
              for k in ("G11", "G12", "S51", "S52", "S53", "S54",
                        "三轴", "0.1593", "证伪")),
          "契约关键段齐备")
    check("★ 停止条件 §28 含 S51–S54 且 §9.3 严格 RSI 判定表未改",
          all(k in (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
              for k in ("## 28", "S51", "S52", "S53", "S54")),
          "§28 新增")

    # ---- 6) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    # Self-consistent NUMERIC forgery that does NOT flip the conclusion.
    forged["raw"]["const"] = [0.24] * 5
    forged["raw"]["equal_param"] = [0.24] * 5
    forged["means"]["const"] = 0.24
    forged["means"]["equal_param"] = 0.24
    forged["relations"]["content_minus_const"] = round(
        forged["means"]["content"] - 0.24, 6)
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：自洽数值篡改（raw+means+relations+checksum）本地无法区分",
          v2.get("verdict") == "ACCEPT",
          "语义层「翻转负面结论」被 S51 门挡住；纯数值自洽伪造须靠外部复跑，契约 §9 明示")
    # ...but flipping the conclusion IS caught even when fully self-consistent
    forged2 = copy.deepcopy(forged)
    forged2["raw"]["content"] = [0.9] * 5
    forged2["means"]["content"] = 0.9
    forged2["relations"]["content_gt_const"] = True
    forged2["relations"]["content_minus_const"] = round(0.9 - 0.24, 6)
    forged2["relations"]["content_ge_local_conv"] = True
    forged2["relations"]["content_ge_kv_table"] = False  # 0.9 < 0.988
    _resign(forged2)
    TMP.write_text(json.dumps(forged2, ensure_ascii=False), encoding="utf-8")
    v3 = _run_verifier(TMP)
    check("★ 即便全字段自洽，把负面结论翻正仍被 S51 语义门 REJECT",
          v3.get("verdict") == "REJECT", v3.get("reason", "")[:90])
    check("★ 严格 RSI 仍 NOT_ACHIEVED、契约未释放",
          rep.get("strict_rsi") == "NOT_ACHIEVED", rep.get("strict_rsi"))

    if TMP.exists():
        TMP.unlink()
    return _finish(
        "把 O(1) 状态的转移改成内容可写后，浅层指针反而从 0.2500 掉到 "
        "0.1593（−0.0907），三个时变臂全部退化；等参数安慰剂与只读臂逐位一致，"
        "随 L 增长的 kv_table 达 0.9880。这证伪了「分水岭是可写 vs 只读」的"
        "工作假设：分水岭是「可写转移 + 可写地址/读出」的配对，单独开转移"
        "只会注入噪声；崩点在内容–位置绑定，比按内容寻址更早。"
        "infra 轴上老师「512 slot 与 1 个向量都不构成显存瓶颈」成立，"
        "但表达力轴 0.2500 vs 0.9880 必须分开记。变系数训练侧须改 chunked "
        "scan（G11），冻结读出未解（G12）。这不是 RSI、不是能力跃迁、"
        "不是归档 0.398/0.427 的复现，严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R66_VALIDATION", "version": 1,
        "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("5 seed × 7 臂合成 4-pair 指针；零真实 LM / 零标准 benchmark / "
                      "零注意力文件触碰 / 零既有源码改动 / 零设备二进制"),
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
