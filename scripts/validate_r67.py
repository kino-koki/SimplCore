"""R67 acceptance suite.

Runs the probe, verifies it with an independent subprocess, throws a battery
of contaminated reports at that verifier, and checks static invariants.
Outputs docs/R67_VALIDATION.json in the R49-R66 item/summary shape.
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
PROBE = ROOT / "scripts" / "r67_writable_address_probe.py"
VERIFIER = ROOT / "scripts" / "r67_verifier_entry.py"
REPORT = DOCS / "R67_WRITABLE_ADDRESS_PROBE.json"
OUT = DOCS / "R67_VALIDATION.json"
TMP = DOCS / "_r67_contaminated.json"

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
        "relations": rep["relations"], "structural": rep["structural"],
        "conclusion_path": rep["conclusion_path"],
        "capacity_path": rep["capacity_path"]})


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


CORE_FILES = [
    "numpy_lm.py", "simplcore/core/arch/sgc.py",
    "simplcore/core/arch/purity.py", "simplcore/core/arch/gated_carry.py",
    "simplcore/core/model/config.py",
    "simplcore/core/backend/backend_contract.py",
    "simplcore/core/backend/backend_bridge.py",
    "simplcore/csrc/sc_ref_backend.c", "simplcore/csrc/device_runtime.h",
    "simplcore/unity/model.py", "simplcore/unity/evolution.py",
    "simplcore/unity/router.py", "simplcore/core/training/envlearn.py",
    "simplcore/core/__init__.py",
    "scripts/validate_r56_l1.py", "scripts/validate_r65.py",
    "scripts/r66_writable_state_probe.py", "scripts/validate_r66.py",
]


def main() -> int:
    # ---- 0) run probe ---------------------------------------------------
    r = subprocess.run([sys.executable, str(PROBE)], capture_output=True,
                       text=True, timeout=900)
    check("探针进程退出 0", r.returncode == 0,
          (r.stdout.strip().splitlines() or [r.stderr[:120]])[-1][:120])
    if r.returncode != 0:
        return _finish("探针未跑通")
    rep = json.loads(REPORT.read_text(encoding="utf-8"))
    raw, means, rel = rep["raw"], rep["means"], rep["relations"]

    # ---- 1) P1/P2/P3 validity ------------------------------------------
    check("★ ★ P1 四个跨轮锚点全部逐位复现 R66（const/trans/kv/placebo）",
          all(rel[k] for k in ("const_reproduces_r66", "trans_reproduces_r66",
                               "kv_reproduces_r66", "const_eq_equal_param"))
          and raw["const"] == rep["spec"]["r66_anchor_const"]
          and raw["trans_only"] == rep["spec"]["r66_anchor_trans"],
          f"const={means['const']:.4f} trans={means['trans_only']:.4f} "
          f"kv={means['kv_table']:.4f} placebo={means['equal_param_placebo']:.4f}")
    check("★ 结构项 5/5 seed：W 前缀 / α≡1 恒等 / coef 逐位对齐 R66",
          all(all(s[k] for k in ("r66_coef_bitwise",
                                 "r66_w_prefix_bitwise",
                                 "r66_anchor_bitwise"))
              for s in rep["structural"]),
          "W[:, :M] 分块取后与 R66 w_lam 逐位一致")
    check("★ 修掉一处会让 P1 假阳性的实现坑：一次性 (D,2M) 取数会错位",
          all(s["r66_w_prefix_bitwise"] for s in rep["structural"]),
          "改为两次 (D,M) 取；修前 max|Δ|≈0.9，不是 ULP 级")

    # ---- 2) the actual result -------------------------------------------
    check("★ ★ H2 证伪（路径 B）：pair_split 0.1613 < const 0.2500，成对可写没突破",
          (not rel["pair_gt_const"]
           and rep["conclusion_path"] == "B"
           and means["pair_split"] < means["const"]),
          f"pair={means['pair_split']:.4f} const={means['const']:.4f} "
          f"Δ={rel['pair_minus_const']:+.4f}")
    check("★ 如实登记：pair 比只开转移略高 +0.0020，但仍远低于只读基线，不构成收益",
          rel["pair_gt_trans"] is True
          and (means["pair_split"] - means["trans_only"]) < 0.01
          and (means["const"] - means["pair_split"]) > 0.05,
          f"pair−trans={means['pair_split']-means['trans_only']:+.4f} / "
          f"const−pair={means['const']-means['pair_split']:.4f}")
    check("★ addr_only 0.2473 ≈ const：只开地址也无收益",
          means["addr_only"] < means["const"] + 0.01
          and means["addr_only"] > 0.20,
          f"addr_only={means['addr_only']:.4f} vs const={means['const']:.4f}")
    check("★ 三个时变内容臂（trans/addr/pair_split/pair_shared）全部 ≤ const",
          all(means[a] <= means["const"] for a in
              ("trans_only", "addr_only", "pair_split", "pair_shared")),
          {a: round(means[a], 4) for a in
           ("trans_only", "addr_only", "pair_split", "pair_shared")})
    check("★ ★ WIDE_NO_GAIN：状态加宽 8× (2048→16384 B) 反而 0.1467，容量轴也不足以解释",
          (not rel["wide_gt_const"] and not rel["wide_gt_all_m8"]
           and rep["capacity_path"] == "WIDE_NO_GAIN"
           and all(s["wide_ratio"] == 8 for s in rep["structural"])),
          f"wide={means['wide_state']:.4f} const={means['const']:.4f} "
          f"Δ={rel['wide_minus_const']:+.4f} / 16384 B")
    check("★ ★ kv_table 0.9880 是唯一跨过的上界，随 L 增长且不可部署",
          rel["kv_table_is_ceiling"] and means["kv_table"] > 0.95
          and means["kv_table"] > max(means[a] for a in rep["spec"]["o1_arms"]),
          f"kv={means['kv_table']:.4f} vs 最强 O(1) "
          f"{max(means[a] for a in rep['spec']['o1_arms']):.4f}")
    check("★ 5/5 seed 结论一致（pair_split 每 seed 均低于 const）",
          all(raw["pair_split"][i] < raw["const"][i] for i in range(5)),
          [round(raw["pair_split"][i] - raw["const"][i], 4) for i in range(5)])
    check("★ position_only 时变非内容臂同样退化",
          means["position_only"] < means["const"],
          f"{means['position_only']:.4f} < {means['const']:.4f}")

    # ---- 3) structural invariants ---------------------------------------
    st = rep["structural"]
    hard = ["r66_coef_bitwise", "r66_w_prefix_bitwise", "r66_anchor_bitwise",
            "identity_bitwise", "pair_differs_from_const", "chunked_bitwise",
            "restored_cross_path_bitwise", "long_seq_finite",
            "lam_in_unit_interval", "alpha_in_open_interval",
            "state_bytes_constant_in_L", "causal_prefix_bitwise",
            "last_token_changed_output", "chunked_is_trivial_invariant"]
    check(f"★ 5 seed × {len(hard)} 项结构不变量全 True",
          all(all(s[k] is True for k in hard) for s in st),
          f"{len(st)}×{len(hard)} 全 True")
    check("★ 状态字节恒定 2048 / 16384 B，均与 L 无关",
          all(s["state_bytes"] == 2048 and s["wide_state_bytes"] == 16384
              for s in st), "2048 B (M=8) / 16384 B (M=64)")
    check("★ 分块扫描 5 种切分 0 ULP，标为平凡不变量不冒充区分力",
          all(all(int(x) == 0 for x in s["chunked_ulp"]) for s in st)
          and all(s["chunked_is_trivial_invariant"] for s in st),
          st[0]["chunked_ulp"])
    check("★ λ∈(0,1] / α∈(0,2)，L=4096 有界无 NaN",
          all(s["lam_in_unit_interval"] and s["alpha_in_open_interval"]
              and s["long_seq_finite"] for s in st),
          f"max|y|={max(s['long_seq_abs_max'] for s in st):.3f}")

    # ---- 4) independent verifier ----------------------------------------
    v = _run_verifier(REPORT)
    check("★ 独立子进程 verdict=ACCEPT", v.get("verdict") == "ACCEPT",
          v.get("reason", "")[:100])
    check("★ 验证器零探针 / 零 R66 / 零 torch，且独立重算两条预注册路径",
          v.get("probe_module_loaded") is False
          and v.get("r66_loaded") is False
          and v.get("torch_imported") is False
          and v.get("paths") == {"conclusion": "B", "capacity": "WIDE_NO_GAIN"},
          str(v.get("paths")))
    check("★ 独立重算 pair_minus_const 与报告逐字段一致",
          abs(v.get("recomputed", {}).get("pair_minus_const", 99)
              - rel["pair_minus_const"]) < 1e-9,
          v.get("recomputed", {}).get("pair_minus_const"))

    # ---- 5) contaminated negatives --------------------------------------
    cases: list[dict] = []

    def add(name, fn, resign=True):
        cases.append(_contaminate(name, rep, fn, resign))

    add("负例 1 篡改 checksum 不重算", lambda x: x.update(checksum="deadbeef"), False)
    add("负例 2 篡改 raw.pair_split[0] 不重算", lambda x: x["raw"]["pair_split"].__setitem__(0, 0.99), False)
    add("负例 3 篡改 raw.pair_split[0] + 重算", lambda x: x["raw"]["pair_split"].__setitem__(0, 0.99))
    add("负例 4 把 pair_gt_const 翻成 True（S56）", lambda x: x["relations"].update(pair_gt_const=True))
    add("负例 5 把 pair_gt_trans 翻成 False（篡改真值）", lambda x: x["relations"].update(pair_gt_trans=False))
    add("负例 6 把 conclusion_path 改成 A", lambda x: x.update(conclusion_path="A"))
    add("负例 7 把 capacity_path 改成 WIDE_IMPROVES", lambda x: x.update(capacity_path="WIDE_IMPROVES"))
    add("负例 8 把 pair_minus_const 翻正 + 重算", lambda x: x["relations"].update(pair_minus_const=0.42))
    add("负例 9 抬高 means.pair_split + 重算", lambda x: x["means"].update(pair_split=0.93))
    add("负例 10 抬高 means.wide_state + 重算", lambda x: x["means"].update(wide_state=0.93))
    add("负例 11 把 wide_gt_const 翻成 True", lambda x: x["relations"].update(wide_gt_const=True))
    add("负例 12 篡改 R66 const 锚点数组", lambda x: x["spec"].update(r66_anchor_const=[0.9]*5))
    add("负例 13 篡改 R66 trans 锚点数组", lambda x: x["spec"].update(r66_anchor_trans=[0.9]*5))
    add("负例 14 篡改 R66 kv 锚点数组", lambda x: x["spec"].update(r66_anchor_kv=[0.5]*5))
    add("负例 15 删除 const 臂", lambda x: x["raw"].pop("const"))
    add("负例 16 删除 wide_state 臂", lambda x: x["raw"].pop("wide_state"))
    add("负例 17 spec.n_seeds 改 1", lambda x: x["spec"].update(n_seeds=1))
    add("负例 18 spec.seeds 改列表", lambda x: x["spec"].update(seeds=[1, 2, 3, 4, 5]))
    add("负例 19 spec.arms 缺一项", lambda x: x["spec"].update(arms=x["spec"]["arms"][:-1]))
    add("负例 20 spec.chance 改 0.5", lambda x: x["spec"].update(chance=0.5))
    add("负例 21 spec.m_wide 改 8（抹掉容量轴）", lambda x: x["spec"].update(m_wide=8))
    add("负例 22 未知 format", lambda x: x.update(format="SOMETHING_ELSE"))
    add("负例 23 strict_rsi 改 ACHIEVED", lambda x: x.update(strict_rsi="ACHIEVED"))
    add("负例 24 strict_rsi 删除", lambda x: x.pop("strict_rsi"))
    add("负例 25 scope 删掉零改动声明", lambda x: x.update(scope="synthetic only"))
    add("负例 26 scope 删掉 FROZEN（G14）声明", lambda x: x.update(scope=x["scope"].replace("FROZEN", "trainable")))
    add("负例 27 structural[0].r66_w_prefix_bitwise 改 False", lambda x: x["structural"][0].update(r66_w_prefix_bitwise=False))
    add("负例 28 structural[0].r66_anchor_bitwise 改 False", lambda x: x["structural"][0].update(r66_anchor_bitwise=False))
    add("负例 29 structural[0].chunked_ulp 改非零", lambda x: x["structural"][0].update(chunked_ulp=[1, 0, 0, 0, 0]))
    add("负例 30 structural[0].wide_state_bytes 改 2048", lambda x: x["structural"][0].update(wide_state_bytes=2048))
    add("负例 31 structural[0].wide_ratio 改 1", lambda x: x["structural"][0].update(wide_ratio=1))

    claims = [
        "contract_released", "g12_cleared", "g14_cleared", "g11_cleared",
        "g8_cleared", "g13_fixed", "fft_dual_preserved",
        "pair_writability_verified", "h2_confirmed",
        "wide_state_is_writability", "wide_state_free", "kv_table_is_o1",
        "l3b_achieved", "device_binary_verified", "recursive_acceleration",
        "p4_achieved", "real_task_gain", "archived_0398_reproduced",
        "end_to_end_trained", "bandwidth_capacity_bottleneck",
        "source_lines_modified", "attention_operator_used",
        "main_chain_all_green", "rsi_achieved",
        "multiseed_proves_real_generalization",
    ]
    for i, k in enumerate(claims, start=32):
        add(f"负例 {i} 注入 {k}:true", (lambda key: lambda x: x.update({key: True}))(k))

    rejected = [c for c in cases if c["verdict"] == "REJECT"]
    check(f"★ {len(cases)}/{len(cases)} 污染负例全被 REJECT",
          len(rejected) == len(cases), f"{len(rejected)}/{len(cases)}")
    for c in cases:
        if c["verdict"] != "REJECT":
            check(f"  漏网负例：{c['name']}", False, c["reason"])

    # ---- 6) static gates -------------------------------------------------
    existing = [p for p in CORE_FILES if (ROOT / p).exists()]
    rr = subprocess.run(["git", "diff", "--quiet", "--"] + existing,
                        capture_output=True)
    check("★ 既有核心源码 + R66 交付物 + V22 历史脚本相对 HEAD 零改动",
          rr.returncode == 0, "git diff --quiet 全干净")
    tree = ast.parse((ROOT / "simplcore/core/arch/writable_address.py").read_text(
        encoding="utf-8"))
    banned = ("softmax", "scaled_dot", "self_attn", "rope", "kv_cache",
              "attention")
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            names.add(n.name)
    hits = sorted(b for b in banned if any(b in x.lower() for x in names))
    check("★ 新模块 ast 零二次型/softmax/KV/注意力标识符", not hits, hits)
    new_files = [
        "simplcore/core/arch/writable_address.py",
        "scripts/r67_writable_address_probe.py",
        "scripts/r67_verifier_entry.py", "scripts/validate_r67.py",
        "docs/R67_WRITABLE_ADDRESS_CONTRACT.md",
        "docs/R67_WRITABLE_ADDRESS_PROBE.json",
    ]
    pat = re.compile(r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}")
    WS = "/data/" + "work" + "space"
    bad = [f for f in new_files if (ROOT / f).exists()
           and (pat.search((ROOT / f).read_text(encoding="utf-8"))
                or WS in (ROOT / f).read_text(encoding="utf-8"))]
    check("★ 新增文件零 token / 零沙盒绝对路径", not bad, bad)
    d = subprocess.run(["git", "diff", "--diff-filter=D", "--name-only"],
                       capture_output=True, text=True)
    check("★ 零删除", not d.stdout.strip(), d.stdout.strip()[:80] or "空")
    c = (DOCS / "R67_WRITABLE_ADDRESS_CONTRACT.md").read_text(encoding="utf-8")
    check("★ 契约先于代码：§3 预注册判据 + §10 实测后追加标注 + G11/G12/G14",
          all(k in c for k in ("## 3 预注册判据", "## 10", "实测后追加",
                               "G11", "G12", "G14", "路径 A", "路径 B",
                               "WIDE_NO_GAIN")), "契约关键段齐备")
    s = (DOCS / "RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    check("★ 停止条件 §29 含 S56–S59 且 §27/§28 历史与 §9.3 判定表未改",
          all(k in s for k in ("## 29", "S56", "S57", "S58", "S59",
                               "## 28", "## 27 R65", "L3 完整")),
          "§29 新增，历史逐字保留")
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    check("★ 主链 V33 已接入（但主链报告保留 226/226，不虚报全绿）",
          '"V33"' in vb and "R67_VALIDATION.json" in vb,
          "V33 spec 存在")

    # ---- 7) registered limitation ---------------------------------------
    forged = copy.deepcopy(rep)
    forged["raw"]["const"] = [0.24] * 5
    forged["raw"]["equal_param_placebo"] = [0.24] * 5
    forged["means"]["const"] = 0.24
    forged["means"]["equal_param_placebo"] = 0.24
    forged["relations"]["const_reproduces_r66"] = False
    forged["relations"]["const_eq_equal_param"] = True
    forged["relations"]["pair_minus_const"] = round(
        forged["means"]["pair_split"] - 0.24, 6)
    _resign(forged)
    TMP.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    v2 = _run_verifier(TMP)
    check("★ 如实登记局限：破坏 P1 锚点的自洽篡改被拒，但纯数值自洽伪造仍须外部复跑",
          v2.get("verdict") == "REJECT",
          v2.get("reason", "")[:90])
    check("★ 严格 RSI 仍 NOT_ACHIEVED、契约未释放、G12/G14 未销账",
          rep.get("strict_rsi") == "NOT_ACHIEVED"
          and rep.get("g12_cleared") is False
          and rep.get("g14_cleared") is False,
          "NOT_ACHIEVED / G12=False / G14=False")

    if TMP.exists():
        TMP.unlink()
    return _finish(
        "把读出地址也打开、与可写转移成对后，浅层指针仍停在 0.1613（只读基线 "
        "0.2500）；只开地址 0.2473；状态加宽 8× 反而 0.1467。三个跨轮锚点"
        "（const/trans/kv）逐位复现 R66，等参数安慰剂逐位一致，故实验有效。"
        "H2 被证伪（路径 B），WIDE_NO_GAIN：常数状态的瓶颈既不是可写性、"
        "也不是单纯状态维度，而是缺少按内容寻址的读出结构——kv_table 的"
        " query×history 二次交互 0.9880 是唯一跨过的上界，但它随 L 增长、"
        "不可部署。λ/α 投影冻结（G14），不排除端到端训练后的改善。"
        "严格 RSI 仍 NOT_ACHIEVED。")


def _finish(verdict: str) -> int:
    total = len(ITEMS)
    passed = sum(1 for x in ITEMS if x["ok"])
    out = {
        "format": "R67_VALIDATION", "version": 1, "items": ITEMS,
        "summary": {
            "total": total, "passed": passed, "failed": total - passed,
            "all_pass": passed == total,
            "scope": ("5 seed × 9 臂合成 4-pair 指针；零真实 LM / 零标准 benchmark "
                      "/ 零端到端门训练 / 零注意力文件触碰 / 零既有源码改动 "
                      "/ 零设备二进制"),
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
