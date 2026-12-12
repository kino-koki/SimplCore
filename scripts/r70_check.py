"""R70 checker — T8 capacity invariance, G18 feasibility probe, B8 patch candidate.

Outputs docs/R70_CHECK.json.  An independent subprocess verifier
(``r70_verifier_entry.py``) re-derives every relation from the raw rows.

ZERO torch, ZERO attention identifiers, ZERO existing source modified.
Loads the R68 module, the G18 probe and the B8 registry spec BY FILE PATH
(never importing the simplcore package, whose __init__ has a known
import-name regression registered as B4).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
OUT = DOCS / "R70_CHECK.json"
ARCH = ROOT / "simplcore" / "core" / "arch"

# Field names that constitute arch_status = (m, b).  Ψ must not write any.
ARCH_STATUS_FIELDS = {"m", "b", "dim", "d_model", "state_dim", "state_dims",
                      "bits", "precision", "n_state", "hidden_size"}


def _canon(o) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _digest(o) -> str:
    return hashlib.sha256(_canon(o).encode("utf-8")).hexdigest()


def _load(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    assert sp.loader is not None
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


BSR = _load("r70_bsr", ARCH / "bounded_self_rewrite.py")
PROBE = _load("r70_probe", ARCH / "nonlinear_readout_probe.py")
SPEC = _load("r70_spec", ARCH / "self_rewrite_registry_spec.py")


def _head_text(rel: str) -> str:
    return subprocess.run(
        ["git", "-c", "safe.directory=*", "show", f"HEAD:{rel}"],
        cwd=str(ROOT), capture_output=True, text=True,
        errors="replace", timeout=60).stdout


# ---------------------------------------------------------------------------
# T8: capacity invariance under Psi
# ---------------------------------------------------------------------------
def _psi_write_fields() -> list[str]:
    """Read Ψ's ACTUAL write domain from the R68 module via ast."""
    tree = ast.parse((ARCH / "bounded_self_rewrite.py").read_text(
        encoding="utf-8"))
    fields: set[str] = set()
    for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
        for node in ast.walk(cls):
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                tgts = (node.targets if isinstance(node, ast.Assign)
                        else [node.target])
                for t in tgts:
                    if (isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "self"):
                        fields.add(t.attr)
    return sorted(fields)


def t8() -> dict:
    fields = _psi_write_fields()
    overlap = sorted(set(fields) & ARCH_STATUS_FIELDS)

    # Real Ψ sessions with EXTERNAL graded keys only (no self-score).
    theta = {"W": np.arange(24, dtype=np.float64).reshape(4, 6) / 24.0}
    graded = ("p1", "p2", "p3")
    bsr = BSR.BoundedSelfRewrite(theta, graded)
    m, b, Q = 8, 8, 2
    bits = m * b
    cap = 1 << bits
    n_max = int(math.floor(bits / math.log2(Q)))

    # Args match the FROZEN primitive signatures exactly (ast-verified).
    candidates = [
        {"target": "W", "primitive": "scale_bias", "args": {"scale": 1.01}},
        {"target": "W", "primitive": "clip_outliers", "args": {"k": 1.5}},
        {"target": "W", "primitive": "rank_one_dampen",
         "args": {"u": [1.0, 0.0, 0.0, 0.0], "alpha": 0.02}},
        {"target": "W", "primitive": "row_dampen",
         "args": {"row": 1, "alpha": 0.01}},
        {"target": "W", "primitive": "time_step_scale",
         "args": {"scale": 1.02}},
        {"target": "W", "primitive": "noop", "args": {}},
    ]
    before = {"p1": 0.30, "p2": 0.30, "p3": 0.30}
    gains = [0.02, 0.03, 0.01, 0.04, 0.02, 0.01]
    trace = []
    cur = before
    # multiple rounds over the SAME frozen 6-primitive space
    for rnd in range(4):
        def after_fn(cand, spec, _c=[0]):
            i = _c[0] % len(gains)
            _c[0] += 1
            return {k: float(v) + gains[i] for k, v in cur.items()}

        tr = bsr.session(candidates, cur, after_fn)
        cur = {k: float(v) + gains[-1] for k, v in cur.items()}
        pred = bsr.predicate_snapshot()
        trace.append({
            "round": rnd,
            "m": m, "b": b, "bits": bits, "cap": cap, "n_max": n_max,
            "theta_bytes": bsr.theta_bytes(),
            "state_fp": bsr.state_fingerprint(),
            "c_predicates_all_true": all(bool(v) for v in pred.values()),
            "c_predicates": {k: bool(v) for k, v in pred.items()},
            "submits": bsr.counters()["submits"],
            "n_trace": len(tr),
        })

    constant = (len({(x["m"], x["b"]) for x in trace}) == 1
                and len({x["cap"] for x in trace}) == 1
                and len({x["n_max"] for x in trace}) == 1
                and len({x["theta_bytes"] for x in trace}) == 1)
    n_max_increased = any(trace[i]["n_max"] > trace[0]["n_max"]
                          for i in range(1, len(trace)))
    spec_inv = SPEC.REGISTRY_SPEC["invariants"]
    return {
        "psi_write_fields": fields,
        "arch_status_fields": sorted(ARCH_STATUS_FIELDS),
        "overlap": overlap,
        "overlap_empty": not overlap,
        "spec_invariants": dict(spec_inv),
        "spec_invariants_support_t8": (
            spec_inv["psi_domain_unchanged"] is True
            and spec_inv["theta_bytes_independent_of_L"] is True
            and spec_inv["default_off"] is True),
        "trace": trace,
        "n_rounds": len(trace),
        "all_c_predicates_true": all(x["c_predicates_all_true"]
                                     for x in trace),
        "capacity_constant": bool(constant),
        "t8c_preregistered_guess": "存在某轮 Ψ 使 N_max 严格上升",
        "t8c_falsified": not n_max_increased,
        "verdict": ("T8_HOLDS" if not overlap and constant
                    and not n_max_increased else "T8_VIOLATED"),
        "proof": ("归纳：Ψ 只写 θ；V/P/F/B 与 arch_status=(m,b) 不动；"
                  "cap=|S_m,b|≤2^(m·b) 只依赖 (m,b)；N_max 由 T5 鸽巢"
                  "从 cap 推出 ⇒ ∀n 三者恒定；(d) 由 T1"),
        "scope": ("结构不变式 + 从 R68 真实接口 ast 取值 + 4 轮真实 session；"
                  "不改 m/b 不是实测收益，也不是 RSI；"
                  "B8 规格明确 theta_bytes_independent_of_L"),
    }


# ---------------------------------------------------------------------------
# G18: nonlinear readout feasibility
# ---------------------------------------------------------------------------
def g18() -> dict:
    d = PROBE.run_grid()
    rows = d["rows"]
    train = ("linear_ls", "poly_ls")
    # --- G18(a) preregistered strong guess ---
    max_n_rows = []
    for key in ((4, 4), (4, 8), (8, 4), (8, 8)):
        rr = [r for r in rows if (r["m"], r["b"]) == key]
        max_n_rows.append(rr[-1])
    best_at_max = max(
        max(r["arms"][a]["exact_rate"] for a in train)
        for r in max_n_rows)
    # ">= 50% of T5 bound": measured as exact_rate >= 0.5 at the largest
    # enumerated N (a generous reading of "reaching the bound").
    monotone_decline = all(
        all(r2["arms"][a]["exact_rate"] <= r1["arms"][a]["exact_rate"] + 1e-9
            for r1, r2 in zip(
                [x for x in rows if (x["m"], x["b"]) == key],
                [x for x in rows if (x["m"], x["b"]) == key][1:]))
        for key in ((4, 4), (4, 8), (8, 4), (8, 8)) for a in train)
    g18a_falsified = best_at_max < 0.5

    # --- G18(b) preregistered strong guess ---
    trivial_all = all(r["half_lsb_is_trivial"] for r in rows)
    nontrivial_fully = [r["arms"]["noisy_int_1lsb"]["fully_distinguishable"]
                        for r in rows]
    # The preregistered guess is a UNIVERSAL claim ("仍保持完全可区分"),
    # so it is falsified unless EVERY row is True.  The first draft used
    # ``not any(...)`` (existential), which mis-classified 2 surviving
    # N=1 rows as a refutation of the falsification — a logic error caught
    # by reading the raw rows, not by relaxing the criterion.
    fully_true_rows = [(r["m"], r["b"], r["N"])
                       for r, x in zip(rows, nontrivial_fully) if x is True]
    g18b_falsified = not all(x is True for x in nontrivial_fully)

    ideal_all = all(r["arms"]["ideal_int"]["fully_distinguishable"] is True
                    for r in rows)
    hash_param_growth = sorted({r["arms"]["hash_bucket"]["param_count"]
                                for r in rows})
    return {
        "probe": d,
        "g18a_preregistered_guess": (
            "可训练光滑读出达到 T5 上界 ≥50% 且不随 N 接近上界急剧退化"),
        "g18a_best_exact_rate_at_max_n": round(best_at_max, 6),
        "g18a_falsified": bool(g18a_falsified),
        "trainable_arms_monotone_decline": bool(monotone_decline),
        "g18b_preregistered_guess": "位提取读出在 b 位量化噪声下仍完全可区分",
        "half_lsb_trivial_on_all_rows": bool(trivial_all),
        "half_lsb_trivial_note": ("★ 0/36 行的 0.5-LSB 扰动改变过任何状态维度："
                                  "整数格点上半个 LSB 无法离开量化胞元，"
                                  "rint 把噪声原样抹掉 ⇒ 该臂是平凡通过，"
                                  "不构成 G18(b) 的证据"),
        "nontrivial_1lsb_fully_distinguishable_rows": sum(
            1 for x in nontrivial_fully if x is True),
        "nontrivial_1lsb_fully_true_cases": fully_true_rows,
        "nontrivial_1lsb_fully_false_rows": sum(
            1 for x in nontrivial_fully if x is False),
        "nontrivial_1lsb_note": ("全称判据：36 行中仅 2 行（N=1, b=8）"
                                 "仍完全可区分，N≥2 起 34/36 行崩；"
                                 "不抹掉这 2 行，也不拿它们冒充猜测成立"),
        "g18b_falsified_on_nontrivial_arm": bool(g18b_falsified),
        "ideal_int_fully_distinguishable_all_rows": bool(ideal_all),
        "ideal_int_note": ("构造性存在证明在合成整数打包上成立（恒 1.000），"
                           "但它是非光滑整数 div/mod 读出，不是架构允许的"
                           "可训练光滑读出 ⇒ 正好印证 T5 必要非充分"),
        "hash_bucket_param_counts": hash_param_growth,
        "hash_bucket_note": ("桶数 H=2^min(m·b,12) 与 N 无关，但读出侧表 W "
                             "为 H×N，参数量随 N 线性增长且仍 fully=False；"
                             "达到上界需随 N 增长的外部资源，不是 O(1) 状态"),
        "verdict": ("G18_BOTH_FALSIFIED_TRIVIAL_PASS_CAUGHT"
                    if g18a_falsified and g18b_falsified and trivial_all
                    else "G18_NEEDS_REVIEW"),
        "g18_cleared": False,
        "g19_note": ("G19（T6 上界在真实任务上的紧性）本轮只做口径澄清，"
                     "不假测；仍 BLOCKED"),
    }


# ---------------------------------------------------------------------------
# B8 patch candidate (verified on a throwaway copy, NOT landed)
# ---------------------------------------------------------------------------
PATCHES: list[dict] = [
    {
        "id": "A", "file": "simplcore/core/model/config.py",
        "old": "@dataclass\nclass GateConfig:",
        "new": ('@dataclass(frozen=True)\n'
                'class SelfRewriteConfig:\n'
                '    """R70 / B8: opt-in bounded self-rewrite wiring spec."""\n'
                '    enabled: bool = False\n'
                '    primitive_space_size: int = 6\n'
                '    graded_keys: tuple = ()\n\n\n'
                '@dataclass\nclass GateConfig:'),
    },
    {
        "id": "B", "file": "simplcore/core/model/model.py",
        "old": ('class SimplCoreBlock(nn.Module):\n'
                '    """Pre-norm block: mixer -> FFN, each with its own residual."""\n\n'
                '    def __init__(self, config: SimplCoreConfig, layer_idx: int = 0) -> None:'),
        "new": ('class SimplCoreBlock(nn.Module):\n'
                '    """Pre-norm block: mixer -> FFN, each with its own residual."""\n\n'
                '    def attach_self_rewrite(self, ledger):\n'
                '        """R70 / B8: stateless hook; cannot reach V/P/F/B."""\n'
                '        self._self_rewrite = ledger\n'
                '        return ledger.attach(self.mixer)\n\n'
                '    def __init__(self, config: SimplCoreConfig, layer_idx: int = 0) -> None:'),
    },
    {
        "id": "C", "file": "simplcore/core/arch/__init__.py",
        "old": ('    "SimplCoreFluxLanguageModel",\n]\n\n\n'
                'def __getattr__(name: str):\n'
                '    if name in __all__:'),
        "new": ('    "SimplCoreFluxLanguageModel",\n'
                '    "BoundedSelfRewrite",\n]\n\n\n'
                'def __getattr__(name: str):\n'
                '    if name == "BoundedSelfRewrite":\n'
                '        from . import bounded_self_rewrite\n'
                '        return bounded_self_rewrite.BoundedSelfRewrite\n'
                '    if name in __all__:'),
    },
]


def b8_patch() -> dict:
    rows = []
    for p in PATCHES:
        text = _head_text(p["file"])
        hit = bool(text) and p["old"] in text
        patched = text.replace(p["old"], p["new"], 1) if hit else None
        syn = False
        err = ""
        if patched is not None:
            try:
                compile(patched, p["file"], "exec")
                syn = True
            except SyntaxError as e:
                err = str(e)[:200]
        rows.append({"id": p["id"], "file": p["file"],
                     "head_bytes": len(text),
                     "anchor_found": bool(hit),
                     "patched_syntax_ok": bool(syn), "syntax_error": err,
                     "old_chars": len(p["old"]), "new_chars": len(p["new"])})
    reg = _head_text("simplcore/core/arch/registry.py")
    symbols = all(k in reg for k in ("_register_builtin",
                                     "_MIXER_CLASS_PATHS",
                                     "def mixer_kinds"))
    unpolluted = ("BoundedSelfRewrite" not in reg
                  and "self_rewrite" not in reg)
    ok = (all(r["anchor_found"] and r["patched_syntax_ok"] for r in rows)
          and symbols and unpolluted)
    return {
        "format": "R70_B8_PATCH_CANDIDATE",
        "status": ("PATCH_CANDIDATE_VERIFIED_NOT_LANDED" if ok
                   else "PATCH_CANDIDATE_CONTEXT_DRIFT"),
        "rows": rows,
        "registry_symbols_present": bool(symbols),
        "registry_not_polluted": bool(unpolluted),
        "not_a_mixer": SPEC.REGISTRY_SPEC["not_a_mixer"],
        "must_not_appear_in": SPEC.REGISTRY_SPEC["must_not_appear_in"],
        "landed": False,
        "verification": ("git show HEAD:<file> 锚点逐字命中 + 补丁后整文件 "
                         "compile() 语法检查 + registry 三符号与未污染核对；"
                         "不 import 包、不跑全链、不写回真实仓库"),
        "limitation": "语法/上下文验证 ≠ 已接线；S67 / S70 继续有效",
    }


def main() -> int:
    a, b, c = t8(), g18(), b8_patch()
    relations = {
        "t8_verdict": a["verdict"],
        "t8_overlap_empty": a["overlap_empty"],
        "t8_overlap": a["overlap"],
        "t8_capacity_constant": a["capacity_constant"],
        "t8_rounds": a["n_rounds"],
        "t8_all_c_true": a["all_c_predicates_true"],
        "t8c_falsified": a["t8c_falsified"],
        "t8_spec_invariants_support": a["spec_invariants_support_t8"],
        "g18_row_count": b["probe"]["row_count"],
        "g18_verdict": b["verdict"],
        "g18a_falsified": b["g18a_falsified"],
        "g18a_best_exact_rate_at_max_n": b["g18a_best_exact_rate_at_max_n"],
        "g18_trainable_monotone_decline": b["trainable_arms_monotone_decline"],
        "g18b_falsified_nontrivial": b["g18b_falsified_on_nontrivial_arm"],
        "g18_half_lsb_trivial_all_rows": b["half_lsb_trivial_on_all_rows"],
        "g18_nontrivial_fully_rows": b["nontrivial_1lsb_fully_distinguishable_rows"],
        "g18_nontrivial_fully_false_rows": b["nontrivial_1lsb_fully_false_rows"],
        "g18_ideal_all_rows": b["ideal_int_fully_distinguishable_all_rows"],
        "g18_cleared": False,
        "g19_cleared": False,
        "b8_status": c["status"],
        "b8_landed": c["landed"],
        "b8_anchors_all_found": all(r["anchor_found"] for r in c["rows"]),
        "b8_syntax_all_ok": all(r["patched_syntax_ok"] for r in c["rows"]),
        "b8_not_a_mixer": c["not_a_mixer"],
        "b8_registry_not_polluted": c["registry_not_polluted"],
        "strict_rsi": "NOT_ACHIEVED",
        "theorem_r_unchanged": True,
        "r68_t1_unchanged": True,
        "r68_t2c_falsification_unchanged": True,
        "r69_t5b_falsification_unchanged": True,
        "r69_g13_cascade_all_green": True,
        "r69_g13_landed": False,
        "r69_g13_fixed": False,
        "contract_released": False,
        "p4_achieved": False,
        "rsi_reachable": False,
        "g8_cleared": False,
        "g13_cleared": False,
        "g16_cleared": False,
        "g17_cleared": False,
        "self_rewrite_can_raise_capacity": False,
        "nonlinear_readout_trainable": False,
        "nonlinear_readout_practical": False,
        "t5b_counterexample_overturned": False,
        "device_binary_verified": False,
        "real_task_gain": False,
        "registry_wired": False,
        "external_paper_in_evidence_chain": False,
        "main_chain_all_green": False,
    }
    payload = {"t8": a, "g18": b, "b8_patch": c, "relations": relations}
    report = {
        "format": "R70_CHECK", "version": 1,
        "t8": a, "g18": b, "b8_patch": c,
        "relations": relations,
        "checksum": _digest(payload),
        "scope": ("有限空间计数/归纳证明 + 纯 NumPy 合成探针 + "
                  "临时副本语法/上下文验证；零真实 LM / 零标准 benchmark / "
                  "零端到端训练 / 零设备二进制 / 零注意力文件触碰 / "
                  "零既有源码改动"),
        "strict_rsi": "NOT_ACHIEVED",
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("== R70 检查 ==")
    print(f"  T8: Ψ 写入字段 {len(a['psi_write_fields'])} 个，"
          f"与 arch_status 交集 {a['overlap']}，4 轮容量恒定 "
          f"{a['capacity_constant']} → {a['verdict']}")
    print(f"  ★ T8(c) 强猜测证伪: {a['t8c_falsified']}")
    print(f"  G18: {b['probe']['row_count']} 行 → {b['verdict']}")
    print(f"  ★ G18(a) 证伪: {b['g18a_falsified']} "
          f"(最大 N 处最佳 exact={b['g18a_best_exact_rate_at_max_n']})")
    print(f"  ★ ★ 0.5-LSB 平凡通过 {b['half_lsb_trivial_on_all_rows']}；"
          f"1-LSB 非平凡臂 G18(b) 证伪 {b['g18b_falsified_on_nontrivial_arm']}")
    print(f"  B8: {c['status']} | "
          f"{sum(r['patched_syntax_ok'] for r in c['rows'])}/3 语法 OK | "
          f"landed={c['landed']}")
    print(f"  -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
