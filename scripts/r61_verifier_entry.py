#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R61 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

不加载 ``r59_compat_loader`` / ``r60_closed_loop_probe`` /
``r61_multi_round_probe`` / ``validate_r61`` / R46–R60 被验证对象。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
3×8+1 批数据、自己读 patch 并应用到**自己的临时副本**、
``py_compile``、重载补丁模块、自己重放 8 轮三臂 CE 与 Δ/Δ²。

★ ``torch_imported=true`` 是**正向断言**（与 R56/R59/R60 同口径），
与 R55/R57/R58 的 `false` 如实并列、不统一。

    python3 scripts/r61_verifier_entry.py < witness.json
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r61.witness"
VERSION = 1
_KEYS = {"format", "version", "spec", "expected_summary",
         "expected_relations", "expected_fixed", "checksum"}
_FORBIDDEN = (
    "confidence", "score", "weight", "selector", "passed", "verdict",
    "g8_cleared", "d1_repaired", "device_binary_verified",
    "device_verified", "ptx_hsaco_present", "l3b_achieved",
    "strict_rsi_achieved", "rsi_achieved", "rsi_reachable_in_c",
    "contract_released", "open_world_selfevolution_achieved",
    "selfevolution_achieved", "real_task_gain", "real_experience_used",
    "real_generalization", "held_out_implies_real_generalization",
    "recursive_acceleration", "p4_achieved", "acceleration_achieved",
    "gate_inference_match", "gate_ce_is_model_ce",
    "real_1b_weights_migrated", "patches_applied_to_repo",
    "base_update_law_changed", "base_modified",
    "unpatched_closed_loop_verified", "self_score",
)
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "real_open_world_selfevolution": False,
    "real_task_gain": False,
    "real_experience_used": False,
    "device_binary_verified": False,
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION",
}
N_ROUNDS = 8


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _aliases() -> Dict[str, Any]:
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


def _state(spec):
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


class _Codec:
    def __init__(self, V): self.V = V
    def encode(self, text): return [ord(c) % self.V for c in text]


def _texts(tag, spec, shift, n=5):
    V = spec["V"]
    return ["".join(chr(33 + ((tag * 17 + i * 29 + j * 7 + shift * 11)
                             % (V - 33))) for j in range(88))
            + chr(33 + (i * 13) % 90) for i in range(n)]


def _batches(tag, spec, shift):
    Exp = importlib.import_module(
        "simplcore.unity.experience").ExperienceLoader
    ld = Exp(_Codec(spec["V"]), _texts(tag, spec, shift),
             seq_len=spec["seq_len"], batch_size=spec["batch_size"],
             stride=spec["stride"], repeat=spec["repeat"],
             max_windows=spec["max_windows"])
    return list(ld)


def _sig(bs):
    h = hashlib.sha256()
    for bx, by in bs:
        h.update(bx.numpy().tobytes()); h.update(by.numpy().tobytes())
    return h.hexdigest()


def _fhash(m):
    h = hashlib.sha256()
    for n, t in sorted(list(m.named_parameters())
                       + list(m.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    sp = w["spec"]
    aliases = _aliases()
    hb = importlib.import_module("simplcore.core.model.hf_bridge")
    purity = importlib.import_module("simplcore.core.arch.purity")
    UC = importlib.import_module("simplcore.unity.config").UnityConfig

    # 补丁：独立应用到自己的临时副本
    diff = (ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch").read_text(
        encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="r61v_"))
    dst = tmp / "simplcore/unity"; dst.mkdir(parents=True)
    src = (ROOT / "simplcore/unity/model.py").read_text(encoding="utf-8")
    (dst / "model.py").write_text(src, encoding="utf-8")
    dry = subprocess.run(["patch", "--dry-run", "-p1", "-d", str(tmp)],
                         input=diff, capture_output=True, text=True,
                         timeout=60)
    app = subprocess.run(["patch", "-p1", "-d", str(tmp)],
                         input=diff, capture_output=True, text=True,
                         timeout=60)
    patched = dst / "model.py"
    pyc = subprocess.run([sys.executable, "-m", "py_compile",
                          str(patched)], capture_output=True, text=True,
                         timeout=60)
    applied = patched.read_text(encoding="utf-8")
    patch_ok = (dry.returncode == 0 and app.returncode == 0
                and pyc.returncode == 0 and applied != src
                and "_expand_router_for_new_expert()" in applied
                and (ROOT / "simplcore/unity/model.py").read_text(
                    encoding="utf-8") == src)
    sm = importlib.util.spec_from_file_location(
        "simplcore.unity.model", patched)
    M = importlib.util.module_from_spec(sm)
    sys.modules["simplcore.unity.model"] = M
    sm.loader.exec_module(M)
    UM, train, evaluate = M.UnityModel, M.train_standalone_expert, \
        M.evaluate_standalone

    torch.manual_seed(sp["seed"])
    base, rep = hb.init_simplcore_from_hf(
        _state(sp), target_preset=sp["preset"])
    b0 = _fhash(base)
    u = UM(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                    router_z_loss=0.0, load_balance_loss=0.0))
    r = u.cfg.resolve(u.dim)

    def ce_of(model, batches, domain=None):
        model.eval(); total, n = 0.0, 0
        with torch.no_grad():
            for x, y in batches:
                o = model(x, domain=domain, return_hidden=False)
                logits = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    probe = _batches(sp["tag_probe"], sp, sp["shift_probe"])
    sigs = {"probe": _sig(probe)}
    C = [ce_of(u, probe)]
    rows = []
    for t in range(N_ROUNDS):
        T = _batches(sp["tag_train_base"] + 3 * t, sp, sp["shift_train"])
        H = _batches(sp["tag_held_base"] + 3 * t, sp, sp["shift_held"])
        sigs[f"T{t}"] = _sig(T); sigs[f"H{t}"] = _sig(H)
        cand = type(u.experts[0])(u.dim, r.expert_hidden, r.expert_layers,
                                  r.expert_dropout, name=f"r{t}")
        opt = torch.optim.AdamW(cand.parameters(), lr=sp["lr"])
        train(u.base, u.head, cand, iter(T), opt, steps=sp["steps"])
        base_ce = evaluate(u.base, u.head, None, H)
        cand_ce = evaluate(u.base, u.head, cand, H)
        before = ce_of(u, H)
        accept = bool(cand_ce <= base_ce + sp["gate_tol"])
        idx = u.publish_expert(cand, name=f"r{t}") if accept else None
        after = ce_of(u, H) if accept else before
        forced = ce_of(u, H, domain=idx) if accept else None
        C.append(ce_of(u, probe))
        rows.append({
            "accept": accept,
            "candidate_equals_forced": None if forced is None
                else bool(abs(float(forced - cand_ce)) < 1e-4),
            "gap": None if forced is None else float(after - cand_ce),
            "improved_current": bool(after < before),
        })
    d = [C[i - 1] - C[i] for i in range(1, len(C))]
    d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
    k = int(sp["accel_min_consecutive"])
    accel = any(all(d2[j] > 0 and d[j + 1] > 0 for j in range(i, i + k))
                for i in range(0, len(d2) - k + 1))
    pur = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(base); pur[fn] = True
        except Exception as e:                              # noqa: BLE001
            pur[fn] = type(e).__name__
    relations = {
        "n_rounds": N_ROUNDS,
        "held_out_accept": sum(1 for x in rows if x["accept"]),
        "data_partitions_distinct": len(set(sigs.values())) == len(sigs),
        "candidate_equals_forced_all": all(
            x["candidate_equals_forced"] is True for x in rows),
        "gap_all_positive": all(x["gap"] is not None and x["gap"] > 1.0
                                for x in rows),
        "gap_min": round(min(x["gap"] for x in rows), 4),
        "probe_monotonic": all(C[i + 1] <= C[i] for i in range(len(C) - 1)),
        "acceleration": bool(accel),
        "experts_end": len(u.experts),
        "experts_linear": len(u.experts) == 1 + len(rows),
        "base_frozen": _fhash(base) == b0,
        "purity_ok": all(v is True for v in pur.values()),
        "migration_moved": len(rep.moved),
    }
    return {"aliases": aliases, "patch_ok": bool(patch_ok),
            "relations": relations,
            "probe_sequence": [round(v, 4) for v in C],
            "delta2": [round(v, 4) for v in d2],
            "torch_imported": "torch" in sys.modules,
            "independent_replay": True}


def verify(w: Dict[str, Any]) -> Dict[str, Any]:
    reasons: List[str] = []
    checks: Dict[str, bool] = {}

    def chk(name, ok, why=""):
        checks[name] = bool(ok)
        if not ok:
            reasons.append(f"{name}: {why}")

    chk("format", w.get("format") == FORMAT
        and w.get("version") == VERSION, "format/version")
    extra = set(w) - _KEYS
    chk("field_whitelist", not extra, f"多出字段 {sorted(extra)}")
    chk("no_top_level_verdict", "verdict" not in w, "顶层不得自报 verdict")
    hits = [x for x in _FORBIDDEN if any(k == x for k in w)]
    chk("no_self_reported_verdict", not hits, f"含自报字段 {hits}")
    chk("checksum", w.get("checksum") == _sha(
        {k: w[k] for k in sorted(_KEYS - {"checksum"}) if k in w}),
        "canonical 校验和不匹配")
    sp = w.get("spec")
    need = ("seed", "V", "D", "L", "H", "preset", "num_experts", "top_k",
            "seq_len", "max_windows", "lr", "steps", "effective_steps",
            "gate_tol", "n_rounds", "accel_min_consecutive",
            "tag_train_base", "tag_held_base", "tag_probe",
            "shift_train", "shift_held", "shift_probe")
    chk("spec_shape", isinstance(sp, dict) and all(k in sp for k in need),
        "spec 字段不全")
    chk("n_rounds_fixed", isinstance(sp, dict)
        and sp.get("n_rounds") == 8, "轮数固定为 8")
    chk("accel_window_fixed", isinstance(sp, dict)
        and sp.get("accel_min_consecutive") == 3,
        "加速判据窗口固定为连续 3 轮")
    chk("effective_steps_fixed", isinstance(sp, dict)
        and sp.get("effective_steps") == 12, "有效步数固定 12")
    chk("gate_tol_fixed", isinstance(sp, dict)
        and sp.get("gate_tol") == 0.02, "门容差固定 0.02")
    chk("tags_fixed", isinstance(sp, dict)
        and sp.get("tag_train_base") == 100
        and sp.get("tag_held_base") == 101
        and sp.get("tag_probe") == 999
        and sp.get("shift_train") == 0 and sp.get("shift_held") == 1
        and sp.get("shift_probe") == 3, "分区生成参数固定")
    es = w.get("expected_summary")
    chk("expected_summary_shape", isinstance(es, dict)
        and es.get("held_out_accept") == "8/8"
        and es.get("gate_eval_inference_mismatch") == "FOUND_LOCAL_VERIFIED"
        and es.get("recursive_acceleration")
            == "NO_RECURSIVE_ACCELERATION_MEASURED"
        and es.get("probe_ce_monotonic") is False
        and es.get("experts_end") == 9
        and es.get("strict_rsi") == "NOT_ACHIEVED",
        "摘要期望被篡改")
    er = w.get("expected_relations")
    chk("expected_relations_shape", isinstance(er, dict)
        and er == {
            "n_rounds": 8, "held_out_accept": 8,
            "data_partitions_distinct": True,
            "candidate_equals_forced_all": True,
            "gap_all_positive": True, "probe_monotonic": False,
            "acceleration": False, "experts_end": 9,
            "experts_linear": True, "base_frozen": True,
            "purity_ok": True, "migration_moved": 12},
        "关系期望被篡改")
    chk("expected_fixed_shape", w.get("expected_fixed") == FIXED,
        "固定硬规则被篡改")

    rc = None
    if all(checks.values()):
        try:
            rc = _recompute(w)
        except Exception as e:                               # noqa: BLE001
            chk("recompute", False,
                f"独立重算异常 {type(e).__name__}: {e}")
    if rc is not None:
        chk("aliases_57_of_57", rc["aliases"]["all_registered"] is True
            and rc["aliases"]["n_ok"] == 57, "别名独立注册不符")
        chk("patch_local_verified", rc["patch_ok"] is True,
            "补丁 dry-run/apply/py_compile/不写回 不符")
        rel = rc["relations"]
        # gap_min 是连续量，不写进期望硬编码，单独用 >1.0 阈值判定
        rel_fixed = {k: v for k, v in rel.items() if k != "gap_min"}
        chk("relations_independent_recompute",
            rel_fixed == w["expected_relations"],
            f"独立重算关系不符 {rel_fixed}")
        chk("held_out_8_of_8", rel["held_out_accept"] == 8,
            "held-out 接受数不符")
        chk("gate_eval_inference_mismatch",
            rel["candidate_equals_forced_all"] is True
            and rel["gap_all_positive"] is True
            and rel["gap_min"] > 1.0,
            "门口径错位证据不符")
        chk("no_recursive_acceleration", rel["acceleration"] is False
            and rel["probe_monotonic"] is False,
            "Δ² 判据不符")
        chk("linear_expert_growth_1_to_9",
            rel["experts_end"] == 9 and rel["experts_linear"] is True,
            "专家线性加槽不符")
        chk("base_bitwise_frozen_and_pure",
            rel["base_frozen"] is True and rel["purity_ok"] is True,
            "主干冻结/纯度不符")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R61 验证器必须 torch_imported=true")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used",
            "device_binary_verified", "g8_cleared")),
        "固定硬规则被篡改（S35/S36/S37）")
    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks, "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons})}


def _main() -> int:
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        v = verify(json.loads(sys.stdin.read()))
    banned = ("r59_compat_loader", "r60_closed_loop_probe",
              "r61_multi_round_probe", "validate_r61", "validate_r60",
              "validate_r59", "independent_verifier")
    v["probe_module_loaded"] = any(
        b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
