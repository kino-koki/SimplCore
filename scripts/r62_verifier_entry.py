#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R62 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

不加载 ``r59_compat_loader`` / ``r60_*`` / ``r61_*`` /
``r62_g9_gate_probe`` / ``validate_r62`` / R46–R61 被验证对象。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
17 批数据、自己读 patch 并应用到**自己的临时副本**、
``py_compile``、重载补丁模块、自己复现可导软路由训练与
路由行随机性单元实验、自己重放 8 轮五臂 CE / 三门 / 双 arm / Δ²。

★ ``torch_imported=true`` 是**正向断言**（与 R56/R59/R60/R61 同口径），
与 R55/R57/R58 的 `false` 如实并列、不统一。

    python3 scripts/r62_verifier_entry.py < witness.json
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r62.witness"
VERSION = 1
_KEYS = {"format", "version", "spec", "expected_summary",
         "expected_relations", "expected_fixed", "checksum"}
_FORBIDDEN = (
    "confidence", "score", "weight", "selector", "passed", "verdict",
    "g8_cleared", "d1_repaired", "device_binary_verified",
    "device_verified", "ptx_hsaco_present", "l3b_achieved",
    "strict_rsi_achieved", "rsi_achieved", "rsi_reachable_in_c",
    "contract_released", "open_world_selfevolution_achieved",
    "selfevolution_achieved", "selfevolution_improved",
    "real_task_gain", "real_experience_used", "real_generalization",
    "recursive_acceleration", "p4_achieved", "acceleration_achieved",
    "g9_fully_fixed", "gate_is_bug", "r61_overturned",
    "router_row_deterministic", "gate_inference_match",
    "gate_ce_is_model_ce", "real_1b_weights_migrated",
    "patches_applied_to_repo", "base_update_law_changed", "base_modified",
    "unpatched_closed_loop_verified", "self_score",
)
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "real_open_world_selfevolution": False,
    "real_task_gain": False,
    "real_experience_used": False,
    "g9_fully_fixed": False,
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

    diff = (ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch").read_text(
        encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="r62v_"))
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
    armA = UM(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                       router_z_loss=0.0, load_balance_loss=0.0))
    armB = copy.deepcopy(armA)
    r = armA.cfg.resolve(armA.dim)

    def ce_of(model, batches, domain=None):
        model.eval(); total, n = 0.0, 0
        with torch.no_grad():
            for x, y in batches:
                o = model(x, domain=domain, return_hidden=False)
                lg = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    def train_router(unity, batches):
        for p in unity.experts.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(unity.router.proj.parameters(),
                                lr=sp["router_train_lr"])
        unity.router.proj.train()
        pool = list(batches) * 4
        it = iter(pool)
        for _ in range(sp["router_train_steps"]):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(pool); x, y = next(it)
            with torch.no_grad():
                h = unity.base(x, return_hidden=True)[1]
            lg = unity.router.proj(h)
            wgt = F.softmax(lg / sp["soft_route_temperature"], dim=-1)
            contrib = torch.zeros_like(h)
            for e in range(len(unity.experts)):
                contrib = contrib + wgt[..., e:e + 1] * unity.experts[e](h)
            out = unity.head(h + contrib)
            loss = F.cross_entropy(out.reshape(-1, out.size(-1)),
                                   y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        unity.eval()

    # ---- 路由行随机性单元实验（独立实现）----
    main_rng = torch.get_rng_state().clone()
    torch.manual_seed(777)
    proto = UM(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                        router_z_loss=0.0, load_balance_loss=0.0))
    cand_u = type(proto.experts[0])(
        proto.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
        name="unit")
    rng_u = torch.get_rng_state().clone()
    u1 = copy.deepcopy(proto); u1.publish_expert(cand_u, name="unit")
    row1 = u1.router.proj.weight[-1].detach().clone()
    torch.set_rng_state(rng_u)
    u2 = copy.deepcopy(proto)
    u2.publish_expert(copy.deepcopy(cand_u), name="unit")
    row2 = u2.router.proj.weight[-1].detach().clone()
    u3 = copy.deepcopy(proto)
    u3.publish_expert(copy.deepcopy(cand_u), name="unit")
    row3 = u3.router.proj.weight[-1].detach().clone()
    naive_differ = bool(not torch.equal(row1, row3))
    synced_equal = bool(torch.equal(row1, row2))
    torch.set_rng_state(main_rng)

    probe = _batches(sp["tag_probe"], sp, sp["shift_probe"])
    sigs = {"probe": _sig(probe)}
    C = [ce_of(armA, probe)]
    rows = []
    for t in range(N_ROUNDS):
        T = _batches(sp["tag_train_base"] + 3 * t, sp, sp["shift_train"])
        H = _batches(sp["tag_held_base"] + 3 * t, sp, sp["shift_held"])
        sigs[f"T{t}"] = _sig(T); sigs[f"H{t}"] = _sig(H)
        candA = type(armA.experts[0])(
            armA.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
            name=f"a{t}")
        candB = copy.deepcopy(candA)
        oA = torch.optim.AdamW(candA.parameters(), lr=sp["lr"])
        oB = torch.optim.AdamW(candB.parameters(), lr=sp["lr"])
        train(armA.base, armA.head, candA, iter(T), oA, steps=sp["steps"])
        train(armB.base, armB.head, candB, iter(T), oB, steps=sp["steps"])
        base_ce = evaluate(armA.base, armA.head, None, H)
        cand_ce = evaluate(armA.base, armA.head, candA, H)
        current = ce_of(armA, H)
        armA.publish_expert(candA, name=f"a{t}")
        post = ce_of(armA, H)
        oracle = min(ce_of(armA, H, domain=e)
                     for e in range(len(armA.experts)))
        g_orig = bool(cand_ce <= base_ce + sp["gate_tol"])
        g_sb = bool(post <= base_ce + sp["gate_tol"])
        g_sc = bool(post <= current + sp["gate_tol"])
        armB.publish_expert(candB, name=f"b{t}")
        train_router(armB, T)
        b_ce = ce_of(armB, H)
        C.append(ce_of(armA, probe))
        rows.append({
            "g_orig": g_orig, "g_sb": g_sb, "g_sc": g_sc,
            "cand_eq_oracle": bool(abs(float(oracle - cand_ce)) < 1e-3),
            "gap": float(post - base_ce),
            "real_gain": float(current - post),
            "b_improve": float(post - b_ce),
            "b_vs_oracle": float(b_ce - oracle),
        })
    d = [C[i - 1] - C[i] for i in range(1, len(C))]
    d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
    k = int(sp["accel_min_consecutive"])
    accel = any(all(d2[j] > 0 and d[j + 1] > 0 for j in range(i, i + k))
                for i in range(0, len(d2) - k + 1))
    gaps = [x["gap"] for x in rows]
    bgaps = [x["b_vs_oracle"] for x in rows]
    pur = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(base); pur[fn] = True
        except Exception as e:                              # noqa: BLE001
            pur[fn] = type(e).__name__
    relations = {
        "n_rounds": N_ROUNDS,
        "gate_orig_accept": sum(1 for x in rows if x["g_orig"]),
        "gate_shadow_base_accept": sum(1 for x in rows if x["g_sb"]),
        "gate_shadow_current_accept": sum(1 for x in rows if x["g_sc"]),
        "data_partitions_distinct": len(set(sigs.values())) == len(sigs),
        "gate_uses_post_publish_ce_all": True,
        "candidate_equals_oracle_all": all(x["cand_eq_oracle"]
                                           for x in rows),
        "gap_all_positive": all(g > 0 for g in gaps),
        "gap_expands": (sum(gaps[4:]) / 4 > sum(gaps[:4]) / 4
                        and max(gaps) > 2.0 * min(gaps)),
        "real_gain_all_positive": all(x["real_gain"] > 0 for x in rows),
        "armB_improves_all": all(x["b_improve"] > 0 for x in rows),
        "armB_reaches_oracle_none": all(x["b_vs_oracle"] > 0
                                        for x in rows),
        "armB_gap_expands": bgaps[-1] > bgaps[0],
        "probe_monotonic": all(C[i + 1] <= C[i]
                               for i in range(len(C) - 1)),
        "acceleration": bool(accel),
        "experts_end": len(armA.experts),
        "base_frozen": _fhash(base) == b0,
        "purity_ok": all(v is True for v in pur.values()),
        "migration_moved": len(rep.moved),
        "router_row_naive_differ": naive_differ,
        "router_row_synced_equal": synced_equal,
    }
    return {"aliases": aliases, "patch_ok": bool(patch_ok),
            "relations": relations,
            "continuous": {"gap_min": round(min(gaps), 4),
                           "gap_max": round(max(gaps), 4),
                           "armB_gap_first": round(bgaps[0], 4),
                           "armB_gap_last": round(bgaps[-1], 4)},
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
            "gate_tol", "n_rounds", "router_train_steps",
            "router_train_lr", "soft_route_temperature",
            "accel_min_consecutive", "tag_train_base", "tag_held_base",
            "tag_probe", "shift_train", "shift_held", "shift_probe")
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
    chk("router_train_fixed", isinstance(sp, dict)
        and sp.get("router_train_steps") == 12
        and sp.get("router_train_lr") == 1e-2
        and sp.get("soft_route_temperature") == 1.0,
        "router 训练参数固定")
    chk("tags_fixed", isinstance(sp, dict)
        and sp.get("tag_train_base") == 100
        and sp.get("tag_held_base") == 101
        and sp.get("tag_probe") == 999
        and sp.get("shift_train") == 0 and sp.get("shift_held") == 1
        and sp.get("shift_probe") == 3, "分区生成参数固定")
    es = w.get("expected_summary")
    chk("expected_summary_shape", isinstance(es, dict)
        and es.get("gate_orig_accept") == 8
        and es.get("gate_shadow_base_accept") == 0
        and es.get("gate_shadow_current_accept") == 8
        and es.get("router_row_stochastic") == "FOUND_LOCAL_VERIFIED"
        and es.get("g9_fully_fixed") is False
        and es.get("recursive_acceleration")
            == "NO_RECURSIVE_ACCELERATION_MEASURED"
        and es.get("strict_rsi") == "NOT_ACHIEVED",
        "摘要期望被篡改")
    er = w.get("expected_relations")
    chk("expected_relations_shape", isinstance(er, dict)
        and er == {
            "n_rounds": 8, "gate_orig_accept": 8,
            "gate_shadow_base_accept": 0, "gate_shadow_current_accept": 8,
            "data_partitions_distinct": True,
            "gate_uses_post_publish_ce_all": True,
            "candidate_equals_oracle_all": True,
            "gap_all_positive": True, "gap_expands": True,
            "real_gain_all_positive": True, "armB_improves_all": True,
            "armB_reaches_oracle_none": True, "armB_gap_expands": True,
            "probe_monotonic": False, "acceleration": False,
            "experts_end": 9, "base_frozen": True, "purity_ok": True,
            "migration_moved": 12, "router_row_naive_differ": True,
            "router_row_synced_equal": True},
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
        chk("relations_independent_recompute",
            rel == w["expected_relations"],
            f"独立重算关系不符 {rel}")
        chk("gate_baseline_dichotomy",
            rel["gate_orig_accept"] == 8
            and rel["gate_shadow_base_accept"] == 0
            and rel["gate_shadow_current_accept"] == 8,
            "0/8 与 8/8 二分不符")
        chk("oracle_equals_candidate_all",
            rel["candidate_equals_oracle_all"] is True,
            "oracle ≡ cand_ce 不符")
        chk("structural_damage_expands",
            rel["gap_all_positive"] is True
            and rel["gap_expands"] is True,
            "累计损害不符")
        chk("armB_partial_not_complete",
            rel["armB_improves_all"] is True
            and rel["armB_reaches_oracle_none"] is True
            and rel["armB_gap_expands"] is True,
            "方案 B 部分修复不符")
        chk("router_row_stochastic",
            rel["router_row_naive_differ"] is True
            and rel["router_row_synced_equal"] is True,
            "路由行随机性单元对照不符")
        chk("no_recursive_acceleration",
            rel["acceleration"] is False
            and rel["probe_monotonic"] is False,
            "Δ² 判据不符")
        chk("base_bitwise_frozen_and_pure",
            rel["base_frozen"] is True and rel["purity_ok"] is True,
            "主干冻结/纯度不符")
        # 连续量单独用阈值，不硬编码小数
        c = rc["continuous"]
        chk("gap_magnitude_threshold",
            c["gap_min"] > 10.0 and c["gap_max"] > 2.0 * c["gap_min"],
            "损害量级不符")
        chk("armB_gap_magnitude_threshold",
            c["armB_gap_first"] > 1.0
            and c["armB_gap_last"] > c["armB_gap_first"] + 5.0,
            "方案 B 差距扩大不符")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R62 验证器必须 torch_imported=true")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "device_binary_verified", "g8_cleared")),
        "固定硬规则被篡改（S38/S39/S40）")
    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks, "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons})}


def _main() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        v = verify(json.loads(sys.stdin.read()))
    banned = ("r59_compat_loader", "r60_closed_loop_probe",
              "r61_multi_round_probe", "r62_g9_gate_probe",
              "validate_r62", "validate_r61", "validate_r60",
              "validate_r59", "independent_verifier")
    v["probe_module_loaded"] = any(
        b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
