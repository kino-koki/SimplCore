#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R63 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

不加载 ``r59_compat_loader`` / ``r60_*`` / ``r61_*`` / ``r62_*`` /
``r63_multiseed_rollback_probe`` / ``validate_r63`` / R46–R62 被验证对象。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
``py_compile``、重载补丁模块、自己复现可导软路由训练、
自己重放 5 seed × 8 轮五臂 CE / 三门 / 双 arm / Δ²、
K=8 独立发布采样、静态接口审计、(a)(b)(c) 三组回滚对照。

★ ``torch_imported=true`` 是**正向断言**（与 R56/R59/R60/R61/R62 同口径），
与 R55/R57/R58 的 `false` 如实并列、不统一。

    python3 scripts/r63_verifier_entry.py < witness.json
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
FORMAT = "simplcore.r63.witness"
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
    "multiseed_proves_real_generalization", "multiseed_proves_rsi",
    "multiseed_proves_theorem_r", "recursive_acceleration",
    "p4_achieved", "acceleration_achieved",
    "g9_fully_fixed", "g10_fixed", "gate_is_bug", "r61_overturned",
    "publication_deterministic", "router_row_deterministic",
    "publish_fully_reversible", "no_budget_leak",
    "state_dict_hash_sufficient", "release_auto_called",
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
    "g9_fully_fixed": False,
    "g10_fixed": False,
    "publish_fully_reversible": False,
    "device_binary_verified": False,
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION_5_SEEDS",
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


def _state(spec, seed):
    import torch
    torch.manual_seed(seed)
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


def _sd_hash(u):
    h = hashlib.sha256()
    for k, v in sorted(u.state_dict().items()):
        h.update(k.encode("utf-8")); h.update(v.detach().numpy().tobytes())
    return h.hexdigest()


def _full_state(u):
    h = hashlib.sha256()
    for k, v in sorted(u.state_dict().items()):
        h.update(k.encode("utf-8")); h.update(v.detach().numpy().tobytes())
    for x in (u.router.num_experts, u.router.top_k, len(u.experts),
              sorted(u.expert_meta.items()), u._budget.learned_params):
        h.update(repr(x).encode("utf-8"))
    return h.hexdigest()


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    sp = w["spec"]
    aliases = _aliases()
    hb = importlib.import_module("simplcore.core.model.hf_bridge")
    purity = importlib.import_module("simplcore.core.arch.purity")
    UC = importlib.import_module("simplcore.unity.config").UnityConfig

    diff = (ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch").read_text(
        encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="r63v_"))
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

    def ce_of(model, bs, domain=None):
        model.eval(); total, n = 0.0, 0
        with torch.no_grad():
            for x, y in bs:
                o = model(x, domain=domain, return_hidden=False)
                lg = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    def train_router(unity, bs):
        for p in unity.experts.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(unity.router.proj.parameters(),
                                lr=sp["router_train_lr"])
        unity.router.proj.train()
        pool = list(bs) * 4; it = iter(pool)
        for _ in range(sp["router_train_steps"]):
            try: x, y = next(it)
            except StopIteration: it = iter(pool); x, y = next(it)
            with torch.no_grad(): h = unity.base(x, return_hidden=True)[1]
            wgt = F.softmax(unity.router.proj(h)
                            / sp["soft_route_temperature"], dim=-1)
            con = torch.zeros_like(h)
            for e in range(len(unity.experts)):
                con = con + wgt[..., e:e + 1] * unity.experts[e](h)
            out = unity.head(h + con)
            loss = F.cross_entropy(out.reshape(-1, out.size(-1)),
                                   y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        unity.eval()

    def imperfect_rollback(u, n0, tk0):
        u.experts = nn.ModuleList(list(u.experts)[:-1])
        op = u.router.proj
        np_ = nn.Linear(op.in_features, n0, bias=False)
        with torch.no_grad(): np_.weight.copy_(op.weight[:n0])
        u.router.proj = np_; u.router.num_experts = n0
        u.router.top_k = tk0
        u.expert_meta.pop(len(u.expert_meta) - 1, None)

    # ---- 组 A：5 seed × 8 轮 ----
    seeds = []
    for si in range(int(sp["n_seeds"])):
        seed = int(sp["seed_base"]) + si
        torch.manual_seed(seed)
        base, rep = hb.init_simplcore_from_hf(
            _state(sp, seed), target_preset=sp["preset"])
        b0 = _fhash(base)
        armA = UM(base, UC(num_experts=sp["num_experts"],
                           top_k=sp["top_k"], router_z_loss=0.0,
                           load_balance_loss=0.0))
        armB = copy.deepcopy(armA)
        r = armA.cfg.resolve(armA.dim)
        probe = _batches(sp["tag_probe"], sp, sp["shift_probe"])
        sigs = {"probe": _sig(probe)}
        C = [ce_of(armA, probe)]
        rows = []
        for t in range(N_ROUNDS):
            T = _batches(sp["tag_train_base"] + 3 * t, sp, sp["shift_train"])
            H = _batches(sp["tag_held_base"] + 3 * t, sp, sp["shift_held"])
            sigs[f"T{t}"] = _sig(T); sigs[f"H{t}"] = _sig(H)
            cA = type(armA.experts[0])(
                armA.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
                name=f"a{t}")
            cB = copy.deepcopy(cA)
            oA = torch.optim.AdamW(cA.parameters(), lr=sp["lr"])
            oB = torch.optim.AdamW(cB.parameters(), lr=sp["lr"])
            train(armA.base, armA.head, cA, iter(T), oA, steps=sp["steps"])
            train(armB.base, armB.head, cB, iter(T), oB, steps=sp["steps"])
            bce = evaluate(armA.base, armA.head, None, H)
            cce = evaluate(armA.base, armA.head, cA, H)
            cur = ce_of(armA, H)
            armA.publish_expert(cA, name=f"a{t}")
            post = ce_of(armA, H)
            orc = min(ce_of(armA, H, domain=e)
                      for e in range(len(armA.experts)))
            armB.publish_expert(cB, name=f"b{t}")
            train_router(armB, T)
            b_ce = ce_of(armB, H)
            C.append(ce_of(armA, probe))
            rows.append({"g_orig": bool(cce <= bce + sp["gate_tol"]),
                         "g_sb": bool(post <= bce + sp["gate_tol"]),
                         "g_sc": bool(post <= cur + sp["gate_tol"]),
                         "gap": float(post - bce),
                         "oq": bool(abs(float(orc - cce)) < 1e-3),
                         "bi": float(post - b_ce),
                         "bo": float(b_ce - orc)})
        d = [C[i - 1] - C[i] for i in range(1, len(C))]
        d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
        k = int(sp["accel_min_consecutive"])
        accel = any(all(d2[j] > 0 and d[j + 1] > 0
                        for j in range(i, i + k))
                    for i in range(0, len(d2) - k + 1))
        gaps = [x["gap"] for x in rows]
        pur = {}
        for fn in ("assert_attention_free", "assert_architecture_pure"):
            try:
                getattr(purity, fn)(base); pur[fn] = True
            except Exception as e:                          # noqa: BLE001
                pur[fn] = type(e).__name__
        seeds.append({
            "go": sum(1 for x in rows if x["g_orig"]),
            "gsb": sum(1 for x in rows if x["g_sb"]),
            "gsc": sum(1 for x in rows if x["g_sc"]),
            "distinct": len(set(sigs.values())) == len(sigs),
            "gap_pos": all(g > 0 for g in gaps),
            "gap_exp": (sum(gaps[4:]) / 4 > sum(gaps[:4]) / 4
                        and max(gaps) > 2.0 * min(gaps)),
            "oq": all(x["oq"] for x in rows),
            "bi": all(x["bi"] > 0 for x in rows),
            "bo": all(x["bo"] > 0 for x in rows),
            "accel": bool(accel),
            "mono": all(C[i + 1] <= C[i] for i in range(len(C) - 1)),
            "frozen": _fhash(base) == b0,
            "pure": all(v is True for v in pur.values()),
            "moved": len(rep.moved),
            "gap_min": round(min(gaps), 4),
        })

    # ---- 组 B：K=8 独立发布 ----
    torch.manual_seed(sp["seed"])
    baseB, _ = hb.init_simplcore_from_hf(
        _state(sp, sp["seed"]), target_preset=sp["preset"])
    u0 = UM(baseB, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                      router_z_loss=0.0, load_balance_loss=0.0))
    rB = u0.cfg.resolve(u0.dim)
    T0 = _batches(sp["tag_train_base"], sp, sp["shift_train"])
    H0 = _batches(sp["tag_held_base"], sp, sp["shift_held"])
    cand0 = type(u0.experts[0])(
        u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="resample")
    train(u0.base, u0.head, cand0, iter(T0),
          torch.optim.AdamW(cand0.parameters(), lr=sp["lr"]),
          steps=sp["steps"])
    K = int(sp["resample_k"])
    ces, nrows = [], []
    for ki in range(K):
        uk = copy.deepcopy(u0)
        uk.publish_expert(copy.deepcopy(cand0), name="resample")
        ces.append(ce_of(uk, H0))
        nrows.append(uk.router.proj.weight[-1].detach().clone())
    same = sum(1 for i in range(K) for j in range(i + 1, K)
               if torch.equal(nrows[i], nrows[j]))
    rng = max(ces) - min(ces)

    # ---- 组 C：静态审计 + 三组回滚 ----
    static = {
        "no_undo": not any(hasattr(UM, k) for k in (
            "rollback", "remove_expert", "pop_expert", "undo")),
        "has_release": "def release(" in (
            ROOT / "simplcore/core/training/envlearn.py").read_text(
                encoding="utf-8"),
    }
    torch.manual_seed(sp["seed"])
    baseC, _ = hb.init_simplcore_from_hf(
        _state(sp, sp["seed"]), target_preset=sp["preset"])
    n0, tk0 = 1, 1
    candC = type(u0.experts[0])(
        u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="rollback")
    cost = int(candC.num_params())

    ua = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    s0a, fs0a, bud0a = _sd_hash(ua), _full_state(ua), \
        ua._budget.remaining_total()
    ua.publish_expert(copy.deepcopy(candC), name="rollback")
    imperfect_rollback(ua, n0, tk0)
    a = {"sd": _sd_hash(ua) == s0a, "fs": _full_state(ua) == fs0a,
         "bud": ua._budget.remaining_total() == bud0a,
         "leak": int(bud0a - ua._budget.remaining_total())}

    ub = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    s0b, fs0b, bud0b = _sd_hash(ub), _full_state(ub), \
        ub._budget.remaining_total()
    ub.publish_expert(copy.deepcopy(candC), name="rollback")
    imperfect_rollback(ub, n0, tk0)
    ub._budget.release(cost)
    bb = {"sd": _sd_hash(ub) == s0b, "fs": _full_state(ub) == fs0b,
          "bud": ub._budget.remaining_total() == bud0b}

    uc = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    sd_base, bud_base = _sd_hash(uc), uc._budget.remaining_total()
    leaks, sdclean = [], []
    for t in range(int(sp["n_rollback_rounds"])):
        ct = type(u0.experts[0])(
            u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
            name=f"c{t}")
        uc.publish_expert(ct, name=f"c{t}")
        imperfect_rollback(uc, n0, tk0)
        leaks.append(int(bud_base - uc._budget.remaining_total()))
        sdclean.append(_sd_hash(uc) == sd_base)
    c = {"all_clean": all(sdclean),
         "mono": all(leaks[i] <= leaks[i + 1]
                     for i in range(len(leaks) - 1)),
         "total": leaks[-1],
         "equals": leaks[-1] == cost * len(leaks)}

    N = len(seeds)
    relations = {
        "n_seeds": N,
        "all_seeds_gate_orig_8": all(x["go"] == 8 for x in seeds),
        "all_seeds_gate_shadow_base_0": all(x["gsb"] == 0 for x in seeds),
        "all_seeds_gate_shadow_current_8": all(x["gsc"] == 8 for x in seeds),
        "all_seeds_partitions_distinct": all(x["distinct"] for x in seeds),
        "all_seeds_gap_positive": all(x["gap_pos"] for x in seeds),
        "all_seeds_gap_expands": all(x["gap_exp"] for x in seeds),
        "all_seeds_oracle_eq_cand": all(x["oq"] for x in seeds),
        "all_seeds_armB_improves": all(x["bi"] for x in seeds),
        "all_seeds_armB_not_oracle": all(x["bo"] for x in seeds),
        "all_seeds_no_acceleration": all(not x["accel"] for x in seeds),
        "all_seeds_nonmonotonic": all(not x["mono"] for x in seeds),
        "all_seeds_base_frozen": all(x["frozen"] for x in seeds),
        "all_seeds_purity": all(x["pure"] for x in seeds),
        "all_seeds_migration_12": all(x["moved"] == 12 for x in seeds),
        "resample_all_rows_distinct": same == 0,
        "resample_range_positive": rng > 1.0,
        "static_no_native_undo": static["no_undo"],
        "static_release_exists": static["has_release"],
        "imperfect_sd_restored": a["sd"],
        "imperfect_full_state_not_restored": not a["fs"],
        "imperfect_budget_not_restored": not a["bud"],
        "complete_full_state_restored": bb["fs"],
        "complete_budget_restored": bb["bud"],
        "cumulative_all_sd_clean": c["all_clean"],
        "cumulative_leak_monotone": c["mono"],
        "cumulative_leak_equals_n_cost": c["equals"],
    }
    return {"aliases": aliases, "patch_ok": bool(patch_ok),
            "relations": relations,
            "continuous": {
                "resample_range": round(rng, 4),
                "resample_identical_pairs": same,
                "imperfect_leak": a["leak"],
                "cumulative_total_leak": c["total"],
                "expert_cost": cost,
                "seed_gate_counts": [(x["go"], x["gsb"], x["gsc"])
                                     for x in seeds],
                "seed_gap_min": min(x["gap_min"] for x in seeds),
            },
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
            "accel_min_consecutive", "n_seeds", "seed_base",
            "resample_k", "n_rollback_rounds", "tag_train_base",
            "tag_held_base", "tag_probe", "shift_train", "shift_held",
            "shift_probe")
    chk("spec_shape", isinstance(sp, dict) and all(k in sp for k in need),
        "spec 字段不全")
    chk("n_rounds_fixed", isinstance(sp, dict)
        and sp.get("n_rounds") == 8, "轮数固定为 8")
    chk("n_seeds_fixed", isinstance(sp, dict)
        and sp.get("n_seeds") == 5 and sp.get("seed_base") == 0,
        "跨 seed 数固定为 5、起点 0")
    chk("resample_k_fixed", isinstance(sp, dict)
        and sp.get("resample_k") == 8, "重采样 K 固定为 8")
    chk("rollback_rounds_fixed", isinstance(sp, dict)
        and sp.get("n_rollback_rounds") == 8, "累积回滚轮数固定为 8")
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
        and es.get("multiseed_robust") is True
        and es.get("gate_baseline_dichotomy_5of5") is True
        and es.get("publish_no_native_undo") == "FOUND_LOCAL_VERIFIED"
        and es.get("complete_rollback_bitwise") is True
        and es.get("publish_fully_reversible") is False
        and es.get("p4_status") == "MEASURED_NO_ACCELERATION_5_SEEDS"
        and es.get("strict_rsi") == "NOT_ACHIEVED",
        "摘要期望被篡改")
    er = w.get("expected_relations")
    chk("expected_relations_shape", isinstance(er, dict)
        and er == {
            "n_seeds": 5,
            "all_seeds_gate_orig_8": True,
            "all_seeds_gate_shadow_base_0": True,
            "all_seeds_gate_shadow_current_8": True,
            "all_seeds_partitions_distinct": True,
            "all_seeds_gap_positive": True,
            "all_seeds_gap_expands": True,
            "all_seeds_oracle_eq_cand": True,
            "all_seeds_armB_improves": True,
            "all_seeds_armB_not_oracle": True,
            "all_seeds_no_acceleration": True,
            "all_seeds_nonmonotonic": True,
            "all_seeds_base_frozen": True,
            "all_seeds_purity": True,
            "all_seeds_migration_12": True,
            "resample_all_rows_distinct": True,
            "resample_range_positive": True,
            "static_no_native_undo": True,
            "static_release_exists": True,
            "imperfect_sd_restored": True,
            "imperfect_full_state_not_restored": True,
            "imperfect_budget_not_restored": True,
            "complete_full_state_restored": True,
            "complete_budget_restored": True,
            "cumulative_all_sd_clean": True,
            "cumulative_leak_monotone": True,
            "cumulative_leak_equals_n_cost": True},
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
        chk("multiseed_5of5_robust",
            all(v is True for k, v in rel.items()
                if k.startswith("all_seeds_")),
            "5 seed 稳健性不符")
        chk("gate_baseline_dichotomy_5of5",
            all(t == (8, 0, 8) for t in rc["continuous"]
                ["seed_gate_counts"]),
            "5/5 门基线二分不符")
        chk("resample_all_distinct_and_range",
            rel["resample_all_rows_distinct"] is True
            and rel["resample_range_positive"] is True
            and rc["continuous"]["resample_identical_pairs"] == 0
            and rc["continuous"]["resample_range"] > 1.0,
            "发布随机性量化不符")
        chk("publish_no_native_undo",
            rel["static_no_native_undo"] is True
            and rel["static_release_exists"] is True,
            "静态接口审计不符（S43）")
        chk("imperfect_rollback_silent_leak",
            rel["imperfect_sd_restored"] is True
            and rel["imperfect_full_state_not_restored"] is True
            and rel["imperfect_budget_not_restored"] is True,
            "不完整回滚：参数干净但预算脏 不符")
        chk("complete_rollback_bitwise",
            rel["complete_full_state_restored"] is True
            and rel["complete_budget_restored"] is True,
            "完整 6 步回滚不符")
        chk("cumulative_silent_leak_8of8",
            rel["cumulative_all_sd_clean"] is True
            and rel["cumulative_leak_monotone"] is True
            and rel["cumulative_leak_equals_n_cost"] is True,
            "8 轮静默泄漏不符（S43）")
        chk("no_recursive_acceleration_5seeds",
            rel["all_seeds_no_acceleration"] is True
            and rel["all_seeds_nonmonotonic"] is True,
            "Δ² 判据 5/5 不符（S41）")
        # 连续量单独用阈值，不硬编码小数
        c = rc["continuous"]
        chk("magnitude_thresholds",
            c["imperfect_leak"] > 100000
            and c["cumulative_total_leak"]
                == c["expert_cost"] * 8
            and c["cumulative_total_leak"] > c["imperfect_leak"]
            and c["seed_gap_min"] > 1.0,
            "泄漏/损害量级不符")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R63 验证器必须 torch_imported=true")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "g10_fixed", "publish_fully_reversible",
            "device_binary_verified", "g8_cleared")),
        "固定硬规则被篡改（S41/S42/S43）")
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
              "r63_multiseed_rollback_probe", "validate_r63",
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
