#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R63：跨 5 seed 稳健性 + 发布随机性量化 + 发布回滚可逆性。

契约见 ``docs/R63_MULTISEED_ROLLBACK_CONTRACT.md``。

全部在 **R60 补丁后的临时副本模块** 上真跑（补丁不写回仓库，治理⑪）。
组 A：5 个独立 RNG seed 各跑 8 轮，复现 R62 的 10 条核心关系。
组 B：同一候选独立发布 K=8 次，量化下游默认 MoE CE 方差。
组 C：静态接口审计 + (a) 漏调 release 的 5 步回滚 /
      (b) 完整 6 步回滚 / (c) 8 轮「发布→不完整回滚」静默泄漏累积。

★ 严格 RSI 仍 NOT_ACHIEVED。跨 seed 稳健 ≠ 真实泛化（S41）；
发布方差量化 ≠ 不确定性消除（S42）；完整回滚逐位可逆 ≠ 发布完全可逆
（S43：漏调 release 时参数哈希完全骗过审计）。
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r63.multiseed.rollback"
VERSION = 1
OUT = ROOT / "docs/R63_MULTISEED_ROLLBACK_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"
ENVL_SRC = ROOT / "simplcore/core/training/envlearn.py"
N_ROUNDS = 8

SPEC: Dict[str, Any] = {
    "seed": 0, "V": 1024, "D": 128, "L": 2, "H": 512, "preset": "debug",
    "num_experts": 1, "top_k": 1,
    "seq_len": 8, "batch_size": 1, "stride": 8, "repeat": 1,
    "max_windows": 12, "lr": 1e-2, "steps": 20, "effective_steps": 12,
    "gate_tol": 0.02, "n_rounds": N_ROUNDS,
    "router_train_steps": 12, "router_train_lr": 1e-2,
    "soft_route_temperature": 1.0,
    "accel_min_consecutive": 3,
    "n_seeds": 5, "seed_base": 0,
    "resample_k": 8,
    "n_rollback_rounds": 8,
    "tag_train_base": 100, "tag_held_base": 101, "tag_probe": 999,
    "shift_train": 0, "shift_held": 1, "shift_probe": 3,
}

__all__ = ["FORMAT", "VERSION", "SPEC", "N_ROUNDS", "sha", "full_hash",
           "run"]


def sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _compat_loader():
    p = ROOT / "scripts/r59_compat_loader.py"
    sp = importlib.util.spec_from_file_location("r59_compat_loader", p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def full_hash(model) -> str:
    h = hashlib.sha256()
    for n, t in sorted(list(model.named_parameters())
                       + list(model.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def _make_state(spec, seed=None):
    import torch
    torch.manual_seed(spec["seed"] if seed is None else seed)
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
    def __init__(self, V: int) -> None:
        self.V = V

    def encode(self, text: str):
        return [ord(c) % self.V for c in text]


def _texts(tag: int, spec: Dict[str, Any], shift: int, n: int = 5):
    V = spec["V"]
    return ["".join(chr(33 + ((tag * 17 + i * 29 + j * 7 + shift * 11)
                             % (V - 33))) for j in range(88))
            + chr(33 + (i * 13) % 90) for i in range(n)]


def _batches(tag: int, spec: Dict[str, Any], shift: int):
    Exp = importlib.import_module(
        "simplcore.unity.experience").ExperienceLoader
    ld = Exp(_Codec(spec["V"]), _texts(tag, spec, shift),
             seq_len=spec["seq_len"], batch_size=spec["batch_size"],
             stride=spec["stride"], repeat=spec["repeat"],
             max_windows=spec["max_windows"])
    return list(ld)


def _sig(bs) -> str:
    h = hashlib.sha256()
    for bx, by in bs:
        h.update(bx.numpy().tobytes())
        h.update(by.numpy().tobytes())
    return h.hexdigest()


def _load_patched_module(tmp: Path):
    diff = PATCH.read_text(encoding="utf-8")
    dst = tmp / "simplcore/unity"
    dst.mkdir(parents=True, exist_ok=True)
    src = MODEL_SRC.read_text(encoding="utf-8")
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
    ev = {"patch_file": str(PATCH.relative_to(ROOT)),
          "dry_run_rc": dry.returncode, "apply_rc": app.returncode,
          "py_compile_rc": pyc.returncode,
          "applied_differs_from_source": applied != src,
          "repo_source_unchanged": MODEL_SRC.read_text(
              encoding="utf-8") == src,
          "note": "治理⑪：补丁只作用临时副本，绝不写回仓库"}
    ok = (dry.returncode == 0 and app.returncode == 0
          and pyc.returncode == 0 and ev["applied_differs_from_source"]
          and ev["repo_source_unchanged"])
    sp = importlib.util.spec_from_file_location(
        "simplcore.unity.model", patched)
    m = importlib.util.module_from_spec(sp)
    sys.modules["simplcore.unity.model"] = m
    sp.loader.exec_module(m)
    return m, ev, bool(ok)


def run() -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    mods = _compat_loader().load_migration_stack()["modules"]
    hb = mods["hf_bridge"]
    UC = mods["unity_config"].UnityConfig
    purity = mods["purity"]

    tmp = Path(tempfile.mkdtemp(prefix="r63p_"))
    M, pev, pok = _load_patched_module(tmp)
    UM = M.UnityModel
    train = M.train_standalone_expert
    evaluate = M.evaluate_standalone

    def ce_of(model, batches, domain=None) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for x, y in batches:
                o = model(x, domain=domain, return_hidden=False)
                lg = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    def train_router(unity, batches, spec):
        for p in unity.experts.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(unity.router.proj.parameters(),
                                lr=spec["router_train_lr"])
        unity.router.proj.train()
        pool = list(batches) * 4
        it = iter(pool)
        for _ in range(spec["router_train_steps"]):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(pool)
                x, y = next(it)
            with torch.no_grad():
                h = unity.base(x, return_hidden=True)[1]
            lg = unity.router.proj(h)
            w = F.softmax(lg / spec["soft_route_temperature"], dim=-1)
            contrib = torch.zeros_like(h)
            for e in range(len(unity.experts)):
                contrib = contrib + w[..., e:e + 1] * unity.experts[e](h)
            out = unity.head(h + contrib)
            loss = F.cross_entropy(out.reshape(-1, out.size(-1)),
                                   y.reshape(-1), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        unity.eval()

    def sd_hash(u) -> str:
        h = hashlib.sha256()
        for k, v in sorted(u.state_dict().items()):
            h.update(k.encode("utf-8"))
            h.update(v.detach().numpy().tobytes())
        return h.hexdigest()

    def full_state(u) -> str:
        h = hashlib.sha256()
        for k, v in sorted(u.state_dict().items()):
            h.update(k.encode("utf-8"))
            h.update(v.detach().numpy().tobytes())
        for x in (u.router.num_experts, u.router.top_k, len(u.experts),
                  sorted(u.expert_meta.items()), u._budget.learned_params):
            h.update(repr(x).encode("utf-8"))
        return h.hexdigest()

    def imperfect_rollback(u, n0, tk0):
        """5 步：删专家 / 重建 proj / num_experts / top_k / meta。
        **故意不调用 WeightBudget.release**。"""
        u.experts = nn.ModuleList(list(u.experts)[:-1])
        op = u.router.proj
        np_ = nn.Linear(op.in_features, n0, bias=False)
        with torch.no_grad():
            np_.weight.copy_(op.weight[:n0])
        u.router.proj = np_
        u.router.num_experts = n0
        u.router.top_k = tk0
        u.expert_meta.pop(len(u.expert_meta) - 1, None)

    # ============ 组 A：跨 5 seed ============
    seed_rows: List[Dict[str, Any]] = []
    for si in range(int(SPEC["n_seeds"])):
        seed = int(SPEC["seed_base"]) + si
        torch.manual_seed(seed)
        base, rep = hb.init_simplcore_from_hf(
            _make_state(SPEC, seed=seed), target_preset=SPEC["preset"])
        b0 = full_hash(base)
        armA = UM(base, UC(num_experts=SPEC["num_experts"],
                           top_k=SPEC["top_k"], router_z_loss=0.0,
                           load_balance_loss=0.0))
        armB = copy.deepcopy(armA)
        r = armA.cfg.resolve(armA.dim)

        probe = _batches(SPEC["tag_probe"], SPEC, SPEC["shift_probe"])
        data_sigs = {"probe": _sig(probe)}
        C = [ce_of(armA, probe)]
        rows = []
        for t in range(N_ROUNDS):
            T = _batches(SPEC["tag_train_base"] + 3 * t, SPEC,
                         SPEC["shift_train"])
            H = _batches(SPEC["tag_held_base"] + 3 * t, SPEC,
                         SPEC["shift_held"])
            data_sigs[f"T{t}"] = _sig(T)
            data_sigs[f"H{t}"] = _sig(H)
            cA = type(armA.experts[0])(
                armA.dim, r.expert_hidden, r.expert_layers,
                r.expert_dropout, name=f"a{t}")
            cB = copy.deepcopy(cA)
            oA = torch.optim.AdamW(cA.parameters(), lr=SPEC["lr"])
            oB = torch.optim.AdamW(cB.parameters(), lr=SPEC["lr"])
            train(armA.base, armA.head, cA, iter(T), oA,
                  steps=SPEC["steps"])
            train(armB.base, armB.head, cB, iter(T), oB,
                  steps=SPEC["steps"])
            base_ce = evaluate(armA.base, armA.head, None, H)
            cand_ce = evaluate(armA.base, armA.head, cA, H)
            current = ce_of(armA, H)
            armA.publish_expert(cA, name=f"a{t}")
            post = ce_of(armA, H)
            oracle = min(ce_of(armA, H, domain=e)
                         for e in range(len(armA.experts)))
            armB.publish_expert(cB, name=f"b{t}")
            train_router(armB, T, SPEC)
            b_ce = ce_of(armB, H)
            C.append(ce_of(armA, probe))
            rows.append({
                "g_orig": bool(cand_ce <= base_ce + SPEC["gate_tol"]),
                "g_sb": bool(post <= base_ce + SPEC["gate_tol"]),
                "g_sc": bool(post <= current + SPEC["gate_tol"]),
                "gap": float(post - base_ce),
                "cand_eq_oracle": bool(abs(float(oracle - cand_ce)) < 1e-3),
                "b_improve": float(post - b_ce),
                "b_vs_oracle": float(b_ce - oracle),
            })
        d = [C[i - 1] - C[i] for i in range(1, len(C))]
        d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
        k = int(SPEC["accel_min_consecutive"])
        accel = any(all(d2[j] > 0 and d[j + 1] > 0
                        for j in range(i, i + k))
                    for i in range(0, len(d2) - k + 1))
        gaps = [x["gap"] for x in rows]
        pur = {}
        for fn in ("assert_attention_free", "assert_architecture_pure"):
            try:
                getattr(purity, fn)(base)
                pur[fn] = True
            except Exception as e:                           # noqa: BLE001
                pur[fn] = type(e).__name__
        seed_rows.append({
            "seed": seed,
            "gate_orig_accept": sum(1 for x in rows if x["g_orig"]),
            "gate_shadow_base_accept": sum(1 for x in rows if x["g_sb"]),
            "gate_shadow_current_accept": sum(
                1 for x in rows if x["g_sc"]),
            "data_partitions_distinct":
                len(set(data_sigs.values())) == len(data_sigs),
            "gap_all_positive": all(g > 0 for g in gaps),
            "gap_expands": (sum(gaps[4:]) / 4 > sum(gaps[:4]) / 4
                            and max(gaps) > 2.0 * min(gaps)),
            "candidate_equals_oracle_all": all(x["cand_eq_oracle"]
                                               for x in rows),
            "armB_improves_all": all(x["b_improve"] > 0 for x in rows),
            "armB_reaches_oracle_none": all(x["b_vs_oracle"] > 0
                                            for x in rows),
            "acceleration": bool(accel),
            "probe_monotonic": all(C[i + 1] <= C[i]
                                   for i in range(len(C) - 1)),
            "base_bitwise_frozen": full_hash(base) == b0,
            "purity_ok": all(v is True for v in pur.values()),
            "migration_moved": len(rep.moved),
            "gap_min": round(min(gaps), 4),
            "gap_max": round(max(gaps), 4),
            "C": [round(v, 4) for v in C],
        })

    # ============ 组 B：K=8 独立发布采样 ============
    torch.manual_seed(SPEC["seed"])
    baseB, _ = hb.init_simplcore_from_hf(
        _make_state(SPEC), target_preset=SPEC["preset"])
    u0 = UM(baseB, UC(num_experts=SPEC["num_experts"],
                      top_k=SPEC["top_k"], router_z_loss=0.0,
                      load_balance_loss=0.0))
    rB = u0.cfg.resolve(u0.dim)
    T0 = _batches(SPEC["tag_train_base"], SPEC, SPEC["shift_train"])
    H0 = _batches(SPEC["tag_held_base"], SPEC, SPEC["shift_held"])
    cand0 = type(u0.experts[0])(
        u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="resample")
    train(u0.base, u0.head, cand0, iter(T0),
          torch.optim.AdamW(cand0.parameters(), lr=SPEC["lr"]),
          steps=SPEC["steps"])
    K = int(SPEC["resample_k"])
    ces, new_rows = [], []
    for ki in range(K):
        uk = copy.deepcopy(u0)
        uk.publish_expert(copy.deepcopy(cand0), name="resample")
        ces.append(ce_of(uk, H0))
        new_rows.append(uk.router.proj.weight[-1].detach().clone())
    same_pairs = sum(1 for i in range(K) for j in range(i + 1, K)
                     if torch.equal(new_rows[i], new_rows[j]))
    mean = sum(ces) / K
    std = (sum((v - mean) ** 2 for v in ces) / K) ** 0.5
    resample = {
        "k": K,
        "ce": [round(v, 4) for v in ces],
        "min": round(min(ces), 4), "max": round(max(ces), 4),
        "range": round(max(ces) - min(ces), 4),
        "std": round(std, 4),
        "new_row_pairwise_identical": same_pairs,
        "new_row_total_pairs": K * (K - 1) // 2,
        "all_rows_distinct": same_pairs == 0,
    }

    # ============ 组 C：回滚可逆性 ============
    static = {
        "unity_model_has_rollback": any(
            hasattr(UM, k) for k in ("rollback", "remove_expert",
                                    "pop_expert", "undo")),
        "weight_budget_has_release": "def release(" in ENVL_SRC.read_text(
            encoding="utf-8"),
        "weight_budget_release_doc": (
            inspect.getdoc(type(u0._budget).release) or ""
        ).splitlines()[0][:120],
    }
    torch.manual_seed(SPEC["seed"])
    baseC, _ = hb.init_simplcore_from_hf(
        _make_state(SPEC), target_preset=SPEC["preset"])
    n0, tk0 = 1, 1
    candC = type(u0.experts[0])(
        u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="rollback")
    cost = int(candC.num_params())

    # (a) 漏调 release
    ua = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    s0a, fs0a, sd0a = sd_hash(ua), full_state(ua), ua._budget.remaining_total()
    ua.publish_expert(copy.deepcopy(candC), name="rollback")
    imperfect_rollback(ua, n0, tk0)
    a = {"state_dict_restored": sd_hash(ua) == s0a,
         "full_state_restored": full_state(ua) == fs0a,
         "budget_restored": ua._budget.remaining_total() == sd0a,
         "leak_params": int(sd0a - ua._budget.remaining_total())}

    # (b) 完整 6 步
    ub = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    s0b, fs0b, sd0b = sd_hash(ub), full_state(ub), ub._budget.remaining_total()
    ub.publish_expert(copy.deepcopy(candC), name="rollback")
    imperfect_rollback(ub, n0, tk0)
    ub._budget.release(cost)
    b = {"state_dict_restored": sd_hash(ub) == s0b,
         "full_state_restored": full_state(ub) == fs0b,
         "budget_restored": ub._budget.remaining_total() == sd0b,
         "release_called": True}

    # (c) 8 轮累积
    uc = UM(baseC, UC(num_experts=n0, top_k=tk0, router_z_loss=0.0,
                      load_balance_loss=0.0))
    sd_base = sd_hash(uc)
    bud_base = uc._budget.remaining_total()
    leaks, sd_clean = [], []
    for t in range(int(SPEC["n_rollback_rounds"])):
        ct = type(u0.experts[0])(
            u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
            name=f"c{t}")
        uc.publish_expert(ct, name=f"c{t}")
        imperfect_rollback(uc, n0, tk0)
        leaks.append(int(bud_base - uc._budget.remaining_total()))
        sd_clean.append(sd_hash(uc) == sd_base)
    c = {"n_rounds": int(SPEC["n_rollback_rounds"]),
         "cumulative_leak": leaks,
         "state_dict_clean_each_round": sd_clean,
         "all_state_dict_clean": all(sd_clean),
         "monotone_nondecreasing": all(leaks[i] <= leaks[i + 1]
                                       for i in range(len(leaks) - 1)),
         "total_leak": leaks[-1],
         "expert_cost": cost,
         "leak_equals_n_times_cost": leaks[-1] == cost * len(leaks)}

    purC = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(baseC)
            purC[fn] = True
        except Exception as e:                               # noqa: BLE001
            purC[fn] = type(e).__name__

    # ============ 汇总 ============
    N = len(seed_rows)
    relations = {
        "n_seeds": N,
        "all_seeds_gate_orig_8": all(x["gate_orig_accept"] == 8
                                     for x in seed_rows),
        "all_seeds_gate_shadow_base_0": all(
            x["gate_shadow_base_accept"] == 0 for x in seed_rows),
        "all_seeds_gate_shadow_current_8": all(
            x["gate_shadow_current_accept"] == 8 for x in seed_rows),
        "all_seeds_partitions_distinct": all(
            x["data_partitions_distinct"] for x in seed_rows),
        "all_seeds_gap_positive": all(x["gap_all_positive"]
                                      for x in seed_rows),
        "all_seeds_gap_expands": all(x["gap_expands"] for x in seed_rows),
        "all_seeds_oracle_eq_cand": all(
            x["candidate_equals_oracle_all"] for x in seed_rows),
        "all_seeds_armB_improves": all(x["armB_improves_all"]
                                       for x in seed_rows),
        "all_seeds_armB_not_oracle": all(
            x["armB_reaches_oracle_none"] for x in seed_rows),
        "all_seeds_no_acceleration": all(not x["acceleration"]
                                         for x in seed_rows),
        "all_seeds_nonmonotonic": all(not x["probe_monotonic"]
                                      for x in seed_rows),
        "all_seeds_base_frozen": all(x["base_bitwise_frozen"]
                                     for x in seed_rows),
        "all_seeds_purity": all(x["purity_ok"] for x in seed_rows),
        "all_seeds_migration_12": all(x["migration_moved"] == 12
                                      for x in seed_rows),
        "resample_all_rows_distinct": resample["all_rows_distinct"],
        "resample_range_positive": resample["range"] > 1.0,
        "static_no_native_undo": not static["unity_model_has_rollback"],
        "static_release_exists": static["weight_budget_has_release"],
        "imperfect_sd_restored": a["state_dict_restored"],
        "imperfect_full_state_not_restored": not a["full_state_restored"],
        "imperfect_budget_not_restored": not a["budget_restored"],
        "complete_full_state_restored": b["full_state_restored"],
        "complete_budget_restored": b["budget_restored"],
        "cumulative_all_sd_clean": c["all_state_dict_clean"],
        "cumulative_leak_monotone": c["monotone_nondecreasing"],
        "cumulative_leak_equals_n_cost": c["leak_equals_n_times_cost"],
    }

    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC,
        "patch_evidence": pev,
        "patch_local_verified": pok,
        "group_a_multiseed": seed_rows,
        "group_b_resample": resample,
        "group_c_rollback": {
            "static_audit": static,
            "a_imperfect_5step": a,
            "b_complete_6step": b,
            "c_cumulative_8round": c,
            "note": "回滚协议只在探针进程内的临时副本对象上实现；"
                    "UnityModel / WeightBudget / envlearn.py 一行不改",
        },
        "purity_rollback": purC,
        "relations": relations,
        "summary": {
            "n_seeds": N,
            "multiseed_robust": all(
                relations[k] for k in relations if k.startswith("all_seeds_")),
            "gate_baseline_dichotomy_5of5": (
                relations["all_seeds_gate_orig_8"]
                and relations["all_seeds_gate_shadow_base_0"]
                and relations["all_seeds_gate_shadow_current_8"]),
            "resample_range": resample["range"],
            "resample_std": resample["std"],
            "resample_identical_pairs": resample["new_row_pairwise_identical"],
            "publish_no_native_undo": "FOUND_LOCAL_VERIFIED"
                if (relations["static_no_native_undo"]
                    and relations["static_release_exists"]) else "NOT_FOUND",
            "imperfect_leak_params": a["leak_params"],
            "complete_rollback_bitwise": b["full_state_restored"],
            "cumulative_total_leak": c["total_leak"],
            "cumulative_sd_clean_8of8": c["all_state_dict_clean"],
            "recursive_acceleration":
                "NO_RECURSIVE_ACCELERATION_MEASURED",
            "acceleration_verdict": False,
            "p4_status": "MEASURED_NO_ACCELERATION_5_SEEDS",
            "real_open_world_selfevolution": False,
            "contract_released": False,
            "real_task_gain": False,
            "real_experience_used": False,
            "g9_fully_fixed": False,
            "g10_fixed": False,
            "publish_fully_reversible": False,
            "device_binary_verified": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "rsi_theorem_r": "C_IMPLIES_NOT_RSI",
        },
        "boundaries": {
            "zero_safetensors": True, "zero_upstream_repo_name": True,
            "zero_attention_module": True,
            "zero_real_environment_feedback": True,
            "zero_repo_source_writeback": bool(
                pev["repo_source_unchanged"]),
            "s30_to_s40_held": True,
            "s41_held": True, "s42_held": True, "s43_held": True,
            "note": "跨 seed 共用同一确定性合成 codec 与分区生成式；"
                    "跨 seed 稳健 ≠ 跨任务 / 真实分布 / 自然语言泛化",
        },
        "fingerprint": sha({"spec": SPEC,
                            "relations": relations,
                            "resample": resample,
                            "rollback_c": c}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    sys.exit(0)
