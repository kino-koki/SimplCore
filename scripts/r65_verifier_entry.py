#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R65 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

不加载 ``r59_compat_loader`` / ``r60_*``–``r65_*`` /
``r65_gate_calibration_probe`` / ``validate_r65`` / 被验证对象。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
``py_compile``、重载补丁模块、自己复现可导软路由训练 / 同步 RNG /
6 步结构回滚 / 7 步快照回滚，自己重放 5 seed × 7 策略 × 8 轮消融矩阵、
三套门判定、混淆矩阵、基线漂移、回滚轨迹对照与 Δ² 判定。

★ ``torch_imported=true`` 是**正向断言**（与 R56/R59–R64 同口径），
与 R55/R57/R58 的 `false` 如实并列、不统一。

    python3 scripts/r65_verifier_entry.py < witness.json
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
FORMAT = "simplcore.r65.witness"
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
    "multiseed_proves_theorem_r", "gate_quality_improved",
    "true_positive_rate_up", "discriminative_power_verified",
    "g9_fully_fixed", "fifth_ingredient_sufficient",
    "counterfactual_baseline_corrects_gate", "g10_fixed",
    "gate_is_bug", "r61_overturned", "publication_deterministic",
    "router_row_deterministic", "publish_fully_reversible",
    "no_budget_leak", "state_dict_hash_sufficient",
    "release_auto_called", "gate_verdict_auto_executed",
    "rollback_lossless", "rollback_stable_gain",
    "rollback_bitwise_without_snapshot", "rollback_returns_to_backbone",
    "gate_inference_match", "gate_ce_is_model_ce",
    "real_1b_weights_migrated", "patches_applied_to_repo",
    "base_update_law_changed", "base_modified",
    "unpatched_closed_loop_verified", "self_score",
    "recursive_acceleration", "p4_achieved",
    "sync_rng_removes_uncertainty",
)
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "real_open_world_selfevolution": False,
    "real_task_gain": False,
    "real_experience_used": False,
    "g9_fully_fixed": False,
    "g10_fixed": False,
    "gate_quality_improved": False,
    "discriminative_power_verified": False,
    "publish_fully_reversible": False,
    "device_binary_verified": False,
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
    "p4_status": "MEASURED_NO_ACCELERATION_5TH_35_SEQUENCES",
}
N_ROUNDS = 8
ORDER = ("A", "E", "B", "C", "D", "F", "H")
STRATEGIES = {
    "A": (0, 0, 0, 0, 0), "E": (0, 1, 1, 0, 0),
    "B": (1, 0, 0, 0, 0), "C": (1, 1, 1, 0, 0),
    "D": (1, 1, 1, 1, 0), "F": (1, 1, 1, 1, 1),
    "H": (1, 1, 2, 1, 1),
}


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


def _fs(u):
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
    tmp = Path(tempfile.mkdtemp(prefix="r65v_"))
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

    def rollback(u, cost, snapshot=None):
        op = u.router.proj; n = op.out_features - 1
        u.experts = nn.ModuleList(list(u.experts)[:-1])
        np_ = nn.Linear(op.in_features, n, bias=False)
        with torch.no_grad():
            np_.weight.copy_(snapshot[:n] if snapshot is not None
                             else op.weight[:n])
        u.router.proj = np_; u.router.num_experts = n
        u.router.top_k = min(u.router.top_k, n)
        u.expert_meta.pop(max(u.expert_meta.keys()), None)
        u._budget.release(cost)

    def accel_of(C, k):
        d = [C[i - 1] - C[i] for i in range(1, len(C))]
        d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
        return bool(any(all(d2[j] > 0 and d[j + 1] > 0
                            for j in range(i, i + k))
                        for i in range(0, len(d2) - k + 1)))

    seed_rows = []
    for si in range(int(sp["n_seeds"])):
        seed = int(sp["seed_base"]) + si
        torch.manual_seed(seed)
        base, rep = hb.init_simplcore_from_hf(
            _state(sp, seed), target_preset=sp["preset"])
        b0 = _fhash(base)
        init = UM(base, UC(num_experts=sp["num_experts"],
                           top_k=sp["top_k"], router_z_loss=0.0,
                           load_balance_loss=0.0))
        r = init.cfg.resolve(init.dim)
        round_rng = []
        for _t in range(N_ROUNDS):
            torch.rand(1); round_rng.append(torch.get_rng_state().clone())
        FIXED = round_rng[0].clone()
        probe = _batches(sp["tag_probe"], sp, sp["shift_probe"])
        sigs = {"probe": _sig(probe)}
        arms = {k: copy.deepcopy(init) for k in ORDER}
        Ck = {k: [ce_of(u, probe)] for k, u in arms.items()}
        st = {k: {"accept": 0, "pre": [], "base": [], "should": [],
                  "g_base": 0, "g_pre": 0, "damage": 0.0,
                  "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                  "rb": []} for k in ORDER}
        for t in range(N_ROUNDS):
            torch.set_rng_state(round_rng[t])
            T = _batches(sp["tag_train_base"] + 3 * t, sp, sp["shift_train"])
            H = _batches(sp["tag_held_base"] + 3 * t, sp, sp["shift_held"])
            sigs[f"T{t}"] = _sig(T); sigs[f"H{t}"] = _sig(H)
            cand = type(init.experts[0])(
                init.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
                name=f"c{t}")
            train(init.base, init.head, cand, iter(T),
                  torch.optim.AdamW(cand.parameters(), lr=sp["lr"]),
                  steps=sp["steps"])
            base_ce = evaluate(init.base, init.head, None, H)
            cand_ce = evaluate(init.base, init.head, cand, H)
            cost = int(cand.num_params())
            for k in ORDER:
                tr, sy, gu, un, sn = STRATEGIES[k]
                u = arms[k]
                pre_ce = ce_of(u, H)
                fs_before = _fs(u)
                snap = u.router.proj.weight.detach().clone()
                torch.set_rng_state(FIXED if sy else round_rng[t])
                u.publish_expert(copy.deepcopy(cand), name=f"c{t}")
                if tr: train_router(u, T)
                torch.set_rng_state(round_rng[t])
                post_raw = ce_of(u, H)
                should = bool(pre_ce - post_raw > sp["gate_tol"])
                g_base = bool(post_raw <= base_ce + sp["gate_tol"])
                g_pre = bool(post_raw <= pre_ce + sp["gate_tol"])
                g_orig = bool(cand_ce <= base_ce + sp["gate_tol"])
                gate = (g_orig if gu == 0
                        else (g_base if gu == 1 else g_pre))
                if gate: st[k]["accept"] += 1
                if un and not gate:
                    rollback(u, cost, snapshot=snap if sn else None)
                    st[k]["rb"].append(bool(_fs(u) == fs_before))
                if gate and should: st[k]["tp"] += 1
                elif gate and not should:
                    st[k]["fp"] += 1
                    st[k]["damage"] += float(max(0.0, post_raw - pre_ce))
                elif not gate and should: st[k]["fn"] += 1
                else: st[k]["tn"] += 1
                st[k]["pre"].append(float(pre_ce))
                st[k]["base"].append(float(base_ce))
                st[k]["should"].append(should)
                st[k]["g_base"] += int(g_base)
                st[k]["g_pre"] += int(g_pre)
                Ck[k].append(ce_of(u, probe))
        pur = {}
        for fn in ("assert_attention_free", "assert_architecture_pure"):
            try:
                getattr(purity, fn)(base); pur[fn] = True
            except Exception as e:                          # noqa: BLE001
                pur[fn] = type(e).__name__
        per = {}
        for k in ORDER:
            per[k] = {"accept": st[k]["accept"],
                      "experts": len(arms[k].experts),
                      "budget": int(arms[k]._budget.learned_params),
                      "tp": st[k]["tp"], "fp": st[k]["fp"],
                      "fn": st[k]["fn"], "tn": st[k]["tn"],
                      "damage": st[k]["damage"],
                      "should_true": sum(st[k]["should"]),
                      "g_base": st[k]["g_base"], "g_pre": st[k]["g_pre"],
                      "accel": accel_of(Ck[k],
                                        int(sp["accel_min_consecutive"])),
                      "mono": all(Ck[k][i + 1] <= Ck[k][i]
                                  for i in range(len(Ck[k]) - 1)),
                      "rb": st[k]["rb"], "pre": st[k]["pre"],
                      "base": st[k]["base"]}
        seed_rows.append({
            "seed": seed,
            "distinct": len(set(sigs.values())) == len(sigs),
            "per": per, "cost0": cost,
            "frozen": _fhash(base) == b0,
            "pure": all(v is True for v in pur.values()),
            "moved": len(rep.moved),
        })

    N = len(seed_rows); cost0 = seed_rows[0]["cost0"]
    allp = [x["per"] for x in seed_rows]
    gap_by_t = [round(sum(p["C"]["pre"][t] - p["C"]["base"][t]
                          for p in allp) / N, 4)
                for t in range(N_ROUNDS)]
    all_gaps = [p["C"]["pre"][t] - p["C"]["base"][t]
                for p in allp for t in range(N_ROUNDS)]
    conf = {k: {"tp": sum(p[k]["tp"] for p in allp),
                "fp": sum(p[k]["fp"] for p in allp),
                "fn": sum(p[k]["fn"] for p in allp),
                "tn": sum(p[k]["tn"] for p in allp),
                "damage": round(sum(p[k]["damage"] for p in allp), 4)}
            for k in ORDER}
    for k in ORDER:
        c = conf[k]
        c["precision"] = round(c["tp"] / max(c["tp"] + c["fp"], 1), 4)
        c["recall"] = round(c["tp"] / max(c["tp"] + c["fn"], 1), 4)
    eps = float(sp["divergence_eps"])
    diverged = [x["seed"] for x in seed_rows
                if any(abs(x["per"]["C"]["pre"][t]
                           - x["per"]["F"]["pre"][t]) > eps
                       for t in range(N_ROUNDS))]
    h_eq_c = all(all(abs(x["per"]["H"]["pre"][t]
                         - x["per"]["C"]["pre"][t]) < 1e-6
                     for t in range(N_ROUNDS))
                 for x in seed_rows)

    relations = {
        "n_seeds": N,
        "n_strategies": len(ORDER),
        "n_rounds": N_ROUNDS,
        "all_seeds_partitions_distinct": all(x["distinct"]
                                             for x in seed_rows),
        "all_seeds_E_accept_0": all(p["E"]["accept"] == 0 for p in allp),
        "all_seeds_C_accept_ge_5": all(p["C"]["accept"] >= 5
                                       for p in allp),
        "all_seeds_C_experts_same_as_A": all(
            p["C"]["experts"] == p["A"]["experts"] for p in allp),
        "all_seeds_C_budget_same_as_A": all(
            p["C"]["budget"] == p["A"]["budget"] for p in allp),
        "all_seeds_D_budget_equals_1plus_accept": all(
            p["D"]["budget"] == (1 + p["D"]["accept"]) * cost0
            for p in allp),
        "all_seeds_F_budget_equals_1plus_accept": all(
            p["F"]["budget"] == (1 + p["F"]["accept"]) * cost0
            for p in allp),
        "all_D_rollbacks_not_bitwise": (
            sum(len(p["D"]["rb"]) for p in allp) > 0
            and all(not v for p in allp for v in p["D"]["rb"])),
        "all_F_rollbacks_bitwise": (
            sum(len(p["F"]["rb"]) for p in allp) > 0
            and all(v for p in allp for v in p["F"]["rb"])),
        "base_ce_below_pre_everywhere": all(v > 0 for v in all_gaps),
        "baseline_gap_bounded": all(
            float(sp["baseline_gap_min"]) < v
            < float(sp["baseline_gap_max"]) for v in all_gaps),
        "baseline_gap_no_growth": abs(gap_by_t[0] - gap_by_t[-1])
        < float(sp["baseline_gap_drift_max"]),
        "E_g_base_all_false": all(p["E"]["g_base"] == 0 for p in allp),
        "C_g_base_ge_5": all(p["C"]["g_base"] >= 5 for p in allp),
        "B_is_only_magnitude_factor": (
            all(p["E"]["g_base"] == 0 for p in allp)
            and all(p["C"]["g_base"] >= 5 for p in allp)),
        "TN_zero_all_strategies": all(conf[k]["tn"] == 0
                                      for k in ORDER),
        "FP_zero_all_strategies": all(conf[k]["fp"] == 0
                                      for k in ORDER),
        "damage_zero_all_strategies": all(conf[k]["damage"] == 0.0
                                          for k in ORDER),
        "precision_one_for_ABCDEFH": all(
            conf[k]["precision"] == 1.0
            for k in ("A", "B", "C", "D", "F", "H")),
        "no_negative_gold_samples": all(
            p[k]["should_true"] == N_ROUNDS
            for p in allp for k in ORDER),
        "E_all_false_negative": all(p["E"]["fn"] == N_ROUNDS
                                    for p in allp),
        "all_seeds_H_accept_8": all(p["H"]["accept"] == 8
                                    for p in allp),
        "H_experts_same_as_A": all(
            p["H"]["experts"] == p["A"]["experts"] for p in allp),
        "H_budget_same_as_A": all(
            p["H"]["budget"] == p["A"]["budget"] for p in allp),
        "H_rollback_never_triggered": all(len(p["H"]["rb"]) == 0
                                          for p in allp),
        "H_g_pre_all_true": all(p["H"]["g_pre"] == N_ROUNDS
                                for p in allp),
        "C_F_trajectory_diverges": len(diverged) >= int(
            sp["divergence_min_seeds"]),
        "H_pre_equals_C_pre": h_eq_c,
        "all_seeds_no_acceleration": all(
            not p[k]["accel"] for p in allp for k in ORDER),
        "all_seeds_nonmonotonic": all(
            not p[k]["mono"] for p in allp for k in ORDER),
        "all_seeds_base_frozen": all(x["frozen"] for x in seed_rows),
        "all_seeds_purity": all(x["pure"] for x in seed_rows),
        "all_seeds_migration_12": all(x["moved"] == 12
                                      for x in seed_rows),
    }
    return {"aliases": aliases, "patch_ok": bool(patch_ok),
            "relations": relations,
            "continuous": {
                "E_accept": [p["E"]["accept"] for p in allp],
                "C_accept": [p["C"]["accept"] for p in allp],
                "H_accept": [p["H"]["accept"] for p in allp],
                "gap_by_round": gap_by_t,
                "gap_min": round(min(all_gaps), 4),
                "gap_max": round(max(all_gaps), 4),
                "TN_total": sum(conf[k]["tn"] for k in ORDER),
                "FP_total": sum(conf[k]["fp"] for k in ORDER),
                "damage_total": round(sum(conf[k]["damage"]
                                         for k in ORDER), 4),
                "C_precision": conf["C"]["precision"],
                "C_recall": conf["C"]["recall"],
                "H_precision": conf["H"]["precision"],
                "n_diverged": len(diverged),
                "expert_cost": cost0,
                "n_pairs": N * len(ORDER) * N_ROUNDS,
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
            "seq_len", "batch_size", "stride", "repeat", "max_windows",
            "lr", "steps", "effective_steps", "gate_tol", "n_rounds",
            "router_train_steps", "router_train_lr",
            "soft_route_temperature", "accel_min_consecutive",
            "n_seeds", "seed_base", "n_strategies",
            "baseline_gap_min", "baseline_gap_max",
            "baseline_gap_drift_max", "divergence_min_seeds",
            "divergence_eps", "resample_k", "tag_train_base",
            "tag_held_base", "tag_probe", "shift_train", "shift_held",
            "shift_probe")
    chk("spec_shape", isinstance(sp, dict) and all(k in sp for k in need),
        "spec 字段不全")
    chk("n_seeds_fixed", isinstance(sp, dict)
        and sp.get("n_seeds") == 5 and sp.get("seed_base") == 0,
        "跨 seed 数固定为 5、起点 0")
    chk("n_strategies_fixed", isinstance(sp, dict)
        and sp.get("n_strategies") == 7, "策略数固定为 7")
    chk("n_rounds_fixed", isinstance(sp, dict)
        and sp.get("n_rounds") == 8, "轮数固定为 8")
    chk("resample_k_fixed", isinstance(sp, dict)
        and sp.get("resample_k") == 8, "重采样 K 固定为 8")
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
    chk("baseline_thresholds_fixed", isinstance(sp, dict)
        and sp.get("baseline_gap_min") == 20.0
        and sp.get("baseline_gap_max") == 60.0
        and sp.get("baseline_gap_drift_max") == 6.0
        and sp.get("divergence_min_seeds") == 3
        and sp.get("divergence_eps") == 0.5,
        "基线鸿沟/分叉阈值固定")
    chk("tags_fixed", isinstance(sp, dict)
        and sp.get("tag_train_base") == 100
        and sp.get("tag_held_base") == 101
        and sp.get("tag_probe") == 999
        and sp.get("shift_train") == 0 and sp.get("shift_held") == 1
        and sp.get("shift_probe") == 3, "分区生成参数固定")
    es = w.get("expected_summary")
    chk("expected_summary_shape", isinstance(es, dict)
        and es.get("baseline_gap_constant") is True
        and es.get("magnitude_from_B_only") is True
        and es.get("confusion_degenerate") is True
        and es.get("fifth_ingredient_backfires") is True
        and es.get("r64_anchor_reproduced") is True
        and es.get("gate_quality_improved") is False
        and es.get("discriminative_power_verified") is False
        and es.get("g9_fully_fixed") is False
        and es.get("g10_fixed") is False
        and es.get("strict_rsi") == "NOT_ACHIEVED",
        "摘要期望被篡改")
    er = w.get("expected_relations")
    chk("expected_relations_shape", isinstance(er, dict)
        and er == {
            "n_seeds": 5, "n_strategies": 7, "n_rounds": 8,
            "all_seeds_partitions_distinct": True,
            "all_seeds_E_accept_0": True,
            "all_seeds_C_accept_ge_5": True,
            "all_seeds_C_experts_same_as_A": True,
            "all_seeds_C_budget_same_as_A": True,
            "all_seeds_D_budget_equals_1plus_accept": True,
            "all_seeds_F_budget_equals_1plus_accept": True,
            "all_D_rollbacks_not_bitwise": True,
            "all_F_rollbacks_bitwise": True,
            "base_ce_below_pre_everywhere": True,
            "baseline_gap_bounded": True,
            "baseline_gap_no_growth": True,
            "E_g_base_all_false": True,
            "C_g_base_ge_5": True,
            "B_is_only_magnitude_factor": True,
            "TN_zero_all_strategies": True,
            "FP_zero_all_strategies": True,
            "damage_zero_all_strategies": True,
            "precision_one_for_ABCDEFH": True,
            "no_negative_gold_samples": True,
            "E_all_false_negative": True,
            "all_seeds_H_accept_8": True,
            "H_experts_same_as_A": True,
            "H_budget_same_as_A": True,
            "H_rollback_never_triggered": True,
            "H_g_pre_all_true": True,
            "C_F_trajectory_diverges": True,
            "H_pre_equals_C_pre": True,
            "all_seeds_no_acceleration": True,
            "all_seeds_nonmonotonic": True,
            "all_seeds_base_frozen": True,
            "all_seeds_purity": True,
            "all_seeds_migration_12": True},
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
        chk("baseline_gap_constant",
            rel["base_ce_below_pre_everywhere"] is True
            and rel["baseline_gap_bounded"] is True
            and rel["baseline_gap_no_growth"] is True,
            "恒定 +34~40 CE 鸿沟不符")
        chk("magnitude_from_B_only",
            rel["E_g_base_all_false"] is True
            and rel["C_g_base_ge_5"] is True
            and rel["B_is_only_magnitude_factor"] is True,
            "门翻转量级由 B 单独造成不符")
        chk("confusion_degenerate_S48",
            rel["TN_zero_all_strategies"] is True
            and rel["FP_zero_all_strategies"] is True
            and rel["damage_zero_all_strategies"] is True
            and rel["precision_one_for_ABCDEFH"] is True
            and rel["no_negative_gold_samples"] is True
            and rel["E_all_false_negative"] is True,
            "TN≡0/FP≡0/金标准无区分力 不符（S48）")
        chk("fifth_ingredient_backfires_S49",
            rel["all_seeds_H_accept_8"] is True
            and rel["H_budget_same_as_A"] is True
            and rel["H_experts_same_as_A"] is True
            and rel["H_rollback_never_triggered"] is True
            and rel["H_g_pre_all_true"] is True,
            "H 8/8 全接退化成不设门 不符（S49）")
        chk("trajectory_counterfactual_S50",
            rel["C_F_trajectory_diverges"] is True
            and rel["H_pre_equals_C_pre"] is True,
            "C/F 分叉 / H 零触发 不符（S50）")
        chk("r64_anchor_reproduced_no_overturn",
            rel["all_seeds_E_accept_0"] is True
            and rel["all_seeds_C_accept_ge_5"] is True
            and rel["all_seeds_C_budget_same_as_A"] is True
            and rel["all_F_rollbacks_bitwise"] is True
            and rel["all_D_rollbacks_not_bitwise"] is True,
            "R64 锚点逐位复现不符（不翻案）")
        chk("no_recursive_acceleration_35_sequences",
            rel["all_seeds_no_acceleration"] is True
            and rel["all_seeds_nonmonotonic"] is True,
            "Δ² 判据 35/35 不符（S48）")
        c = rc["continuous"]
        chk("magnitude_thresholds",
            all(v == 0 for v in c["E_accept"])
            and all(v >= 5 for v in c["C_accept"])
            and all(v == 8 for v in c["H_accept"])
            and 20.0 < c["gap_min"] < 40.0
            and 35.0 < c["gap_max"] < 60.0
            and c["TN_total"] == 0 and c["FP_total"] == 0
            and c["damage_total"] == 0.0
            and c["C_precision"] == 1.0
            and c["n_diverged"] >= 3
            and c["expert_cost"] > 100000
            and c["n_pairs"] == 280,
            "量级不符")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R65 验证器必须 torch_imported=true")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "real_experience_used", "g9_fully_fixed",
            "g10_fixed", "gate_quality_improved",
            "discriminative_power_verified",
            "publish_fully_reversible", "device_binary_verified",
            "g8_cleared")),
        "固定硬规则被篡改（S48/S49/S50）")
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
              "r63_multiseed_rollback_probe",
              "r64_g9_joint_ablation_probe",
              "r65_gate_calibration_probe", "validate_r65",
              "validate_r64", "validate_r63", "validate_r62",
              "validate_r61", "validate_r60", "validate_r59",
              "independent_verifier")
    v["probe_module_loaded"] = any(
        b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
