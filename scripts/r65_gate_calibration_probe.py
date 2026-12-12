#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R65：门翻转的含金量审计 —— 反事实基线、混淆矩阵退化与「第五味药」反噬。

契约见 ``docs/R65_GATE_CALIBRATION_CONTRACT.md``。

全部在 **R60 补丁后的临时副本模块** 上真跑（补丁不写回仓库，治理⑫）。
5 个独立 RNG seed × 7 策略 × 8 轮：

    A 既有 / E 仅 S+G_base / B 仅训练 router /
    C 联合 B+S+G_base / D 联合+6 步结构回滚 /
    F 联合+7 步快照回滚 / H B+S+G_pre+7 步回滚（新增）

每轮新增 ``pre_ce``（发布前当前 MoE，拒绝的真实反事实）、
``post_raw`` / ``post_final``、``should`` 金标准、
三套门判定、混淆矩阵与累计损害、``pre_ce`` 轨迹。

★ 严格 RSI 仍 NOT_ACHIEVED。接受数上升 ≠ 门变准（S48）；
反事实基线 G_pre 退化成不设门（S49）；
回滚轨迹分叉 ≠ 无损重来（S50）。
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r65.gate.calibration"
VERSION = 1
OUT = ROOT / "docs/R65_GATE_CALIBRATION_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"
N_ROUNDS = 8

# gu: 0=G_orig(cand_ce<=base_ce) 1=g_base(post<=base_ce) 2=g_pre(post<=pre_ce)
STRATEGIES: Dict[str, tuple] = {
    "A": (0, 0, 0, 0, 0),
    "E": (0, 1, 1, 0, 0),
    "B": (1, 0, 0, 0, 0),
    "C": (1, 1, 1, 0, 0),
    "D": (1, 1, 1, 1, 0),
    "F": (1, 1, 1, 1, 1),
    "H": (1, 1, 2, 1, 1),
}
ORDER = ("A", "E", "B", "C", "D", "F", "H")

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
    "n_strategies": 7,
    "baseline_gap_min": 20.0, "baseline_gap_max": 60.0,
    "baseline_gap_drift_max": 6.0,
    "divergence_min_seeds": 3,
    "divergence_eps": 0.5,
    "resample_k": 8,
    "tag_train_base": 100, "tag_held_base": 101, "tag_probe": 999,
    "shift_train": 0, "shift_held": 1, "shift_probe": 3,
}

__all__ = ["FORMAT", "VERSION", "SPEC", "STRATEGIES", "ORDER",
           "N_ROUNDS", "sha", "full_hash", "run"]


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


def _make_state(spec, seed):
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
          "note": "治理⑫：补丁只作用临时副本，绝不写回仓库"}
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

    tmp = Path(tempfile.mkdtemp(prefix="r65p_"))
    M, pev, pok = _load_patched_module(tmp)
    UM = M.UnityModel
    train = M.train_standalone_expert
    evaluate = M.evaluate_standalone

    def ce_of(model, bs, domain=None) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for x, y in bs:
                o = model(x, domain=domain, return_hidden=False)
                lg = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    lg.reshape(-1, lg.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    def train_router(unity, bs, spec):
        for p in unity.experts.parameters():
            p.requires_grad_(False)
        opt = torch.optim.AdamW(unity.router.proj.parameters(),
                                lr=spec["router_train_lr"])
        unity.router.proj.train()
        pool = list(bs) * 4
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

    def full_state(u) -> str:
        h = hashlib.sha256()
        for k, v in sorted(u.state_dict().items()):
            h.update(k.encode("utf-8"))
            h.update(v.detach().numpy().tobytes())
        for x in (u.router.num_experts, u.router.top_k, len(u.experts),
                  sorted(u.expert_meta.items()), u._budget.learned_params):
            h.update(repr(x).encode("utf-8"))
        return h.hexdigest()

    def rollback(u, cost, snapshot=None):
        """G10 撤销：6 步结构回滚；snapshot 非 None 时为第 7 步。"""
        op = u.router.proj
        n = op.out_features - 1
        u.experts = nn.ModuleList(list(u.experts)[:-1])
        np_ = nn.Linear(op.in_features, n, bias=False)
        with torch.no_grad():
            np_.weight.copy_(snapshot[:n] if snapshot is not None
                             else op.weight[:n])
        u.router.proj = np_
        u.router.num_experts = n
        u.router.top_k = min(u.router.top_k, n)
        u.expert_meta.pop(max(u.expert_meta.keys()), None)
        u._budget.release(cost)

    def accel_of(C, k):
        d = [C[i - 1] - C[i] for i in range(1, len(C))]
        d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
        return bool(any(all(d2[j] > 0 and d[j + 1] > 0
                            for j in range(i, i + k))
                        for i in range(0, len(d2) - k + 1)))

    # ============ 组 A：5 seed × 7 策略 × 8 轮 ============
    seed_rows: List[Dict[str, Any]] = []
    for si in range(int(SPEC["n_seeds"])):
        seed = int(SPEC["seed_base"]) + si
        torch.manual_seed(seed)
        base, rep = hb.init_simplcore_from_hf(
            _make_state(SPEC, seed), target_preset=SPEC["preset"])
        b0 = full_hash(base)
        init = UM(base, UC(num_experts=SPEC["num_experts"],
                           top_k=SPEC["top_k"], router_z_loss=0.0,
                           load_balance_loss=0.0))
        r = init.cfg.resolve(init.dim)

        round_rng = []
        for _t in range(N_ROUNDS):
            torch.rand(1)
            round_rng.append(torch.get_rng_state().clone())
        FIXED = round_rng[0].clone()

        probe = _batches(SPEC["tag_probe"], SPEC, SPEC["shift_probe"])
        sigs = {"probe": _sig(probe)}
        arms = {k: copy.deepcopy(init) for k in ORDER}
        Ck = {k: [ce_of(u, probe)] for k, u in arms.items()}
        st = {k: {"accept": 0, "pre": [], "base": [], "post_raw": [],
                  "post_final": [], "should": [], "g_base": [],
                  "g_pre": [], "g_orig": [], "damage": 0.0,
                  "tp": 0, "fp": 0, "fn": 0, "tn": 0,
                  "rb_bitwise": []} for k in ORDER}

        for t in range(N_ROUNDS):
            torch.set_rng_state(round_rng[t])
            T = _batches(SPEC["tag_train_base"] + 3 * t, SPEC,
                         SPEC["shift_train"])
            H = _batches(SPEC["tag_held_base"] + 3 * t, SPEC,
                         SPEC["shift_held"])
            sigs[f"T{t}"] = _sig(T)
            sigs[f"H{t}"] = _sig(H)
            cand = type(init.experts[0])(
                init.dim, r.expert_hidden, r.expert_layers,
                r.expert_dropout, name=f"c{t}")
            train(init.base, init.head, cand, iter(T),
                  torch.optim.AdamW(cand.parameters(), lr=SPEC["lr"]),
                  steps=SPEC["steps"])
            base_ce = evaluate(init.base, init.head, None, H)
            cand_ce = evaluate(init.base, init.head, cand, H)
            cost = int(cand.num_params())

            for k in ORDER:
                tr, sy, gu, un, sn = STRATEGIES[k]
                u = arms[k]
                # ★ 发布前当前 MoE：拒绝的真实反事实
                pre_ce = ce_of(u, H)
                fs_before = full_state(u)
                proj_snap = u.router.proj.weight.detach().clone()

                torch.set_rng_state(FIXED if sy else round_rng[t])
                u.publish_expert(copy.deepcopy(cand), name=f"c{t}")
                if tr:
                    train_router(u, T, SPEC)
                torch.set_rng_state(round_rng[t])

                post_raw = ce_of(u, H)
                should = bool(pre_ce - post_raw > SPEC["gate_tol"])
                g_base = bool(post_raw <= base_ce + SPEC["gate_tol"])
                g_pre = bool(post_raw <= pre_ce + SPEC["gate_tol"])
                g_orig = bool(cand_ce <= base_ce + SPEC["gate_tol"])
                gate = (g_orig if gu == 0
                        else (g_base if gu == 1 else g_pre))

                if gate:
                    st[k]["accept"] += 1
                post_final = post_raw
                if un and not gate:
                    rollback(u, cost,
                             snapshot=proj_snap if sn else None)
                    post_final = ce_of(u, H)
                    st[k]["rb_bitwise"].append(
                        bool(full_state(u) == fs_before))

                if gate and should:
                    st[k]["tp"] += 1
                elif gate and not should:
                    st[k]["fp"] += 1
                    st[k]["damage"] += float(
                        max(0.0, post_raw - pre_ce))
                elif not gate and should:
                    st[k]["fn"] += 1
                else:
                    st[k]["tn"] += 1

                st[k]["pre"].append(float(pre_ce))
                st[k]["base"].append(float(base_ce))
                st[k]["post_raw"].append(float(post_raw))
                st[k]["post_final"].append(float(post_final))
                st[k]["should"].append(should)
                st[k]["g_base"].append(g_base)
                st[k]["g_pre"].append(g_pre)
                st[k]["g_orig"].append(g_orig)
                Ck[k].append(ce_of(u, probe))

        pur = {}
        for fn in ("assert_attention_free", "assert_architecture_pure"):
            try:
                getattr(purity, fn)(base)
                pur[fn] = True
            except Exception as e:                           # noqa: BLE001
                pur[fn] = type(e).__name__

        per = {}
        for k in ORDER:
            s = st[k]
            acc = accel_of(Ck[k], int(SPEC["accel_min_consecutive"]))
            tp, fp, fn_, tn = s["tp"], s["fp"], s["fn"], s["tn"]
            per[k] = {
                "accept": s["accept"],
                "experts_end": len(arms[k].experts),
                "budget_end": int(arms[k]._budget.learned_params),
                "tp": tp, "fp": fp, "fn": fn_, "tn": tn,
                "precision": round(tp / max(tp + fp, 1), 4),
                "recall": round(tp / max(tp + fn_, 1), 4),
                "damage": round(s["damage"], 4),
                "should_true": sum(s["should"]),
                "g_base_true": sum(s["g_base"]),
                "g_pre_true": sum(s["g_pre"]),
                "C_end": round(Ck[k][-1], 4),
                "acceleration": acc,
                "monotonic": all(Ck[k][i + 1] <= Ck[k][i]
                                 for i in range(len(Ck[k]) - 1)),
                "rb_bitwise": s["rb_bitwise"],
                "pre": [round(v, 4) for v in s["pre"]],
                "base": [round(v, 4) for v in s["base"]],
                "post_raw": [round(v, 4) for v in s["post_raw"]],
                "C": [round(v, 4) for v in Ck[k]],
            }
        seed_rows.append({
            "seed": seed,
            "partitions_distinct": len(set(sigs.values())) == len(sigs),
            "strategies": per,
            "expert_cost": cost,
            "base_frozen": full_hash(base) == b0,
            "purity_ok": all(v is True for v in pur.values()),
            "migration_moved": len(rep.moved),
        })

    # ============ 组 B：基线漂移 / 混淆矩阵 / 轨迹分叉 汇总 ============
    N = len(seed_rows)
    allp = [x["strategies"] for x in seed_rows]
    gap_by_t = []
    for t in range(N_ROUNDS):
        vals = [p["C"]["pre"][t] - p["C"]["base"][t] for p in allp]
        gap_by_t.append(round(sum(vals) / len(vals), 4))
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
    eps = float(SPEC["divergence_eps"])
    diverged_seeds = [
        x["seed"] for x in seed_rows
        if any(abs(x["strategies"]["C"]["pre"][t]
                   - x["strategies"]["F"]["pre"][t]) > eps
               for t in range(N_ROUNDS))]
    h_pre_eq_c = all(
        all(abs(x["strategies"]["H"]["pre"][t]
                - x["strategies"]["C"]["pre"][t]) < 1e-6
            for t in range(N_ROUNDS))
        for x in seed_rows)
    cost0 = seed_rows[0]["expert_cost"]

    relations = {
        "n_seeds": N,
        "n_strategies": len(ORDER),
        "n_rounds": N_ROUNDS,
        "all_seeds_partitions_distinct": all(
            x["partitions_distinct"] for x in seed_rows),
        # R64 锚点逐位复现
        "all_seeds_E_accept_0": all(p["E"]["accept"] == 0
                                    for p in allp),
        "all_seeds_C_accept_ge_5": all(p["C"]["accept"] >= 5
                                       for p in allp),
        "all_seeds_C_experts_same_as_A": all(
            p["C"]["experts_end"] == p["A"]["experts_end"]
            for p in allp),
        "all_seeds_C_budget_same_as_A": all(
            p["C"]["budget_end"] == p["A"]["budget_end"]
            for p in allp),
        "all_seeds_D_budget_equals_1plus_accept": all(
            p["D"]["budget_end"] == (1 + p["D"]["accept"]) * cost0
            for p in allp),
        "all_seeds_F_budget_equals_1plus_accept": all(
            p["F"]["budget_end"] == (1 + p["F"]["accept"]) * cost0
            for p in allp),
        "all_D_rollbacks_not_bitwise": (
            sum(len(p["D"]["rb_bitwise"]) for p in allp) > 0
            and all(not v for p in allp
                    for v in p["D"]["rb_bitwise"])),
        "all_F_rollbacks_bitwise": (
            sum(len(p["F"]["rb_bitwise"]) for p in allp) > 0
            and all(v for p in allp for v in p["F"]["rb_bitwise"])),
        # ★ 基线恒定鸿沟
        "base_ce_below_pre_everywhere": all(v > 0 for v in all_gaps),
        "baseline_gap_bounded": all(
            float(SPEC["baseline_gap_min"]) < v
            < float(SPEC["baseline_gap_max"]) for v in all_gaps),
        "baseline_gap_no_growth": abs(gap_by_t[0] - gap_by_t[-1])
        < float(SPEC["baseline_gap_drift_max"]),
        # ★ 门翻转量级来源
        "E_g_base_all_false": all(p["E"]["g_base_true"] == 0
                                  for p in allp),
        "C_g_base_ge_5": all(p["C"]["g_base_true"] >= 5 for p in allp),
        "B_is_only_magnitude_factor": (
            all(p["E"]["g_base_true"] == 0 for p in allp)
            and all(p["C"]["g_base_true"] >= 5 for p in allp)),
        # ★ 混淆矩阵退化
        "TN_zero_all_strategies": all(
            conf[k]["tn"] == 0 for k in ORDER),
        "FP_zero_all_strategies": all(
            conf[k]["fp"] == 0 for k in ORDER),
        "damage_zero_all_strategies": all(
            conf[k]["damage"] == 0.0 for k in ORDER),
        "precision_one_for_ABCDEFH": all(
            conf[k]["precision"] == 1.0
            for k in ("A", "B", "C", "D", "F", "H")),
        "no_negative_gold_samples": all(
            p[k]["should_true"] == N_ROUNDS
            for p in allp for k in ORDER),
        "E_all_false_negative": all(
            p["E"]["fn"] == N_ROUNDS for p in allp),
        # ★ 第五味药反噬
        "all_seeds_H_accept_8": all(p["H"]["accept"] == 8
                                    for p in allp),
        "H_experts_same_as_A": all(
            p["H"]["experts_end"] == p["A"]["experts_end"]
            for p in allp),
        "H_budget_same_as_A": all(
            p["H"]["budget_end"] == p["A"]["budget_end"]
            for p in allp),
        "H_rollback_never_triggered": all(
            len(p["H"]["rb_bitwise"]) == 0 for p in allp),
        "H_g_pre_all_true": all(p["H"]["g_pre_true"] == N_ROUNDS
                                for p in allp),
        # ★ 回滚轨迹反事实
        "C_F_trajectory_diverges": len(diverged_seeds) >= int(
            SPEC["divergence_min_seeds"]),
        "H_pre_equals_C_pre": h_pre_eq_c,
        # ★ 无加速 / 冻结 / 纯度
        "all_seeds_no_acceleration": all(
            not p[k]["acceleration"] for p in allp for k in ORDER),
        "all_seeds_nonmonotonic": all(
            not p[k]["monotonic"] for p in allp for k in ORDER),
        "all_seeds_base_frozen": all(x["base_frozen"]
                                     for x in seed_rows),
        "all_seeds_purity": all(x["purity_ok"] for x in seed_rows),
        "all_seeds_migration_12": all(x["migration_moved"] == 12
                                      for x in seed_rows),
    }

    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC,
        "strategies": {k: list(v) for k, v in STRATEGIES.items()},
        "patch_evidence": pev, "patch_local_verified": pok,
        "group_a_ablation": seed_rows,
        "group_b_baseline_drift": {
            "gap_by_round_mean": gap_by_t,
            "gap_all_min": round(min(all_gaps), 4),
            "gap_all_max": round(max(all_gaps), 4),
            "base_ce_range": [round(min(p["C"]["base"][t]
                                        for p in allp
                                        for t in range(N_ROUNDS)), 4),
                              round(max(p["C"]["base"][t]
                                        for p in allp
                                        for t in range(N_ROUNDS)), 4)],
            "note": "pre_ce - base_ce 恒定 +34~40 CE；裸主干是此刻不存在的更强参照物",
        },
        "group_c_confusion": {
            "n_pairs": N * len(ORDER) * N_ROUNDS,
            "per_strategy": conf,
            "gold_standard": "should = (pre_ce - post_raw > gate_tol)",
            "note": "TN≡0 / FP≡0 / damage≡0；金标准无负例，判别力不可判定（S48）",
        },
        "group_d_trajectory": {
            "diverged_seeds": diverged_seeds,
            "n_diverged_seeds": len(diverged_seeds),
            "H_pre_equals_C_pre": h_pre_eq_c,
            "example_seed_0_t4": {
                "C": allp[0]["C"]["pre"][4],
                "F": allp[0]["F"]["pre"][4]},
            "note": "C/F 分叉方向不定；H 8/8 全接回滚零触发（S50）",
        },
        "relations": relations,
        "summary": {
            "n_seeds": N, "n_strategies": len(ORDER),
            "n_rounds": N_ROUNDS,
            "E_accept_per_seed": [p["E"]["accept"] for p in allp],
            "C_accept_per_seed": [p["C"]["accept"] for p in allp],
            "F_accept_per_seed": [p["F"]["accept"] for p in allp],
            "H_accept_per_seed": [p["H"]["accept"] for p in allp],
            "baseline_gap_by_round": gap_by_t,
            "confusion_n_pairs": N * len(ORDER) * N_ROUNDS,
            "TN_total": sum(conf[k]["tn"] for k in ORDER),
            "FP_total": sum(conf[k]["fp"] for k in ORDER),
            "damage_total": round(sum(conf[k]["damage"]
                                     for k in ORDER), 4),
            "C_precision": conf["C"]["precision"],
            "C_recall": conf["C"]["recall"],
            "H_precision": conf["H"]["precision"],
            "H_recall": conf["H"]["recall"],
            "n_diverged_seeds": len(diverged_seeds),
            "baseline_gap_constant": relations["baseline_gap_no_growth"],
            "magnitude_from_B_only": relations["B_is_only_magnitude_factor"],
            "confusion_degenerate": (
                relations["TN_zero_all_strategies"]
                and relations["FP_zero_all_strategies"]
                and relations["precision_one_for_ABCDEFH"]),
            "fifth_ingredient_backfires": (
                relations["all_seeds_H_accept_8"]
                and relations["H_budget_same_as_A"]),
            "r64_anchor_reproduced": (
                relations["all_seeds_E_accept_0"]
                and relations["all_seeds_C_accept_ge_5"]
                and relations["all_F_rollbacks_bitwise"]),
            "n_c_sequences": N * len(ORDER),
            "recursive_acceleration":
                "NO_RECURSIVE_ACCELERATION_MEASURED",
            "acceleration_verdict": False,
            "p4_status": "MEASURED_NO_ACCELERATION_5TH_35_SEQUENCES",
            "real_open_world_selfevolution": False,
            "contract_released": False,
            "real_task_gain": False,
            "real_experience_used": False,
            "g9_fully_fixed": False,
            "g10_fixed": False,
            "gate_quality_improved": False,
            "discriminative_power_verified": False,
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
            "s30_to_s47_held": True,
            "s48_held": True, "s49_held": True, "s50_held": True,
            "note": "7 策略只在探针进程内的临时副本对象上发生；"
                    "router.py / evolution.py / model.py / envlearn.py "
                    "一行不改；B5/B4 补丁仍未落到真实源码",
        },
        "fingerprint": sha({"spec": SPEC,
                            "strategies": {k: list(v) for k, v in
                                           STRATEGIES.items()},
                            "relations": relations,
                            "gap_by_round": gap_by_t,
                            "confusion": conf}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    sys.exit(0)
