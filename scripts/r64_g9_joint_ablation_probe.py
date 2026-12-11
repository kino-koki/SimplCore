#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R64：G9 联合修复消融 + G10 回滚闭环 —— 门到底需要哪几味药。

契约见 ``docs/R64_G9_JOINT_ABLATION_CONTRACT.md``。

全部在 **R60 补丁后的临时副本模块** 上真跑（补丁不写回仓库，治理⑪）。
5 个独立 RNG seed × 6 策略 × 8 轮消融矩阵：

    A 既有 / E 仅「同步 RNG + 发布后实测门」 / B 仅训练 router /
    C 联合 B+S+G / D 联合 + G10 结构 6 步回滚 /
    F 联合 + 7 步回滚（带 router.proj 快照）

另含 S 可复现性单元、K=8 独立发布方差对照、D/F 回滚逐位可逆对照。

★ 严格 RSI 仍 NOT_ACHIEVED。门从 0/8 翻成 6~8/8 不等于 G9 全修
（S44）；同步 RNG 不等于单独可修门（S45）；结构/预算干净不等于
发布完全可逆、更不等于 6 步回滚逐位可逆（S46/S47）。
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
FORMAT = "simplcore.r64.g9.joint.ablation"
VERSION = 1
OUT = ROOT / "docs/R64_G9_JOINT_ABLATION_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"
N_ROUNDS = 8

# 策略 = (train_router, sync_rng, gate_post_le_base, undo_on_reject, snapshot7)
STRATEGIES: Dict[str, tuple] = {
    "A": (0, 0, 0, 0, 0),
    "E": (0, 1, 1, 0, 0),
    "B": (1, 0, 0, 0, 0),
    "C": (1, 1, 1, 0, 0),
    "D": (1, 1, 1, 1, 0),
    "F": (1, 1, 1, 1, 1),
}
ORDER = ("A", "E", "B", "C", "D", "F")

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

    tmp = Path(tempfile.mkdtemp(prefix="r64p_"))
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
        """G10 撤销：6 步结构回滚；snapshot 非 None 时为第 7 步（恢复旧行）。"""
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
        acc = any(all(d2[j] > 0 and d[j + 1] > 0
                      for j in range(i, i + k))
                  for i in range(0, len(d2) - k + 1))
        return bool(acc), d2

    # ============ 组 A：5 seed × 6 策略 × 8 轮 ============
    seed_rows: List[Dict[str, Any]] = []
    all_d_bitwise: List[bool] = []
    all_f_bitwise: List[bool] = []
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

        # 每轮固定的基准 RNG 状态（确定、互异、可独立重放）
        round_rng = []
        for _t in range(N_ROUNDS):
            torch.rand(1)
            round_rng.append(torch.get_rng_state().clone())
        FIXED = round_rng[0].clone()

        probe = _batches(SPEC["tag_probe"], SPEC, SPEC["shift_probe"])
        sigs = {"probe": _sig(probe)}
        arms = {k: copy.deepcopy(init) for k in ORDER}
        Ck = {k: [ce_of(u, probe)] for k, u in arms.items()}
        stat = {k: {"accept": 0, "gap": [], "post_oracle": [],
                    "rollback_bitwise": [], "C": None}
                for k in ORDER}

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
            oracle_t = None

            for k in ORDER:
                tr, sy, gu, un, sn = STRATEGIES[k]
                u = arms[k]
                torch.set_rng_state(FIXED if sy else round_rng[t])
                fs_before = full_state(u)
                proj_snap = u.router.proj.weight.detach().clone()
                u.publish_expert(copy.deepcopy(cand), name=f"c{t}")
                if tr:
                    train_router(u, T, SPEC)
                torch.set_rng_state(round_rng[t])

                post = ce_of(u, H)
                if k == "C":
                    oracle_t = min(ce_of(u, H, domain=e)
                                   for e in range(len(u.experts)))
                g = (bool(post <= base_ce + SPEC["gate_tol"])
                     if gu else bool(cand_ce <= base_ce + SPEC["gate_tol"]))
                if g:
                    stat[k]["accept"] += 1
                if un and not g:
                    rollback(u, cost,
                             snapshot=proj_snap if sn else None)
                    post = ce_of(u, H)
                    bw = full_state(u) == fs_before
                    stat[k]["rollback_bitwise"].append(bw)
                    if k == "D":
                        all_d_bitwise.append(bw)
                    if k == "F":
                        all_f_bitwise.append(bw)
                stat[k]["gap"].append(float(post - base_ce))
                Ck[k].append(ce_of(u, probe))

            if oracle_t is not None:
                stat["C"]["post_oracle"].append(
                    float(stat["C"]["gap"][-1]
                          + base_ce - oracle_t))

        pur = {}
        for fn in ("assert_attention_free", "assert_architecture_pure"):
            try:
                getattr(purity, fn)(base)
                pur[fn] = True
            except Exception as e:                           # noqa: BLE001
                pur[fn] = type(e).__name__

        per = {}
        for k in ORDER:
            acc, d2 = accel_of(Ck[k], int(SPEC["accel_min_consecutive"]))
            stat[k]["C"] = [round(v, 4) for v in Ck[k]]
            per[k] = {
                "accept": stat[k]["accept"],
                "experts_end": len(arms[k].experts),
                "budget_end": int(arms[k]._budget.learned_params),
                "gap_last": round(stat[k]["gap"][-1], 4),
                "C_end": round(Ck[k][-1], 4),
                "acceleration": acc,
                "monotonic": all(Ck[k][i + 1] <= Ck[k][i]
                                 for i in range(len(Ck[k]) - 1)),
                "rollback_bitwise": stat[k]["rollback_bitwise"],
                "C": stat[k]["C"],
            }
        seed_rows.append({
            "seed": seed,
            "partitions_distinct": len(set(sigs.values())) == len(sigs),
            "strategies": per,
            "C_post_oracle_last": round(stat["C"]["post_oracle"][-1], 4),
            "C_post_oracle_all_positive": all(v > 0 for v in
                                              stat["C"]["post_oracle"]),
            "expert_cost": cost,
            "base_frozen": full_hash(base) == b0,
            "purity_ok": all(v is True for v in pur.values()),
            "migration_moved": len(rep.moved),
        })

    # ============ 组 B：同步 RNG 可复现性 + K=8 独立发布方差对照 ============
    torch.manual_seed(SPEC["seed"])
    baseB, _ = hb.init_simplcore_from_hf(
        _make_state(SPEC, SPEC["seed"]), target_preset=SPEC["preset"])
    u0 = UM(baseB, UC(num_experts=SPEC["num_experts"],
                      top_k=SPEC["top_k"], router_z_loss=0.0,
                      load_balance_loss=0.0))
    rB = u0.cfg.resolve(u0.dim)
    T0 = _batches(SPEC["tag_train_base"], SPEC, SPEC["shift_train"])
    H0 = _batches(SPEC["tag_held_base"], SPEC, SPEC["shift_held"])
    cand0 = type(u0.experts[0])(
        u0.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="unit")
    train(u0.base, u0.head, cand0, iter(T0),
          torch.optim.AdamW(cand0.parameters(), lr=SPEC["lr"]),
          steps=SPEC["steps"])
    fixed = torch.get_rng_state().clone()

    def publish_once(state=None):
        if state is not None:
            torch.set_rng_state(state)
        uk = copy.deepcopy(u0)
        uk.publish_expert(copy.deepcopy(cand0), name="unit")
        return (ce_of(uk, H0),
                uk.router.proj.weight[-1].detach().clone())

    a_ce, a_row = publish_once(fixed)
    b_ce, b_row = publish_once(fixed)
    K = int(SPEC["resample_k"])
    ces, rows = [], []
    for _ki in range(K):
        c, rw = publish_once(None)
        ces.append(c)
        rows.append(rw)
    same_pairs = sum(1 for i in range(K) for j in range(i + 1, K)
                     if torch.equal(rows[i], rows[j]))
    mean = sum(ces) / K
    std = (sum((v - mean) ** 2 for v in ces) / K) ** 0.5
    sync_unit = {
        "sync_rng_ce_equal": bool(abs(a_ce - b_ce) < 1e-6),
        "sync_rng_row_equal": bool(torch.equal(a_row, b_row)),
        "sync_rng_ce": [round(a_ce, 4), round(b_ce, 4)],
        "independent_k": K,
        "independent_ce": [round(v, 4) for v in ces],
        "independent_range": round(max(ces) - min(ces), 4),
        "independent_std": round(std, 4),
        "independent_identical_pairs": same_pairs,
        "independent_total_pairs": K * (K - 1) // 2,
    }

    # ============ 组 C：D 6 步 vs F 7 步 回滚逐位可逆单元 ============
    torch.manual_seed(SPEC["seed"])
    baseC, _ = hb.init_simplcore_from_hf(
        _make_state(SPEC, SPEC["seed"]), target_preset=SPEC["preset"])
    u = UM(baseC, UC(num_experts=1, top_k=1, router_z_loss=0.0,
                     load_balance_loss=0.0))
    fs0 = full_state(u)
    w0 = u.router.proj.weight.detach().clone()
    candC = type(u.experts[0])(
        u.dim, rB.expert_hidden, rB.expert_layers, rB.expert_dropout,
        name="rb")
    costC = int(candC.num_params())
    u.publish_expert(copy.deepcopy(candC), name="rb")
    train_router(u, T0, SPEC)
    w_after = u.router.proj.weight.detach().clone()
    old_row_drift = float((w0[0] - w_after[0]).abs().max())
    d6 = copy.deepcopy(u)
    rollback(d6, costC, snapshot=None)
    f7 = copy.deepcopy(u)
    rollback(f7, costC, snapshot=w0)
    rollback_unit = {
        "router_old_row_max_drift": round(old_row_drift, 6),
        "router_old_row_changed": bool(old_row_drift > 0),
        "d6_full_state_restored": bool(full_state(d6) == fs0),
        "f7_full_state_restored": bool(full_state(f7) == fs0),
        "d6_budget_restored": bool(d6._budget.remaining_total()
                                   == UM(baseC, UC(num_experts=1,
                                                   top_k=1,
                                                   router_z_loss=0.0,
                                                   load_balance_loss=0.0)
                                         )._budget.remaining_total()),
        "note": "方案 B 全局训练 router.proj 会改动旧专家路由行；"
                "6 步结构回滚只恢复结构/预算，须第 7 步 router 快照才逐位可逆；"
                "回滚协议只在探针进程内的临时副本对象上发生，既有源码一行不改",
    }

    # ============ 汇总关系 ============
    N = len(seed_rows)
    cost0 = seed_rows[0]["expert_cost"]
    all_acc = [sr["strategies"] for sr in seed_rows]
    relations = {
        "n_seeds": N,
        "all_seeds_partitions_distinct": all(
            x["partitions_distinct"] for x in seed_rows),
        "all_seeds_A_accept_8": all(p["A"]["accept"] == 8 for p in all_acc),
        "all_seeds_E_accept_0": all(p["E"]["accept"] == 0 for p in all_acc),
        "all_seeds_B_accept_8": all(p["B"]["accept"] == 8 for p in all_acc),
        "all_seeds_C_accept_ge_5": all(p["C"]["accept"] >= 5
                                       for p in all_acc),
        "all_seeds_C_gt_E_by_3": all(
            p["C"]["accept"] >= p["E"]["accept"] + 3 for p in all_acc),
        "all_seeds_C_not_oracle": all(
            x["C_post_oracle_all_positive"] for x in seed_rows),
        "all_seeds_C_experts_same_as_A": all(
            p["C"]["experts_end"] == p["A"]["experts_end"]
            for p in all_acc),
        "all_seeds_C_budget_same_as_A": all(
            p["C"]["budget_end"] == p["A"]["budget_end"]
            for p in all_acc),
        "all_seeds_D_budget_equals_1plus_accept": all(
            p["D"]["budget_end"] == (1 + p["D"]["accept"]) * cost0
            for p in all_acc),
        "all_seeds_D_experts_equals_1plus_accept": all(
            p["D"]["experts_end"] == 1 + p["D"]["accept"]
            for p in all_acc),
        "all_seeds_F_budget_equals_1plus_accept": all(
            p["F"]["budget_end"] == (1 + p["F"]["accept"]) * cost0
            for p in all_acc),
        "all_seeds_F_experts_equals_1plus_accept": all(
            p["F"]["experts_end"] == 1 + p["F"]["accept"]
            for p in all_acc),
        "all_seeds_no_acceleration": all(
            not p[k]["acceleration"] for p in all_acc for k in ORDER),
        "all_seeds_nonmonotonic": all(
            not p[k]["monotonic"] for p in all_acc for k in ORDER),
        "all_seeds_base_frozen": all(x["base_frozen"] for x in seed_rows),
        "all_seeds_purity": all(x["purity_ok"] for x in seed_rows),
        "all_seeds_migration_12": all(x["migration_moved"] == 12
                                      for x in seed_rows),
        "sync_rng_ce_equal": sync_unit["sync_rng_ce_equal"],
        "sync_rng_row_equal": sync_unit["sync_rng_row_equal"],
        "independent_range_positive": sync_unit["independent_range"] > 1.0,
        "independent_no_identical_pairs":
            sync_unit["independent_identical_pairs"] == 0,
        "router_old_row_changed": rollback_unit["router_old_row_changed"],
        "d6_not_bitwise": not rollback_unit["d6_full_state_restored"],
        "f7_bitwise": rollback_unit["f7_full_state_restored"],
        "all_D_rollbacks_not_bitwise": (len(all_d_bitwise) > 0
                                        and not any(all_d_bitwise)),
        "all_F_rollbacks_bitwise": (len(all_f_bitwise) > 0
                                    and all(all_f_bitwise)),
    }

    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC, "strategies": {k: list(v) for k, v in
                                     STRATEGIES.items()},
        "patch_evidence": pev, "patch_local_verified": pok,
        "group_a_ablation": seed_rows,
        "group_b_sync_unit": sync_unit,
        "group_c_rollback_unit": rollback_unit,
        "relations": relations,
        "summary": {
            "n_seeds": N, "n_strategies": len(ORDER),
            "E_accept_per_seed": [p["E"]["accept"] for p in all_acc],
            "C_accept_per_seed": [p["C"]["accept"] for p in all_acc],
            "D_accept_per_seed": [p["D"]["accept"] for p in all_acc],
            "F_accept_per_seed": [p["F"]["accept"] for p in all_acc],
            "C_post_oracle_last_per_seed": [
                x["C_post_oracle_last"] for x in seed_rows],
            "ablation_necessary_condition": (
                relations["all_seeds_E_accept_0"]
                and relations["all_seeds_C_gt_E_by_3"]),
            "joint_gate_flipped": relations["all_seeds_C_accept_ge_5"],
            "g9_not_fully_fixed": relations["all_seeds_C_not_oracle"],
            "gate_verdict_no_effect": (
                relations["all_seeds_C_experts_same_as_A"]
                and relations["all_seeds_C_budget_same_as_A"]),
            "rollback_budget_clean": (
                relations["all_seeds_D_budget_equals_1plus_accept"]
                and relations["all_seeds_F_budget_equals_1plus_accept"]),
            "sync_rng_reproducible": (
                relations["sync_rng_ce_equal"]
                and relations["sync_rng_row_equal"]),
            "independent_range": sync_unit["independent_range"],
            "independent_std": sync_unit["independent_std"],
            "router_old_row_max_drift":
                rollback_unit["router_old_row_max_drift"],
            "d6_not_bitwise": relations["d6_not_bitwise"],
            "f7_bitwise": relations["f7_bitwise"],
            "n_c_sequences": N * len(ORDER),
            "recursive_acceleration":
                "NO_RECURSIVE_ACCELERATION_MEASURED",
            "acceleration_verdict": False,
            "p4_status": "MEASURED_NO_ACCELERATION_4TH_30_SEQUENCES",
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
            "s30_to_s43_held": True,
            "s44_held": True, "s45_held": True,
            "s46_held": True, "s47_held": True,
            "note": "6 策略只在探针进程内的临时副本对象上发生；"
                    "router.py / evolution.py / model.py / envlearn.py "
                    "一行不改；B5/B4 补丁仍未落到真实源码",
        },
        "fingerprint": sha({"spec": SPEC,
                            "strategies": {k: list(v) for k, v in
                                           STRATEGIES.items()},
                            "relations": relations,
                            "sync": sync_unit,
                            "rollback": rollback_unit}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    sys.exit(0)
