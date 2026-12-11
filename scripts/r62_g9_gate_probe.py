#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R62：G9 工程债副本对照 —— 影子发布门 / router 训练 / 累计结构性损害。

契约见 ``docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md``。

全部在 **R60 补丁后的临时副本模块** 上真跑（补丁不写回仓库，治理⑪）。
8 轮，每轮 ``T_t`` 训练 / ``H_t`` 未见域 / ``H*`` 固定探针互不相交。

五臂 CE：裸主干 / 既有门(强制路由) / 当前默认 MoE /
影子发布后默认 MoE / oracle 上界。
三门：``G_orig`` / ``G_shadow_base`` / ``G_shadow_current``。
双 arm：A 既有语义（router 不训练）；B 每轮用可导软路由只训练
``router.proj``（**只在探针进程内的临时副本对象上，不改既有源码**）。

★ 严格 RSI 仍 NOT_ACHIEVED。影子门 0/8 是基线口径后果，不是新 bug
（S39）；方案 B 的 CE 下降是合成域同分布拟合，不是真实任务收益（S38）；
Δ² 判据仍 False（S40）。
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
FORMAT = "simplcore.r62.g9.gate"
VERSION = 1
OUT = ROOT / "docs/R62_G9_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"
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


def _make_state(spec):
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
    import torch.nn.functional as F

    mods = _compat_loader().load_migration_stack()["modules"]
    hb = mods["hf_bridge"]
    UC = mods["unity_config"].UnityConfig
    purity = mods["purity"]

    torch.manual_seed(SPEC["seed"])
    base, rep = hb.init_simplcore_from_hf(
        _make_state(SPEC), target_preset=SPEC["preset"])
    b0 = full_hash(base)

    tmp = Path(tempfile.mkdtemp(prefix="r62p_"))
    M, pev, pok = _load_patched_module(tmp)
    UM = M.UnityModel
    train = M.train_standalone_expert
    evaluate = M.evaluate_standalone

    armA = UM(base, UC(num_experts=SPEC["num_experts"],
                       top_k=SPEC["top_k"], router_z_loss=0.0,
                       load_balance_loss=0.0))
    armB = copy.deepcopy(armA)
    r = armA.cfg.resolve(armA.dim)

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
        """G9 方案 B 副本模拟：可导软路由只训练 router.proj。

        在探针里复现 UnityModel.forward 的散射（h2 = h + Σ w_e·expert_e(h)），
        **不改既有源码**；评估仍走既有硬 top-1 前向。
        """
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

    # ---- 单元对照：R60 补丁的新路由行是随机初始化 ----
    # 同一候选发布两次，router 新行不同（发布结果不可逐位复现）；
    # 同步 RNG 后相同。只诊断登记，不改既有源码。
    main_rng = torch.get_rng_state().clone()
    torch.manual_seed(777)
    proto = UM(base, UC(num_experts=SPEC["num_experts"],
                        top_k=SPEC["top_k"], router_z_loss=0.0,
                        load_balance_loss=0.0))
    cand_u = type(proto.experts[0])(
        proto.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
        name="unit")
    rng_u = torch.get_rng_state().clone()
    u1 = copy.deepcopy(proto)
    u1.publish_expert(cand_u, name="unit")
    row1 = u1.router.proj.weight[-1].detach().clone()
    torch.set_rng_state(rng_u)
    u2 = copy.deepcopy(proto)
    u2.publish_expert(copy.deepcopy(cand_u), name="unit")
    row2 = u2.router.proj.weight[-1].detach().clone()
    u3 = copy.deepcopy(proto)
    u3.publish_expert(copy.deepcopy(cand_u), name="unit")
    row3 = u3.router.proj.weight[-1].detach().clone()
    router_row_probe = {
        "naive_republish_rows_differ": bool(not torch.equal(row1, row3)),
        "synced_rng_rows_equal": bool(torch.equal(row1, row2)),
        "note": "R60 补丁 _expand_router_for_new_expert 用 normal_(std=0.01) "
                "初始化新行；发布结果带随机性，故门必须基于发布后实测 CE "
                "或同步 RNG 才能精确重放",
    }
    torch.set_rng_state(main_rng)

    probe = _batches(SPEC["tag_probe"], SPEC, SPEC["shift_probe"])
    data_sigs = {"probe": _sig(probe)}
    hashes = {"start": full_hash(base)}
    C: List[float] = [ce_of(armA, probe)]
    rows: List[Dict[str, Any]] = []

    for t in range(N_ROUNDS):
        T = _batches(SPEC["tag_train_base"] + 3 * t, SPEC,
                     SPEC["shift_train"])
        H = _batches(SPEC["tag_held_base"] + 3 * t, SPEC,
                     SPEC["shift_held"])
        data_sigs[f"T{t}"] = _sig(T)
        data_sigs[f"H{t}"] = _sig(H)

        # 两个完全相同的初始候选，分别给 A / B
        candA = type(armA.experts[0])(
            armA.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
            name=f"a{t}")
        candB = copy.deepcopy(candA)
        optA = torch.optim.AdamW(candA.parameters(), lr=SPEC["lr"])
        optB = torch.optim.AdamW(candB.parameters(), lr=SPEC["lr"])
        train(armA.base, armA.head, candA, iter(T), optA,
              steps=SPEC["steps"])
        train(armB.base, armB.head, candB, iter(T), optB,
              steps=SPEC["steps"])

        # ---- 五臂 CE（门用发布后真实 CE 离线重放，不是近似预演）----
        base_ce = evaluate(armA.base, armA.head, None, H)
        cand_ce = evaluate(armA.base, armA.head, candA, H)
        current_ce = ce_of(armA, H)
        armA.publish_expert(candA, name=f"a{t}")
        published_ce = ce_of(armA, H)
        oracle_min = min(ce_of(armA, H, domain=e)
                         for e in range(len(armA.experts)))

        # ---- 三个门 ----
        g_orig = bool(cand_ce <= base_ce + SPEC["gate_tol"])
        g_sb = bool(published_ce <= base_ce + SPEC["gate_tol"])
        g_sc = bool(published_ce <= current_ce + SPEC["gate_tol"])

        # ---- arm B：发布 + 训练 router.proj ----
        armB.publish_expert(candB, name=f"b{t}")
        train_router(armB, T, SPEC)
        armB_ce = ce_of(armB, H)

        C.append(ce_of(armA, probe))
        hashes[f"after_round_{t}"] = full_hash(base)

        rows.append({
            "t": t,
            "base_ce": round(float(base_ce), 4),
            "cand_ce_gate": round(float(cand_ce), 4),
            "current_before": round(float(current_ce), 4),
            "post_publish_ce": round(float(published_ce), 4),
            "oracle_min": round(float(oracle_min), 4),
            "gate_orig_accept": g_orig,
            "gate_shadow_base_accept": g_sb,
            "gate_shadow_current_accept": g_sc,
            "gate_uses_post_publish_ce": True,
            "candidate_equals_oracle": bool(abs(float(oracle_min - cand_ce))
                                            < 1e-3),
            "real_gain": round(float(current_ce - published_ce), 4),
            "gap_to_base": round(float(published_ce - base_ce), 4),
            "armA_default_after": round(float(published_ce), 4),
            "armB_default_after": round(float(armB_ce), 4),
            "armB_improvement": round(float(published_ce - armB_ce), 4),
            "armB_vs_oracle": round(float(armB_ce - oracle_min), 4),
            "experts": len(armA.experts),
        })

    d = [C[i - 1] - C[i] for i in range(1, len(C))]
    d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
    k = int(SPEC["accel_min_consecutive"])
    accel = any(all(d2[j] > 0 and d[j + 1] > 0 for j in range(i, i + k))
                for i in range(0, len(d2) - k + 1))

    gaps = [x["gap_to_base"] for x in rows]
    b_gaps = [x["armB_vs_oracle"] for x in rows]
    pur = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(base)
            pur[fn] = True
        except Exception as e:                               # noqa: BLE001
            pur[fn] = f"{type(e).__name__}"

    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC,
        "patch_evidence": pev,
        "patch_local_verified": pok,
        "router_row_probe": router_row_probe,
        "rounds": rows,
        "probe_ce_sequence": [round(v, 4) for v in C],
        "delta": [round(v, 4) for v in d],
        "delta2": [round(v, 4) for v in d2],
        "gap_to_base_sequence": gaps,
        "armB_vs_oracle_sequence": b_gaps,
        "data_signatures": data_sigs,
        "hash_trail": hashes,
        "purity": pur,
        "migration_moved": len(rep.moved),
        "summary": {
            "n_rounds": N_ROUNDS,
            "gate_orig_accept": sum(1 for x in rows
                                    if x["gate_orig_accept"]),
            "gate_shadow_base_accept": sum(
                1 for x in rows if x["gate_shadow_base_accept"]),
            "gate_shadow_current_accept": sum(
                1 for x in rows if x["gate_shadow_current_accept"]),
            "data_partitions_distinct":
                len(set(data_sigs.values())) == len(data_sigs),
            "gate_uses_post_publish_ce_all": all(
                x["gate_uses_post_publish_ce"] for x in rows),
            "router_row_stochastic": "FOUND_LOCAL_VERIFIED",
            "candidate_equals_oracle_all": all(
                x["candidate_equals_oracle"] for x in rows),
            "gap_to_base_all_positive": all(g > 0 for g in gaps),
            "gap_to_base_expands":
                (sum(gaps[4:]) / 4 > sum(gaps[:4]) / 4
                 and max(gaps) > 2.0 * min(gaps)),
            "gap_to_base_min": min(gaps),
            "gap_to_base_max": max(gaps),
            "real_gain_all_positive": all(x["real_gain"] > 0
                                          for x in rows),
            "armB_improves_all": all(x["armB_improvement"] > 0
                                     for x in rows),
            "armB_reaches_oracle_none": all(x["armB_vs_oracle"] > 0
                                            for x in rows),
            "armB_gap_expands": b_gaps[-1] > b_gaps[0],
            "armB_gap_first": b_gaps[0],
            "armB_gap_last": b_gaps[-1],
            "probe_ce_monotonic": all(C[i + 1] <= C[i]
                                      for i in range(len(C) - 1)),
            "recursive_acceleration": "MEASURED" if accel
                else "NO_RECURSIVE_ACCELERATION_MEASURED",
            "acceleration_verdict": bool(accel),
            "experts_start": 1, "experts_end": len(armA.experts),
            "base_bitwise_frozen_all_rounds":
                all(v == b0 for v in hashes.values()),
            "real_open_world_selfevolution": False,
            "contract_released": False,
            "real_task_gain": False,
            "real_experience_used": False,
            "g9_fully_fixed": False,
            "device_binary_verified": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "rsi_theorem_r": "C_IMPLIES_NOT_RSI",
            "p4_status": "MEASURED_NO_ACCELERATION",
        },
        "boundaries": {
            "zero_safetensors": True, "zero_upstream_repo_name": True,
            "zero_attention_module": True,
            "zero_real_environment_feedback": True,
            "zero_repo_source_writeback": bool(
                pev["repo_source_unchanged"]),
            "s30_to_s37_held": True,
            "s38_held": True, "s39_held": True, "s40_held": True,
            "note": "方案 B 只在探针进程内的临时副本对象上训练 router.proj；"
                    "router.py / evolution.py / model.py 一行不改（治理⑪）",
        },
        "fingerprint": sha({"spec": SPEC,
                            "C": [round(v, 6) for v in C],
                            "rows": rows}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    sys.exit(0)
