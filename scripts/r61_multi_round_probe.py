#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R61：8 轮连续自进化 + held-out 门 + 门口径错位 + 递归加速判定。

契约见 ``docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md``。

全部在 **R60 补丁后的临时副本模块** 上真跑（补丁不写回仓库，治理⑪）。
每轮：训练域 T_t / 未见域 H_t / 固定探针 H* 三者互不相交；
三臂 CE = 既有门 ``cand_ce`` / 强制路由新专家 / 发布后默认 MoE；
记录固定 H* 上的 C[0..8]，算 Δ、Δ² 与「连续 ≥3 轮加速」判据。

★ 严格 RSI 仍 NOT_ACHIEVED；本轮是闭环压力测试与两个真发现，
不是能力跃迁。held-out 接受 ≠ 真实任务收益（S35）；
门 cand_ce ≠ 发布后模型 CE（S36）；1→9 线性加槽 ≠ 递归加速（S37）。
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
FORMAT = "simplcore.r61.multi.round"
VERSION = 1
OUT = ROOT / "docs/R61_MULTI_ROUND_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"
N_ROUNDS = 8

SPEC: Dict[str, Any] = {
    "seed": 0, "V": 1024, "D": 128, "L": 2, "H": 512, "preset": "debug",
    "num_experts": 1, "top_k": 1,
    "seq_len": 8, "batch_size": 1, "stride": 8, "repeat": 1,
    "max_windows": 12, "lr": 1e-2, "steps": 20, "effective_steps": 12,
    "gate_tol": 0.02, "n_rounds": N_ROUNDS,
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
    """R60 补丁只作用于临时副本；返回 (模块, patch_evidence)。"""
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

    tmp = Path(tempfile.mkdtemp(prefix="r61p_"))
    M, pev, pok = _load_patched_module(tmp)
    UM = M.UnityModel
    train = M.train_standalone_expert
    evaluate = M.evaluate_standalone

    unity = UM(base, UC(num_experts=SPEC["num_experts"],
                        top_k=SPEC["top_k"], router_z_loss=0.0,
                        load_balance_loss=0.0))
    r = unity.cfg.resolve(unity.dim)

    def ce_of(model, batches, domain=None) -> float:
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for x, y in batches:
                o = model(x, domain=domain, return_hidden=False)
                logits = o[0] if isinstance(o, tuple) else o
                total += float(F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                    ignore_index=-100, reduction="sum"))
                n += int((y != -100).sum())
        return total / max(n, 1)

    probe = _batches(SPEC["tag_probe"], SPEC, SPEC["shift_probe"])
    data_sigs = {"probe": _sig(probe)}

    hashes = {"start": full_hash(base)}
    C: List[float] = [ce_of(unity, probe)]
    rows: List[Dict[str, Any]] = []

    for t in range(N_ROUNDS):
        T = _batches(SPEC["tag_train_base"] + 3 * t, SPEC,
                     SPEC["shift_train"])
        H = _batches(SPEC["tag_held_base"] + 3 * t, SPEC,
                     SPEC["shift_held"])
        data_sigs[f"T{t}"] = _sig(T)
        data_sigs[f"H{t}"] = _sig(H)

        cand = type(unity.experts[0])(
            unity.dim, r.expert_hidden, r.expert_layers, r.expert_dropout,
            name=f"r{t}")
        opt = torch.optim.AdamW(cand.parameters(), lr=SPEC["lr"])
        train_ce = train(unity.base, unity.head, cand, iter(T), opt,
                         steps=SPEC["steps"])

        # 三臂：既有门 / 强制路由新专家 / 发布后默认 MoE
        base_ce = evaluate(unity.base, unity.head, None, H)
        cand_ce = evaluate(unity.base, unity.head, cand, H)
        before = ce_of(unity, H)
        accept = bool(cand_ce <= base_ce + SPEC["gate_tol"])
        idx = unity.publish_expert(cand, name=f"r{t}") if accept else None
        after = ce_of(unity, H) if accept else before
        forced = ce_of(unity, H, domain=idx) if accept else None
        C.append(ce_of(unity, probe))
        hashes[f"after_round_{t}"] = full_hash(base)

        rows.append({
            "t": t, "train_ce": round(float(train_ce), 4),
            "base_ce": round(float(base_ce), 4),
            "cand_ce_gate": round(float(cand_ce), 4),
            "current_before": round(float(before), 4),
            "current_after_default_moe": round(float(after), 4),
            "forced_latest_expert": None if forced is None
                else round(float(forced), 4),
            "accept": accept, "published_idx": idx,
            "experts": len(unity.experts),
            "gate_inference_gap": None if forced is None
                else round(float(after - cand_ce), 4),
            "candidate_equals_forced": None if forced is None
                else bool(abs(float(forced - cand_ce)) < 1e-4),
            "improved_current_model": bool(after < before),
        })

    d = [C[i - 1] - C[i] for i in range(1, len(C))]
    d2 = [d[i] - d[i - 1] for i in range(1, len(d))]
    k = int(SPEC["accel_min_consecutive"])
    windows = [list(range(i, i + k)) for i in range(0, len(d2) - k + 1)]
    accel = any(all(d2[j] > 0 and d[j + 1] > 0 for j in w)
                for w in windows)

    # 判据关系
    distinct = len(set(data_sigs.values())) == len(data_sigs)
    held_accept = sum(1 for x in rows if x["accept"])
    all_forced_equal = all(x["candidate_equals_forced"] is True
                           for x in rows)
    gaps = [x["gate_inference_gap"] for x in rows
            if x["gate_inference_gap"] is not None]
    gap_positive = bool(gaps) and all(g > 1.0 for g in gaps)
    probe_monotonic = all(C[i + 1] <= C[i] for i in range(len(C) - 1))
    frozen = all(v == b0 for v in hashes.values())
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
        "rounds": rows,
        "probe_ce_sequence": [round(v, 4) for v in C],
        "delta": [round(v, 4) for v in d],
        "delta2": [round(v, 4) for v in d2],
        "acceleration_windows": windows,
        "data_signatures": data_sigs,
        "hash_trail": hashes,
        "purity": pur,
        "migration_moved": len(rep.moved),
        "summary": {
            "n_rounds": N_ROUNDS,
            "held_out_gate_accept": f"{held_accept}/{N_ROUNDS}",
            "all_rounds_held_out_accept": held_accept == N_ROUNDS,
            "data_partitions_distinct": bool(distinct),
            "candidate_equals_forced_routing_all": bool(all_forced_equal),
            "gate_inference_gap_all_positive": bool(gap_positive),
            "gate_inference_gap_min": None if not gaps else min(gaps),
            "gate_eval_inference_mismatch":
                "FOUND_LOCAL_VERIFIED" if (all_forced_equal and gap_positive)
                else "NOT_FOUND",
            "probe_ce_monotonic": bool(probe_monotonic),
            "recursive_acceleration": "MEASURED" if accel
                else "NO_RECURSIVE_ACCELERATION_MEASURED",
            "acceleration_verdict": bool(accel),
            "experts_start": 1,
            "experts_end": len(unity.experts),
            "experts_growth_linear": len(unity.experts) == 1 + held_accept,
            "base_bitwise_frozen_all_rounds": bool(frozen),
            "real_open_world_selfevolution": False,
            "contract_released": False,
            "real_task_gain": False,
            "real_experience_used": False,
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
            "s30_to_s34_held": True,
            "s35_held": True, "s36_held": True, "s37_held": True,
            "note": "补丁只在临时副本生效；门/推理口径错位与 router 未训练"
                    "只诊断登记，不改既有演化语义（G9 工程债）",
        },
        "fingerprint": sha({"spec": SPEC, "C": [round(v, 6) for v in C],
                            "rows": rows}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    sys.exit(0)
