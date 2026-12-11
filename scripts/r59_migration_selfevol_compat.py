#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R59 线 B：Transformer 迁移 → 自进化链，**接口级兼容**真跑。

契约见 ``docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`` §2。

用**合成 state_dict**（GPT-2/Llama/Qwen 风格字段名，本地 torch.randn 生成）
真跑 ``hf_bridge.init_simplcore_from_hf`` → ``purity`` →
``UnityModel`` 冻结基座 → ``publish_expert`` → ``WeightBudget`` 守卫，
逐条判定 6 个「无缝」条件 C1–C6。

★ 边界（S30）：零真实权重文件 / 零 safetensors / 零上游仓库名 /
零真实经验文本 / 零训练步 / 零环境交互。兼容层证明的是
「迁移产物能直接喂给自进化链且主干不被污染」，
**不是**「自进化已达成」、不是 RSI；定理 R 不变、
``contract_released=false``。
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r59.migration.selfevol.compat"
VERSION = 1
OUT = ROOT / "docs/R59_MIGRATION_SELFEVOL_COMPAT.json"

# 合成 state_dict 规格（验证器据此**独立重建**，不从探针读张量）
SPEC: Dict[str, Any] = {
    "seed": 0, "V": 1024, "D": 128, "L": 2, "H": 512,
    "preset": "debug", "causal_len": 32, "causal_split": 16,
    "causal_tol": 1e-4, "unity_num_experts": 1, "unity_top_k": 1,
    "expected_moved": 12,
}

__all__ = ["FORMAT", "VERSION", "SPEC", "sha", "make_state_dict",
           "full_hash", "run"]


def sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _loader():
    p = ROOT / "scripts/r59_compat_loader.py"
    sp = importlib.util.spec_from_file_location("r59_compat_loader", p)
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


def make_state_dict(spec: Dict[str, Any]) -> Dict[str, Any]:
    """合成 transformer 风格 state_dict：零真实权重文件。"""
    import torch
    torch.manual_seed(spec["seed"])
    V, D, L, H = spec["V"], spec["D"], spec["L"], spec["H"]
    st: Dict[str, Any] = {
        "wte.weight": torch.randn(V, D),
        "ln_f.weight": torch.ones(D),
        "lm_head.weight": torch.randn(V, D),
    }
    for i in range(L):
        st[f"transformer.h.{i}.ln_1.weight"] = torch.ones(D)
        st[f"transformer.h.{i}.ln_2.weight"] = torch.ones(D)
        st[f"blocks.{i}.down_proj.weight"] = torch.randn(D, H)
        st[f"blocks.{i}.up_proj.weight"] = torch.randn(H, D)
        st[f"blocks.{i}.gate_proj.weight"] = torch.randn(H, D)
        # 源模型的注意力 / 位置编码键：桥接必须一律不碰
        st[f"blocks.{i}.attn.q_proj.weight"] = torch.randn(D, D)
        st[f"blocks.{i}.attn.k_proj.weight"] = torch.randn(D, D)
        st[f"blocks.{i}.rope.freqs"] = torch.randn(64)
    return st


def full_hash(model) -> str:
    """参数 + buffer 的逐位 sha256（按名字排序，确定性）。"""
    h = hashlib.sha256()
    for n, t in sorted(list(model.named_parameters())
                       + list(model.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def run() -> Dict[str, Any]:
    import torch
    stk = _loader().load_migration_stack()
    mods = stk["modules"]
    hb, purity = mods["hf_bridge"], mods["purity"]
    UnityModel, UnityConfig = (mods["unity_model"].UnityModel,
                               mods["unity_config"].UnityConfig)
    SelfEvo = mods["unity_evolution"].UnitySelfEvolution

    st = make_state_dict(SPEC)
    torch.manual_seed(SPEC["seed"])
    sgc, rep = hb.init_simplcore_from_hf(st, target_preset=SPEC["preset"])
    h0 = full_hash(sgc)

    # ---- C1 保守搬运（含形状错配负例）--------------------------------
    attn_keys = [k for k in st if any(
        x in k for x in ("attn.", "q_proj", "k_proj", "rope"))]
    st_bad = dict(st)
    st_bad["wte.weight"] = torch.randn(SPEC["V"] * 2, SPEC["D"])
    _, rep_bad = hb.init_simplcore_from_hf(
        st_bad, target_preset=SPEC["preset"])
    shape_skipped = [x[0] for x in rep_bad.skipped_shape]
    c1 = {
        "report_ok": bool(rep.ok),
        "n_moved": len(rep.moved),
        "expected_moved": SPEC["expected_moved"],
        "skipped_shape_clean": len(rep.skipped_shape) == 0,
        "mismatch_goes_to_skipped_shape": any("tok_emb" in x
                                              for x in shape_skipped),
        "mismatch_report_still_ok": bool(rep_bad.ok),
        "bad_embedding_shape_rejected": len(shape_skipped) > 0,
    }
    c1["ok"] = all((c1["report_ok"], c1["n_moved"] == SPEC["expected_moved"],
                    c1["skipped_shape_clean"],
                    c1["mismatch_goes_to_skipped_shape"],
                    c1["mismatch_report_still_ok"]))

    # ---- C2 注意力零触碰 ---------------------------------------------
    moved_attn = [m for m in rep.moved if any(
        x in m for x in ("attn", "q_proj", "k_proj", "rope"))]
    param_attn = [n for n, _ in sgc.named_parameters() if any(
        x in n for x in ("q_proj", "k_proj", "v_proj", "rope", "rotary"))]
    purity_ok = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(sgc)
            purity_ok[fn] = True
        except Exception as e:                              # noqa: BLE001
            purity_ok[fn] = f"{type(e).__name__}: {str(e)[:90]}"
    mixer = type(sgc.blocks[0].mixer).__name__
    c2 = {
        "n_attention_source_keys": len(attn_keys),
        "n_attention_keys_moved": len(moved_attn),
        "n_attention_params_in_model": len(param_attn),
        "mixer": mixer,
        "purity": purity_ok,
    }
    c2["ok"] = (len(attn_keys) >= 4 and not moved_attn and not param_attn
                and mixer == "SpectralGlobalConv"
                and all(v is True for v in purity_ok.values()))

    # ---- C3 因果性继承（容差级，不冒充逐位 0）------------------------
    idx = torch.randint(0, sgc.config.vocab_size, (1, SPEC["causal_len"]))
    with torch.no_grad():
        y1 = sgc(idx)
        x = idx.clone()
        x[:, SPEC["causal_split"]:] = torch.randint(
            0, sgc.config.vocab_size,
            (1, SPEC["causal_len"] - SPEC["causal_split"]))
        y2 = sgc(x)
    delta = float((y1[:, :SPEC["causal_split"]]
                   - y2[:, :SPEC["causal_split"]]).abs().max())
    c3 = {"max_abs_delta": delta, "tol": SPEC["causal_tol"],
          "within_tol": delta < SPEC["causal_tol"],
          "not_bitwise_zero": delta > 0.0,
          "note": "bf16/TF32 容差级不变；如实登记非零，不冒充逐位 0"}
    c3["ok"] = c3["within_tol"]

    # ---- C4 自进化链冻结主干 -----------------------------------------
    unity = UnityModel(sgc, UnityConfig(
        num_experts=SPEC["unity_num_experts"], top_k=SPEC["unity_top_k"]))
    h1 = full_hash(sgc)
    frozen = all(not p.requires_grad for p in sgc.parameters())
    c4 = {
        "base_requires_grad_all_false": frozen,
        "base_hash_unchanged_by_construction": h0 == h1,
        "base_hash": h0,
        "n_experts_initial": len(unity.experts),
        "selfevo_class": SelfEvo.__name__,
        "selfevo_has_register_domain": hasattr(SelfEvo, "register_domain"),
    }
    c4["ok"] = (frozen and h0 == h1
                and c4["n_experts_initial"] == SPEC["unity_num_experts"]
                and c4["selfevo_has_register_domain"])

    # ---- C5 专家发布不改主干 -----------------------------------------
    before = full_hash(sgc)
    candidate = copy.deepcopy(unity.experts[0])
    new_idx = unity.publish_expert(candidate, name="r59_domain")
    after = full_hash(sgc)
    c5 = {
        "published_index": new_idx,
        "n_experts_after": len(unity.experts),
        "experts_incremented": len(unity.experts)
        == c4["n_experts_initial"] + 1,
        "base_hash_unchanged_by_publish": before == after,
        "learned_params": int(unity._budget.learned_params),
    }
    c5["ok"] = (c5["experts_incremented"]
                and c5["base_hash_unchanged_by_publish"])

    # ---- C6 预算守卫 / 回滚锚点 --------------------------------------
    guard_raised = False
    try:
        unity._budget.max_learned = unity._budget.learned_params + 1
        unity.spawn_expert()
    except ValueError:
        guard_raised = True
    after_guard = full_hash(sgc)
    c6 = {
        "budget_guard_raised": guard_raised,
        "base_hash_unchanged_after_reject": after_guard == before,
        "rollback_anchor": "发布只写专家槽 ⇒ 任何拒绝/撤销无需回滚主干",
        "expert_slots_are_registered_not_generated": True,
    }
    c6["ok"] = guard_raised and c6["base_hash_unchanged_after_reject"]

    conditions = {"C1_conservative_migration": c1,
                  "C2_attention_untouched": c2,
                  "C3_causality_inherited": c3,
                  "C4_base_frozen": c4,
                  "C5_publish_keeps_base": c5,
                  "C6_budget_guard_rollback": c6}
    n_ok = sum(1 for c in conditions.values() if c["ok"])
    return {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC,
        "alias_install": {k: v for k, v in stk["alias_install"].items()
                          if k != "aliases"},
        "conditions": conditions,
        "summary": {
            "migration_selfevol_compat":
                "ACHIEVED_INTERFACE_ONLY" if n_ok == 6 else "NOT_ACHIEVED",
            "seamless_conditions": f"{n_ok}/6",
            "all_conditions_pass": n_ok == 6,
            "selfevolution_achieved": False,
            "contract_released": False,
            "real_1b_weights_migrated": False,
            "real_experience_used": False,
            "training_steps": 0,
            "device_binary_verified": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "rsi_theorem_r": "C_IMPLIES_NOT_RSI",
        },
        "boundaries": {
            "zero_safetensors": True,
            "zero_upstream_repo_name": True,
            "zero_attention_module": True,
            "zero_real_environment_feedback": True,
            "s30_boundary_held": True,
            "s31_boundary_held": True,
            "not_rsi": True,
            "note": "自进化真跑对应 R58 候选路径 A1（开放世界反馈），"
                    "判定 REQUIRES_AUTHORIZATION；本轮只做接口兼容",
        },
        "fingerprint": sha({"spec": SPEC, "n_ok": n_ok,
                            "conditions": {k: v["ok"] for k, v
                                           in conditions.items()}}),
    }


if __name__ == "__main__":
    r = run()
    OUT.write_text(json.dumps(r, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(json.dumps(r["summary"], ensure_ascii=False))
    for k, v in r["conditions"].items():
        print(f"  {'PASS' if v['ok'] else 'FAIL'} {k}")
    sys.exit(0)
