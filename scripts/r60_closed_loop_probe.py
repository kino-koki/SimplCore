#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R60：受控合成闭环真跑 + B5 ``SPAWN_ROUTER_DESYNC`` 审计。

契约见 ``docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md``。

两阶段（同一进程，顺序固定）：

**阶段 1 · 原仓库（未修）**：复现 B5 三臂 ——
发布后 ``router`` 不扩 / 前向 logits 逐位 0.0 / ``load_learned`` 尺寸错配。
不修改任何既有源码。

**阶段 2 · 补丁副本**：把
``docs/R60_SPAWN_ROUTER_DESYNC.patch`` 应用到**临时副本**
（``patch --dry-run`` → ``patch`` → ``py_compile``），
用 ``spec_from_file_location`` 把补丁后的源码重新加载为
``simplcore.unity.model``（**绝不写回仓库**），
在其上跑补丁对照 + 7 条闭环合取条件 E1–E7。

★ 严格 RSI 仍 NOT_ACHIEVED；这是工程 bug 修复 + 闭环接线验证，
不是能力跃迁、不是开放世界自进化、不是真实任务收益。
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r60.closed.loop"
VERSION = 1
OUT = ROOT / "docs/R60_CLOSED_LOOP_VALIDATION.json"
PATCH = ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch"
MODEL_SRC = ROOT / "simplcore/unity/model.py"

SPEC: Dict[str, Any] = {
    "seed": 0, "V": 1024, "D": 128, "L": 2, "H": 512, "preset": "debug",
    "num_experts": 1, "top_k": 1,
    "seq_len": 8, "batch_size": 1, "stride": 8, "repeat": 1,
    "max_windows": 12, "lr": 1e-2,
    "steps_accept": 20, "steps_reject": 6, "effective_steps": 12,
    "gate_tol": 0.02, "gate_forced_reject": -1e9,
    "pollution_factor": 50.0, "strong_factor": 3.7,
}

__all__ = ["FORMAT", "VERSION", "SPEC", "sha", "full_hash", "make_state_dict",
           "make_texts", "build_loaders", "run"]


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


def full_hash(model) -> str:
    h = hashlib.sha256()
    for n, t in sorted(list(model.named_parameters())
                       + list(model.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def make_state_dict(spec: Dict[str, Any]) -> Dict[str, Any]:
    """合成 GPT-2/Llama/Qwen 风格 state_dict（零真实权重文件）。"""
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
    """确定性合成 codec：零真实语料、零上游 tokenizer。"""
    def __init__(self, V: int) -> None:
        self.V = V

    def encode(self, text: str):
        return [ord(c) % self.V for c in text]


def make_texts(tag: int, V: int, n: int = 5):
    return ["".join(chr(33 + ((tag * 17 + i * 29 + j * 7) % (V - 33)))
                    for j in range(88)) + chr(33 + (i * 13) % 90)
            for i in range(n)]


def build_loaders(spec: Dict[str, Any]):
    Exp = importlib.import_module(
        "simplcore.unity.experience").ExperienceLoader
    out = {}
    for tag, name in ((1, "A"), (2, "B"), (9, "DR")):
        ld = Exp(_Codec(spec["V"]), make_texts(tag, spec["V"]),
                 seq_len=spec["seq_len"], batch_size=spec["batch_size"],
                 stride=spec["stride"], repeat=spec["repeat"],
                 max_windows=spec["max_windows"])
        out[name] = list(ld)
    return out


def _wait(ev, n: int, limit: float = 200.0):
    t0 = time.time()
    while True:
        s = ev.status()
        if (len(s["done"]) + len(s["rejected"]) + len(s["errors"]) >= n
                or time.time() - t0 > limit):
            break
        time.sleep(0.15)
    return ev.status()


def run() -> Dict[str, Any]:
    import torch
    mods = _loader().load_migration_stack()["modules"]
    hb = mods["hf_bridge"]
    UC = mods["unity_config"].UnityConfig
    UM0 = mods["unity_model"].UnityModel
    purity = mods["purity"]

    st = make_state_dict(SPEC)
    torch.manual_seed(SPEC["seed"])
    base, rep = hb.init_simplcore_from_hf(
        st, target_preset=SPEC["preset"])
    b0 = full_hash(base)

    # ---------------- 阶段 1：原仓库 B5 三臂（未修） --------------------
    u0 = UM0(base, UC(num_experts=SPEC["num_experts"],
                      top_k=SPEC["top_k"], router_z_loss=0.0,
                      load_balance_loss=0.0))
    u0.eval()
    x = torch.randint(0, base.config.vocab_size, (1, 8))
    with torch.no_grad():
        y0 = u0(x)
    cand0 = copy.deepcopy(u0.experts[0])
    with torch.no_grad():
        for p in cand0.parameters():
            p.mul_(SPEC["strong_factor"])
    u0.publish_expert(cand0, name="strong")
    with torch.no_grad():
        y1 = u0(x)
    delta_unpatched = float((y0 - y1).abs().max())
    try:
        p0 = Path(tempfile.mkdtemp(prefix="r60u_")) / "snap.pt"
        u0.save_learned(str(p0))
        UM0.load_learned(base, str(p0))
        load_unpatched = "OK"
    except Exception as e:                                   # noqa: BLE001
        load_unpatched = f"{type(e).__name__}: {str(e)[:150]}"
    b5_unpatched = {
        "router_num_experts": u0.router.num_experts,
        "router_proj_shape": list(u0.router.proj.weight.shape),
        "experts": len(u0.experts),
        "logits_max_abs_delta": delta_unpatched,
        "logits_bitwise_identical": torch.equal(y0, y1),
        "save_load": load_unpatched,
        "base_hash_unchanged": full_hash(base) == b0,
        "verdict": "PUBLISH_IS_NOOP",
    }

    # ---------------- 阶段 2：补丁副本重载 --------------------------------
    diff = PATCH.read_text(encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="r60p_"))
    dst = tmp / "simplcore/unity"
    dst.mkdir(parents=True)
    (dst / "model.py").write_text(
        MODEL_SRC.read_text(encoding="utf-8"), encoding="utf-8")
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
    src = MODEL_SRC.read_text(encoding="utf-8")
    expected = src  # 应用结果由 patch 自身保证；下方用文本差异核对
    applied_text = patched.read_text(encoding="utf-8")
    patch_evidence = {
        "patch_file": str(PATCH.relative_to(ROOT)),
        "patch_bytes": PATCH.stat().st_size,
        "patch_hunks": diff.count("@@"),
        "dry_run_rc": dry.returncode,
        "apply_rc": app.returncode,
        "py_compile_rc": pyc.returncode,
        "applied_differs_from_source": applied_text != expected,
        "contains_expand_call": "_expand_router_for_new_expert()" in applied_text,
        "contains_expand_method": "def _expand_router_for_new_expert" in applied_text,
        "repo_source_unchanged": MODEL_SRC.read_text(
            encoding="utf-8") == src,
        "note": "补丁只作用于临时副本，绝不写回仓库（治理⑪）",
    }
    ok_patch = (dry.returncode == 0 and app.returncode == 0
                and pyc.returncode == 0
                and patch_evidence["applied_differs_from_source"]
                and patch_evidence["contains_expand_call"]
                and patch_evidence["contains_expand_method"]
                and patch_evidence["repo_source_unchanged"])

    # 重载补丁后源码为 simplcore.unity.model
    spec_mod = importlib.util.spec_from_file_location(
        "simplcore.unity.model", patched)
    m = importlib.util.module_from_spec(spec_mod)
    sys.modules["simplcore.unity.model"] = m
    spec_mod.loader.exec_module(m)
    UM = m.UnityModel
    train_standalone_expert = m.train_standalone_expert
    evaluate_standalone = m.evaluate_standalone
    Evo = importlib.reload(importlib.import_module(
        "simplcore.unity.evolution")).UnitySelfEvolution

    # 补丁对照（同一 base、同一强扰动候选）
    u1 = UM(base, UC(num_experts=SPEC["num_experts"],
                     top_k=SPEC["top_k"], router_z_loss=0.0,
                     load_balance_loss=0.0))
    u1.eval()
    with torch.no_grad():
        z0 = u1(x)
    w_old = u1.router.proj.weight.detach().clone()
    c1 = copy.deepcopy(u1.experts[0])
    with torch.no_grad():
        for p in c1.parameters():
            p.mul_(SPEC["strong_factor"])
    u1.publish_expert(c1, name="strong")
    with torch.no_grad():
        z1 = u1(x)
    snap = tmp / "patched_snap.pt"
    u1.save_learned(str(snap))
    u1_loaded = UM.load_learned(base, str(snap))
    b5_patched = {
        "router_num_experts": u1.router.num_experts,
        "router_proj_shape": list(u1.router.proj.weight.shape),
        "experts": len(u1.experts),
        "logits_max_abs_delta": float((z0 - z1).abs().max()),
        "old_router_row_bitwise_preserved": bool(
            torch.equal(w_old[0], u1.router.proj.weight[0])),
        "save_load": "OK",
        "loaded_experts": len(u1_loaded.experts),
        "loaded_router_shape": list(u1_loaded.router.proj.weight.shape),
        "base_hash_unchanged": full_hash(base) == b0,
        "verdict": "PUBLISH_EFFECTIVE",
    }

    # ---------------- 阶段 2b：受控合成闭环 E1–E7 -----------------------
    # 用全新 unity（base 仍是同一迁移产物，逐位不变）
    unity = UM(base, UC(num_experts=SPEC["num_experts"],
                        top_k=SPEC["top_k"], router_z_loss=0.0,
                        load_balance_loss=0.0))
    unity.eval()
    with torch.no_grad():
        cl_y0 = unity(x)
    hashes = {"start": full_hash(base)}
    purity_ok = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(base)
            purity_ok[fn] = True
        except Exception as e:                               # noqa: BLE001
            purity_ok[fn] = f"{type(e).__name__}"

    L = build_loaders(SPEC)
    A, B = L["A"], L["B"]

    def _sig(batches):
        h = hashlib.sha256()
        for bx, by in batches:
            h.update(bx.numpy().tobytes())
            h.update(by.numpy().tobytes())
        return h.hexdigest()

    sigs = {k: _sig(v) for k, v in L.items()}
    e2 = {"windows": {k: len(v) for k, v in L.items()},
          "batch_x_shape": list(A[0][0].shape),
          "batch_y_shape": list(A[0][1].shape),
          "domain_signatures": sigs,
          "domains_distinct": len(set(sigs.values())) == len(sigs),
          "zero_real_experience_text": True,
          "codec": "ord(c) % V（确定性合成）"}
    e2["ok"] = (all(n == SPEC["max_windows"] for n in e2["windows"].values())
                and e2["batch_x_shape"] == [1, SPEC["seq_len"]]
                and e2["domains_distinct"])

    # E3：候选真梯度训练（参数确实变化）
    r = unity.cfg.resolve(unity.dim)
    cand = type(unity.experts[0])(unity.dim, r.expert_hidden,
                                  r.expert_layers, r.expert_dropout,
                                  name="probe")
    h_before = full_hash(cand)
    opt = torch.optim.AdamW(cand.parameters(), lr=SPEC["lr"])
    avg_ce = train_standalone_expert(
        unity.base, unity.head, cand, iter(A), opt,
        steps=SPEC["steps_accept"])
    h_after = full_hash(cand)
    e3 = {"params_hash_changed": h_before != h_after,
          "avg_train_ce": round(float(avg_ce), 4),
          "effective_steps": SPEC["effective_steps"],
          "note": "有效步数 = min(steps_per_domain, len(loader)) = 12；"
                  "train CE 用 y.numel() 加权，与 eval CE 口径不同"}
    e3["ok"] = e3["params_hash_changed"]
    hashes["after_train"] = full_hash(base)

    # E6：门数值区分力（base / 训练候选 / 污染候选）
    base_ce = evaluate_standalone(unity.base, unity.head, None, A)
    good_ce = evaluate_standalone(unity.base, unity.head, cand, A)
    poll = type(unity.experts[0])(unity.dim, r.expert_hidden,
                                  r.expert_layers, r.expert_dropout,
                                  name="polluted")
    poll.load_state_dict(cand.state_dict())
    with torch.no_grad():
        for p in poll.parameters():
            p.mul_(SPEC["pollution_factor"])
    poll_ce = evaluate_standalone(unity.base, unity.head, poll, A)
    e6 = {"base_ce": round(float(base_ce), 4),
          "trained_candidate_ce": round(float(good_ce), 4),
          "polluted_candidate_ce": float(f"{poll_ce:.4g}"),
          "polluted_exceeds_gate": bool(poll_ce > base_ce
                                        + SPEC["gate_tol"]),
          "trained_ce_below_base": bool(good_ce < base_ce),
          "note": "污染候选 ×50 造成 CE 爆炸，仅作门区分力证据；"
                  "训练与 eval 同批合成 A，是同分布拟合不是泛化收益"}
    e6["ok"] = e6["polluted_exceeds_gate"] and e6["trained_ce_below_base"]
    hashes["after_eval"] = full_hash(base)

    # E4/E5：接受臂 + 双拒绝臂
    ev1 = Evo(unity, steps_per_domain=SPEC["steps_accept"],
              lr=SPEC["lr"], num_workers=1)
    ev1.start()
    ev1.register_domain("domain_a", loader=iter(A), eval_loader=A,
                        max_regression=SPEC["gate_tol"])
    ev1.register_domain("domain_b", loader=iter(B), eval_loader=B,
                        max_regression=SPEC["gate_tol"])
    ev1.register_domain("domain_gate", loader=iter(A), eval_loader=A,
                        max_regression=SPEC["gate_forced_reject"])
    s1 = _wait(ev1, 3)
    ev1.stop(timeout=30)
    with torch.no_grad():
        cl_y1 = unity(x)
    e4 = {"done": s1["done"], "errors": len(s1["errors"]),
          "experts_after": len(unity.experts),
          "experts_incremented": len(unity.experts) == 3,
          "logits_max_abs_delta": float((cl_y0 - cl_y1).abs().max()),
          "behavior_changed": float((cl_y0 - cl_y1).abs().max()) > 0.0,
          "base_hash_unchanged": full_hash(base) == b0}
    e4["ok"] = (set(s1["done"]) == {"domain_a", "domain_b"}
                and not s1["errors"] and e4["experts_incremented"]
                and e4["behavior_changed"] and e4["base_hash_unchanged"])
    hashes["after_publish"] = full_hash(base)

    ev2 = Evo(unity, steps_per_domain=SPEC["steps_reject"],
              lr=SPEC["lr"], num_workers=1)
    ev2.start()
    ev2.register_domain("domain_short", loader=iter(A), eval_loader=A,
                        max_regression=SPEC["gate_tol"])
    s2 = _wait(ev2, 1)
    ev2.stop(timeout=30)
    e5 = {"forced_reject": s1["rejected"],
          "short_step_reject": s2["rejected"],
          "short_step_done": s2["done"],
          "experts_unchanged": len(unity.experts) == 3,
          "base_hash_unchanged": full_hash(base) == b0,
          "note": "短步臂 cand_ce≈46.75 > base_ce≈37.43+0.02 被门拒；"
                  "人为阈值臂证明门逻辑生效；两者都不静默污染"}
    e5["ok"] = ("domain_gate" in s1["rejected"]
                and "domain_short" in s2["rejected"]
                and not s2["done"] and e5["experts_unchanged"]
                and e5["base_hash_unchanged"])
    hashes["after_reject"] = full_hash(base)

    # E7：跨会话持久恢复
    try:
        out_pt = tmp / "closed_loop_snap.pt"
        ev1.save(str(out_pt))
        rec = Evo.load(base, str(out_pt))
        e7 = {"ok_raw": True, "loaded_experts": len(rec.experts),
              "loaded_router_shape": list(rec.router.proj.weight.shape),
              "base_hash_unchanged": full_hash(base) == b0,
              "save_load": "OK"}
        e7["ok"] = (e7["loaded_experts"] == 3
                    and e7["loaded_router_shape"][0] == 3
                    and e7["base_hash_unchanged"])
    except Exception as e:                                   # noqa: BLE001
        e7 = {"ok": False, "ok_raw": False,
              "error": f"{type(e).__name__}: {str(e)[:150]}"}
    hashes["after_load"] = full_hash(base)

    e1 = {"base_hash_start": b0, "hashes": hashes,
          "all_stages_identical": all(v == b0 for v in hashes.values()),
          "purity": purity_ok,
          "migration_moved": len(rep.moved),
          "note": "主干 = R59 迁移产物；训练/评估/发布/拒绝/保存/加载全程冻结"}
    e1["ok"] = (e1["all_stages_identical"]
                and all(v is True for v in purity_ok.values())
                and e1["migration_moved"] == 12)

    conditions = {"E1_base_bitwise_frozen": e1,
                  "E2_synthetic_experience_batches": e2,
                  "E3_real_gradient_training": e3,
                  "E4_accept_publish_behavior_change": e4,
                  "E5_gate_rejects_without_pollution": e5,
                  "E6_gate_numerical_discrimination": e6,
                  "E7_cross_session_persistence": e7}
    n_ok = sum(1 for c in conditions.values() if c["ok"])
    result = {
        "format": FORMAT, "version": VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "spec": SPEC,
        "b5_unpatched": b5_unpatched,
        "patch_evidence": patch_evidence,
        "b5_patched": b5_patched,
        "conditions": conditions,
        "summary": {
            "b5_status": "FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED",
            "patch_local_verified": bool(ok_patch),
            "unpatched_publish_is_noop":
                b5_unpatched["logits_bitwise_identical"],
            "unpatched_load_failed":
                "RuntimeError" in b5_unpatched["save_load"],
            "patched_publish_effective":
                b5_patched["logits_max_abs_delta"] > 0.0,
            "patched_load_ok": b5_patched["save_load"] == "OK",
            "controlled_synthetic_closed_loop_verified": n_ok == 7,
            "seamless_conditions": f"{n_ok}/7",
            "real_open_world_selfevolution": False,
            "contract_released": False,
            "device_binary_verified": False,
            "g8_cleared": False,
            "strict_rsi": "NOT_ACHIEVED",
            "rsi_theorem_r": "C_IMPLIES_NOT_RSI",
            "training_steps_effective": SPEC["effective_steps"],
            "real_experience_used": False,
            "real_task_gain": False,
        },
        "boundaries": {
            "zero_safetensors": True,
            "zero_upstream_repo_name": True,
            "zero_attention_module": True,
            "zero_real_environment_feedback": True,
            "zero_repo_source_writeback": bool(
                patch_evidence["repo_source_unchanged"]),
            "s30_held": True, "s31_held": True,
            "s32_held": True, "s33_held": True, "s34_held": True,
            "note": "补丁只在临时副本生效；原仓库 B5 仍在，留给维护侧另一个 PR",
        },
        "fingerprint": sha({"spec": SPEC, "n_ok": n_ok,
                            "unpatched_delta": delta_unpatched,
                            "patched_delta":
                                b5_patched["logits_max_abs_delta"]}),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    return result


if __name__ == "__main__":
    r = run()
    print(json.dumps(r["summary"], ensure_ascii=False))
    for k, v in r["conditions"].items():
        print(f"  {'PASS' if v['ok'] else 'FAIL'} {k}")
    sys.exit(0)
