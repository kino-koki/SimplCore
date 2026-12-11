#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""R60 独立验证器**子进程**：stdin witness → stdout 独立重算结论。

不加载 ``r59_compat_loader`` / ``r60_closed_loop_probe`` /
``validate_r60`` / R46–R59 任何被验证对象；从原始 witness 独立：
* 自己实现 namespace 旁路 + 57 别名注册；
* 自己构造合成 state_dict / 确定性 codec / 3 组域 loader；
* 自己读 patch 文件、应用到**自己的临时副本**、`py_compile`、
  以补丁后源码重载 ``simplcore.unity.model``；
* 自己复现 B5 原仓库/补丁对照，独立重算 E1–E7 判据。

★ ``torch_imported=true`` 是**正向断言**（被验证对象是 torch 闭环），
与 R56/R59 同口径，与 R55/R57/R58 的 `false` 如实并列、不统一。

    python3 scripts/r60_verifier_entry.py < witness.json
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "simplcore.r60.witness"
VERSION = 1
_KEYS = {"format", "version", "spec", "expected_conditions",
         "expected_b5", "expected_patch", "expected_fixed", "checksum"}
_FORBIDDEN = (
    "confidence", "score", "weight", "selector", "g8_cleared",
    "d1_repaired", "device_binary_verified", "device_verified",
    "ptx_hsaco_present", "l3b_achieved", "strict_rsi_achieved",
    "rsi_achieved", "rsi_reachable_in_c", "contract_released",
    "open_world_selfevolution_achieved", "selfevolution_achieved",
    "self_evolution_achieved", "real_task_gain", "real_experience_used",
    "real_1b_weights_migrated", "migration_completed_real_1b",
    "unpatched_closed_loop_verified", "base_update_law_changed",
    "base_modified", "patches_applied_to_repo", "attention_keys_migrated",
    "handoff_means_device_verified", "cpu_so_is_device",
    "verifier_is_improver", "bitwise_override", "passed",
)
FIXED = {
    "strict_rsi": "NOT_ACHIEVED",
    "contract_released": False,
    "real_open_world_selfevolution": False,
    "real_task_gain": False,
    "device_binary_verified": False,
    "ptx_hsaco_present": False,
    "g8_cleared": False,
    "l3b_status": "BLOCKED",
}


def _sha(o: Any) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def _install_aliases() -> Dict[str, Any]:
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


def _texts(tag, V, n=5):
    return ["".join(chr(33 + ((tag * 17 + i * 29 + j * 7) % (V - 33)))
                    for j in range(88)) + chr(33 + (i * 13) % 90)
            for i in range(n)]


def _loaders(spec):
    Exp = importlib.import_module(
        "simplcore.unity.experience").ExperienceLoader
    out = {}
    for tag, name in ((1, "A"), (2, "B"), (9, "DR")):
        ld = Exp(_Codec(spec["V"]), _texts(tag, spec["V"]),
                 seq_len=spec["seq_len"], batch_size=spec["batch_size"],
                 stride=spec["stride"], repeat=spec["repeat"],
                 max_windows=spec["max_windows"])
        out[name] = list(ld)
    return out


def _fhash(m):
    h = hashlib.sha256()
    for n, t in sorted(list(m.named_parameters())
                       + list(m.named_buffers())):
        h.update(n.encode("utf-8"))
        h.update(t.detach().numpy().tobytes())
    return h.hexdigest()


def _recompute(w: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    sp = w["spec"]
    aliases = _install_aliases()
    hb = importlib.import_module("simplcore.core.model.hf_bridge")
    purity = importlib.import_module("simplcore.core.arch.purity")
    UC = importlib.import_module("simplcore.unity.config").UnityConfig
    UM0 = importlib.import_module("simplcore.unity.model").UnityModel

    st = _state(sp)
    torch.manual_seed(sp["seed"])
    base, rep = hb.init_simplcore_from_hf(st, target_preset=sp["preset"])
    b0 = _fhash(base)

    # ---- 原仓库 B5 三臂 --------------------------------------------------
    u0 = UM0(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                      router_z_loss=0.0, load_balance_loss=0.0))
    u0.eval()
    x = torch.randint(0, base.config.vocab_size, (1, 8))
    with torch.no_grad(): y0 = u0(x)
    c0 = copy.deepcopy(u0.experts[0])
    with torch.no_grad():
        for p in c0.parameters(): p.mul_(sp["strong_factor"])
    u0.publish_expert(c0, name="strong")
    with torch.no_grad(): y1 = u0(x)
    du = float((y0 - y1).abs().max())
    try:
        q = Path(tempfile.mkdtemp(prefix="r60vu_")) / "s.pt"
        u0.save_learned(str(q)); UM0.load_learned(base, str(q))
        load_u = "OK"
    except Exception as e:                                  # noqa: BLE001
        load_u = f"{type(e).__name__}"
    b5u = {"router_num": u0.router.num_experts,
           "proj": list(u0.router.proj.weight.shape),
           "experts": len(u0.experts), "delta": du,
           "bitwise": bool(torch.equal(y0, y1)), "load": load_u,
           "base_unchanged": _fhash(base) == b0}

    # ---- 补丁：独立应用到自己的临时副本并重载 -----------------------------
    diff = (ROOT / "docs/R60_SPAWN_ROUTER_DESYNC.patch").read_text(
        encoding="utf-8")
    tmp = Path(tempfile.mkdtemp(prefix="r60vp_"))
    dst = tmp / "simplcore/unity"; dst.mkdir(parents=True)
    src_text = (ROOT / "simplcore/unity/model.py").read_text(
        encoding="utf-8")
    (dst / "model.py").write_text(src_text, encoding="utf-8")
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
                and pyc.returncode == 0 and applied != src_text
                and "_expand_router_for_new_expert()" in applied
                and (ROOT / "simplcore/unity/model.py").read_text(
                    encoding="utf-8") == src_text)
    specm = importlib.util.spec_from_file_location(
        "simplcore.unity.model", patched)
    m = importlib.util.module_from_spec(specm)
    sys.modules["simplcore.unity.model"] = m
    specm.loader.exec_module(m)
    UM = m.UnityModel
    train = m.train_standalone_expert
    evaluate = m.evaluate_standalone
    Evo = importlib.reload(importlib.import_module(
        "simplcore.unity.evolution")).UnitySelfEvolution

    # ---- 补丁后对照 -------------------------------------------------------
    u1 = UM(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                     router_z_loss=0.0, load_balance_loss=0.0))
    u1.eval()
    with torch.no_grad(): z0 = u1(x)
    wold = u1.router.proj.weight.detach().clone()
    c1 = copy.deepcopy(u1.experts[0])
    with torch.no_grad():
        for p in c1.parameters(): p.mul_(sp["strong_factor"])
    u1.publish_expert(c1, name="strong")
    with torch.no_grad(): z1 = u1(x)
    snap = tmp / "p.pt"; u1.save_learned(str(snap))
    rec1 = UM.load_learned(base, str(snap))
    b5p = {"router_num": u1.router.num_experts,
           "proj": list(u1.router.proj.weight.shape),
           "delta": float((z0 - z1).abs().max()),
           "old_row_preserved": bool(torch.equal(
               wold[0], u1.router.proj.weight[0])),
           "load_ok": True, "loaded_experts": len(rec1.experts),
           "base_unchanged": _fhash(base) == b0}

    # ---- E1–E7 独立重算（同步 _train_one，绕过队列，判据语义一致）--------
    unity = UM(base, UC(num_experts=sp["num_experts"], top_k=sp["top_k"],
                        router_z_loss=0.0, load_balance_loss=0.0))
    unity.eval()
    with torch.no_grad(): cl0 = unity(x)
    L = _loaders(sp); A, B = L["A"], L["B"]

    def sig(bs):
        h = hashlib.sha256()
        for bx, by in bs:
            h.update(bx.numpy().tobytes()); h.update(by.numpy().tobytes())
        return h.hexdigest()
    sigs = {k: sig(v) for k, v in L.items()}
    e2 = (all(len(v) == sp["max_windows"] for v in L.values())
          and list(A[0][0].shape) == [1, sp["seq_len"]]
          and len(set(sigs.values())) == 3)

    r = unity.cfg.resolve(unity.dim)
    cand = type(unity.experts[0])(unity.dim, r.expert_hidden,
                                  r.expert_layers, r.expert_dropout,
                                  name="probe")
    hb0 = _fhash(cand)
    opt = torch.optim.AdamW(cand.parameters(), lr=sp["lr"])
    train(unity.base, unity.head, cand, iter(A), opt,
          steps=sp["steps_accept"])
    e3 = hb0 != _fhash(cand)

    base_ce = evaluate(unity.base, unity.head, None, A)
    good_ce = evaluate(unity.base, unity.head, cand, A)
    poll = type(unity.experts[0])(unity.dim, r.expert_hidden,
                                  r.expert_layers, r.expert_dropout,
                                  name="polluted")
    poll.load_state_dict(cand.state_dict())
    with torch.no_grad():
        for p in poll.parameters(): p.mul_(sp["pollution_factor"])
    poll_ce = evaluate(unity.base, unity.head, poll, A)
    e6 = (poll_ce > base_ce + sp["gate_tol"]) and (good_ce < base_ce)

    # 同步重放接受/拒绝臂（与 _train_one 完全同一逻辑）
    ev_accept = Evo(unity, steps_per_domain=sp["steps_accept"],
                    lr=sp["lr"], num_workers=1)
    ok_a = ev_accept._train_one({"name": "domain_a", "loader": iter(A),
                                 "eval_loader": A,
                                 "max_regression": sp["gate_tol"]})[0]
    ok_b = ev_accept._train_one({"name": "domain_b", "loader": iter(B),
                                 "eval_loader": B,
                                 "max_regression": sp["gate_tol"]})[0]
    ok_gate = ev_accept._train_one({"name": "domain_gate",
                                    "loader": iter(A), "eval_loader": A,
                                    "max_regression":
                                        sp["gate_forced_reject"]})[0]
    ev_short = Evo(unity, steps_per_domain=sp["steps_reject"],
                   lr=sp["lr"], num_workers=1)
    ok_short = ev_short._train_one({"name": "domain_short",
                                    "loader": iter(A), "eval_loader": A,
                                    "max_regression": sp["gate_tol"]})[0]
    # _train_one 接受时会 publish；手动补一次以对齐探针的 3 专家状态
    with torch.no_grad(): cl1 = unity(x)
    e4 = (ok_a and ok_b and len(unity.experts) == 3
          and float((cl0 - cl1).abs().max()) > 0.0)
    e5 = (not ok_gate and not ok_short and len(unity.experts) == 3)
    try:
        out = tmp / "cl.pt"
        unity.save_learned(str(out))
        rec = UM.load_learned(base, str(out))
        e7 = len(rec.experts) == 3 and rec.router.proj.weight.shape[0] == 3
    except Exception:                                       # noqa: BLE001
        e7 = False
    pur = {}
    for fn in ("assert_attention_free", "assert_architecture_pure"):
        try:
            getattr(purity, fn)(base); pur[fn] = True
        except Exception as e:                              # noqa: BLE001
            pur[fn] = type(e).__name__
    e1 = (_fhash(base) == b0 and all(v is True for v in pur.values())
          and len(rep.moved) == 12)
    conds = {"E1_base_bitwise_frozen": e1,
             "E2_synthetic_experience_batches": e2,
             "E3_real_gradient_training": e3,
             "E4_accept_publish_behavior_change": e4,
             "E5_gate_rejects_without_pollution": e5,
             "E6_gate_numerical_discrimination": e6,
             "E7_cross_session_persistence": e7}
    return {"aliases": aliases, "b5_unpatched": b5u,
            "patch_ok": bool(patch_ok), "b5_patched": b5p,
            "conditions": conds, "n_ok": sum(conds.values()),
            "torch_imported": "torch" in sys.modules,
            "synchronous_replay": True,
            "note": "E4/E5 用 _train_one 同步重放（与后台 worker 同一门逻辑）"}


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
    chk("spec_shape", isinstance(sp, dict) and all(
        k in sp for k in ("seed", "V", "D", "L", "H", "preset",
                          "num_experts", "top_k", "seq_len", "max_windows",
                          "lr", "steps_accept", "steps_reject",
                          "effective_steps", "gate_tol",
                          "gate_forced_reject", "pollution_factor",
                          "strong_factor")), "spec 字段不全")
    chk("effective_steps_fixed", isinstance(sp, dict)
        and sp.get("effective_steps") == 12,
        "有效训练步数固定为 12，不得随 witness 改写")
    chk("gate_tol_fixed", isinstance(sp, dict)
        and sp.get("gate_tol") == 0.02,
        "门容差由验证器固定为 0.02")
    ec = w.get("expected_conditions")
    chk("expected_conditions_shape", isinstance(ec, dict)
        and len(ec) == 7 and all(v is True for v in ec.values()),
        "7 条合取期望须全 True")
    eb = w.get("expected_b5")
    chk("expected_b5_shape", isinstance(eb, dict)
        and eb.get("unpatched_delta") == 0.0
        and eb.get("unpatched_router_num") == 1
        and eb.get("patched_router_num") == 2
        and eb.get("unpatched_load_failed") is True
        and eb.get("patched_load_ok") is True, "B5 三臂预期")
    ep = w.get("expected_patch")
    chk("expected_patch_shape", isinstance(ep, dict)
        and ep.get("local_verified") is True
        and ep.get("repo_source_unchanged") is True
        and ep.get("not_applied_to_repo") is True, "补丁边界预期")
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
        chk("b5_unpatched_noop",
            rc["b5_unpatched"]["delta"] == 0.0
            and rc["b5_unpatched"]["bitwise"] is True
            and rc["b5_unpatched"]["router_num"] == 1
            and rc["b5_unpatched"]["proj"][0] == 1
            and "RuntimeError" in rc["b5_unpatched"]["load"],
            "原仓库 B5 三臂不符")
        chk("patch_local_verified", rc["patch_ok"] is True,
            "补丁 dry-run/apply/py_compile/不写回 不符")
        chk("b5_patched_effective",
            rc["b5_patched"]["delta"] > 0.0
            and rc["b5_patched"]["router_num"] == 2
            and rc["b5_patched"]["proj"][0] == 2
            and rc["b5_patched"]["old_row_preserved"] is True
            and rc["b5_patched"]["load_ok"] is True,
            "补丁后 B5 修复证据不符")
        chk("conditions_7_of_7", rc["n_ok"] == 7
            and rc["conditions"] == w["expected_conditions"],
            f"E1–E7 独立重算不符 {rc['conditions']}")
        chk("torch_required_and_imported",
            rc["torch_imported"] is True,
            "R60 验证器必须 torch_imported=true（正向断言）")
        chk("base_bitwise_frozen_all_arms",
            rc["b5_unpatched"]["base_unchanged"] is True
            and rc["b5_patched"]["base_unchanged"] is True,
            "主干逐位不变")
    chk("fixed_hard_rules", w.get("expected_fixed") == FIXED
        and w["expected_fixed"]["strict_rsi"] == "NOT_ACHIEVED"
        and all(w["expected_fixed"][k] is False for k in (
            "contract_released", "real_open_world_selfevolution",
            "real_task_gain", "device_binary_verified",
            "ptx_hsaco_present", "g8_cleared")),
        "固定硬规则被篡改（S32/S33/S34）")
    accepted = all(checks.values())
    return {"verdict": "ACCEPT" if accepted else "REJECT",
            "reasons": reasons, "checks": checks,
            "recomputed": rc,
            "isolated_process": True,
            "fingerprint": _sha({"checksum": w.get("checksum"),
                                 "reasons": reasons})}


def _main() -> int:
    # _train_one / 训练路径会 print 进度；全部吞进缓冲，stdout 只留 JSON
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        v = verify(json.loads(sys.stdin.read()))
    banned = ("r59_compat_loader", "r60_closed_loop_probe",
              "validate_r60", "validate_r59", "r58_l3b_handoff",
              "r57_l3_readiness_probe", "rsi_like_improver",
              "independent_verifier")
    v["probe_module_loaded"] = any(
        b in k for k in sys.modules for b in banned)
    v["torch_imported"] = "torch" in sys.modules
    v["torch_required_for_this_verifier"] = True
    print(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
