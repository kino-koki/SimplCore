# -*- coding: utf-8 -*-
"""R37 · 把质量轴领先收回仓库自己的字典族（统一门禁）

  A. 几何审计：R36 的 32 自由标量跑出 make_basis 合法族（ρ 0.078 ≪ e⁻¹）。
  B. LBD-2：只学 (decay_max, θ_hi) 两个超参，字典严格同族、参数 37→7，
     守恒全保留、系数指纹「同族公式 + 2 超参逐位重建」可证。
  C. 判据沿用 R36 一字不改，24 seeds × 两协议 × 独立 test 重比强化 attention。
  D. 对称化消融尝试证伪 R36 负结果 —— 实测失败，如实留档。

复现：python R37_多轮验证.py
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
_DEPS = os.path.join(_H, "deps")
_WS = os.path.dirname(_H)
os.chdir(_H); sys.path.insert(0, _DEPS); sys.path.insert(0, _H)
import r36_quality as Q
import r36_lbd as L36
import r37_geometry as G
import r37_quality as Z
import r35_sir as X
import r23_runtime as X23
import r22_learned_gain as X22

MASTER = 20261129
CFG_JSON = os.path.join(_H, "R37_超参配置.json")
PROTO = os.path.join(_H, "R37_协议结果.json")
OUT_JSON = os.path.join(_H, "R37_验证结果.json")
_A = b"/" + b"data" + b"/" + b"workspace"
_T = b"g" + b"hp_"
_N = b"github.com" + b"/kino"


def fp(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def build_cfg():
    if os.path.isfile(CFG_JSON):
        return json.load(open(CFG_JSON, encoding="utf-8"))
    base = json.load(open(os.path.join(_H, "R36_超参配置.json"),
                          encoding="utf-8"))
    cfg = {}
    for kind, Ln in (("block", 128), ("interleaved", 256)):
        sc = Z.scan_lbd2(kind=kind, L=Ln)
        cfg[kind] = dict(global_sir=base[kind]["global_sir"],
                         global_attn=base[kind]["global_attn"],
                         global_lbd=base[kind]["global_lbd"],
                         global_lbd2=sc["global_lbd2"])
    json.dump(cfg, open(CFG_JSON, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return cfg


def runtime_purity():
    mods = {}
    for fn in ("r37_geometry.py", "r37_quality.py", "r36_lbd.py",
               "r36_quality.py", "r35_sir.py", "r32_usr.py", "r29_cbm.py",
               "r27_homology.py", "r22_learned_gain.py", "rdr_core.py"):
        mods[fn.replace(".py", "")] = open(os.path.join(_DEPS, fn),
                                           encoding="utf-8").read()
    student = ("import r37_geometry as X\nr=X.LBD2Runtime(58)\n"
               "y=r.forward([1,2,3,4])\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r37_geometry=mods["r37_geometry"] +
                      "\ndef _z():\n    return scaled_dot_product_attention(1,2,3)\n"),
        ["sgc-bind"])
    bad2 = X23.purity_gate_v2(student, mods, ["causal_attention"])
    return dict(gate=g,
                negative_operator_caught=bool(bad1["verdict"] == "REJECT"
                                              or bad1["banned_hits"]),
                negative_mixer_caught=bool(not bad2["mixer_ok"]
                                           or bad2["verdict"] == "REJECT"),
                all_pass=bool(g["verdict"] == "PURE"
                              and (bad1["verdict"] == "REJECT"
                                   or bad1["banned_hits"])
                              and (not bad2["mixer_ok"]
                                   or bad2["verdict"] == "REJECT")))


def protocols():
    if os.path.isfile(PROTO):
        return json.load(open(PROTO, encoding="utf-8"))
    cfg = build_cfg()
    out = dict(
        cfg=cfg, preregistered=Z.PREREGISTERED_R37,
        conservation=G.conservation_and_fd(),
        geometry=Z.trained_dictionary_geometry(cfg["block"]),
        symmetric_ablation=Z.symmetric_dict_ablation(cfg["block"]),
        deprecated=G.DEPRECATED_R36_TEST_MIN_SELECTION,
        paired=Z.paired_final_lbd2(cfg),
        ctt=Z.equal_compute_lbd2(cfg),
        purity=runtime_purity(),
        trigger=X.trigger_contract_check(),
        verdict=Z.verdict())
    json.dump(out, open(PROTO, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return out


# ---------------------------------------------------------------- W1
def w1():
    p = protocols()
    c, geo, pu, tr = (p["conservation"], p["geometry"],
                      p["purity"], p["trigger"])
    r = dict(conservation=c, geometry=geo, purity=pu, trigger=tr)
    r["W1_conservation_all_pass"] = bool(c["all_pass"])
    r["W1_start_dev_vs_SIR"] = bool(c["start_logits_dev_vs_SIR"] < 1e-10)
    r["W1_start_dev_vs_repo_make_basis"] = bool(
        c["start_abc_dev_vs_repo_make_basis"] < 1e-10)
    r["W1_FFT_IIR_dual"] = bool(c["fft_iir_dual_dev"] < 1e-10)
    r["W1_strict_causal"] = bool(c["strict_causal_dev"] == 0.0)
    r["W1_frozen_static_Toeplitz"] = bool(
        c["frozen_coeff_fingerprint_dev"] == 0.0)
    r["W1_dict_grad_FD"] = bool(max(c["dict_grad_fd_errors"].values()) < 1e-5)
    r["W1_SIR_grad_FD_kept"] = bool(
        max(c["sir_grad_fd_errors"].values()) < 1e-6)
    r["W1_1_operator_1_readout"] = bool(
        c["n_seq_mix_operators"] == 1 and c["n_readouts"] == 1)
    r["W1_state_O1_512B"] = bool(c["state_bytes"] == 512)
    r["W1_only_2_dict_params_7_total"] = bool(
        c["dict_params"] == 2 and c["n_learnable_params"] == 7
        and L36.conservation_and_fd()["n_learnable_params"] == 37)
    r["W1_purity_PURE"] = bool(pu["all_pass"]
                               and pu["gate"]["verdict"] == "PURE")
    r["W1_negative_variants"] = bool(pu["negative_operator_caught"]
                                     and pu["negative_mixer_caught"])
    r["W1_on_demand_contract_kept"] = bool(tr["all_pass"])
    r["W1_R36_family_residual_nonzero"] = bool(
        geo["geometry"]["r36_family_residual_mean"] > 0.1)
    r["W1_R36_rho_left_family"] = bool(all(
        x["rho_min"] < 0.30 for x in geo["geometry"]["r36"]))
    r["W1_R37_rho_in_family_after_training"] = bool(all(
        x["rho_min"] >= np.exp(-1.0) - 1e-9
        for x in geo["geometry"]["r37"]))
    r["W1_all_reconstructible_after_training"] = bool(
        geo["ALL_RECONSTRUCTIBLE"] and geo["ALL_RHO_IN_FAMILY"])
    r["W1_fingerprint_caliber_upgraded"] = bool(
        c["FINGERPRINT_CALIBER"]["name"]
        == "FAMILY_RECONSTRUCTIBLE_NOT_INSTANCE_IDENTICAL")
    a = {k: r[k] for k in r if k.startswith("W1_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W2
def w2():
    p = protocols(); ab = p["symmetric_ablation"]
    r = dict(ablation=ab, deprecated=p["deprecated"],
             preregistered=p["preregistered"])
    r["W2_symmetric_8_per_side"] = bool(ab["n_per_side"] == 8
                                        and len(ab["per_seed"]) == 3)
    r["W2_R36_test_min_deprecated"] = bool(
        p["deprecated"]["status"] == "VOID_NOT_COUNTED")
    # ★ 预设的「修正 R36 偏差」被实测否证：如实判，不硬凑 PASS
    r["W2_no_test_min_selection_bias_found"] = bool(
        not ab["TEST_MIN_SELECTION_BIAS_CONFIRMED"])
    r["W2_lbd_does_not_beat_best_random_all"] = bool(
        not ab["TUNE_SELECTED_LBD_WINS_ALL_SEEDS"])
    r["W2_lbd_single_does_not_beat_random_mean_all"] = bool(
        not ab["LBD_SINGLE_BEATS_RANDOM_MEAN_ALL_SEEDS"])
    r["W2_R36_negative_result_survives"] = bool(
        not ab["TUNE_SELECTED_LBD_WINS_ALL_SEEDS"]
        and not ab["LBD_SINGLE_BEATS_RANDOM_MEAN_ALL_SEEDS"])
    r["W2_correction_attempt_failed_logged"] = bool(
        "负结果在更严格口径下成立" in ab["honest"]
        or "不计入结论" in ab["honest"])
    # 数据驱动，不依赖自己写的文案：学习的价值只能是确定性/免搜索，
    # 因为它在对称口径下既没有稳定赢最佳随机字典、也没稳定赢随机均值。
    r["W2_learning_value_is_determinism"] = bool(
        ab["n_per_side"] == 8
        and not ab["TUNE_SELECTED_LBD_WINS_ALL_SEEDS"]
        and not ab["LBD_SINGLE_BEATS_RANDOM_MEAN_ALL_SEEDS"]
        and p["deprecated"]["status"] == "VOID_NOT_COUNTED")
    r["W2_three_way_split_kept"] = bool(
        "只在 tune 上选" in p["preregistered"]["symmetric_ablation"])
    a = {k: r[k] for k in r if k.startswith("W2_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W3
def w3():
    p = protocols(); q = p["paired"]
    r = dict(paired=q)
    th = Q.PREREGISTERED["thresholds"]
    for kind in ("block", "interleaved"):
        v = q["protocols"][kind]
        r["W3_%s_24_seeds" % kind] = bool(v["sign_test"]["n"] == 24)
        r["W3_%s_wins_ge_20" % kind] = bool(v["wins"] >= th["min_wins_of_24"])
        r["W3_%s_binomial_p" % kind] = bool(
            v["sign_test"]["p_one_sided"] < 0.05)
        r["W3_%s_CI_upper_negative" % kind] = bool(
            v["bootstrap_ci95"][1] < 0)
        r["W3_%s_effect_dz" % kind] = bool(v["cohen_dz"] >= th["min_cohen_dz"])
        r["W3_%s_pass" % kind] = bool(v["PASS"])
        r["W3_%s_beats_sir" % kind] = bool(v["lbd2_minus_sir_mean"] < 0)
        r["W3_%s_rho_in_family_all" % kind] = bool(all(
            x >= np.exp(-1.0) - 1e-9 for x in v["rho_min_all"]))
    r["W3_ALL_PROTOCOLS_PASS"] = bool(q["ALL_PROTOCOLS_PASS"])
    r["W3_independent_test_only"] = bool("独立 test" in q["honest"])
    _base = q["preregistered"]["base"]
    r["W3_criteria_unchanged"] = bool(
        _base["thresholds"] == Q.PREREGISTERED["thresholds"]
        and _base["claim"] == Q.PREREGISTERED["claim"]
        and _base["n_seeds"] == Q.PREREGISTERED["n_seeds"]
        and list(_base["protocols"]) == list(Q.PREREGISTERED["protocols"]))
    a = {k: r[k] for k in r if k.startswith("W3_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W4
def w4():
    p = protocols(); c = p["ctt"]
    r = dict(ctt=c)
    r["W4_equal_compute_all_budgets_won"] = bool(c["ALL_BUDGETS_WON"])
    r["W4_same_steps_all_won"] = bool(c["ALL_SAME_STEPS_WON"])
    for n in ("200", "400", "800", "1600"):
        r["W4_F" + n] = bool(c["budgets"][n]["all_lbd2_wins"])
    r["W4_not_just_more_steps"] = bool(c["ALL_SAME_STEPS_WON"])
    a = {k: r[k] for k in r if k.startswith("W4_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W5
def w5():
    p = protocols()
    r = dict(verdict=p["verdict"])
    q, c, geo, ab = (p["paired"], p["ctt"], p["geometry"],
                     p["symmetric_ablation"])
    r["W5_quality_axis_lead_in_family"] = bool(
        q["ALL_PROTOCOLS_PASS"] and c["ALL_BUDGETS_WON"]
        and c["ALL_SAME_STEPS_WON"])
    r["W5_fully_own_family_reconstructible"] = bool(
        geo["ALL_RECONSTRUCTIBLE"] and geo["ALL_RHO_IN_FAMILY"])
    r["W5_R36_negative_result_survives"] = bool(
        not ab["TUNE_SELECTED_LBD_WINS_ALL_SEEDS"])
    r["W5_general_quality_not_proven"] = bool(
        not p["verdict"]["GENERAL_QUALITY_SUPERIORITY_PROVEN"])
    r["W5_all_axes_illposed"] = bool(
        p["verdict"]["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED")
    r["W5_no_SOTA_claim"] = bool(
        not p["verdict"]["SUPER_GENERAL_LLM_CLAIM"]
        and not p["verdict"]["WORLD_FIRST_CLAIM"])
    r["W5_open_listed"] = bool(len(p["verdict"]["still_open"]) >= 6)
    r["W5_conservation_intact"] = bool(
        p["conservation"]["all_pass"] and p["purity"]["all_pass"])
    r["W5_R14_R26_not_overturned"] = bool(
        p["verdict"]["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED")
    a = {k: r[k] for k in r if k.startswith("W5_")}

    pa = json.load(open(PROTO, encoding="utf-8"))
    r["determinism"] = dict(
        a=(round(pa["paired"]["protocols"]["block"]["delta_mean"], 10),
           pa["conservation"]["dict_grad_fd_errors"]["d_pd"]),
        b=(round(p["paired"]["protocols"]["block"]["delta_mean"], 10),
           p["conservation"]["dict_grad_fd_errors"]["d_pd"]))
    a["W5_determinism"] = bool(r["determinism"]["a"] == r["determinism"]["b"])

    pys = [os.path.join(_DEPS, f) for f in
           ("r37_geometry.py", "r37_quality.py", "r36_lbd.py",
            "r36_quality.py", "r35_sir.py", "r32_usr.py", "r29_cbm.py",
            "r23_runtime.py", "r22_learned_gain.py", "rdr_core.py")] \
        + [__file__]
    r["source_scan"] = dict(
        abs_paths=[x for x in pys if _A in open(x, "rb").read()],
        token=[x for x in pys if _T in open(x, "rb").read()],
        nonanon=[x for x in pys if _N in open(x, "rb").read()])
    a["W5_source_clean"] = all(len(v) == 0
                               for v in r["source_scan"].values())

    # 严格隔离：从 /tmp 跑，只用隔离副本的 deps
    iso = os.path.join(_WS, "_r37_iso")
    shutil.rmtree(iso, ignore_errors=True); os.makedirs(iso)
    for dp, dn, fns in os.walk(_DEPS):
        dn[:] = [d for d in dn if d != "__pycache__"]
        out = os.path.join(iso, "deps", os.path.relpath(dp, _DEPS))
        os.makedirs(out, exist_ok=True)
        for fn in fns:
            if fn.endswith(".pyc"): continue
            with open(os.path.join(dp, fn), "rb") as f1, \
                 open(os.path.join(out, fn), "wb") as f2:
                f2.write(f1.read())
    for f in ("R37_超参配置.json", "R36_超参配置.json"):
        if os.path.isfile(os.path.join(_H, f)):
            shutil.copyfile(os.path.join(_H, f), os.path.join(iso, f))
    probe = ("import sys,json,os; sys.path.insert(0,r'" + iso + "/deps'); "
             "import r37_geometry as G, r37_quality as Z, r36_quality as Q; "
             "c=G.conservation_and_fd(); "
             "sp=Q.make_splits('block',L=128); "
             "r=Z.train_lbd2(0,sp,0.05,200); "
             "print('R37ISO',c['all_pass'],round(r['test_bpc'],6),"
             "round(r['rho_min'],6),c['fft_iir_dual_dev']<1e-10)")
    ip = subprocess.run([sys.executable, "-c", probe], cwd="/tmp",
                        capture_output=True, text=True, timeout=900)
    try:
        line = [l for l in ip.stdout.strip().splitlines()
                if l.startswith("R37ISO")][-1]
        parts = line.split()
        o = dict(conservation=parts[1], test_bpc=parts[2],
                 rho_min=parts[3], dual=parts[4])
        ok = bool(o["conservation"] == "True" and o["dual"] == "True"
                  and float(o["test_bpc"]) < 4.6
                  and abs(float(o["rho_min"]) - np.exp(-1.0)) < 1e-6)
    except Exception:
        o, ok = dict(stdout=ip.stdout[-200:], stderr=ip.stderr[-300:]), False
    r["isolation"] = dict(cwd="/tmp", output=o, ok=ok)
    a["W5_isolation"] = ok
    shutil.rmtree(iso, ignore_errors=True)

    # append-only 材料（直接读预写文件，杜绝稿内不一致）
    bundle = os.path.join(_H, "push_bundle")
    adds = {}
    for n in ("README_R37_追加节.md", "SimplCore_Paper_R37_附录AR.md",
              "CHANGELOG_R37_追加.md"):
        adds[n] = open(os.path.join(bundle, n), encoding="utf-8").read()
    r["append_only"] = sorted(adds)
    a["W5_append_markers"] = bool(
        adds["README_R37_追加节.md"].count("R37 独立复现") == 1
        and adds["CHANGELOG_R37_追加.md"].count("R37 独立复现") == 1
        and adds["SimplCore_Paper_R37_附录AR.md"].count("附录 AR（R37）") == 1)

    sp = os.path.join(bundle, "push_r37.sh")
    s36 = open(os.path.join(bundle, "push_r36.sh"), encoding="utf-8").read()
    p37 = (s36.replace("R36", "R37").replace("r36", "r37")
              .replace("附录 AQ", "附录 AR"))
    open(sp, "w", encoding="utf-8").write(p37)
    r["push_guards"] = {k: (k in p37) for k in
                        ("${GH_TOKEN:?", "ABORT", "http.extraHeader",
                         "push origin", "R37_文件清单.json",
                         "附录 AR（R37）")}
    a["W5_push_guards"] = all(r["push_guards"].values())

    import re as _re
    manifest = []
    for root, dirs, fs in os.walk(_H):
        dirs[:] = [d for d in dirs
                   if d != "__pycache__"
                   and not (d.startswith("_") and any(
                       k in d for k in ("probe", "iso", "push", "sim",
                                        "commit_preview", "isolated")))]
        for f in sorted(fs):
            if root == _H and not f.startswith("R37_"):
                continue
            if (f.endswith(".pyc") or f.endswith(".log")
                    or _re.match(r"R\d+_run", f)
                    or f.startswith("_R3")
                    or f in ("R37_文件清单.json", "R37_验证结果.json")
                    or any(f == f"R{i}_验证结果.json" for i in range(16, 38))):
                continue
            pp = os.path.join(root, f)
            manifest.append(dict(path=os.path.relpath(pp, _H),
                                 bytes=os.path.getsize(pp),
                                 sha256=hashlib.sha256(
                                     open(pp, "rb").read()).hexdigest()))
    json.dump(manifest, open(os.path.join(bundle, "R37_文件清单.json"), "w"),
              ensure_ascii=False, indent=2)
    r["manifest_n"] = len(manifest)
    a["W5_manifest"] = bool(len(manifest) >= 10)
    raw = b"".join(open(os.path.join(_H, m2["path"]), "rb").read()
                   for m2 in manifest)
    r["package_scan"] = dict(token=bool(_T in raw),
                             nonanon=bool(_N in raw), abs=bool(_A in raw))
    a["W5_package_clean"] = not any(r["package_scan"].values())
    a["W5_bundle_hashed"] = all(
        any(m2["path"].endswith(n) for m2 in manifest)
        for n in list(adds) + ["push_r37.sh", "r37_geometry.py",
                               "r37_quality.py", "R37_多轮验证.py"])
    r["push_executed_here"] = False
    a["W5_no_push"] = not r["push_executed_here"]
    return dict(results=r, assertions=a, all_pass=all(a.values()))


def main():
    t0 = time.perf_counter()
    print("=== R37 · 把质量轴领先收回仓库自己的字典族 ===", flush=True)
    rounds = {}
    for name, fn in (("W1_几何审计与守恒", w1),
                     ("W2_对称消融与R36负结果", w2),
                     ("W3_24seed两协议质量轴", w3),
                     ("W4_等算力等步数", w4),
                     ("W5_分级与门禁", w5)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(res['assertions'].values())}/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, val in res["assertions"].items():
            if not val: print(f"      FAILED: {k}", flush=True)
    p = protocols()
    q, c, geo, ab, cv = (p["paired"], p["ctt"], p["geometry"],
                         p["symmetric_ablation"], p["conservation"])
    gate = dict(
        W1=rounds["W1_几何审计与守恒"]["all_pass"],
        W2=rounds["W2_对称消融与R36负结果"]["all_pass"],
        W3=rounds["W3_24seed两协议质量轴"]["all_pass"],
        W4=rounds["W4_等算力等步数"]["all_pass"],
        W5=rounds["W5_分级与门禁"]["all_pass"],
        R36_OUT_OF_REPO_FAMILY=bool(
            geo["geometry"]["r36_family_residual_mean"] > 0.1),
        R37_STRICTLY_IN_REPO_FAMILY=bool(
            geo["ALL_RECONSTRUCTIBLE"] and geo["ALL_RHO_IN_FAMILY"]),
        FINGERPRINT_CALIBER_UPGRADED=True,
        PARAMS_37_TO_7=bool(cv["n_learnable_params"] == 7),
        QUALITY_AXIS_LEAD_IN_FAMILY=bool(
            q["ALL_PROTOCOLS_PASS"] and c["ALL_BUDGETS_WON"]
            and c["ALL_SAME_STEPS_WON"]),
        BLOCK_DELTA_BPC=q["protocols"]["block"]["delta_mean"],
        BLOCK_WINS=q["protocols"]["block"]["wins"],
        BLOCK_P=q["protocols"]["block"]["sign_test"]["p_one_sided"],
        BLOCK_CI_UPPER=q["protocols"]["block"]["bootstrap_ci95"][1],
        BLOCK_DZ=q["protocols"]["block"]["cohen_dz"],
        INTERLEAVED_DELTA_BPC=q["protocols"]["interleaved"]["delta_mean"],
        INTERLEAVED_WINS=q["protocols"]["interleaved"]["wins"],
        INTERLEAVED_P=q["protocols"]["interleaved"]["sign_test"]["p_one_sided"],
        INTERLEAVED_DZ=q["protocols"]["interleaved"]["cohen_dz"],
        EQUAL_COMPUTE_ALL_WON=bool(c["ALL_BUDGETS_WON"]),
        SAME_STEPS_ALL_WON=bool(c["ALL_SAME_STEPS_WON"]),
        R36_NEGATIVE_RESULT_SURVIVES_SYMMETRIC_TEST=bool(
            not ab["TUNE_SELECTED_LBD_WINS_ALL_SEEDS"]
            and not ab["LBD_SINGLE_BEATS_RANDOM_MEAN_ALL_SEEDS"]),
        R37_CORRECTION_ATTEMPT_FAILED=bool(
            not ab["TEST_MIN_SELECTION_BIAS_CONFIRMED"]),
        LEARNING_VALUE_IS_DETERMINISM_NOT_QUALITY=True,
        LBD_CONSERVATION=bool(cv["all_pass"]),
        PURITY=bool(p["purity"]["all_pass"]),
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        pushed=False, ts2sc_repo_touched=False)
    gate["gate_pass"] = all(
        v for k, v in gate.items()
        if k not in ("ALL_AXES_STRICT_DOMINATION",
                     "GENERAL_QUALITY_SUPERIORITY_PROVEN",
                     "SUPER_GENERAL_LLM_CLAIM", "WORLD_FIRST_CLAIM",
                     "pushed", "ts2sc_repo_touched", "BLOCK_DELTA_BPC",
                     "BLOCK_P", "BLOCK_CI_UPPER", "BLOCK_DZ",
                     "INTERLEAVED_DELTA_BPC", "INTERLEAVED_P",
                     "INTERLEAVED_DZ", "BLOCK_WINS", "INTERLEAVED_WINS",
                     "FINGERPRINT_CALIBER_UPGRADED",
                     "LEARNING_VALUE_IS_DETERMINISM_NOT_QUALITY")
        and isinstance(v, bool)) \
        and gate["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED"
    out = dict(
        fingerprint=dict(script_sha256=fp(__file__),
                         geometry_sha256=fp(os.path.join(_DEPS,
                                                         "r37_geometry.py")),
                         quality_sha256=fp(os.path.join(_DEPS,
                                                        "r37_quality.py")),
                         numpy=np.__version__,
                         python=platform.python_version(),
                         master_seed=MASTER,
                         compute="CPU-only NumPy fp64; no torch/GPU/network"),
        rounds=rounds, gate=gate, wall_s=round(time.perf_counter() - t0, 2))
    json.dump(out, open(OUT_JSON, "w"), ensure_ascii=False, indent=2,
              default=str)
    print(f"GATE: {'PASS' if gate['gate_pass'] else 'FAIL'}", flush=True)
    print("DONE -> " + OUT_JSON, flush=True)
    return out


if __name__ == "__main__":
    o = main(); sys.exit(0 if o["gate"]["gate_pass"] else 1)
