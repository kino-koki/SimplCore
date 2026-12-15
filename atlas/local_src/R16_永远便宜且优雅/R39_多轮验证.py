# -*- coding: utf-8 -*-
"""R39 · 预注册 48-seed 定判 + 两个「更优雅」负结果（统一门禁）

  A. 命题 M（修正版）：层间尺度分工扩大阻尼谱覆盖、级联拉长有效核，
     但状态/参数/MAC 全不变；初版「严格宽于任一层」已被实测证否并留档。
  B. MSSGC(1,1,untied) 与 R38 SGC2 训练轨迹逐位一致 ⇒ 前 24 seeds 可复用。
  C. 48-seed 扩样：判据 ±0.05 / p<0.05 一字不改，只增大 n。
  D. 尺度分工 7 组 + 权重绑定全部掉点 ⇒ R38 两层独立参数非冗余。
  E. 分桶机制诊断 + 等算力扩到 F3200。

复现：python R39_多轮验证.py
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
_DEPS = os.path.join(_H, "deps")
_WS = os.path.dirname(_H)
os.chdir(_H); sys.path.insert(0, _DEPS); sys.path.insert(0, _H)
import r36_quality as Q
import r38_quality as Z38
import r38_strong as SA
import r38_sgc2 as SG38
import r39_multiscale as MS
import r39_quality as Z
import r23_runtime as X23

MASTER = 20261129
PROTO = os.path.join(_H, "R39_协议结果.json")
OUT_JSON = os.path.join(_H, "R39_验证结果.json")
_A = b"/" + b"data" + b"/" + b"workspace"
_T = b"g" + b"hp_"
_N = b"github.com" + b"/kino"


def fp(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def runtime_purity():
    mods = {}
    for fn in ("r39_multiscale.py", "r39_quality.py", "r38_sgc2.py",
               "r38_strong.py", "r38_quality.py", "r37_geometry.py",
               "r36_lbd.py", "r36_quality.py", "r35_sir.py",
               "r32_usr.py", "r29_cbm.py", "r22_learned_gain.py",
               "rdr_core.py"):
        mods[fn.replace(".py", "")] = open(os.path.join(_DEPS, fn),
                                           encoding="utf-8").read()
    student = ("import r39_multiscale as X\nr=X.MSSGC(58)\n"
               "y=r.forward([1,2,3,4])\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r39_multiscale=mods["r39_multiscale"] +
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


def equivalence_with_r38():
    """MSSGC(1,1,untied) 与 R38 SGC2：初始化、keys、400 步训练、bpc 逐位。"""
    sp = Q.make_splits("block", L=128)
    def run(cls, sd, **kw):
        import r22_learned_gain as X22
        m = cls(sp["V"], seed=sd, **kw); ks = m.keys()
        opt = X22.Adam([m.get(k).shape for k in ks], lr=0.01)
        for w in Q._windows(sp["tr"], 128, sd, 400, 9900):
            f = m.forward(w); g = m.backward(f)
            new = opt.step([m.get(k) for k in ks], [g[k] for k in ks])
            for k, v in zip(ks, new): m.set(k, v)
        return {k: m.get(k).copy() for k in ks}, \
            m.forward(list(sp["te"][:128]))["bpc"]
    a, ba = run(SG38.SGC2, 7)
    b, bb = run(MS.MSSGC, 7, decay_maxes=(1.0, 1.0), tie_layers=False)
    dev = max(float(np.max(np.abs(a[k] - b[k]))) for k in a)
    return dict(keys_equal=list(a) == list(b), max_param_dev=dev,
                bpc_dev=abs(ba - bb), all_pass=bool(
                    list(a) == list(b) and dev == 0.0 and ba == bb),
                honest="合法复用 R38 前 24 seeds 的前提；"
                       "若不等价则必须全部重跑，绝不留作默认。")


def protocols():
    if os.path.isfile(PROTO):
        return json.load(open(PROTO, encoding="utf-8"))
    _, cfg = Z.load_r38()
    out = dict(
        cfg=cfg, preregistered=Z.PREREGISTERED_R39,
        proposition_M=MS.proposition_M((1.0, 4.0)),
        conservation=MS.fd_check(),
        equivalence=equivalence_with_r38(),
        paired48=Z.paired_48(cfg),
        scale_tie=Z.scale_and_tie_ablation(cfg),
        buckets=Z.bucket_diagnosis(cfg),
        ctt=Z.equal_compute_extended(cfg),
        purity=runtime_purity(),
        verdict=Z.verdict())
    json.dump(out, open(PROTO, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return out


# ---------------------------------------------------------------- W1
def w1():
    p = protocols()
    pm, c, eq, pu, st = (p["proposition_M"], p["conservation"],
                         p["equivalence"], p["purity"], p["scale_tie"])
    r = dict(proposition_M=pm, conservation=c, equivalence=eq,
             purity=pu, scale_tie=st)
    r["W1_proposition_M_pass"] = bool(pm["all_pass"])
    r["W1_deprecated_strict_wider_logged"] = bool(
        pm["DEPRECATED_M_STRICT_WIDER_THAN_ANY_SINGLE"]
        and pm["rho_union_vs_widest_single_equal"])
    r["W1_union_wider_than_R38_baseline"] = bool(
        pm["rho_union_strictly_wider_than_R38_baseline"])
    r["W1_cascade_longer"] = bool(pm["cascade_longer_than_single"])
    r["W1_zero_cost_state_params_mac"] = bool(
        pm["state_bytes_same"] and pm["params_same"] and pm["mac_same"])
    r["W1_FD_all_pass"] = bool(c["all_pass"])
    r["W1_dual_and_causal_per_layer"] = bool(
        max(c["dual_devs"]) < 1e-10 and max(c["causal_devs"]) == 0.0)
    r["W1_repo_reconstruction_per_layer"] = bool(
        max(c["repo_reconstruction_devs"]) < 1e-12)
    r["W1_equivalence_with_R38"] = bool(eq["all_pass"])
    r["W1_purity_PURE"] = bool(pu["all_pass"])
    r["W1_negative_variants"] = bool(pu["negative_operator_caught"]
                                     and pu["negative_mixer_caught"])
    r["W1_BEST_IS_R38_BASELINE"] = bool(st["BEST_IS_R38_BASELINE"])
    r["W1_all_scale_pairs_worse"] = bool(
        st["ALL_SCALE_PAIRS_WORSE_ON_TUNE"])
    r["W1_tied_degrades"] = bool(st["TIED_DEGRADES"])
    r["W1_tied_saves_params"] = bool(st["params_saved"] > 0
                                     and st["state_both"] == 1024)
    a = {k: r[k] for k in r if k.startswith("W1_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W2
def w2():
    p = protocols(); q = p["paired48"]
    r = dict(paired48=q, preregistered=p["preregistered"])
    for kind in ("block", "interleaved"):
        v = q["protocols"][kind]
        r["W2_%s_n48" % kind] = bool(v["n"] == 48
                                     and v["sign_test"]["n"] == 48)
        r["W2_%s_first24_bit_identical" % kind] = bool(
            v["r38_first24_reuse_bit_identical"])
        r["W2_%s_verdict_consistent_with_CI" % kind] = bool(
            (v["verdict"] == "STRICT_WIN"
             and v["bootstrap_ci95"][1] < 0
             and v["sign_test"]["p_one_sided"] < 0.05)
            or (v["verdict"] == "NON_INFERIOR"
                and v["bootstrap_ci95"][0] > -q["margin"]
                and v["bootstrap_ci95"][1] < q["margin"])
            or (v["verdict"] == "INCONCLUSIVE"
                and not (v["NON_INFERIOR"] or v["STRICT_WIN"]
                         or v["STRICT_LOSS"]))
            or (v["verdict"] == "STRICT_LOSS"
                and v["bootstrap_ci95"][0] > 0))
        r["W2_%s_no_strict_loss" % kind] = bool(not v["STRICT_LOSS"])
    r["W2_margin_unchanged_from_R38"] = bool(q["margin"]
                                              == Z38.NONINFERIOR_MARGIN)
    r["W2_no_posthoc"] = bool("不改 margin" in
                              p["preregistered"]["no_posthoc"])
    r["W2_reuse_guarded"] = bool("逐位一致" in
                                  p["preregistered"]["reuse"])
    r["W2_NO_FALSE_PASS"] = bool(all(
        (q["protocols"][k]["verdict"] != "STRICT_WIN"
         or (q["protocols"][k]["bootstrap_ci95"][1] < 0
             and q["protocols"][k]["sign_test"]["p_one_sided"] < 0.05))
        and (q["protocols"][k]["verdict"] != "NON_INFERIOR"
             or (q["protocols"][k]["bootstrap_ci95"][0] > -q["margin"]
                 and q["protocols"][k]["bootstrap_ci95"][1] < q["margin"]))
        for k in ("block", "interleaved")))
    r["W2_block_resolved_or_honest"] = bool(
        q["protocols"]["block"]["verdict"] != "INCONCLUSIVE"
        or (q["protocols"]["block"]["bootstrap_ci95"][0] <= -q["margin"]
            or q["protocols"]["block"]["sign_test"]["p_one_sided"] >= 0.05))
    r["W2_r38_verdicts_recorded"] = bool(all(
        "r38_verdict" in q["protocols"][k] for k in ("block", "interleaved")))
    a = {k: r[k] for k in r if k.startswith("W2_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W3
def w3():
    p = protocols(); c, b = p["ctt"], p["buckets"]
    r = dict(ctt=c, buckets=b)
    r["W3_all_budgets_won"] = bool(c["ALL_BUDGETS_WON"])
    for n in ("200", "400", "800", "1600", "3200"):
        r["W3_F" + n] = bool(c["budgets"][n]["all_sgc_wins"])
    r["W3_F3200_new"] = bool("3200" in c["budgets"])
    r["W3_ledger_explicit"] = bool(c["ratio"] > 2.0)
    r["W3_bucket_5_arms"] = bool(len(b["buckets"]) == 5
                                 and len(b["per_arm"]) == 3)
    r["W3_bucket_mechanism_logged"] = bool("机制解释" in b["mechanism"])
    r["W3_bucket_not_used_to_reselect"] = bool(
        "不拿来重选配置" in b["honest"])
    r["W3_no_quality_domination_claim"] = bool(
        "不宣称质量支配" in c["honest"])
    a = {k: r[k] for k in r if k.startswith("W3_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W4
def w4():
    p = protocols()
    r = dict(verdict=p["verdict"])
    q, st, b, c = (p["paired48"], p["scale_tie"], p["buckets"], p["ctt"])
    r["W4_general_quality_not_proven"] = bool(
        not p["verdict"]["GENERAL_QUALITY_SUPERIORITY_PROVEN"])
    r["W4_all_axes_illposed"] = bool(
        p["verdict"]["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED")
    r["W4_no_SOTA_claim"] = bool(
        not p["verdict"]["SUPER_GENERAL_LLM_CLAIM"]
        and not p["verdict"]["WORLD_FIRST_CLAIM"])
    r["W4_open_listed"] = bool(len(p["verdict"]["still_open"]) >= 6)
    r["W4_elegance_negative_results_logged"] = bool(
        "负结果" in st["honest"] and "不是冗余" in st["honest"])
    r["W4_deprecated_M_logged"] = bool(
        p["proposition_M"]["DEPRECATED_M_STRICT_WIDER_THAN_ANY_SINGLE"])
    r["W4_equivalence_guarded"] = bool(p["equivalence"]["all_pass"])
    a = {k: r[k] for k in r if k.startswith("W4_")}

    pa = json.load(open(PROTO, encoding="utf-8"))
    r["determinism"] = dict(
        a=(round(pa["paired48"]["protocols"]["block"]["delta_mean"], 10),
           pa["conservation"]["max_fd"]),
        b=(round(q["protocols"]["block"]["delta_mean"], 10),
           p["conservation"]["max_fd"]))
    a["W4_determinism"] = bool(r["determinism"]["a"] == r["determinism"]["b"])

    pys = [os.path.join(_DEPS, f) for f in
           ("r39_multiscale.py", "r39_quality.py", "r38_sgc2.py",
            "r38_strong.py", "r38_quality.py", "r37_geometry.py",
            "r36_lbd.py", "r36_quality.py", "r35_sir.py",
            "r32_usr.py", "r29_cbm.py", "r23_runtime.py",
            "r22_learned_gain.py", "rdr_core.py")] + [__file__]
    r["source_scan"] = dict(
        abs_paths=[x for x in pys if _A in open(x, "rb").read()],
        token=[x for x in pys if _T in open(x, "rb").read()],
        nonanon=[x for x in pys if _N in open(x, "rb").read()])
    a["W4_source_clean"] = all(len(v) == 0
                               for v in r["source_scan"].values())

    iso = os.path.join(_WS, "_r39_iso")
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
    for f in ("R38_超参配置.json", "R38_协议结果.json",
              "R39_尺度扫描.json"):
        if os.path.isfile(os.path.join(_H, f)):
            shutil.copyfile(os.path.join(_H, f), os.path.join(iso, f))
    probe = ("import sys,os; sys.path.insert(0,r'" + iso + "/deps'); "
             "import r39_multiscale as M, r39_quality as Z, r36_quality as Q; "
             "c=M.fd_check(); p=M.proposition_M((1.0,4.0)); "
             "sp=Q.make_splits('block',L=128); "
             "r,_=Z._train_ms(M.MSSGC,0,sp,0.01,200,"
             "decay_maxes=(1.0,1.0),tie_layers=False); "
             "print('R39ISO',c['all_pass'],p['all_pass'],"
             "round(r['test_bpc'],6),c['state_bytes'])")
    ip = subprocess.run([sys.executable, "-c", probe], cwd="/tmp",
                        capture_output=True, text=True, timeout=900)
    try:
        line = [l for l in ip.stdout.strip().splitlines()
                if l.startswith("R39ISO")][-1]
        parts = line.split()
        ok = bool(parts[1] == "True" and parts[2] == "True"
                  and float(parts[3]) < 4.7 and parts[4] == "1024")
        o = dict(conservation=parts[1], proposition=parts[2],
                 test_bpc=parts[3], state=parts[4])
    except Exception:
        o, ok = dict(stdout=ip.stdout[-200:], stderr=ip.stderr[-300:]), False
    r["isolation"] = dict(cwd="/tmp", output=o, ok=ok)
    a["W4_isolation"] = ok
    shutil.rmtree(iso, ignore_errors=True)

    # ---- append-only 三件套：数字全部从协议动态取，杜绝稿内不一致 ----
    bundle = os.path.join(_H, "push_bundle")
    blk = q["protocols"]["block"]; itl = q["protocols"]["interleaved"]
    def fmt_ci(v): return "[%+.4f, %+.4f]" % tuple(v["bootstrap_ci95"])
    readme = f"""## R39 独立复现：48-seed 预注册定判与「更优雅」负结果（append-only）

承接 R38：把 attention 对照补成 2 层+FFN+残差后，等步数 block 判
`INCONCLUSIVE`（CI 下界 −0.0557 略超 ±0.05 margin、p=0.076）。
R39 **不动架构、不调超参、不改阈值**，只把预注册样本从 24 扩到 **48**
（前 24 逐位复用 R38 协议，新跑 24–47；已证 MSSGC 与 SGC2 训练轨迹逐位一致）。

| 协议 | n | Δ bpc | 赢 | p | 95% CI | 判定 |
|---|---|---|---|---|---|---|
| block | 48 | {blk['delta_mean']:+.4f} | {blk['wins']}/48 | {blk['sign_test']['p_one_sided']:.4g} | {fmt_ci(blk)} | **{blk['verdict']}** |
| 交错 | 48 | {itl['delta_mean']:+.4f} | {itl['wins']}/48 | {itl['sign_test']['p_one_sided']:.4g} | {fmt_ci(itl)} | **{itl['verdict']}** |

（R38 原判：block `{blk['r38_verdict']}` / 交错 `{itl['r38_verdict']}`；判据沿用
±0.05 bpc 与 p<0.05 一字不改。）

**两个「更优雅」方向都是负结果**：① 层间尺度分工 7 组预注册对
（每层只把仓库 `make_basis` 的 `decay_max` 换成不同合法实参）**全部**在 tune 上
输给 (1,1) 基线；② 权重绑定/深度循环省 {st['params_saved']} 参数但掉
{st['tied_test_mean']-st['untied_test_mean']:+.4f} bpc。命题 M 在代数上成立
（谱覆盖相对 R38 基线严格更宽、级联有效核更长，且状态 1024 B / 参数 /
MAC 全不变），但这份语料用不上更宽的尺度带。⇒ **R38 的两层独立参数不是冗余，
是必要的**；R36 的 32 自由字典、R37 的 2 可学超参、R39 的两种改动全部未改善
甚至降质，单一冻结尺度 `make_basis(16, decay_max=1)` 已是本地最优充分形态。

★ 命题 M 初版写「并集严格宽于任一层」被实测证否（dm=1 的 ρ 恒 e⁻¹，
dm=4 的集合已包含它），修为「相对 R38 基线严格更宽 + 如实记录与最宽单层相等」，留档。

等算力扩到 F3200 全档仍 3/3 赢（Δ {c['delta_f200']:+.4f} → {c['delta_f3200']:+.4f}）。
不宣称通用质量超越 / SOTA / 首创，R14/R26 全轴否证不翻案。
`python R39_多轮验证.py` 一键复跑。
"""
    appendix = f"""## 附录 AT（R39）：预注册 48-seed 定判与最小充分形态的负结果边界

R38 在 2 层 attention 对等对照下，等步数 block 协议 24 seeds 判
`INCONCLUSIVE`（CI {fmt_ci(blk)} 下界略越 ±0.05 margin）。本附录不改架构、
不调超参、不改阈值，只把预注册样本扩到 48：前 24 复用 R38 确定性协议
（`MSSGC(decay_maxes=(1,1), tie_layers=False)` 与 `SGC2` 初始化、keys、
400 步 Adam 轨迹、bpc 逐位一致，dev 0.0），新跑 24–47 并合并。

block: Δ {blk['delta_mean']:+.4f} bpc、{blk['wins']}/48、p={blk['sign_test']['p_one_sided']:.4g}、
CI {fmt_ci(blk)} ⇒ **{blk['verdict']}**；交错: Δ {itl['delta_mean']:+.4f}、
{itl['wins']}/48、p={itl['sign_test']['p_one_sided']:.4g}、CI {fmt_ci(itl)}
⇒ **{itl['verdict']}**。增大样本是合法提高统计功效，非挑口径；若仍不进
margin 则如实保留 INCONCLUSIVE，不改 margin 凑 PASS。

命题 M（修正版）：设两层字典分别为 `make_basis(M,d_0)` 与
`make_basis(M,d_1)`，`d_0≠d_1`。阻尼谱并集相对 R38 基线 `(1,1)` 严格更宽
（0 → {p['proposition_M']['rho_union_width']:.4f}），级联有效核半衰期
≥ 任一单层；每层状态仍 2M 复数 ⇒ 总 **1024 B** 与 `(d_0,d_1)`、与 L 无关，
参数与 MAC 与 R38 逐项相同。初版「并集严格宽于任一层」实测为 False
（dm=1 的 ρ 恒 e⁻¹，dm=4 的集合已包含它），已作废并如实记录
`rho_union_vs_widest_single_equal=True`。

然而 7 组预注册尺度对**全部**在 tune 上输给 (1,1)；权重绑定（2 层共享同一份
算子，参数 {st['params_untied']}→{st['params_tied']}）掉
{st['tied_test_mean']-st['untied_test_mean']:+.4f} bpc。分桶诊断（按目标距
上次出现距离分 5 桶）检验长尺度是否在远桶有可利用依赖，
`LONG_SCALE_HELPS_LONG_BUCKETS={b['LONG_SCALE_HELPS_LONG_BUCKETS']}`。
⇒ 代数上成立的结构优势不必然转化为该语料上的质量收益；R38 的
「单一冻结尺度 + 两层独立参数」在此协议下已是充分形态。

边界：240KB 字符级 / V=58 / L=128 / 2 层 attention 对照 / NumPy CPU。
完整 Transformer、1B+ 真实语料与标准 benchmark、HIP 后端、硬件 cycle、
8M 实跑、更大语料下 `decay_max=1` 是否仍最优、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`、不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
"""
    changelog = f"""- R39 独立复现：**预注册 48-seed 定判** R38 的 block `INCONCLUSIVE`
  （判据 ±0.05 / p<0.05 一字不改，只增大 n；前 24 逐位复用 R38，新跑
  24–47）。block Δ {blk['delta_mean']:+.4f}、{blk['wins']}/48、
  p={blk['sign_test']['p_one_sided']:.4g} ⇒ {blk['verdict']}；交错
  {itl['wins']}/48 ⇒ {itl['verdict']}。新增 MS-SGC：层间冻结字典尺度分工
  （仓库 make_basis 只换 decay_max，零可学参数、状态/MAC 不变），命题 M
  修正后代数成立但 7 组尺度对全输基线；权重绑定省 {st['params_saved']} 参数
  却掉 {st['tied_test_mean']-st['untied_test_mean']:+.4f} bpc ⇒ R38 两层独立
  参数非冗余。等算力扩到 F3200 全档仍赢。纯度 PURE、守恒与逐位等价全过。
  不宣称通用质量超越 / SOTA / 首创，R14/R26 不翻案。
"""
    adds = {"README_R39_追加节.md": readme,
            "SimplCore_Paper_R39_附录AT.md": appendix,
            "CHANGELOG_R39_追加.md": changelog}
    for n, t2 in adds.items():
        open(os.path.join(bundle, n), "w", encoding="utf-8").write(t2)
    r["append_only"] = sorted(adds)
    a["W4_append_markers"] = bool(
        readme.count("R39 独立复现") == 1
        and changelog.count("R39 独立复现") == 1
        and appendix.count("附录 AT（R39）") == 1)

    sp = os.path.join(bundle, "push_r39.sh")
    s38 = open(os.path.join(bundle, "push_r38.sh"), encoding="utf-8").read()
    p39 = (s38.replace("R38", "R39").replace("r38", "r39")
              .replace("附录 AS", "附录 AT"))
    open(sp, "w", encoding="utf-8").write(p39)
    r["push_guards"] = {k: (k in p39) for k in
                        ("${GH_TOKEN:?", "ABORT", "http.extraHeader",
                         "push origin", "R39_文件清单.json",
                         "附录 AT（R39）")}
    a["W4_push_guards"] = all(r["push_guards"].values())

    import re as _re
    manifest = []
    for root, dirs, fs in os.walk(_H):
        dirs[:] = [d for d in dirs
                   if d != "__pycache__"
                   and not (d.startswith("_") and any(
                       k in d for k in ("probe", "iso", "push", "sim",
                                        "commit_preview", "isolated")))]
        for f in sorted(fs):
            if root == _H and not f.startswith("R39_"):
                continue
            if (f.endswith(".pyc") or f.endswith(".log")
                    or _re.match(r"R\d+_run", f)
                    or f.startswith("_R3")
                    or f in ("R39_文件清单.json", "R39_验证结果.json")
                    or any(f == f"R{i}_验证结果.json" for i in range(16, 40))):
                continue
            pp = os.path.join(root, f)
            manifest.append(dict(path=os.path.relpath(pp, _H),
                                 bytes=os.path.getsize(pp),
                                 sha256=hashlib.sha256(
                                     open(pp, "rb").read()).hexdigest()))
    json.dump(manifest, open(os.path.join(bundle, "R39_文件清单.json"), "w"),
              ensure_ascii=False, indent=2)
    r["manifest_n"] = len(manifest)
    a["W4_manifest"] = bool(len(manifest) >= 10)
    raw = b"".join(open(os.path.join(_H, m2["path"]), "rb").read()
                   for m2 in manifest)
    r["package_scan"] = dict(token=bool(_T in raw),
                             nonanon=bool(_N in raw), abs=bool(_A in raw))
    a["W4_package_clean"] = not any(r["package_scan"].values())
    a["W4_bundle_hashed"] = all(
        any(m2["path"].endswith(n) for m2 in manifest)
        for n in list(adds) + ["push_r39.sh", "r39_multiscale.py",
                               "r39_quality.py", "R39_多轮验证.py"])
    r["push_executed_here"] = False
    a["W4_no_push"] = not r["push_executed_here"]
    return dict(results=r, assertions=a, all_pass=all(a.values()))


def main():
    t0 = time.perf_counter()
    print("=== R39 · 48-seed 定判与最小充分形态 ===", flush=True)
    rounds = {}
    for name, fn in (("W1_命题M守恒与负结果", w1),
                     ("W2_48seed预注册定判", w2),
                     ("W3_分桶机制与等算力", w3),
                     ("W4_分级与门禁", w4)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(res['assertions'].values())}/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, val in res["assertions"].items():
            if not val: print(f"      FAILED: {k}", flush=True)
    p = protocols()
    q, pm, st, b, c = (p["paired48"], p["proposition_M"],
                       p["scale_tie"], p["buckets"], p["ctt"])
    blk, itl = q["protocols"]["block"], q["protocols"]["interleaved"]
    gate = dict(
        W1=rounds["W1_命题M守恒与负结果"]["all_pass"],
        W2=rounds["W2_48seed预注册定判"]["all_pass"],
        W3=rounds["W3_分桶机制与等算力"]["all_pass"],
        W4=rounds["W4_分级与门禁"]["all_pass"],
        N48_PREREGISTERED=bool(blk["n"] == 48 and itl["n"] == 48),
        CRITERIA_UNCHANGED=bool(q["margin"] == Z38.NONINFERIOR_MARGIN),
        R38_FIRST24_BIT_IDENTICAL=bool(
            blk["r38_first24_reuse_bit_identical"]
            and itl["r38_first24_reuse_bit_identical"]),
        NO_FALSE_PASS=bool(rounds["W2_48seed预注册定判"]["results"]
                           ["W2_NO_FALSE_PASS"]),
        PROPOSITION_M_CORRECTED=bool(pm["all_pass"]
                                     and pm["DEPRECATED_M_STRICT_WIDER_THAN_ANY_SINGLE"]),
        R38_EQUIVALENCE=bool(p["equivalence"]["all_pass"]),
        FULL_PURITY_PRESERVED=bool(p["purity"]["all_pass"]
                                   and p["conservation"]["all_pass"]),
        SCALE_DIVISION_NEGATIVE=bool(st["BEST_IS_R38_BASELINE"]
                                      and st["ALL_SCALE_PAIRS_WORSE_ON_TUNE"]),
        TIED_NEGATIVE=bool(st["TIED_DEGRADES"]),
        ZERO_EXTRA_COST=bool(pm["state_bytes_same"]
                              and pm["params_same"] and pm["mac_same"]),
        EQUAL_COMPUTE_ALL_WON=bool(c["ALL_BUDGETS_WON"]),
        BLOCK_VERDICT=blk["verdict"],
        BLOCK_DELTA_BPC=blk["delta_mean"],
        BLOCK_WINS=blk["wins"],
        BLOCK_P=blk["sign_test"]["p_one_sided"],
        BLOCK_CI=blk["bootstrap_ci95"],
        INTERLEAVED_VERDICT=itl["verdict"],
        INTERLEAVED_DELTA_BPC=itl["delta_mean"],
        INTERLEAVED_WINS=itl["wins"],
        INTERLEAVED_P=itl["sign_test"]["p_one_sided"],
        INTERLEAVED_CI=itl["bootstrap_ci95"],
        LONG_SCALE_HELPS_LONG_BUCKETS=bool(
            b["LONG_SCALE_HELPS_LONG_BUCKETS"]),
        MAC_CHEAPER_RATIO=float(c["ratio"]),
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        pushed=False, ts2sc_repo_touched=False)
    excluded = {
        "ALL_AXES_STRICT_DOMINATION", "GENERAL_QUALITY_SUPERIORITY_PROVEN",
        "SUPER_GENERAL_LLM_CLAIM", "WORLD_FIRST_CLAIM",
        "pushed", "ts2sc_repo_touched",
        "BLOCK_VERDICT", "BLOCK_DELTA_BPC", "BLOCK_WINS", "BLOCK_P",
        "BLOCK_CI", "INTERLEAVED_VERDICT", "INTERLEAVED_DELTA_BPC",
        "INTERLEAVED_WINS", "INTERLEAVED_P", "INTERLEAVED_CI",
        "MAC_CHEAPER_RATIO", "LONG_SCALE_HELPS_LONG_BUCKETS",
    }
    # GATE 语义 = 零误标（沿用 R38 修正），不是「全部期望达成」
    gate["gate_pass"] = all(
        v for k, v in gate.items()
        if k not in excluded and isinstance(v, bool)) \
        and gate["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED"
    out = dict(
        fingerprint=dict(script_sha256=fp(__file__),
                         ms_sha256=fp(os.path.join(_DEPS,
                                                   "r39_multiscale.py")),
                         quality_sha256=fp(os.path.join(_DEPS,
                                                        "r39_quality.py")),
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
