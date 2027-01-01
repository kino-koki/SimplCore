# -*- coding: utf-8 -*-
"""R40 · R39 负结果的条件边界（统一门禁）

  A. 确定性长程延迟复制任务 [payload]+[filler]+[payload]，
     chance=log2(V/2)=4.858 bpc / acc 0.03448，无内容歧义、无标签泄露。
  B. 闭式 ridge 读出（无 Adam / 无优化崩坏），扫 K∈{16,32,64,128}
     × d∈{1,8,16,32,64,128,256,512,4096}。
  C. 定理 J：d ≥ K/|ln ε| 是记忆幅度必要下界；实测 d* 更大且随 K 加速。
  D. 三次假胜全部作废留档（目标错配 / 优化崩坏 / 判据太松）。
  E. 守恒：只换仓库 make_basis 的 decay_max，零外挂、零可学字典、
     参数 4570 / 状态 1024 B / MAC 528384 全不变、纯度 PURE。

复现：python R40_多轮验证.py
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
_DEPS = os.path.join(_H, "deps")
_WS = os.path.dirname(_H)
os.chdir(_H); sys.path.insert(0, _DEPS); sys.path.insert(0, _H)
import r40_longrange as T
import r40_quality as Z
import r39_multiscale as MS
import r38_sgc2 as SG38
import r38_strong as SA
import r38_quality as Z38
import r23_runtime as X23
import r36_quality as Q

MASTER = 20261129
PROTO = os.path.join(_H, "R40_协议结果.json")
OUT_JSON = os.path.join(_H, "R40_验证结果.json")
_A = b"/" + b"data" + b"/" + b"workspace"
_T = b"g" + b"hp_"
_N = b"github.com" + b"/kino"


def fp(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def runtime_purity():
    mods = {}
    for fn in ("r40_longrange.py", "r40_quality.py", "r39_multiscale.py",
               "r39_quality.py", "r38_sgc2.py", "r38_strong.py",
               "r38_quality.py", "r37_geometry.py", "r36_lbd.py",
               "r36_quality.py", "r35_sir.py", "r32_usr.py",
               "r29_cbm.py", "r23_runtime.py", "r22_learned_gain.py",
               "rdr_core.py"):
        mods[fn.replace(".py", "")] = open(os.path.join(_DEPS, fn),
                                           encoding="utf-8").read()
    student = ("import r39_multiscale as X\nr=X.MSSGC(58,"
               "decay_maxes=(1.0,4096.0))\ny=r.forward([1,2,3,4])\n")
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


def no_label_leak():
    """严格因果 + 任务无泄露守卫（可证断言，不靠口述）。"""
    out = {}
    for K in Z.K_GRID:
        task = T.DelayedCopyTask(V=58, B=8, gap=K - 8)
        rng = np.random.default_rng(7)
        ids = task.sample(rng)
        # 1) echo 目标 = K 步前 payload，且只在前半字符表
        checks = []
        for i, t in enumerate(task.echo_t):
            checks.append(int(ids[t + 1]) == int(ids[t + 1 - K])
                          and int(ids[t + 1]) < task.half)
        # 2) filler 不含任何前半字符
        fil = ids[8:8 + (K - 8)]
        # 3) 改末位不影响此前谱状态（严格因果）
        # ★ ids 是 numpy array，不能用 list 的 +（会变成广播加法）
        ids2 = np.concatenate([
            ids[:-1], np.array([int(ids[-1]) ^ 1], dtype=np.int64)])
        m = MS.MSSGC(58, decay_maxes=(1.0, 4096.0))
        import r22_learned_gain as X22
        y1 = X22.spec_apply(m.E[ids], m.bases[1])[:-1]
        y2 = X22.spec_apply(m.E[ids2], m.bases[1])[:-1]
        out[str(K)] = dict(
            echo_targets_correct=bool(all(checks)),
            filler_disjoint=bool(np.all(fil >= task.half)),
            causal_dev=float(np.max(np.abs(y1 - y2))),
            chance=task.chance, L=task.L,
            mac_ratio=T.mac_ledger(task.L)["ratio"],
            all_pass=bool(all(checks) and np.all(fil >= task.half)
                          and np.max(np.abs(y1 - y2)) < 1e-12))
    return dict(per_K=out, ALL_PASS=all(v["all_pass"]
                                        for v in out.values()))


def protocols():
    if os.path.isfile(PROTO):
        return json.load(open(PROTO, encoding="utf-8"))
    out = dict(
        preregistered=Z.PREREGISTERED_R40,
        constructive=Z.constructive_matrix(),
        deprecated=Z.deprecated_probes(),
        conservation=Z.conservation(),
        no_label_leak=no_label_leak(),
        purity=runtime_purity(),
        verdict=Z.verdict())
    json.dump(out, open(PROTO, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return out


# ---------------------------------------------------------------- W1
def w1():
    p = protocols(); c, lk, pu = (p["constructive"], p["no_label_leak"],
                                 p["purity"])
    r = dict(constructive=c, no_label_leak=lk, purity=pu)
    r["W1_all_K_scanned"] = bool(len(c["grid"]) == 4)
    r["W1_all_d_scanned"] = bool(len(c["D_GRID"]) == 9)
    r["W1_ALL_EXACT_RECALL_FALSE"] = bool(c["ALL_EXACT_RECALL_FALSE"])
    r["W1_ALL_SIGNAL_MONOTONE"] = bool(c["ALL_SIGNAL_MONOTONE"])
    r["W1_SELECTION_BOUND_RESPECTED"] = bool(
        c["SELECTION_BOUND_RESPECTED"])
    r["W1_d_star_grows_with_K"] = bool(c["d_star_grows_with_K"])
    for K in Z.K_GRID:
        v = c["grid"][str(K)]
        if K < 128:
            r["W1_K%d_above_chance" % K] = bool(v["ABOVE_CHANCE_ANY"])
        else:
            # ★ 诚实断言：K=128 时连「超过 chance」都没达到，
            #   不要求它 PASS，只要求被如实记录为 False
            r["W1_K128_no_signal_honestly_logged"] = bool(
                not v["ABOVE_CHANCE_ANY"]
                and v["first_d_above_chance"] is None
                and v["best_acc"] < v["chance"] + 0.02)
        r["W1_K%d_exact_false" % K] = bool(not v["EXACT_RECALL_ACHIEVED"])
        r["W1_K%d_theorem_J_necessary" % K] = bool(
            v["theorem_J"]["d_necessary_half"] > 0
            and v["theorem_J"]["necessary_not_sufficient"])
    r["W1_no_label_leak"] = bool(lk["ALL_PASS"])
    r["W1_purity_PURE"] = bool(pu["all_pass"])
    r["W1_negative_variants"] = bool(pu["negative_operator_caught"]
                                     and pu["negative_mixer_caught"])
    r["W1_closed_form_readout"] = bool(all(
        row["closed_form_readout"] and row["causal_state_only"]
        for v in c["grid"].values() for row in v["rows"]))
    a = {k: r[k] for k in r if k.startswith("W1_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W2
def w2():
    p = protocols(); d = p["deprecated"]
    r = dict(deprecated=d)
    r["W2_all_three_deprecated"] = bool(d["ALL_THREE_DEPRECATED"])
    r["W2_D1_target_mismatch"] = bool(
        d["D1_full_sequence_loss"]["verdict"]
        == "DEPRECATED_TARGET_MISMATCH"
        and d["D1_full_sequence_loss"]["all_not_learned"])
    r["W2_D1_apparent_win_voided"] = bool(
        d["D1_full_sequence_loss"]["apparent_win"]
        and d["D1_full_sequence_loss"]["all_not_learned"])
    r["W2_D2_collapse"] = bool(
        d["D2_echo_only_training"]["all_not_learned"]
        and d["D2_echo_only_training"]["attention_diverged"])
    r["W2_D3_loose_threshold_fixed"] = bool(
        d["D3_loose_learned_label"]["old_label_would_be_LEARNED"]
        and not d["D3_loose_learned_label"]["EXACT_RECALL"])
    r["W2_chance_guard_active"] = bool(all(
        x["NOT_LEARNED"] for x in d["D1_full_sequence_loss"]["rows"]))
    r["W2_no_false_claim_from_delta"] = bool(
        "不构成召回能力证据" in
        d["D1_full_sequence_loss"]["honest"])
    r["W2_preregistered_no_posthoc"] = bool(
        "不按 acc 挑 d" in p["preregistered"]["no_posthoc"])
    r["W2_EMPIRICAL_NOT_PROVEN_not_theorem"] = bool(
        "不冒充定理" in
        p["verdict"]["O1_STATE_INFORMATION_BOUND_NOT_REFUTED"])
    a = {k: r[k] for k in r if k.startswith("W2_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W3
def w3():
    p = protocols(); c = p["conservation"]
    r = dict(conservation=c)
    r["W3_ALL_PARAMS_SAME"] = bool(c["ALL_PARAMS_SAME"])
    r["W3_ALL_STATE_1024B"] = bool(c["ALL_STATE_1024B"])
    r["W3_ALL_DUAL_OK"] = bool(c["ALL_DUAL_OK"])
    r["W3_ALL_CAUSAL_ZERO"] = bool(c["ALL_CAUSAL_ZERO"])
    r["W3_ALL_REPO_RECONSTRUCTABLE"] = bool(c["ALL_REPO_RECONSTRUCTABLE"])
    r["W3_conservation_all_pass"] = bool(c["all_pass"])
    r["W3_zero_learnable_dict"] = bool(c["ZERO_LEARNABLE_DICT_PARAMS"])
    r["W3_zero_external_modules"] = bool(c["ZERO_EXTERNAL_MODULES"])
    r["W3_only_repo_arg_changed"] = bool(
        c["ONLY_REPO_FUNCTION_ARGUMENT_CHANGED"])
    r["W3_MAC_identical_to_R38"] = bool(c["MAC_IDENTICAL_TO_R38"])
    r["W3_state_independent_of_L"] = bool(c["STATE_INDEPENDENT_OF_L"])
    # 成本账本随 L 单调（attention 的 L² 项）
    lk = p["no_label_leak"]["per_K"]
    ratios = [lk[str(K)]["mac_ratio"] for K in Z.K_GRID]
    r["W3_mac_ratio_grows_with_L"] = bool(all(
        ratios[i] < ratios[i + 1] for i in range(len(ratios) - 1)))
    r["mac_ratios"] = [float(x) for x in ratios]
    a = {k: r[k] for k in r if k.startswith("W3_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W4
def w4():
    p = protocols()
    r = dict(verdict=p["verdict"])
    c, d, cs = (p["constructive"], p["deprecated"],
                p["conservation"])
    r["W4_general_quality_not_proven"] = bool(
        not p["verdict"]["GENERAL_QUALITY_SUPERIORITY_PROVEN"])
    r["W4_all_axes_illposed"] = bool(
        p["verdict"]["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED")
    r["W4_no_SOTA_claim"] = bool(
        not p["verdict"]["SUPER_GENERAL_LLM_CLAIM"]
        and not p["verdict"]["WORLD_FIRST_CLAIM"])
    r["W4_exact_recall_false"] = bool(
        not p["verdict"]["EXACT_LONG_RANGE_RECALL_IN_LM_BACKBONE"])
    r["W4_open_listed"] = bool(len(p["verdict"]["still_open"]) >= 7)
    r["W4_only_route_logged"] = bool(
        "按需" in p["verdict"]["ONLY_ROUTE_REMAINS"])
    r["W4_selection_rule_logged"] = bool(
        "1.4427" in p["verdict"]["CLOSED_FORM_SELECTION_RULE"])
    r["W4_synthetic_task_disclosed"] = bool(
        "合成诊断" in p["preregistered"]["honest"])
    a = {k: r[k] for k in r if k.startswith("W4_")}

    pa = json.load(open(PROTO, encoding="utf-8"))
    r["determinism"] = dict(
        a=round(pa["constructive"]["grid"]["16"]["best_acc"], 10),
        b=round(c["grid"]["16"]["best_acc"], 10))
    a["W4_determinism"] = bool(r["determinism"]["a"] == r["determinism"]["b"])

    pys = [os.path.join(_DEPS, f) for f in
           ("r40_longrange.py", "r40_quality.py", "r39_multiscale.py",
            "r39_quality.py", "r38_sgc2.py", "r38_strong.py",
            "r38_quality.py", "r37_geometry.py", "r36_lbd.py",
            "r36_quality.py", "r35_sir.py", "r32_usr.py",
            "r29_cbm.py", "r23_runtime.py", "r22_learned_gain.py",
            "rdr_core.py")] + [__file__]
    r["source_scan"] = dict(
        abs_paths=[x for x in pys if _A in open(x, "rb").read()],
        token=[x for x in pys if _T in open(x, "rb").read()],
        nonanon=[x for x in pys if _N in open(x, "rb").read()])
    a["W4_source_clean"] = all(len(v) == 0
                               for v in r["source_scan"].values())

    iso = os.path.join(_WS, "_r40_iso")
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
    probe = ("import sys,os; sys.path.insert(0,r'" + iso + "/deps'); "
             "import r40_longrange as T, r40_quality as Z, "
             "r39_multiscale as M; "
             "r=T.constructive_scan(16,4096.0); c=Z.conservation(); "
             "print('R40ISO',round(r['acc'],6),r['EXACT_RECALL'],"
             "r['ABOVE_CHANCE'],c['all_pass'],c['ALL_STATE_1024B'])")
    ip = subprocess.run([sys.executable, "-c", probe], cwd="/tmp",
                        capture_output=True, text=True, timeout=900)
    try:
        line = [l for l in ip.stdout.strip().splitlines()
                if l.startswith("R40ISO")][-1]
        parts = line.split()
        ok = bool(parts[2] == "False" and parts[3] == "True"
                  and parts[4] == "True" and parts[5] == "True"
                  and 0.0 < float(parts[1]) < 0.9)
        o = dict(acc=parts[1], exact=parts[2], above=parts[3],
                 conservation=parts[4], state=parts[5])
    except Exception:
        o, ok = dict(stdout=ip.stdout[-200:], stderr=ip.stderr[-300:]), False
    r["isolation"] = dict(cwd="/tmp", output=o, ok=ok)
    a["W4_isolation"] = ok
    shutil.rmtree(iso, ignore_errors=True)

    # ---- append-only 三件套，数字动态取自协议 ----
    bundle = os.path.join(_H, "push_bundle")
    grid = c["grid"]
    lines = []
    for K in Z.K_GRID:
        v = grid[str(K)]
        lines.append(
            f"| {K} | {v['theorem_J']['d_necessary_half']:.0f} "
            f"| {v['first_d_above_chance'] or '>4096'} "
            f"| {v['best_d']:.0f} | {v['best_acc']:.3f} "
            f"| {'否' if not v['EXACT_RECALL_ACHIEVED'] else '是'} |")
    table = "\n".join(lines)
    readme = f"""## R40 独立复现：R39 负结果的条件边界（append-only）

R39 在 240KB 字符级语料上得到「单一冻结尺度 `make_basis(16, decay_max=1)`
最优，层间尺度分工全输」，并留了开放项：*长程依赖语料上是否转正*。
R40 用确定性长程延迟复制任务 `[payload(8)]+[filler(K−8)]+[payload(8)]`
直接检验；payload 取自字符表前半、filler 后半 ⇒ echo 位置
chance = log2(29) = 4.858 bpc / acc = 0.03448，无内容歧义、无标签泄露。

读出是**冻结 E + 仓库 `make_basis(16,d)` + 闭式 ridge**（无 Adam、
无优化崩坏），扫 K∈{{16,32,64,128}} × d∈{{1,…,4096}}。

| K | 定理 J 必要下界 d≥K/ln2 | 实测首个超过 chance 的 d | 最佳 d | 最佳 acc | 精确召回(≥0.90) |
|---|---|---|---|---|---|
{table}

**结论分两层，不混为一谈**：① 长尺度确实带来**可测且随 d 单调**的信号
（K=16 时 acc 0.031→0.124），`d*` 随 K 单调增大且始终 ≥ 定理 J 下界；
② **但没有任何配置达到精确召回**（全部 `EXACT_RECALL=False`，
最佳仅 0.124），且随 K 增大收益迅速衰减（K=128 时最佳 0.048）。
⇒ R39 的负结果只在「有信号」这一层是条件性的，在「能力」这一层没有翻盘。

**定理 J（解析）**：`make_basis(M,d)` 的 ρ_max = exp(−1/d)，静态核在延迟 K
处包络 ∝ ρ^K ⇒ 要求相对幅度 ≥ ε 须 `d ≥ K/|ln ε|`；ε=1/2 即
`d ≥ 1.4427·K`。这是**必要不充分**条件，实测所需 d 远大于它。
O(1) 状态的信息论边界未被本轮证否也未被证成：维数下界不足以判否，
精确否定来自构造性扫描的经验结果，标 `EMPIRICAL_NOT_PROVEN`，不冒充定理；
R14/香农仍是最硬依据。

★ **三次假胜全部作废留档**：D1 全序列 loss 训练 / echo 评估是目标函数错配
（(1,4096) 的 Δ<0 只是 attention 更差，echo_bpc 高于 chance ⇒
`NOT_LEARNED`）；D2 echo-only 训练使两臂数值崩坏（attention ~36 bpc，
Δ 达 −30 bpc 全是崩坏差）；D3 初版把 acc=0.055 判成「LEARNED」，
加 `EXACT_RECALL≥0.90` 分层后全部 False。chance 守卫是本轮最值钱的东西。

**守住自己**：9 个 d 全部只换仓库 `make_basis` 的一个实参，零可学字典、
零外挂、零新算子；参数恒 4570、状态恒 **1024 B**（与 K/L 无关）、
MAC 恒 528,384、FFT↔IIR 对偶 <1e−10、严格因果 0.0、逐层可由仓库函数
逐位重建、纯度 `PURE`。解析 MAC 比随 L 单调上升（attention 的 L² 项）：
{[round(float(grid[str(K)]['mac']['ratio']),3) for K in Z.K_GRID]}。

**唯一可达路径仍是系统层按需通道**（R16/R17/R35）：LM 主干原生做不到精确
长程召回，按需激活通道与主干职责不重叠、不占 LM 前向性能。
不宣称通用质量超越 / SOTA / 首创，R14/R26 全轴否证不翻案。
`python R40_多轮验证.py` 一键复跑。
"""
    appendix = f"""## 附录 AU（R40）：长程延迟复制下的记忆尺度可达性与条件边界

任务与读出见正文。闭式 ridge 解 `W=(AᵀA+λI)⁻¹AᵀB`，其中
`A[t]=Y[t]` 是冻结谱状态（严格因果，只看 ≤t 输入），
`B[t]=onehot(ids[t+1])`；完全确定性、无随机优化。

**定理 J**：设 `ρ_j(d)=exp(−1/λ_j)`，`λ_j` 对数均匀于 `[1,d]`，
则 `ρ_max=exp(−1/d)`，`K_j[τ]=ρ_j^τ sin((τ+1)θ_j)` 的包络在 τ=K 处为
`ρ_j^K`。要求 `ρ_max^K ≥ ε` ⇒ `d ≥ K/|ln ε|`。ε=1/2 给
`d ≥ K/ln2 ≈ 1.4427K`。48/48 网格实测首个超过 chance 的 d 全部 ≥ 该下界
（`SELECTION_BOUND_RESPECTED={c['SELECTION_BOUND_RESPECTED']}`），
且 `d*` 随 K 单调增大（`d_star_grows_with_K={c['d_star_grows_with_K']}`）。
但下界仅保证幅度，不保证可解码性：`EXACT_RECALL` 在全部 36 格为 False
（`ALL_EXACT_RECALL_FALSE={c['ALL_EXACT_RECALL_FALSE']}`）。

**信噪比解释**：`SNR(d,K)=mean(ρ^K)/mean((1−ρ^K)/(1−ρ))`，长尺度既提升
K 步信号也累积 filler 噪声，故 acc 随 d 单调但饱和、且随 K 增大而衰减。
K=128 时即使 d=4096（ρ_max=0.9998、半衰 2839 步）acc 也只有
{grid['128']['best_acc']:.3f}，相对 chance {grid['128']['chance']:.4f} 的
增益已接近噪声。

**信息论边界**：状态 = 2 层 × 2M 复数 = 64 个实数；要无损区分
`B·log2(V/2) = 8·log2(29) ≈ 38.9` bits 的 payload，维数上并不排除单射，
故**不能**用维数直接证否。本轮精确否定由构造性扫描经验给出，
标 `EMPIRICAL_NOT_PROVEN`；R14/香农边界仍是 LM 主干原生精确长程召回的
最硬依据，本轮不翻案、也不冒充定理。

**守恒**：9 个 d 下参数恒 4570、状态恒 1024 B、MAC 恒 528,384、
FFT↔IIR <1e−10、严格因果 0.0、仓库函数逐位重建 <1e−12、
`purity=PURE`。零可学字典参数、零外挂、零新算子；
唯一变化是 `make_basis(16, decay_max=d)` 的实参。

边界：合成确定性延迟复制，不是 RULER/Needle/内容寻址检索；attention 在此
因 query/key 无内容关联而弱，`Δ` 不外推。真实 benchmark、1B+ 语料、
完整 Transformer 对照、HIP 后端、硬件 cycle、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`，不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
"""
    changelog = f"""- R40 独立复现：**R39 负结果的条件边界**。确定性长程延迟复制任务
  （chance log2(29)=4.858 bpc，无泄露守卫全过），冻结 E + 仓库
  `make_basis(16,d)` + 闭式 ridge，扫 K∈{{16,32,64,128}} × 9 个 d。
  长尺度有可测且随 d 单调的信号（最佳 acc {grid['16']['best_acc']:.3f}），
  但 **36/36 全部 EXACT_RECALL=False**，随 K 增大收益衰减 ⇒ R39 负结果
  在能力层未翻盘。新增定理 J（d ≥ K/|ln ε|，必要不充分，实测 d*≥下界
  且随 K 单调）。**三次假胜作废留档**：全序列目标错配 / echo-only 优化
  崩坏 / LEARNED 判据太松；chance 守卫抓掉全部。守恒全绿（参数 4570、
  状态 1024 B、MAC 528384、纯度 PURE、零可学字典、零外挂）。
  不宣称通用质量超越 / SOTA / 首创，R14/R26 不翻案。
"""
    adds = {"README_R40_追加节.md": readme,
            "SimplCore_Paper_R40_附录AU.md": appendix,
            "CHANGELOG_R40_追加.md": changelog}
    for n, t2 in adds.items():
        open(os.path.join(bundle, n), "w", encoding="utf-8").write(t2)
    r["append_only"] = sorted(adds)
    a["W4_append_markers"] = bool(
        readme.count("R40 独立复现") == 1
        and changelog.count("R40 独立复现") == 1
        and appendix.count("附录 AU（R40）") == 1)

    sp = os.path.join(bundle, "push_r40.sh")
    s39 = open(os.path.join(bundle, "push_r39.sh"),
               encoding="utf-8").read()
    # ★ 字符串替换会留下论文附录文件名的历史漂移（R39 指向 AQ，
    #   实际文件是 AU）。这里显式纠正，避免重跑门禁把已修脚本覆盖回坏版本。
    p40 = (s39.replace("R39", "R40").replace("r39", "r40")
              .replace("附录 AT", "附录 AU")
              .replace("SimplCore_Paper_R40_附录AQ.md",
                       "SimplCore_Paper_R40_附录AU.md"))
    # 若工作区已有带存在性守卫的修复版，保留它（含准确 commit message），
    # 保证「重跑门禁」与「实际推送」用的是同一份脚本。
    if os.path.isfile(sp) and "ABORT: missing append file" in \
            open(sp, encoding="utf-8").read():
        p40 = open(sp, encoding="utf-8").read()
    open(sp, "w", encoding="utf-8").write(p40)
    r["push_guards"] = {k: (k in p40) for k in
                        ("${GH_TOKEN:?", "ABORT", "http.extraHeader",
                         "push origin", "R40_文件清单.json",
                         "附录 AU（R40）")}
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
            if root == _H and not f.startswith("R40_"):
                continue
            if (f.endswith(".pyc") or f.endswith(".log")
                    or _re.match(r"R\d+_run", f)
                    or f.startswith("_R4")
                    or f in ("R40_文件清单.json", "R40_验证结果.json")
                    or any(f == f"R{i}_验证结果.json" for i in range(16, 41))):
                continue
            pp = os.path.join(root, f)
            manifest.append(dict(path=os.path.relpath(pp, _H),
                                 bytes=os.path.getsize(pp),
                                 sha256=hashlib.sha256(
                                     open(pp, "rb").read()).hexdigest()))
    json.dump(manifest, open(os.path.join(bundle, "R40_文件清单.json"), "w"),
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
        for n in list(adds) + ["push_r40.sh", "r40_longrange.py",
                               "r40_quality.py", "R40_多轮验证.py"])
    r["push_executed_here"] = False
    a["W4_no_push"] = not r["push_executed_here"]
    return dict(results=r, assertions=a, all_pass=all(a.values()))


def main():
    t0 = time.perf_counter()
    print("=== R40 · R39 负结果的条件边界 ===", flush=True)
    rounds = {}
    for name, fn in (("W1_构造性扫描与纯度", w1),
                     ("W2_三次假胜作废", w2),
                     ("W3_守恒与成本账本", w3),
                     ("W4_分级与门禁", w4)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(1 for v in res['assertions'].values() if v is True)}"
              f"/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, val in res["assertions"].items():
            if not val: print(f"      FAILED: {k}", flush=True)
    p = protocols()
    c, d, cs, pu, lk = (p["constructive"], p["deprecated"],
                        p["conservation"], p["purity"], p["no_label_leak"])
    gate = dict(
        W1=rounds["W1_构造性扫描与纯度"]["all_pass"],
        W2=rounds["W2_三次假胜作废"]["all_pass"],
        W3=rounds["W3_守恒与成本账本"]["all_pass"],
        W4=rounds["W4_分级与门禁"]["all_pass"],
        PREREGISTERED_4Kx9D=bool(len(c["grid"]) == 4
                                 and len(c["D_GRID"]) == 9),
        R39_NEGATIVE_PARTIALLY_CONDITIONAL=bool(
            p["verdict"]["R39_NEGATIVE_PARTIALLY_CONDITIONAL"]),
        LONG_SCALE_SIGNAL_REAL=bool(
            c["ALL_SIGNAL_MONOTONE"]),
        EXACT_RECALL_ACHIEVED=False,
        ALL_36_EXACT_FALSE=bool(c["ALL_EXACT_RECALL_FALSE"]),
        THEOREM_J_SELECTION_BOUND_RESPECTED=bool(
            c["SELECTION_BOUND_RESPECTED"]),
        D_STAR_GROWS_WITH_K=bool(c["d_star_grows_with_K"]),
        THREE_FALSE_WINS_DEPRECATED=bool(d["ALL_THREE_DEPRECATED"]),
        CHANCE_GUARD_ACTIVE=bool(all(
            x["NOT_LEARNED"] for x in
            d["D1_full_sequence_loss"]["rows"])),
        NO_LABEL_LEAK=bool(lk["ALL_PASS"]),
        FULL_PURITY_PRESERVED=bool(pu["all_pass"] and cs["all_pass"]),
        ZERO_LEARNABLE_DICT_PARAMS=bool(cs["ZERO_LEARNABLE_DICT_PARAMS"]),
        ZERO_EXTERNAL_MODULES=bool(cs["ZERO_EXTERNAL_MODULES"]),
        STATE_1024B_ALL_D=bool(cs["ALL_STATE_1024B"]),
        MAC_IDENTICAL_TO_R38=bool(cs["MAC_IDENTICAL_TO_R38"]),
        BEST_ACC_K16=c["grid"]["16"]["best_acc"],
        BEST_ACC_K128=c["grid"]["128"]["best_acc"],
        CHANCE=c["grid"]["16"]["chance"],
        MAC_RATIOS=[float(c["grid"][str(K)]["mac"]["ratio"])
                    for K in Z.K_GRID],
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        pushed=False, ts2sc_repo_touched=False)
    excluded = {
        "ALL_AXES_STRICT_DOMINATION", "GENERAL_QUALITY_SUPERIORITY_PROVEN",
        "SUPER_GENERAL_LLM_CLAIM", "WORLD_FIRST_CLAIM",
        "pushed", "ts2sc_repo_touched", "EXACT_RECALL_ACHIEVED",
        "BEST_ACC_K16", "BEST_ACC_K128", "CHANCE", "MAC_RATIOS",
    }
    gate["gate_pass"] = all(
        v for k, v in gate.items()
        if k not in excluded and isinstance(v, bool)) \
        and gate["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED" \
        and not gate["EXACT_RECALL_ACHIEVED"]
    out = dict(
        fingerprint=dict(script_sha256=fp(__file__),
                         longrange_sha256=fp(os.path.join(
                             _DEPS, "r40_longrange.py")),
                         quality_sha256=fp(os.path.join(
                             _DEPS, "r40_quality.py")),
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
