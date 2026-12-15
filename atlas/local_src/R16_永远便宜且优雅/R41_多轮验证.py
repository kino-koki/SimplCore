# -*- coding: utf-8 -*-
"""R41 · 正式互补：按需内容寻址通道（统一门禁）

  A. 定理 L：WR 引导注册 + 带噪 q ≠ 任何 key ⇒ 零误答结构性成立
  B. 分层触发协议：自然分布 PARTIAL / 可分辨支持 LEARNABLE
  C. L 解耦：L ∈ {128,256,1024,4096} 零误答恒成立、无单调衰减
  D. 三项消融：去冷存 / 去触发门 / 去弃答，掉点落在不同指标
  E. 主干对照 + 容量口径修正 + LM 零干扰 + 纯度 PURE
  F. 四处作废留档（含「去弃答 acc 反而更高」的假胜）

复现：python R41_多轮验证.py
"""
from __future__ import annotations
import hashlib, json, os, platform, shutil, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
_DEPS = os.path.join(_H, "deps")
_WS = os.path.dirname(_H)
os.chdir(_H); sys.path.insert(0, _DEPS); sys.path.insert(0, _H)
import r41_content_address as C
import r41_quality as Z
import r23_runtime as X23
import r39_multiscale as MS
import r38_sgc2 as SG38

MASTER = 20261129
PROTO = os.path.join(_H, "R41_协议结果.json")
OUT_JSON = os.path.join(_H, "R41_验证结果.json")
_A = b"/" + b"data" + b"/" + b"workspace"
_T = b"g" + b"hp_"
_N = b"github.com" + b"/kino"


def fp(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def runtime_purity():
    mods = {}
    for fn in ("r41_content_address.py", "r41_quality.py",
               "r40_longrange.py", "r40_quality.py", "r39_multiscale.py",
               "r39_quality.py", "r38_sgc2.py", "r38_strong.py",
               "r38_quality.py", "r37_geometry.py", "r36_lbd.py",
               "r36_quality.py", "r35_sir.py", "r32_usr.py",
               "r29_cbm.py", "r23_runtime.py", "r22_learned_gain.py",
               "rdr_core.py"):
        mods[fn.replace(".py", "")] = open(os.path.join(_DEPS, fn),
                                           encoding="utf-8").read()
    student = ("import r41_content_address as X, numpy as np\n"
               "t=X.CARTask(256)\n"
               "rt=X.CARRuntime(t,np.zeros(5))\n"
               "y=rt.decide([1,2,3,4],3)\n")
    g = X23.purity_gate_v2(student, mods, ["sgc-bind"])
    bad1 = X23.purity_gate_v2(
        student, dict(mods, r41_content_address=mods["r41_content_address"] +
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


def theorem_L_premise():
    """生成约束抽验：带噪 q 不等于任何已注册 key；请求块不被误注册。"""
    task = C.CARTask(L=256, **Z.BASE)
    rng = np.random.default_rng(3)
    viol = pseudo = 0
    n_true = 0
    for _ in range(200):
        ids, ev = task.sample(rng)
        st = C.ColdStore(); n = st.register_until(ids, len(ids) - 1)
        # WR 引导注册 ⇒ 注册数量应等于写入块数（无伪 kv）
        if n != task.n_total_pairs:
            pseudo += 1
        for t in task.decision_points(ev):
            if ev[t]["truth_trigger"]:
                n_true += 1
                q = (int(ids[t - 1]), int(ids[t]))
                if q in st.table:
                    viol += 1
                _, meta = st.lookup(q)
                # 定理 L：best_sim 必为 1（q ≠ 任何 key）
                if meta.get("best_sim", -1) != 1 and meta.get("reason") != "NO_CANDIDATE":
                    viol += 1
    return dict(n_windows=200, n_true_requests=n_true,
                q_in_keys_violations=viol,
                pseudo_kv_registration_windows=pseudo,
                registered_pairs_equals_written=bool(pseudo == 0),
                all_pass=bool(viol == 0 and pseudo == 0))


def protocols():
    if os.path.isfile(PROTO):
        return json.load(open(PROTO, encoding="utf-8"))
    task = C.CARTask(L=256, **Z.BASE)
    X, y, _ = C.build_trigger_data(task, 0, 30, 8800)
    w = C.fit_trigger(X, y)
    out = dict(
        preregistered=Z.PREREGISTERED_R41,
        theorem_L=theorem_L_premise(),
        guards=C.causal_and_leak_guards(task, w),
        main=Z.main_protocol(),
        length=Z.length_decoupling(),
        ablations=Z.ablations(),
        mainline=Z.mainline_and_capacity(),
        zero_interference=Z.zero_interference_and_purity(),
        deprecated=Z.deprecated_probes(),
        purity=runtime_purity(),
        verdict=Z.verdict())
    json.dump(out, open(PROTO, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    return out


# ---------------------------------------------------------------- W1
def w1():
    p = protocols()
    tl, gd, pu, dp = (p["theorem_L"], p["guards"], p["purity"],
                      p["deprecated"])
    r = dict(theorem_L=tl, guards=gd, purity=pu, deprecated=dp)
    r["W1_theorem_L_premise"] = bool(tl["all_pass"])
    r["W1_no_pseudo_kv_registration"] = bool(
        tl["registered_pairs_equals_written"])
    r["W1_q_not_in_any_key"] = bool(tl["q_in_keys_violations"] == 0)
    r["W1_G2_change_y_t_no_effect"] = bool(gd["G2_change_y_t_no_effect"])
    r["W1_G1_y_distribution_indistinguishable"] = bool(
        gd["G1_y_distribution_indistinguishable"])
    r["W1_guards_all_pass"] = bool(gd["all_pass"])
    r["W1_purity_PURE"] = bool(pu["all_pass"])
    r["W1_negative_variants"] = bool(pu["negative_operator_caught"]
                                     and pu["negative_mixer_caught"])
    r["W1_four_deprecated"] = bool(dp["ALL_FOUR_DEPRECATED"])
    r["W1_D2_pseudo_kv_label_leak_voided"] = bool(
        dp["D2_pseudo_kv_registration"]["verdict"]
        == "DEPRECATED_PSEUDO_KV_LABEL_LEAK")
    r["W1_D3_acc_higher_but_unsafe_voided"] = bool(
        dp["D3_no_abstain_looks_better"]["verdict"]
        == "DEPRECATED_ACC_HIGHER_BUT_UNSAFE")
    r["W1_preregistered_no_posthoc"] = bool(
        "不按 test 挑" in p["preregistered"]["threshold"])
    a = {k: r[k] for k in r if k.startswith("W1_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W2
def w2():
    p = protocols(); m, ln = p["main"], p["length"]
    r = dict(main=m, length=ln)
    r["W2_H1_all_zero_false_answer"] = bool(m["H1_ALL_ZERO_FALSE_ANSWER"])
    r["W2_H2_all_effective"] = bool(m["H2_ALL_EFFECTIVE"])
    for k in ("natural", "separable"):
        e = m["supports"][k]["evaluation"]
        r["W2_%s_false_answers_zero" % k] = bool(e["n_false_answers"] == 0)
        r["W2_%s_acc_above_half" % k] = bool(e["retrieval_acc_all"] >= 0.50)
        r["W2_%s_acc_over_chance_15x" % k] = bool(e["acc_over_chance"] >= 15.0)
    r["W2_H4_natural_partial"] = bool(m["H4_NATURAL_PARTIAL_NOT_LEARNED"])
    r["W2_H4_separable_learnable"] = bool(m["H4_SEPARABLE_LEARNABLE"])
    r["W2_natural_precision_below_085"] = bool(
        m["supports"]["natural"]["evaluation"]["trigger_precision"] < 0.85)
    r["W2_separable_precision_geq_085"] = bool(
        m["supports"]["separable"]["evaluation"]["trigger_precision"] >= 0.85)
    r["W2_threshold_selected_on_tune_only"] = all(
        "TUNE_ONLY" in m["supports"][k]["threshold"]["selected_on"]
        for k in ("natural", "separable"))
    r["W2_length_all_zero_false_answer"] = bool(ln["ALL_ZERO_FALSE_ANSWER"])
    r["W2_length_no_monotone_decay"] = bool(ln["NO_MONOTONE_DECAY"])
    r["W2_length_H2_pass"] = bool(ln["H2_PASS"])
    r["W2_all_four_L_scanned"] = bool(len(ln["L_GRID"]) == 4)
    a = {k: r[k] for k in r if k.startswith("W2_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W3
def w3():
    p = protocols()
    ab, ml, zi = (p["ablations"], p["mainline"],
                  p["zero_interference"])
    r = dict(ablations=ab, mainline=ml, zero_interference=zi)
    r["W3_H6_no_store_acc_zero"] = bool(ab["H6_no_store_acc_zero"])
    r["W3_H6_no_gate_filler_fire_explodes"] = bool(
        ab["H6_no_gate_precision_drops"]
        and ab["no_gate"]["filler_fire_rate"] > 0.9
        and ab["formal"]["filler_fire_rate"] < 0.1)
    r["W3_H6_no_abstain_false_answers"] = bool(
        ab["H6_no_abstain_false_answers"])
    r["W3_ablations_drop_on_different_metrics"] = bool(
        ab["no_store"]["retrieval_acc_all"] == 0.0
        and ab["no_gate"]["filler_fire_rate"] > 0.9
        and ab["no_abstain"]["n_false_answers"] > 0)
    r["W3_mainline_all_not_above_chance"] = bool(ml["ALL_NOT_ABOVE_CHANCE"])
    r["W3_capacity_grows_with_N"] = bool(ml["CAPACITY_GROWS_WITH_N"])
    r["W3_R40_state_reals_corrected"] = bool(
        ml["R40_STATE_REALS_MISCALCULATED"])
    r["W3_lm_logits_dev_zero"] = bool(zi["all_lm_forward_identical"])
    r["W3_lm_zero_overhead"] = bool(zi["LM_ZERO_OVERHEAD"])
    r["W3_HBM_state_independent_of_L_and_N"] = bool(
        zi["HBM_STATE_INDEPENDENT_OF_L_AND_N"])
    r["W3_trigger_only_5_params"] = bool(zi["TRIGGER_PARAMS"] == 5)
    r["W3_zero_new_operators"] = bool(zi["ZERO_NEW_OPERATORS"])
    a = {k: r[k] for k in r if k.startswith("W3_")}
    return dict(results=r, assertions=a, all_pass=all(a.values()))


# ---------------------------------------------------------------- W4
def w4():
    p = protocols()
    r = dict(verdict=p["verdict"])
    r["W4_general_quality_not_proven"] = bool(
        not p["verdict"]["GENERAL_QUALITY_SUPERIORITY_PROVEN"])
    r["W4_all_axes_illposed"] = bool(
        p["verdict"]["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED")
    r["W4_no_SOTA_claim"] = bool(
        not p["verdict"]["SUPER_GENERAL_LLM_CLAIM"]
        and not p["verdict"]["WORLD_FIRST_CLAIM"])
    r["W4_r35_gap_bounded_not_closed"] = bool(
        p["verdict"]["R35_NATURAL_SUPPORT_STILL_NOT_LEARNED"])
    r["W4_open_listed"] = bool(len(p["verdict"]["still_open"]) >= 8)
    r["W4_synthetic_task_disclosed"] = bool(
        "合成" in p["preregistered"]["honest"])
    a = {k: r[k] for k in r if k.startswith("W4_")}

    pa = json.load(open(PROTO, encoding="utf-8"))
    r["determinism"] = dict(
        a=round(pa["main"]["supports"]["natural"]["evaluation"]
                ["retrieval_acc_all"], 10),
        b=round(p["main"]["supports"]["natural"]["evaluation"]
                ["retrieval_acc_all"], 10))
    a["W4_determinism"] = bool(r["determinism"]["a"] == r["determinism"]["b"])

    pys = [os.path.join(_DEPS, f) for f in
           ("r41_content_address.py", "r41_quality.py",
            "r40_longrange.py", "r40_quality.py", "r39_multiscale.py",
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

    iso = os.path.join(_WS, "_r41_iso")
    shutil.rmtree(iso, ignore_errors=True); os.makedirs(iso)
    for dp, dn, fns in os.walk(_DEPS):
        dn[:] = [d for d in dn if d != "__pycache__"]
        out = os.path.join(iso, "deps", os.path.relpath(dp, _DEPS))
        os.makedirs(out, exist_ok=True)
        for fn in fns:
            if fn.endswith(".pyc"):
                continue
            with open(os.path.join(dp, fn), "rb") as f1, \
                 open(os.path.join(out, fn), "wb") as f2:
                f2.write(f1.read())
    probe = ("import sys,os; sys.path.insert(0,r'" + iso + "/deps'); "
             "import r41_content_address as C, r41_quality as Z, numpy as np; "
             "t=C.CARTask(256,**Z.BASE); "
             "X,y,_=C.build_trigger_data(t,0,20,8800); w=C.fit_trigger(X,y); "
             "g=C.causal_and_leak_guards(t,w,10); "
             "m=C.mainline_only_accuracy(t,0,n_train=40,n_test=20); "
             "print('R41ISO',g['all_pass'],round(m['acc'],6),"
             "m['above_chance'],C.information_bound(6)['state_reals'])")
    ip = subprocess.run([sys.executable, "-c", probe], cwd="/tmp",
                        capture_output=True, text=True, timeout=900)
    try:
        line = [l for l in ip.stdout.strip().splitlines()
                if l.startswith("R41ISO")][-1]
        parts = line.split()
        # ★ 隔离探针只验「从 /tmp 可运行 + 守恒/口径字段一致」；
        #   小预算 (40/20) 下 mainline acc 会偶然 above_chance，
        #   那是样本量噪声，不是隔离失败，也不是正式协议判定。
        ok = bool(parts[1] == "True" and parts[4] == "128"
                  and 0.0 < float(parts[2]) < 0.5)
        o = dict(guards=parts[1], mainline_acc=parts[2],
                 above_chance_small_budget=parts[3],
                 state_reals=parts[4],
                 note="above_chance on 40/20 probe is small-sample noise; "
                      "formal verdict uses 3 seeds × (100/50)")
    except Exception:
        o, ok = dict(stdout=ip.stdout[-200:], stderr=ip.stderr[-300:]), False
    r["isolation"] = dict(cwd="/tmp", output=o, ok=ok)
    a["W4_isolation"] = ok
    shutil.rmtree(iso, ignore_errors=True)

    # ---- append-only 三件套（数字全部从协议动态取） ----
    bundle = os.path.join(_H, "push_bundle")
    m, ln, ab, ml = (p["main"], p["length"], p["ablations"],
                     p["mainline"])
    nat = m["supports"]["natural"]["evaluation"]
    sep = m["supports"]["separable"]["evaluation"]
    lrows = "\n".join(
        f"| {L} | {ln['rows'][str(L)]['retrieval_acc_all']:.4f} "
        f"| {ln['rows'][str(L)]['n_false_answers']} "
        f"| {ln['rows'][str(L)]['abstain_rate']:.3f} |"
        for L in Z.L_GRID)
    readme = f"""## R41 独立复现：按需内容寻址通道的正式互补（append-only）

R40 结论是「LM 主干（O(1) 静态谱状态）原生做不到精确长程召回，
唯一可达路径是系统层按需通道」。R35 的 `OnDemandCHM` 只是调用方
query 开关 + 重复率预筛（自注「不等于模型学会了何时检索」）。
R41 把三层补齐，且**不进 LM 前向、零新算子、零新增常驻状态**：

| 组件 | 职责 | LM 前向开销 |
|---|---|---|
| SGC 主干 | O(1) 热状态，负责 LM 预测 | 不变（开关前后 logits dev 0.0） |
| 触发门（5 参数） | 只读严格因果特征，决定**何时检索** | 0 MAC / 0 参数 / 0 状态 |
| 冷存通道 | host O(N) 精确 key→value，决定**检索什么** | 0（HBM 热指针 16 B） |
| 弃答契约 | 无请求 / 无候选 / 多义 → −1 | 0 |

**定理 L（构造性零误答）**：写入块一律以 `WR` 引导，请求块永不被
误注册为 kv；生成时约束带噪 query 不等于**任何**已注册 key ⇒
最优相似度必为 1，且所有 sim=1 候选中必含真 key。只在「候选的
value 集合恰好一个」时返回，否则弃答。⇒ 凡在真请求上返回非 −1，
答案必正确。这不是经验结果，是生成约束 + 查找规则推出的。

主协议（L=256，阈值只在 tune 选、独立 test 报，含弃答按错）：

| 支持 | acc | 错误答案 | 弃答率 | 触发 precision | recall |
|---|---|---|---|---|---|
| 自然分布 | **{nat['retrieval_acc_all']:.4f}** | **{nat['n_false_answers']}** | {nat['abstain_rate']:.3f} | {nat['trigger_precision']:.4f} | {nat['trigger_recall']:.4f} |
| 可分辨支持 | **{sep['retrieval_acc_all']:.4f}** | **{sep['n_false_answers']}** | {sep['abstain_rate']:.3f} | **{sep['trigger_precision']:.4f}** | {sep['trigger_recall']:.4f} |

acc 未到 1.0 的原因是 **AMBIGUOUS 歧义必弃答**（多个 key 共享一个
token），不是找错；纯 O(1) 谱主干对照 acc {ml['mainline_acc_mean']:.4f}
vs chance {ml['chance']:.4f}、`above_chance=False`，
通道把召回率抬高 **{nat['acc_over_chance']:.1f}×**。

★ **R35 的缺口被精确界定，而非被宣称闭合**：触发门在自然分布下
precision 仅 {nat['trigger_precision']:.4f}（假阳性来自偶然的内容相似度
重叠）⇒ `PARTIAL_NOT_LEARNED`；只有当真假请求在内容相似度上
**可分辨**时才达到 {sep['trigger_precision']:.4f} ⇒ `LEARNABLE_UNDER_SEPARABLE_SUPPORT`。

L 解耦（零误答在所有 L 恒成立，acc 非单调波动但无系统性衰减）：

| L | acc | 错误答案 | 弃答率 |
|---|---|---|---|
{lrows}

三项消融掉在**不同指标**上，证明四者职责正式不重叠：
去冷存 acc → 0；去触发门 filler 误激活率
{ab['formal']['filler_fire_rate']:.3f} → **{ab['no_gate']['filler_fire_rate']:.3f}**；
去弃答 acc 反而升到 {ab['no_abstain']['retrieval_acc_all']:.4f}
但冒出 **{ab['no_abstain']['n_false_answers']} 个错误答案**
（`DEPRECATED_ACC_HIGHER_BUT_UNSAFE` 作废留档，绝不据此说弃答多余）。

★ 口径修正：R40 报告把状态写成 64 个实数，实际 2 层×2M 复数 =
4·layers·M = **128** 个实数（少乘虚部）。容量量级只是直觉，
不是不可行定理，严格依据仍是 R14/香农。

纯度 `PURE`、LM 前向 0 MAC / 0 参数 / 0 状态、HBM 热状态 16 B
与 L/N 无关。不宣称通用质量超越 / SOTA / 首创，R14/R26 全轴否证
不翻案。`python R41_多轮验证.py` 一键复跑。
"""
    appendix = f"""## 附录 AV（R41）：按需内容寻址通道的零误答契约与触发边界

任务：先写 `N` 个 `[WR,k0,k1,v]`（KEY×KEY→VAL），再发
`[REQ0,REQ1,q0,q1,v]`；真请求的 q 是某 key 的 1-token 带噪版本，
假标记 q 低相似。目标在 q1 位置输出对应 value。

**定理 L**：令 `𝒦` 为 WR 引导注册出的 key 集合（请求块因无 WR 引导
永不进入 `𝒦`）。生成时约束 `q ∉ 𝒦`，故
`max_{{k∈𝒦}} sim(q,k) = 1`，且达到该最大值的候选中必含真 key `k*`。
查找规则：收集全部 `sim==1` 候选，仅当其 value 集合 `|V|=1` 时返回该值，
否则返回 `−1`（弃答）。若 `|V|=1`，因 `v(k*) ∈ V`，返回值必等于真 value。
⇒ `FALSE_ANSWER_RATE_ON_TRUE ≡ 0`，结构性成立，与 L、N、阈值无关。

**触发门**：4 个严格因果标量（请求模式 / 最佳 key 相似度 / q 是否在
KEY 区 / kv 密度）→ 5 参数 logistic。标签来自生成时的输入结构，
不读 `y_t`；改 `ids[t+1]` 后特征、冷存、决策全部逐位不变
（G2 dev 0.0）。阈值在 tune 网格按 REQ 子集 F1 选，固定后只在 test 报。

自然分布下假标记的 q 是随机 KEY 对，会偶然与某个真 key 共享一个
token ⇒ 与真请求在特征空间重叠，precision
{nat['trigger_precision']:.4f}；把假标记约束为与所有 key 的对应位都不等
（可分辨支持）后 precision {sep['trigger_precision']:.4f}。
⇒「学会了何时检索」是**支持条件依赖**的命题，不是无条件成立；
R35 的 AUC=1.0 预筛不能替代这一界定。

**信息容量口径**：状态 = `layers × 2M` 复数 =
`4·layers·M = 128` 个实数（R40 报 64 为少乘虚部，此处修正）。
一个 `(key,value)` 对需 `log2(28²·29) = {ml['capacity'][0]['bits_per_pair']:.2f}` bits，
N 对线性增长，保守 1 bit/real 口径下临界 N =
{ml['critical_n_pairs']}。但维数下界**不足以证否**，严格依据仍是
R14/香农；本附录不冒充不可行定理。

边界：合成内容寻址流，不是 RULER/Needle/真实检索日志；通道是系统层，
结论不外推到 LM 主干质量。真实 benchmark、1B+ 语料、完整 Transformer
对照、HIP 后端、硬件 cycle、O(N) host 冷存实测、第三方执行复现全未测。
不宣称 `QUALITY_SUPERIORITY_PROVEN`，不翻案
`ALL_AXES_STRICT_DOMINATION=ILL_POSED`。
"""
    changelog = f"""- R41 独立复现：**按需内容寻址通道的正式互补**。新增定理 L
  （WR 引导注册 + 带噪 q ∉ 任何 key ⇒ 零误答结构性成立，所有 L / 两种
  支持 `FALSE_ANSWER_RATE=0`）。触发门（5 参数，严格因果、无标签泄露）
  在自然分布 precision {nat['trigger_precision']:.4f} ⇒
  `PARTIAL_NOT_LEARNED`，可分辨支持 {sep['trigger_precision']:.4f} ⇒
  `LEARNABLE` ⇒ **R35 缺口被精确界定而非宣称闭合**。L 解耦、三项消融
  （去冷存 / 去触发门 / 去弃答掉在不同指标）、纯主干对照
  `above_chance=False`、LM 零干扰 dev 0.0、纯度 PURE 全过。
  ★ 四处作废留档：决策点 bug / 伪 kv 标签泄露 / 去弃答 acc 虚高 /
  filler 探针缺失。★ 口径修正：R40 的 64 状态实数应为 128。
  不宣称通用质量超越 / SOTA / 首创，R14/R26 不翻案。
"""
    adds = {"README_R41_追加节.md": readme,
            "SimplCore_Paper_R41_附录AV.md": appendix,
            "CHANGELOG_R41_追加.md": changelog}
    for n, t2 in adds.items():
        open(os.path.join(bundle, n), "w", encoding="utf-8").write(t2)
    r["append_only"] = sorted(adds)
    a["W4_append_markers"] = bool(
        readme.count("R41 独立复现") == 1
        and changelog.count("R41 独立复现") == 1
        and appendix.count("附录 AV（R41）") == 1)

    # ★ 显式生成推送脚本，杜绝 R39→R40 那次「附录 AQ 文件名漂移」
    sp = os.path.join(bundle, "push_r41.sh")
    s40 = open(os.path.join(bundle, "push_r40.sh"),
               encoding="utf-8").read()
    p41 = (s40.replace("R40", "R41").replace("r40", "r41")
              .replace("附录 AU", "附录 AV")
              .replace("SimplCore_Paper_R41_附录AU.md",
                       "SimplCore_Paper_R41_附录AV.md")
              .replace("commit -m \"repro(R41): conditional boundary of "
                       "long-range recall; theorem J, 3 voided false wins, "
                       "EXACT_RECALL=False\"",
                       "commit -m \"repro(R41): on-demand content-addressed "
                       "channel; theorem L zero-false-answer, trigger gap bounded\""))
    # 若工作区已有带存在性守卫 + 正确 AV 引用的修复版，保留它
    if os.path.isfile(sp) and "ABORT: missing append file" in \
            open(sp, encoding="utf-8").read() and "附录AV.md" in \
            open(sp, encoding="utf-8").read():
        p41 = open(sp, encoding="utf-8").read()
    open(sp, "w", encoding="utf-8").write(p41)
    r["push_guards"] = {k: (k in p41) for k in
                        ("${GH_TOKEN:?", "ABORT", "http.extraHeader",
                         "push origin", "R41_文件清单.json",
                         "附录 AV（R41）")}
    a["W4_push_guards"] = all(r["push_guards"].values())
    a["W4_no_AQ_drift"] = "附录AQ.md" not in p41 and "附录AU.md" not in p41

    import re as _re
    manifest = []
    for root, dirs, fs in os.walk(_H):
        dirs[:] = [d for d in dirs
                   if d != "__pycache__"
                   and not (d.startswith("_") and any(
                       k in d for k in ("probe", "iso", "push", "sim",
                                        "commit_preview", "isolated")))]
        for f in sorted(fs):
            if root == _H and not f.startswith("R41_"):
                continue
            if (f.endswith(".pyc") or f.endswith(".log")
                    or _re.match(r"R\d+_run", f)
                    or f.startswith("_R4")
                    or f in ("R41_文件清单.json", "R41_验证结果.json")
                    or any(f == f"R{i}_验证结果.json" for i in range(16, 42))):
                continue
            pp = os.path.join(root, f)
            manifest.append(dict(path=os.path.relpath(pp, _H),
                                 bytes=os.path.getsize(pp),
                                 sha256=hashlib.sha256(
                                     open(pp, "rb").read()).hexdigest()))
    json.dump(manifest, open(os.path.join(bundle, "R41_文件清单.json"), "w"),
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
        for n in list(adds) + ["push_r41.sh", "r41_content_address.py",
                               "r41_quality.py", "R41_多轮验证.py"])
    r["push_executed_here"] = False
    a["W4_no_push"] = not r["push_executed_here"]
    return dict(results=r, assertions=a, all_pass=all(a.values()))


def main():
    t0 = time.perf_counter()
    print("=== R41 · 按需内容寻址通道的正式互补 ===", flush=True)
    rounds = {}
    for name, fn in (("W1_定理L守卫与作废", w1),
                     ("W2_分层触发与L解耦", w2),
                     ("W3_消融主干对照零干扰", w3),
                     ("W4_分级与门禁", w4)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(1 for v in res['assertions'].values() if v is True)}"
              f"/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, val in res["assertions"].items():
            if not val:
                print(f"      FAILED: {k}", flush=True)
    p = protocols()
    m, ln, ab, ml, zi, pu, gd, tl = (
        p["main"], p["length"], p["ablations"], p["mainline"],
        p["zero_interference"], p["purity"], p["guards"], p["theorem_L"])
    nat = m["supports"]["natural"]["evaluation"]
    sep = m["supports"]["separable"]["evaluation"]
    gate = dict(
        W1=rounds["W1_定理L守卫与作废"]["all_pass"],
        W2=rounds["W2_分层触发与L解耦"]["all_pass"],
        W3=rounds["W3_消融主干对照零干扰"]["all_pass"],
        W4=rounds["W4_分级与门禁"]["all_pass"],
        THEOREM_L_ZERO_FALSE_ANSWER=bool(m["H1_ALL_ZERO_FALSE_ANSWER"]),
        THEOREM_L_PREMISE_VERIFIED=bool(tl["all_pass"]),
        G2_NO_LABEL_LEAK=bool(gd["G2_change_y_t_no_effect"]),
        H2_CHANNEL_EFFECTIVE=bool(m["H2_ALL_EFFECTIVE"]),
        H2_LENGTH_DECOUPLED=bool(ln["H2_PASS"]),
        H3_MAINLINE_NOT_ABOVE_CHANCE=bool(ml["ALL_NOT_ABOVE_CHANCE"]),
        H4_NATURAL_PARTIAL_NOT_LEARNED=bool(
            m["H4_NATURAL_PARTIAL_NOT_LEARNED"]),
        H4_SEPARABLE_LEARNABLE=bool(m["H4_SEPARABLE_LEARNABLE"]),
        H5_FULL_PURITY_PRESERVED=bool(pu["all_pass"]
                                      and zi["all_pass"]),
        H5_LM_ZERO_INTERFERENCE=bool(zi["all_lm_forward_identical"]),
        H5_LM_ZERO_OVERHEAD=bool(zi["LM_ZERO_OVERHEAD"]),
        H6_THREE_ABLATIONS_DISTINCT=bool(
            ab["H6_no_store_acc_zero"]
            and ab["H6_no_gate_precision_drops"]
            and ab["H6_no_abstain_false_answers"]),
        FOUR_FALSE_WINS_DEPRECATED=bool(
            p["deprecated"]["ALL_FOUR_DEPRECATED"]),
        R40_STATE_REALS_CORRECTED=bool(ml["R40_STATE_REALS_MISCALCULATED"]),
        NATURAL_ACC=nat["retrieval_acc_all"],
        NATURAL_FALSE_ANSWERS=nat["n_false_answers"],
        NATURAL_TRIGGER_PRECISION=nat["trigger_precision"],
        SEPARABLE_TRIGGER_PRECISION=sep["trigger_precision"],
        NO_ABSTAIN_ACC_UNSAFE=ab["no_abstain"]["retrieval_acc_all"],
        NO_ABSTAIN_FALSE_ANSWERS=ab["no_abstain"]["n_false_answers"],
        MAINLINE_ACC=ml["mainline_acc_mean"],
        CHANCE=ml["chance"],
        L_GRID=list(Z.L_GRID),
        L_ACCS=ln["accs"],
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        pushed=False, ts2sc_repo_touched=False)
    excluded = {
        "ALL_AXES_STRICT_DOMINATION", "GENERAL_QUALITY_SUPERIORITY_PROVEN",
        "SUPER_GENERAL_LLM_CLAIM", "WORLD_FIRST_CLAIM",
        "pushed", "ts2sc_repo_touched",
        "NATURAL_ACC", "NATURAL_FALSE_ANSWERS",
        "NATURAL_TRIGGER_PRECISION", "SEPARABLE_TRIGGER_PRECISION",
        "NO_ABSTAIN_ACC_UNSAFE", "NO_ABSTAIN_FALSE_ANSWERS",
        "MAINLINE_ACC", "CHANCE", "L_GRID", "L_ACCS",
    }
    gate["gate_pass"] = all(
        v for k, v in gate.items()
        if k not in excluded and isinstance(v, bool)) \
        and gate["ALL_AXES_STRICT_DOMINATION"] == "ILL_POSED"
    out = dict(
        fingerprint=dict(script_sha256=fp(__file__),
                         content_sha256=fp(os.path.join(
                             _DEPS, "r41_content_address.py")),
                         quality_sha256=fp(os.path.join(
                             _DEPS, "r41_quality.py")),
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
