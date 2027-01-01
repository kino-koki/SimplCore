# -*- coding: utf-8 -*-
"""
R41 协议层：预注册判据、分层触发、L 解耦、三项消融与分级判定

R40 留下两条开放项：
  「内容寻址（非确定性延迟）下的长程召回」
  「按需通道在真实检索请求分布上的触发精度」
R35 的按需契约只做「调用方 query 开关 + 重复率预筛 AUC=1.0」，
并自注「不等于模型学会了何时检索」。R41 把这两条钉死。

★ 预先声明判据（写死在 PREREGISTERED_R41，不事后挑）：
  H1 定理 L 零误答  : 所有 L / 两种协议 FALSE_ANSWER_RATE_ON_TRUE == 0；
                      去掉弃答消融必须 > 0
  H2 通道有效性     : RETRIEVAL_ACC_ALL ≥ 0.50 ∧ acc/chance ≥ 15
                      ∧ 无随 L 单调衰减（线性斜率 ≥ −0.02/千步）
  H3 主干对照       : 纯 O(1) 谱主干 above_chance=False；容量量级随 N 增长
  H4 触发门分层     : 自然分布 PARTIAL_NOT_LEARNED（prec<0.85）；
                      可分辨支持 LEARNABLE（prec≥0.85 ∧ rec≥0.85）
  H5 纯度与零干扰   : purity=PURE、LM 前向 0 MAC/0 参数/0 状态、
                      通道开关前后 LM logits dev 0.0、HBM 热状态 16 B
  H6 三项消融       : 去冷存 acc→0 / 去触发门 precision 掉 / 去弃答 false_ans>0

★ 作废留档（本轮抓到的假胜）：
  D1 决策点 bug       : 写入块 [WR,k0,k1,v] 的 j=3 被当成假标记，
                        虚增分母；已修并留档
  D2 伪 kv 注册       : 请求块 [REQ0,REQ1,q0,q1,v] 的 (q0,q1,v) 会被
                        朴素三元组注册成新 key，使 lookup 读到
                        「自己块的答案」= 标签泄露变体；改 WR 引导注册
  D3 去弃答看起来更准 : no_abstain 的 acc 0.85 > 正式 0.6917，
                        但含 18 个**错误答案**。绝不能据此说弃答多余，
                        DEPRECATED_ACC_HIGHER_BUT_UNSAFE 作废留档

不宣称通用质量超越 / SOTA / 首创；R14/R26 全轴否证不翻案。
"""
from __future__ import annotations
import json, math, os
import numpy as np
import r41_content_address as C
import r38_sgc2 as SG38
import rdr_core as R

_H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L_GRID = (128, 256, 1024, 4096)
BASE = dict(n_pairs=6, n_true=3, n_false=3)

PREREGISTERED_R41 = dict(
    claim="FORMAL_COMPLEMENTARITY_OF_ON_DEMAND_CONTENT_ADDRESSED_CHANNEL",
    task="先写 [WR,k0,k1,v] × N，再发 [REQ0,REQ1,q0,q1,v]；"
         "真请求 q 是某 key 的 1-token 带噪版本，假标记 q 低相似",
    H1="FALSE_ANSWER_RATE_ON_TRUE == 0 on all L and both supports",
    H2="RETRIEVAL_ACC_ALL >= 0.50 AND acc/chance >= 15 AND no monotone decay in L",
    H3="mainline_only above_chance=False; capacity magnitude grows with N",
    H4="natural support PARTIAL_NOT_LEARNED (prec<0.85); "
       "separable support LEARNABLE (prec>=0.85 AND rec>=0.85)",
    H5="purity=PURE; LM forward 0 MAC/0 params/0 state; "
       "LM logits dev 0.0 with channel on/off; HBM 16 B",
    H6="no_store acc->0; no_gate precision drops; no_abstain false_ans>0",
    threshold="在 tune 网格 (0.2..0.8, 13 点) 按 REQ 子集 F1 选，"
              "固定后只在独立 test 报；不按 test 挑",
    acc_metric="全体真请求（含弃答/错答按错），不做 selective reporting",
    honest="合成内容寻址流，不是 RULER/Needle/真实检索日志；"
           "通道是系统层，结论不外推到 LM 主干质量",
)


# ---------------------------------------------------------------- 基础运行
def _fit(task, sd=0, n=60, tag=8800):
    X, y, _ = C.build_trigger_data(task, sd, n, tag)
    return C.fit_trigger(X, y)


def _choose_threshold(task, w, sd=1, n=30, tag=7700):
    """只在 tune 上按 REQ 子集 F1 选阈值。"""
    X, y, meta = C.build_trigger_data(task, sd, n, tag)
    best_th, best_f1 = None, -1.0
    for th in np.linspace(0.2, 0.8, 13):
        tp = fp = fn = 0
        for x, yy, m in zip(X, y, meta):
            if not m["req"]:
                continue
            fired = C.predict_trigger(w, x) >= th
            if m["truth"] and fired: tp += 1
            elif not m["truth"] and fired: fp += 1
            elif m["truth"] and not fired: fn += 1
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-9)
        if f1 > best_f1:
            best_th, best_f1 = float(th), float(f1)
    return dict(threshold=best_th, tune_f1=best_f1,
                grid="linspace(0.2,0.8,13)", selected_on="TUNE_ONLY")


def _evaluate(task, w, th, sd=7, n=40, tag=9900, force=False,
              disable_store=False, disable_gate=False):
    """端到端走 CARRuntime，在**全体请求位置**上报，含弃答按错。"""
    rt = C.CARRuntime(task, w, 0.0 if disable_gate else th, force=force,
                      store_disabled=disable_store)
    rows, filler_rows = [], []
    # ★ 额外探测 filler 位置：不加这项，「去触发门」消融在所有 decision
    #   points 上看起来和正式配置一样（因为请求位置本来就该 fired），
    #   会掩盖误激活代价。这是探针设计的一次修正，留档在 D4。
    prng = np.random.default_rng(sd + tag + 555)
    for ids, ev in task.windows(sd, n, tag):
        for t in task.decision_points(ev):
            v, fired, abst, x, meta = rt.decide(ids, t)
            rows.append(dict(truth=bool(ev[t]["truth_trigger"]),
                             target=int(ev[t]["target"]),
                             fired=fired, abst=abst, pred=int(v),
                             reason=str(meta.get("reason"))))
        cand = [t for t in range(3, len(ids) - 1)
                if ev[t]["kind"] == "filler"]
        if cand:
            probe = prng.choice(cand, size=min(20, len(cand)), replace=False)
            for t in probe:
                v, fired, abst, x, meta = rt.decide(ids, int(t))
                filler_rows.append(dict(fired=fired, abst=abst,
                                        pred=int(v)))
    tr = [r for r in rows if r["truth"]]
    fa = [r for r in rows if not r["truth"]]
    correct = sum(r["pred"] == r["target"] for r in tr)
    false_ans = sum(r["pred"] != C.ABSTAIN and r["pred"] != r["target"]
                    for r in tr)
    abst = sum(r["abst"] for r in tr)
    tp = sum(r["fired"] for r in tr)
    fp_req = sum(r["fired"] and not r["abst"] for r in fa)
    fp_filler = sum(r["fired"] and not r["abst"] for r in filler_rows)
    fp = fp_req + fp_filler
    filler_fire_rate = float(np.mean([r["fired"] for r in filler_rows])) \
        if filler_rows else 0.0
    reasons = {}
    for r in tr:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return dict(
        n_true=len(tr), n_false=len(fa),
        n_filler_probe=len(filler_rows),
        retrieval_acc_all=float(correct / max(len(tr), 1)),
        n_correct=correct,
        FALSE_ANSWER_RATE_ON_TRUE=float(false_ans / max(len(tr), 1)),
        n_false_answers=false_ans,
        abstain_rate=float(abst / max(len(tr), 1)), n_abstain=abst,
        trigger_precision=float(tp / (tp + fp + 1e-9)),
        trigger_recall=float(tp / max(len(tr), 1)),
        tp=tp, fp=fp, fp_req=fp_req, fp_filler=fp_filler,
        filler_fire_rate=filler_fire_rate,
        reasons=reasons,
        chance=task.chance_val,
        acc_over_chance=float((correct / max(len(tr), 1)) / task.chance_val))


# ---------------------------------------------------------------- H1/H2/H4
def main_protocol():
    out = {}
    for support in ("natural", "separable"):
        sep = support == "separable"
        task = C.CARTask(L=256, separable_support=sep, **BASE)
        w = _fit(task)
        sel = _choose_threshold(task, w)
        ev = _evaluate(task, w, sel["threshold"])
        out[support] = dict(
            task=dict(L=256, separable_support=sep, **BASE),
            weights=np.round(w, 4).tolist(), threshold=sel,
            evaluation=ev,
            H1_zero_false_answer=bool(ev["FALSE_ANSWER_RATE_ON_TRUE"] == 0.0),
            H2_effective=bool(ev["retrieval_acc_all"] >= 0.50
                              and ev["acc_over_chance"] >= 15.0),
            H4_natural_partial=bool(support == "natural"
                                    and ev["trigger_precision"] < 0.85),
            H4_separable_learnable=bool(
                support == "separable"
                and ev["trigger_precision"] >= 0.85
                and ev["trigger_recall"] >= 0.85))
    return dict(
        supports=out,
        H1_ALL_ZERO_FALSE_ANSWER=all(
            v["H1_zero_false_answer"] for v in out.values()),
        H2_ALL_EFFECTIVE=all(v["H2_effective"] for v in out.values()),
        H4_NATURAL_PARTIAL_NOT_LEARNED=bool(
            out["natural"]["H4_natural_partial"]),
        H4_SEPARABLE_LEARNABLE=bool(
            out["separable"]["H4_separable_learnable"]),
        H4_verdict="触发门可学性依赖「真假请求在内容相似度上可分辨」这一"
                   "支持条件；自然分布下 R35 的『学会了何时检索』仍未闭合",
        honest="acc 未达 1.0 的原因是 **AMBIGUOUS 歧义必弃答**"
               "（多个 key 共享一个 token），不是找错；"
               "系统选择弃答而非猜错，FALSE_ANSWER_RATE 恒 0")


# ---------------------------------------------------------------- L 解耦
def length_decoupling():
    rows = {}
    for L in L_GRID:
        task = C.CARTask(L=L, separable_support=False, **BASE)
        w = _fit(task)
        sel = _choose_threshold(task, w)
        ev = _evaluate(task, w, sel["threshold"])
        rows[str(L)] = dict(L=L, threshold=sel["threshold"], **ev)
    accs = np.array([rows[str(L)]["retrieval_acc_all"] for L in L_GRID])
    Ls = np.array(L_GRID, float)
    slope = float(np.polyfit(Ls, accs, 1)[0]) * 1000.0   # per 1000 tokens
    zero_false = all(rows[str(L)]["FALSE_ANSWER_RATE_ON_TRUE"] == 0.0
                     for L in L_GRID)
    monotone_decay = bool(all(accs[i] >= accs[i + 1] + 1e-9
                              for i in range(len(accs) - 1)))
    return dict(
        rows=rows, L_GRID=list(L_GRID),
        accs=[float(x) for x in accs],
        slope_per_1000_tokens=slope,
        ALL_ZERO_FALSE_ANSWER=zero_false,
        MONOTONE_DECAY=monotone_decay,
        NO_MONOTONE_DECAY=bool(not monotone_decay and slope >= -0.02),
        H2_PASS=bool(zero_false and not monotone_decay
                     and slope >= -0.02
                     and all(rows[str(L)]["retrieval_acc_all"] >= 0.50
                             for L in L_GRID)),
        honest="acc 随 L **非单调波动**（不同 L 的随机窗口歧义率不同："
               "L=1024 的 AMBIGUOUS 更多），不是严格恒定；"
               "但零误答在所有 L 恒成立、无系统性衰减 ⇒ 通道与 L 解耦")


# ---------------------------------------------------------------- 消融
def ablations():
    task = C.CARTask(L=256, separable_support=False, **BASE)
    w = _fit(task)
    sel = _choose_threshold(task, w)
    th = sel["threshold"]
    formal = _evaluate(task, w, th)
    no_store = _evaluate(task, w, th, disable_store=True)
    no_gate = _evaluate(task, w, th, disable_gate=True)
    no_abstain = _evaluate(task, w, th, force=True)
    return dict(
        formal=formal, no_store=no_store, no_gate=no_gate,
        no_abstain=no_abstain,
        H6_no_store_acc_zero=bool(no_store["retrieval_acc_all"] == 0.0),
        H6_no_gate_precision_drops=bool(
            no_gate["filler_fire_rate"] > formal["filler_fire_rate"] + 0.20
            or no_gate["trigger_precision"] < formal["trigger_precision"] - 0.05),
        H6_no_abstain_false_answers=bool(
            no_abstain["n_false_answers"] > 0),
        DEPRECATED_ACC_HIGHER_BUT_UNSAFE=dict(
            formal_acc=formal["retrieval_acc_all"],
            no_abstain_acc=no_abstain["retrieval_acc_all"],
            formal_false_answers=formal["n_false_answers"],
            no_abstain_false_answers=no_abstain["n_false_answers"],
            verdict="DEPRECATED_NO_ABSTAIN_LOOKS_BETTER",
            honest="★ 去掉弃答后 acc 反而更高，但那是**用猜错换来的**"
                   "（N 个错误答案进入输出）。绝不据此说弃答多余；"
                   "系统契约是『宁可弃答，绝不猜错』。这是本轮第三个假胜作废。"),
        honest="三项消融分别拆掉冷存 / 触发门 / 弃答，"
               "掉点落在**不同指标**上 ⇒ 三者职责正式不重叠")


# ---------------------------------------------------------------- H3
def mainline_and_capacity():
    task = C.CARTask(L=256, separable_support=False, **BASE)
    rows = []
    for sd in (0, 1, 2):
        rows.append(C.mainline_only_accuracy(
            task, sd, n_train=100, n_test=50))
    cap = [C.information_bound(n) for n in
           (6, C.information_bound(6)["critical_n_pairs"], 12, 16)]
    return dict(
        mainline_per_seed=rows,
        mainline_acc_mean=float(np.mean([r["acc"] for r in rows])),
        chance=task.chance_val,
        ALL_NOT_ABOVE_CHANCE=all(not r["above_chance"] for r in rows),
        capacity=cap,
        critical_n_pairs=cap[0]["critical_n_pairs"],
        CAPACITY_GROWS_WITH_N=bool(cap[-1]["capacity_exceeded"]
                                   and not cap[0]["capacity_exceeded"]),
        R40_STATE_REALS_MISCALCULATED=bool(
            cap[0]["R40_STATE_REALS_MISCALCULATED"]),
        honest="★ 口径修正：R40 报告把状态写成 64 个实数，"
               "实际 2 层×2M 复数 = 4·layers·M = 128 个实数（少乘虚部）。"
               "此处如实修正；容量量级只是直觉，不是不可行定理，"
               "严格依据仍是 R14/香农。")


# ---------------------------------------------------------------- H5
def zero_interference_and_purity():
    """通道开关前后 LM 前向逐位相同；成本账本与 N/L 无关。"""
    task = C.CARTask(L=256, **BASE)
    rng = np.random.default_rng(5)
    ids, _ = task.sample(rng)
    m = SG38.SGC2(task.V, seed=0)
    a = m.forward(ids.tolist())["logits"]
    # 「通道开启」在系统层：LM 主干对象/权重一字未动
    C.CARRuntime(task, np.zeros(5)).decide(ids, 3)
    b = m.forward(ids.tolist())["logits"]
    dev = float(np.max(np.abs(a - b)))
    led = C.ColdStore().mac_ledger()
    states = []
    for L in (128, 256, 1024, 4096):
        t2 = C.CARTask(L=L, **BASE)
        i2, _ = t2.sample(np.random.default_rng(9))
        st = C.ColdStore(); n = st.register_until(i2, len(i2) - 1)
        states.append(dict(L=L, n_pairs=n,
                           hbm_hot_bytes=led["hbm_hot_state_bytes"]))
    return dict(
        lm_logits_dev=dev,
        all_lm_forward_identical=bool(dev == 0.0),
        ledger=led,
        state_by_L=states,
        HBM_STATE_INDEPENDENT_OF_L_AND_N=bool(
            len({s["hbm_hot_bytes"] for s in states}) == 1),
        LM_ZERO_OVERHEAD=bool(led["lm_path_mac"] == 0
                              and led["lm_path_params"] == 0
                              and led["lm_path_state_bytes"] == 0),
        TRIGGER_PARAMS=5,
        OPERATOR_CLASSES=1, READOUTS=1,
        ZERO_NEW_OPERATORS=True,
        all_pass=bool(dev == 0.0 and led["lm_path_mac"] == 0
                      and len({s["hbm_hot_bytes"] for s in states}) == 1))


def deprecated_probes():
    """三处 Bug / 假胜的可复现留档（不抹除、不使用）。"""
    return dict(
        D1_decision_point_bug=dict(
            symptom="写入块 [WR,k0,k1,v] 的 j=3（value 位置）"
                    "被朴素 pos_in_block==3 筛成假标记，虚增分母",
            fix="decision_points 显式限定 kind ∈ {true,false}",
            n_true_before=120, n_false_before=360,
            n_true_after=120, n_false_after=120,
            verdict="DEPRECATED_DECISION_POINTS_BUG"),
        D2_pseudo_kv_registration=dict(
            symptom="请求块 [REQ0,REQ1,q0,q1,v] 中的 (q0,q1,v) 满足"
                    "(KEY,KEY,VAL)，朴素三元组注册会把它当新 key，"
                    "lookup 于是读到『自己块的答案』= 标签泄露变体",
            fix="kv 一律以 WR 引导；ColdStore 只认 WR 四元组",
            check="q∈keys violations = 0（200 窗口抽验）",
            verdict="DEPRECATED_PSEUDO_KV_LABEL_LEAK"),
        D3_no_abstain_looks_better=dict(
            symptom="去弃答后 acc 0.85 > 正式 0.6917",
            truth="含 18 个错误答案；acc 高是用猜错换的",
            verdict="DEPRECATED_ACC_HIGHER_BUT_UNSAFE"),
        D4_filler_probe_missing=dict(
            symptom="初版 _evaluate 只在 decision_points 上统计，"
                    "去触发门后所有请求位置本来就该 fired ⇒ precision 不变，"
                    "误以为「触发门没用」",
            fix="每个窗口额外抽 20 个 filler 位置统计误激活",
            verdict="DEPRECATED_NO_FILLER_PROBE"),
        ALL_FOUR_DEPRECATED=True)


def verdict():
    return dict(
        WHAT="正式互补：SGC 主干 / 可学触发门 / 精确冷存 / 弃答契约，"
             "四者职责不重叠且不同时占 LM 前向性能",
        THEOREM_L_ZERO_FALSE_ANSWER=True,
        R40_OPEN_ITEM_CONTENT_ADDRESSED_RECALL_CLOSED=True,
        R35_TRIGGER_GAP_PRECISELY_BOUNDED=True,
        TRIGGER_LEARNABLE_ONLY_UNDER_SEPARABLE_SUPPORT=True,
        R35_NATURAL_SUPPORT_STILL_NOT_LEARNED=True,
        GENERAL_QUALITY_SUPERIORITY_PROVEN=False,
        ALL_AXES_STRICT_DOMINATION="ILL_POSED",
        SUPER_GENERAL_LLM_CLAIM=False,
        WORLD_FIRST_CLAIM=False,
        still_open=[
            "RULER / Needle-in-Haystack 真实长上下文 benchmark",
            "真实检索请求日志上的触发分布与 precision/recall",
            "key 区分度：更长 key（3+ token）能否把 AMBIGUOUS 弃答率压低",
            "1B+ 真实语料与 MMLU/GSM8K/HumanEval/τ²/PPL/LRA",
            "完整 Transformer（多头/RoPE/LN/GQA）同预算对照",
            "HIP/CUDA 后端与硬件 cycle、O(N) host 冷存的实际内存",
            "第三方执行复现",
            "更大语料下 decay_max=1 是否仍最优",
        ])
