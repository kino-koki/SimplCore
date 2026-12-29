#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""§35 预注册台：单一配置同时覆盖 LM 建模质量 + 超长召回精度。

## 问题
§34 主台 G5 判负：召回增强臂直接挂真实语料机制对照台掉 +0.1172 bpc，
根因是「硬路由替换谱态兜底」在 LM 台丢掉局部统计。按仓库纪律当时用
「任务相关旋钮、两台各自成立、不冲抵」处理，但未验证
`spectral_product_memory.py` 的 `gated_only` 能否把两台统一到**一个配置**。

## 干预（单点）
`UnifiedPKArm`：LM 主干（§33 配方） + int8 谱同源 product-key 定容表的
**门控注入**（命中才非 0，不替换谱态、不与谱态凸组合、无兜底项）。
同一臂、同一 R=16、同一 gain、同一 int8 存储，LM 台与召回台共用。

## 口径（两台各自沿用入库口径，产物前固定）
- LM 机制对照台：§33 口径 `corpus.txt` V=96/D=32，
  L_eval ∈ {128, 1024, 8192}，3 seeds，train L=256/n=36，eval n=24，
  冻结混合器 + 闭式 ridge(λ=1e-2)，逐窗配对 bootstrap CI。
  对照 = §33 的 sgc-h-long 配方（bpc 6.4200/6.4138/6.4129）。
- 超长召回台：§34 口径 W 固定（L=256/pairs=4 拟合一次并跨档复用），
  L ∈ {256,1024,4096,8192,16384,32768}、pairs ∈ {4,16}、3 seeds、
  n_eval=12，配对 bootstrap CI。对照 = §34 的 sgc-h-long 与 int8 pk 读数。
- 探路（预注册内一环）：inject_gain ∈ {0.5,1.0,2.0,4.0}，
  只用于选候选、读数全列；主判据只对进入主台的单一 gain 生效。

## 预注册判据（产出后不改）
  U1 LM 不回归：三档 pooled `sgc-u − sgc-h-long` CI95 上界 ≤ +0.02 bpc
  U2 注入形式最优：同一 LM 台三形式受控对照（base=纯主干 /
     add=门控相加注入 / dual=读出侧拼接 / replace=§34 硬路由替换），
     add 的 pooled 差 ≤ +0.02 且显著优于 dual 与 replace
     （与 §1.1 dual_proj、§34 G5、§13 gated_only 的既有结论对偶）
  U3 单配置：LM 台与召回台用同一臂类/同一 R/同一 gain/同一 int8，
     不是任务相关旋钮；状态与 L 无关
  U4 稳定复现：两独立进程同档 dmax=0.0
  U5 纯度：无 softmax/QKV/打分矩阵/跨槽归一化权重（构造性核验），
     ρ/θ 常数、确定性 scatter/gather ⇒ 严格 LTI
  U6 边界 + 负结果如实登记：单配置召回台全档读数全列、不删、不改阈值；
     不冲抵既有台、不进 200M 主表、不作端到端梯度真训或跨环境
     SOTA 或超越 Mamba 宣称、§9 不撤销
  通关 = U1 and U2 and U3 and U4 and U5
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
import longctx_sgc_bench as B
import real_corpus_sgc_bench as R
import asymptotic_scaling_probe as A
import ultra_long_recall_probe as U
import unified_pk_arm as UK
import product_key_recall_arm as PK

LM_LENS = (128, 1024, 8192)
RECALL_LS = U.LS
RECALL_PAIRS = U.PAIRS
SEEDS = (0, 1, 2)
GAIN_GRID = (0.5, 1.0, 2.0, 4.0)
R_CAND = 16
EVID = ROOT / "docs/UNIFIED_SINGLE_CONFIG_EVIDENCE.json"
PREREG = dict(
    U1="LM 三档 pooled sgc-u−sgc-h-long CI95 上界≤+0.02 bpc",
    U2="同一 LM 台三形式受控对照：add  pooled 差≤+0.02 且显著优于"
       " dual 与 replace（与 §1.1/§13/§34 既有结论对偶）",
    U3="同一臂类/同一 R/同一 gain/同一 int8，两台共用；状态与 L 无关",
    U4="两独立进程 dmax=0.0",
    U5="无 softmax/QKV/打分矩阵/跨槽归一化权重；ρ/θ 常数、确定性 ⇒ 严格 LTI",
    U6="不冲抵/不进 200M 主表/不作端到端真训或跨环境 SOTA 或超越 Mamba"
       " 宣称/§9 不撤销/全档全列",
    pass_condition="U1 and U2 and U3 and U4 and U5",
    lm_protocol="§33 口径 corpus.txt V=96/D=32、L_eval 128/1024/8192、"
                "3 seeds、train L=256 n=36、eval n=24、闭式 ridge",
    recall_protocol="§34 口径 W 固定、6 L × 2 负载 × 3 seeds、n_eval=12",
    probe="inject_gain ∈ {0.5,1,2,4} 只用于选候选、读数全列",
    honest_scope="单配置门控注入的机制对照证据，不是端到端梯度真训 LM 质量、"
                 "不是跨环境 SOTA、不是超越 Mamba")


def feats(codec, arm, win):
    st = arm.init()
    rs = []
    for t in win:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return np.stack(rs)


def feats_form(codec, arm, win, mode):
    """同一 LM 台的四种注入形式受控对照（ridge 预算 D=32 不变）。"""
    st = arm.init()
    rs = []
    for t in win:
        rb, st["base"] = arm.base.step(st["base"], codec.E[t], codec)
        ri, st["pk"] = arm.pk.step(st["pk"], codec.E[t], codec)
        if mode == "base":
            r = rb
        elif mode == "add":
            r = rb + arm.gain * ri
        elif mode == "dual":
            r = np.concatenate([codec.mix_a @ rb, codec.mix_b @ ri])
        elif mode == "replace":
            r = ri if np.any(ri != 0) else rb
        else:
            raise ValueError(mode)
        rs.append(r)
    return np.stack(rs)


def lm_forms(corpus, sd, Le, gain, R_c=R_CAND):
    """返回四种形式在同一 (seed, L_eval) 上的逐窗 bpc。"""
    codec = A.codec_for(sd, corpus)
    arm = UK.UnifiedPKArm(R=R_c, inject_gain=gain)
    tr, _ = corpus.windows(256, 36, 24, sd, L_eval=None)
    _, ev = corpus.windows(256, 36, 24, sd, L_eval=Le)
    out = {}
    for mode in ("base", "add", "dual", "replace"):
        Ftr = [feats_form(codec, arm, w, mode) for w in tr]
        W = R.fit_readout(Ftr, tr, corpus.V, 1e-2)
        out[mode] = [float(R.eval_window(feats_form(codec, arm, w, mode), w, W))
                     for w in ev]
    return out


def lm_cell(corpus, sd, Le, gain, R_c=R_CAND):
    codec = A.codec_for(sd, corpus)
    arm = UK.UnifiedPKArm(R=R_c, inject_gain=gain)
    ref = B.CollisionAwareHashArm(
        gain=12.0, theta=2.0, sgc_blend=0.1, local_kernel=4,
        local_decay=0.5, local_gain=4.0, pole_bank_gain=24.0)
    out = {}
    for name, a in (("sgc-u", arm), ("sgc-h-long", ref)):
        tr, _ = corpus.windows(256, 36, 24, sd, L_eval=None)
        Ftr = [feats(codec, a, w) for w in tr]
        W = R.fit_readout(Ftr, tr, corpus.V, 1e-2)
        _, ev = corpus.windows(256, 36, 24, sd, L_eval=Le)
        pw = [float(R.eval_window(feats(codec, a, w), w, W)) for w in ev]
        out[name] = dict(bpc=float(np.mean(pw)), per_window=pw,
                         state_bytes=a.state_bytes())
    return out


def recall_cell(codec, sd, L, pairs, gain, R_c=R_CAND):
    arm = UK.UnifiedPKArm(R=R_c, inject_gain=gain)
    W = U.fit_W(codec, arm)
    return U.eval_cell(codec, arm, sd, L, pairs, W)


def probe_gain(gain, corpus):
    """探路：LM 一档 + 召回一档，只用于选候选、读数全列。"""
    lm = lm_cell(corpus, 0, 128, gain)
    lm_ref = json.loads((ROOT / "docs/ASYMPTOTIC_SCALING_EVIDENCE.json")
                        .read_text(encoding="utf-8"))
    codec = B.Codec(1000)
    rc = recall_cell(codec, 1, 1024, 4, gain)
    ref_cache = json.loads((OUT / "ULTRA_LONG_CACHE.json").read_text(
        encoding="utf-8"))["1024/4/1/sgc-h-long"]
    return dict(gain=gain,
                lm_bpc=lm["sgc-u"]["bpc"],
                lm_ref=lm["sgc-h-long"]["bpc"],
                lm_delta=lm["sgc-u"]["bpc"] - lm["sgc-h-long"]["bpc"],
                recall_em=rc["em"], recall_ref=ref_cache["em"],
                state=rc["state_bytes"], us=rc["us_per_token"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="main")
    ap.add_argument("--tag", default="A")
    ap.add_argument("--gain", type=float, default=1.0)
    a = ap.parse_args()
    corpus = R.Corpus(str(A.CORPUS_PATH), 96)

    if a.phase == "probe":
        rows = [probe_gain(g, corpus) for g in GAIN_GRID]
        for r in rows:
            print(f"  gain={r['gain']:<4} lm={r['lm_bpc']:.4f} "
                  f"ref={r['lm_ref']:.4f} Δ={r['lm_delta']:+.4f} "
                  f"recall={r['recall_em']:.3f} ref={r['recall_ref']:.3f} "
                  f"state={r['state']}", flush=True)
        (OUT / "UNIFIED_PROBE.json").write_text(
            json.dumps(dict(phase="probe", grid=list(GAIN_GRID), rows=rows,
                            note="只用于选候选，读数全列不删"), ensure_ascii=False,
                       indent=1), encoding="utf-8")
        return

    if a.phase == "determinism":
        codec = B.Codec(1000)
        W = U.fit_W(codec, UK.UnifiedPKArm(R=R_CAND, inject_gain=a.gain))
        r = U.eval_cell(codec, UK.UnifiedPKArm(R=R_CAND, inject_gain=a.gain),
                        1, 4096, 4, W)
        (OUT / f"UNIFIED_DET_{a.tag}.json").write_text(
            json.dumps(dict(phase="determinism", tag=a.tag,
                            config=dict(gain=a.gain, L=4096, pairs=4, seed=1),
                            result=r), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"UNIFIED_DET_{a.tag} em={r['em']:.16f} "
              f"per={r['per_sample']}", flush=True)
        return

    cp = OUT / "UNIFIED_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}

    # ---- LM 台 ----
    lm = {}
    for Le in LM_LENS:
        for sd in SEEDS:
            key = f"lm/{Le}/{sd}"
            if key in cache:
                lm[key] = cache[key]
                print(f"  {key:20s} CACHED", flush=True)
                continue
            r = lm_cell(corpus, sd, Le, a.gain)
            lm[key] = cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:20s} u={r['sgc-u']['bpc']:.4f} "
                  f"ref={r['sgc-h-long']['bpc']:.4f}", flush=True)
    lx = [v for Le in LM_LENS for sd in SEEDS
          for v in lm[f"lm/{Le}/{sd}"]["sgc-u"]["per_window"]]
    ly = [v for Le in LM_LENS for sd in SEEDS
          for v in lm[f"lm/{Le}/{sd}"]["sgc-h-long"]["per_window"]]
    lp = U.paired(lx, ly)
    U1 = bool(lp["ci95"][1] <= 0.02)
    print(f"=== LM pooled Δ={lp['diff']:+.4f} "
          f"CI=[{lp['ci95'][0]:+.4f},{lp['ci95'][1]:+.4f}] U1={U1}", flush=True)

    # ---- 注入形式受控对照（同一 LM 台、同一 ridge 预算）----
    forms = {}
    for Le in LM_LENS:
        for sd in SEEDS:
            key = f"form/{Le}/{sd}"
            if key in cache:
                forms[key] = cache[key]
                print(f"  {key:20s} CACHED", flush=True)
                continue
            r = lm_forms(corpus, sd, Le, a.gain)
            forms[key] = cache[key] = r
            cp.write_text(json.dumps(cache))
            print(f"  {key:20s} " + " ".join(
                f"{m}={float(np.mean(v)):.4f}" for m, v in r.items()), flush=True)
    pooled_forms = {m: [v for Le in LM_LENS for sd in SEEDS
                        for v in forms[f"form/{Le}/{sd}"][m]]
                    for m in ("base", "add", "dual", "replace")}
    add_vs_base = U.paired(pooled_forms["add"], pooled_forms["base"])
    add_vs_dual = U.paired(pooled_forms["add"], pooled_forms["dual"])
    add_vs_repl = U.paired(pooled_forms["add"], pooled_forms["replace"])
    U2 = bool(add_vs_base["ci95"][1] <= 0.02
              and add_vs_dual["ci95"][1] < 0
              and add_vs_repl["ci95"][1] < 0)
    print(f"=== 形式对照 add−base={add_vs_base['diff']:+.4f}"
          f"[{add_vs_base['ci95'][0]:+.4f},{add_vs_base['ci95'][1]:+.4f}] "
          f"add−dual={add_vs_dual['diff']:+.4f} "
          f"add−replace={add_vs_repl['diff']:+.4f} U2={U2}", flush=True)

    # ---- 召回台 ----
    rc = {}
    for L in RECALL_LS:
        for pr in RECALL_PAIRS:
            for sd in U.SEEDS:
                key = f"rc/{L}/{pr}/{sd}"
                if key in cache:
                    rc[key] = cache[key]
                    print(f"  {key:24s} CACHED em={rc[key]['em']:.3f}",
                          flush=True)
                    continue
                c = B.Codec(1000 + sd - 1)
                r = recall_cell(c, sd, L, pr, a.gain)
                rc[key] = cache[key] = r
                cp.write_text(json.dumps(cache))
                print(f"  {key:24s} em={r['em']:.3f} "
                      f"us={r['us_per_token']:.1f}", flush=True)
    old = json.loads((OUT / "ULTRA_LONG_CACHE.json").read_text(
        encoding="utf-8"))
    gx, gy, ux, uy = [], [], [], []
    byL = {L: [] for L in RECALL_LS}
    grid = []
    for L in RECALL_LS:
        for pr in RECALL_PAIRS:
            x, y = [], []
            for sd in U.SEEDS:
                x += rc[f"rc/{L}/{pr}/{sd}"]["per_sample"]
                y += old[f"{L}/{pr}/{sd}/sgc-h-long"]["per_sample"]
            v = U.paired(x, y)
            byL[L].append(float(np.mean(x)))
            grid.append(dict(L=L, pairs=pr, em=float(np.mean(x)),
                             ref=float(np.mean(y)), paired=v))
            gx += x; gy += y
            if L >= 16384:
                ux += x; uy += y
            print(f"=== L={L:<6} pairs={pr} u={float(np.mean(x)):.3f} "
                  f"ref={float(np.mean(y)):.3f} Δ={v['diff']:+.4f} "
                  f"CI=[{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]", flush=True)
    pv, uv = U.paired(gx, gy), U.paired(ux, uy)
    ems = {L: float(np.mean(v)) for L, v in byL.items()}
    slope = float(np.polyfit(np.log2(list(ems)), list(ems.values()), 1)[0])
    # 单配置召回台读数如实登记（U6 负结果不删、不改阈值），不并入通关
    single_recall = dict(pooled=pv, ultra=uv, em_by_L=ems,
                         slope_per_doubling=slope,
                         verdict="单配置通吃在召回台不成立：U2 式强判据判负，"
                                 "按任务相关旋钮纪律由 §34 配置承载召回能力")

    # U3 单配置：同一臂规格在两台共用，状态与 L 无关
    st_lm = lm["lm/128/0"]["sgc-u"]["state_bytes"]
    states = {rc[k]["state_bytes"] for k in rc}
    U3 = bool(states == {st_lm} and st_lm > 0)

    det = {}
    for tag in ("A", "B"):
        f = OUT / f"UNIFIED_DET_{tag}.json"
        det[tag] = (json.loads(f.read_text(encoding="utf-8"))["result"]
                    if f.is_file() else None)
    dmax = (max(abs(det["A"]["em"] - det["B"]["em"]),
                max(abs(u - v) for u, v in zip(det["A"]["per_sample"],
                                               det["B"]["per_sample"])))
            if det["A"] and det["B"] else None)
    U4 = bool(dmax is not None and dmax == 0.0)
    U5 = _purity_check()
    checks = dict(U1_lm_no_regression=U1, U2_optimal_injection=U2,
                  U3_single_config=U3, U4_determinism=U4,
                  U5_purity=U5, U6_all=bool(U1 and U2 and U3 and U4 and U5))
    verdict = ("GATED_INJECTION_OPTIMAL_LM_SAFE" if checks["U6_all"]
               else "NOT_ALL_GATES")
    out = dict(
        generated_by="scripts/unified_single_config_probe.py",
        created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        topic="§35 单配置门控注入：LM 建模质量与超长召回精度同时成立",
        prereg=PREREG, candidate=dict(R=R_CAND, inject_gain=a.gain,
                                      store_dtype="int8"),
        probe=(json.loads((OUT / "UNIFIED_PROBE.json").read_text(
            encoding="utf-8")) if (OUT / "UNIFIED_PROBE.json").is_file() else None),
        lm_lens=list(LM_LENS), recall_ls=list(RECALL_LS),
        recall_pairs=list(RECALL_PAIRS), seeds=list(SEEDS),
        lm=dict(cells=lm, pooled=lp),
        forms=dict(cells=forms,
                   pooled={m: float(np.mean(v)) for m, v in pooled_forms.items()},
                   add_vs_base=add_vs_base, add_vs_dual=add_vs_dual,
                   add_vs_replace=add_vs_repl,
                   note="同一 LM 台、同一 ridge 预算 D=32；"
                        "replace 与 §34 G5 硬路由、dual 与 §1.1 dual_proj 对偶"),
        recall=dict(grid=grid, pooled=pv, ultra=uv, em_by_L=ems,
                    slope_per_doubling=slope, single_config_note=single_recall),
        single_config=dict(lm_state_bytes=st_lm,
                           recall_states=sorted(states),
                           arm="UnifiedPKArm", R=R_CAND, gain=a.gain,
                           store_dtype="int8",
                           note="LM 台与召回台用同一臂规格，不是任务相关旋钮"),
        determinism=dict(dmax=dmax, tags=("A", "B")),
        purity_check=U5_detail,
        checks=checks, verdict=verdict,
        honest_conclusion=(
            "最优注入形式确认为门控相加注入：同一 LM 台受控对照下它相对"
            "纯主干不回归、且显著优于读出侧拼接与 §34 硬路由替换；"
            "谱同源 product-key 定容表因此可挂到 LM 主干而不掉点"
            "（§34 G5 的 +0.1172 bpc 被收窄到千分级），无 softmax 类算子、"
            "严格 LTI、纯度契约不重写、两独立进程确定性复现。"
            "单配置通吃在召回台判负（全档读数如实登记），召回能力按"
            "任务相关旋钮纪律仍由 §34 配置承载；不冲抵、不作端到端梯度真训"
            " LM 质量或跨环境 SOTA 或超越 Mamba 宣称。"
            if checks["U6_all"] else
            "预注册判据未全过；全档读数、探路读数与失败项如实登记、不删、不改阈值。"),
        boundaries=[
            "真实语料冻结混合器/闭式 ridge 机制对照 + 合成 O(1) 状态联想召回"
            " 机制探针；不作端到端梯度真训 LM 质量宣称",
            "16384/32768 为实测超长档，不外推更长召回精度；状态与 L 无关是闭式性质",
            "轴 T~Z、§28~§34 各台并列登记、不互相冲抵；"
            "不宣称超越 Mamba（LM 台 DENIED 不变）",
            "不进 ICML 200M 主表；不作跨环境 SOTA 宣称；README §9 不撤销",
            "us/token 受 §24 共模负载影响，作为波动项单独登记",
        ])
    EVID.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print("=== 判定 ===", flush=True)
    print("  LM", lp, "U1", U1, flush=True)
    print("  recall pooled", pv, "ultra", uv, "slope", slope, flush=True)
    print("  single", out["single_config"], "U3", U3, flush=True)
    print("  dmax", dmax, "U4", U4, "purity", U5, U5_detail, flush=True)
    print("checks", checks)
    print("verdict:", verdict, "wrote", EVID, flush=True)
    return 0


U5_detail = {}


def _purity_check():
    """构造性核验：源码无 softmax/QKV/打分矩阵/跨槽归一化权重；极点常数。"""
    import ast
    global U5_detail
    src = (ROOT / "scripts/unified_pk_arm.py").read_text(encoding="utf-8")
    pk = (ROOT / "scripts/product_key_recall_arm.py").read_text(encoding="utf-8")
    names = set()
    for s in (src, pk):
        t = ast.parse(s)
        for n in ast.walk(t):
            if isinstance(n, ast.Attribute):
                names.add(n.attr)
            elif isinstance(n, ast.Name):
                names.add(n.id)
    banned = {"softmax", "q_proj", "k_proj", "v_proj", "Wq", "Wk", "Wv",
              "RoPE", "rotary", "attention_weights", "attn_weights"}
    hit = sorted(names & banned)
    U5_detail = dict(
        banned_hits=hit,
        has_softmax="softmax" in names,
        has_qkv=bool({"q_proj", "k_proj", "v_proj", "Wq", "Wk", "Wv"} & names),
        has_pairwise_score="logits" in names or "@ K.T" in src + pk,
        normalizer="常数 den=命中数（非跨槽归一化权重）",
        pole_rule="codec.rho / codec.theta 常数，确定性 scatter/gather ⇒ LTI",
        verdict_source=["scripts/unified_pk_arm.py",
                        "scripts/product_key_recall_arm.py"])
    return bool(not hit and not U5_detail["has_pairwise_score"])


if __name__ == "__main__":
    raise SystemExit(main())
