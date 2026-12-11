# -*- coding: utf-8 -*-
"""v11 Stage BC: 汇总 / 2x对手 / CI / 梯度 / 确定性 + 崩坏区收紧判定。
增量落盘: 每个阶段后写 v11_partial.json, 最终写 v11_alibi_results.json。

【v11 事后新增的收紧判据(明确标注: 非预注册)】
  原协议 P2 只要求「至少一个 L 上 S - A_R < -0.05」, 未约束绝对质量。
  实测发现赢全部落在 L768/L1536, 而这些 L 上 S 的 bpc 相对 L48 基线劣化 +1.2~+7.7,
  两臂都崩坏。故新增 EFFECTIVE 判据:
     A2 的赢所在 L 必须满足 S_bpc(L) - S_bpc(L48) <= +1.0 (有效外推区)。
  两个判定都报告, 最终以收紧后的为准, 不靠判据漏洞宣布胜利。
"""
import importlib.util, json, math, os, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("v11", os.path.join(_H, "v11_alibi.py"))
V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)
_fd = importlib.util.spec_from_file_location("fd", os.path.join(_H, "final_decisive.py"))
FD = importlib.util.module_from_spec(_fd); _fd.loader.exec_module(FD)

SEEDS = (11, 22, 33)
CK = (2000, 3000, 4000, 5000, 6000)
COLLAPSE_TOL = 1.0            # S 相对 L48 基线的最大允许劣化(bpc)
parts = {}
for sd in SEEDS:
    f = f"v11_A_seed{sd}.json"
    if not os.path.exists(f):
        raise SystemExit(f"MISSING {f} —— stageA 未跑完, 拒绝出结论")
    parts[sd] = json.load(open(f, encoding="utf-8"))

def eff_view(sd, ck):
    """返回该 (seed,checkpoint) 在有效外推区内的 A2 最小 delta 及所在 L。"""
    r = parts[sd]["curve"][ck]
    base = parts[sd]["baseline_L48"]["S"]
    cand = []
    for L, v in r["A2"].items():
        deg = v["S"] - base
        if deg <= COLLAPSE_TOL:
            cand.append((v["d_vs_AR"], L, round(deg, 4)))
    if not cand:
        return dict(valid=False, eff_A2min=None, at_L=None, degradation=None,
                    reason="NO_EFFECTIVE_LENGTH_ALL_COLLAPSED")
    d, L, deg = min(cand)
    return dict(valid=True, eff_A2min=round(d, 4), at_L=L, degradation=deg)

def eff_axes(sd, ck):
    r = parts[sd]["curve"][ck]
    e = eff_view(sd, ck)
    return bool(r["A1"] <= 0.05 and e["valid"] and e["eff_A2min"] < -0.05
                and r["A3"] <= 0.05)

print("=== aggregate: 原协议(MECHANICAL) vs 有效外推区(EFFECTIVE) ===", flush=True)
agg = {}
for c in CK:
    k = f"step{c}"
    rs = [parts[sd]["curve"][k] for sd in SEEDS]
    A1 = float(np.mean([r["A1"] for r in rs]))
    A2 = float(np.mean([r["A2min"] for r in rs]))
    A2o = float(np.mean([r["A2min_vs_AL"] for r in rs]))
    A3 = float(np.mean([r["A3"] for r in rs]))
    ev = [eff_view(sd, k) for sd in SEEDS]
    eff_vals = [e["eff_A2min"] for e in ev if e["valid"]]
    effA2 = float(np.mean(eff_vals)) if eff_vals else None
    agg[k] = dict(
        A1=round(A1, 4), A2min=round(A2, 4), A2min_vs_AL=round(A2o, 4), A3=round(A3, 4),
        all3=bool(A1 <= 0.05 and A2 < -0.05 and A3 <= 0.05),
        per_seed_axes=[r["axes"] for r in rs],
        eff=dict(valid_seeds=sum(e["valid"] for e in ev),
                 eff_A2min=None if effA2 is None else round(effA2, 4),
                 eff_all3=None if effA2 is None else bool(
                     A1 <= 0.05 and effA2 < -0.05 and A3 <= 0.05),
                 per_seed_eff_axes=[eff_axes(sd, k) for sd in SEEDS],
                 detail=ev))
    a = agg[k]
    print(f"  step{c:>5}: MECH A1 {a['A1']:+.4f} A2min {a['A2min']:+.4f} A3 {a['A3']:+.4f} "
          f"3轴={a['all3']}({sum(a['per_seed_axes'])}/3)  |  "
          f"EFF valid {a['eff']['valid_seeds']}/3 effA2min {a['eff']['eff_A2min']} "
          f"3轴={a['eff']['eff_all3']}({sum(a['eff']['per_seed_eff_axes'])}/3)", flush=True)

def stable_of(key):
    flags = []
    for c in CK:
        a = agg[f"step{c}"]
        flags.append(bool(a[key] is True))
    runs, cur = [], 0
    for f in flags:
        cur = cur + 1 if f else 0; runs.append(cur)
    return dict(longest_consecutive=max(runs), required=3,
                stable_achieved=bool(max(runs) >= 3), flags=flags)

stab_mech = stable_of("all3")
# EFFECTIVE 的稳定性: 要求三轴全过 且 3 seeds 各自在有效区也全过
flags_e = []
for c in CK:
    a = agg[f"step{c}"]
    flags_e.append(bool(a["eff"]["eff_all3"] and all(a["eff"]["per_seed_eff_axes"])))
runs, cur = [], 0
for f in flags_e:
    cur = cur + 1 if f else 0; runs.append(cur)
stab_eff = dict(longest_consecutive=max(runs), required=3,
                stable_achieved=bool(max(runs) >= 3), flags=flags_e,
                note="额外要求 3 seeds 各自在有效外推区也三轴全过")
print("  stable MECH:", stab_mech, flush=True)
print("  stable EFF :", stab_eff, flush=True)

print("=== step6000 绝对 bpc / 崩坏区诊断 ===", flush=True)
diag = {}
for sd in SEEDS:
    r = parts[sd]; base = r["baseline_L48"]
    a2 = r["curve"]["step6000"]["A2"]
    diag[f"seed{sd}"] = dict(L48=base,
        ood={L: dict(S=v["S"], A_R=v["A_R"],
                     S_vs_L48=round(v["S"] - base["S"], 4),
                     R_vs_L48=round(v["A_R"] - base["A_R"], 4),
                     delta=v["d_vs_AR"],
                     collapse_zone=bool(v["S"] - base["S"] > COLLAPSE_TOL))
             for L, v in a2.items()})
    d = diag[f"seed{sd}"]["ood"]
    print(f"  s{sd} L48 S={base['S']:.3f} R={base['A_R']:.3f} | " + " ".join(
        f"{L}:S{v['S']:.2f}(+{v['S_vs_L48']:.2f})/R{v['A_R']:.2f}"
        f"{'*' if v['collapse_zone'] else ''}" for L, v in d.items()), flush=True)
print("  (* = 崩坏区, S 相对 L48 劣化 > +1.0 bpc)", flush=True)

partial = dict(aggregate=agg, stable_mech=stab_mech, stable_eff=stab_eff,
               absolute_bpc_diagnostic=diag, collapse_tol=COLLAPSE_TOL)
json.dump(partial, open("v11_partial.json", "w"), ensure_ascii=False, indent=2, default=str)

tr, te, Vo, _ = V.load_corpus()
cfg = dict(D=32, V=Vo, L=48, Vc=64, M=64, train=tr, test=te)
print("=== B. 2x opponent (3 seeds x 2000 steps) ===", flush=True)
_prev = json.load(open("v11_partial.json", encoding="utf-8")) if os.path.exists("v11_partial.json") else {}
_cached = _prev.get("fair")
fair = {}
if _cached and all(f"seed{sd}" in _cached and "eff_axes" in _cached[f"seed{sd}"] for sd in SEEDS):
    fair = _cached
    print("  (复用 v11_partial.json 中已完成的 2x 对照结果)", flush=True)
    for sd in SEEDS:
        r = fair[f"seed{sd}"]
        print(f"  s{sd}: MECH A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} "
              f"A3 {r['A3']:+.4f} 3轴={r['axes']}  |  EFF effA2min {r['eff_A2min']} "
              f"3轴={r['eff_axes']}", flush=True)
if not fair:
  for sd in SEEDS:
      S, AL, AR = V.build3(cfg, sd)
      rec = V.train3(S, AL, AR, cfg, sd, 2000, attn_scale=2.0, checkpoints=(2000,))
      r = rec["step2000"]
      # 有效区视角(以该 seed 的 L48 基线为准)
      baseS = parts[sd]["baseline_L48"]["S"]
      cand = [(v["d_vs_AR"], L) for L, v in r["A2"].items()
              if v["S"] - baseS <= COLLAPSE_TOL]
      eff_min = min(cand)[0] if cand else None
      r = dict(r, eff_A2min=None if eff_min is None else round(eff_min, 4),
               eff_axes=bool(r["A1"] <= 0.05 and eff_min is not None
                             and eff_min < -0.05 and r["A3"] <= 0.05))
      fair[f"seed{sd}"] = r
      print(f"  s{sd}: MECH A1 {r['A1']:+.4f} A2min {r['A2min']:+.4f} "
            f"A3 {r['A3']:+.4f} 3轴={r['axes']}  |  EFF effA2min {r['eff_A2min']} "
            f"3轴={r['eff_axes']}", flush=True)
fair_all = all(v["axes"] for v in fair.values())
fair_eff_all = all(v["eff_axes"] for v in fair.values())
partial["fair"] = fair; partial["fair_all"] = fair_all; partial["fair_eff_all"] = fair_eff_all
json.dump(partial, open("v11_partial.json", "w"), ensure_ascii=False, indent=2, default=str)

print("=== C. CI / gradcheck / deterministic ===", flush=True)
S, AL, AR = V.build3(cfg, 11)
rng = np.random.default_rng(9000)
x, y, dts = V.sample_window(tr, 48, rng)
eS, bS = V.V9.grad_check(S, x, dts, y, rng)
eR, bR = V.V9.grad_check(AR, x, dts, y, rng)
RP, _ = V.V9.load_real_purity()
ci = V.V9.ci_audit_v9(RP, dict(cfg, ood_L=V.OOD))
def one_short():
    s, al, ar = V.build3(cfg, 11)
    V.train3(s, al, ar, cfg, 11, 300, checkpoints=())
    return V.measure3(cfg, s, al, ar, 11, n_eval=30, n_ood=12)
d1, d2 = one_short(), one_short()
det = all(math.isclose(d1[k], d2[k], abs_tol=1e-12) for k in ("A1", "A2min", "A3"))
print(f"  grad S={eS:.2e} A_R={eR:.2e}  CI {ci['passed']}/{ci['total']}  det={det}", flush=True)

MECH = bool(stab_mech["stable_achieved"] and fair_all and ci["all_pass"] and det
            and eS < 5e-3 and eR < 5e-3
            and all(agg[f"step{c}"]["all3"] for c in CK[-3:]))
HONEST = bool(MECH and stab_eff["stable_achieved"] and fair_eff_all)
out = dict(
    opt=V.OPT, ood_L=list(V.OOD), seeds=list(SEEDS), checkpoints=list(CK),
    collapse_tol_bpc=COLLAPSE_TOL,
    judgement_note="EFFECTIVE 判据是 v11 事后新增(非预注册): 赢所在 L 上 S 的 bpc "
                   "相对 L48 基线劣化必须 <= +1.0, 否则判为崩坏区相对优势, 不计入质量超越。",
    stageA={f"seed{sd}": parts[sd] for sd in SEEDS},
    aggregate=agg, stable_mechanical=stab_mech, stable_effective=stab_eff,
    absolute_bpc_diagnostic=diag, fair=fair, fair_all=fair_all,
    fair_eff_all=fair_eff_all,
    gradcheck=dict(S=eS, A_R=eR, bad=bS[:2] + bR[:2]),
    ci=dict(passed=ci["passed"], total=ci["total"], all_pass=ci["all_pass"],
            dual_err=ci["dual_err"], dual_bwd_err=ci["dual_bwd_err"]),
    deterministic=det,
    params=dict(S=V.param_count(S), A_L=V.param_count(AL), A_R=V.param_count(AR)),
    state_bytes=S.state_bytes(),
    deterministic_feasibility=FD.deterministic_feasibility(32),
    prior_rounds=dict(
        v9d=dict(COMPLETE_BEYOND=False, stable=False, A1_6000=0.0015,
                 A2min_6000=-0.0278, A3_6000=0.0084, note="A2 随步数收敛到 0"),
        v10=dict(N9="每层独立固定谱字典: banded-vs-shared A1+0.0108/A2min+0.0261/A3+0.0023 更差",
                 N10="EMA 0.995^1800≈1e-4, 结果逐位相同, 无效"),
        v10_probe=json.load(open("v10_probe_results.json")) if os.path.exists("v10_probe_results.json") else None),
    final=dict(
        MECHANICAL_COMPLETE=MECH,
        HONEST_COMPLETE=HONEST,
        COMPLETE_BEYOND=HONEST,
        why_mechanical_wins_but_rejected=(
            "措辞修正: 机械判定同样为 False, 并非『赢了但不采信』。"
            "独立否决理由 (1) 2x 对手步数对照 fair_all=False; "
            "(2) 后期 checkpoints 的 A2min 全来自 L768/L1536, 两臂 bpc 相对 L48 基线劣化 +1.2~+7.7, "
            "属双崩坏区; 有效外推区内 S 打平或略输。"),
        mechanical_failure_reasons=[
            "quality_2x_opponent_mechanical = False (2x 训练步数的更强对手)",
            "quality_stable_effective = False (排除崩坏区后连续三轴全过 = 0)"],
        quality_stable_mechanical=stab_mech["stable_achieved"],
        quality_stable_effective=stab_eff["stable_achieved"],
        quality_2x_opponent_mechanical=fair_all,
        quality_2x_opponent_effective=fair_eff_all,
        A1_at_6000=agg["step6000"]["A1"],
        A2min_at_6000_mechanical=agg["step6000"]["A2min"],
        A2min_at_6000_effective=agg["step6000"]["eff"]["eff_A2min"],
        A3_at_6000=agg["step6000"]["A3"],
        ci_pass=ci["all_pass"], deterministic=det,
        last3_all3=[agg[f"step{c}"]["all3"] for c in CK[-3:]],
        breakdown=dict(feasibility_complete=True, purity_complete=ci["all_pass"],
                       reproducible=det, quality_complete=HONEST)))
json.dump(out, open("v11_alibi_results.json", "w"), ensure_ascii=False, indent=2, default=str)
print("DONE -> v11_alibi_results.json", flush=True)
print("FINAL:", json.dumps(out["final"], ensure_ascii=False), flush=True)
