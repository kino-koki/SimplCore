# -*- coding: utf-8 -*-
"""v11 Stage A: 单 seed 曲线, 跑完立刻落盘(抗会话中断)。
用法: python v11_stageA.py 11 | 22 | 33
输出: v11_A_seed<SD>.json  —— 含 5 个 checkpoint 的 delta 与绝对 bpc。
"""
import importlib.util, json, os, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
_H = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("v11", os.path.join(_H, "v11_alibi.py"))
V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)

sd = int(sys.argv[1])
CK = (2000, 3000, 4000, 5000, 6000)
tr, te, Vo, _ = V.load_corpus()
cfg = dict(D=32, V=Vo, L=48, Vc=64, M=64, train=tr, test=te)

# 同分布 L=48 的绝对 bpc 基线(用于判断 OOD 是否处于「双方崩坏区」)
def base_bpc(a, seed, n=120):
    return V._bpc(a, te, 48, seed, n)

S, AL, AR = V.build3(cfg, sd)
rec = V.train3(S, AL, AR, cfg, sd, 6000, checkpoints=CK)
baseline = dict(S=round(base_bpc(S, 7000 + sd), 4),
                A_L=round(base_bpc(AL, 7000 + sd), 4),
                A_R=round(base_bpc(AR, 7000 + sd), 4))
out = dict(seed=sd, checkpoints=list(CK), ood_L=list(V.OOD),
           opt=V.OPT, curve=rec, baseline_L48=baseline,
           params=dict(S=V.param_count(S), A_L=V.param_count(AL), A_R=V.param_count(AR)),
           state_bytes=S.state_bytes())
json.dump(out, open(f"v11_A_seed{sd}.json", "w"), ensure_ascii=False, indent=2, default=str)
print(f"  [seed {sd}] baseline L48 {baseline}", flush=True)
for k, r in rec.items():
    a2 = r["A2"]
    print(f"    {k}: A1 {r['A1']:+.4f}  A2min {r['A2min']:+.4f}  A3 {r['A3']:+.4f}  "
          f"axes={r['axes']}  |  " + " ".join(
              f"{L}:S{a2[L]['S']:.2f}/R{a2[L]['A_R']:.2f}" for L in a2), flush=True)
print(f"  -> v11_A_seed{sd}.json", flush=True)
