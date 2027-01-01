#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯度预算合同：产物前固定判据的只读自证（不训练、不写实验结果）。

判据数值与 PREREG.md §4 一一对应；读 RESULTS.json 复算 C1–C5，
输出 CHECK.json，任一闸 FAIL 则退出码非 0。

    python3 check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('pb_boot', str(HERE / 'purity_budget_bench.py'))
PB = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PB)

# ---- 判据（产物前固定，与 PREREG.md §4 一致） ----
C3_MAX_RATIO = 3.0        # us_per_token(C) ≤ 3 × us_per_token(A)
C4_MAX_BPC = 0.05         # bpc(C) − bpc(A) 的 CI95 上界 ≤ +0.05
C2_MAX_STATE = 2.5        # state_bytes(B/C) ≤ 2.5 × A


def paired(pairs_a, pairs_b):
    return np.asarray(pairs_b, np.float64) - np.asarray(pairs_a, np.float64)


def gather(res, key, field):
    return [x for row in res[key]
            for x in row['arms'][field]['per_item' if key == 'recall' else 'per_window']]


def main():
    R = json.loads((HERE / 'RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}

    # ---- C1 能力：召回配对 bootstrap ----
    a = gather(R, 'recall', 'p0-sgc')
    c = gather(R, 'recall', 'p1-spectral-delta')
    b = gather(R, 'recall', 'p1-delta')
    dC, dB = paired(a, c), paired(a, b)
    loC, _ = PB.boot_ci(dC)
    loB, _ = PB.boot_ci(dB)
    gates['C1'] = bool(loC > 0 and dB.mean() >= 0 and loB >= -0.05)
    detail['C1'] = dict(em_A=round(float(np.mean(a)), 4),
                        em_B=round(float(np.mean(b)), 4),
                        em_C=round(float(np.mean(c)), 4),
                        diff_C_minus_A=round(float(dC.mean()), 4),
                        ci95_C=list(PB.boot_ci(dC)),
                        diff_B_minus_A=round(float(dB.mean()), 4),
                        ci95_B=list(PB.boot_ci(dB)),
                        n_paired=len(dC),
                        per_cell=[{'L': row['L'], 'pairs': row['pairs'],
                                   'ci95_C': row['arms']['p1-spectral-delta']['ci95'],
                                   'diff_C': row['arms']['p1-spectral-delta']['diff_vs_p0']}
                                  for row in R['recall']])

    # ---- C2 便宜（状态）：≤2.5×A 且与 L 无关 ----
    st = {k: [row['arms'][k]['state_bytes'] for row in R['recall']]
          for k in ('p0-sgc', 'p1-delta', 'p1-spectral-delta', 'p3-softmax')}
    stA, stB, stC = st['p0-sgc'][0], st['p1-delta'][0], st['p1-spectral-delta'][0]
    o1 = len(set(st['p0-sgc'])) == 1 and len(set(st['p1-delta'])) == 1 \
        and len(set(st['p1-spectral-delta'])) == 1
    gates['C2'] = bool(stB == stC <= C2_MAX_STATE * stA and o1)
    detail['C2'] = dict(state_A=stA, state_B=stB, state_C=stC,
                        ratio=round(stC / stA, 3), max_ratio=C2_MAX_STATE,
                        constant_over_L=o1,
                        state_D_by_L=dict(zip([r['L'] for r in R['recall']],
                                              st['p3-softmax'])),
                        note='D 臂 KV cache 随 L 增长，如实登记、不计入 O(1) 档')

    # ---- C3 便宜（吞吐）：台内 us/token 倍数 ----
    def mean_us(sec, arm):
        return float(np.mean([row['arms'][arm]['us_per_token'] for row in R[sec]]))
    uA, uC = mean_us('recall', 'p0-sgc'), mean_us('recall', 'p1-spectral-delta')
    gates['C3'] = bool(uC <= C3_MAX_RATIO * uA)
    detail['C3'] = dict(us_A=round(uA, 2), us_C=round(uC, 2),
                        ratio=round(uC / uA, 3), max_ratio=C3_MAX_RATIO,
                        note='台内相对成本，不等于真机/GPU 跑分')

    # ---- C4 质量不劣化：bpc 配对 CI 上界 ----
    qa = gather(R, 'quality', 'p0-sgc')
    qc = gather(R, 'quality', 'p1-spectral-delta')
    dQ = paired(qa, qc)
    _, hiQ = PB.boot_ci(dQ)
    gates['C4'] = bool(hiQ <= C4_MAX_BPC)
    detail['C4'] = dict(bpc_A=round(float(np.mean(qa)), 4),
                        bpc_C=round(float(np.mean(qc)), 4),
                        diff_C_minus_A=round(float(dQ.mean()), 4),
                        ci95=list(PB.boot_ci(dQ)), max_upper=C4_MAX_BPC,
                        n_paired=len(dQ))

    # ---- C5 纯度守卫：AST + 分档台账 ----
    src = (HERE / 'purity_budget_bench.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    def ids(name):
        return {x.id for x in ast.walk(cls[name]) if isinstance(x, ast.Name)} | \
               {x.attr for x in ast.walk(cls[name]) if isinstance(x, ast.Attribute)}
    p1_ids = ids('HashAddressLayer')
    p3_ids = ids('SoftmaxLayer')
    no_softmax_p1 = not any('softmax' in str(i).lower() for i in p1_ids)
    has_softmax_p3 = any('softmax' in str(i).lower() or i == 'exp' for i in p3_ids)
    no_ll_matrix = '(L, L)' not in src and 'np.zeros((L' not in src
    tiers = R['purity']
    ledger_ok = (tiers['p0-sgc']['tier'] == 'P0'
                 and tiers['p1-delta']['tier'] == 'P1'
                 and tiers['p1-spectral-delta']['tier'] == 'P1'
                 and tiers['p3-softmax']['tier'] == 'P3'
                 and tiers['p1-delta']['paired_score_layers'] == 1
                 and tiers['p1-delta']['softmax_layers'] == 0)
    gates['C5'] = bool(no_softmax_p1 and has_softmax_p3 and no_ll_matrix and ledger_ok)
    detail['C5'] = dict(p1_no_softmax=no_softmax_p1, p3_has_softmax=has_softmax_p3,
                        no_LxL_score_matrix=no_ll_matrix, ledger_ok=ledger_ok,
                        purity_ledger=tiers,
                        paired_score_share='1/4 层（层占比 25%），状态倍数见 C2')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(generated_by='experiments/purity_budget/check.py',
               prereg='PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               gates=gates, detail=detail, verdict=verdict,
               boundaries=R['boundaries'])
    (HERE / 'CHECK.json').write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'PURITY_BUDGET_CHECK {verdict} -> CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
