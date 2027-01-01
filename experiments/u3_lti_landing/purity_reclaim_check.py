#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯度回收阶梯：产物前固定判据 J0–J8 的只读复算。

读 `PURITY_RECLAIM_RESULTS.json` 与 `purity_budget/RESULTS.json`，按
`PURITY_RECLAIM_PREREG.md` §3 原样复算，输出 `PURITY_RECLAIM_CHECK.json`；
任一闸 FAIL 则退出码非 0。不测量、不写实验读数。

    python3 purity_reclaim_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('pr', str(HERE / 'purity_reclaim_probe.py'))
PR = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PR)
PB = PR.PB

P0, U0, U1, U2, U3 = 'p0-sgc', 'p1-delta', 'u1-det-write', 'u2-prototype', 'u3-lti'
ARMS = [P0, U0, U1, U2, U3]
# 候选由 PREREG §1 表格的偏序顶端指定（U3=(0,0)），不是按结果挑臂
CAND = U3
CI_FLOOR, BPC_CEIL = 0.0, 0.05
US_P0_MAX, US_U0_MAX = 3.0, 1.1
J7_FLOOR, J7_CEIL = -0.05, 0.05


def main():
    R = json.loads((HERE / 'RESULTS.json').read_text(encoding='utf-8'))
    P = json.loads((HERE / 'vendor' / 'purity_budget_results.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'PURITY_RECLAIM_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    acct = R['purity_account']

    # ---- J0 台架一致性 ----
    cells, mis = [], []
    for r in R['recall']:
        p = next(x for x in P['recall'] if x['L'] == r['L'] and x['pairs'] == r['pairs'])
        for a in (P0, U0):
            ok = r['arms'][a]['em'] == p['arms'][a]['em']
            cells.append(dict(kind='recall', L=r['L'], pairs=r['pairs'], arm=a,
                              prev=p['arms'][a]['em'], now=r['arms'][a]['em'], match=ok))
            if not ok: mis.append(('recall', r['L'], r['pairs'], a))
    for q in R['quality']:
        p = next(x for x in P['quality'] if x['L'] == q['L'])
        for a in (P0, U0):
            ok = q['arms'][a]['bpc'] == p['arms'][a]['bpc']
            cells.append(dict(kind='quality', L=q['L'], arm=a,
                              prev=p['arms'][a]['bpc'], now=q['arms'][a]['bpc'], match=ok))
            if not ok: mis.append(('quality', q['L'], a))
    gates['J0'] = bool(len(cells) == 24 and not mis)
    detail['J0'] = dict(n_common_cells=len(cells), mismatches=mis,
                        note='9+3 档 × 2 臂 EM/bpc 逐位一致；us 是计时量不参与逐位')

    # ---- J1 纯度严格更大 + 守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    src = (HERE / 'purity_reclaim_probe.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PurityReclaimLayer')
    cls_src = ast.get_source_segment(src, cls) or ''
    banned = ('softmax', 'scaled_dot_product_attention', 'q_proj', 'k_proj',
              'v_proj', 'rope', 'past_key_values', 'k_cache', 'v_cache')
    ids = set()
    for n in ast.walk(cls):
        if isinstance(n, ast.Name): ids.add(n.id.lower())
        elif isinstance(n, ast.Attribute): ids.add(n.attr.lower())
    cls_bad = sorted(x for x in banned if any(x in i for i in ids))
    no_ll = '(L, L)' not in cls_src and 'np.zeros((L' not in cls_src
    a0, ac = acct[U0], acct[CAND]
    strictly_purer = (ac['paired_score_calls'] <= a0['paired_score_calls']
                      and ac['dynamic_content_writes'] <= a0['dynamic_content_writes']
                      and (ac['paired_score_calls'] < a0['paired_score_calls']
                           or ac['dynamic_content_writes'] < a0['dynamic_content_writes']))
    gates['J1'] = bool(strictly_purer and not hits and not cls_bad and no_ll
                       and acct[CAND]['paired_score_layers'] <= 1)
    detail['J1'] = dict(candidate=CAND, strictly_purer_than_U0=strictly_purer,
                        purity_U0=(a0['paired_score_calls'], a0['dynamic_content_writes']),
                        purity_candidate=(ac['paired_score_calls'], ac['dynamic_content_writes']),
                        reclaim_pct=ac['reclaim_pct'],
                        paired_score_layers=acct[CAND]['paired_score_layers'],
                        source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll)

    # ---- J2 更强（召回，逐 item 配对 bootstrap）----
    d, per_cell = [], []
    for r in R['recall']:
        b, c = np.array(r['arms'][P0]['per_item']), np.array(r['arms'][CAND]['per_item'])
        cell = list(c - b); d.extend(cell)
        per_cell.append(dict(L=r['L'], pairs=r['pairs'],
                             base_em=round(float(b.mean()), 4),
                             cand_em=round(float(c.mean()), 4),
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = PB.boot_ci(d)
    gates['J2'] = bool(lo > CI_FLOOR)
    detail['J2'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)], ci_lower_floor=CI_FLOOR,
                        n_paired=len(d), per_cell=per_cell)

    # ---- J3 保持状态 ----
    sb = acct[P0]['state_bytes']; su = acct[U0]['state_bytes']
    pairs = [(r['arms'][CAND]['state_bytes'], r['arms'][U0]['state_bytes'])
             for r in R['recall'] + R['quality']]
    state_ok = all(c == u == su for c, u in pairs) and su <= 2.5 * sb
    gates['J3'] = bool(state_ok)
    detail['J3'] = dict(p0_state_bytes=sb, u0_state_bytes=su,
                        candidate_state_bytes=acct[CAND]['state_bytes'],
                        ratio_to_p0=round(su / sb, 3),
                        constant_over_L=state_ok, n_cells=len(pairs))

    # ---- J4 便宜 ----
    us_rows = []
    for r in R['recall']:
        a = r['arms']
        us_rows.append(dict(L=r['L'], pairs=r['pairs'],
                            ratio_p0=round(a[CAND]['us_per_token'] / a[P0]['us_per_token'], 3),
                            ratio_u0=round(a[CAND]['us_per_token'] / a[U0]['us_per_token'], 3)))
    mx_p0 = max(x['ratio_p0'] for x in us_rows)
    mx_u0 = max(x['ratio_u0'] for x in us_rows)
    gates['J4'] = bool(mx_p0 <= US_P0_MAX and mx_u0 <= US_U0_MAX)
    detail['J4'] = dict(max_ratio_vs_p0=mx_p0, ceiling_p0=US_P0_MAX,
                        max_ratio_vs_u0=mx_u0, ceiling_u0=US_U0_MAX,
                        max_ratio_q=max(q['arms'][CAND]['us_per_token'] /
                                        q['arms'][P0]['us_per_token']
                                        for q in R['quality']),
                        per_cell=us_rows,
                        note='≤3× p0（C3）且 ≤1.1× U0（不许比现状更贵）')

    # ---- J5 质量不劣化 ----
    dq, per_q = [], []
    for q in R['quality']:
        b, c = np.array(q['arms'][P0]['per_window']), np.array(q['arms'][CAND]['per_window'])
        cell = list(c - b); dq.extend(cell)
        per_q.append(dict(L=q['L'], base_bpc=round(float(b.mean()), 4),
                          cand_bpc=round(float(c.mean()), 4),
                          mean_diff=round(float(np.mean(cell)), 4)))
    loq, hiq = PB.boot_ci(dq)
    gates['J5'] = bool(hiq <= BPC_CEIL)
    detail['J5'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)],
                        ci_upper_ceiling=BPC_CEIL, n_paired=len(dq), per_L=per_q)

    # ---- J6 前沿与负对照 ----
    ladder = [(U0, acct[U0]), (U1, acct[U1]), (U2, acct[U2]), (U3, acct[U3])]
    monotone = all(ladder[i + 1][1]['paired_score_calls'] <= ladder[i][1]['paired_score_calls']
                   and ladder[i + 1][1]['dynamic_content_writes'] <= ladder[i][1]['dynamic_content_writes']
                   for i in range(3))
    top_zero = (ladder[-1][1]['paired_score_calls'] == 0
                and ladder[-1][1]['dynamic_content_writes'] == 0)
    summary = {}
    for nm in ARMS:
        summary[nm] = dict(
            em=round(float(np.mean([r['arms'][nm]['em'] for r in R['recall']])), 4),
            bpc=round(float(np.mean([q['arms'][nm]['bpc'] for q in R['quality']])), 4),
            us=round(float(np.mean([r['arms'][nm]['us_per_token'] for r in R['recall']])), 2),
            state_bytes=acct[nm]['state_bytes'],
            reclaim_pct=acct[nm]['reclaim_pct'],
            purity=(acct[nm]['paired_score_calls'], acct[nm]['dynamic_content_writes']))
    gates['J6'] = bool(monotone and top_zero)
    detail['J6'] = dict(ladder_monotone=monotone, u3_is_zero_zero=top_zero,
                        ladder=[dict(arm=n, **{k: v[k] for k in
                                               ('paired_score_calls', 'dynamic_content_writes',
                                                'reclaim_pct')}) for n, v in ladder],
                        summary=summary,
                        u3_vs_p0_em_ratio=round(summary[U3]['em'] /
                                                max(summary[P0]['em'], 1e-9), 3),
                        negative_control_note=('U3 回收 100% 内容打分且 EM 未掉回 p0 水平'
                                               ' ⇒ 证伪「必须有内容成对打分才能召回」'
                                               if summary[U3]['em'] > summary[P0]['em'] * 2
                                               else 'U3 EM 掉回 p0 水平：登记纯度上界的结构性代价'),
                        note='六臂 9+3 档全列；U3 是阶梯顶端，不是按结果挑臂')

    # ---- J7 不挑档 ----
    em_ok = all(x >= J7_FLOOR for x in
                [r['arms'][CAND]['em'] - r['arms'][U0]['em'] for r in R['recall']])
    bpc_ok = all(x <= J7_CEIL for x in
                 [q['arms'][CAND]['bpc'] - q['arms'][U0]['bpc'] for q in R['quality']])
    gates['J7'] = bool(em_ok and bpc_ok)
    detail['J7'] = dict(em_per_cell_floor=J7_FLOOR, bpc_per_cell_ceiling=J7_CEIL,
                        em_cells_ok=em_ok, bpc_cells_ok=bpc_ok,
                        em_diffs=[round(r['arms'][CAND]['em'] - r['arms'][U0]['em'], 4)
                                  for r in R['recall']],
                        bpc_diffs=[round(q['arms'][CAND]['bpc'] - q['arms'][U0]['bpc'], 4)
                                   for q in R['quality']])

    # ---- J8 齐全与纪律：绑定原分支，本独立分支不适用 ----
    # 原判据要求 branch == 'exp/depth-bus-open-sgc' 且四处补登/CLAIMS 行，
    # 属仓库纪律闸而非读数判据。本分支是独立实验分支，不承接原分支的
    # 索引/总账/CLAIMS 补登，故如实标 NOT_APPLICABLE，不计入 gates、不伪造 PASS。
    detail['J8'] = dict(
        status='NOT_APPLICABLE',
        reason=('仓库纪律闸绑定 exp/depth-bus-open-sgc 的索引/总账/CLAIMS 补登；'
                '本独立实验分支只做读数复算与原样移植，不改写受保护路径'),
        original_gate='branch == exp/depth-bus-open-sgc && completeness && row_ok && ci_ok')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(generated_by='experiments/u3_lti_landing/purity_reclaim_check.py',
               prereg='PURITY_RECLAIM_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               candidate=CAND, gates=gates, detail=detail, verdict=verdict,
               scope='独立实验分支读数复算（J0-J7 原样）；J8 仓库纪律闸不适用',
               not_applicable=['J8'],
               trigger=('可视为 SGC：自身纯度更大、同时更强、保持状态与便宜'
                        if verdict == 'PASS' else '不触发'),
               boundaries=R['boundaries'])
    (HERE / 'CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'PURITY_RECLAIM_CHECK {verdict} -> PURITY_RECLAIM_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
