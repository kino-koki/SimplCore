#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新原语第三轮：产物前固定判据 G0–G7 的只读复算。

读 `GATED_RESULTS.json` 与 `vendor/PURITY_RECLAIM_RESULTS.json`，
按 `GATED_PREREG.md` §3 原样复算，输出 `GATED_CHECK.json`；
任一闸 FAIL 则退出码非 0。不测量、不写实验读数。

    python3 gated_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('gt', str(HERE / 'gated_probe.py'))
GT = importlib.util.module_from_spec(_s)
_s.loader.exec_module(GT)
PB = GT.PB

BASE, CAND = GT.BASE, GT.CAND
N4FRESH, N2INV = GT.N4FRESH, GT.N2INV
P0 = 'p0-sgc'
CI_FLOOR, BPC_CEIL = 0.0, 0.05
US_BASE_MAX = 1.1
G6_FLOOR, G6_CEIL, G7_TOL = -0.05, 0.05, -0.01


def main():
    R = json.loads((HERE / 'GATED_RESULTS.json').read_text(encoding='utf-8'))
    OLD = json.loads((HERE / 'vendor' / 'PURITY_RECLAIM_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'GATED_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    acct = R['purity_account']

    # ---- G0 台架一致性 ----
    cells, mis = [], []
    for r in R['recall']:
        p = next(x for x in OLD['recall'] if x['L'] == r['L'] and x['pairs'] == r['pairs'])
        ok = r['arms'][BASE]['em'] == p['arms'][BASE]['em']
        cells.append(dict(kind='recall', L=r['L'], pairs=r['pairs'],
                          prev=p['arms'][BASE]['em'], now=r['arms'][BASE]['em'], match=ok))
        if not ok: mis.append(('recall', r['L'], r['pairs']))
    for q in R['quality']:
        p = next(x for x in OLD['quality'] if x['L'] == q['L'])
        ok = q['arms'][BASE]['bpc'] == p['arms'][BASE]['bpc']
        cells.append(dict(kind='quality', L=q['L'],
                          prev=p['arms'][BASE]['bpc'], now=q['arms'][BASE]['bpc'], match=ok))
        if not ok: mis.append(('quality', q['L']))
    gates['G0'] = bool(len(cells) == 12 and not mis
                       and prereg_sha == R['prereg_sha256'])
    detail['G0'] = dict(n_common_cells=len(cells), mismatches=mis,
                        prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
                        note='基线 U3 的 9+3 档与 PURITY_RECLAIM 原读数逐位一致')

    # ---- G1 纯度守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p); _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    src = (HERE / 'gated_probe.py').read_text(encoding='utf-8')
    cls = next(n for n in ast.parse(src).body
               if isinstance(n, ast.ClassDef) and n.name == 'GatedLayer')
    cls_src = ast.get_source_segment(src, cls) or ''
    banned = ('softmax', 'scaled_dot_product_attention', 'q_proj', 'k_proj',
              'v_proj', 'rope', 'past_key_values', 'k_cache', 'v_cache')
    ids = set()
    for n in ast.walk(cls):
        if isinstance(n, ast.Name): ids.add(n.id.lower())
        elif isinstance(n, ast.Attribute): ids.add(n.attr.lower())
    cls_bad = sorted(x for x in banned if any(x in i for i in ids))
    no_ll = '(L, L)' not in cls_src and 'np.zeros((L' not in cls_src
    ac = acct[CAND]
    gates['G1'] = bool(ac['paired_score_calls'] == 0
                       and ac['dynamic_content_writes'] == 0
                       and ac['paired_score_layers'] <= 1
                       and not hits and not cls_bad and no_ll)
    detail['G1'] = dict(candidate=CAND, purity=(ac['paired_score_calls'],
                                                ac['dynamic_content_writes']),
                        paired_score_layers=ac['paired_score_layers'],
                        source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll, conf_mode=ac['conf_mode'])

    # ---- G2 更强（逐 item 配对 bootstrap）----
    d, per_cell = [], []
    for r in R['recall']:
        b, c = np.array(r['arms'][BASE]['per_item']), np.array(r['arms'][CAND]['per_item'])
        cell = list(c - b); d.extend(cell)
        per_cell.append(dict(L=r['L'], pairs=r['pairs'],
                             base_em=round(float(b.mean()), 4),
                             cand_em=round(float(c.mean()), 4),
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = PB.boot_ci(d)
    gates['G2'] = bool(lo > CI_FLOOR)
    detail['G2'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)], ci_lower_floor=CI_FLOOR,
                        n_paired=len(d), per_cell=per_cell)

    # ---- G3 状态不增 ----
    pairs = [(r['arms'][CAND]['state_bytes'], r['arms'][BASE]['state_bytes'])
             for r in R['recall'] + R['quality']]
    sb = acct[BASE]['state_bytes']
    state_ok = all(c == b == sb for c, b in pairs)
    gates['G3'] = bool(state_ok)
    detail['G3'] = dict(base_state_bytes=sb, candidate_state_bytes=acct[CAND]['state_bytes'],
                        constant_over_L=state_ok, n_cells=len(pairs))

    # ---- G4 便宜（不放宽） ----
    rows = [dict(L=r['L'], pairs=r['pairs'],
                 ratio_base=round(r['arms'][CAND]['us_per_token'] /
                                  r['arms'][BASE]['us_per_token'], 3))
            for r in R['recall']]
    mx = max(x['ratio_base'] for x in rows)
    gates['G4'] = bool(mx <= US_BASE_MAX)
    detail['G4'] = dict(max_ratio_vs_base=mx, ceiling=US_BASE_MAX, per_cell=rows,
                        note='台内相对成本；绝对 wall-clock 不外推；判据未放宽')

    # ---- G5 质量不劣化 ----
    dq, per_q = [], []
    for q in R['quality']:
        p = next(x for x in OLD['quality'] if x['L'] == q['L'])
        b, c = np.array(p['arms'][P0]['per_window']), np.array(q['arms'][CAND]['per_window'])
        cell = list(c - b); dq.extend(cell)
        per_q.append(dict(L=q['L'], p0_bpc=round(float(b.mean()), 4),
                          cand_bpc=round(float(c.mean()), 4),
                          mean_diff=round(float(np.mean(cell)), 4)))
    loq, hiq = PB.boot_ci(dq)
    gates['G5'] = bool(hiq <= BPC_CEIL)
    detail['G5'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)],
                        ci_upper_ceiling=BPC_CEIL, n_paired=len(dq), per_L=per_q,
                        note='p0 参照取 PURITY_RECLAIM 原读数（同档同 seeds）')

    # ---- G6 不挑档（不放宽） ----
    em_diffs = [round(r['arms'][CAND]['em'] - r['arms'][BASE]['em'], 4)
                for r in R['recall']]
    bpc_diffs = [round(q['arms'][CAND]['bpc'] - q['arms'][BASE]['bpc'], 4)
                 for q in R['quality']]
    summary = {}
    for nm in GT.ARMS:
        summary[nm] = dict(
            em=round(float(np.mean([r['arms'][nm]['em'] for r in R['recall']])), 4),
            bpc=round(float(np.mean([q['arms'][nm]['bpc'] for q in R['quality']])), 4),
            us=round(float(np.mean([r['arms'][nm]['us_per_token'] for r in R['recall']])), 2),
            state_bytes=acct[nm]['state_bytes'],
            purity=(acct[nm]['paired_score_calls'], acct[nm]['dynamic_content_writes']),
            conf_mode=acct[nm]['conf_mode'])
    gates['G6'] = bool(all(x >= G6_FLOOR for x in em_diffs)
                       and all(x <= G6_CEIL for x in bpc_diffs)
                       and len(summary) == 6)
    detail['G6'] = dict(em_diffs=em_diffs, bpc_diffs=bpc_diffs,
                        em_floor=G6_FLOOR, bpc_ceiling=G6_CEIL,
                        ladder=summary,
                        note='六臂 9+3 档全列；g2-half / g3-revgate 为负对照')

    # ---- G7 不劣于上轮最佳 ----
    dn, dv = [], []
    for r in R['recall']:
        n, c = np.array(r['arms'][N4FRESH]['per_item']), np.array(r['arms'][CAND]['per_item'])
        dn.extend(list(c - n))
        v, c2 = np.array(r['arms'][N2INV]['per_item']), np.array(r['arms'][CAND]['per_item'])
        dv.extend(list(c2 - v))
    lon, hin = PB.boot_ci(dn)
    lov, hiv = PB.boot_ci(dv)
    gates['G7'] = bool(lon >= G7_TOL)
    detail['G7'] = dict(vs_n4fresh=dict(mean_diff=round(float(np.mean(dn)), 4),
                                       ci95=[round(lon, 4), round(hin, 4)],
                                       ci_lower_tolerance=G7_TOL),
                        vs_n2inv=dict(mean_diff=round(float(np.mean(dv)), 4),
                                      ci95=[round(lov, 4), round(hiv, 4)],
                                      note='描述性指标，不作闸'),
                        n_paired=len(dn))

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(
        generated_by='experiments/u3_lti_landing/gated_check.py',
        prereg='GATED_PREREG.md', prereg_sha256=prereg_sha,
        results_prereg_sha256=R['prereg_sha256'],
        prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
        candidate=CAND, baseline=BASE, gates=gates, detail=detail,
        verdict=verdict,
        trigger=('新原语帕累托改进：不改纯度/状态/写入侧，同时更强/便宜/不挑档/'
                 '不劣于上轮最佳' if verdict == 'PASS' else '不触发'),
        boundaries=R['boundaries'])
    (HERE / 'GATED_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print('GATED_CHECK', verdict, '-> GATED_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
