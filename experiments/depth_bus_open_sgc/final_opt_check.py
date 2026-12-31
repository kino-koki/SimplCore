#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最终优化轮：产物前固定判据 K0–K8 的只读复算（不测量、不写实验读数）。

读 `FINAL_OPT_RESULTS.json` 与 `PURITY_RECLAIM_RESULTS.json`，按
`FINAL_OPT_PREREG.md` §2 原样复算，输出 `FINAL_OPT_CHECK.json`；
任一闸 FAIL 则退出码非 0。

    python3 final_opt_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('fo', str(HERE / 'final_opt_probe.py'))
FO = importlib.util.module_from_spec(_s)
_s.loader.exec_module(FO)
PB = FO.PB

P0, U3, V1, V2, V3 = 'p0-sgc', 'u3-lti', 'v1-slim', 'v2-slim-p3', 'v3-slim-p4'
ARMS = [P0, U3, V1, V2, V3]
CAND = V3              # 产物前写死（FINAL_OPT_PREREG §0）
CI_FLOOR, BPC_CEIL = 0.0, 0.05
US_U3_MAX, US_P0_MAX = 1.1, 3.0
K7_FLOOR, K7_CEIL = -0.05, 0.05


def main():
    R = json.loads((HERE / 'FINAL_OPT_RESULTS.json').read_text(encoding='utf-8'))
    P = json.loads((HERE / 'PURITY_RECLAIM_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'FINAL_OPT_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    acct = R['purity_account']

    # ---- K0 台架一致性（U3 复现上一轮）----
    cells, mis = [], []
    for r in R['recall']:
        p = next(x for x in P['recall'] if x['L'] == r['L'] and x['pairs'] == r['pairs'])
        ok = r['arms'][U3]['em'] == p['arms'][U3]['em']
        cells.append(dict(kind='recall', L=r['L'], pairs=r['pairs'],
                          prev=p['arms'][U3]['em'], now=r['arms'][U3]['em'], match=ok))
        if not ok: mis.append(('recall', r['L'], r['pairs']))
    for q in R['quality']:
        p = next(x for x in P['quality'] if x['L'] == q['L'])
        ok = q['arms'][U3]['bpc'] == p['arms'][U3]['bpc']
        cells.append(dict(kind='quality', L=q['L'],
                          prev=p['arms'][U3]['bpc'], now=q['arms'][U3]['bpc'], match=ok))
        if not ok: mis.append(('quality', q['L']))
    gates['K0'] = bool(len(cells) == 12 and not mis)
    detail['K0'] = dict(n_common_cells=len(cells), mismatches=mis,
                        note='9+3 档 U3 EM/bpc 逐位一致；us 计时量不参与逐位')

    # ---- K1 纯度守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    src = (HERE / 'final_opt_probe.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SlimLTILayer')
    cls_src = ast.get_source_segment(src, cls) or ''
    banned = ('softmax', 'scaled_dot_product_attention', 'q_proj', 'k_proj',
              'v_proj', 'rope', 'past_key_values', 'k_cache', 'v_cache')
    ids = set()
    for n in ast.walk(cls):
        if isinstance(n, ast.Name): ids.add(n.id.lower())
        elif isinstance(n, ast.Attribute): ids.add(n.attr.lower())
    cls_bad = sorted(x for x in banned if any(x in i for i in ids))
    no_ll = '(L, L)' not in cls_src and 'np.zeros((L' not in cls_src
    a = acct[CAND]
    gates['K1'] = bool(a['paired_score_calls'] == 0 and a['dynamic_content_writes'] == 0
                       and not hits and not cls_bad and no_ll
                       and a['paired_score_layers'] <= 1)
    detail['K1'] = dict(candidate=CAND, purity=(a['paired_score_calls'],
                                                a['dynamic_content_writes']),
                        paired_score_layers=a['paired_score_layers'], P=a['P'],
                        source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll)

    # ---- K2 更强（候选 − U3，逐 item 配对）----
    d, per_cell = [], []
    for r in R['recall']:
        u, c = np.array(r['arms'][U3]['per_item']), np.array(r['arms'][CAND]['per_item'])
        cell = list(c - u); d.extend(cell)
        per_cell.append(dict(L=r['L'], pairs=r['pairs'],
                             u3_em=round(float(u.mean()), 4),
                             cand_em=round(float(c.mean()), 4),
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = PB.boot_ci(d)
    gates['K2'] = bool(lo > CI_FLOOR)
    detail['K2'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)], ci_lower_floor=CI_FLOOR,
                        n_paired=len(d), per_cell=per_cell,
                        note='优化硬闸；达不到就判负、不触发、不换候选')

    # ---- K3 状态更省 ----
    su, sc, sb = acct[U3]['state_bytes'], acct[CAND]['state_bytes'], acct[P0]['state_bytes']
    pairs = [(r['arms'][CAND]['state_bytes'],) for r in R['recall'] + R['quality']]
    const = all(x[0] == sc for x in pairs)
    gates['K3'] = bool(sc < su and const and sc <= 2.5 * sb)
    detail['K3'] = dict(u3_state_bytes=su, candidate_state_bytes=sc,
                        p0_state_bytes=sb, bytes_saved=su - sc,
                        pct_saved=round(100 * (su - sc) / su, 2),
                        ratio_to_p0=round(sc / sb, 3),
                        constant_over_L=const, n_cells=len(pairs),
                        slimmed_bytes=acct[CAND]['slimmed_bytes'])

    # ---- K4 便宜 ----
    rows = []
    for r in R['recall']:
        x = r['arms']
        rows.append(dict(L=r['L'], pairs=r['pairs'],
                         ratio_u3=round(x[CAND]['us_per_token'] / x[U3]['us_per_token'], 3),
                         ratio_p0=round(x[CAND]['us_per_token'] / x[P0]['us_per_token'], 3)))
    mu, mp = max(x['ratio_u3'] for x in rows), max(x['ratio_p0'] for x in rows)
    gates['K4'] = bool(mu <= US_U3_MAX and mp <= US_P0_MAX)
    detail['K4'] = dict(max_ratio_vs_u3=mu, ceiling_u3=US_U3_MAX,
                        max_ratio_vs_p0=mp, ceiling_p0=US_P0_MAX,
                        max_ratio_q=round(max(q['arms'][CAND]['us_per_token'] /
                                              q['arms'][P0]['us_per_token']
                                              for q in R['quality']), 3),
                        per_cell=rows)

    # ---- K5 质量不劣化 ----
    dq, per_q = [], []
    for q in R['quality']:
        b, c = np.array(q['arms'][P0]['per_window']), np.array(q['arms'][CAND]['per_window'])
        cell = list(c - b); dq.extend(cell)
        per_q.append(dict(L=q['L'], p0_bpc=round(float(b.mean()), 4),
                          cand_bpc=round(float(c.mean()), 4),
                          diff_vs_u3=round(q['arms'][CAND]['bpc'] -
                                           q['arms'][U3]['bpc'], 4),
                          mean_diff=round(float(np.mean(cell)), 4)))
    loq, hiq = PB.boot_ci(dq)
    gates['K5'] = bool(hiq <= BPC_CEIL)
    detail['K5'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)],
                        ci_upper_ceiling=BPC_CEIL, n_paired=len(dq), per_L=per_q)

    # ---- K6 阶梯与无损证明 ----
    identical, icells = True, []
    for r in R['recall']:
        ok = r['arms'][V1]['per_item'] == r['arms'][U3]['per_item']
        identical &= ok
        icells.append(dict(kind='recall', L=r['L'], pairs=r['pairs'], match=ok))
    for q in R['quality']:
        ok = q['arms'][V1]['per_window'] == q['arms'][U3]['per_window']
        identical &= ok
        icells.append(dict(kind='quality', L=q['L'], match=ok))
    ladder = [V1, V2, V3]
    p_monotone = [acct[n]['P'] for n in ladder] == [2, 3, 4]
    s_monotone = all(acct[ladder[i + 1]]['state_bytes'] >= acct[ladder[i]]['state_bytes']
                     for i in range(2))
    all_below = all(acct[n]['state_bytes'] < su for n in ladder)
    summary = {}
    for nm in ARMS:
        summary[nm] = dict(
            em=round(float(np.mean([r['arms'][nm]['em'] for r in R['recall']])), 4),
            bpc=round(float(np.mean([q['arms'][nm]['bpc'] for q in R['quality']])), 4),
            us=round(float(np.mean([r['arms'][nm]['us_per_token'] for r in R['recall']])), 2),
            state_bytes=acct[nm]['state_bytes'], P=acct[nm]['P'],
            purity=(acct[nm]['paired_score_calls'], acct[nm]['dynamic_content_writes']))
    gates['K6'] = bool(identical and p_monotone and s_monotone and all_below)
    detail['K6'] = dict(v1_identical_to_u3=identical, n_identical_cells=len(icells),
                        mismatches=[x for x in icells if not x['match']],
                        P_ladder=[acct[n]['P'] for n in ladder],
                        state_ladder=[acct[n]['state_bytes'] for n in ladder],
                        P_monotone=p_monotone, state_monotone=s_monotone,
                        all_below_u3=all_below, summary=summary,
                        note='V1 逐位等价证明删 4128 B 零副作用；候选不按结果挑')

    # ---- K7 不挑档 ----
    em_d = [round(r['arms'][CAND]['em'] - r['arms'][U3]['em'], 4) for r in R['recall']]
    bp_d = [round(q['arms'][CAND]['bpc'] - q['arms'][U3]['bpc'], 4) for q in R['quality']]
    gates['K7'] = bool(all(x >= K7_FLOOR for x in em_d)
                       and all(x <= K7_CEIL for x in bp_d))
    detail['K7'] = dict(em_per_cell_floor=K7_FLOOR, bpc_per_cell_ceiling=K7_CEIL,
                        em_diffs=em_d, bpc_diffs=bp_d,
                        em_cells_ok=all(x >= K7_FLOOR for x in em_d),
                        bpc_cells_ok=all(x <= K7_CEIL for x in bp_d))

    # ---- K8 齐全与最终推送纪律 ----
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    try:
        st = subprocess.run(['git', '-C', str(ROOT), 'diff', '--cached', '--name-only'],
                            capture_output=True, text=True, timeout=60, env=env).stdout
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, timeout=60, env=env).stdout.strip()
        branch = subprocess.run(['git', '-C', str(ROOT), 'branch', '--show-current'],
                                capture_output=True, text=True, timeout=60, env=env).stdout.strip()
        mainsha = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'main'],
                                 capture_output=True, text=True, timeout=60, env=env).stdout.strip()
    except Exception as e:
        st, head, branch, mainsha = 'GIT_ERROR ' + str(e), '', '', ''
    protected = ('docs/CLAIMS.md', 'MANIFEST.sha256', 'deploy/ci/ci.yml',
                 '.gitignore', 'simplcore/', 'README.md', 'EXPECTED_GATES',
                 'FINAL_', 'PORT_', 'WIRING_RANK_', 'GAP_DIAGNOSIS_', 'PURITY_RECLAIM_')
    touched = sorted(set(p for l in st.splitlines() for p in protected if p in l))
    idx = (HERE / 'README.md').read_text(encoding='utf-8')
    ledger = (HERE / 'ITERATION_SUMMARY.md').read_text(encoding='utf-8')
    rep = HERE / 'FINAL_OPT_REPORT.md'
    reptext = rep.read_text(encoding='utf-8') if rep.exists() else ''
    claims = (ROOT / 'docs' / 'CLAIMS.md').read_text(encoding='utf-8')
    try:
        ci = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'claims_index_check.py')],
                            capture_output=True, text=True, timeout=120,
                            cwd=str(ROOT), env=env)
        ci_ok = ci.returncode == 0
    except Exception:
        ci_ok = False
    triggered = all(gates[k] for k in ('K0', 'K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7'))
    completeness = ('FINAL_OPT' in idx and 'FINAL_OPT' in ledger
                    and 'NOT_EXECUTED' in reptext and '并列登记' in reptext)
    row_ok = '最终优化轮' in claims
    # PREREG §2：触发才追加正面条目；判负则不追加（但索引检查仍须过）
    row_cond = (row_ok if triggered else not row_ok)
    gates['K8'] = bool(not touched and completeness and ci_ok and row_cond
                       and branch == 'exp/depth-bus-open-sgc')
    detail['K8'] = dict(git_head_at_check=head, branch=branch, main_head=mainsha,
                        protected_paths_touched=touched,
                        index_updated='FINAL_OPT' in idx,
                        ledger_updated='FINAL_OPT' in ledger,
                        report_discipline_declared=('NOT_EXECUTED' in reptext
                                                    and '并列登记' in reptext),
                        triggered=triggered, claims_row_appended=row_ok,
                        claims_row_condition_ok=row_cond,
                        claims_index_check_pass=ci_ok,
                        note='索引级只读核验；齐全 = 索引/总账/报告三处补登')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    trigger = ('最终版 SGC：纯度 (0,0)、更强、状态更省、仍然便宜'
               if verdict == 'PASS' else
               '不触发：优化未通过，不追加正面 CLAIMS 条目，仍完成最终推送')
    out = dict(generated_by='experiments/depth_bus_open_sgc/final_opt_check.py',
               prereg='FINAL_OPT_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               candidate=CAND, gates=gates, detail=detail, verdict=verdict,
               trigger=trigger, boundaries=R['boundaries'])
    (HERE / 'FINAL_OPT_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'FINAL_OPT_CHECK {verdict} -> FINAL_OPT_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
