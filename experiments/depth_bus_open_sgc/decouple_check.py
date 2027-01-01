#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解耦轮：产物前固定判据 L0–L8 的只读复算（不测量、不写实验读数）。

读 `DECOUPLE_RESULTS.json` 与 `FINAL_OPT_RESULTS.json`，按
`DECOUPLE_PREREG.md` §2 原样复算，输出 `DECOUPLE_CHECK.json`；
任一闸 FAIL 则退出码非 0。

    python3 decouple_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('dp', str(HERE / 'decouple_probe.py'))
DP = importlib.util.module_from_spec(_s)
_s.loader.exec_module(DP)
PB = DP.PB

P0, U3, V1 = 'p0-sgc', 'u3-lti', 'v1-slim'
D1, D2, D3, D4 = 'd1-r3w2', 'd2-r4w2', 'd3-r4w3', 'd4-r4w4'
ARMS = [P0, U3, V1, D1, D2, D3, D4]
CAND = D2
CI_FLOOR, BPC_CEIL = 0.0, 0.05
US_V1_MAX, US_P0_MAX = 1.1, 3.0
L7_FLOOR, L7_CEIL = -0.05, 0.05
D4_PREV_EM = 0.2546          # 上一轮 v3-slim-p4 汇总 EM（FINAL_OPT_CHECK K6）


def main():
    R = json.loads((HERE / 'DECOUPLE_RESULTS.json').read_text(encoding='utf-8'))
    F = json.loads((HERE / 'FINAL_OPT_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'DECOUPLE_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    acct = R['purity_account']

    # ---- L0 台架一致性（两个锚点 × 12 档 = 24 项）----
    cells, mis = [], []
    for r in R['recall']:
        f = next(x for x in F['recall'] if x['L'] == r['L'] and x['pairs'] == r['pairs'])
        for a, b in ((V1, 'v1-slim'), (D4, 'v3-slim-p4')):
            ok = r['arms'][a]['per_item'] == f['arms'][b]['per_item']
            cells.append(dict(kind='recall', L=r['L'], pairs=r['pairs'], anchor=a, match=ok))
            if not ok: mis.append(('recall', r['L'], r['pairs'], a))
    for q in R['quality']:
        f = next(x for x in F['quality'] if x['L'] == q['L'])
        for a, b in ((V1, 'v1-slim'), (D4, 'v3-slim-p4')):
            ok = q['arms'][a]['per_window'] == f['arms'][b]['per_window']
            cells.append(dict(kind='quality', L=q['L'], anchor=a, match=ok))
            if not ok: mis.append(('quality', q['L'], a))
    gates['L0'] = bool(len(cells) == 24 and not mis)
    detail['L0'] = dict(n_common_cells=len(cells), mismatches=mis,
                        anchors=['v1-slim≡v1-slim', 'd4-r4w4≡v3-slim-p4'],
                        note='逐位一致；us 计时量不参与逐位比对')

    # ---- L1 纯度守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    src = (HERE / 'decouple_probe.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DecoupledLTILayer')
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
    gates['L1'] = bool(a['paired_score_calls'] == 0 and a['dynamic_content_writes'] == 0
                       and not hits and not cls_bad and no_ll
                       and a['paired_score_layers'] <= 1)
    detail['L1'] = dict(candidate=CAND, purity=(a['paired_score_calls'],
                                                a['dynamic_content_writes']),
                        R=a['R'], W=a['W'], paired_score_layers=a['paired_score_layers'],
                        source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll)

    # ---- L2 更强（候选 − v1-slim，逐 item 配对）----
    d, per_cell = [], []
    for r in R['recall']:
        v, c = np.array(r['arms'][V1]['per_item']), np.array(r['arms'][CAND]['per_item'])
        cell = list(c - v); d.extend(cell)
        per_cell.append(dict(L=r['L'], pairs=r['pairs'],
                             v1_em=round(float(v.mean()), 4),
                             cand_em=round(float(c.mean()), 4),
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = PB.boot_ci(d)
    gates['L2'] = bool(lo > CI_FLOOR)
    detail['L2'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)], ci_lower_floor=CI_FLOOR,
                        n_paired=len(d), per_cell=per_cell,
                        note='优化硬闸；达不到就判负、不触发、不换候选')

    # ---- L3 状态不增 ----
    su, sv, sc, sb = (acct[U3]['state_bytes'], acct[V1]['state_bytes'],
                      acct[CAND]['state_bytes'], acct[P0]['state_bytes'])
    pairs = [r['arms'][CAND]['state_bytes'] for r in R['recall'] + R['quality']]
    const = all(x == sc for x in pairs)
    gates['L3'] = bool(sc == sv and sc < su and const and sc <= 2.5 * sb)
    detail['L3'] = dict(u3_state_bytes=su, v1_state_bytes=sv,
                        candidate_state_bytes=sc, p0_state_bytes=sb,
                        equal_to_v1=bool(sc == sv), bytes_saved_vs_u3=su - sc,
                        pct_saved_vs_u3=round(100 * (su - sc) / su, 2),
                        ratio_to_p0=round(sc / sb, 3),
                        constant_over_L=const, n_cells=len(pairs))

    # ---- L4 便宜 ----
    rows = []
    for r in R['recall']:
        x = r['arms']
        rows.append(dict(L=r['L'], pairs=r['pairs'],
                         ratio_v1=round(x[CAND]['us_per_token'] / x[V1]['us_per_token'], 3),
                         ratio_p0=round(x[CAND]['us_per_token'] / x[P0]['us_per_token'], 3)))
    mv, mp = max(x['ratio_v1'] for x in rows), max(x['ratio_p0'] for x in rows)
    gates['L4'] = bool(mv <= US_V1_MAX and mp <= US_P0_MAX)
    detail['L4'] = dict(max_ratio_vs_v1=mv, ceiling_v1=US_V1_MAX,
                        max_ratio_vs_p0=mp, ceiling_p0=US_P0_MAX,
                        max_ratio_q=round(max(q['arms'][CAND]['us_per_token'] /
                                              q['arms'][P0]['us_per_token']
                                              for q in R['quality']), 3),
                        per_cell=rows)

    # ---- L5 质量不劣化 ----
    dq, per_q = [], []
    for q in R['quality']:
        b, c = np.array(q['arms'][P0]['per_window']), np.array(q['arms'][CAND]['per_window'])
        cell = list(c - b); dq.extend(cell)
        per_q.append(dict(L=q['L'], p0_bpc=round(float(b.mean()), 4),
                          cand_bpc=round(float(c.mean()), 4),
                          diff_vs_v1=round(q['arms'][CAND]['bpc'] -
                                           q['arms'][V1]['bpc'], 4),
                          mean_diff=round(float(np.mean(cell)), 4)))
    loq, hiq = PB.boot_ci(dq)
    gates['L5'] = bool(hiq <= BPC_CEIL)
    detail['L5'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)],
                        ci_upper_ceiling=BPC_CEIL, n_paired=len(dq), per_L=per_q)

    # ---- L6 归因与负对照 ----
    summary = {}
    for nm in ARMS:
        summary[nm] = dict(
            em=round(float(np.mean([r['arms'][nm]['em'] for r in R['recall']])), 4),
            bpc=round(float(np.mean([q['arms'][nm]['bpc'] for q in R['quality']])), 4),
            us=round(float(np.mean([r['arms'][nm]['us_per_token'] for r in R['recall']])), 2),
            state_bytes=acct[nm]['state_bytes'], R=acct[nm]['R'], W=acct[nm]['W'],
            purity=(acct[nm]['paired_score_calls'], acct[nm]['dynamic_content_writes']))
    r_ladder = [summary[n]['em'] for n in (V1, D1, D2)]        # W=2, R 2→3→4
    w_ladder = [summary[n]['em'] for n in (D2, D3, D4)]        # R=4, W 2→3→4
    w_state = [summary[n]['state_bytes'] for n in (D2, D3, D4)]
    d4_reproduced = abs(summary[D4]['em'] - D4_PREV_EM) < 1e-9
    gates['L6'] = bool(d4_reproduced and len(summary) == 7
                       and len(r_ladder) == 3 and len(w_ladder) == 3)
    detail['L6'] = dict(summary=summary, d4_reproduces_prev_v3=d4_reproduced,
                        prev_v3_em=D4_PREV_EM, d4_em=summary[D4]['em'],
                        R_ladder_W2=dict(arms=[V1, D1, D2], em=r_ladder,
                                         monotone_down=all(r_ladder[i + 1] <= r_ladder[i]
                                                           for i in range(2))),
                        W_ladder_R4=dict(arms=[D2, D3, D4], em=w_ladder,
                                         state=w_state),
                        attribution_note=('固定 W=2 下 R 增大 EM 仍下降 ⇒ '
                                          '读出侧多视图累加本身稀释信号；'
                                          '上一轮「写入复制主导」归因被部分证伪'
                                          if all(r_ladder[i + 1] <= r_ladder[i] for i in range(2))
                                          else 'R 阶梯非单调，如实登记'),
                        note='七臂汇总全列；阶梯不要求单调；候选不按结果挑')

    # ---- L7 不挑档 ----
    em_d = [round(r['arms'][CAND]['em'] - r['arms'][V1]['em'], 4) for r in R['recall']]
    bp_d = [round(q['arms'][CAND]['bpc'] - q['arms'][V1]['bpc'], 4) for q in R['quality']]
    gates['L7'] = bool(all(x >= L7_FLOOR for x in em_d)
                       and all(x <= L7_CEIL for x in bp_d))
    detail['L7'] = dict(em_per_cell_floor=L7_FLOOR, bpc_per_cell_ceiling=L7_CEIL,
                        em_diffs=em_d, bpc_diffs=bp_d,
                        em_cells_ok=all(x >= L7_FLOOR for x in em_d),
                        bpc_cells_ok=all(x <= L7_CEIL for x in bp_d))

    # ---- L8 齐全与推送纪律 ----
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
    rep = HERE / 'DECOUPLE_REPORT.md'
    reptext = rep.read_text(encoding='utf-8') if rep.exists() else ''
    claims = (ROOT / 'docs' / 'CLAIMS.md').read_text(encoding='utf-8')
    try:
        ci = subprocess.run([sys.executable, str(ROOT / 'scripts' / 'claims_index_check.py')],
                            capture_output=True, text=True, timeout=120,
                            cwd=str(ROOT), env=env)
        ci_ok = ci.returncode == 0
    except Exception:
        ci_ok = False
    triggered = all(gates[k] for k in ('L0', 'L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7'))
    completeness = ('DECOUPLE' in idx and 'DECOUPLE' in ledger
                    and 'NOT_EXECUTED' in reptext and '并列登记' in reptext)
    row_ok = '解耦轮' in claims
    row_cond = (row_ok if triggered else not row_ok)
    gates['L8'] = bool(not touched and completeness and ci_ok and row_cond
                       and branch == 'exp/depth-bus-open-sgc')
    detail['L8'] = dict(git_head_at_check=head, branch=branch, main_head=mainsha,
                        protected_paths_touched=touched,
                        index_updated='DECOUPLE' in idx,
                        ledger_updated='DECOUPLE' in ledger,
                        report_discipline_declared=('NOT_EXECUTED' in reptext
                                                    and '并列登记' in reptext),
                        triggered=triggered, claims_row_appended=row_ok,
                        claims_row_condition_ok=row_cond,
                        claims_index_check_pass=ci_ok,
                        note='索引级只读核验；齐全 = 索引/总账/报告三处补登')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    trigger = ('最终版 SGC：纯度 (0,0)、更强、状态更省、仍然便宜'
               if verdict == 'PASS' else
               '不触发：解耦优化未通过，不追加正面 CLAIMS 条目，仍完成推送')
    out = dict(generated_by='experiments/depth_bus_open_sgc/decouple_check.py',
               prereg='DECOUPLE_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               candidate=CAND, gates=gates, detail=detail, verdict=verdict,
               trigger=trigger, boundaries=R['boundaries'])
    (HERE / 'DECOUPLE_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'DECOUPLE_CHECK {verdict} -> DECOUPLE_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
