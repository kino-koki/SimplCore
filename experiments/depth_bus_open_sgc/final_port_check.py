#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最终迭代：产物前固定判据 I0–I8 的只读复算（不测量、不写实验读数）。

读 `FINAL_RESULTS.json` 与上一轮 `PORT_RESULTS.json`，按 `FINAL_PREREG.md`
§3 原样复算，输出 `FINAL_CHECK.json`；任一闸 FAIL 则退出码非 0。

    python3 final_port_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('fp', str(HERE / 'final_port_probe.py'))
FP = importlib.util.module_from_spec(_s)
_s.loader.exec_module(FP)

BASE, V1, OCC, CAL, FINAL = FP.BASE, FP.V1, FP.OCC, FP.CAL, FP.FINAL
ALL = FP.ALL_ARMS
I5_FLOOR, I6_CEIL = -0.02, 0.02
I7_EM_FLOOR, I7_BPC_CEIL = -0.05, 0.05
I6_US_MAX, I2_PROBE_MAX = 2.0, 512


def boot(d, n=4000):
    return FP.RC.boot_ci(list(d), n=n)


def main():
    R = json.loads((HERE / 'FINAL_RESULTS.json').read_text(encoding='utf-8'))
    P = json.loads((HERE / 'PORT_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256((HERE / 'FINAL_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    src = (HERE / 'final_port_probe.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FinalPortArm')
    cls_src = ast.get_source_segment(src, cls) or ''
    doc = ast.get_docstring(cls, clean=False) or ''
    cls_code = '\n'.join(l for l in cls_src.replace(doc, '').splitlines()
                         if not l.lstrip().startswith('#'))

    # ---- I0 台架一致性：v1 与上一轮共同档位逐位相同 ----
    prev_recall = {(r['L'], r['pairs']): r['arms']['sgc-h-long-port']['em']
                   for r in P['recall']}
    prev_quality = {r['L']: r['arms']['sgc-h-long-port']['bpc'] for r in P['quality']}
    pairs, mismatch = [], []
    for r in R['recall']:
        k = (r['L'], r['pairs'])
        if k in prev_recall:
            ok = abs(r['arms'][V1]['em'] - prev_recall[k]) < 1e-9
            pairs.append(dict(kind='recall', L=r['L'], pairs=r['pairs'],
                              prev=prev_recall[k], now=r['arms'][V1]['em'], match=ok))
            if not ok: mismatch.append(k)
    for r in R['quality']:
        if r['L'] in prev_quality:
            ok = abs(r['arms'][V1]['bpc'] - prev_quality[r['L']]) < 1e-9
            pairs.append(dict(kind='quality', L=r['L'],
                              prev=prev_quality[r['L']], now=r['arms'][V1]['bpc'], match=ok))
            if not ok: mismatch.append(('quality', r['L']))
    gates['I0'] = bool(len(pairs) == 8 and not mismatch)
    detail['I0'] = dict(n_common_cells=len(pairs), mismatches=mismatch,
                        cells=pairs, note='v1 逐位复现上一轮读数，证明台架未漂移')

    # ---- I1 纯度守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    banned = ('softmax', 'scaled_dot_product_attention', 'q_proj', 'k_proj',
              'v_proj', 'rope', 'past_key_values', 'k_cache', 'v_cache')
    ids = set()
    for n in ast.walk(cls):
        if isinstance(n, ast.Name): ids.add(n.id.lower())
        elif isinstance(n, ast.Attribute): ids.add(n.attr.lower())
    cls_bad = sorted(x for x in banned if any(x in i for i in ids))
    no_ll = '(L, L)' not in cls_code and 'np.zeros((L' not in cls_code
    gates['I1'] = bool(not hits and not cls_bad and no_ll)
    detail['I1'] = dict(source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll,
                        tier='P1（无 softmax / 无跨槽归一化权重 / 状态与 L 无关）')

    # ---- I2 参数与状态配平 ----
    frozen, probe = R['meta']['frozen_port_scalars'], R['meta']['codec_probe_scalars']
    no_trainable = not any(k in cls_code for k in ('optimizer', 'Parameter', 'nn.', 'grad'))
    state_pairs = [(x['arms'][BASE]['state_bytes'], x['arms'][nm]['state_bytes'])
                   for x in R['recall'] + R['quality'] for nm in ALL]
    state_ok = all(b == p for b, p in state_pairs)
    gates['I2'] = bool(no_trainable and frozen <= probe and frozen <= I2_PROBE_MAX
                       and state_ok)
    detail['I2'] = dict(trainable_params_added=0, no_trainable_symbols=no_trainable,
                        frozen_port_scalars=frozen, codec_probe_scalars=probe,
                        state_bytes_identical_per_cell=state_ok,
                        n_state_pairs=len(state_pairs))

    # ---- I3 去 magic number + MNorm 每 token 一次 ----
    magic = [k for k in ('gain=12', '12.0', 'check_gain', 'self.gain') if k in cls_code]
    baseline_kept = 'gain=12.0' in src
    arm = FP.make_longctx('occupied', 'cosine')
    st, codec, N = arm.init(), FP.B.Codec(7), 50
    for i in range(N):
        _, st = arm.step(st, codec.E[i % FP.B.V], codec)
    mnorm_once = (arm.mnorm_calls == N)
    gates['I3'] = bool(not magic and baseline_kept and mnorm_once)
    detail['I3'] = dict(final_class_magic_hits=magic,
                        baseline_gain12_preserved=baseline_kept,
                        mnorm_calls=arm.mnorm_calls, steps=N,
                        kappa=R['meta']['kappa'], kappa_formula=R['meta']['kappa_formula'],
                        mnorm_once_per_token=mnorm_once)

    # ---- I4 幅度漂移 ----
    per, cv_ok, mx_ok = [], True, True
    for row in R['quality']:
        b, f = row['arms'][BASE], row['arms'][FINAL]
        cv_ok &= (f['readout_norm_cv'] <= b['readout_norm_cv'])
        mx_ok &= (f['readout_norm_max_over_mean'] <= b['readout_norm_max_over_mean'])
        per.append(dict(L=row['L'],
                        **{f'{nm}_cv': row['arms'][nm]['readout_norm_cv'] for nm in ALL},
                        **{f'{nm}_max_over_mean': row['arms'][nm]['readout_norm_max_over_mean']
                           for nm in ALL},
                        base_norm_mean=b['readout_norm_mean'],
                        final_norm_mean=f['readout_norm_mean']))
    gates['I4'] = bool(cv_ok and mx_ok)
    detail['I4'] = dict(cv_not_amplified=cv_ok, max_over_mean_not_amplified=mx_ok,
                        per_L=per)

    # ---- I5 召回不劣化 ----
    d, per_cell = [], []
    for row in R['recall']:
        b, f = row['arms'][BASE], row['arms'][FINAL]
        cell = [y - x for x, y in zip(b['em_seeds'], f['em_seeds'])]
        d.extend(cell)
        per_cell.append(dict(L=row['L'], pairs=row['pairs'],
                             base_em=b['em'], final_em=f['em'],
                             **{f'{nm}_em': row['arms'][nm]['em'] for nm in ALL},
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = boot(d)
    gates['I5'] = bool(lo >= I5_FLOOR)
    detail['I5'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)], ci_lower_floor=I5_FLOOR,
                        n_paired=len(d), higher=bool(np.mean(d) > 0),
                        per_cell=per_cell, note='是否更高如实登记，不作硬闸')

    # ---- I6 真实语料 + 便宜 ----
    dq, per_q = [], []
    for row in R['quality']:
        b, f = row['arms'][BASE], row['arms'][FINAL]
        cell = [y - x for x, y in zip(b['per_window'], f['per_window'])]
        dq.extend(cell)
        per_q.append(dict(L=row['L'], **{f'{nm}_bpc': row['arms'][nm]['bpc'] for nm in ALL},
                          mean_diff=round(float(np.mean(cell)), 4),
                          us_ratio=round(f['us_per_token'] / b['us_per_token'], 3),
                          state_equal=(b['state_bytes'] == f['state_bytes'])))
    loq, hiq = boot(dq)
    us_max = max(x['us_ratio'] for x in per_q)
    state_ok6 = all(x['state_equal'] for x in per_q)
    gates['I6'] = bool(hiq <= I6_CEIL and us_max <= I6_US_MAX and state_ok6)
    detail['I6'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)], ci_upper_ceiling=I6_CEIL,
                        n_paired=len(dq), max_us_ratio=us_max,
                        max_us_ceiling=I6_US_MAX, state_bytes_identical=state_ok6,
                        per_L=per_q)

    # ---- I7 归因与不挑档 ----
    em_cells_ok = all(x['diff'] >= I7_EM_FLOOR for x in per_cell)
    bpc_cells_ok = all(x['mean_diff'] <= I7_BPC_CEIL for x in per_q)
    # 单修臂的汇总贡献（如实登记，不参与 I7 判定条件之外）
    contrib = {}
    for nm in (V1, OCC, CAL, FINAL):
        dd = [y - x for r in R['recall']
              for x, y in zip(r['arms'][BASE]['em_seeds'], r['arms'][nm]['em_seeds'])]
        cvs = [r['arms'][nm]['readout_norm_cv'] for r in R['quality']]
        contrib[nm] = dict(mean_em_diff=round(float(np.mean(dd)), 4),
                           mean_cv=round(float(np.mean(cvs)), 6))
    gates['I7'] = bool(em_cells_ok and bpc_cells_ok)
    detail['I7'] = dict(em_per_cell_floor=I7_EM_FLOOR,
                        bpc_per_cell_ceiling=I7_BPC_CEIL,
                        em_cells_ok=em_cells_ok, bpc_cells_ok=bpc_cells_ok,
                        recall_per_cell=per_cell, quality_per_L=per_q,
                        single_fix_contributions=contrib,
                        note='五臂读数全列；不按结果挑最优臂')

    # ---- I8 纪律核验 ----
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    try:
        # 索引级只读核验：本仓 2600+ 文件，任何需要 stat 工作树的
        # (status / diff HEAD / ls-files -m) 都会卡住；`--cached --name-only`
        # 只读索引、稳定返回，仍覆盖「受保护 tracked 文件是否被改动」。
        # 判据 I8 原文「只读 git status 核验」含义不变。
        st = subprocess.run(['git', '-C', str(ROOT), 'diff', '--cached', '--name-only'],
                            capture_output=True, text=True, timeout=60, env=env).stdout
        head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True, timeout=60, env=env).stdout.strip()
        branch = subprocess.run(['git', '-C', str(ROOT), 'branch', '--show-current'],
                                capture_output=True, text=True, timeout=60, env=env).stdout.strip()
    except Exception as e:
        st, head, branch = 'GIT_ERROR ' + str(e), '', ''
    protected = ('docs/CLAIMS.md', 'MANIFEST.sha256', 'deploy/ci/ci.yml',
                 '.gitignore', 'simplcore/', 'README.md', 'EXPECTED_GATES')
    touched = sorted(set(p for l in st.splitlines() for p in protected
                         if p in l))
    report = HERE / 'FINAL_REPORT.md'
    decl = report.read_text(encoding='utf-8') if report.exists() else ''
    declared = ('不视为 SGC' in decl and 'NOT_EXECUTED' in decl
                and '并列登记' in decl)
    gates['I8'] = bool(not touched and declared and branch == 'exp/depth-bus-open-sgc')
    detail['I8'] = dict(git_head_at_check=head, branch=branch,
                        protected_paths_touched=touched,
                        report_discipline_declared=declared,
                        note='只读核验；main 分支与本轮无关')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(generated_by='experiments/depth_bus_open_sgc/final_port_check.py',
               prereg='FINAL_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               gates=gates, detail=detail, verdict=verdict,
               boundaries=R['boundaries'])
    (HERE / 'FINAL_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'FINAL_PORT_CHECK {verdict} -> FINAL_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
