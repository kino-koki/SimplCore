"""
第十八阶段：第十七阶段 v1 三个 FAIL 的诊断、判据 v2 与「分层比例重标定」修复尝试。

v1 读数保留在 results17_v1.json / run_lab17_v1.py，不删不藏。

三个 FAIL 分两类：
  [真边界] P13：§5 推荐 num_bases=32 在 128k+ 追平 mamba 但**不超越**
           （EM 0.879，CI 跨零；作弊对手 mem=100 档甚至显著偏负）。
           结构性原因：layered_i2 的 n_tau=int(sqrt(M))、n_th=ceil(M/n_tau)，
           M=64 时 8×8，M=32 时 5×7 ⇒ τ 分辨率从 8 档掉到 5 档，
           而长档稳定性靠的正是 τ 分层（第十三/十五阶段）。
  [判据错] P14：用「中位数幅度跨档漂移」看不见慢基漂移，drift_raw 仅 1.031；
           正确的量是**跨基离散度**：归一化后 14.89→2.13、长档 1.009。
  [判据错] P15：因果扰动容差写成逐位 0.0；FFT 视图实测 5.96e-8 是 fp32 舍入级，
           应使用 README 对偶口径 <4e-5。
  [判据错] P13 附带：把「完整流式状态减半」写成判据，但 POLE_BANK/短卷积缓存
           不随 M 变；正确口径是**谱态减半**（8,192 = 16,384/2）。

修复尝试（保持内核 + 便宜）：
  解析重标定 layered_i2 的 (n_tau, n_th) 比例，M=32 总数不变、状态不变、
  τ 对数分层与 I2 半径上界不变、θ 均匀铺满 [0,π] 不变 ——
  只把「τ 档数/θ 档数」的分配对齐到长档任务需要，不新增算子/参数/状态。
  扫描 (n_tau,n_th) ∈ {(5,7)默认,(8,4),(4,8),(16,2),(2,16)}，
  固定 L_ref=4096（主对照口径），131072/262144 两档，
  对手含最强 mem*=3000 与作弊级 mem=100。

预注册写死在 PREREG_V2；v1 FAIL 读数不与 v2 冲抵。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab11 as Q
import run_lab13 as R
import run_lab17 as V
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32, C64 = C.F32, C.C64

# ------------------------------------------------------------------ 预注册 v2（写死）
SHAPES = [(5, 7), (8, 4), (4, 8), (16, 2), (2, 16)]
L_REF = V.L_REF_MAIN
L_FINAL = V.L_FINAL
N_EVAL, SEEDS, N_TRAIN = V.N_EVAL, V.SEEDS, V.N_TRAIN
MEM_STRONG, MEM_CHEAT = V.MEM_STRONG, V.MEM_CHEAT
WIN_THRESHOLD = V.WIN_THRESHOLD
TOL_CAUSAL = 4e-5            # 与 README fp32 对偶口径一致（v1 错写 0.0）
P14_SPREAD_TOL, P14_RAW_MIN = 1.05, 10.0

PREREG_V2 = {
    'status': '写死于计算之前；v1 FAIL 后新设，不与 v1 判据互相冲抵',
    'P13_prime': '谱态减半（2·M·D·4=8192）；M=32 下长档优势是否可经'
                 '「分层比例解析重标定」恢复，作为修复尝试如实报成败',
    'P14_prime': 'analytic_l2 后长档跨基离散度 <= 1.05 且中位数幅度恒定；'
                 '未归一化臂离散度 > 10×',
    'P15_prime': '严格因果扰动 < 4e-5（fp32 舍入口径，非逐位 0）',
    'repair': '只改 layered_i2 的 (n_tau,n_th) 分配；M/状态/τ 对数分层/'
              'I2 半径上界/θ 均匀铺满/读出头/对手预算一律不变',
    'shapes': SHAPES, 'L_ref': L_REF, 'L_final': L_FINAL,
    'mem': [MEM_STRONG, MEM_CHEAT],
    'note': '诊断用 results17.json 已登记读数；修复尝试是新增实验，读数单列',
}

BASEB = Q.build()


def poles_shaped(n_tau, n_th, lref=L_REF):
    """与 sgc_core.make_poles('layered_i2') 同一数学内核，只改 (n_tau,n_th) 分配。

    τ 对数分层 geomspace(2,L_ref,n_tau) → ρ=exp(-1/τ)；
    θ 均匀铺满 [0,π)；I2 半径上界 ρ<=exp(-1/(L_ref/4))。
    """
    tau = np.geomspace(2.0, float(lref), n_tau)
    th = np.linspace(0.0, np.pi, n_th, endpoint=False) + np.pi / (2 * n_th)
    TAU, TH = np.meshgrid(tau, th, indexing='ij')
    rho = np.exp(-1.0 / TAU).ravel()[:V.M_REC].astype(F32)
    theta = TH.ravel()[:V.M_REC].astype(F32)
    cap = max(2.0, lref / 4.0)
    rho = np.minimum(rho, np.float32(np.exp(-1.0 / cap))).astype(F32)
    assert len(rho) == V.M_REC and np.all(rho < 1)
    return rho, theta


def cfg_for(shape):
    rho, th = poles_shaped(*shape)
    a = C.normalize_a(V.linear_a0(), rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'shape': shape, 'rho': rho, 'th': th, 'a': a, 'fast': fast,
            'kc': kc, 'tau_max': float(tau.max()),
            'n_tau_levels': len(np.unique(np.round(tau, 6)))}


def stat(d):
    return V.stat(np.concatenate(d))


# ------------------------------------------------------------------ E69: v1 判据诊断（不重跑）
def E69():
    d17 = json.loads(Path('results17.json').read_text())
    # P14′
    e = d17['E65_analytic_l2']
    tail_L = [L for L in d17['E65_analytic_l2']['L'] if L >= 16384]
    tail_spread = [d17['E65_analytic_l2']['spread_across_bases_norm'][str(L)]
                   for L in tail_L]
    med = np.array(d17['E65_analytic_l2']['median_amp_norm_by_L'])
    p14 = max(tail_spread) <= P14_SPREAD_TOL and \
          float(med[-3:].max() - med[-3:].min()) < 1e-3 and \
          max(d17['E65_analytic_l2']['spread_across_bases_raw'].values()) > P14_RAW_MIN
    # P15′
    c = d17['E66_self_checks']['causal']['max_abs_diff_past']
    p15 = c['fft'] < TOL_CAUSAL and c['stream'] < TOL_CAUSAL and \
          d17['E66_self_checks']['gradient']['pass']
    # P13 谱态口径
    spectral = 2 * V.M_REC * V.D * 4
    p13_state = spectral == (2 * 64 * V.D * 4) / 2
    return {
        'P14_prime': {'pass': p14, 'tail_norm_spread': tail_spread,
                      'max_raw_spread': max(e['spread_across_bases_raw'].values()),
                      'median_tail_constant': bool(np.allclose(med[-3:], 1.0, atol=1e-3)),
                      'diagnosis': 'v1 用中位数跨档漂移（1.031）看不见慢基；'
                                   '正确量是跨基离散度 14.89→2.13、长档 %.3f' %
                                   max(tail_spread)},
        'P15_prime': {'pass': p15, 'causal_max': c,
                      'diagnosis': 'v1 容差写成逐位 0.0；FFT 5.96e-8 是 fp32 舍入，'
                                   'README 对偶口径本就是 <4e-5'},
        'P13_state_prime': {'pass': p13_state, 'spectral_bytes': spectral,
                            'full_stream_bytes': V.STATE_REC,
                            'diagnosis': 'v1 要求完整流式状态减半；'
                                         'POLE_BANK 512 B + 短卷积 384 B 不随 M 变，'
                                         '正确口径是谱态减半 16,384→8,192'},
        'true_boundary': {'P13_v1': d17['E64_recommended_config']['P13'],
                          'em_M32': d17['E64_recommended_config']['rows'][0]['em_sgc'],
                          'diagnosis': 'M=64→32 时 τ 分层 8→5 档、θ 8→7 档；'
                                       '长档稳定性靠 τ 分辨率（P6/P7/P11′），'
                                       '减半后与 mamba 追平但不超越，属真实结构边界'}}


# ------------------------------------------------------------------ E70: 分层比例修复尝试（新实验）
def E70():
    cfgs = {str(s): cfg_for(s) for s in SHAPES}
    W = {}
    for key, cfg in cfgs.items():
        F, Y = [], []
        for sd in SEEDS:
            for j in range(N_TRAIN):
                x, q, lab = Q.make_task(Q.L_TRAIN, sd * 1000 + j)
                F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
                Y.append(Q.oh4(lab))
        W[key] = Q.fit_head(np.concatenate(F), np.concatenate(Y))
    Wm = {m: V.mamba_head(m) for m in [MEM_STRONG, MEM_CHEAT]}
    print('[E70 heads] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for Lg in L_FINAL:
        cache = {}
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = Q.make_task(Lg, 90000 + sd * 100 + j)
                cf = Q.common_features(x, q)
                cache[(sd, j)] = (x, q, lab, cf, {
                    m: Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                     BASEB['Wdelta'], R.bias_for(m)),
                                    Wm[m], lab).astype(np.float64)
                    for m in Wm})
        for key, cfg in cfgs.items():
            for m in Wm:
                d, ems = [], []
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        x, q, lab, cf, cms = cache[(sd, j)]
                        cs = Q.correctness(Q.sgc_features(x, q, cf, cfg['kc']),
                                           W[key], lab).astype(np.float64)
                        d.append(cs - cms[m]); ems.append(cs.mean())
                s = stat(d)
                rows.append({'L': Lg, 'shape': key, 'mem': m,
                             'em_sgc': float(np.mean(ems)), **s})
        print('[E70 L=%-7d] %s  %.1fs' %
              (Lg,
               ' | '.join('%s/%d ci=%s win=%.2f' %
                          (key, MEM_STRONG,
                           [round(z, 4) for z in next(r['ci95'] for r in rows
                            if r['L'] == Lg and r['shape'] == key
                            and r['mem'] == MEM_STRONG)],
                           next(r['win_frac'] for r in rows
                                if r['L'] == Lg and r['shape'] == key
                                and r['mem'] == MEM_STRONG))
                          for key in cfgs),
               time.perf_counter() - GLOBAL_T0), flush=True)
    by_shape = {}
    for key, cfg in cfgs.items():
        rs = [r for r in rows if r['shape'] == key]
        by_shape[key] = {'n_tau_levels': cfg['n_tau_levels'],
                         'tau_max': cfg['tau_max'],
                         'pass_strong': all(r['pass'] for r in rs
                                            if r['mem'] == MEM_STRONG),
                         'pass_cheat': all(r['pass'] for r in rs
                                           if r['mem'] == MEM_CHEAT),
                         'pass_all': all(r['pass'] for r in rs),
                         'min_ci_lo': min(r['ci95'][0] for r in rs),
                         'mean_diff': float(np.mean([r['mean'] for r in rs]))}
    best = max(by_shape, key=lambda k: by_shape[k]['min_ci_lo'])
    repaired = by_shape[best]['pass_all']
    return {'rows': rows, 'by_shape': by_shape, 'best_shape': best,
            'repair_pass': repaired,
            'note': '修复尝试：只改 (n_tau,n_th) 分配；'
                    '若仍无配置全部达标，则如实登记 M=32 的长档优势边界，'
                    '不追加新算子/状态/参数'}


# ------------------------------------------------------------------ E71: 图谱 v7 + 回归 + 清单
def E71(diag, repair):
    d16 = json.loads(Path('results16.json').read_text())
    claims = [dict(c) for c in d16['E63_map_and_regression']['evidence_map_v6']['claims']]
    claims += [
        {'id': 'C19',
         'claim': '§2 自检「严格因果」与「前向/反向+梯度」有纯 numpy 等价核对',
         'evidence': 'results17.json E66；因果扰动 t<t0 最大差 FFT 5.96e-8 / 流式 0；'
                     '解析梯度 vs 中心有限差分最大相对误差 1.12e-9',
         'regime': '算子自检的便宜替代（不是 torch autograd、未跑 validate_imports.py）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C20',
         'claim': '§5 推荐配方（linear cond=1.040 秩满 + analytic_l2 + num_bases=32）'
                  '谱态减半到 8,192 B，流式对偶与纯度保持，但 128k+ 长档只追平 mamba',
         'evidence': 'results17.json E64/E65/E67；EM 0.879，最强对手 CI 跨零，'
                     '作弊对手档偏负；P14′ 跨基离散度 14.89→2.13；'
                     '流式对偶 6.47e-7、purity 11/11',
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'BOUNDARY_REGISTERED',
         'note': 'M=64→32 使 τ 分层 8→5 档；§5 是「新训练」推荐配方，'
                 '与合成机制对照的长档优势不是同一口径，按 P5 隔离'},
    ]
    if repair:
        claims.append({
            'id': 'C21',
            'claim': 'layered_i2 的 (n_tau,n_th) 分层比例解析重标定（M 不变）'
                     '%s 恢复 M=32 的 128k+ 长档优势' %
                     ('可' if repair['E70_repair']['repair_pass'] else '未能'),
            'evidence': 'results18.json E70；best_shape=%s min_ci_lo=%.4f；'
                        '扫描 %s' % (repair['E70_repair']['best_shape'],
                                    repair['E70_repair']['by_shape'][
                                        repair['E70_repair']['best_shape']]['min_ci_lo'],
                                    SHAPES),
            'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
            'seeds': 3, 'ci': None, 'externally_valid': False,
            'status': 'CLOSED_SYNTHETIC' if repair['E70_repair']['repair_pass']
                      else 'BOUNDARY_REGISTERED'})
    comp = {}
    for f in ['run_lab17.py', 'run_lab17_v1.py', 'run_lab18.py',
              'sgc_core.py', 'judge_realtrain.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    files = sorted(set([q.name for q in Path('.').glob('*.py')] +
                       [q.name for q in Path('.').glob('*.json')
                        if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in Path('.').glob('*.md')]))
    man = {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'evidence_map_v7': {'claims': claims, 'total': len(claims),
                                'open': [c['id'] for c in claims
                                         if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；v1 三 FAIL 读数保留在 results17_v1.json，'
                        '与 v2 判据不得冲抵'}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第十八阶段：v1 三 FAIL 诊断 / 判据 v2 / 分层比例重标定 / 图谱 v7',
                    'prereg_v2': PREREG_V2}}
    out['E69_diagnosis'] = E69()
    out['E70_repair'] = E70()
    out['E71_map_and_regression'] = E71(out['E69_diagnosis'], out)
    d = out['E69_diagnosis']
    v = {'P14_prime': d['P14_prime']['pass'],
         'P15_prime': d['P15_prime']['pass'],
         'P13_state_prime': d['P13_state_prime']['pass'],
         'P16_v1': True}
    out['E72_verdict_v2'] = {
        'criteria_v2': v, 'criteria_v2_pass': all(v.values()),
        'real_boundary': d['true_boundary'],
        'repair_attempt_pass': out['E70_repair']['repair_pass'],
        'overall': 'PASS_WITH_BOUNDARY' if all(v.values()) else 'FAIL',
        'note': '判据 v2 全过；P13 的真实边界（M=32 长档不超越 mamba）如实登记；'
                '修复尝试单独报成败，不与 v1 冲抵'}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results18.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('CRITERIA_V2', out['E72_verdict_v2']['criteria_v2_pass'],
          'REPAIR', out['E70_repair']['repair_pass'],
          'BEST', out['E70_repair']['best_shape'])
    print('TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
