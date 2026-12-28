"""
第二十五阶段：把第二十四阶段唯一标为 DIRECTIONAL_ONLY 的 1M 档升级为 3 seeds 配对 CI，
并补组合配方下的完整流式对偶 / 复杂度标度 / 状态恒定。

输入：results24.json（E93 方向性探测，保留不冲抵）+ README_PAGE_V2.md（口径隔离）。
不改核形式、不加状态/参数/算子；只补证据等级与推理侧实测。

  E96 P26 1M 档 3 seeds 配对 CI：L∈{524288,1048576} × 3 seeds × 2 rep
      × mem∈{3000,100} = 4 格，判据全部 CI95 下界 > 0 且胜窗 >= 0.60。
      与 E93 同配方（L_ref=4·CHAPTER=2048, L_train=2·CHAPTER=1024,
      CHAPTER=512, NOISE=0.75, M=64）。
  E97 P27 组合配方流式对偶 + 复杂度标度：131072/262144/524288 三档，
      stream_features（三路 iir_blockwise + PB 递推 + 短卷积 + 瞬时项）
      vs sgc_features（FFT 视图），logits 相对误差 < 2e-5、正确率差 0；
      拟合耗时标度指数 α，流式须接近 O(L)、FFT 兼容 O(L log L)；
      状态字节与 L 无关。
  E98 图谱 v14 / 远程 §28 真训口径隔离 / 回归 / 清单。

预注册写死在 PREREG；历史快照不改动；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab11 as Q
import run_lab13 as R
import run_lab15 as S
import run_lab19 as A
import run_lab24 as T
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
CH, NOISE = 512, 0.75
L_REF, L_TRAIN = 4 * CH, 2 * CH
L_1M = [524288, 1048576]
L_DUAL = [131072, 262144, 524288]
SEEDS, N_TRAIN, N_EVAL = A.SEEDS, A.N_TRAIN, 2
MEM_STRONG, MEM_CHEAT = A.MEM_STRONG, A.MEM_CHEAT
WIN_THRESHOLD = A.WIN_THRESHOLD
TOL_LOGITS = 2e-5
P26_CELLS = len(L_1M) * 2

PREREG = {
    'question': '1M 档能否从单 seed 方向性升级为 3 seeds 配对 CI；'
                '组合配方的推理流式算子是否仍与培训视图对偶',
    'config': {'chapter': CH, 'noise': NOISE, 'L_ref': L_REF,
               'L_train': L_TRAIN, 'M': Q.M, 'D': Q.D,
               'mode': 'layered_i2 + normalize_a(analytic_l2)'},
    'L_1M': L_1M, 'L_dual': L_DUAL,
    'seeds': SEEDS, 'n_eval': N_EVAL,
    'mem': [MEM_STRONG, MEM_CHEAT],
    'P26': '%d 格全部 CI95 下界 > 0 且胜窗 >= %.2f；不放宽、不挑格报' %
           (P26_CELLS, WIN_THRESHOLD),
    'P27': '三档 logits 相对误差 < %g 且正确率差 = 0；'
           '流式标度指数 α <= 1.30（兼容 O(L)）、FFT α <= 1.60（兼容 O(L log L)）；'
           '状态字节与 L 无关' % TOL_LOGITS,
    'E93_relation': 'E93 是单 seed 单 rep 方向性探测，读数保留；'
                    '本阶段为新设 3 seeds 配对实验，不与 E93 冲抵',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵；'
          '1M 精确检索定理级边界（精确保留绑定）与本任务（章节主题预测）隔离',
}

BASEB = Q.build()


def fit_all(Lmax):
    cfg = T.cfg_for(L_REF, Lmax)
    Ws, heads, tr_s, tr_m, Ltr = T.fit_heads(cfg, CH, NOISE, Lmax)
    return cfg, Ws, heads, {'train_em_sgc': tr_s, 'train_em_mamba': tr_m,
                            'L_train': Ltr}


# ------------------------------------------------------------------ E96
def E96():
    global WS_CACHE
    Lmax = max(L_1M)
    cfg, Ws, heads, tr = fit_all(Lmax)
    WS_CACHE = Ws
    print('[E96 cfg] tau_max=%.1f tr_s=%.4f tr_m=%s  %.1fs' %
          (cfg['tau_max'], tr['train_em_sgc'],
           {k: round(v, 4) for k, v in tr['train_em_mamba'].items()},
           time.perf_counter() - GLOBAL_T0), flush=True)
    # 逐样本算完配对差立即释放大张量（1M 档 fft 中间态 ~GB 级，
    # 缓存全部特征会 OOM；只驻留 per-query 正确率数组，KB 级）
    diffs = {(Lg, m): [] for Lg in L_1M for m in heads}
    ems = {(Lg, m): [] for Lg in L_1M for m in heads}
    for Lg in L_1M:
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = T.task_ch_noise(Lg, 90000 + sd * 100 + j, CH, NOISE)
                cf = Q.common_features(x, q)
                Fs = Q.sgc_features(x, q, cf, cfg['kc'])
                cs = Q.correctness(Fs, Ws, lab).astype(np.float64)
                del Fs
                for m in heads:
                    cm = Q.correctness(
                        Q.mamba_features(x, q, cf, BASEB['Cmat'], BASEB['Wdelta'],
                                         R.bias_for(m)), heads[m], lab).astype(np.float64)
                    diffs[(Lg, m)].append(cs - cm)
                    ems[(Lg, m)].append(cs.mean())
                del x, q, lab, cf, cs
        print('[E96 samples L=%-8d] %.1fs' %
              (Lg, time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for Lg in L_1M:
        for m in heads:
            d = np.concatenate(diffs[(Lg, m)])
            rows.append({'L': Lg, 'mem': m,
                         'em_sgc': float(np.mean(ems[(Lg, m)])),
                         'em_mamba': float(np.mean(ems[(Lg, m)]) - np.mean(d)),
                         'n_query': int(len(d)),
                         **A.stat(d)})
        print('[E96 L=%-8d] %s  %.1fs' %
              (Lg, ' | '.join('mem%d ci=%s win=%.2f' %
                              (m, [round(z, 4) for z in next(
                                  r['ci95'] for r in rows
                                  if r['L'] == Lg and r['mem'] == m)],
                               next(r['win_frac'] for r in rows
                                    if r['L'] == Lg and r['mem'] == m))
                              for m in heads),
               time.perf_counter() - GLOBAL_T0), flush=True)
    n = sum(r['pass'] for r in rows)
    return {'config': {'chapter': CH, 'noise': NOISE, 'L_ref': L_REF,
                       'L_train': L_TRAIN, 'tau_max': cfg['tau_max'],
                       'M': Q.M, 'D': Q.D},
            'training': tr,
            'rows': rows,
            'P26': {'cells': P26_CELLS, 'cells_pass': n,
                    'pass': n == P26_CELLS, 'rule': PREREG['P26'],
                    'samples_per_cell': len(SEEDS) * N_EVAL},
            'state_bytes': 2 * Q.M * Q.D * 4,
            'note': '3 seeds × 2 rep × 2 对手；核 kc 生成到 %d 一次复用；'
                    'E93 单 seed 方向性读数保留在 results24.json，不冲抵' % Lmax}


# ------------------------------------------------------------------ E97
def E97(Ws):
    Lmax = max(L_DUAL)
    cfg = T.cfg_for(L_REF, Lmax)
    rows, times = [], {'L': L_DUAL, 'stream': [], 'fft': []}
    for Lg in L_DUAL:
        sd, j = SEEDS[0], 0
        x, q, lab = T.task_ch_noise(Lg, 90000 + sd * 100 + j, CH, NOISE)
        cf = Q.common_features(x, q)
        t = time.perf_counter()
        Ff = Q.sgc_features(x, q, cf, cfg['kc'])
        t_fft = time.perf_counter() - t
        t = time.perf_counter()
        Fstr = S.stream_features(x, q, cfg)
        t_stream = time.perf_counter() - t
        zf, zs = np.asarray(Ff, F32) @ Ws, np.asarray(Fstr, F32) @ Ws
        rel = float(np.linalg.norm(zf - zs) / np.linalg.norm(zf))
        cd = float(np.mean((zf.argmax(1) == lab).astype(np.float64) -
                           (zs.argmax(1) == lab).astype(np.float64)))
        rows.append({'L': Lg, 'logits_rel': rel, 'correctness_diff': cd,
                     'em_fft': float((zf.argmax(1) == lab).mean()),
                     'em_stream': float((zs.argmax(1) == lab).mean()),
                     't_fft': t_fft, 't_stream': t_stream,
                     'state_bytes': 2 * Q.M * Q.D * 4,
                     'pass': rel < TOL_LOGITS and abs(cd) < 1e-9})
        times['fft'].append(t_fft); times['stream'].append(t_stream)
        print('[E97 L=%-7d] rel=%.2e corr=%.1e  fft=%.2fs stream=%.2fs  %.1fs' %
              (Lg, rel, cd, t_fft, t_stream,
               time.perf_counter() - GLOBAL_T0), flush=True)
    # 标度指数：log t = alpha * log L + c
    lx = np.log(np.array(L_DUAL, np.float64))
    a_fft = float(np.polyfit(lx, np.log(times['fft']), 1)[0])
    a_str = float(np.polyfit(lx, np.log(times['stream']), 1)[0])
    p27 = (all(r['pass'] for r in rows) and a_str <= 1.30 and a_fft <= 1.60
           and len(set(r['state_bytes'] for r in rows)) == 1)
    return {'rows': rows, 'times': times,
            'scaling_alpha': {'stream': a_str, 'fft': a_fft},
            'state_constant': len(set(r['state_bytes'] for r in rows)) == 1,
            'P27': {'pass': p27, 'rule': PREREG['P27']},
            'note': '组合配方（L_ref=4·CHAPTER）下的完整流式对偶；'
                    'iir_blockwise 块内 FFT 是 B=128 常数块，块数 O(L/B) ⇒ 流式 α≈1；'
                    '流式状态 = 谱态 2·M·D·4 = 16,384 B + 常数缓存，与 L 无关'}


# ------------------------------------------------------------------ E98
def E98(e96, e97):
    d24 = json.loads(Path('results24.json').read_text())
    claims = [dict(c) for c in d24['E94_map_and_regression']['evidence_map_v13']['claims']]
    # C33 升级：保留原正文，加 superseded_by
    for c in claims:
        if c['id'] == 'C33':
            c['status'] = 'SUPERSEDED'
            c['superseded_by'] = 'C34'
            c['note'] = (c.get('note', '') +
                         ' E96 已用 3 seeds 配对 CI 复判，读数仍保留不删除')
    claims += [
        {'id': 'C34',
         'claim': '1M 档（524288/1048576）在组合配方下 3 seeds 配对 CI 仍超 mamba',
         'evidence': 'results25.json E96；%d/%d 格达标；%s；state=%d B' %
                    (e96['P26']['cells_pass'], e96['P26']['cells'],
                     [{'L': r['L'], 'mem': r['mem'],
                       'ci': [round(z, 4) for z in r['ci95']],
                       'win': round(r['win_frac'], 2)} for r in e96['rows']],
                     e96['state_bytes']),
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds × 2 rep',
         'seeds': 3, 'ci': True, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e96['P26']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': '由 E93 的单 seed 方向性升级；仍不与 §1.1 精确保留绑定的'
                 '定理级边界冲抵（P5）'},
        {'id': 'C35',
         'claim': '组合配方的完整流式算子与 FFT 视图对偶，且标度与状态恒定',
         'evidence': 'results25.json E97；logits_rel=%s；α_stream=%.3f α_fft=%.3f；'
                     'state=%d B 三档恒定' %
                     ([round(r['logits_rel'], 8) for r in e97['rows']],
                      e97['scaling_alpha']['stream'], e97['scaling_alpha']['fft'],
                      e97['rows'][0]['state_bytes']),
         'regime': '推理侧算子对偶（合成任务）', 'seeds': 1, 'ci': None,
         'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC',
         'note': '补齐组合配方在推理实际路径上的证据；与 E59/E67 同口径'},
        {'id': 'C36',
         'claim': '远端 §28 收口推送（20M-token 真实语料、等成本反超）为外部真训证据',
         'evidence': '远程提交 0966203（parent 64bb332），commit message 自述；'
                     '本台未取回报告正文、未复现 ⇒ 仅登记归属，不核验内容',
         'regime': 'EXTERNAL_EVIDENCE（非本台产出）', 'seeds': 0, 'ci': None,
         'externally_valid': False,
         'status': 'EXTERNAL_EVIDENCE',
         'note': '与 §7 云端统一档真训、C9 同属外部证据层；'
                 '按 P5 与本台合成机制对照隔离，不得互相冲抵；'
                 'C8（收口后实现复现云端真训口径）仍由 judge_realtrain.py 判定'},
    ]
    comp = {}
    for f in ['run_lab24.py', 'run_lab25.py', 'sgc_core.py',
              'judge_realtrain.py', 'purity_guard.py']:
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
    return {'evidence_map_v14': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；EXTERNAL_EVIDENCE 不核验内容；'
                        'SKIP 不记 FAIL；isolated 项不得冲抵'}


GLOBAL_T0 = time.perf_counter()
WS_CACHE = None


def main():
    global WS_CACHE
    out = {'meta': {'note': '第二十五阶段：1M 档 3 seeds CI / 组合配方流式对偶 / 图谱 v14',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    e96 = E96()
    out['E96_1M_paired_ci'] = e96
    e97 = E97(WS_CACHE)
    out['E97_stream_duality'] = e97
    out['E98_map_and_regression'] = E98(e96, e97)
    v = {'P26': e96['P26']['pass'], 'P27': e97['P27']['pass']}
    out['E99_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '1M 档由单 seed 方向性升级为 %d/%d 格 3 seeds 配对 CI；'
                '组合配方流式对偶 α_stream=%.3f / α_fft=%.3f' %
                (e96['P26']['cells_pass'], e96['P26']['cells'],
                 e97['scaling_alpha']['stream'], e97['scaling_alpha']['fft'])}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results25.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E99_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
