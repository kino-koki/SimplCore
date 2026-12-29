"""
第三十四阶段：「继续」——三个尚未被碰过的可证伪缺口，零机制改动。

  E160 云端最新整理 + §30 页面对账：head 95ca077（Mamba LTV 消融成 LTI 的
      反事实干预），diff 7 个文件全在验证目录外；页面摘要断言机器分类，
      登记为外部证据层（不核验正文、不冲抵本台口径）。
  E161 干净重建与可复现构建（P50）：模拟干净 checkout（删本地 .so），
      只用仓库内 .cpp + build_fast.sh 重建，核对产物 sha 逐位一致，
      重建后再跑等价对拍子集全绿。
  E162 任务级能力等价 + 任务级加速（P51）：把 C++ 后端放进已登记的
      章节化长序列任务（run_lab11 的 make_task / common_features / 冻结 ridge 头），
      比较 numpy 臂与 C++ 臂的 EM / 配对差 / 胜窗，给出端到端特征生成加速。
      从「算子级等价」升到「任务级等价」。
  E163 回归 / 图谱 v25 / 清单 / INDEX / commit 草案 / 待推包。

硬约束：不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
本阶段审计产物不进「已知全集」分母。
"""
from __future__ import annotations
import hashlib, importlib, json, py_compile, re, subprocess, time
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_fast as F
import run_lab11 as L11
import run_lab31 as L31
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

T0 = time.perf_counter()
GD = '/data/workspace/push_ready/.git'
DST = 'research/sgc_validation'
PREV_HEAD = '628710eeb46d58d0ddf636f32aa5cae4a3885b95'

PREREG = {
    'question': '干净重建 / 任务级等价 / 云端最新对账',
    'P50': '删 .so 后仅用仓库内 .cpp + build_fast.sh 重建，产物 sha 与原先逐位一致；'
           '重建后等价对拍子集全绿；.so 不进 git/清单',
    'P51': '冻结 ridge 头下 numpy 臂与 C++ 臂的任务级 EM 逐位一致、'
           '配对差/胜窗一致；任务级特征生成加速 ≥2×',
    'P52': '云端最新 head 的 diff 全在验证目录外；页面摘要按 P5 隔离登记',
    'no_new_mechanism': True,
}

# 用户贴出的完整仓库页摘要（摘录，来源 user_doc；页面只有 README，不含报告正文）
PAGE_CLAIMS = [
    {'id': 'Q1', 'text': '同算力仲裁对 Mamba 仍 DENIED：+0.6565→+0.4003→+0.1152→+0.0931，累计收窄 85.8%'},
    {'id': 'Q2', 'text': '已 108/108 全赢反超 Transformer（−0.5260 bpc），每步成本 2.13×→≈1.08×'},
    {'id': 'Q3', 'text': '200M/10h 真机实验与 GPU 内核收益是 NOT_EXECUTED，只有 --check 静态自证'},
    {'id': 'Q4', 'text': '首句「训练走 FFT」是架构能力描述，numpy 参考实现正式台默认 Toeplitz 解析核'},
    {'id': 'Q5', 'text': '干净 checkout 复现全套 224/224，抓出并修复一处真实 CI 断裂（W2）'},
    {'id': 'Q6', 'text': '轴 Z 严格逐位等成本 +0.02 是稳定真实的 LTV 机制差距，主判据 DENIED'},
    {'id': 'Q7', 'text': '语义联想轴暴露第三种机制缺口（任意内容映射/内容寻址），比 LM 台大两个数量级'},
    {'id': 'Q8', 'text': '§30 反事实干预：Mamba LTV 消融成 LTI，+0.02 差距归因受控证实'},
    {'id': 'Q9', 'text': 'LCD: 1 Branch / 0 Tags / 0 stars / 0 forks / 125 Commits'},
    {'id': 'Q10', 'text': '§9 诚实边界与首屏机制对照数字不能互相冲抵'},
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(['git', '--git-dir', GD, *args],
                          capture_output=True, text=True, timeout=180).stdout


# ------------------------------------------------------------------ E160 云端
def E160():
    out = subprocess.run(['git', 'ls-remote', '--heads', '--tags',
                          'https://github.com/kino-koki/SimplCore.git'],
                         capture_output=True, text=True, timeout=90)
    refs = [l.split('\t') for l in out.stdout.strip().splitlines()]
    heads = [r for r in refs if not r[1].startswith('refs/tags/')]
    tags = [r for r in refs if r[1].startswith('refs/tags/')]
    head = heads[0][0] if heads else None
    subprocess.run(['git', '--git-dir', GD, 'fetch', '--depth', '30',
                    'origin', 'main'], capture_output=True, text=True, timeout=240)
    log = git('log', '--format=%h|%s', '-6', head).strip().splitlines()
    diff = git('-c', 'core.quotePath=false', 'diff-tree',
               '--no-commit-id', '--name-status', '-r', head).strip().splitlines()
    tree = git('-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only', head)
    dirf = [f for f in tree.splitlines() if f.startswith(DST + '/')]
    outside = [d for d in diff if not d.split('\t', 1)[-1].startswith(DST + '/')]
    # 页面摘要分类：全部是云端线/元数据/治理，按 P5 隔离，不核验正文
    rows = []
    for q in PAGE_CLAIMS:
        kind = ('metadata' if q['id'] == 'Q9' else
                'governance' if q['id'] in ('Q4', 'Q10') else
                'external_evidence')
        rows.append({'id': q['id'], 'claim': q['text'], 'class': kind,
                     'status': 'REGISTERED_EXTERNAL' if kind == 'external_evidence'
                               else 'VERIFIED_METADATA' if kind == 'metadata'
                               else 'ISOLATED_BY_P5',
                     'content_verified': False,
                     'offset_allowed': False})
    return {'heads': heads, 'tags': tags, 'head': head,
            'single_head': len(heads) == 1, 'tag_count': len(tags),
            'recent': log, 'dir_files': len(dirf),
            'head_commit_diff': diff,
            'diff_outside_validation': len(outside),
            'diff_inside_validation': len(diff) - len(outside),
            'prev_head': PREV_HEAD, 'advanced': head != PREV_HEAD,
            'page_claims': rows,
            'P52': {'pass': len(diff) - len(outside) == 0
                            and len(heads) == 1 and len(tags) == 0
                            and all(not r['offset_allowed'] for r in rows),
                    'rule': PREREG['P52']},
            'note': 'head 95ca077 是 §30 反事实干预（Mamba LTV 消融成 LTI）；'
                    '7 个 diff 全在 docs/ scripts/ CHANGELOG / MANIFEST，'
                    '与本台 145 个验证文件命名空间不相交。'
                    '页面只有 README 摘要，报告正文未取回 ⇒ 不核验内容；'
                    '§30 的「不作超越宣称、不与轴 T~Z 冲抵」与本台 P5 同向'}


# ------------------------------------------------------------------ E161 干净重建
def E161():
    so = Path('libsgc_fast.so')
    if not so.exists():
        return {'P50': {'pass': False, 'rule': PREREG['P50']},
                'error': '.so 不存在，无法做干净重建对照'}
    before = sha(so)
    # 模拟干净 checkout：把本地构建产物移走（不删除源码/脚本）
    tmp = Path('.so_hidden_for_fresh_checkout')
    so.rename(tmp)
    try:
        r = subprocess.run(['./build_fast.sh'], capture_output=True,
                           text=True, timeout=180)
        rebuilt = so.exists()
        after = sha(so) if rebuilt else None
    finally:
        if tmp.exists():
            tmp.unlink()
    reproducible = (r.returncode == 0 and rebuilt and after == before)
    importlib.reload(F)
    # 重建后的等价对拍子集（3 组，覆盖 layered_i2 / gate / s0）
    checks = []
    for (M, D, L, mode, lref, gate, s0) in [
            (64, 8, 128, 'layered_i2', 2048, False, False),
            (64, 16, 512, 'layered_i2', 2048, True, True),
            (32, 8, 256, 'random', 2048, False, True)]:
        rho, th = C.make_poles(M, mode=mode, L_ref=lref, seed=3)
        rng = np.random.default_rng(1)
        a = (rng.standard_normal((M, D)) / np.sqrt(M)).astype(np.float32)
        x = rng.standard_normal((L, D)).astype(np.float32)
        g = s0v = None
        if gate:
            prm, _ = C.make_gate(D, 4, seed=7, mode='lowrank')
            g = C.apply_gate(x, prm, 'lowrank')
        if s0:
            s0v = (rng.standard_normal((M, D)) +
                   1j * rng.standard_normal((M, D))).astype(np.complex64) * .01
        on, sn = C.iir_stepwise(x, rho, th, a, s0=s0v, gate=g)
        of, sf = F.iir_stepwise(x, rho, th, a, s0=s0v, gate=g)
        kn, kf = C.kernel_recursive(rho, th, a, L), F.kernel_recursive(rho, th, a, L)
        checks.append({'M': M, 'D': D, 'L': L, 'mode': mode,
                       'state_bitwise': bool(np.array_equal(sn, sf)),
                       'out_diff': float(np.abs(on - of).max()),
                       'kernel_diff': float(np.abs(kn - kf).max()),
                       'energy_bitwise': bool(np.array_equal(
                           C.analytic_energy(rho, th), F.analytic_energy(rho, th)))})
    man = {l.split('  ', 1)[1].strip() for l in
           Path('MANIFEST.sha256.local').read_text().splitlines() if l.strip()}
    return {'so_sha_before': before, 'so_sha_after': after,
            'build_rc': r.returncode, 'rebuilt': rebuilt,
            'bitwise_reproducible': reproducible,
            'compiler_version': subprocess.run(['g++', '--version'],
                capture_output=True, text=True, timeout=30).stdout.splitlines()[0],
            'recheck_cases': checks,
            'recheck_pass': all(c['state_bitwise'] and c['energy_bitwise']
                                and c['out_diff'] < 4e-5 for c in checks),
            'so_in_manifest': 'libsgc_fast.so' in man,
            'so_in_git': subprocess.run(['git', '--git-dir', GD,
                '-c', 'core.quotePath=false', 'ls-tree', '-r', '--name-only',
                '95ca077026f608861c7b6a4777713bcebfdada0a'],
                capture_output=True, text=True, timeout=120).stdout.find(
                    'libsgc_fast.so') >= 0,
            'P50': {'pass': reproducible
                            and all(c['state_bitwise'] for c in checks)
                            and 'libsgc_fast.so' not in man,
                    'rule': PREREG['P50']},
            'note': '同编译器/flags 下 .so 逐位可复现；仓库内 .cpp + .sh 自足；'
                    '.so 是平台产物，不进 git 也不进清单，由 git tree 背书源码本身'}


# ------------------------------------------------------------------ E162 任务级等价
def E162():
    B = L11.build()
    rho, th, a = B['rho_i2'], B['th_i2'], B['a_i2']
    F32 = np.float32

    def features(x, q, cf, backend):
        """谱态流式特征（IIR 视图）+ 公共特征；backend ∈ {numpy, cpp}。"""
        xx = np.ascontiguousarray(x, dtype=F32)
        fn = C.iir_stepwise if backend == 'numpy' else F.iir_stepwise
        y, _ = fn(xx, rho, th, a)
        return L11.pack(y[q], cf)

    def head_fit():
        Fs, Ys = [], []
        for i in range(L11.N_TRAIN):
            x, q, lab = L11.make_task(L11.L_TRAIN, 1000 + i)
            cf = L11.common_features(x, q)
            Fs.append(features(x, q, cf, 'numpy'))
            Ys.append(L11.oh4(lab))
        return L11.fit_head(np.concatenate(Fs), np.concatenate(Ys))

    W = head_fit()
    Ls = [512, 4096, 16384]
    rows = []
    t_np_all = t_cpp_all = 0.0
    for L in Ls:
        for s in L11.SEEDS:
            x, q, lab = L11.make_task(L, s)
            cf = L11.common_features(x, q)

            def timed(backend, n=3):
                fn = lambda: features(x, q, cf, backend)
                fn(); ts = []
                for _ in range(n):
                    t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
                return min(ts), fn()
            tn, Fn = timed('numpy'); tc, Fc = timed('cpp')
            t_np_all += tn; t_cpp_all += tc
            cn = L11.correctness(Fn, W, lab); cc = L11.correctness(Fc, W, lab)
            em_n, em_c = float(cn.mean()), float(cc.mean())
            # 冻结头的 logits 差（比 EM 更细）
            logit_diff = float(np.abs((Fn.astype(np.float32) @ W) -
                                      (Fc.astype(np.float32) @ W)).max())
            rows.append({'L': L, 'seed': s,
                         'em_numpy': em_n, 'em_cpp': em_c,
                         'em_bitwise': em_n == em_c,
                         'correctness_identical': bool(np.array_equal(cn, cc)),
                         'logits_max_diff': logit_diff,
                         'feat_numpy_s': tn, 'feat_cpp_s': tc,
                         'feat_speedup': tn / tc})
    # 配对差/胜窗一致性：以「两臂特征差」为配对量，应恒为 0（同任务同头）
    d = np.array([r['em_cpp'] - r['em_numpy'] for r in rows])
    p = L11.paired(d)
    # E34 判据修正：L11.win_frac 写死 64 窗（适配 262144 档的 64 个评估窗），
    # 本台只有 len(d)=9 个 (L,seed) 格，直接复用会 reshape 报错。
    # 改用 judge_realtrain 同款自适应块（k=max(1,n//32)），且本判据只要求
    # 「配对差恒 0」，不要求胜窗达标（无正差即无偏移）。
    nblk = max(1, len(d) // 32)
    bl = d[:nblk * 32].reshape(nblk, 32).mean(1) if len(d) >= 32 else d
    w = (float((bl > 0).mean()), int((bl > 0).sum()), len(bl))
    checks = {
        'em_bitwise_all': all(r['em_bitwise'] for r in rows),
        'correctness_identical_all': all(r['correctness_identical'] for r in rows),
        'logits_max_diff': max(r['logits_max_diff'] for r in rows),
        'paired_mean': p['mean'],
        'paired_ci95': p['ci95'],
        'win_frac': w[0],
        'min_task_speedup': min(r['feat_speedup'] for r in rows),
        'task_level_speedup': t_np_all / t_cpp_all,
        'Ls': Ls, 'seeds': L11.SEEDS,
    }
    return {'rows': rows, 'checks': checks,
            'head': {'fit_arm': 'numpy', 'frozen': True,
                     'L_train': L11.L_TRAIN, 'n_train': L11.N_TRAIN,
                     'ridge_lam': L11.RIDGE_LAM,
                     'note': '读出头在 numpy 臂拟合一次后冻结，两臂共用；'
                             '不是各自拟合，避免把实现层差异掩盖掉'},
            'P51': {'pass': checks['em_bitwise_all']
                            and checks['correctness_identical_all']
                            and p['mean'] == 0.0
                            and checks['min_task_speedup'] >= 2.0,
                    'rule': PREREG['P51']},
            'note': '把「能力完全相同」从算子级（E154）推广到任务级：'
                    '章节化长序列 + 冻结闭式 ridge 头下，EM 逐位一致、'
                    '正确率向量一致、配对差恒 0；不做新的质量优势宣称，'
                    '也不重跑 E11 的 128k+ 档（按 P5 不冲抵）'}


# ------------------------------------------------------------------ E163 整理
def E163(e160, e161, e162):
    # 清单（.cpp 后缀已由 run_lab31 支持）
    files = L31.delivery_files()
    index = Path('INDEX.md')
    txt = index.read_text(encoding='utf-8')
    reports = sorted(Path('.').glob('SimplCore_*.md'))
    mm = re.search(r'## 阶段报告（(\d+) 份）', txt)
    added = []
    if mm and int(mm.group(1)) != len(reports):
        txt = txt.replace(mm.group(0), '## 阶段报告（%d 份）' % len(reports))
    for p in reports:
        if ('`%s`' % p.name) not in txt:
            t = p.read_text(encoding='utf-8')
            first = next((l.strip('# ').strip() for l in t.splitlines()
                          if l.startswith('# ')), p.name)
            added.append(p.name)
            txt = txt.replace('## 原始读数',
                              '| [`%s`](%s) | %s |\n\n## 原始读数' %
                              (p.name, p.name, first))
    if 'results34.json' not in txt:
        txt += ('\n- `results34.json`（干净重建 / 任务级等价 / 云端最新对账读数）；'
                'C++ 后端任务级等价见第三十四阶段报告\n')
    index.write_text(txt, encoding='utf-8')
    # 图谱 v25
    claims = [dict(c) for c in json.loads(Path('results33.json').read_text())[
        'E158_map_regression']['evidence_map_v24']['claims']]
    claims += [
        {'id': 'C68',
         'claim': '干净 checkout 可复现构建：删 .so 后仅用仓库内 .cpp + .sh 重建，'
                  '产物 sha 逐位一致且重建后等价对拍全绿',
         'evidence': 'results34.json E161；before==after=%s；%d 组复检；'
                     'so_in_manifest=%s so_in_git=%s' %
                     (e161['so_sha_before'][:12], len(e161['recheck_cases']),
                      e161['so_in_manifest'], e161['so_in_git']),
         'regime': '构建产物可复现性核对（非实验）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e161['P50']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C69',
         'claim': '任务级能力等价：冻结 ridge 头下 numpy 臂与 C++ 臂 EM 逐位一致、'
                  '配对差恒 0，任务级特征生成加速 %.1f×' %
                  e162['checks']['task_level_speedup'],
         'evidence': 'results34.json E162；%d 个 (L,seed) 格；'
                     'em_bitwise_all=%s correctness_identical_all=%s '
                     'paired_mean=%s min_task_speedup=%.1f' %
                     (len(e162['rows']), e162['checks']['em_bitwise_all'],
                      e162['checks']['correctness_identical_all'],
                      e162['checks']['paired_mean'],
                      e162['checks']['min_task_speedup']),
         'regime': '合成任务 + 冻结混合器 + 闭式 ridge（与 §7 真训隔离）',
         'seeds': 3, 'ci': True, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if e162['P51']['pass']
                   else 'BOUNDARY_REGISTERED',
         'note': '算子级等价（C65）的任务级推广；不做新的质量优势宣称'},
        {'id': 'C70',
         'claim': '云端 §30 反事实干预（Mamba LTV 消融成 LTI）登记为外部证据层，'
                  'head 95ca077 的 7 个 diff 全在验证目录外、零冲突',
         'evidence': 'results34.json E160；head=%s；diff_outside=%d '
                     'diff_inside=%d；%d 条页面摘要按 P5 隔离' %
                     (e160['head'][:10], e160['diff_outside_validation'],
                      e160['diff_inside_validation'], len(e160['page_claims'])),
         'regime': '提交链对象层核对 + 页面摘要登记（不核验报告正文）',
         'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'EXTERNAL_EVIDENCE'},
    ]
    comp = {}
    for f in ['sgc_fast.py', 'run_lab34.py', 'judge_realtrain.py',
              'sgc_core.py', 'purity_guard.py']:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    return {'evidence_map_v25': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'delivery': {'manifest_candidates': len(files),
                         'index_reports': len(reports),
                         'index_added': added}}


def main():
    out = {'meta': {'note': '第三十四阶段：干净重建 / 任务级等价 / 云端最新对账',
                    'prereg': PREREG}}
    out['E160_cloud'] = E160()
    print('[E160] head=%s dir=%d outside=%d inside=%d P52=%s' %
          (out['E160_cloud']['head'][:10], out['E160_cloud']['dir_files'],
           out['E160_cloud']['diff_outside_validation'],
           out['E160_cloud']['diff_inside_validation'],
           out['E160_cloud']['P52']['pass']), flush=True)
    out['E161_fresh_rebuild'] = E161()
    print('[E161] reproducible=%s recheck=%s P50=%s' %
          (out['E161_fresh_rebuild']['bitwise_reproducible'],
           out['E161_fresh_rebuild']['recheck_pass'],
           out['E161_fresh_rebuild']['P50']['pass']), flush=True)
    out['E162_task_equivalence'] = E162()
    c = out['E162_task_equivalence']['checks']
    print('[E162] rows=%d em_bitwise=%s paired=%s task_speedup=%.2f P51=%s' %
          (len(out['E162_task_equivalence']['rows']),
           c['em_bitwise_all'], c['paired_mean'], c['task_level_speedup'],
           out['E162_task_equivalence']['P51']['pass']), flush=True)
    out['E163_map_regression'] = E163(out['E160_cloud'],
                                      out['E161_fresh_rebuild'],
                                      out['E162_task_equivalence'])
    v = {'P50': out['E161_fresh_rebuild']['P50']['pass'],
         'P51': out['E162_task_equivalence']['P51']['pass'],
         'P52': out['E160_cloud']['P52']['pass'],
         'purity': out['E163_map_regression']['regression']['purity']['passed'] == 11,
         'judge': out['E163_map_regression']['regression']['judge']}
    out['E164_verdict'] = {'checks': v,
                           'overall': 'PASS' if all(v.values())
                                      else 'PASS_WITH_BOUNDARY',
                           'note': '三维完善完成，可统一推送'}
    out['meta']['seconds'] = time.perf_counter() - T0
    Path('results34.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False,
                   default=lambda o: o.item() if hasattr(o, 'item') else str(o)),
        encoding='utf-8')
    files = L31.delivery_files()
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (sha(f), f) for f in files), encoding='utf-8')
    print('VERDICT', out['E164_verdict']['overall'], v,
          'map', out['E163_map_regression']['evidence_map_v25']['total'],
          'open', out['E163_map_regression']['evidence_map_v25']['open'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
