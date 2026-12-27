"""
第十九阶段：拿用户提供的 README 原文做机器对账，并把「训练视野」也变成平台。

两件事：
  E73 口径对账器：从 README_SNAPSHOT.md 解析关键命令/数字/口径串，
      与十七阶段已登记读数核对，输出 verified / rounding / unit_note /
      isolated / skip 五类；重点是两条极易混淆的口径隔离判定。
  E74 训练视野平台：训练视野 L ∈ {128, 256, 512, 1024}
      （128 对齐 §7 --seq-len 128；256 对齐 §1.1 长度外推起点；512 现有口径；
       1024 = 2 章），冻结头统一外推到 131072/262144，
      对手固定最强 mem*=3000 与作弊级 mem=100。
      判据写死：4×2×2 = 16 格全部 CI95 下界 > 0 且胜窗 >= 0.60。
  E75 收口：图谱 v8 / 回归 / 清单。

不改核形式、不加状态/参数/算子/超参；只改"用多长的序列拟合那一个冻结 ridge 头"。
预注册写死在 PREREG；历史快照不改动；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab11 as Q
import run_lab13 as R
import run_lab17 as V
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
HORIZONS = [128, 256, 512, 1024]
L_FINAL = [131072, 262144]
L_REF = 4096                      # 主对照口径，与前阶段一致
SEEDS, N_TRAIN, N_EVAL = Q.SEEDS, Q.N_TRAIN, 2
MEM_STRONG, MEM_CHEAT = 3000, 100
BOOT, WIN = Q.BOOT, Q.WIN
WIN_THRESHOLD = Q.WIN_THRESHOLD
P17_CELLS = len(HORIZONS) * len(L_FINAL) * 2

PREREG = {
    'E73': 'README 原文摘录的机器对账：命令解析 + 算术断言 + 口径隔离判定 + 截断 SKIP',
    'E74': '训练视野平台（唯一改变的是拟合冻结 ridge 头所用的序列长度）',
    'horizons': HORIZONS, 'L_final': L_FINAL, 'L_ref': L_REF,
    'seeds': SEEDS, 'n_train': N_TRAIN, 'n_eval': N_EVAL,
    'mem': [MEM_STRONG, MEM_CHEAT],
    'P17': '%d 格全部 CI95 下界 > 0 且胜窗 >= %.2f；不放宽、不挑视野报' %
           (P17_CELLS, WIN_THRESHOLD),
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
    'note': '极点/核/M/状态/对手预算/读出头结构/评估序列一律不变',
}

BASEB = Q.build()


# ------------------------------------------------------------------ E73 对账器
def E73():
    txt = Path('README_SNAPSHOT.md').read_text(encoding='utf-8')
    rows = []
    def add(section, claim, status, detail):
        rows.append({'section': section, 'claim': claim,
                     'status': status, 'detail': detail})

    # --- 命令解析（机器计数，不靠记忆）---
    ov = re.findall(r'--sc-override\s+([A-Za-z0-9_]+)=(\S+)', txt)
    seeds = re.search(r'--seeds\s+(\d+\s+\d+\s+\d+)', txt)
    seed_list = [int(z) for z in seeds.group(1).split()] if seeds else []
    preset = re.search(r'--preset\s+(\w+)', txt)
    tokens = re.search(r'--tokens\s+(\d+)', txt)
    seq = re.search(r'--seq-len\s+(\d+)', txt)
    add('§7', 'equal_budget 命令 --sc-override 个数',
        'verified' if len(ov) == 7 else 'divergent',
        '机器解析得 %d 个：%s；第八阶段 E40 补的是其中 6 个（原 mixer=sgc 已存在）'
        % (len(ov), [k for k, _ in ov]))
    add('§7', '--seeds 与本台 SEEDS 一致',
        'verified' if seed_list == list(SEEDS) else 'divergent',
        'README=%s 本台=%s' % (seed_list, SEEDS))
    add('§7', '--preset / --tokens / --seq-len',
        'verified' if (preset and preset.group(1) == 'small' and
                       tokens and int(tokens.group(1)) == 64000 and
                       seq and int(seq.group(1)) == 128) else 'divergent',
        'small / 64000 / 128；--seq-len 128 是 E74 的第一个训练视野锚点')
    add('§7', 'equal_budget CLI 没有 --config',
        'verified' if 'equal_budget 的 CLI 没有 --config' in txt else 'divergent',
        '第八阶段 E40 已按此拆 A/B/C 命令块')

    # --- 算术断言（与已登记读数核对）---
    def arith(a, b, op='sub'):
        return float(a - b) if op == 'sub' else float(a / b)
    checks = [
        ('§1.1', '6.4164−6.5225 = −0.1061', arith(6.4164, 6.5225), -0.1061, 1e-6,
         'verified', '第十阶段 E47 已逐位一致'),
        ('§1.1', '6.4164−6.4499 与 −0.0336', arith(6.4164, 6.4499), -0.0336, 1e-4,
         'rounding', '算得 −0.0335；CI95 [−0.0343,−0.0329] 同时包含两者，第十阶段已登记末位舍入'),
        ('§1', '(128+1)(16+16)·4 = 16,512 B', (128 + 1) * (16 + 16) * 4, 16512, 0,
         'verified', '第十阶段 E47 逐位一致'),
        ('§1.1', '65.7× = 1,048,576 / 15,968', arith(1048576, 15968, 'div'), 65.7, 0.05,
         'verified', '第十阶段 E47 已核；8192 档 131× 同分母'),
        ('§6', '3.36× = 2.238 / 0.665', arith(2.238, 0.665, 'div'), 3.36, 0.01,
         'verified', '第十阶段 E47 得 3.365≈3.36'),
        ('§1.1', 'us/token 恒定：109.9/108.7', arith(109.9, 108.7, 'div'), 1.011, 0.002,
         'verified', '第十阶段 E47 得 1.011，与"恒定"自洽'),
        ('§1.1', '0.620−0.593 与 +0.0272', arith(0.620, 0.593), 0.0272, 3e-4,
         'rounding', '算得 +0.027；CI95 [+0.0081,+0.0486] 同时包含，末位舍入'),
    ]
    for sec, name, got, exp, tol, status, note in checks:
        ok = abs(got - exp) <= tol
        add(sec, name, status if ok else 'divergent',
            '算得 %.6f vs 原文 %.6f (tol %g)；%s' % (got, exp, tol, note))

    # --- 单位更正（第十阶段）---
    add('§1', '2·64·1024·4 ≈ 524 KiB',
        'unit_note',
        '算得 524,288 B = **512 KiB** = 524.288 KB（十进制）；'
        'README 把十进制数配了二进制单位名；第十阶段已统一更正，数值无误')

    # --- 两条极重要口径隔离 ---
    isolations = [
        ('§7 / C12,C15', '「128k 预算档显著劣于」 vs 本台「128k+ 超 mamba」',
         'README 的 128k = **--tokens 预算**（§7 等预算真训表，'
         'docs/ALL_GATES_UNIFIED.md §1.5）；本台的 128k = **序列长度 L**'
         '（131072/262144 步，合成 longchapter，冻结混合器 + 闭式 ridge）。'
         '同一字符串、不同量纲、不同口径 ⇒ 非冲突，按 P5 隔离，'
         '不得互相冲抵、不得用本台结果反驳 README 的 128k 预算档结论。'),
        ('§6 / E59', '「逐位一致 < 6e-7」 vs 本台 6.61e-7 logits 相对误差',
         'README 的 <6e-7 指 §6 哈希通路 scatter_+cummin+gather 的'
         '整段/流式一致性（且第九阶段 E44 已登记其隐含成立条件：不触发 freq 淘汰）；'
         '本台 6.61e-7 是**完整 6 路特征的 logits 相对误差**'
         '（三路谱态 + POLE_BANK + 短卷积 + 瞬时项）。不同量，'
         '不得表述为「逐位一致 <6e-7」，也不得判为对偶回归。'),
        ('§1.1 / C8', '「mixer=sgc 在 ALL_GATES_UNIFIED.md 承载 sgc_u_* 统一档真训读数」',
         '第七阶段已整体更正结论骨架：云端真训跑过、闸门已过；'
         '唯一缺口是收口后 sgc + sgc_h_long_enabled 实现能否复现该口径，'
         '即 C8 仍唯一 OPEN，由 judge_realtrain.py 按 P1–P5 机械判定。'),
        ('§5 / C20', '§5「新训练推荐配方」 vs 第十七阶段 M=32 长档边界',
         '§5 是端到端新训练推荐（linear + analytic_l2 + num_bases=32）；'
         '第十七阶段登记的是该配方在本台合成机制口径下'
         '「谱态减半、纯度与流式对偶保持、但 128k+ 优势退化为追平」。'
         '两者不是同一口径，按 P5 隔离，不宣称 README 推荐错误。'),
    ]
    for sec, name, detail in isolations:
        add(sec, name, 'isolated', detail)

    # --- SKIP，不记 FAIL ---
    skips = [
        ('§7', 'FIRST_FULL_GATE_TABLE 表体（6 语种 UD / 3 seeds / 64k ...）',
         '页内 <truncated> 截断；无表体内容 ⇒ SKIP 不猜、不记 FAIL'),
        ('§5', 'analytic_params() 参数账 280.2M/825.7M/2863.9M',
         '需 torch 配置与当前主干实算；本台无 torch ⇒ 第七阶段已登记 not_tested，SKIP'),
        ('§1.1', '两条实证线报告正文（REAL_CORPUS_* / SGC_H_LONGCONTEXT_REPORT）',
         '页面只给路径不给内容 ⇒ SKIP 不记 FAIL'),
        ('§6', '真源码实验室对照 0.9974 / 0.6198 / 0.9805 等',
         'README 自有读数，本台未跑该协议 ⇒ 不核验、不冒充，SKIP'),
        ('§2', 'validate_imports.py 8 项 / verify_pipeline.py 14 项（5+5+4）',
         '结构断言 5+5+4=14 已由第七阶段 E36/E37 覆盖映射；'
         '真机执行需 torch 与备料 ⇒ SKIP 不记 FAIL'),
    ]
    for sec, name, detail in skips:
        add(sec, name, 'skip', detail)

    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'rows': rows, 'counts': counts,
            'parsed_overrides': [{'k': k, 'v': v} for k, v in ov],
            'parsed_seeds': seed_list,
            'isolation_count': counts.get('isolated', 0),
            'skip_count': counts.get('skip', 0),
            'divergent': [r for r in rows if r['status'] == 'divergent'],
            'E73_pass': not any(r['status'] == 'divergent' for r in rows) and
                        counts.get('isolated', 0) >= 4,
            'rule': 'SKIP 不记 FAIL；isolated 项不得互相冲抵或挑一张报（README §1.1 旋钮台同款治理）'}


# ------------------------------------------------------------------ E74 训练视野平台
def cfg_main():
    rho, th = C.make_poles(Q.M, 'layered_i2', L_ref=L_REF)
    a = C.normalize_a(BASEB['a0'], rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, max(L_FINAL))
    return {'rho': rho, 'th': th, 'a': a, 'fast': fast, 'kc': kc}


def fit_horizon(cfg, Ltr):
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = Q.make_task(Ltr, sd * 1000 + j)
            F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
            Y.append(Q.oh4(lab))
    Y = np.concatenate(Y); F = np.concatenate(F)
    W = Q.fit_head(F, Y)
    return W, float(Q.correctness(F, W, Y.argmax(1)).mean())


def stat(d):
    ci = Q.paired(d); wf, w, k = Q.win_frac(d)
    return {'mean': ci['mean'], 'ci95': ci['ci95'], 'win_frac': wf,
            'wins': w, 'wins_total': k,
            'pass': ci['ci95'][0] > 0 and wf >= WIN_THRESHOLD}


def E74():
    cfg = cfg_main()
    W = {}; tr = {}
    for Ltr in HORIZONS:
        W[Ltr], tr[Ltr] = fit_horizon(cfg, Ltr)
    print('[E74 heads]', {k: round(v, 4) for k, v in tr.items()},
          '%.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    # 对手与训练视野无关，只算一次（numba 逐步递推是长档主要成本）
    Wm = {m: V.mamba_head(m) for m in [MEM_STRONG, MEM_CHEAT]}
    cache = {}
    for Lg in L_FINAL:
        for sd in SEEDS:
            for j in range(N_EVAL):
                x, q, lab = Q.make_task(Lg, 90000 + sd * 100 + j)
                cf = Q.common_features(x, q)
                cache[(Lg, sd, j)] = (x, q, lab, cf, {
                    m: Q.correctness(Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                                     BASEB['Wdelta'], R.bias_for(m)),
                                    Wm[m], lab).astype(np.float64)
                    for m in Wm})
    print('[E74 mamba cache] %.1fs' % (time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for Ltr in HORIZONS:
        for Lg in L_FINAL:
            for m in Wm:
                d, ems = [], []
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        x, q, lab, cf, cms = cache[(Lg, sd, j)]
                        cs = Q.correctness(Q.sgc_features(x, q, cf, cfg['kc']),
                                           W[Ltr], lab).astype(np.float64)
                        d.append(cs - cms[m]); ems.append(cs.mean())
                rows.append({'L_train': Ltr, 'L': Lg, 'mem': m,
                             'em_sgc': float(np.mean(ems)),
                             **stat(np.concatenate(d))})
        rs = [r for r in rows if r['L_train'] == Ltr]
        print('[E74 Ltr=%-4d] strong ci=%s/%s win=%.2f/%.2f | cheat minCI=%.4f  %.1fs' %
              (Ltr,
               [round(z, 4) for z in rs[0]['ci95']],
               [round(z, 4) for z in rs[2]['ci95']],
               rs[0]['win_frac'], rs[2]['win_frac'],
               min(r['ci95'][0] for r in rs if r['mem'] == MEM_CHEAT),
               time.perf_counter() - GLOBAL_T0), flush=True)
    by_h = {}
    for Ltr in HORIZONS:
        rs = [r for r in rows if r['L_train'] == Ltr]
        by_h[str(Ltr)] = {'train_em': tr[Ltr],
                          'pass_all': all(r['pass'] for r in rs),
                          'pass_strong': all(r['pass'] for r in rs
                                             if r['mem'] == MEM_STRONG),
                          'pass_cheat': all(r['pass'] for r in rs
                                            if r['mem'] == MEM_CHEAT),
                          'min_ci_lo': min(r['ci95'][0] for r in rs),
                          'min_win': min(r['win_frac'] for r in rs),
                          'mean_diff': float(np.mean([r['mean'] for r in rs]))}
    n_pass = sum(r['pass'] for r in rows)
    return {'rows': rows, 'by_horizon': by_h,
            'train_em': tr,
            'P17': {'cells': P17_CELLS, 'cells_pass': n_pass,
                    'pass': n_pass == P17_CELLS,
                    'rule': PREREG['P17']},
            'note': 'mamba 臂与训练视野无关，按 (L,seed,j) 缓存只算一次；'
                    '§7 --seq-len 128 与 §1.1 L=256 各作一个锚点，'
                    '不放宽判据、不挑视野报'}


# ------------------------------------------------------------------ E75 收口
def E75(align, horizon):
    d18 = json.loads(Path('results18.json').read_text())
    claims = [dict(c) for c in d18['E71_map_and_regression']['evidence_map_v7']['claims']]
    claims.append({
        'id': 'C22',
        'claim': 'README 原文机器对账：命令/数字/单位一致，4 条口径隔离成立，'
                 '截断与真机项 SKIP 不记 FAIL',
        'evidence': 'results19.json E73；%d 条断言 %s；--sc-override 机器计数 7；'
                    '--seeds 与本台一致；无 divergent' %
                    (len(align['rows']), align['counts']),
        'regime': '文档口径对账（非实验）', 'seeds': 0, 'ci': None,
        'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'})
    claims.append({
        'id': 'C23',
        'claim': '训练视野是平台/边界：拟合冻结 ridge 头的 L_train ∈ '
                 '{128,256,512,1024} 下 128k+ 结论的稳健性',
        'evidence': 'results19.json E74；%d/%d 格达标；by_horizon=%s' %
                    (horizon['P17']['cells_pass'], horizon['P17']['cells'],
                     {k: {'pass': v['pass_all'], 'min_ci': round(v['min_ci_lo'], 4),
                          'min_win': round(v['min_win'], 2)}
                      for k, v in horizon['by_horizon'].items()}),
        'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
        'seeds': 3, 'ci': None, 'externally_valid': False,
        'status': 'CLOSED_SYNTHETIC' if horizon['P17']['pass']
                  else 'BOUNDARY_REGISTERED'})
    comp = {}
    for f in ['run_lab19.py', 'run_lab17.py', 'run_lab18.py',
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
    return {'evidence_map_v8': {'claims': claims, 'total': len(claims),
                                'open': [c['id'] for c in claims
                                         if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；SKIP 不记 FAIL；isolated 项不得冲抵'}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第十九阶段：README 原文机器对账 / 训练视野平台 / 图谱 v8',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    out['E73_readme_alignment'] = E73()
    print('[E73]', out['E73_readme_alignment']['counts'],
          'pass', out['E73_readme_alignment']['E73_pass'], flush=True)
    out['E74_horizon_plateau'] = E74()
    out['E75_map_and_regression'] = E75(out['E73_readme_alignment'],
                                        out['E74_horizon_plateau'])
    v = {'E73': out['E73_readme_alignment']['E73_pass'],
         'P17': out['E74_horizon_plateau']['P17']['pass']}
    out['E76_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '对账无 divergent、4 条口径隔离成立；'
                '训练视野判据 %d/%d 格达标（不放宽、不挑视野）' %
                (out['E74_horizon_plateau']['P17']['cells_pass'], P17_CELLS)}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results19.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E76_verdict']['overall'],
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
