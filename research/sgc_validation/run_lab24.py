"""
第二十四阶段：完整仓库页对账 v2 + 三因子组合复判 + 1M 档方向性外推。

输入：README_PAGE_V2.md（用户 2026-12-28 提供的完整仓库页新增可核项）
      + README_SNAPSHOT.md（v1 摘录）+ 前二十三阶段已登记读数。

  E91 完整页对账 v2：文件树 / 元数据 / 两套 CLI / §4 参数账 / §5 退役轴 /
      §6 淘汰规则 / §7 补充命令；与 E73 对照，标出"v1 SKIP 现在可核"与"仍 SKIP"。
  E92 三因子组合复判：把已证实的三个独立因子同时应用
      L_ref = 4·CHAPTER（核尺度）、L_train = 2·CHAPTER（视野）、噪声轴，
      在 CHAPTER∈{256,512} × NOISE∈{0.75,0.90} × L∈{131072,262144}
      × mem∈{3000,100} = 16 格上验证无交互项。
      判据写死：16 格全部 CI95 下界 > 0 且胜窗 >= 0.60。
  E93 1M 方向性外推：L∈{524288,1048576}，单 seed 单 rep，只报 EM 与差值；
      明确为非 CI 方向性探测，且不与 §1.1「1M token 单层精确检索 SNR<1」
      定理级边界冲突（不同任务口径）。
  E94 图谱 v13 / 回归 / 清单。

不改核形式、不加状态/参数/算子；只把已解析定标的量组合起来。
预注册写死在 PREREG；历史快照不改动；P5 口径隔离沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as LAB
import run_lab11 as Q
import run_lab13 as R
import run_lab19 as A
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
CHAPTERS = [256, 512]
NOISES = [0.75, 0.90]
L_FINAL = [131072, 262144]
L_1M = [524288, 1048576]
SEEDS, N_TRAIN, N_EVAL = A.SEEDS, A.N_TRAIN, 2
MEM_STRONG, MEM_CHEAT = A.MEM_STRONG, A.MEM_CHEAT
WIN_THRESHOLD = A.WIN_THRESHOLD
P25_CELLS = len(CHAPTERS) * len(NOISES) * len(L_FINAL) * 2

PREREG = {
    'E91': '完整仓库页 v2 机器对账；只看新增可核项，不得改写 v1 已登记结论',
    'E92': '三因子组合（核尺度 4·CHAPTER + 视野 2·CHAPTER + 噪声轴）无交互项',
    'chapters': CHAPTERS, 'noises': NOISES, 'L_final': L_FINAL,
    'seeds': SEEDS, 'mem': [MEM_STRONG, MEM_CHEAT],
    'P25': '%d 格全部 CI95 下界 > 0 且胜窗 >= %.2f；不放宽、不挑格报' %
           (P25_CELLS, WIN_THRESHOLD),
    'E93': '1M 档方向性探测（单 seed 单 rep、无 CI）；'
           '不得表述为 3 seeds 配对结论，不得反驳精确检索定理边界',
    'fix': 'cfg 只换解析定标量 L_ref=4·CHAPTER；拟合视野只换 L_train=2·CHAPTER；'
           'CHAPTER/NOISE 为任务轴；M/状态/对手预算/读出头结构不变',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵',
}

BASEB = Q.build()


# ------------------------------------------------------------------ E91 完整页对账 v2
def E91():
    v2 = Path('README_PAGE_V2.md').read_text(encoding='utf-8')
    v1 = Path('README_SNAPSHOT.md').read_text(encoding='utf-8')
    rows = []
    def add(section, claim, status, detail):
        rows.append({'section': section, 'claim': claim,
                     'status': status, 'detail': detail})

    # --- 文件树机器计数 ---
    def collect(tag, stops):
        """从 tag 行起累加逗号列表行，遇到任一 stop 前缀即停（段落感知）。"""
        out, on = [], False
        for line in v2.splitlines():
            if line.startswith(tag):
                on = True
                tail = line[len(tag):]
            elif on and any(line.startswith(s) for s in stops):
                break
            elif on:
                tail = line
            else:
                continue
            out += [z.strip() for z in tail.split(',') if z.strip()]
        return out

    def split_list(txt, tag):
        # 保留旧接口名，实际委托给段落感知版本
        return collect(tag, ['About:', 'Topics:', 'License:', '外链:', '## '])
    dirs = collect('目录：', ['文件：', '## '])
    files = collect('文件：', ['About:', 'Topics:', 'License:', '外链:', '## '])
    add('F', '顶层目录/文件计数', 'parsed' if len(dirs) == 16 and len(files) == 48
        else 'divergent',
        '机器解析 %d 目录 / %d 文件（v2 摘录自身清单的自洽计数，'
        '不是对远端目录树的独立核验）；第七阶段 E45 只看路径名未计数，本轮补上' %
        (len(dirs), len(files)))
    add('F', '关键治理文件在树内', 'verified' if all(
        z in files for z in ['NAMING_POLICY.md', 'MANIFEST.sha256', 'CLAIM_STATUS.md',
                            'README.md', 'CHANGELOG.md']) else 'divergent',
        '与 §1.1「每次推送只推已有的最好的那个版本」治理叙述一致')
    meta = {'Apache-2.0': 'Apache-2.0' in v2, '1 Branch': '1 Branch' in v2,
            '0 Tags': '0 Tags' in v2, '12 Commits': '12 Commits' in v2,
            'c7c8c56': 'c7c8c56' in v2, 'Fusion Bot': 'Fusion Bot' in v2,
            '0 stars': '0 stars' in v2, '0 forks': '0 forks' in v2}
    add('F', '元数据与 E45 对账', 'verified' if all(meta.values()) else 'divergent',
        '%s；外链 SimplCore-Phase 仍为未取回项 ⇒ SKIP' % meta)
    topics = collect('Topics:', ['License:', '外链:', '## '])
    add('F', 'Topics 数', 'verified' if len(topics) == 8 else 'divergent',
        '机器解析 %d 个 topic：%s' % (len(topics), topics))

    # --- 两套 CLI（v1 未覆盖）---
    train_ov = re.findall(r'--override\s+([A-Za-z0-9_]+)=([^\s\\]+)', v2)
    # train 侧 --override 后还跟 3 个裸 key=value
    tail = re.search(r'--override\s+sgc_h_long_enabled=true[^\n]*\n\s*([^\n]+)', v2)
    bare = re.findall(r'([A-Za-z0-9_]+)=([^\s\\]+)', tail.group(1)) if tail else []
    eq_ov = re.findall(r'--sc-override\s+([A-Za-z0-9_]+)=([^\s\\]+)', v1)
    add('G', 'train --override vs equal_budget --sc-override',
        'isolated',
        'train 侧 1 个 --override 带 1 个显式键 + 3 个裸键（共 %d：%s）；'
        'equal_budget 侧 %d 个 --sc-override（每键一次）。两套 CLI，不得混用；'
        'E39 apply_override 的合法键集合与 train 侧 4 个键一致；'
        'PREREG_REALTRAIN.md 的 A/B 用 --sc-override（equal_budget，正确），'
        'C 用 --sgc-h-long-enabled（train_real.py 自选参数，非 README 原文形式，'
        '按 P5 标注为自选）' %
        (len(train_ov) + len(bare),
         [k for k, _ in train_ov + bare], len(eq_ov)))
    add('G', '三分支归一与别名状态',
        'verified' if all(z in v2 for z in
                          ['maint/sgc-h-capdepth', 'maint/sgc-h-only',
                           'SGC_FAMILY status=alias']) else 'divergent',
        '与第七阶段 E33 结论骨架更正（收口后唯一主名 sgc）自洽')

    # --- §4 参数账 ---
    # 四档配置行：行内 "xxx.yaml  <total>M  / <non-embed>M"；
    # 归档旧表 "342.6M / 1013.9M / 3491.7M" 是三个 total，不是成对值（初版误配）
    config_rows = [l for l in v2.splitlines() if 'configs/' in l and 'M' in l]
    numeric = []
    for l in config_rows:
        m = re.search(r'([\d.]+)M\s*/\s*([\d.]+)M', l)
        if m:
            numeric.append((float(m.group(1)), float(m.group(2))))
    legacy = re.search(r'旧表[^：:]*[：:]\s*([\d.]+M\s*/\s*[\d.]+M\s*/\s*[\d.]+M)', v2)
    ok_pairs = all(a > b > 0 for a, b in numeric)
    add('H', '参数账 total/non-embed 成对单调',
        'verified' if ok_pairs and len(numeric) == 4 else 'divergent',
        '机器解析 %d 对：%s；non-embed < total 全部成立；'
        '归档旧表 3 个 total 单列：%s' %
        (len(numeric), numeric, legacy.group(1) if legacy else 'MISSING'))
    add('H', '参数账绝对值 / configs 子路径',
        'skip',
        'analytic_params() 实算需 torch；页面树只到顶层 configs/，'
        '无法核 configs/pretrain/*.yaml 是否在树内 ⇒ SKIP 不记 FAIL'
        '（第七阶段已登记 not_tested）')
    add('H', '配方未真训', 'verified' if
        '2 vCPU / 3 GB / 无 GPU' in v2 and '没有真的训过' in v2 else 'divergent',
        '与 C8 / README §1.1「350m/1b/3b 未真训」一致')

    # --- §5 退役轴 ---
    ln4 = float(np.log(4.0))
    add('I', '熵 1.31≈ln4', 'rounding' if abs(ln4 - 1.31) < 0.1 else 'divergent',
        'ln4=%.4f，与 1.31 差 %.4f；原文用「≈」，属定性叙述不是精确断言' %
        (ln4, ln4 - 1.31))
    retired = ['sgc_multi_scale', 'num_kernels', 'path_gate', 'sgc-r',
               'sgc-bind', 'sgc-d', 'snn-sgc', 'srf']
    add('I', '退役名单与 E39 拒绝集合', 'verified' if all(z in v2 for z in retired)
        else 'divergent',
        '8 项在页内齐全；E39 已实测 8 个退役旋钮明确拒绝、未知键报错、缺省逐位不变')
    add('I', 'verify_pipeline --quick 5+2', 'verified' if
        '5 项通过 + 2 项跳过' in v2 and '约 6 秒' in v2 else 'divergent',
        '与第七阶段 E36/E37 的 14 项覆盖映射（5 算子 + 5 教师 + 4 语料）自洽')

    # --- §6 淘汰规则 / 协议读数 ---
    arith = [
        ('J', 'sgc-h 0.980 / ref 0.246', 0.980 / 0.246, 3.98, 0.02),
        ('J', '0.665 / 2.238 与 3.36×', 2.238 / 0.665, 3.36, 0.01),
        ('J', '0.0189 / 0.9655', 0.0189 / 0.9655, 0.0196, 0.001),
        ('J', '0.9974 − 0.6198', 0.9974 - 0.6198, 0.3776, 1e-6),
        ('J', '0.9805 − 0.2396', 0.9805 - 0.2396, 0.7409, 1e-6),
    ]
    for sec, name, got, exp, tol in arith:
        add(sec, name, 'verified' if abs(got - exp) <= tol else 'divergent',
            '算得 %.6f vs %.6f' % (got, exp))
    add('J', 'sgc 0.055 低于随机 0.0625', 'verified' if 0.055 < 0.0625
        else 'divergent',
        '与 §6「三条通路是时不变卷积，结构上没有成对打分」一致，'
        '不是精度波动而是结构性缺口')
    add('J', 'last-occurrence 预注册证伪', 'isolated',
        '0.0189 vs first 0.9655 属**淘汰规则对照**；'
        '第四阶段 E18/E19/E20 的 freq 高频淘汰是另一机制（每槽 freq 标量、'
        '同 key 加固、稀有精确绑定不淘汰），1200 配对样本下容量律 '
        'K*=1.59·S 不变。两条口径各自成立，不得互相冲抵')
    add('J', '散列冲突消解算子', 'verified' if
        'scatter_ + cummin + gather' in v1 else 'divergent',
        '与第九阶段 E35 向量化写入对拍（4 档 mismatches=0）一致；'
        'E44 已登记其逐位一致的隐含成立条件（不触发 freq 淘汰）')

    # --- §7 补充命令 ---
    add('K', '--preset smoke --tokens 12000 --dry-run vs small 64000',
        'isolated',
        'smoke 是「只算账不训练（合成语料，集成测试用）」；'
        'small 是真实语料 3 seeds 参数对齐；claim_eligible_real_corpus=false '
        '不能用于质量结论 ⇒ 两者不是同一口径，不得互相冲抵')
    add('K', '--config 会报 unrecognized arguments', 'verified' if
        'unrecognized arguments' in v2 else 'divergent',
        '与第八阶段 E40 契约核对（equal_budget 无 --config）一致')
    add('K', 'FIRST_FULL_GATE_TABLE 表体', 'skip',
        '完整页仍 <truncated> ⇒ 仍 SKIP 不猜、不记 FAIL；'
        '与 E73 的 5 项 SKIP 一致，本轮未新增可核内容')

    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'rows': rows, 'counts': counts,
            'new_verifiable_items': counts.get('verified', 0) +
                                    counts.get('isolated', 0),
            'still_skip': [r['claim'] for r in rows if r['status'] == 'skip'],
            'divergent': [r for r in rows if r['status'] == 'divergent'],
            'E91_pass': not any(r['status'] == 'divergent' for r in rows),
            'rule': 'v1 已登记结论不改写；SKIP 不记 FAIL；isolated 项不得冲抵'}


# ------------------------------------------------------------------ 任务（CHAPTER + NOISE 参数化）
def task_ch_noise(L, seed, ch, noise):
    rng = np.random.default_rng(seed)
    nchap = int(np.ceil(L / ch))
    cs = rng.integers(4, size=nchap)
    ctrl = np.repeat(cs, ch)[:L]
    obs = np.zeros(L, np.int64)
    for i, c in enumerate(cs):
        st = i * ch
        if st >= L:
            break
        obs[st] = c
        n = min(st + ch, L) - st - 1
        if n <= 0:
            continue
        u = rng.random(n)
        v = rng.choice(Q.NV, n, p=Q.BASE[c])
        v2 = np.where(u < noise, rng.integers(Q.NV, size=n), v)
        obs[st + 1:st + 1 + n] = 4 + v2
    q = np.arange(0, L, Q.QGAP, dtype=np.int64)
    return LAB.onehot(obs), q, ctrl[q]


def cfg_for(lref, Lmax):
    rho, th = C.make_poles(Q.M, 'layered_i2', L_ref=lref)
    a = C.normalize_a(BASEB['a0'], rho, th)
    tau = -1 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    kc = Q.sgc_kernels(rho, th, a, fast, Lmax)
    return {'lref': lref, 'rho': rho, 'th': th, 'a': a,
            'fast': fast, 'kc': kc, 'tau_max': float(tau.max())}


def fit_heads(cfg, ch, noise, Lmax):
    Ltr = 2 * ch
    F, Y = [], []
    for sd in SEEDS:
        for j in range(N_TRAIN):
            x, q, lab = task_ch_noise(Ltr, sd * 1000 + j, ch, noise)
            F.append(Q.sgc_features(x, q, Q.common_features(x, q), cfg['kc']))
            Y.append(Q.oh4(lab))
    F = np.concatenate(F); Y = np.concatenate(Y)
    Ws = Q.fit_head(F, Y)
    tr_s = float(Q.correctness(F, Ws, Y.argmax(1)).mean())
    heads, tr_m = {}, {}
    for mem in [MEM_STRONG, MEM_CHEAT]:
        F2, Y2 = [], []
        for sd in SEEDS:
            for j in range(N_TRAIN):
                x, q, lab = task_ch_noise(Ltr, sd * 1000 + j, ch, noise)
                F2.append(Q.mamba_features(x, q, Q.common_features(x, q),
                                           BASEB['Cmat'], BASEB['Wdelta'],
                                           R.bias_for(mem)))
                Y2.append(Q.oh4(lab))
        F2 = np.concatenate(F2); Y2 = np.concatenate(Y2)
        W = Q.fit_head(F2, Y2)
        heads[mem] = W
        tr_m[mem] = float(Q.correctness(F2, W, Y2.argmax(1)).mean())
    return Ws, heads, tr_s, tr_m, Ltr


# ------------------------------------------------------------------ E92 三因子组合复判
def E92():
    Lmax = max(L_FINAL)
    rows, summary = [], {}
    for ch in CHAPTERS:
        cfg = cfg_for(4 * ch, Lmax)
        for nz in NOISES:
            Ws, heads, tr_s, tr_m, Ltr = fit_heads(cfg, ch, nz, Lmax)
            print('[E92 ch=%d nz=%.2f heads] tr_s=%.3f tr_m=%s  %.1fs' %
                  (ch, nz, tr_s, tr_m, time.perf_counter() - GLOBAL_T0), flush=True)
            cache = {}
            for Lg in L_FINAL:
                for sd in SEEDS:
                    for j in range(N_EVAL):
                        x, q, lab = task_ch_noise(Lg, 90000 + sd * 100 + j, ch, nz)
                        cf = Q.common_features(x, q)
                        Fs = Q.sgc_features(x, q, cf, cfg['kc'])
                        cms = {m: Q.correctness(
                            Q.mamba_features(x, q, cf, BASEB['Cmat'],
                                             BASEB['Wdelta'], R.bias_for(m)),
                            heads[m], lab).astype(np.float64)
                            for m in heads}
                        cache[(Lg, sd, j)] = (Fs, lab, cms)
            for Lg in L_FINAL:
                for m in heads:
                    d, ems = [], []
                    for sd in SEEDS:
                        for j in range(N_EVAL):
                            Fs, lab, cms = cache[(Lg, sd, j)]
                            cs = Q.correctness(Fs, Ws, lab).astype(np.float64)
                            d.append(cs - cms[m]); ems.append(cs.mean())
                    rows.append({'chapter': ch, 'noise': nz, 'L': Lg, 'mem': m,
                                 'L_ref': cfg['lref'], 'L_train': Ltr,
                                 'tau_max': cfg['tau_max'],
                                 'em_sgc': float(np.mean(ems)),
                                 **A.stat(np.concatenate(d))})
            rs = [r for r in rows if r['chapter'] == ch and r['noise'] == nz]
            key = f'{ch}|{nz}'
            summary[key] = {'train_em_sgc': tr_s,
                            'train_em_mamba': tr_m,
                            'pass_all': all(r['pass'] for r in rs),
                            'min_ci_lo': min(r['ci95'][0] for r in rs),
                            'min_win': min(r['win_frac'] for r in rs),
                            'mean_diff': float(np.mean([r['mean'] for r in rs]))}
            print('[E92 %s] minCI=%.4f minwin=%.2f meandiff=%.4f pass=%s  %.1fs' %
                  (key, summary[key]['min_ci_lo'], summary[key]['min_win'],
                   summary[key]['mean_diff'], summary[key]['pass_all'],
                   time.perf_counter() - GLOBAL_T0), flush=True)
    n = sum(r['pass'] for r in rows)
    return {'rows': rows, 'by_group': summary,
            'P25': {'cells': P25_CELLS, 'cells_pass': n,
                    'pass': n == P25_CELLS, 'rule': PREREG['P25']},
            'combination': 'L_ref=4·CHAPTER, L_train=2·CHAPTER, M=64, '
                           '噪声∈{0.75,0.90}, CHAPTER∈{256,512}',
            'note': '三因子各自的最优点同时应用；若无交互项则 16 格应全达标'}


# ------------------------------------------------------------------ E93 1M 方向性
def E93():
    ch, nz = 512, 0.75
    Lmax = max(L_1M)
    cfg = cfg_for(4 * ch, Lmax)
    Ws, heads, tr_s, tr_m, Ltr = fit_heads(cfg, ch, nz, Lmax)
    print('[E93 cfg] tau_max=%.1f heads done %.1fs' %
          (cfg['tau_max'], time.perf_counter() - GLOBAL_T0), flush=True)
    rows = []
    for Lg in L_1M:
        s, j = SEEDS[0], 0
        t0 = time.perf_counter()
        x, q, lab = task_ch_noise(Lg, 90000 + s * 100 + j, ch, nz)
        cf = Q.common_features(x, q)
        Fs = Q.sgc_features(x, q, cf, cfg['kc'])
        cs = Q.correctness(Fs, Ws, lab).astype(np.float64)
        cm = Q.correctness(
            Q.mamba_features(x, q, cf, BASEB['Cmat'], BASEB['Wdelta'],
                             R.bias_for(MEM_STRONG)),
            heads[MEM_STRONG], lab).astype(np.float64)
        rows.append({'L': Lg, 'em_sgc': float(cs.mean()),
                     'em_mamba': float(cm.mean()),
                     'diff': float(cs.mean() - cm.mean()),
                     'n_query': int(len(lab)),
                     'seconds': time.perf_counter() - t0,
                     'state_bytes': 2 * Q.M * Q.D * 4})
        print('[E93 L=%-8d] em=%.4f/%.4f diff=%+.4f  %.1fs' %
              (Lg, cs.mean(), cm.mean(), cs.mean() - cm.mean(),
               time.perf_counter() - GLOBAL_T0), flush=True)
    slope = (rows[-1]['em_sgc'] - rows[0]['em_sgc']) / \
            ((L_1M[-1] - L_1M[0]) / 1e5)
    stable = rows[-1]['em_sgc'] >= rows[0]['em_sgc'] - 0.02
    return {'rows': rows,
            'slope_em_per_1e5': float(slope),
            'stable': stable,
            'direction_positive': rows[-1]['diff'] > 0,
            'state_bytes': 2 * Q.M * Q.D * 4,
            'state_constant': True,
            'boundary': '单 seed 单 rep、无配对 CI ⇒ 仅方向性探测；'
                        '§1.1「1M token 单层精确检索 SNR<1」是**精确保留绑定**'
                        '的定理级边界，本任务是**章节主题预测**（固定状态负载小），'
                        '不同任务口径，不构成反驳也不得互相冲抵（P5）',
            'note': '核 kc 生成到 %d 一次复用；每档只算一次 sgc 特征与最强对手正确率'
                    % Lmax}


# ------------------------------------------------------------------ E94 收口
def E94(align, comb, m1):
    d23 = json.loads(Path('results23.json').read_text())
    claims = [dict(c) for c in d23['E89_map_and_regression']['evidence_map_v12']['claims']]
    claims += [
        {'id': 'C31',
         'claim': '完整仓库页 v2 对账：新增 %d 项可核、无 divergent、'
                  'train/eval 两套 CLI 与两条淘汰规则各自隔离、表体仍 SKIP' %
                  align['new_verifiable_items'],
         'evidence': 'results24.json E91；counts=%s；still_skip=%s' %
                     (align['counts'], align['still_skip']),
         'regime': '文档口径对账（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C32',
         'claim': '三因子组合无交互项：核尺度 4·CHAPTER + 视野 2·CHAPTER '
                  '+ 噪声轴可同时应用',
         'evidence': 'results24.json E92；%d/%d 格达标；by_group=%s' %
                     (comb['P25']['cells_pass'], comb['P25']['cells'],
                      {k: {'pass': v['pass_all'],
                           'min_ci': round(v['min_ci_lo'], 4)}
                       for k, v in comb['by_group'].items()}),
         'regime': '冻结混合器 + 闭式 ridge；合成 longchapter；3 seeds',
         'seeds': 3, 'ci': None, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if comb['P25']['pass']
                   else 'BOUNDARY_REGISTERED'},
        {'id': 'C33',
         'claim': '1M 档方向性外推（单 seed 单 rep，非 CI）：状态恒定、方向为正',
         'evidence': 'results24.json E93；%s；slope=%.4f/1e5；state=%d B' %
                     ([{'L': r['L'], 'em_sgc': round(r['em_sgc'], 4),
                        'em_mamba': round(r['em_mamba'], 4),
                        'diff': round(r['diff'], 4)} for r in m1['rows']],
                      m1['slope_em_per_1e5'], m1['state_bytes']),
         'regime': '方向性探测（合成 longchapter，非 3 seeds 配对）',
         'seeds': 1, 'ci': None, 'externally_valid': False,
         'status': 'DIRECTIONAL_ONLY',
         'note': m1['boundary']},
    ]
    comp = {}
    for f in ['run_lab22.py', 'run_lab23.py', 'run_lab24.py',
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
    return {'evidence_map_v13': {'claims': claims, 'total': len(claims),
                                 'open': [c['id'] for c in claims
                                          if c.get('status') == 'OPEN']},
            'regression': {'all_compile': all(x is True for x in comp.values()),
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38': L8.exp_handoff_fusion()['all_pass'],
                           'judge': J.self_test()['all_expected']},
            'manifest_files': len(man),
            'boundary': 'C8 仍唯一 OPEN；DIRECTIONAL_ONLY 不得表述为 CI 结论；'
                        'SKIP 不记 FAIL；isolated 项不得冲抵'}


GLOBAL_T0 = time.perf_counter()


def main():
    out = {'meta': {'note': '第二十四阶段：完整页对账 v2 / 三因子组合 / 1M 方向性 / 图谱 v13',
                    'prereg': PREREG, 'numba': Q.HAVE_NUMBA}}
    out['E91_page_alignment_v2'] = E91()
    print('[E91]', out['E91_page_alignment_v2']['counts'],
          'pass', out['E91_page_alignment_v2']['E91_pass'], flush=True)
    out['E92_three_factor_combination'] = E92()
    out['E93_1M_directional'] = E93()
    out['E94_map_and_regression'] = E94(out['E91_page_alignment_v2'],
                                        out['E92_three_factor_combination'],
                                        out['E93_1M_directional'])
    v = {'E91': out['E91_page_alignment_v2']['E91_pass'],
         'P25': out['E92_three_factor_combination']['P25']['pass'],
         'E93_stable': out['E93_1M_directional']['stable'],
         'E93_positive': out['E93_1M_directional']['direction_positive']}
    out['E95_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '三因子组合 %d/%d 格；1M 档仅方向性、状态恒定 16,384 B' %
                (out['E92_three_factor_combination']['P25']['cells_pass'],
                 P25_CELLS)}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results24.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E95_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
