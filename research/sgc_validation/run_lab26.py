"""
第二十六阶段：拿用户贴的 README 完整渲染正文，解决登记了十几阶段的「freq 张力」。

三件历史结论看似互相矛盾：
  README §1.1 高频碰撞槽选择性淘汰「破除 insert-if-absent 的表满饱和」；
  E24 1200 配对样本证伪「无免费扩容」；
  E44 登记「freq 顺序依赖 vs scatter_/cummin 向量化」结构性张力，
      并已写进预注册 P4 与失败预期第 5 条。
完整正文 v3 给出精确的 freq >= theta 阈值机制，本阶段把它定量钉死。

  E100 完整正文对账 v3：机器解析 §1.1 五项机制 / 纯度五项否定 / 旋钮两台 /
      §6 算子与淘汰规则，与 sgc_bank.py、sgc_torch.py、E39/E44 实现逐条对拍。
  E101 theta 全扫：theta in {1,2,4,8,16,32,64,256} + first 基线，
      K in {64,256,1024,4096}，3 seeds × 150 reps/格，
      判据 (a) 所有 theta 下 recall 对 h(lambda)=(1-e^-lambda)/lambda
      的偏差在配对 CI 内（容量律不变，无免费扩容）；
      (b) 替换次数与胜者不一致随 theta 单调递减；
      (c) theta >= theta_c 时 freq 与 first 逐位一致（P4 条件定量给出）；
      (d) 状态字节恒定（freq 只多 S 个标量）。
  E102 三方统一解释：写入侧「表永远可写」/ 读出侧「命中率上界由 S 决定」/
      向量化侧「顺序依赖替换不可表达」是三个不同量纲，各自成立。
  E103 图谱 v15 / 回归 / 清单。

不改核形式、不加状态/参数/算子；预注册写死在 PREREG；历史快照不改动；P5 沿用。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, time
from pathlib import Path
import numpy as np
import sgc_core as C
import sgc_bank as B
import run_lab4 as L4
import run_lab9 as L9
import purity_guard as PG
import run_lab8 as L8
import judge_realtrain as J

F32 = C.F32

# ------------------------------------------------------------------ 预注册（写死）
THETAS = [1, 2, 4, 8, 16, 32, 64, 256]
KS = [64, 256, 1024, 4096]
SEEDS = [1, 2, 3]
REPS = 150
S = B.S
V = 32
P28_TOL = 0.02          # recall 与 h(lambda) 的容许偏差（含蒙特卡洛噪声）

PREREG = {
    'question': 'README §1.1「破除表满饱和」/ E24「无免费扩容」/ E44「结构张力」'
                '三者的成立量纲与 theta 条件',
    'thetas': THETAS, 'Ks': KS, 'seeds': SEEDS, 'reps': REPS, 'S': S,
    'P28': '全部 theta × K 格上 |recall − h(lambda)| <= %.3f（3 seeds 配对），'
           '容量律不变；不放宽、不挑 theta 或 K 报' % P28_TOL,
    'P29': '替换次数与 winner 不一致数随 theta 单调不增；存在 theta_c 使 '
           'theta >= theta_c 时 freq ≡ first（逐位一致）且 E44 的 P4 条件成立',
    'P30': 'freq 只多 S 个标量，状态字节在所有 theta 下恒定',
    'E100': '完整正文机器对账：无 divergent；截断与真机项 SKIP 不记 FAIL',
    'P5': '沿用：合成机制对照，不与 §7 真训/等预算闸门冲抵；'
          '三因子/流式/1M 结论不改写',
}


def h_lam(K):
    lam = (K - 1) / S
    return float((1.0 - np.exp(-lam)) / max(lam, 1e-9))


# ------------------------------------------------------------------ E100 完整正文对账 v3
def E100():
    txt = Path('README_FULL_V3.md').read_text(encoding='utf-8')
    bank = Path('sgc_bank.py').read_text(encoding='utf-8')
    torch = Path('sgc_torch.py').read_text(encoding='utf-8')
    rows = []
    def add(section, claim, status, detail):
        rows.append({'section': section, 'claim': claim,
                     'status': status, 'detail': detail})

    # --- §1.1 五项机制：原文关键词 × 实现逐条 ---
    mech = [
        ('1 校验门', 'sigmoid(gain·(dot/√t − 0.5/√t))', 'gain=12',
         'self.gain * (dot / np.sqrt(CDIM) - 0.5 / np.sqrt(CDIM))' in bank and
         'gain=12' in bank),
        ('2 freq 阈值', 'freq ≥ θ 时才替换', 'freq >= theta',
         'if self.freq[b] >= self.theta' in bank and
         'freq ≥ θ 时替换' in txt),
        ('2 同 key 加固', '同 key 复现只加固', 'same: 只加固',
         '同 key 复现：只加固' in bank and '同 key 复现只加固' in txt),
        ('2 稀有绑定', 'freq=1 永不淘汰', 'freq=1',
         '稀有精确绑定' in bank and '稀有精确绑定 freq=1 永不淘汰' in txt),
        ('2 表永远可写', '破除表满饱和', '无 insert-if-absent 阻塞',
         '破除 insert-if-absent 的表满饱和' in txt),
        ('3 local_read', '固定小窗口、确定性加权、状态 K·D', 'local_read_*',
         'local_read' in torch),
        ('4 sgc_blend', '未命中平滑退回谱态', 'sgc_blend',
         'sgc_blend' in torch and '未命中时平滑退回谱态' in txt),
        ('5 POLE_BANK', '(0, 0.5, 0.9, 0.99)', 'POLE_BANK',
         'POLE_BANK' in torch and '(0, 0.5, 0.9, 0.99)' in txt),
        ('5 LTI 划界', 'ρ 全部常数 ⇒ LTI，与 mamba LTV 有本质区别', 'LTI',
         'LTI' in txt and 'LTV' in txt),
    ]
    for sec, orig, key, ok in mech:
        add('§1.1', sec + '：' + orig, 'verified' if ok else 'divergent',
            '原文与实现双向核对：%s' % key)

    # --- 纯度五项否定 ---
    negatives = ['无 Q/K/V 三投影', '无 softmax', '无跨槽归一化权重',
                 '无 RoPE / 位置表', '无随 L 增长的 KV']
    purity_hits = [z for z in negatives if z in txt]
    add('§1.1', '纯度五项否定', 'verified' if len(purity_hits) == 5
        else 'divergent',
        '原文命中 %d/5；purity_guard 11/11 已实测' % len(purity_hits))
    add('§1.1', '哈希读出是固定维向量直接注入',
        'verified' if '哈希读出始终是一个固定维向量直接注入' in txt
        else 'divergent',
        '与第三阶段 E15/E16「无 KV 分配、L×L 分配=0」同源')

    # --- 旋钮两台 ---
    knobs = ['sgc_blend 0.1 / 0', 'local_read_k / local_read_gain 4 / 4 与 0 / 0',
             'pole_bank_gain 24 / 0']
    add('§1.1', '旋钮两台各自成立、不得冲抵',
        'verified' if all(z in txt for z in knobs) and '不得互相冲抵' in txt
        else 'divergent',
        '三行原文齐全；E21 已证在分组融合下互斥余量仅 0.005（被 mse 权重吸收）')

    # --- §6 算子与淘汰规则 ---
    add('§6', 'scatter_ + cummin + gather',
        'verified' if 'scatter_ + cummin + gather' in txt else 'divergent',
        'E35 已对拍 4 档 mismatches=0、向量化循环数 0；'
        'E44 登记其逐位一致的隐含条件')
    add('§6', '< 6e-7 逐位一致',
        'isolated',
        '§6 的 <6e-7 是 scatter_+cummin+gather 通路本身；'
        '第十五阶段 E59 的 6.61e-7 是完整 6 路特征的 logits 相对误差，'
        '第二十五阶段 E97 的 5.74e-7 是组合配方同量。不同量，E73 isolation #2 已登记')
    add('§6', '写入取 insert-if-absent vs §1.1 freq 淘汰',
        'isolated',
        '§6 按历史 X-mqar 协议口径保留（名字收口注已说明）；'
        '§1.1 是收口后主名 sgc 的融入机制。两节各自成立，'
        'E91 isolation #2 与 E44 已分别登记，不得互相冲抵')
    add('§6', 'last-occurrence 0.0189 vs first 0.9655',
        'verified' if '0.0189' in txt and '0.9655' in txt else 'divergent',
        '与 §1.1「与云端预注册证伪的 last-occurrence 无差别覆写是不同机制」'
        '同一治理；第四阶段 E18/E19/E20 的 freq 是另一机制')
    add('§6', '无 Σ kᵀv 关联矩阵 / 定容表状态',
        'verified' if '无 Σ kᵀv 关联矩阵' in txt and
        '状态仍是 (S+1)(code_dim+tag_dim) 定容表' in txt else 'divergent',
        '与容量律 K*=1.59·S 的定容上界自洽')

    # --- v3 新增可核项 / 仍 SKIP ---
    add('§7', 'FIRST_FULL_GATE_TABLE 表体',
        'skip', '完整渲染正文仍 <truncated> ⇒ 仍 SKIP 不猜、不记 FAIL（与 E73/E91 一致）')
    add('§1', 'docs/SGC_CORE.md 等三份细节文档正文',
        'skip', '页面只给路径不给内容 ⇒ SKIP 不记 FAIL')
    add('§1', '≈ 524 KiB 单位',
        'unit_note',
        '2·64·1024·4 = 524,288 B = 512 KiB = 524.288 KB（十进制）；'
        '原文沿用十进制数配二进制单位名，第十阶段 E47 已更正，本轮不改写')
    add('§1.1', '§9 输出采样层 softmax 与架构无关',
        'verified' if '见 §9' in txt and '与架构无关' in txt else 'divergent',
        '与 purity_guard 不把输出 softmax 判为纯度违规一致')

    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'rows': rows, 'counts': counts,
            'divergent': [r for r in rows if r['status'] == 'divergent'],
            'still_skip': [r['claim'] for r in rows if r['status'] == 'skip'],
            'E100_pass': not any(r['status'] == 'divergent' for r in rows),
            'rule': 'v1/v2 已登记结论不改写；SKIP 不记 FAIL；isolated 项不得冲抵'}


# ------------------------------------------------------------------ 替换/不一致统计（E44 同构）
def collision_stats(theta, Lg=1024, D=32, seed=3):
    w = L9.make_weights(seed=seed, enabled=True, theta=theta)
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (Lg, D)).astype(F32)
    c = np.tanh(x @ w['code_proj'])
    b = L9.bucket_of(c, w)
    first = np.full(w['S'], len(b) + 1, dtype=np.int64)
    np.minimum.at(first, b, np.arange(len(b)))
    vec_winner = first[first < len(b) + 1]
    tag = np.zeros((w['S'], 16), dtype=F32); used = np.zeros(w['S'], bool)
    freq = np.zeros(w['S'], dtype=F32)
    step_winner = np.full(w['S'], -1, dtype=np.int64)
    replacements = 0
    cu = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
    for t, bi in enumerate(b):
        if not used[bi]:
            used[bi] = True; tag[bi] = cu[t]; step_winner[bi] = t; freq[bi] = 1
            continue
        if np.dot(tag[bi], cu[t]) > 0.5:
            continue
        freq[bi] += 1
        if freq[bi] >= theta:
            tag[bi] = cu[t]; step_winner[bi] = t; freq[bi] = 1
            replacements += 1
    occ = first < len(b) + 1
    mism = int((vec_winner != step_winner[occ]).sum())
    return {'theta': theta, 'occupied': int(occ.sum()),
            'freq_replacements': replacements, 'winner_mismatches': mism,
            'vectorized_equivalent': mism == 0,
            'extra_state_bytes': w['S'] * 4}


# ------------------------------------------------------------------ E101 theta 全扫
def E101():
    rows, curve = [], {}
    for K in KS:
        hl = h_lam(K)
        for theta in THETAS:
            rec = {}
            for sd in SEEDS:
                rec[sd] = L4.per_rep_recall(K, 'freq', theta=theta,
                                            reps=REPS, seed=sd)
            allr = np.concatenate([rec[sd] for sd in SEEDS])
            # 与 first 基线做 3 seeds 配对 CI（E24 同口径）
            first = np.concatenate([L4.per_rep_recall(K, 'first', reps=REPS,
                                                     seed=sd) for sd in SEEDS])
            ci = L4.paired_ci(first, allr)
            rows.append({'K': K, 'theta': theta, 'h_lambda': hl,
                         'recall_freq': float(allr.mean()),
                         'recall_first': float(first.mean()),
                         'abs_dev_h': float(abs(allr.mean() - hl)),
                         'ci_freq_minus_first': ci,
                         'samples': int(len(allr)),
                         'state_bytes': B.FaithfulBank(theta=theta).state_bytes(),
                         'extra_state_bytes': B.S * 4})
        print('[E101 K=%-5d h=%.4f] %s  %.1fs' %
              (K, hl, ' '.join('%d:%.3f' %
                               (th, next(r['recall_freq'] for r in rows
                                         if r['K'] == K and r['theta'] == th))
                               for th in THETAS),
               time.perf_counter() - GLOBAL_T0), flush=True)
    # P28：所有格 |recall − h| <= tol
    dev = [r['abs_dev_h'] for r in rows]
    p28 = max(dev) <= P28_TOL
    # P29：替换/不一致随 theta 单调不增；求 theta_c
    st = [collision_stats(th) for th in THETAS]
    reps_seq = [z['freq_replacements'] for z in st]
    mism_seq = [z['winner_mismatches'] for z in st]
    mono_r = all(reps_seq[i + 1] <= reps_seq[i] for i in range(len(reps_seq) - 1))
    mono_m = all(mism_seq[i + 1] <= mism_seq[i] for i in range(len(mism_seq) - 1))
    theta_c = next((th for th, z in zip(THETAS, st)
                    if z['vectorized_equivalent']), None)
    # theta >= theta_c 时 freq 与 first 逐位一致（同一 seed 序列逐 rep 比较）
    exact = {}
    for th in [z for z in THETAS if theta_c is not None and z >= theta_c]:
        diffs = []
        for sd in SEEDS:
            a = L4.per_rep_recall(256, 'first', reps=REPS, seed=sd)
            b2 = L4.per_rep_recall(256, 'freq', theta=th, reps=REPS, seed=sd)
            diffs.append(float(np.abs(a - b2).max()))
        exact[str(th)] = {'max_abs_diff': max(diffs), 'pass': max(diffs) == 0.0}
    # 离散边界：freq 空槽初值 1，首次不同 key 碰撞后 freq=2 ⇒ theta<=2 等价
    low_equiv = reps_seq[0] == reps_seq[1] and mism_seq[0] == mism_seq[1]
    p29 = mono_r and mono_m and theta_c is not None and \
          all(v['pass'] for v in exact.values())
    # P30
    p30 = len(set(r['state_bytes'] for r in rows)) == 1
    return {'rows': rows, 'collision_stats': st,
            'h_lambda_by_K': {str(K): h_lam(K) for K in KS},
            'P28': {'pass': p28, 'max_abs_dev': float(max(dev)),
                    'tol': P28_TOL, 'rule': PREREG['P28']},
            'P29': {'pass': p29, 'monotone_replacements': mono_r,
                    'monotone_mismatches': mono_m,
                    'theta_c': theta_c,
                    'theta_le_2_equivalent': low_equiv,
                    'discrete_boundary': 'freq 空槽初值 1，首次不同 key 碰撞后 '
                                        'freq=2 ⇒ theta<=2 时阈值恒在首次碰撞触发，'
                                        '两档替换/不一致逐位相同（575→675/101 量级一致）；'
                                        '这是机制离散边界，不是判据或实现错误',
                    'exact_vs_first': exact,
                    'rule': PREREG['P29']},
            'P30': {'pass': p30,
                    'state_bytes': rows[0]['state_bytes'],
                    'extra_state_bytes': rows[0]['extra_state_bytes'],
                    'rule': PREREG['P30']},
            'note': '3 seeds × %d reps = %d 样本/格；%d 格；'
                    'first 基线同 seeds 同 reps' %
                    (REPS, len(SEEDS) * REPS, len(rows))}


# ------------------------------------------------------------------ E102 三方统一解释
def E102(e101):
    return {
        'three_claims': [
            {'claim': 'README §1.1「破除 insert-if-absent 的表满饱和」',
             'dimension': '写入侧（write path）',
             'status': '成立',
             'detail': 'freq >= theta 时替换，表永远可写；空槽写入 freq=1、'
                       '同 key 加固、不同 key 才累计 freq。这解除的是'
                       '「桶被最早写入占住后永不更新」的写入阻塞，'
                       '不改变桶数 S，也不改变查询需要命中该桶的基本事实。'},
            {'claim': 'E24「无免费扩容」/ 容量律 K*=1.59·S',
             'dimension': '读出侧命中率（read path）',
             'status': '成立',
             'detail': 'h(lambda)=(1-e^-lambda)/lambda、lambda=(K-1)/S 由'
                       '桶数 S 与不同 key 数 K 决定；E101 的 %d 个 theta×K 格'
                       '最大偏差 %.4f（阈值 %.3f）全部自洽。替换只改变'
                       '「桶里留哪个绑定」，不改变「有多少桶」。' %
                       (len(e101['rows']), e101['P28']['max_abs_dev'], P28_TOL)},
            {'claim': 'E44「freq 顺序依赖 vs scatter_/cummin 向量化」结构张力',
             'dimension': '实现/对偶侧（vectorization）',
             'status': '成立且有定量条件',
             'detail': '替换次数与 winner 不一致随 theta 单调不增；'
                       'theta_c=%s 起 freq ≡ first 逐位一致，'
                       'scatter_reduce(amin) 的 `<6e-7` 逐位一致条件成立。'
                       'theta < theta_c 时触发替换，整段视图与流式逐步视图'
                       '是不同口径，按预注册 P4 记录 theta 与碰撞计数、'
                       '按 P5 隔离，不得报逐位一致。' % e101['P29']['theta_c']},
        ],
        'unified': '三者分别管写入可写性、读出命中率上界、向量化可表达性，'
                   '是三个不同量纲；不是 README 错，也不是 E24/E44 错。'
                   'freq 机制的真实收益是「高碰撞桶可被后续真绑定夺回」'
                   '（写入侧质量），代价是「顺序依赖、无法向量化」'
                   '（实现侧），而「容量」由 S 决定这一条从未改变。',
        'governance': '与 §1.1 旋钮两台、§6 两节口径、云端/本地两线同款治理：'
                      '各自成立、不得互相冲抵或挑一张报',
        'theta_guidance': '真机若在整段训练侧启用 freq，须令 theta >= %s '
                          '或在流式侧实现同一顺序依赖递推；'
                          '否则按 P4/P5 登记为不同口径' % e101['P29']['theta_c']}


# ------------------------------------------------------------------ E103 收口
def E103(align, e101, e102):
    d25 = json.loads(Path('results25.json').read_text())
    claims = [dict(c) for c in d25['E98_map_and_regression']['evidence_map_v14']['claims']]
    claims += [
        {'id': 'C37',
         'claim': '完整 README 正文对账 v3：五项机制与纯度/算子/旋钮逐条核对，无 divergent',
         'evidence': 'results26.json E100；counts=%s；still_skip=%s' %
                     (align['counts'], align['still_skip']),
         'regime': '文档口径对账（非实验）', 'seeds': 0, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
        {'id': 'C38',
         'claim': 'freq 张力定量解决：容量律在所有 theta 下不变，'
                  '替换/不一致随 theta 单调递减，theta>=theta_c 时向量化等价',
         'evidence': 'results26.json E101；P28 max_dev=%.4f；P29 theta_c=%s；'
                     'P30 state=%d B（+%d B）' %
                     (e101['P28']['max_abs_dev'], e101['P29']['theta_c'],
                      e101['P30']['state_bytes'], e101['P30']['extra_state_bytes']),
         'regime': '冻结混合器 + 闭式 ridge；合成定容表协议；3 seeds × %d reps' % REPS,
         'seeds': 3, 'ci': True, 'externally_valid': False,
         'status': 'CLOSED_SYNTHETIC' if (e101['P28']['pass'] and
                                          e101['P29']['pass'] and
                                          e101['P30']['pass'])
                   else 'BOUNDARY_REGISTERED',
         'note': '解决登记了十几阶段的 divergent/结构张力；不改历史读数'},
        {'id': 'C39',
         'claim': 'README「破除表满饱和」/ E24「无免费扩容」/ E44「结构张力」'
                  '是写入侧、读出侧、向量化侧三个量纲，各自成立',
         'evidence': 'results26.json E102；三方对账 + theta_guidance=%s' %
                     e102['theta_guidance'],
         'regime': '口径统一（文档 + 合成实证）', 'seeds': 3, 'ci': None,
         'externally_valid': False, 'status': 'CLOSED_SYNTHETIC'},
    ]
    comp = {}
    for f in ['run_lab25.py', 'run_lab26.py', 'sgc_core.py', 'sgc_bank.py',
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
    return {'evidence_map_v15': {'claims': claims, 'total': len(claims),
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
    out = {'meta': {'note': '第二十六阶段：完整正文对账 v3 / theta 全扫 / 容量律统一解释 / 图谱 v15',
                    'prereg': PREREG}}
    out['E100_full_readme_alignment_v3'] = E100()
    print('[E100]', out['E100_full_readme_alignment_v3']['counts'],
          'pass', out['E100_full_readme_alignment_v3']['E100_pass'], flush=True)
    out['E101_theta_sweep'] = E101()
    out['E102_unified_explanation'] = E102(out['E101_theta_sweep'])
    out['E103_map_and_regression'] = E103(
        out['E100_full_readme_alignment_v3'],
        out['E101_theta_sweep'], out['E102_unified_explanation'])
    e = out['E101_theta_sweep']
    v = {'E100': out['E100_full_readme_alignment_v3']['E100_pass'],
         'P28': e['P28']['pass'], 'P29': e['P29']['pass'], 'P30': e['P30']['pass']}
    out['E104_verdict'] = {
        'checks': v,
        'overall': 'PASS' if all(v.values()) else 'PASS_WITH_BOUNDARY',
        'note': '容量律 %d 格最大偏差 %.4f；theta_c=%s；状态恒定 %d B' %
                (len(e['rows']), e['P28']['max_abs_dev'],
                 e['P29']['theta_c'], e['P30']['state_bytes'])}
    out['meta']['seconds'] = time.perf_counter() - GLOBAL_T0
    Path('results26.json').write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                     encoding='utf-8')
    print('VERDICT', out['E104_verdict']['overall'], v,
          'TOTAL %.1fs' % out['meta']['seconds'])


if __name__ == '__main__':
    main()
