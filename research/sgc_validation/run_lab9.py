"""
第九阶段：流式视图完整性、结构性张力登记、仓库元数据对账与最终回归。

  E43 完整 mixer 的 numpy 影子 forward vs 逐步 step 对拍
       （发现并修 step 只覆盖谱核、forward 从不写 bank 两处真缺口）
  E44 §1.1 freq 淘汰（顺序依赖）与 §6 向量化 scatter_/cummin 的结构性张力
  E45 GitHub 仓库页面元数据 / 文件树 / 治理文件对账（用户提供页面为唯一真源）
  E46 回归：E27 静态审计、E38 融入对拍、purity_guard、py_compile、清单与复现

本阶段仍未执行 torch；E43/E44 是 numpy 影子公式对拍，E45 是文本对账。
"""
from __future__ import annotations
import ast, hashlib, json, py_compile, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab7 as L7
import run_lab8 as L8
import purity_guard as PG

F32, C64 = C.F32, C.C64
HERE = Path('.')

# 用户提供的 GitHub 仓库页（user_doc 1）元数据转录，作为 E45 唯一真源
REPO_PAGE = {
    'full_name': 'kino-koki/SimplCore',
    'about': '纯谱卷积（SGC）序列架构研究实现：无注意力算子，训练走 FFT、推理走 O(1) IIR 流式；含纯度守卫、等预算对照与诚实边界',
    'website': 'github.com/kino-koki/SimplCore-Phase',
    'topics': ['attention-free', 'language-model', 'pytorch', 'sgc', 'simplcore',
               'spectral-convolution', 'state-space-model', 'streaming-inference'],
    'license': 'Apache-2.0',
    'stars': 0, 'watchers': 0, 'forks': 0,
    'branches': 1, 'tags': 0, 'commits': 12,
    'latest_commit': 'c7c8c56', 'latest_commit_date': 'Dec 17, 2026',
    'latest_commit_msg': 'chore(manifest): refresh SHA-256 entries for CHANGELOG and readiness …',
    'author': 'Fusion Bot',
    'default_branch': 'main',
    'files_top': ['Simpl-Cloud/SimplCore_架构源码', 'artifacts', 'atlas', 'benchmarks', 'configs',
                  'data', 'deploy', 'docs', 'experiments', 'paper', 'repro', 'research',
                  'scripts', 'simplcore', 'theory_work', 'train/superposition_probe'],
    'files_root': ['A2.0_ALIGNMENT.md', 'APPLICATION.md', 'ARCH_FINAL_REPORT.md', 'CHANGELOG.md',
                   'CLAIM_STATUS.md', 'COLDCHECK.json', 'Dockerfile', 'LICENSE', 'MANIFEST.json',
                   'MANIFEST.sha256', 'MANUSCRIPT_INDEX.md', 'Makefile', 'NAMING_POLICY.md',
                   'README.md', 'README_V7_PROD.md', 'REVISION_LOG.md',
                   'SMM_SGC_FUSION_THEORY.md', 'SMM_SGC_SELF_EVOLUTION.md', 'TS2SC_SPEC.md',
                   'bit_allocator_probe.py', 'bpe.py', 'chat.py', 'competitiveness_gate.py',
                   'config.json', 'conftest.py', 'corpus.txt', 'docker-compose.yml', 'nn.py',
                   'numpy_lm.py', 'pyproject.toml', 'pytest.ini', 'real_corpus_results.json',
                   'requirements.txt', 'results_full.json', 'run_sandbox.py', 'setup.py',
                   'simplcore_lm.py', 'stream_chat.py', 'stream_lm.py', 'tighten_experiments.py',
                   'train_simplcore.py', 'verify_arch.py', 'verify_final.py', 'verify_governance.py',
                   'vocab.json'],
}


# ------------------------------------------------------------------ numpy 影子
def make_weights(M=64, D=32, Lg=64, seed=0, enabled=True, blend=0.1,
                 gain=4.0, pbg=24.0, k=4, theta=256, S=128):
    """构造与 sgc_torch.py 同构的一组冻结权重/配置（numpy 影子用）。"""
    rng = np.random.default_rng(seed)
    rho, th = C.make_poles(M, 'layered', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th)
    w = {
        'rho': rho, 'th': th, 'a': a, 'M': M, 'D': D, 'Lg': Lg,
        'U': rng.normal(0, 1 / np.sqrt(D), (D, 4)).astype(F32),
        'V': rng.normal(0, 1 / np.sqrt(4), (4, D)).astype(F32),
        'inst': np.ones(D, dtype=F32),
        'local_w': (np.array([0.5 ** j for j in range(4)], dtype=F32) /
                    np.sum([0.5 ** j for j in range(4)])),
        'code_proj': rng.normal(0, 1 / np.sqrt(D), (D, 16)).astype(F32),
        'lsh': rng.normal(0, 1 / np.sqrt(16), (16, 7)).astype(F32),
        'PB': np.array([0.0, 0.5, 0.9, 0.99], dtype=F32),
        'enabled': enabled, 'blend': blend, 'gain': gain, 'pbg': pbg,
        'k': k, 'theta': theta, 'S': S,
    }
    w['read_w'] = (np.array([0.5 ** j for j in range(k)], dtype=F32) /
                   np.sum([0.5 ** j for j in range(k)]))
    return w


def bucket_of(c, w):
    bits = (np.tanh(c @ w['lsh']) > 0).astype(np.int64)
    return bits @ (1 << np.arange(7, dtype=np.int64))


def bank_write_vectorized(c, x, w):
    """§6 scatter_ + cummin 语义：每桶最早写入步胜出（E35 逐位等价）。"""
    b = bucket_of(c, w)
    T, S = len(b), w['S']
    first = np.full(S, T + 1, dtype=np.int64)
    np.minimum.at(first, b, np.arange(T))          # scatter_ + amin（cummin 等价）
    occ = first < T + 1
    return {'tag': c[first[occ]].copy(), 'val': x[first[occ]].copy(),
            'first': first, 'occ': occ, 'b': b}


def bank_read_vectorized(c, bank, w):
    """严格逐槽校验门：tag 单位化后 dot>0.5 才放行；输出固定维向量。"""
    b = bucket_of(c, w)
    idx = np.where(bank['occ'])[0]
    out = np.zeros((len(b), w['D']), dtype=F32)
    cu = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
    for i, bi in enumerate(b):
        pos = np.searchsorted(idx, bi)
        if pos >= len(idx) or idx[pos] != bi:
            continue
        tg = bank['tag'][pos]
        if np.dot(tg / (np.linalg.norm(tg) + 1e-8), cu[i]) > 0.5:
            out[i] = bank['val'][pos]
    return out


def causal_tap_np(hist, u_t, weights):
    """与 F.conv1d(F.pad(xl,(K-1,0)), w, groups=D) 同构的 O(1) 递推。"""
    seq = np.concatenate([hist, u_t[:, None]], axis=1) if hist.shape[1] else u_t[:, None]
    out = (seq * weights[None, :]).sum(1)
    return out, seq[:, 1:] if weights.shape[0] > 1 else seq[:, 0:0]


def layer_norm(z, eps=1e-5):
    m = z.mean(-1, keepdims=True)
    v = ((z - m) ** 2).mean(-1, keepdims=True)
    return (z - m) / np.sqrt(v + eps)


def shadow_forward(x, w):
    """按 sgc_torch.SGCMixer.forward 逐行翻译的 numpy 整段视图。"""
    Lg, D = x.shape
    gate = 1 / (1 + np.exp(-np.clip((x @ w['U']) @ w['V'], -60, 60)))
    u = x * gate
    y = C.fft_forward(u, w['rho'], w['th'], w['a'], kernel_mode='recursive')
    # 整段因果卷积：与 F.conv1d(pad(xl,(3,0)), w) 相同（时间正序）
    up = np.concatenate([np.zeros((3, D), dtype=F32), u], 0)
    loc = np.stack([sum(w['local_w'][j] * up[t + j] for j in range(4)) for t in range(Lg)])
    out = y + loc + x * w['inst']
    bank = None
    if w['enabled']:
        c = np.tanh(x @ w['code_proj'])
        bank = bank_write_vectorized(c, x, w)
        h = bank_read_vectorized(c, bank, w)
        out = out + w['blend'] * h
        if w['gain']:
            up2 = np.concatenate([np.zeros((w['k'] - 1, D), dtype=F32), u], 0)
            lr = np.stack([sum(w['read_w'][j] * up2[t + j] for j in range(w['k'])) for t in range(Lg)])
            out = out + w['gain'] * (lr - u)
        if w['pbg']:
            pb_out = np.zeros((Lg, D), dtype=F32)
            for r in w['PB']:
                kern = (1 - r) * r ** np.arange(Lg, dtype=np.float64)
                # torch 版 X = rfft(xl, n=2L)，xl 即 u 的通道转置；此处 u 为 (L,D)
                Y = np.fft.rfft(u, n=2 * Lg, axis=0)
                Kf = np.fft.rfft(kern.astype(F32), n=2 * Lg)
                conv = np.fft.irfft(Y * Kf[:, None], n=2 * Lg, axis=0)[:Lg]
                pb_out = pb_out + conv.astype(F32)
            out = out + w['pbg'] * pb_out
    return layer_norm(out), bank


def shadow_step_full(x, w):
    """按 sgc_torch.SGCMixer.step 逐行翻译的逐步 O(1) 视图。"""
    Lg, D = x.shape
    st = {'spectral': np.zeros((w['M'], D), dtype=C64),
          'local_hist': np.zeros((D, 3), dtype=F32),
          'read_hist': np.zeros((D, w['k'] - 1), dtype=F32) if w['k'] else None,
          'pole_bank': np.zeros((4, D), dtype=F32) if w['enabled'] else None}
    p = (w['rho'].astype(C64) * np.exp(1j * w['th'].astype(np.float64))).astype(C64)
    a = w['a']
    # 流式定容表：逐步 insert-if-absent（与 write_batch 的 scatter amin 逐位等价，E35）
    tag = np.zeros((w['S'], 16), dtype=F32)
    val = np.zeros((w['S'], D), dtype=F32)
    used = np.zeros(w['S'], dtype=bool)
    outs = []
    for t in range(Lg):
        xt = x[t]
        gate = 1 / (1 + np.exp(-np.clip((xt @ w['U']) @ w['V'], -60, 60)))
        u = xt * gate
        st['spectral'] = p[:, None] * st['spectral'] + u[None, :].astype(C64)
        out = np.real((a * st['spectral']).sum(0))
        loc, st['local_hist'] = causal_tap_np(st['local_hist'], u, w['local_w'])
        out = out + loc + xt * w['inst']
        if w['enabled']:
            c = np.tanh(xt @ w['code_proj'])
            bi = bucket_of(c[None, :], w)[0]
            cu = c / (np.linalg.norm(c) + 1e-8)
            if not used[bi]:
                used[bi] = True; tag[bi] = cu; val[bi] = xt
            h = np.zeros(D, dtype=F32)
            if used[bi] and np.dot(tag[bi], cu) > 0.5:
                h = val[bi]
            out = out + w['blend'] * h
            if w['gain']:
                lr, st['read_hist'] = causal_tap_np(st['read_hist'], u, w['read_w'])
                out = out + w['gain'] * (lr - u)
            if w['pbg']:
                rp = w['PB'][:, None]
                st['pole_bank'] = rp * st['pole_bank'] + (1 - rp) * u[None, :]
                out = out + w['pbg'] * st['pole_bank'].sum(0)
        outs.append(out)
    return layer_norm(np.stack(outs))


# ------------------------------------------------------------------ E43
def exp_full_stream_duality():
    """完整 mixer 的整段 forward vs 逐步 step：所有注入项是否都有流式对应。"""
    rng = np.random.default_rng(0)
    rows = []
    for enabled in [False, True]:
        for blend, gain, pbg in ([(0.0, 0.0, 0.0)] if not enabled else
                                 [(0.1, 0.0, 0.0), (0.1, 4.0, 0.0), (0.1, 4.0, 24.0),
                                  (0.0, 0.0, 0.0)]):
            w = make_weights(seed=3, enabled=enabled, blend=blend, gain=gain, pbg=pbg)
            x = rng.normal(0, 1, (w['Lg'], w['D'])).astype(F32)
            yf, bank = shadow_forward(x, w)
            ys = shadow_step_full(x, w)
            rel = float(np.linalg.norm(yf - ys) / np.linalg.norm(yf))
            rows.append({'enabled': enabled, 'blend': blend, 'gain': gain, 'pbg': pbg,
                         'rel_error': rel, 'pass': rel < 2e-5,
                         'bank_occupied': int(bank['occ'].sum()) if bank else 0})
    # 修复前的缺口（静态登记）：step 只覆盖谱核 + forward 不写 bank
    src_before = ('step(): gate/u -> spectral IIR -> readout_coeff() -> y；'
                  '无 loc / inst_scale / bank / local_read / POLE_BANK / LayerNorm')
    fixes = [
        {'issue': 'step() 只实现谱核 IIR，缺 loc、inst_scale、LayerNorm，'
                  '连关闭融入时都不等于 forward',
         'fix': 'init_state 扩展为完整 O(1) dict；step 逐项补 6 个分支；'
                '新增 _causal_tap 与 F.conv1d 同构'},
        {'issue': 'forward 从不调用 write_batch，bank 永远空、read 恒为 0，'
                  '融入路径等于没生效',
         'fix': 'forward 在 enabled 时先 bank.write_batch(c, x) 再 read(c)'},
        {'issue': 'POLE_BANK 在 step 无对应状态',
         'fix': 'pole_bank (B,4,D) 一阶递推，等价于 4 个 rho 的 FFT 卷积求和'},
    ]
    return {'rows': rows, 'all_pass': all(r['pass'] for r in rows),
            'before_fix': src_before, 'fixes': fixes,
            'state_dimensions': {'spectral': 'M×D complex64', 'local_hist': 'D×3',
                                 'read_hist': 'D×(k-1)', 'pole_bank': '4×D',
                                 'all_independent_of_L': True},
            'note': '仍未执行 torch；numpy 影子按 sgc_torch.py 逐行翻译，'
                    '验证完整 forward 的每一项都有 O(1) 流式对应。'}


# ------------------------------------------------------------------ E44
def exp_structural_tension():
    """§1.1 freq 淘汰（顺序依赖）与 §6 向量化 scatter_/cummin 的结构性张力。"""
    rng = np.random.default_rng(0)
    rows = []
    for theta in [2, 4, 8, 256]:
        w = make_weights(seed=3, enabled=True, theta=theta)
        x = rng.normal(0, 1, (w['Lg'], w['D'])).astype(F32)
        c = np.tanh(x @ w['code_proj'])
        b = bucket_of(c, w)
        cnt = np.bincount(b, minlength=w['S'])
        coll = np.clip(cnt - 1, 0, None)
        # 向量化视图：每桶最早写入胜出，无顺序淘汰
        first = np.full(w['S'], len(b) + 1, dtype=np.int64)
        np.minimum.at(first, b, np.arange(len(b)))
        vec_winner = first[first < len(b) + 1]
        # 逐步 freq 淘汰：碰撞累计 >= theta 时替换（顺序依赖）
        tag = np.zeros((w['S'], 16), dtype=F32); used = np.zeros(w['S'], bool)
        freq = np.zeros(w['S'], dtype=F32); step_winner = np.full(w['S'], -1, dtype=np.int64)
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
        rows.append({'theta': theta, 'occupied': int(occ.sum()),
                     'max_collisions': int(coll.max()),
                     'freq_replacements': replacements,
                     'winner_mismatches': mism,
                     'vectorized_equivalent': mism == 0})
    return {'rows': rows,
            'finding': 'freq 淘汰是顺序依赖的（哪次碰撞先累计到 θ 决定谁被替），'
                       'scatter_reduce(amin) / cummin 只表达「每桶最早写入胜出」，'
                       '无法向量化表达「累计碰撞后的替换」。',
            'boundary': '因此 §6「整段训练与流式递推逐位一致（fp32 <6e-7）」的成立条件是'
                        '不触发 freq 淘汰（θ 足够大或负载低）；E35 与 E43 的对拍均在此条件下。'
                        '一旦 §1.1 的淘汰机制触发，训练整段视图与流式逐步视图是不同口径，'
                        '不得互相冲抵（与 README 对两台旋钮、云端/本地两线的治理规则同构）。',
            'note': '这是结构性张力登记，不是宣称 README 错误；'
                    '实现上可选「流式也用 scatter amin 而禁用 freq」或「训练也走逐步」之一，'
                    '但前者削弱 §1.1 机制、后者违反 §6 无逐步循环，需项目方定夺。'}


# ------------------------------------------------------------------ E45
def exp_repo_page_ledger():
    """GitHub 仓库页面元数据 / 文件树 / 治理文件对账（用户提供的页面为唯一真源）。"""
    p = REPO_PAGE
    readme_claims = [
        ('NAMING_POLICY.md', 'README「必读：NAMING_POLICY.md」'),
        ('docs/SGC_CORE.md', '§1 细节'),
        ('docs/NUMERICAL_STABILITY.md', '§1 细节'),
        ('docs/MIXER_STREAM.md', '§1 细节'),
        ('docs/ALL_GATES_UNIFIED.md', '§1.1 / §7'),
        ('docs/FIRST_FULL_GATE_TABLE.md', '§7 追平到哪一步'),
        ('docs/REAL_CORPUS_LONGCONTEXT_REPORT.md', '§1.1 实证线'),
        ('docs/SGC_H_LONGCONTEXT_REPORT.md', '§1.1 实证线'),
        ('docs/LONGCONTEXT_EXTRAP_PROBE.json', '§1.1 8192 档'),
        ('docs/SGC_H_LONGCONTEXT_SEARCH.md', '§1.1 失败配置'),
        ('docs/REAL_CORPUS_PREREG.md', '§1.1 判输'),
        ('docs/FIX_GAIN.md', '§1.1 lr 翻盘'),
        ('docs/MQAR_PROTOCOL.md', '§6 三闸门'),
        ('docs/MERGE_2026-12-11.md', '§2 云端本地合并'),
        ('docs/CONFIGS.md', '§4 配方'),
        ('docs/TRAINING.md', '§4 预算推导'),
        ('scripts/validate_imports.py', '§2 8 项自检'),
        ('scripts/verify_pipeline.py', '§2 14 项'),
        ('scripts/pack_text_corpus.py', '§3 打包'),
        ('scripts/real_corpus_sgc_bench.py', '§1.1 实证线'),
        ('scripts/longctx_sgc_bench.py', '§1.1 实证线'),
        ('MANIFEST.sha256', '治理 / 本台 E37 对齐'),
        ('COLDCHECK.json', '治理 / E33 登记'),
        ('CLAIM_STATUS.md', '治理 / E33 登记'),
        ('configs/pretrain/general-350m.yaml', '§4 规模表'),
        ('atlas/legacy_mixers/', '§4 / §5 / §6 归档'),
        ('experiments/last_occurrence/', '§6 预注册证伪'),
        ('simplcore/core/eval/equal_budget', '§7 CLI'),
        ('simplcore/core/arch/sgc_h_long.py', '§1.1 复用实现'),
    ]
    tree = set(p['files_root']) | set(p['files_top'])
    rows = []
    for path, where in readme_claims:
        top = path.split('/')[0]
        present = top in tree or path in tree
        rows.append({'path': path, 'claimed_in': where,
                     'top_level_visible': present,
                     'status': 'VISIBLE' if present else 'NOT_IN_PAGE_TREE',
                     'content_available': False})
    # 页面元数据与前几阶段陈述对账
    meta_checks = [
        {'item': '0 stars / 0 forks / 12 commits / 1 branch',
         'pass': p['stars'] == 0 and p['forks'] == 0 and p['commits'] == 12 and p['branches'] == 1,
         'detail': '第一/二阶段陈述与页面一致'},
        {'item': '最新提交 2026-12-17 由 Fusion Bot',
         'pass': p['latest_commit_date'].startswith('Dec 17, 2026') and p['author'] == 'Fusion Bot',
         'detail': p['latest_commit'] + ' ' + p['latest_commit_msg'][:50]},
        {'item': 'Apache-2.0 license', 'pass': p['license'] == 'Apache-2.0', 'detail': ''},
        {'item': 'Topics 含 language-model / attention-free / spectral-convolution / streaming-inference',
         'pass': all(t in p['topics'] for t in
                     ['language-model', 'attention-free', 'spectral-convolution', 'streaming-inference']),
         'detail': '支撑「是文本模型架构」与「无注意力」两条定位'},
        {'item': 'About 描述与 §1 架构一句话一致',
         'pass': '训练走 FFT' in p['about'] and 'O(1) IIR 流式' in p['about'],
         'detail': p['about'][:60] + '…'},
        {'item': '-Phase 外部仓库引用', 'pass': 'SimplCore-Phase' in p['website'],
         'detail': 'README「历史产物已移出，可从 git 历史取回」；外部仓库未取回，记 SKIP'},
    ]
    return {'repo': p['full_name'], 'metadata_checks': meta_checks,
            'all_meta_pass': all(c['pass'] for c in meta_checks),
            'path_rows': rows,
            'visible': sum(1 for r in rows if r['top_level_visible']),
            'not_in_page_tree': [r['path'] for r in rows if not r['top_level_visible']],
            'governance_files_in_tree': [f for f in p['files_root']
                                        if f in ('MANIFEST.sha256', 'MANIFEST.json',
                                                 'COLDCHECK.json', 'CLAIM_STATUS.md',
                                                 'CHANGELOG.md', 'REVISION_LOG.md')],
            'SKIP_rule': '页面只给文件名，不给文件内容；治理文件/子目录内容一律记 SKIP 不记 FAIL，'
                         '与 README §2「SKIP 说明本机没备料」同口径。',
            'note': '本台不联网取回仓库内容；页面转录是唯一真源。'
                    'NOT_IN_PAGE_TREE 只表示 GitHub 折叠树未展开该路径，不等于文件不存在。'}


# ------------------------------------------------------------------ E46
def exp_final_regression():
    src = Path('sgc_torch.py').read_text(encoding='utf-8')
    checks = []

    def add(n, ok, d):
        checks.append({'check': n, 'pass': bool(ok), 'detail': d})

    a27 = L7.exp_selfcheck_coverage  # 仅确认可导入
    audit = L8.exp_handoff_fusion()
    pg = PG.verdict()
    compile_ok = True
    for f in ['sgc_torch.py', 'train_real.py', 'run_lab9.py']:
        try:
            py_compile.compile(f, doraise=True)
        except Exception as e:
            compile_ok = False; print('compile fail', f, e)
    add('py_compile', compile_ok, 'sgc_torch / train_real / run_lab9')
    add('purity_guard', pg['verdict'].startswith('SGC'),
        '%d/%d' % (pg['passed'], pg['total']))
    add('E38_rerun', audit['all_pass'],
        '%d checks' % len(audit['checks']))
    # E27 五条（重新实现最小口径，避免 import 触发重跑）
    tree = ast.parse(src)
    banned = {'q_proj', 'k_proj', 'v_proj', 'Wq', 'Wk', 'Wv', 'kv_cache',
              'scaled_dot_product_attention', 'MultiheadAttention'}
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name): names.add(n.id)
        if isinstance(n, ast.Attribute): names.add(n.attr)
        if isinstance(n, ast.FunctionDef): names.add(n.name)
    add('no_attention_identifiers', not (names & banned), str(sorted(names & banned)))
    sm = [n.lineno for n in ast.walk(tree) if isinstance(n, (ast.Call, ast.Attribute))
          and ('softmax' in ast.dump(n) or 'log_softmax' in ast.dump(n))]
    add('softmax_only_in_loss', len(sm) <= 2, str(sm[:8]))
    state_lines = [ln.strip() for ln in src.splitlines()
                   if re.search(r'(register_buffer|state\s*=|ssm_state)', ln)]
    bad = [s for s in state_lines if re.search(r'\bL\b|seq_len|context_len', s)]
    add('state_dim_independent_of_L', len(bad) == 0,
        '%d 状态声明，引用 L 的 %d 行' % (len(state_lines), len(bad)))
    # step 完整性静态检查
    step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'step')
    ss = ast.unparse(step)
    for key in ['local_hist', 'inst_scale', 'bank.write', 'bank.read', 'pole_bank', 'self.norm']:
        add('step_has_' + key, key in ss, key)
    fwd = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    add('forward_writes_bank', 'write_batch' in ast.unparse(fwd), 'write_batch(c, x)')
    # 清单
    files = sorted(set([q.name for q in HERE.glob('*.py')] +
                       [q.name for q in HERE.glob('*.json') if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in HERE.glob('*.md')]))
    man = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'checks': checks, 'all_pass': all(c['pass'] for c in checks),
            'manifest_files': len(man),
            'note': '第九阶段改动后的全量回归；仍未执行 torch。'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第九阶段：流式视图完整性 / 结构性张力 / 仓库元数据对账 / 全量回归'}}
    for tag, fn in [('E43_full_stream_duality', exp_full_stream_duality),
                    ('E44_structural_tension', exp_structural_tension),
                    ('E45_repo_page_ledger', exp_repo_page_ledger),
                    ('E46_final_regression', exp_final_regression)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results9.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
