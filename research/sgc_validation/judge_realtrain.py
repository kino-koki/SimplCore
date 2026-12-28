"""P1–P5 判定表可执行化（纯 numpy，不需 torch）。

用途：在真机上按 PREREG_REALTRAIN.md 跑完 A/B 后，用本脚本**填判定表**，
避免人工挑数。判据在 PREREG 里先写死，本脚本只是它的机械实现，不改口径。

输入格式（宽松，兼容 README §7 命令产出）：
  {
    "rows": [{"seed": 1234, "held_out_bpc": 4.31, "per_token_bits": [...]}, ...]
  }
  或直接 {"paired_diffs": [...]} / {"paired_per_window_bits": [[...],[...],[...]]}

用法：
  python judge_realtrain.py --a runs/eq_real_unified_3seeds.json \
                            --b runs/eq_real_fused_3seeds.json \
                            --out runs/JUDGEMENT.md --json runs/JUDGEMENT.json
  python judge_realtrain.py --self-test       # 三种模拟情形自检（明确不是结果）

治理规则（沿用 README §2）：缺料记 SKIP，不记 FAIL；SKIP 说明本机没备料。
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

SEEDS = [1234, 1235, 1236]
N_BOOT = 2000
CI_UPPER_MARGIN = 0.0
WIN_THRESHOLD = 0.60


def paired_bootstrap(d, n_boot=N_BOOT, seed=0):
    d = np.asarray(d, dtype=np.float64)
    if d.size == 0:
        return {'mean': None, 'ci95': [None, None], 'p_negative': None}
    # E109 F1：NaN/Inf 是数据损坏，不是方向证据；不得进入 bootstrap 出结论
    n_bad = int((~np.isfinite(d)).sum())
    if n_bad:
        return {'mean': None, 'ci95': [None, None], 'p_negative': None,
                'nonfinite': n_bad, 'reason': '配对差含 %d 个非有限值' % n_bad}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return {'mean': float(d.mean()),
            'ci95': [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            'p_negative': float((means < 0).mean())}


def extract(obj):
    """抽出 (diffs, windows, rows_meta)；优先用逐窗配对差，否则用 seed 级 bpc 差。"""
    if isinstance(obj, dict) and 'paired_diffs' in obj:
        return np.asarray(obj['paired_diffs'], dtype=np.float64), None, obj
    if isinstance(obj, dict) and 'paired_per_window_bits' in obj:
        arr = obj['paired_per_window_bits']
        return np.concatenate([np.asarray(x, dtype=np.float64) for x in arr]), arr, obj
    rows = obj.get('rows', []) if isinstance(obj, dict) else obj
    meta = {'rows': len(rows)}
    bits = []
    for r in rows:
        if 'per_token_bits' in r:
            bits.append(np.asarray(r['per_token_bits'], dtype=np.float64))
    if bits and all(len(b) == len(bits[0]) for b in bits):
        # 逐窗配对差：以 seed 为组，返回展平的配对差（与 A/B 同窗对齐）
        return np.concatenate(bits), bits, meta
    if bits and not all(len(b) == len(bits[0]) for b in bits):
        # E109 F3：不等长逐窗是口径不可比，不得静默回退到 seed 级 bpc
        meta = dict(meta); meta['ragged_windows'] = True
        return np.asarray([], dtype=np.float64), None, meta
    vals = [float(r['held_out_bpc']) for r in rows if 'held_out_bpc' in r]
    return np.asarray(vals, dtype=np.float64), None, meta


def window_wins(a, b, w=32):
    """胜窗：按 w 个配对窗分块，统计每块均值差为负的比例。"""
    a, b = np.asarray(a), np.asarray(b)
    n = min(len(a), len(b))
    if n == 0:
        return {'wins': None, 'total': 0, 'frac': None}
    k = max(1, n // w)
    d = (b[:n] - a[:n])[:k * w].reshape(k, w).mean(1)
    return {'wins': int((d < 0).sum()), 'total': int(k), 'frac': float((d < 0).mean())}


def judge_p3(diffs):
    """P3 主判据：CI95 上界 < 0 且胜窗 >= 60%。"""
    ci = paired_bootstrap(diffs)
    lo, hi = ci['ci95']
    # E109 F2：空数组或非有限数据一律 SKIP，不得崩、不得被 reshape 或
    # nan 比较悄悄判成「方向为正」；与「缺料记 SKIP 不记 FAIL」一致
    n = len(diffs)
    if n == 0 or hi is None:
        return {'verdict': 'SKIP',
                'reason': ci.get('reason', '无配对差数据'),
                'ci': ci, 'ci_upper': None, 'wins': None,
                'rule': '空/非有限数据 → SKIP；不是方向证据'}
    # 胜窗：以配对差序列自身做分块符号检验（无 A/B 分项时的保守近似）
    k = max(1, n // 32)
    blocks = diffs[:k * 32].reshape(k, 32).mean(1)
    wins = int((blocks < 0).sum()); total = int(k)
    frac = wins / total if total else None
    if hi < CI_UPPER_MARGIN and frac is not None and frac >= WIN_THRESHOLD:
        v = 'PASS'
    elif ci['mean'] < 0:
        v = 'STAT_INDISTINGUISHABLE'
    else:
        v = 'FAIL_DIRECTION_POSITIVE'
    return {'verdict': v, 'ci': ci,
            'ci_upper': hi, 'wins': wins, 'wins_total': total, 'win_frac': frac,
            'rule': 'CI95 上界 < 0 且胜窗 >= 0.60 -> PASS；'
                    '方向为负但 CI 跨零 -> 统计不可分，不得表述为赢；'
                    '方向为正 -> 如实登记判负'}


def check_p1_p4(obj_a, obj_b):
    """P1/P4 的机读部分；缺料记 SKIP 不记 FAIL。"""
    def one(o):
        if not isinstance(o, dict):
            return {}
        return {k: o.get(k) for k in
                ['state_bytes', 'theta', 'sgc_h_long_enabled', 'collision_count',
                 'per_bucket_collisions', 'freq_replacements', 'final_train_loss',
                 'first_log_loss', 'nan_inf', 'grad_clip', 'step_vs_forward_rel',
                 'state_dtype']}
    a, b = one(obj_a), one(obj_b)
    rows = []

    def add(name, val, detail):
        rows.append({'check': name, 'status': val, 'detail': detail})

    def pick(key):
        # E109 F4：显式 is not None；0 / 0.0 都是合法读数（逐位一致、零碰撞、
        # 零 freq 替换），绝不能被 `or` 当 falsy 吞掉或跨字段串味
        for o in (b, a):
            if key in o and o[key] is not None:
                return o[key]
        return None

    # P1: 状态与 L 无关
    for tag, o in [('A', a), ('B', b)]:
        sb = o.get('state_bytes')
        add(f'P1_{tag}_state_recorded',
            'PASS' if sb is not None else 'SKIP',
            f'state_bytes={sb}' if sb is not None else '缺 state_bytes，记 SKIP')
    # P4: 状态 dtype
    dt = pick('state_dtype')
    add('P4_state_fp32', 'PASS' if dt in ('fp32', 'complex64') else 'SKIP',
        f'state_dtype={dt}' if dt else '缺 state_dtype，记 SKIP')
    # P4: step/forward 对偶
    rel = pick('step_vs_forward_rel')
    add('P4_step_forward_duality',
        'PASS' if rel is not None and rel < 2e-5 else ('FAIL' if rel is not None else 'SKIP'),
        f'rel={rel}' if rel is not None else '缺对偶读数，记 SKIP')
    # P4: E44 成立条件 —— 不触发 freq 淘汰
    theta = pick('theta')
    rep = pick('freq_replacements')
    coll = pick('per_bucket_collisions')
    if coll is None:
        coll = pick('collision_count')
    if rep is None:
        add('P4_no_freq_eviction', 'SKIP', '缺 freq_replacements/θ，记 SKIP')
    elif rep > 0:
        add('P4_no_freq_eviction', 'SKIP_CONDITION',
            f'freq_replacements={rep} > 0 → E44：训练整段与流式逐步不同口径，按 P5 隔离，不得报逐位一致')
    else:
        add('P4_no_freq_eviction', 'PASS', f'theta={theta}, freq_replacements=0, collisions={coll}')
    # P2: 训练健康
    for tag, o in [('A', a), ('B', b)]:
        fl, f0 = o.get('final_train_loss'), o.get('first_log_loss')
        if fl is None or f0 is None:
            add(f'P2_{tag}_loss_descent', 'SKIP', '缺 loss 读数，记 SKIP')
        else:
            add(f'P2_{tag}_loss_descent', 'PASS' if fl < f0 else 'FAIL',
                f'{f0} -> {fl}')
    return rows


def build_report(a_obj, b_obj, diffs, p3, checks, note=''):
    lines = [
        '# 真训判定表（由 judge_realtrain.py 机械生成）',
        '',
        '> 判据来自 `PREREG_REALTRAIN.md`，先写死再看数；本表不挑数、不与冻结混合器机制对照冲抵。',
        '']
    if note:
        lines += [f'> {note}', '']
    lines += [
        '## P3 主判据',
        '',
        f"- 判定：**{p3['verdict']}**",
        f"- 配对差均值：{p3['ci']['mean']}",
        f"- CI95：{p3['ci']['ci95']}（上界 {p3.get('ci_upper')}）",
        f"- 胜窗：{p3.get('wins')}/{p3.get('wins_total')}（{p3.get('win_frac')}）",
        f"- 规则：{p3.get('rule')}",
        (f"- SKIP 原因：{p3['reason']}" if p3.get('reason') else ''),
        '',
        '## P1 / P2 / P4 机读检查',
        '',
        '| 检查 | 状态 | 详情 |', '|---|---|---|']
    for c in checks:
        lines.append(f"| {c['check']} | {c['status']} | {c['detail']} |")
    lines += ['', '## P5 口径隔离',
              '', '冻结混合器机制对照 / 真训读数 / 云端统一档 / 召回台四套口径不得互相冲抵。'
              '缺料一律 SKIP 不记 FAIL（README §2 治理规则）。', '',
              '## 总判定', '']
    hard = [c for c in checks if c['status'] == 'FAIL']
    if p3['verdict'] == 'PASS' and not hard:
        lines.append('**P3 通过且无条件 FAIL** → 收口后实现复现云端统一档真训口径结论，可改口说「行」。')
    elif p3['verdict'] == 'PASS':
        lines.append('**P3 通过但有条件 FAIL** → 需先处置上表 FAIL 项，整体不改口。')
    elif p3['verdict'] == 'STAT_INDISTINGUISHABLE':
        lines.append('**统计不可分** → 与 README 独立 paper 语料档同档处理，不得表述为赢。')
    elif p3['verdict'] == 'FAIL_DIRECTION_POSITIVE':
        lines.append('**方向为正** → 与 README 128k 预算档显著劣于一致，如实登记。')
    else:
        lines.append('**SKIP** → 本机没备料，不记 FAIL。')
    lines += ['', '> 128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白，本表不覆盖。']
    return '\n'.join(lines) + '\n'


def run(a_obj, b_obj, note=''):
    da, wa, ma = extract(a_obj)
    db, wb, mb = extract(b_obj)
    n = min(len(da), len(db))
    # E28 F7：ragged 有两条路径 —— extract 的 rows 分支（wb=None）与
    # paired_per_window_bits 分支（组数相同但某组窗口不等长）。后者此前只
    # 检查 len(wa)==len(wb)，广播时抛 ValueError；CLI 端到端首次照出。
    ragged = bool(ma.get('ragged_windows') or mb.get('ragged_windows'))
    if wa is not None and wb is not None and len(wa) == len(wb):
        if any(len(np.asarray(x)) != len(np.asarray(y))
               for x, y in zip(wa, wb)):
            ragged = True
            diffs = np.array([])
        else:
            diffs = np.concatenate([np.asarray(y) - np.asarray(x)
                                    for x, y in zip(wa, wb)]).astype(np.float64)
    elif n == 0:
        diffs = np.array([])
    else:
        diffs = (db[:n] - da[:n]).astype(np.float64)
    p3 = judge_p3(diffs)
    if ragged:
        # E109 F5：不等长逐窗属口径不可比，明确标注而非静默给结论
        p3 = {'verdict': 'SKIP',
              'reason': '不等长逐窗 → A/B 口径不可比，不得换用 seed 级差',
              'ci': p3['ci'], 'ci_upper': None, 'wins': None,
              'rule': 'ragged 口径隔离：SKIP 不记 FAIL'}
    checks = check_p1_p4(a_obj, b_obj)
    return {'p3': p3, 'checks': checks,
            'n_diff': int(len(diffs)), 'meta_a': ma, 'meta_b': mb,
            'report': build_report(a_obj, b_obj, diffs, p3, checks, note)}


def self_test():
    """三种模拟情形：明确标注为模拟数据，不是结果、不进任何结论。"""
    cases = []
    for ci_seed, (name, shift, noise) in enumerate(
            [('PASS_like', -0.10, 0.02),
             ('STAT_INDISTINGUISHABLE_like', -0.01, 0.30),
             ('FAIL_DIRECTION_POSITIVE_like', +0.06, 0.02)]):
        rng = np.random.default_rng(100 + ci_seed)   # 每档独立 RNG，避免状态串扰
        a = [rng.normal(0, 0.25, 128).tolist() for _ in SEEDS]
        # 逐窗独立噪声（非 seed 级常量），才能构造出 CI 跨零而非整体平移
        b = [(np.asarray(x) + shift + rng.normal(0, noise, 128)).tolist() for x in a]
        obja = {'paired_per_window_bits': a}
        objb = {'paired_per_window_bits': b, 'state_bytes': 15968,
                'state_dtype': 'complex64', 'step_vs_forward_rel': 9.97e-8,
                'theta': 8, 'freq_replacements': 0, 'per_bucket_collisions': 3,
                'final_train_loss': 2.1, 'first_log_loss': 5.4}
        r = run(obja, objb, note='SIMULATED DATA — 仅验证判定逻辑，不是结果')
        cases.append({'case': name, 'verdict': r['p3']['verdict'],
                      'ci95': r['p3']['ci']['ci95'],
                      'win_frac': r['p3']['win_frac'],
                      'checks': {c['check']: c['status'] for c in r['checks']}})
    expected = {'PASS_like': 'PASS',
                'STAT_INDISTINGUISHABLE_like': 'STAT_INDISTINGUISHABLE',
                'FAIL_DIRECTION_POSITIVE_like': 'FAIL_DIRECTION_POSITIVE'}
    ok = all(c['verdict'] == expected[c['case']] for c in cases)
    # E44 条件分支自检
    rng_e = np.random.default_rng(999)
    obj_e = {'paired_per_window_bits': [rng_e.normal(0, .1, 64).tolist()],
             'freq_replacements': 17, 'theta': 2}
    r_e = run(obj_e, dict(obj_e))
    cond = [c for c in r_e['checks'] if c['check'] == 'P4_no_freq_eviction'][0]
    return {'cases': cases, 'all_expected': ok,
            'e44_condition_branch': cond,
            'note': '模拟数据只验证判定器对三档与 E44 条件分支的机械正确性，'
                    '不构成任何关于 SimplCore 的结果或结论。'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a'); ap.add_argument('--b')
    ap.add_argument('--out'); ap.add_argument('--json')
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2, ensure_ascii=False)); return
    if not (args.a and args.b):
        ap.error('需 --a 与 --b，或用 --self-test')
    a_obj = json.loads(Path(args.a).read_text())
    b_obj = json.loads(Path(args.b).read_text())
    r = run(a_obj, b_obj)
    if args.out:
        Path(args.out).write_text(r['report'], encoding='utf-8')
    if args.json:
        Path(args.json).write_text(json.dumps({k: v for k, v in r.items() if k != 'report'},
                                             indent=2, ensure_ascii=False), encoding='utf-8')
    print(r['report'])


if __name__ == '__main__':
    main()
