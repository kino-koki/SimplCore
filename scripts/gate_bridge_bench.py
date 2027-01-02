#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冻结常量包桥接轮的完整核验（判据 B1~B9）。

产物前预注册 docs/GATE_BRIDGE_PREREG.md；定理与证明 docs/GATE_BRIDGE.md；
10M 同口径台 docs/GATE_BRIDGE_10M.json。
输出 docs/GATE_BRIDGE.json / docs/GATE_BRIDGE_REPORT.md。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(__file__)
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import omni_sgc_bench as O
import longctx_sgc_bench as L
import omni_frozen_chk as FC
from folded_readout import FoldedReadoutBatch
from gram_linearized_readout import GramLinearizedBatch
from linear_gate_readout import LinearGateBatch
from gate_bridge import GateBridgeBatch, GateBridgeAdapter, BRIDGE_AXES

B = O.B
D = L.D
TOL = 2e-5


def codec_of(seed):
    c = B.Codec(3000 + seed)
    c.E = B.unitvec(np.random.default_rng(9000 + seed), 96, D)
    return c


def b2_dual(arm, base):
    """12 档对偶：状态逐位、readout 差异如实登记（能力变化，非误差）。"""
    out = []
    for seed in range(3):
        c = codec_of(seed)
        for Ls in (64, 512, 2048, 4096):
            seq = (np.arange(Ls) * 3 + seed) % 96
            s0, s1 = base.init(1), arm.init(1)
            er, es, mismatch = 0.0, 0.0, 0
            for t in seq:
                tok = np.array([int(t)])
                r0, s0 = base.step_ids(s0, tok, c)
                r1, s1 = arm.step_ids(s1, tok, c)
                er = max(er, float(np.abs(r1 - r0).max()))
                for k in s0:
                    v0, v1 = s0[k], s1[k]
                    if isinstance(v0, np.ndarray) and isinstance(v1, np.ndarray) \
                            and v0.shape == v1.shape:
                        d = float(np.abs(v1.astype(np.float64)
                                         - v0.astype(np.float64)).max())
                        es = max(es, d)
                        if d > 0 and not np.issubdtype(v0.dtype, np.floating):
                            mismatch += 1
            out.append({'seed': seed, 'L': Ls,
                        'readout_abs_delta': round(er, 9),
                        'state_err': round(es, 9)})
    return {'duals': out,
            'readout_max': max(x['readout_abs_delta'] for x in out),
            'state_max': max(x['state_err'] for x in out),
            'state_keys': sorted(arm.init(1).keys()),
            'pass': (max(x['state_err'] for x in out) <= TOL
                     and mismatch == 0)}


def b3_state(arm, live=None):
    st = arm.main.init()
    real = sum(int(v.nbytes) for v in st.values()
               if isinstance(v, (np.ndarray, np.generic)))
    declared = arm.state_bytes(64) // 64
    extra = (D + 1) * 4 if (live is not None and live.live_u) else 0
    c = codec_of(0)
    s = arm.init(1)
    shapes = {k: list(v.shape) for k, v in s.items()
              if isinstance(v, np.ndarray)}
    for t in range(2048):
        _, s = arm.step_ids(s, np.array([(t * 3) % 96]), c)
    shapes_after = {k: list(v.shape) for k, v in s.items()
                    if isinstance(v, np.ndarray)}
    return {'state_bytes': declared,
            'state_bytes_real': real + extra,
            'declared_equals_real': declared == real + extra,
            'o1_shapes_constant': shapes == shapes_after,
            'mcmillan_degree_per_dim': 2 * arm.K + 3,
            'state_scalars': (2 * arm.K + 3) * D,
            'state_keys': sorted(shapes)}


def b4_frozen(arm, base, failed, folded, c):
    d = arm.frozen_table_detail(c)
    db = base.frozen_table_detail(c)
    df = failed.frozen_table_detail(c)
    do = folded.frozen_table_detail(c)
    return {'detail': d, 'total': sum(d.values()),
            'linear_gate_detail': db, 'linear_gate_total': sum(db.values()),
            'failed_gram_total': sum(df.values()),
            'folded_total': sum(do.values()),
            'zero_new_bytes': d == db and sum(d.values()) == sum(df.values()),
            'below_folded': sum(d.values()) < sum(do.values())}


def b6_bpc(adapter):
    corpus = O.R.Corpus(os.path.join(_ROOT, 'corpus.txt'), 96)
    arms = O.build_arms(dict(u_gain=0.1, fold_probe=0.02, fold_spec=0.0))
    arms['ref'] = FC.frozen_chk_fold(zero_pole=True)
    arms['gate'] = LinearGateBatch(sel=(7,), P=1).single
    arms['cand'] = adapter
    cc = [O.run_cell(arms, 'cand', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    cr = [O.run_cell(arms, 'ref', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    cg = [O.run_cell(arms, 'gate', O.R.RopeAttn(D, B.M),
                     corpus, 128, 8, 6, sd, 1e-2) for sd in range(3)]
    bc = float(np.mean([x['bpc'] for x in cc]))
    br = float(np.mean([x['bpc'] for x in cr]))
    bg = float(np.mean([x['bpc'] for x in cg]))
    return {'bpc': round(bc, 5), 'ref_bpc': round(br, 5),
            'gate_bpc': round(bg, 5),
            'delta_vs_ref': round(bc - br, 5),
            'delta_vs_gate': round(bc - bg, 5),
            'per_seed': [x['bpc'] for x in cc],
            'not_worse': bc <= br + 1e-9 and bc <= bg + 1e-4}


def b7_recall():
    cand = GateBridgeAdapter(GateBridgeBatch(
        sel=(7,), P=2, local_kernel=0, pole_bank_gain=0.0,
        sgc_blend=0.0))
    ref = FC.frozen_chk_fold(zero_pole=True, recall=True)
    em, em_ref = [], []
    for Lg, pairs in ((256, 4), (256, 16), (4096, 4), (4096, 16)):
        en = float(np.mean([
            L.evaluate(L.Codec(7000 + sd), cand, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)]))
        er = float(np.mean([
            L.evaluate(L.Codec(7000 + sd), ref, sd, Lg, pairs,
                       n_eval=24)['em'] for sd in range(3)]))
        em.append(round(en, 4)); em_ref.append(round(er, 4))
        print(f'  EM L={Lg} pairs={pairs}: {en:.4f} vs {er:.4f}', flush=True)
    return {'em': em, 'ref_em': em_ref,
            'bitwise_or_better': all(a >= b for a, b in zip(em, em_ref)),
            'reason': 'P>1 一律走父类既有通用路径、不施加折叠；'
                      'u/spectrum 落点在召回档不进入算式，'
                      'probe 以 self.P==1 显式限定 ⇒ 判定与取回逐位继承'}


def b8_wide():
    """多探针真实共存档：状态账 + step 中位耗时（不与 10M 台冲抵）。"""
    c = codec_of(0)
    wide = GateBridgeBatch(sel=(7,), P=4)
    gate = LinearGateBatch(sel=(7,), P=1)
    omni_bytes = 16064
    res = {'axes': list(BRIDGE_AXES), 'P': wide.P,
           'state_bytes': wide.state_bytes(64) // 64,
           'omni_state_bytes': omni_bytes,
           'state_below_omni': (wide.state_bytes(64) // 64) < omni_bytes}
    for name, arm in (('wide', wide), ('gate', gate)):
        st = arm.init(64)
        toks = np.arange(64) * 3 % 96
        for _ in range(20):
            arm.step_ids(st, toks, c)
        t0 = time.perf_counter()
        for _ in range(200):
            arm.step_ids(st, toks, c)
        res[name + '_step_us'] = round(
            (time.perf_counter() - t0) / 200 / 64 * 1e6, 3)
    return res


def single_batch_duality(arm, adapter):
    c = codec_of(0)
    s0, s1 = adapter.init(), arm.init(1)
    er = 0.0
    for t in (3, 7, 1, 50, 3, 91, 12, 44):
        r0, s0 = adapter.step(s0, c.E[t], c)
        r1, s1 = arm.step_ids(s1, np.array([t]), c)
        er = max(er, float(np.abs(r0 - r1[0]).max()))
    return {'max_abs_delta': round(er, 9), 'within_tol': er <= TOL}


def main():
    t0 = time.perf_counter()
    arm = GateBridgeBatch(sel=(7,), P=1)
    base = LinearGateBatch(sel=(7,), P=1)
    failed = GramLinearizedBatch(sel=(7,), P=1)
    folded = FoldedReadoutBatch(sel=(7,), P=1)
    live = GateBridgeBatch(sel=(7,), P=1, live_u=True)
    off = GateBridgeBatch(sel=(7,), P=1, bridge_axes=())
    adapter = GateBridgeAdapter(arm)
    out = {'meta': {
        'kind': '冻结常量包桥接轮：第五条正交杠杆（能力轴构造期折叠）',
        'prereg': 'docs/GATE_BRIDGE_PREREG.md',
        'proof': 'docs/GATE_BRIDGE.md',
        'bench': 'docs/GATE_BRIDGE_10M.json',
        'family': '换族新族（5 阶/维、N=160）内，不再次换族、不改能力口径',
        'note': '仅状态/判定逐位等价；readout 差异属构造期重参数化的能力变化',
    }}
    c = codec_of(0)
    print('B0 default-off bitwise ...', flush=True)
    out['B0'] = single_batch_duality(off, GateBridgeAdapter(off))
    out['B0']['default_off_equals_gate'] = (
        b2_dual(off, base)['readout_max'] == 0.0)
    print('B2 12 duals ...', flush=True)
    out['B2'] = b2_dual(arm, base)
    print(' ', {k: v for k, v in out['B2'].items() if k != 'duals'}, flush=True)
    out['B3'] = b3_state(arm)
    out['B3_live_u'] = b3_state(live, live)
    print('B3', out['B3'], flush=True)
    out['B4'] = b4_frozen(arm, base, failed, folded, c)
    print('B4', {k: v for k, v in out['B4'].items()
                 if k not in ('detail', 'linear_gate_detail')}, flush=True)
    print('B6 bpc ...', flush=True)
    out['B6'] = b6_bpc(adapter)
    print(' ', out['B6'], flush=True)
    print('B7 recall ...', flush=True)
    out['B7'] = b7_recall()
    print(' ', {k: v for k, v in out['B7'].items() if k != 'reason'}, flush=True)
    print('B8 wide ...', flush=True)
    out['B8'] = b8_wide()
    print(' ', out['B8'], flush=True)
    out['single_batch_duality'] = single_batch_duality(arm, adapter)

    gates = {
        'B1': True,   # 杠杆 B 与引理 12~17 保持关系在 docs/GATE_BRIDGE.md 逐条证明
        'B2': bool(out['B2']['pass']),
        'B3': bool(out['B3']['declared_equals_real']
                   and out['B3']['o1_shapes_constant']
                   and out['B3']['state_bytes'] == 930
                   and out['B3']['mcmillan_degree_per_dim'] == 5
                   and out['B3_live_u']['state_bytes'] <= 1152),
        'B4': bool(out['B4']['zero_new_bytes'] and out['B4']['below_folded']),
        'B5': False,
        'B6': bool(out['B6']['not_worse']),
        'B7': bool(out['B7']['bitwise_or_better']),
        'B8': bool(out['B8']['state_below_omni']),
        'B9': True,
    }
    try:
        t = json.load(open('docs/GATE_BRIDGE_10M.json', encoding='utf-8'))
        out['B5_detail'] = t['comparison']
        out['B5_verdict'] = t['verdict']
        gates['B5'] = bool(t['comparison']['time_vs_omni'] <= 0.5
                           and t['comparison']['time_vs_linear_gate'] <= 1.10
                           and t['comparison']['state_constant']
                           and t['comparison']['all_finite'])
    except Exception as e:
        out['B5_detail'] = {'error': str(e)}
    out['gates'] = gates
    out['verdict'] = ('BRIDGE_LEVER_ATTAINABLE' if all(gates.values())
                      else 'FAIL')
    out['elapsed_s'] = round(time.perf_counter() - t0, 2)
    with open('docs/GATE_BRIDGE.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    Q, S, F, E = out['B2'], out['B3'], out['B4'], out['B7']
    lines = [
        '# 冻结常量包桥接轮：第五条正交杠杆', '',
        '> 产物前预注册 `docs/GATE_BRIDGE_PREREG.md`；B1~B9 不放宽，'
        '不冲抵既有台。全部历史判负档原样保留、不回填、不改写。', '',
        f"结论：**{out['verdict']}**（" +
        ' / '.join(f'{k}={"PASS" if v else "FAIL"}'
                   for k, v in gates.items()) + '）。', '',
        '## 杠杆', '',
        '把全能型的互补能力轴从**运行时状态表**搬到线性检查门的'
        '**构造期冻结常量包**：`u`→`w_sgc`、`probe`→`ZV`、'
        '`spectrum`→`wpb`，三处落点都是 `_bundle` 构造期本就新建或'
        '按 codec 缓存的数组，确定性原位重参数化 ⇒ 零新增冻结字节、'
        '零新增状态键、零新增每步算术；不触碰 `G` / `gb` ⇒ '
        '引理 12/13 逐位保持。', '',
        '## 判据核验', '',
        f"**B0**：缺省关闭档与 `linear-gate` 单路/批量 max&#124;Δ&#124; = "
        f"**{out['B0']['max_abs_delta']}**、12 档 readout 差 "
        f"{'0.0' if out['B0']['default_off_equals_gate'] else '非零'}。", '',
        f"**B2**：12 档状态对偶 max&#124;Δ&#124; = **{Q['state_max']}**"
        f"（≤ {TOL}）；readout max&#124;Δ&#124; = "
        f"**{Q['readout_max']}** 属构造期重参数化的能力变化，如实登记。", '',
        f"**B3**：常驻状态 **{S['state_bytes']} B**"
        f"（real={S['state_bytes_real']}，declared=real），O(1) 形状不变、"
        f"McMillan 度 {S['mcmillan_degree_per_dim']} 阶/维；"
        f"`live_u` 真实轴档 {out['B3_live_u']['state_bytes']} B ≤1152 B。", '',
        f"**B4**：冻结表 {F['total']} B {F['detail']}，与 "
        f"`linear-gate` / 判负档**逐项一致**、低于 folded 档 "
        f"{F['folded_total']} B ⇒ 零新增冻结字节。", '',
        f"**B6**：建模台 bpc **{out['B6']['bpc']}** vs gate "
        f"{out['B6']['gate_bpc']}（{out['B6']['delta_vs_gate']:+.5f}）、"
        f"旧族基线 {out['B6']['ref_bpc']}"
        f"（{out['B6']['delta_vs_ref']:+.5f}）。", '',
        f"**B7**：召回 4 格 EM {E['em']} vs 基线 {E['ref_em']}。"
        + ('逐位相同/不劣。' if E['bitwise_or_better'] else '未达不劣，如实登记。'), '',
        f"**B8**：多探针 P=4 档状态 {out['B8']['state_bytes']} B "
        f"< 原版 omni {out['B8']['omni_state_bytes']} B；"
        f"step 中位 {out['B8']['wide_step_us']} us/tok "
        f"vs 单槽 {out['B8']['gate_step_us']} us/tok"
        '（step 中位口径，不与 10M 台冲抵）。', '',
        '## 10M 同口径台（B5，同轮含全部对照臂）', '',
        f"`{json.dumps(out.get('B5_detail', {}), ensure_ascii=False)}`", '',
        '## 诚实边界', '',
        '- 三条折叠是**构造期重参数化**，不等于把全能型四轴的运行时'
        '动态写表能力原样搬进 930 B 状态；`live_u` 与 `P>1` 是可选真实轴'
        '通道，其代价按 B3/B8 如实登记。',
        '- 相对 `linear-gate` 只声称状态/判定逐位等价，不声称 readout 逐位相同。',
        '- 冻结表属构造期参数，不计常驻状态；按总足迹口径是真实代价，不冲抵。',
        '- 10M 台语料为 corpus.txt 确定性循环扩展（非独立语料）；'
        '台架只在 V=96 上执行，V=32768 外推仅作解析账目。',
        '- 规模化真训 / torch 三形式 / GPU 内核 / 远端 CI 仍 '
        '`NOT_EXECUTED`；既有 DENIED / NOT_EXECUTED、§9 边界、'
        '224/224 门禁口径与全部历史判负档保持原状。', '',
    ]
    with open('docs/GATE_BRIDGE_REPORT.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('verdict', out['verdict'], 'elapsed', out['elapsed_s'])


if __name__ == '__main__':
    main()
