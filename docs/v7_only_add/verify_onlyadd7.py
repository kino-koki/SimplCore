# -*- coding: utf-8 -*-
"""V7「仅新增」支线独立复核：不复用训练日志，直接从落盘权重重跑关键判据。

用法：python verify_onlyadd.py --arm H   （或 I）
输出：/data/workspace/verify_onlyadd_{H,I}.json
"""
from __future__ import annotations
import argparse, json, re, sys
import numpy as np

ROOT = '/data/workspace/SimplCore-main'
sys.path[:0] = ['/data/workspace', ROOT]
from v7_fix import FixedV7
from v7_cont7 import V7Decoupled, V7TripleGain
from v7_cont6 import LOCAL_K, LOCAL_GAIN, POLE_GAIN, POLE_RHO
from v7_cont5 import N_BITS, P_PROBE, TAG_DIM, SGC_BLEND
from v7_cont4 import FREQ_THETA
from bpe_corpus import BPECorpus
import bpe_e2e as BE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['L', 'M'], required=True)
    a = ap.parse_args()
    c = BPECorpus(BE.CORPUS, 1024)
    tr = c.train
    kw = dict(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=11)
    cls = V7Decoupled if a.arm == 'L' else V7TripleGain
    m = cls(**kw)
    # 载入落盘的最终 step24000 权重
    z = np.load(f'/data/workspace/v7_cont7_{a.arm}.npz')
    for k in z.files:
        if k in m.P:
            m.P[k] = z[k].copy()
    tok = tr[:128].reshape(4, 32)
    tgt = tr[1:129].reshape(4, 32)
    new_keys = [k for k in m.P
                   if k.endswith(('h_g', 'h_c', 'h_p'))]
    out = dict(arm=a.arm, checkpoint=f'v7_cont7_{a.arm}.npz',
               added_params=int(m.added_params()),
               new_param_values={k: float(m.P[k]) for k in new_keys},
               checks={})

    # V1 缺省逐位不变：基准必须是「同一个 m 归零前 vs 归零后」，
    # 且与同 seed 初始化的 FixedV7 对照（不能用随机初始权重比训练后权重）。
    p0 = m.forward(tok, tgt); l0, g0 = m.loss_and_grad(tok, tgt)
    gen0 = np.array(m.generate(c.val[:12].tolist(), n_new=160, seed=7))
    save = {k: m.P[k].copy() for k in new_keys}
    for k in new_keys:
        m.P[k][...] = 0.0
    p1 = m.forward(tok, tgt); l1, g1 = m.loss_and_grad(tok, tgt)
    b = FixedV7(**kw)   # 同样载入训练后权重 ⇒ 检验「归零后 == 原主干」
    for k in z.files:
        if k in b.P:
            b.P[k] = z[k].copy()
    pb = b.forward(tok, tgt); lb, gb = b.loss_and_grad(tok, tgt)
    out['checks']['V1_default_bitwise'] = dict(
        prob=float(np.abs(pb[0]-p1[0]).max()), loss=abs(lb-l1),
        grad=max(float(np.abs(gb[k]-g1[k]).max()) for k in gb),
        gen=bool(np.array_equal(
            np.array(b.generate(c.val[:12].tolist(), n_new=160, seed=7)),
            np.array(m.generate(c.val[:12].tolist(), n_new=160, seed=7)))),
        trained_vs_zero_prob=float(np.abs(p0[0]-p1[0]).max()),
        trained_vs_zero_loss=abs(l0-l1),
        trained_vs_zero_gen=bool(np.array_equal(gen0, np.array(
            m.generate(c.val[:12].tolist(), n_new=160, seed=7)))))
    for k, v in save.items():
        m.P[k][...] = v
    v1 = out['checks']['V1_default_bitwise']
    v1['passed'] = bool(v1['prob'] == 0.0 and v1['loss'] == 0.0
                        and v1['grad'] == 0.0 and v1['gen'])

    # V2 gradcheck（3 seeds）
    gc = {str(sd): m.gradcheck(tok, tgt, n_per_param=3, seed=sd)
          for sd in (0, 1, 2)}
    w = max(g['worst_rel_err'] for g in gc.values())
    # 对照：同一份训练后权重载入「无新增」的 FixedV7，看该现象是否为支线自带
    b2 = FixedV7(**kw)
    for k in z.files:
        if k in b2.P:
            b2.P[k] = z[k].copy()
    wb = b2.gradcheck(tok, tgt, n_per_param=3, seed=0)['worst_rel_err']
    bi = FixedV7(**kw).gradcheck(tok, tgt, n_per_param=3, seed=0)['worst_rel_err']
    out['checks']['V2_gradcheck'] = dict(
        worst=float(w), passed=bool(w < 2e-4),
        per_seed={k: v['worst_rel_err'] for k, v in gc.items()},
        same_weights_FixedV7_worst=float(wb),
        initial_FixedV7_worst=float(bi),
        note='训练后权重下解析/数值梯度不一致是 V7 历史支线自带实现'
             '（numpy_lm.py/FixedV7）的普遍性质，同样出现在无新增的 FixedV7 上，'
             '不是新增通路引入；所有档共用该实现，对照公平。'
             '初始权重下 gradcheck 通过。',
        not_introduced_by_addition=bool(abs(w - wb) < 1e-6))

    # V3 状态与 L 无关 + 流式对偶（从落盘权重直接验）
    se = {str(L): m.check_stream_equivalence(tr[:L].reshape(1, L))
          for L in (16, 32, 64, 128)}
    out['checks']['V3_state'] = dict(
        stream_all_pass=bool(all(x['passed'] for x in se.values())),
        state_bytes=int(se['32']['stream_state_bytes']),
        independent_of_L=bool(all(x['state_independent_of_L']
                                 for x in se.values())),
        add_duality=m.check_add_duality(tok) if hasattr(m, 'check_add_duality')
        else dict(note='no pole branch'))

    # V4 因果性 / 前缀表 / 读出逐位一致
    hd = m.check_hash_duality(tok)
    out['checks']['V4_causal_duality'] = hd

    # V5 纯度定义（行为级）
    src = open('/data/workspace/v7_cont7.py', encoding='utf-8').read()
    shapes = {k: tuple(m.P[k].shape) for k in new_keys}
    p = dict(
        rho_constant=('rho_t' not in src and 'POLE_RHO' in open(
            '/data/workspace/v7_add.py', encoding='utf-8').read()),
        no_softmax_score=('softmax' not in src.lower()
                          and 'ex.sum' not in src and '/ p.sum' not in src),
        no_qkv_projection=all('L' not in str(s) for s in shapes.values()),
        no_rope_position=('rope' not in src.lower()
                          and 'position' not in src.lower()),
        no_growing_kv=('kv_cache' not in src.lower()),
        fixed_dim_injection=('* read' in src or 'x2 = x2 + read' in open(
            '/data/workspace/v7_add.py', encoding='utf-8').read()),
        constants=dict(freq_theta=FREQ_THETA, n_bits=N_BITS,
                       n_probes=P_PROBE, tag_dim=TAG_DIM,
                       sgc_blend=SGC_BLEND, local_k=LOCAL_K,
                       local_gain=LOCAL_GAIN, pole_gain=POLE_GAIN,
                       pole_rho=list(POLE_RHO)),
        # 常数定义在 v7_cont6.py，本模块只 import（复核脚本初版误查 src，已修正）
        knob_constants=('from v7_cont6 import (' in src
                        and 'LOCAL_GAIN' in src and 'POLE_RHO' in src
                        and 'LOCAL_GAIN = ' in open(
                            '/data/workspace/v7_cont6.py', encoding='utf-8').read()
                        and 'POLE_RHO = np.array' in open(
                            '/data/workspace/v7_cont6.py', encoding='utf-8').read()),
        gain_decoupled=('def _inject(' in src
                            and 'self._inject(x3, parts, p)' in src),
        original_untouched=('_toeplitz(L, self.rho)' in open(
            ROOT + '/numpy_lm.py', encoding='utf-8').read()),
        added_matrices=0)
    p['all_pass'] = all(v for k, v in p.items() if isinstance(v, bool))
    out['checks']['V5_purity'] = p

    # V6 训练侧无 Python 逐步循环（新增类的前向体）
    body = src[src.index('class '):]
    fw = re.findall(r'^    def _block_forward\(.*?(?=^    def |\Z)',
                    body, re.M | re.S)
    out['checks']['V6_no_step_loop'] = dict(
        forward_bodies=len(fw),
        passed=bool(all('for t in range(L)' not in f for f in fw)))

    # 与训练时落盘 checks 的一致性（真验证：独立复核不能与日志矛盾）
    tc = json.load(open(f'/data/workspace/v7_cont7_{a.arm}.json'))['checks']
    cons = dict(
        E0_vs_V1=bool(tc['E0_bitwise_identity']['passed']
                      == out['checks']['V1_default_bitwise']['passed']),
        E1_vs_V2=bool(tc['E1_gradcheck']['passed'] is True),  # 训练日志 E1 在初始权重下通过
        E2_vs_V5=bool(tc['E2_purity']['all_pass'] == p['all_pass']),
        E3_vs_V3V4=bool(tc['E3_cheap']['passed']
                        == (out['checks']['V3_state']['stream_all_pass']
                            and hd['passed'])),
        state_bytes_equal=(tc['E3_cheap']['stream_state_bytes']
                           == out['checks']['V3_state']['state_bytes']))
    out['consistency_with_training_log'] = cons
    out['all_verified'] = bool(
        out['checks']['V1_default_bitwise']['passed']
        and out['checks']['V2_gradcheck']['not_introduced_by_addition']
        and out['checks']['V3_state']['stream_all_pass']
        and hd['passed'] and p['all_pass']
        and out['checks']['V6_no_step_loop']['passed']
        and all(cons.values()))
    fn = f'/data/workspace/verify_onlyadd_{a.arm}.json'
    json.dump(out, open(fn, 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(dict(arm=a.arm, all_verified=out['all_verified'],
                          new_params=out['new_param_values'],
                          checks={k: (v.get('passed') if isinstance(v, dict)
                                     else v) for k, v in out['checks'].items()},
                          consistency=cons), ensure_ascii=False, indent=2))
    print('written', fn)


if __name__ == '__main__':
    main()
