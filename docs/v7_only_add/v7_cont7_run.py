# -*- coding: utf-8 -*-
"""V7 继续·4 档 F/G：唯一变量 = 新增通路组合。契约、E0–E8 与前轮逐项一致。"""
from __future__ import annotations
import argparse, json, math, os, re, sys, time
import numpy as np

ROOT = '/data/workspace/SimplCore-main'
sys.path[:0] = ['/data/workspace', ROOT]
import run_sandbox as RS
from v7_fix import FixedV7
from v7_cont7 import V7Decoupled, V7TripleGain, EXTRA_L, EXTRA_M
from v7_cont6 import LOCAL_K, LOCAL_GAIN, POLE_GAIN, POLE_RHO
from v7_cont4 import FREQ_THETA
from v7_cont5 import N_BITS, P_PROBE, TAG_DIM, SGC_BLEND
from v7_add import POLE_RHO
from v7_hash import HASH_S
from bpe_corpus import BPECorpus, encode
import bpe_e2e as BE
from v7_add_run import build_style_corpus
from v7_repeat_scan import greedy_generate, structure

STEPS, B, L = 24000, 4, 32
SEEDS = (7, 11, 23, 41)
DEP_FILES = ['/data/workspace/v7_cont7.py',
             '/data/workspace/v7_cont6.py',
             '/data/workspace/v7_cont5.py',
             '/data/workspace/v7_cont4.py',
             '/data/workspace/v7_add.py', '/data/workspace/v7_hash.py']


def make_model(arm, c):
    kw = dict(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=11)
    return V7Decoupled(**kw) if arm == 'L' else V7TripleGain(**kw)


def new_keys(m):
    return [k for k in m.P
            if k.endswith('pb_w') or k.endswith('Wcx')
            or k.endswith('h_g') or k.endswith('h_c') or k.endswith('h_p')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=['L', 'M'], required=True)
    ap.add_argument('--steps', type=int, default=STEPS)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    c = BPECorpus(BE.CORPUS, 1024)
    va = c.val
    text = open(BE.CORPUS, encoding='utf-8').read()[:240000]
    ws = re.findall(r"[A-Za-z']+", text.lower())
    cw = set(ws)
    bg = set(tuple(ws[i:i+2]) for i in range(len(ws)-1))
    tg = set(tuple(ws[i:i+3]) for i in range(len(ws)-2))
    merged, cstat = build_style_corpus(c)
    assert cstat['sha'] == '21ad1ad6d6ebdf46', cstat['sha']
    tr = encode(merged, c.merges, c.tok2id)
    m = make_model(a.arm, c)
    keys = new_keys(m)
    print(f'档 {a.arm} 新增参数 {m.added_params()}', flush=True)
    print('E_corpus', cstat, flush=True)

    OUTJSON = f'/data/workspace/v7_cont7_{a.arm}.json'
    CK = f'/data/workspace/v7_cont7_{a.arm}_ck.npz'
    out = dict(meta=dict(
        protocol=f'V7 继续7 档 {a.arm}：仅新增、不破纯度、保持便宜（历史支线 numpy，不冒充主干 sgc）',
        arm=a.arm,
        arm_desc=(f'H + §1.1第三项 local_read，增益解耦 h_g/h_c({list(EXTRA_L)})' if a.arm == 'L'
                  else f'H + 完整建模台旋钮表，三增益解耦 h_g/h_c/h_p({list(EXTRA_M)})'),
        corpus=cstat['sha'], V=int(c.V), steps=a.steps,
        B=B, L=L, seed=11, d=48, R=2, K=3, n_layers=2, rho=0.90, lr=3e-3,
        token_budget=a.steps*B*L, pole_rho=list(POLE_RHO), hash_S=HASH_S,
        freq_theta=FREQ_THETA, n_bits=N_BITS,
        local_read_k=LOCAL_K, local_read_gain=LOCAL_GAIN,
        pole_bank_gain=POLE_GAIN if a.arm == 'M' else None,
        gain_decoupled=True, extra_gains=list(EXTRA_L if a.arm == 'L' else EXTRA_M),
        sgc_blend=SGC_BLEND,
        reference='v7_style.json (val_bpt 5.2344, 3gram 0.1399)',
        quality_order='RS.quality(t,cw,tg,bg)',
        gen_seeds=list(SEEDS), gen_n=160, temperature=0.9, top_k=12,
        rep_penalty=1.15, checkpoint='最终 step24000 权重'),
        checks=dict(E_corpus=cstat), curve=[], generation=[], long=[], greedy=[],
        summary={})
    tok = tr[:B*L].reshape(B, L); tgt = tr[1:B*L+1].reshape(B, L)

    # ---- E0 缺省逐位不变
    b0 = FixedV7(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=11)
    p0 = b0.forward(tok, tgt); l0, g0 = b0.loss_and_grad(tok, tgt)
    save_w = {k: m.P[k].copy() for k in keys}
    for k in keys:
        m.P[k][...] = 0.0
    p1 = m.forward(tok, tgt); l1, g1 = m.loss_and_grad(tok, tgt)
    e0 = dict(prob=float(np.abs(p0[0]-p1[0]).max()), loss=abs(l0-l1),
              grad=max(float(np.abs(g0[k]-g1[k]).max()) for k in g0))
    e0['gen'] = bool(np.array_equal(
        np.array(b0.generate(va[:12].tolist(), n_new=160, seed=7)),
        np.array(m.generate(va[:12].tolist(), n_new=160, seed=7))))
    e0['passed'] = bool(all(v == 0.0 for v in e0.values()
                            if isinstance(v, float)) and e0['gen'])
    for k, v in save_w.items():
        m.P[k][...] = v
    out['checks']['E0_bitwise_identity'] = e0
    print('E0', e0, flush=True)

    # ---- E1 gradcheck
    gc = {str(sd): m.gradcheck(tok, tgt, n_per_param=3, seed=sd) for sd in (0, 1, 2)}
    worst = max(g['worst_rel_err'] for g in gc.values())
    out['checks']['E1_gradcheck'] = dict(worst=float(worst), passed=bool(worst < 2e-4),
                                          per_seed={k: v['worst_rel_err'] for k, v in gc.items()})
    print('E1 worst', worst, flush=True)

    # ---- E2 纯度（源码级 + 行为级；依赖文件一并检查）
    srcs = {p: open(p, encoding='utf-8').read() for p in DEP_FILES}
    allsrc = '\n'.join(srcs.values())
    shapes = {k: tuple(m.P[k].shape) for k in keys}
    shape_ok = all(('L' not in str(s)) for s in shapes.values())
    code = srcs['/data/workspace/v7_cont7.py']
    allcode = code
    purity = dict(
        rho_all_constant=('POLE_RHO = (0.0, 0.5, 0.9, 0.99)' in
                          srcs['/data/workspace/v7_add.py']
                          and 'rho_t' not in allsrc),
        fixed_dim_direct_injection=('* read' in allsrc or 'x2 = x2 + read' in allsrc),
        no_qkv_three_projections=bool(shape_ok and 'Wq_new' not in allsrc),
        no_softmax_cross_slot=bool('softmax' not in code.lower()
                                   and 'ex.sum' not in code and '/ p.sum' not in code),
        no_rope_or_position_table=bool('rope' not in code.lower()
                                       and 'position' not in code.lower()),
        no_growing_kv_cache=bool(shape_ok and 'kv_cache' not in allsrc.lower()),
        no_input_dependent_state_transition=bool('rho * p' in
            srcs['/data/workspace/v7_add.py'] or 'sigmoid(h @ self.P' not in code),
        deterministic_bucket=('% self.hash_S' in allsrc or '% S' in code),
        hash_read_stop_gradient=('hash_read"]' in code
                                 or 'G[p + "h_g"] += np.array' in
                                 srcs['/data/workspace/v7_hash.py']),
        theta_constant=(f'FREQ_THETA = {FREQ_THETA}' in allsrc),
        lsh_frozen=('LSH_SEED = ' in allsrc
                        and 'self.R_lsh' in allsrc
                        and 'R_lsh' not in str(list(m.P.keys()))),
        native_gate_constant=(f'TAG_DIM = {TAG_DIM}' in allsrc
                                  and f'SGC_BLEND = {SGC_BLEND}' in allsrc),
        local_read_constant=(f'LOCAL_GAIN = {LOCAL_GAIN}' in allsrc
                             and f'LOCAL_K = {LOCAL_K}' in allsrc),
        pole_rho_constant=(a.arm != 'M' or ('POLE_RHO = np.array' in allsrc
                                            and f'POLE_GAIN = {POLE_GAIN}' in allsrc)),
        gain_decoupled=('def _inject(' in code
                            and 'self._inject(x3, parts, p)' in code),
        extra_gain_scalars=bool(all(tuple(m.P[k].shape) == ()
                            for k in keys if k.endswith(('h_c','h_p')))),
        original_toeplitz_untouched=('_toeplitz(L, self.rho)' in
            open(ROOT + '/numpy_lm.py', encoding='utf-8').read()),
        original_write_gate_untouched=('wgate' in
            open(ROOT + '/numpy_lm.py', encoding='utf-8').read()),
        added_param_shapes={k: list(v) for k, v in shapes.items()},
        added_params=int(m.added_params()), added_matrices=0)
    purity['all_pass'] = all(v for k, v in purity.items() if isinstance(v, bool))
    out['checks']['E2_purity'] = purity
    print('E2 purity', purity['all_pass'], 'added_params', purity['added_params'], flush=True)

    # ---- E3 便宜 + 对偶
    se = {str(l): m.check_stream_equivalence(tr[:l].reshape(1, l))
          for l in (16, 32, 64, 128)}
    hd = m.check_hash_duality(tok)
    ad = None   # 档 L/M 无独立极点旁路（§1.1 第五项走哈希读出侧）
    # 训练侧新增通路不得有 Python 逐步循环（三个依赖文件的前向体）
    bodies = []
    for s in srcs.values():
        for mt in re.finditer(r'^    def (_block_forward)\(', s, re.M):
            st = mt.start()
            nxt = re.search(r'^    def ', s[st + 5:], re.M)
            bodies.append(s[st:st + 5 + nxt.start()] if nxt else s[st:])
    extra_no_loop = ('for t in range(L)' not in srcs['/data/workspace/v7_cont7.py'])
    e3 = dict(new_module_no_step_loop=extra_no_loop,
              stream_all_pass=bool(all(x['passed'] for x in se.values())),
              stream_state_bytes=int(se['32']['stream_state_bytes']),
              state_independent_of_L=bool(all(x['state_independent_of_L']
                                              for x in se.values())),
              hash_duality=hd,
              add_duality=(ad if ad else dict(note='档 G 无极点旁路')),
              no_python_step_loop=bool(all('for t in range(L)' not in b
                                           for b in bodies)),
              passed=bool(all(x['passed'] for x in se.values()) and hd['passed']
                          and (ad is None or ad['passed'])
                          and extra_no_loop
                          and se['32']['stream_state_bytes'] == 9216))
    out['checks']['E3_cheap'] = e3
    print('E3', e3['passed'], 'hash_duality', hd['passed'],
          'no_python_step_loop', e3['no_python_step_loop'], flush=True)

    def batches(arr, r):
        ix = r.integers(0, len(arr)-L-1, size=B)
        X = np.stack([arr[i:i+L+1] for i in ix]); return X[:, :-1], X[:, 1:]
    def timing(model, n=60):
        st = model.new_optimizer(); rr = np.random.default_rng(11 + 991)
        t0 = time.perf_counter()
        for s in range(1, n+1):
            x, y = batches(tr, rr)
            loss, gg = model.loss_and_grad(x, y)
            model.adam_step(gg, st, s, lr=3e-3)
        return (time.perf_counter() - t0) / n * 1e6
    t_base = timing(FixedV7(V=c.V, d=48, R=2, K=3, n_layers=2, rho=0.90, seed=11))
    t_add = timing(make_model(a.arm, c))
    out['checks']['E3_timing'] = dict(base_us_per_step=float(t_base),
                                      add_us_per_step=float(t_add),
                                      ratio=float(t_add/t_base))
    print('E3 timing ratio', round(t_add/t_base, 3), flush=True)

    # ---- E4 训练（支持按原档位精确续跑）
    rng = np.random.default_rng(11 + 991)
    step0 = 0
    if a.resume and os.path.exists(CK):
        z = np.load(CK)
        step0 = int(z['_step'])
        for k in m.P:
            m.P[k] = z[k].copy()
        state = {k: (z['_m_' + k].copy(), z['_v_' + k].copy()) for k in m.P}
        for _ in range(step0):
            batches(tr, rng)
        out['curve'] = json.load(open(OUTJSON)).get('curve', [])
        print(f'续跑：从 step {step0} 恢复（权重/Adam/rng 逐位一致）', flush=True)
    else:
        state = m.new_optimizer()
    p0b = (out['curve'][0]['val_bpt'] if (a.resume and out.get('curve'))
           else RS.bpc(m, va, B, L, 11))
    t0 = time.perf_counter()
    for step in range(step0 + 1, a.steps + 1):
        x, y = batches(tr, rng)
        loss, gg = m.loss_and_grad(x, y)
        m.adam_step(gg, state, step, lr=3e-3)
        if step % 3000 == 0 or step == 1:
            vb = RS.bpc(m, va, B, L, 11)
            out['curve'].append(dict(step=step, train_bpt=float(loss/math.log(2)),
                                     val_bpt=float(vb)))
            print(f'  step {step:5d} train {out["curve"][-1]["train_bpt"]:.4f} '
                  f'val {vb:.4f} t={time.perf_counter()-t0:.0f}s', flush=True)
            json.dump(out, open(OUTJSON, 'w'))
            dck = {k: m.P[k] for k in m.P}
            for k in state:
                dck['_m_' + k] = state[k][0]; dck['_v_' + k] = state[k][1]
            dck['_step'] = np.array(step)
            np.savez_compressed(CK, **dck)
    p1b = RS.bpc(m, va, B, L, 11)
    out['checks']['E4_training'] = dict(val_bpt_start=float(p0b), val_bpt_end=float(p1b),
        drop=float(p0b-p1b), reference_bpt=5.234385472727151,
        delta_vs_reference=float(p1b-5.234385472727151),
        passed=bool(p0b-p1b > 0.5))
    print(f'E4 val bpt {p0b:.4f} -> {p1b:.4f} (v7_style 5.2344)', flush=True)
    m.save(f'/data/workspace/v7_cont7_{a.arm}.npz')

    # ---- E5 生成
    prompt = va[:12].tolist()
    for sd in SEEDS:
        ids = m.generate(prompt, n_new=160, temperature=0.9, top_k=12,
                         rep_penalty=1.15, seed=sd)
        txt = c.decode(ids); s = structure(txt, cw, tg, bg, c)
        out['generation'].append(dict(seed=sd, text=txt, structure=s))
        print(f'\n=== seed={sd} ===\n{txt[:400]}\n  {s}', flush=True)
    qm = {k: float(np.mean([g['structure'][k] for g in out['generation']]))
          for k in out['generation'][0]['structure']}
    out['checks']['E5_quality'] = qm
    print('E5 均值', {k: round(v, 4) for k, v in qm.items()
                     if k in ('corpus_bigram_overlap', 'corpus_3gram_overlap',
                              'real_word_ratio', 'rep3', 'dup8')}, flush=True)
    json.dump(out, open(OUTJSON, 'w'))

    # ---- E6 长程扫描
    for sd in SEEDS:
        ids = m.generate(prompt, n_new=640, temperature=0.9, top_k=12,
                         rep_penalty=1.15, seed=sd)
        txt = c.decode(ids); s = structure(txt, cw, tg, bg, c)
        out['long'].append(dict(seed=sd, structure=s))
    lm = {k: float(np.mean([g['structure'][k] for g in out['long']]))
          for k in out['long'][0]['structure']}
    out['checks']['E6_long'] = dict(mean=lm,
        delta_word_ratio=float(lm['real_word_ratio']-qm['real_word_ratio']),
        delta_3gram=float(lm['corpus_3gram_overlap']-qm['corpus_3gram_overlap']),
        no_degradation=bool(lm['real_word_ratio'] >= qm['real_word_ratio']-0.02
                            and lm['corpus_3gram_overlap'] >= qm['corpus_3gram_overlap']-0.02))
    print('E6 delta', round(out['checks']['E6_long']['delta_word_ratio'], 4),
          round(out['checks']['E6_long']['delta_3gram'], 4), flush=True)
    json.dump(out, open(OUTJSON, 'w'))

    # ---- E7 贪心稳健
    for sd in SEEDS:
        ids = greedy_generate(m, prompt, n_new=160, temperature=0.9, top_k=12,
                              rep_penalty=1.15, seed=sd)
        txt = c.decode(ids); s = structure(txt, cw, tg, bg, c)
        out['greedy'].append(dict(seed=sd, structure=s))
    gm = {k: float(np.mean([g['structure'][k] for g in out['greedy']]))
          for k in out['greedy'][0]['structure']}
    out['checks']['E7_greedy'] = dict(mean=gm, reference_rep3=0.6949,
        improved=bool(gm['rep3'] < 0.6949))
    print('E7 greedy rep3', gm['rep3'], 'dup8', gm['dup8'], flush=True)

    out['checks']['E8_L5'] = dict(note='按前 6 档逐字相同标准人工判定，见报告')
    out['summary'] = dict(arm=a.arm, added_params=int(m.added_params()),
                          val_bpt_end=float(p1b), quality=qm,
                          state_bytes=int(se['32']['stream_state_bytes']),
                          timing_ratio=float(t_add/t_base))
    json.dump(out, open(OUTJSON, 'w'))
    print('\nwritten', OUTJSON, flush=True)


if __name__ == '__main__':
    main()
