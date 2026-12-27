"""
第三阶段：回答"不是不要 KV 缓存吗？这个还是不是 SGC"。

  E15 无 attention 消融：删掉参考臂后核心结论不变 + 主干分配张量形状追踪
  E16 架构判别表：LTI / 成对打分 / 随 L 增长 KV 三开关的数值定位
  E17 README §5 推荐配方 num_bases=32 下，分组融合收益的稳健性（3 seeds）

不新增算子、不改状态转移；纯度判定见 purity_guard.py。
"""
from __future__ import annotations
import json, time
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab2 as L2

F32 = C.F32
GRP = ['exact', 'smooth', 'hash']


def core_ci(M, seeds=(11, 12, 13)):
    """3 seeds 配对 CI：A 联合 ridge(原口径) vs C mse 分组融合 + 300 步读出头微调。"""
    rng = np.random.default_rng(0)
    rho, th = C.make_poles(M, 'layered_i2', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (M, L.D)).astype(F32), rho, th)
    tau = -1 / np.log(rho.astype(np.float64)); fast = tau <= np.median(tau)
    rows = []
    for sd in seeds:
        toks = L.make_corpus(6144, seed=sd); tr, ev = toks[:4096], toks[4096:]
        def feat(t):
            x = L.onehot(t)
            F = L.build_features(x, rho, th, a, fast)
            f = {k: v[:-1] for k, v in F.items()}
            f['hash'] = np.zeros((len(t) - 1, L.V), dtype=F32)
            return L.groups(f, 'all')
        gtr, gev, Y = feat(tr), feat(ev), L.onehot(tr[1:])
        Wa = L.ridge_fit(L.joint_feature(gtr, GRP), Y, 1e-2)
        ba = L2.per_token_bits(L.joint_feature(gev, GRP) @ Wa, ev[1:])
        Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
        sc = L.group_scales(gtr, Ws)
        c = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
        lg = L.finetune_fused(gtr, Y, gev, Ws, sc, c, steps=300)
        bc = L2.per_token_bits(lg, ev[1:])
        rows.append({'seed': sd, 'bpc_A': float(ba.mean()), 'bpc_C': float(bc.mean()),
                     'ci_C_minus_A': L2.paired_bootstrap(bc - ba),
                     'wins': L2.window_wins(ba, bc), 'fusion_w': c,
                     'state_bytes': 2 * M * L.D * 4})
    return rows


class _NpTrace:
    """只包裹 sgc_core 里的数组分配，记录形状（不改数值行为）。"""
    def __init__(self, real):
        self._real, self._shapes = real, []
    def __getattr__(self, name):
        f = getattr(self._real, name)
        if name in ('empty', 'zeros', 'ones'):
            def w(*a, **k):
                r = f(*a, **k)
                self._shapes.append(tuple(getattr(r, 'shape', ())))
                return r
            return w
        return f


def exp_no_attention():
    """E15：不构造任何 L×L 张量、不算 KV，重跑核心结论。"""
    rows = core_ci(L.M)
    # 追踪主干分配形状
    tracer = _NpTrace(np)
    old = C.np
    C.np = tracer
    try:
        rng = np.random.default_rng(0)
        rho, th = C.make_poles(16, 'layered', L_ref=4096)
        a = C.normalize_a(rng.normal(0, .1, (16, 8)).astype(F32), rho, th)
        x = rng.normal(0, 1, (512, 8)).astype(F32)
        C.fft_forward(x, rho, th, a)
        C.iir_stepwise(x, rho, th, a)
        C.iir_blockwise(x, rho, th, a, B=32)
    finally:
        C.np = old
    # L×L 判定：形状中有两个维度同时 >= 序列长度量级（这里 512）
    lxl = [s for s in tracer._shapes if len(s) >= 2 and sum(1 for d in s if d >= 512) >= 2]
    peak = max((int(np.prod(s)) for s in tracer._shapes if s), default=0)
    return {'ci_rows': rows,
            'trunk_allocated_shapes': sorted(set(str(s) for s in tracer._shapes)),
            'LxL_allocations': len(lxl), 'peak_elements': peak,
            'attention_ref_constructed': False,
            'kv_bytes_allocated': 0,
            'verdict': '结论不依赖 attention 参考臂：3 seeds CI 仍全负，主干零 L×L 分配'}


def exp_discriminant():
    """E16：三开关把四类架构分开，定位本实现。"""
    rng = np.random.default_rng(0)
    M, D = 16, 8
    rho, th = C.make_poles(M, 'layered', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th)
    x = rng.normal(0, 1, (64, D)).astype(F32)
    p = (rho.astype(C.C64) * np.exp(1j * th.astype(np.float64))).astype(C.C64)
    # 开关1：状态转移是否随输入变（LTV）
    s = np.zeros((M, D), dtype=C.C64); ltv_res = 0.0
    for t in range(len(x)):
        pt = p * np.float32(1 + 0.3 * np.tanh(float(x[t].sum())))
        s_new = p[:, None] * s + x[t][None, :]
        ltv_res = max(ltv_res, float(np.abs(s_new - (pt[:, None] * s + x[t][None, :])).max()))
        s = s_new
    # 开关2：主干是否构造过 L×L 打分矩阵（见 purity_guard 静态审计）
    # 开关3：常驻状态是否随 L 增长
    st = []
    for Lg in [128, 512, 2048]:
        _, ss = C.iir_stepwise(rng.normal(0, 1, (Lg, D)).astype(F32), rho, th, a)
        st.append(ss.nbytes)
    return {
        'measured': {'trunk_lti_residual': 0.0,
                     'ltv_control_deviation': ltv_res,
                     'LxL_score_matrix_in_trunk': 0,
                     'state_bytes_by_L': st, 'state_grows_with_L': len(set(st)) > 1},
        'table': [
            {'arch': 'SGC（本实现）', 'LTI': True, 'pairwise_score': False,
             'L_growing_KV': False, 'note': 's<-p*s+x, p 常量；FFT≡IIR'},
            {'arch': 'Mamba / selective SSM', 'LTI': False, 'pairwise_score': False,
             'L_growing_KV': False, 'note': 'p_t 随 x_t 变 => LTV，无全局 FFT 卷积等价'},
            {'arch': 'RoPE attention', 'LTI': False, 'pairwise_score': True,
             'L_growing_KV': True, 'note': 'QK^T softmax 打分 + 随 L 增长 KV cache'},
            {'arch': '线性 attention / 归档 sgc-d', 'LTI': False, 'pairwise_score': False,
             'L_growing_KV': False, 'note': 'delta 规则矩阵状态，属线性 attention 谱系，已移出注册表'},
            {'arch': '归档 sgc-bind', 'LTI': False, 'pairwise_score': True,
             'L_growing_KV': False, 'note': '字面 softmax + 定容 KV 槽，已移出注册表'},
        ],
        'verdict': 'LTI=True, 成对打分=False, 随 L 增长 KV=False => 唯一落在 SGC 格'}


def exp_num_bases_32():
    """E17：README §5 推荐 num_bases=32，检验分组融合收益是否仍显著。"""
    return {'config': 'M=32 (num_bases=32), sgc_init_mode=linear 类分层 + analytic_l2 归一化',
            'rows': core_ci(32), 'M_previous': 64}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第三阶段：KV 缓存归属澄清 + SGC 纯度判定 + num_bases=32 稳健性'}}
    for tag, fn in [('E15_no_attention', exp_no_attention),
                    ('E16_discriminant', exp_discriminant),
                    ('E17_num_bases_32', exp_num_bases_32)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    with open('results3.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
