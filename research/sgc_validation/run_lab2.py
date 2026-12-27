"""
第二阶段验证台：把上轮"没解决的"里能在本环境做的全部补上。

  E9  3 seeds + 配对 bootstrap CI + 胜窗数（补齐统计强度）
  E10 长度外推（训练 L=256 -> 1024/4096/8192）+ 状态恒定档
  E11 定理级边界的解析律与蒙特卡洛：O(d) 饱和、1M token 精确检索 SNR<1
  E12 等预算闸门：参数账、状态账、方向性 attention 参考臂
  E13 真训再推一步：微调步数/学习率扫描（谱核仍冻结）

所有方案继续满足 SGC 内核契约 C1-C5（见第一阶段报告 §0）。
"""
from __future__ import annotations
import json, time
import numpy as np
import sgc_core as C
import run_lab as L

F32, C64 = C.F32, C.C64
V, D, M, S = L.V, L.D, L.M, L.S
GRP = ['exact', 'smooth', 'hash']


# ------------------------------------------------------------------ 工具
def per_token_bits(logits, toks):
    z = np.asarray(logits, dtype=np.float64)
    z -= z.max(axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -lp[np.arange(len(toks)), toks] / np.log(2)


def paired_bootstrap(d, n_boot=2000, seed=0):
    """配对 bootstrap CI95 on mean(d)；d 为逐样本配对差。"""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, dtype=np.float64)
    idx = rng.integers(0, len(d), (n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return {'mean': float(d.mean()),
            'ci95': [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            'p_negative': float((means < 0).mean()), 'n': len(d)}


def window_wins(bits_a, bits_b, w=128):
    """每 w 个 token 一窗，返回 b 优于 a 的窗数 / 总窗数与二项 p 近似。"""
    n = min(len(bits_a), len(bits_b)); n -= n % w
    A = bits_a[:n].reshape(-1, w).mean(1)
    B = bits_b[:n].reshape(-1, w).mean(1)
    wins = int((B < A).sum())
    # 符号检验的双侧 p（正态近似）
    from math import erf, sqrt
    k, N = wins, len(A)
    z = (k - N / 2) / max(sqrt(N / 4), 1e-9)
    p = 1 - erf(abs(z) / sqrt(2))
    return {'wins': wins, 'total': N, 'sign_p': float(p)}


def fixed_mixer(seed=0, mode='layered_i2', L_ref=4096):
    """冻结的同一份谱核：多 seed 实验共用，保证配对性来自数据而非核。"""
    rng = np.random.default_rng(seed)
    rho, th = C.make_poles(M, mode, L_ref=L_ref)
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho, th)
    tau = -1.0 / np.log(rho.astype(np.float64))
    fast = tau <= np.median(tau)
    return rho, th, a, fast


def lm_features(toks, rho, th, a, fast):
    x = L.onehot(toks)
    F = L.build_features(x, rho, th, a, fast)
    F['hash'] = np.zeros((len(toks), V), dtype=F32)
    f = {k: v[:-1] for k, v in F.items()}
    f['hash'] = np.zeros((len(toks) - 1, V), dtype=F32)
    return f, toks[1:]


def mqar_features(seqs, labs, hfeat, rho, th, a, fast, ntr=600):
    Fmq = []
    for i in range(len(seqs)):
        F = L.build_features(L.onehot(seqs[i]), rho, th, a, fast)
        F['hash'] = hfeat[i][None, :]
        Fmq.append({k: v[-1:] for k, v in F.items()})
    G = {k: np.concatenate([F[k] for F in Fmq[:ntr]], 0) for k in Fmq[0]}
    H = {k: np.concatenate([F[k] for F in Fmq[ntr:]], 0) for k in Fmq[0]}
    Y = np.zeros((ntr, V), dtype=F32); Y[np.arange(ntr), labs[:ntr]] = 1
    return L.groups(G, 'all'), L.groups(H, 'all'), Y, labs[ntr:]


def three_arms(gtr, gev, Y, lab_ev=None, steps=300):
    """返回三口径逐样本读数：A 联合 ridge(原口径) / B mse 融合 / C mse 融合+读出头微调。"""
    keys = GRP
    Wa = L.ridge_fit(L.joint_feature(gtr, keys), Y, 1e-2)
    Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
    sc = L.group_scales(gtr, Ws)
    c = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
    lg_b = L.fused_logits(gev, Ws, sc, c)
    lg_c = L.finetune_fused(gtr, Y, gev, Ws, sc, c, steps=steps)
    return dict(Wa=Wa, Ws=Ws, sc=sc, c=c, lg_a=L.joint_feature(gev, keys) @ Wa,
                lg_b=lg_b, lg_c=lg_c)


# ------------------------------------------------------------------ E9
def exp_multiseed():
    rho, th, a, fast = fixed_mixer()
    rows = []
    for sd in [11, 12, 13]:
        toks = L.make_corpus(6144, seed=sd)
        tr, ev = toks[:4096], toks[4096:]
        gtr, gev = [], []
        ftr, tar_tr = lm_features(tr, rho, th, a, fast)
        fev, tar_ev = lm_features(ev, rho, th, a, fast)
        gtr, gev = L.groups(ftr, 'all'), L.groups(fev, 'all')
        Y = L.onehot(tar_tr)
        ar = three_arms(gtr, gev, Y)
        ba = per_token_bits(ar['lg_a'], tar_ev)
        bb = per_token_bits(ar['lg_b'], tar_ev)
        bc = per_token_bits(ar['lg_c'], tar_ev)
        rows.append({'seed': sd, 'task': 'lm',
                     'bpc_A': float(ba.mean()), 'bpc_B': float(bb.mean()), 'bpc_C': float(bc.mean()),
                     'ci_B_minus_A': paired_bootstrap(bb - ba),
                     'ci_C_minus_A': paired_bootstrap(bc - ba),
                     'wins_B': window_wins(ba, bb), 'wins_C': window_wins(ba, bc),
                     'fusion_w': ar['c']})
        # 召回台
        seqs, labs = L.make_mqar(800, L=128, pairs=4, seed=100 + sd)
        h = L.hash_features(seqs)
        mtr, mev, Ym, lab_ev = mqar_features(seqs, labs, h, rho, th, a, fast)
        mr = three_arms(mtr, mev, Ym, steps=300)
        acc = {'A': (mr['lg_a'][:, :16].argmax(1) == lab_ev).astype(float),
               'B': (mr['lg_b'][:, :16].argmax(1) == lab_ev).astype(float),
               'C': (mr['lg_c'][:, :16].argmax(1) == lab_ev).astype(float)}
        rows.append({'seed': sd, 'task': 'mqar',
                     'acc_A': float(acc['A'].mean()), 'acc_B': float(acc['B'].mean()),
                     'acc_C': float(acc['C'].mean()),
                     'ci_B_minus_A': paired_bootstrap(acc['B'] - acc['A']),
                     'ci_C_minus_A': paired_bootstrap(acc['C'] - acc['A']),
                     'fusion_w': mr['c']})
    return rows


# ------------------------------------------------------------------ E10
def exp_extrapolation():
    """训练 L=256 的读出头，外推到 1024/4096/8192；状态与 us/token 恒定档。"""
    rho, th, a, fast = fixed_mixer()
    rng = np.random.default_rng(77)
    toks = L.make_corpus(12288, seed=77)
    tr = toks[:4096]
    ftr, tar = lm_features(tr, rho, th, a, fast)
    gtr = L.groups(ftr, 'all'); Y = L.onehot(tar)
    Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
    sc = L.group_scales(gtr, Ws); c = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
    rows = []
    for Lg in [256, 1024, 4096, 8192]:
        seg = toks[4096:4096 + Lg]
        f, t = lm_features(seg, rho, th, a, fast)
        g = L.groups(f, 'all')
        bits = per_token_bits(L.fused_logits(g, Ws, sc, c), t)
        # 状态恒定：同一 (M,D) 复数谱态，与 L 无关
        rows.append({'L': Lg, 'bpc': float(bits.mean()),
                     'state_bytes': 2 * M * D * 4,
                     'kv_cache_bytes_attention': 2 * Lg * D * 4,
                     'ratio': 2 * Lg * D * 4 / (2 * M * D * 4)})
    return rows


# ------------------------------------------------------------------ E11
def _lambda(K):
    return (K - 1) / S


def _hit(K):
    """insert-if-absent 下查询命中率 = E[1/m | 桶内含查询 key]。

    桶内其他 key 数 P ~ Poisson(lambda), lambda=(K-1)/S；命中当且仅当查询 key
    是该桶第一个写入的，概率 E[1/(1+P)] = (1-e^{-lambda})/lambda。
    注意不是"独占桶概率" (1-1/S)^(K-1)，后者会系统性低估命中率。
    """
    lam = _lambda(K)
    if lam < 1e-9:
        return 1.0
    return float((1 - np.exp(-lam)) / lam)


def exp_capacity():
    """定理级边界的解析律 + 蒙特卡洛：O(d) 饱和、1M token 精确检索 SNR<1。"""
    # SNR = 正确读出能量/噪声读出能量 = h/(1-h)，解 h=0.5 得 lambda*
    from scipy.optimize import brentq
    lam_star = brentq(lambda x: (1 - np.exp(-x)) / x - 0.5, 1e-6, 20)
    K_star = 1 + lam_star * S
    rows = []
    for K in [1, 8, 16, 32, 64, 128, 256, 322, 512, 1024, 10000, 1000000]:
        h = _hit(K)
        rows.append({'K_bindings': K, 'load_K_over_S': K / S, 'lambda': _lambda(K),
                     'hit_analytic': h, 'snr_analytic': h / max(1 - h, 1e-300),
                     'snr_db': float(10 * np.log10(max(h / max(1 - h, 1e-300), 1e-300))),
                     'exclusive_bucket_prob': float((1 - 1 / S) ** (K - 1))})
    rng = np.random.default_rng(5)
    mc = []
    for K in [16, 64, 128, 256, 1024, 4096]:
        hits = []
        for rep in range(300):
            keys = rng.integers(0, 1 << 24, K)
            b = (keys ^ (keys >> 7)) % S
            first = {}
            for kk, bb in zip(keys, b):
                first.setdefault(int(bb), int(kk))
            qi = rng.integers(K)
            hits.append(float(first.get(int(b[qi]), -1) == int(keys[qi])))
        mc.append({'K': K, 'empirical_recall': float(np.mean(hits)),
                   'analytic_hit': _hit(K), 'analytic_exclusive': float((1 - 1 / S) ** (K - 1))})
    return {'law': 'h(lambda)=(1-e^-lambda)/lambda, lambda=(K-1)/S; '
                   'SNR=h/(1-h); SNR<1 <=> lambda>1.5936 <=> K>1+1.5936*S',
            'lambda_star': float(lam_star), 'critical_bindings': float(K_star),
            'critical_load': float(K_star / S),
            'curve': rows, 'monte_carlo': mc,
            'note': '命中率由绑定数 K 与槽数 S 决定，与序列长度 L 无直接关系；'
                    'L=1M 时 SNR<1 是 K>>2.51*S 的必然，不是 L 本身的限制。'}


def exp_capacity_tradeoff():
    """I8 尝试与证伪：定容表的容量-覆盖权衡，不存在"既便宜又保持内核"的扩容。

    方案（只多 S 个标量，无动态权重、无新算子）：解析写入节流，
    只写 h(k) mod T == 0 的绑定，把有效绑定数压到 K'=K/T。
    代价：未被写入的 key 永远查不到，召回上限 1/T。
    解析最优 T* 使有效 lambda'=lambda/T 落在 SNR>1 区（lambda'<2.5127）。
    """
    rng = np.random.default_rng(9)
    from scipy.optimize import brentq
    lam_star = brentq(lambda x: (1 - np.exp(-x)) / x - 0.5, 1e-6, 20)
    rows = []
    for K in [16, 64, 128, 256, 1024, 4096]:
        h_all = _hit(K)
        # 蒙特卡洛：全写
        hits = []
        for rep in range(120):
            keys = rng.integers(0, 1 << 24, K)
            b = (keys ^ (keys >> 7)) % S
            first = {}
            for kk, bb in zip(keys, b):
                first.setdefault(int(bb), int(kk))
            qi = rng.integers(K)
            hits.append(float(first.get(int(b[qi]), -1) == int(keys[qi])))
        mc_all = float(np.mean(hits))
        T = max(1, int(np.ceil(_lambda(K) / (0.8 * lam_star))))
        h_th = _hit(max(1, K // T))
        recall_th = h_th / T
        rows.append({'K': K, 'load': K / S,
                     'hit_all_analytic': h_all, 'recall_all_mc': mc_all,
                     'snr_all': h_all / max(1 - h_all, 1e-300),
                     'throttle_T': T, 'effective_K': K // T,
                     'hit_throttled': h_th, 'snr_throttled': h_th / max(1 - h_th, 1e-300),
                     'recall_throttled': recall_th, 'coverage_cap': 1.0 / T,
                     'bound_half_lamstar_S_over_K': min(1.0, 0.5 * lam_star * S / max(K - 1, 1))})
    return {'conclusion': '定容表只能在容量与覆盖之间取舍：节流保住 SNR，但召回上限降为 1/T；'
                          'recall 上界约 0.7968*S/K。不改状态容量、不引入动态权重时，无免费扩容。',
            'law': 'recall_max ≈ 0.5*lambda_star*S/(K-1) = 0.7968*S/(K-1)  (lambda*=1.5936)',
            'rows': rows,
            'note': '这是对 README「固定状态负载超 O(d) 饱和」「1M token 单层精确检索 SNR<1」'
                    '的解析化与可证伪量化：不是找到缓解，而是给出缓解的代价。'}


# ------------------------------------------------------------------ E12
def exp_budget():
    """等预算闸门的参数账 / 状态账；方向性 attention 参考臂（诚实标注非严格等预算）。"""
    rho, th, a, fast = fixed_mixer()
    # SGC 侧解析参数账
    sgc_mixer = M * D                 # a: (M,D)
    sgc_local = 4                    # local_conv 固定 4 抽头（确定性、不学）
    sgc_pb = 4                       # POLE_BANK 固定常数
    sgc_total = sgc_mixer + sgc_local + sgc_pb
    # attention 参考臂：D 维 QKV + out proj，RoPE 无参数
    attn_qkv = 3 * D * D
    attn_out = D * D
    attn_total = attn_qkv + attn_out
    out = {'sgc_mixer_params': sgc_mixer, 'sgc_total_mixer_params': sgc_total,
           'attention_ref_params': attn_total,
           'param_ratio': attn_total / sgc_total,
           'state_bytes_sgc': 2 * M * D * 4,
           'state_bytes_attention_at_4096': 2 * 4096 * D * 4,
           'strict_equal_budget': False,
           'note': '参考臂参数高于 SGC 混合器，仅作方向性对照，不构成 README 式严格等预算闸门。'}

    # 方向性对照：窗口因果 attention（W=32，含相位位置编码），与 mse 融合臂同 token 预算
    W = 32; Lg = 128; n = 512
    rng = np.random.default_rng(21)
    toks = L.make_corpus(Lg * (n + 64), seed=21)
    X = L.onehot(toks[:Lg * n]).reshape(n, Lg, V)
    T = toks[1:Lg * n + 1].reshape(n, Lg)[:, -1]   # 末位预测
    # 因果 mask + 相位位置编码（乘性相位，无参数表）
    phase = np.exp(1j * np.arange(Lg)[:, None] * np.linspace(0, np.pi, D)[None, :] / Lg)
    Xr = np.real(np.asarray(X, dtype=np.complex128) * phase[None, :, :]).astype(F32)
    Q = Xr @ (rng.normal(0, 1 / np.sqrt(D), (D, D)).astype(F32))
    K = Xr @ (rng.normal(0, 1 / np.sqrt(D), (D, D)).astype(F32))
    Vv = Xr @ (rng.normal(0, 1 / np.sqrt(D), (D, D)).astype(F32))
    A = np.zeros((n, Lg, Lg), dtype=F32)
    for i in range(Lg):
        j0 = max(0, i - W + 1)
        s = Q[:, i:i + 1, :] @ np.transpose(K[:, j0:i + 1, :], (0, 2, 1)) / np.sqrt(D)
        s -= s.max(axis=-1, keepdims=True)
        A[:, i, j0:i + 1] = np.exp(s[:, 0, :]) / np.exp(s[:, 0, :]).sum(axis=-1, keepdims=True)
    O = np.einsum('nij,njd->nid', A, Vv)
    feat_attn = O[:, -1, :]
    Wa = L.ridge_fit(feat_attn[:400], L.onehot(T[:400]), 1e-2)
    bpc_attn = float(np.mean(per_token_bits(feat_attn[400:] @ Wa, T[400:])))
    # SGC 臂：同 n/同 Lg/同 token 预算
    F = []
    for i in range(n):
        seg = toks[i * Lg:(i + 1) * Lg]
        f, _ = lm_features(seg, rho, th, a, fast)
        F.append(L.groups(f, 'all'))
    gtr = {k: np.concatenate([F[i][k][-1:] for i in range(400)], 0) for k in GRP}
    gev = {k: np.concatenate([F[i][k][-1:] for i in range(400, n)], 0) for k in GRP}
    Y = L.onehot(T[:400])
    Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
    sc = L.group_scales(gtr, Ws); c = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
    bpc_sgc = float(np.mean(per_token_bits(L.fused_logits(gev, Ws, sc, c), T[400:])))
    out.update({'direction_probe': {'tokens': n * Lg, 'window': W,
                                    'bpc_attention_ref': bpc_attn, 'bpc_sgc_mse': bpc_sgc,
                                    'delta': bpc_sgc - bpc_attn,
                                    'note': '窗口受限的 attention 参考臂，非 FlashAttention，不作为质量结论'}})
    return out


# ------------------------------------------------------------------ E13
def exp_finetune_scan():
    rho, th, a, fast = fixed_mixer()
    toks = L.make_corpus(6144, seed=31); tr, ev = toks[:4096], toks[4096:]
    ftr, tar_tr = lm_features(tr, rho, th, a, fast)
    fev, tar_ev = lm_features(ev, rho, th, a, fast)
    gtr, gev, Y = L.groups(ftr, 'all'), L.groups(fev, 'all'), L.onehot(tar_tr)
    Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
    sc = L.group_scales(gtr, Ws); c = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
    rows = []
    for steps in [0, 100, 300, 900, 2000]:
        for lr in [3e-4, 1e-3]:
            if steps == 0:
                lg = L.fused_logits(gev, Ws, sc, c)
                t0 = time.perf_counter(); dt = 0.0
            else:
                t0 = time.perf_counter()
                lg = L.finetune_fused(gtr, Y, gev, Ws, sc, c, steps=steps, lr=lr)
                dt = time.perf_counter() - t0
            rows.append({'steps': steps, 'lr': lr,
                         'bpc': float(np.mean(per_token_bits(lg, tar_ev))),
                         'seconds': dt,
                         'trainable_params': sum(Ws[k].size for k in Ws),
                         'frozen_mixer': True})
    return rows


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第二阶段：3 seeds 配对 CI / 长度外推 / 容量解析律 / 等预算账 / 微调扫描',
                    'python_time': time.strftime('%F %T')}}
    for tag, fn in [('E9_multiseed', exp_multiseed), ('E10_extrapolation', exp_extrapolation),
                    ('E11_capacity', exp_capacity), ('E11b_tradeoff', exp_capacity_tradeoff),
                    ('E12_budget', exp_budget), ('E13_finetune_scan', exp_finetune_scan)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    with open('results2.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
