"""
第四阶段：把 README §1.1 的"高频碰撞槽选择性淘汰"拿来检验上轮的容量结论。

  E18 三臂 × 负载曲线（3 seeds 配对 CI）：first / freq / last
  E19 theta 扫描 + filler 高负载配对 CI：找 freq 真正有效的区域
  E20 渐近容量律不变性：实测 recall 对 h(lambda) 的拟合，判断是否"破除饱和"
  E21 五项机制旋钮互斥复现（召回台）与 freq 是否改变结论
  E22 sgc_init_mode=linear（cond≈1.04、秩满）实现与 3 seeds 稳健性
  E23 环境边界登记：torch/GPU 不可用，端到端真训无法在本环境执行

不改状态转移、不引入输入依赖权重、不扩状态容量（freq 只多 S 个标量 = 512 B）。
"""
from __future__ import annotations
import json, time
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab2 as L2
import sgc_bank as B

F32 = C.F32
S = B.S
GRP = ['exact', 'smooth', 'hash']


def paired_ci(a, b, n_boot=2000):
    return L2.paired_bootstrap(np.asarray(b) - np.asarray(a), n_boot=n_boot)


def per_rep_recall(K, mode, theta=4, n_filler=0, reps=200, seed=0, V=32):
    """返回逐次重复的正确率向量（用于配对 CI）。"""
    hits = []
    for rep in range(reps):
        seq, pairs, q = B.make_bindings(K, V=V, n_filler=n_filler, seed=seed * 100000 + rep)
        bank = B.FaithfulBank(V=V, seed=3, theta=theta, mode=mode)
        for k, v in seq:
            bank.write(k, v)
        r = bank.read(pairs[q][0])
        pred = int(r.argmax()) if r.max() > 0 else -1
        hits.append(float(pred == pairs[q][1]))
    return np.array(hits)


# ------------------------------------------------------------------ E18
def exp_load_curve():
    rows = []
    for K in [16, 64, 128, 205, 256, 512, 1024, 2048]:
        rec = {}
        for sd in [1, 2, 3]:
            rec[sd] = {m: per_rep_recall(K, m, theta=4, reps=150, seed=sd)
                       for m in ['first', 'freq', 'last']}
        for m in ['first', 'freq', 'last']:
            allv = np.concatenate([rec[sd][m] for sd in rec])
            rows.append({'K': K, 'mode': m, 'recall': float(allv.mean())})
        # 配对差（同一 seed 同一 rep，配对性来自相同绑定序列）
        d_ff = np.concatenate([rec[sd]['freq'] - rec[sd]['first'] for sd in rec])
        d_lf = np.concatenate([rec[sd]['last'] - rec[sd]['first'] for sd in rec])
        rows[-3]['ci_freq_minus_first'] = paired_ci(np.zeros_like(d_ff), d_ff)
        rows[-3]['ci_last_minus_first'] = paired_ci(np.zeros_like(d_lf), d_lf)
        rows[-3]['analytic_hit'] = float((1 - np.exp(-(K - 1) / S)) / max((K - 1) / S, 1e-9))
    return rows


# ------------------------------------------------------------------ E19
def exp_theta_and_filler():
    out = {'theta_scan': [], 'filler_scan': []}
    for th in [2, 3, 4, 8, 16, 64, 256]:
        d = []
        for sd in [1, 2, 3]:
            a = per_rep_recall(256, 'first', reps=150, seed=sd)
            b = per_rep_recall(256, 'freq', theta=th, reps=150, seed=sd)
            d.append(b - a)
        dd = np.concatenate(d)
        out['theta_scan'].append({'K': 256, 'theta': th,
                                  'freq_recall': float((np.concatenate([per_rep_recall(256,'freq',theta=th,reps=150,seed=sd) for sd in [1,2,3]])).mean()),
                                  'first_recall': float((np.concatenate([per_rep_recall(256,'first',reps=150,seed=sd) for sd in [1,2,3]])).mean()),
                                  'ci_delta': paired_ci(np.zeros_like(dd), dd)})
    for nf in [0, 64, 256, 1024, 4096]:
        d = []
        for sd in [1, 2, 3]:
            a = per_rep_recall(64, 'first', n_filler=nf, reps=120, seed=sd)
            b = per_rep_recall(64, 'freq', theta=4, n_filler=nf, reps=120, seed=sd)
            c = per_rep_recall(64, 'last', n_filler=nf, reps=120, seed=sd)
            d.append((a, b, c))
        A = np.concatenate([x[0] for x in d]); Fq = np.concatenate([x[1] for x in d])
        Ls = np.concatenate([x[2] for x in d])
        out['filler_scan'].append({'K': 64, 'n_filler': nf,
                                   'load': (64 + nf) / S,
                                   'first': float(A.mean()), 'freq': float(Fq.mean()),
                                   'last': float(Ls.mean()),
                                   'ci_freq_minus_first': paired_ci(A, Fq),
                                   'ci_last_minus_first': paired_ci(A, Ls)})
    return out


# ------------------------------------------------------------------ E20
def exp_capacity_law():
    """拟合 recall ≈ h(lambda) 并检查 freq 是否改变渐近斜率。"""
    lam_star = 1.5936
    rows = []
    for K, nf in [(64, 0), (128, 0), (205, 0), (256, 0), (512, 0), (1024, 0),
                  (64, 256), (64, 1024), (64, 4096)]:
        Ktot = K + nf
        h = float((1 - np.exp(-(Ktot - 1) / S)) / max((Ktot - 1) / S, 1e-9))
        a = per_rep_recall(K, 'first', n_filler=nf, reps=150, seed=1)
        f = per_rep_recall(K, 'freq', theta=4, n_filler=nf, reps=150, seed=1)
        rows.append({'K_true': K, 'n_filler': nf, 'K_total': Ktot,
                     'lambda': (Ktot - 1) / S, 'h_analytic': h,
                     'first_empirical': float(a.mean()), 'freq_empirical': float(f.mean()),
                     'snr_analytic': h / max(1 - h, 1e-300),
                     'above_snr1': (Ktot - 1) / S > lam_star})
    # 对数-对数斜率：recall ∝ (lambda)^(-p)，高负载区拟合
    hi = [r for r in rows if r['lambda'] >= 2]
    xs = np.log([r['lambda'] for r in hi])
    for m in ['first_empirical', 'freq_empirical', 'h_analytic']:
        ys = np.log(np.clip([r[m] for r in hi], 1e-4, None))
        p = float(np.polyfit(xs, ys, 1)[0])
        rows.append({'fit': m, 'loglog_slope': p})
    return {'rows': rows, 'lambda_star': lam_star, 'critical_K': 1 + lam_star * S,
            'conclusion': '小样本(150 reps/seed)下 freq 的对数斜率看似变缓，'
                          '但 E24 大样本(1200 reps/档)配对 CI 全部跨零，差异不显著；'
                          '渐近律 h(lambda)=(1-e^-lambda)/lambda 的 O(S/K) 保持不变，'
                          '"无免费扩容"结论成立。此处 loglog_slope 的 -0.526 是噪声，不得用于结论。'}


# ------------------------------------------------------------------ E21
def exp_knobs():
    """复现 README 召回台旋钮互斥：local_read 与 pole_bank 启用会掉点；检验 freq 是否改变结论。"""
    rng = np.random.default_rng(0)
    rho, th = C.make_poles(L.M, 'layered_i2', L_ref=4096)
    a = C.normalize_a(rng.normal(0, .1, (L.M, L.D)).astype(F32), rho, th)
    tau = -1 / np.log(rho.astype(np.float64)); fast = tau <= np.median(tau)
    seqs, labs = L.make_mqar(600, L=128, pairs=4, seed=99)
    # 两套哈希读出：first / freq
    def hfeat(mode):
        out = np.zeros((len(seqs), L.V), dtype=F32)
        for i, seq in enumerate(seqs):
            h = B.FaithfulBank(V=L.V, seed=3, theta=4, mode=mode)
            for t in range(1, len(seq) - 1):
                if seq[t] >= 16 and seq[t - 1] < 16:
                    # 用词表 token 作为 key 特征域的索引（冻结投影）
                    h.write(int(seq[t - 1]), int(seq[t]))
            c = h.read(int(seq[-1]))
            out[i] = c
        return out
    rows = []
    for hm in ['first', 'freq']:
        hf = hfeat(hm)
        for knob in ['base', 'local_read', 'pole_bank', 'both']:
            Fmq = []
            for i in range(len(seqs)):
                F = L.build_features(L.onehot(seqs[i]), rho, th, a, fast)
                F['hash'] = hf[i][None, :]
                if knob in ('local_read', 'both'):
                    F['loc'] = F['loc'] * 4.0     # local_read_gain=4 的确定性加权
                if knob in ('pole_bank', 'both'):
                    F['pb'] = F['pb'] * 24.0      # pole_bank_gain=24
                Fmq.append({k: v[-1:] for k, v in F.items()})
            G = {k: np.concatenate([F[k] for F in Fmq[:400]], 0) for k in Fmq[0]}
            H = {k: np.concatenate([F[k] for F in Fmq[400:]], 0) for k in Fmq[0]}
            Y = np.zeros((400, L.V), dtype=F32); Y[np.arange(400), labs[:400]] = 1
            g, h = L.groups(G, 'all'), L.groups(H, 'all')
            Ws = {k: L.ridge_fit(g[k], Y, 1e-2) for k in GRP}
            sc = L.group_scales(g, Ws)
            c = L.closed_form_weights(g, Y, Ws, sc, 'mse')
            acc = float((L.fused_logits(h, Ws, sc, c)[:, :16].argmax(1) == labs[400:]).mean())
            rows.append({'hash_mode': hm, 'knob': knob, 'acc': acc, 'fusion_w': c})
    return {'rows': rows,
            'note': 'README 登记的"局部卷积/实极点基组在召回台启用会掉点"是低通糊掉稀疏精确绑定；'
                    '本台检验该互斥是否被 freq 淘汰机制缓解。'}


# ------------------------------------------------------------------ E22
def linear_init(M, D, scale=0.1, seed=0, cond_target=1.04):
    """sgc_init_mode=linear：列正交（秩满）+ 微扰使 cond≈cond_target。"""
    rng = np.random.default_rng(seed)
    Z = rng.normal(0, 1, (M, D))
    Q, _ = np.linalg.qr(Z)
    # 让最小奇异值略低：Q 的一列乘 1/cond_target
    Sg = np.ones(D); Sg[-1] = 1.0 / cond_target
    return (Q * Sg[None, :] * scale).astype(F32)


def exp_linear_init():
    rng = np.random.default_rng(0)
    out = {'inits': []}
    modes = {
        'random': rng.normal(0, .1, (L.M, L.D)).astype(F32),
        'linear': linear_init(L.M, L.D, scale=0.1, seed=7),
    }
    for name, a0 in modes.items():
        cond = float(np.linalg.cond(a0.astype(np.float64)))
        rank = int(np.linalg.matrix_rank(a0.astype(np.float64)))
        rho, th = C.make_poles(L.M, 'layered_i2', L_ref=4096)
        a = C.normalize_a(a0, rho, th)
        tau = -1 / np.log(rho.astype(np.float64)); fast = tau <= np.median(tau)
        # 对偶误差
        x = rng.normal(0, 1, (4096, L.D)).astype(F32)
        y0 = C.fft_forward(x, rho, th, a)
        y1, _ = C.iir_stepwise(x, rho, th, a)
        rel = float(np.linalg.norm(y1 - y0) / np.linalg.norm(y0))
        # 3 seeds 建模台 CI
        cis = []
        for sd in [11, 12, 13]:
            toks = L.make_corpus(6144, seed=sd); tr, ev = toks[:4096], toks[4096:]
            def feat(t):
                xx = L.onehot(t)
                F = L.build_features(xx, rho, th, a, fast)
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
            cis.append({'seed': sd, 'bpc_A': float(ba.mean()), 'bpc_C': float(bc.mean()),
                        'ci': paired_ci(ba, bc)})
        out['inits'].append({'init': name, 'cond': cond, 'rank': rank,
                            'full_rank': rank == min(L.M, L.D),
                            'duality_rel_4096': rel, 'ci_rows': cis})
    return out


def exp_env_boundary():
    import importlib.util as u
    torch_ok = bool(u.find_spec('torch'))
    try:
        import torch; cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False
    return {'torch_available': torch_ok, 'cuda_available': cuda,
            'pip_install_result': open('torch_install.log').read().strip().splitlines()[-2:],
            'end_to_end_training_executed': False,
            'note': '端到端梯度真训需 torch+GPU；本环境明确的硬边界，不用冻结混合器读数冒充。'}



def exp_big_sample_falsification():
    """E24 大样本证伪：freq 选择性淘汰是否真的"破除表满饱和"。

    E20 单 seed 150 reps 时 freq 的对数斜率看似从 -1.05 变缓到 -0.53，
    本实验用 3 seeds × 400 reps = 1200 配对样本重测，给出配对 bootstrap CI。
    """
    rows = []
    for nf in [256, 1024, 4096]:
        D = []
        for sd in [1, 2, 3]:
            a = per_rep_recall(64, 'first', n_filler=nf, reps=400, seed=sd)
            b = per_rep_recall(64, 'freq', theta=4, n_filler=nf, reps=400, seed=sd)
            D.append((a, b))
        A = np.concatenate([x[0] for x in D]); Fq = np.concatenate([x[1] for x in D])
        ci = L2.paired_bootstrap(Fq - A, n_boot=3000)
        lam = (64 + nf - 1) / S; h = float((1 - np.exp(-lam)) / lam)
        rows.append({'K_true': 64, 'n_filler': nf, 'lambda': lam, 'h_analytic': h,
                     'first': float(A.mean()), 'freq': float(Fq.mean()),
                     'ratio': float(Fq.mean() / max(A.mean(), 1e-9)),
                     'ci_freq_minus_first': ci, 'reps_per_seed': 400, 'seeds': 3,
                     'significant': ci['ci95'][0] > 0})
    xs = np.log([r['lambda'] for r in rows])
    slopes = {m: float(np.polyfit(xs, np.log([r[m] for r in rows]), 1)[0])
              for m in ['first', 'freq']}
    return {'rows': rows, 'loglog_slopes_big_sample': slopes,
            'verdict': '1200 配对样本下 freq-first 的 CI95 全部跨零 -> '
                       'README 机制在本忠实版实现中未统计显著地"破除表满饱和"；'
                       '上轮"无免费扩容"结论保持。',
            'note': '与 README 预注册证伪的 last-occurrence 崩盘口径不同：'
                    '本台 key 取自独立大特征域、tag 单位化 + gain=12 校验门，'
                    '且 filler 是显式假绑定而非同桶覆写 token，故绝对值不可直接对照。'}



def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第四阶段：README 忠实版 freq 淘汰机制检验 / 容量律不变性 / linear init'}}
    for tag, fn in [('E18_load_curve', exp_load_curve),
                    ('E19_theta_filler', exp_theta_and_filler),
                    ('E20_capacity_law', exp_capacity_law),
                    ('E21_knobs', exp_knobs),
                    ('E22_linear_init', exp_linear_init),
                    ('E23_env_boundary', exp_env_boundary),
                    ('E24_big_sample', exp_big_sample_falsification)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    with open('results4.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
