#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 端口化：把 gain=12 换成 Loom 形状 port + MNorm 的 numpy 机制对照。

产物前固定判据见 `PORT_PREREG.md`，由 `port_check.py` 原样复算。
复用两个现成 bench 的单一真源：`longctx_sgc_bench`（B）与
`real_corpus_sgc_bench`（RC），不做口径漂移、不改 torch 算子。

    python3 port_probe.py --out PORT_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPTS = ROOT / 'scripts'


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


B = _load('longctx_bench', SCRIPTS / 'longctx_sgc_bench.py')
RC = _load('real_corpus_bench', SCRIPTS / 'real_corpus_sgc_bench.py')

D, TD, CD, S, M = B.D, B.TD, B.CD, B.S, B.M
DR = TD                        # 低秩特征维 = tag 维（tiny 机制对照尺度）
RNG_PORT = 20261231 + 1
BASE = 'sgc-h-long'
PORT = 'sgc-h-long-port'


def gelu(v):
    return 0.5 * v * (1.0 + np.tanh(0.7978845608028654 * (v + 0.044715 * v ** 3)))


def unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class PortedCollisionAwareHashArm(B.CollisionAwareHashArm):
    """端口臂：状态机与 `CollisionAwareHashArm` 逐位同构，只换校验原语。

    `codec.chk` 的 `sigmoid(gain*(sim-bias))`（gain=12 魔法常数）替换为
    Loom MRead/MWrite 形状：GELU 低秩特征 → Norm 方向 ⊙ σ 门幅度 + 静态 port；
    读出前对整张槽值表做**一次** RMSNorm（MNorm）。
    冻结端口投影由全局种子派生、不可训练；`state_bytes` 与父类逐位相同。
    """
    name = PORT

    def __init__(self, *args, seed=RNG_PORT, **kw):
        super().__init__(*args, **kw)
        rng = np.random.default_rng(seed)
        self.W1 = B.ortho(rng, DR, D).T            # (D, DR) 低秩特征
        self.W2 = B.ortho(rng, TD, DR).T           # (DR, TD) 方向
        self.Wg1 = B.ortho(rng, 4, D).T            # (D, 4) 共享低秩门
        self.Wg2 = B.ortho(rng, 4, TD)             # (4, TD)
        self.qbar = unit(rng.standard_normal(TD).astype(np.float32))
        self.frozen_port_scalars = int(self.W1.size + self.W2.size
                                       + self.Wg1.size + self.Wg2.size
                                       + self.qbar.size)
        self.mnorm_calls = 0

    def make_port(self, x):
        """Loom 形状 port：归一化管方向、向量门管幅度、再叠静态 port。"""
        xr = gelu(x @ self.W1)                     # (DR,)
        direction = unit(xr @ self.W2)             # (TD,)
        gv = 1.0 / (1.0 + np.exp(-((x @ self.Wg1) @ self.Wg2)))   # (TD,)
        return (direction * gv + self.qbar * gv).astype(np.float32)

    def chk_from_port(self, slot_tag, port):
        cos = float(port @ slot_tag)
        return float(np.clip(0.5 + 0.5 * cos, 0.0, 1.0))

    def step(self, st, x, codec):
        # MNorm：读出前对整张 M 做一次 RMSNorm（不是每次读都归一）
        st['v'] /= (np.sqrt(float((st['v'] ** 2).mean())) + 1e-9)
        self.mnorm_calls += 1
        j, tag, z = codec.codes(x)
        port = self.make_port(x)
        outs = np.zeros(CD, np.float32)
        hits = []
        for p in range(self.P):
            jj = j[p]
            chk = self.chk_from_port(st['t'][jj], port) * float(st['occ'][jj])
            hits.append(chk)
            outs += chk * st['v'][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        if self.sgc_blend > 0:
            y1, y2 = st['sgc'][0], st['sgc'][1]
            if self.selective:
                g = 1.0 / (1.0 + np.exp(-(codec.Wgate @ x)))
                rho_t = np.clip(codec.rho * (self.sel_lo + (self.sel_hi - self.sel_lo) * g),
                                0.0, 0.9995)
                th = codec.theta * self.theta_scale
                a = (2 * rho_t * np.cos(th))[:, None]
                b = (-(rho_t ** 2))[:, None]
                rb = rho_t
            else:
                th = codec.theta * self.theta_scale
                a = (2 * codec.rho * np.cos(th))[:, None]
                b = (-(codec.rho ** 2))[:, None]
                rb = codec.rho
            if self.per_base_inject:
                u = (1.0 - rb)[:, None] * x[None, :]
            elif self.inject_gate == 'one_minus_rho':
                u = x * (1.0 - np.mean(rb))
            elif self.inject_gate == 'content':
                u = x * (1.0 / (1.0 + np.exp(-(codec.Wgate @ x).mean())))
            else:
                u = x
            yn = a * y1 + b * y2 + (u if u.ndim == 2 else u[None, :])
            st['sgc'] = np.stack([yn, y1])
            r_sgc = (codec.coef * yn).sum(0) / math.sqrt(M)
            if self.dual_proj:
                r = np.concatenate([codec.mix_a @ r, codec.mix_b @ r_sgc])
            else:
                r = r + self.sgc_blend * r_sgc
        for p in range(self.P):
            jj = int(st['pj'][p])
            # 按上一步 port 判定（与父 `st["pt"]` 同构，幅度已含在 port 内）
            if not st['occ'][jj]:
                st['v'][jj] = z
                st['t'][jj] = st['pt']
                st['occ'][jj] = True
                st['freq'][jj] = 1.0
            elif self.chk_from_port(st['t'][jj], st['pt']) > 0.5:
                st['freq'][jj] += 1.0
            elif st['freq'][jj] >= self.theta:
                st['v'][jj] = z
                st['t'][jj] = st['pt']
                st['freq'][jj] = 1.0
            else:
                st['freq'][jj] += 1.0
        st['pj'], st['pt'] = j[:self.P], port
        if self.pole_bank_gain > 0:
            rho = np.array(B.POLE_BANK, np.float32)[:, None]
            st['pb'] = rho * st['pb'] + (1.0 - rho) * x[None, :]
            w = (np.arange(len(B.POLE_BANK), dtype=np.float32) + 1.0) ** -0.5
            w /= (w.sum() + 1e-9)
            r = r + self.pole_bank_gain * (w[:, None] * st['pb']).sum(0)
        if self.local_kernel:
            w = np.array([self.local_decay ** k for k in range(self.local_kernel)],
                         np.float32)
            w /= (w.sum() + 1e-9)
            r_local = (w[:, None] * st['lbuf']).sum(0)
            st['lbuf'] = np.roll(st['lbuf'], 1, axis=0)
            st['lbuf'][0] = x
            r = r + self.local_gain * r_local
        return r, st


# ---- 与两个现成 bench 完全同构的臂构造 ----
def base_longctx():
    return B.CollisionAwareHashArm(gain=12.0, theta=2.0)


def port_longctx():
    return PortedCollisionAwareHashArm(theta=2.0)


def base_corpus():
    return B.CollisionAwareHashArm(gain=12.0, theta=2.0, sgc_blend=0.1,
                                   local_kernel=4, local_decay=0.5,
                                   local_gain=4.0, pole_bank_gain=0.0)


def port_corpus():
    return PortedCollisionAwareHashArm(theta=2.0, sgc_blend=0.1,
                                       local_kernel=4, local_decay=0.5,
                                       local_gain=4.0, pole_bank_gain=0.0)


def corpus_features(arm, codec, win):
    """复刻 RC.features 的非 rope-attn 分支，仅替换 arm。"""
    st = arm.init()
    rs = []
    for t in win:
        r, st = arm.step(st, codec.E[t], codec)
        rs.append(r)
    return np.stack(rs)


def corpus_cell(codec, arm, corpus, L, n_train, n_eval, seed,
                lam=1e-2, other=None):
    """复刻 RC.run_cell（含逐窗特征范数，供 H4）。"""
    tr, ev = corpus.windows(L, n_train, n_eval, seed)
    t0 = time.perf_counter()
    Ftr = [corpus_features(arm, codec, w) for w in tr]
    W = RC.fit_readout(Ftr, tr, corpus.V, lam)
    ce_tr = [RC.eval_window(F, w, W) for F, w in zip(Ftr, tr)]
    ce_ev, norms = [], []
    for w in ev:
        F = corpus_features(arm, codec, w)
        ce_ev.append(RC.eval_window(F, w, W))
        norms.append(float(np.linalg.norm(F, axis=1).mean()))
    dt = (time.perf_counter() - t0) / (len(tr) * L + len(ev) * L)
    return dict(bpc=round(float(np.mean(ce_ev)), 4),
                per_window=[round(float(x), 5) for x in ce_ev],
                us_per_token=round(dt * 1e6, 2),
                state_bytes=arm.state_bytes(),
                readout_norm_mean=round(float(np.mean(norms)), 6),
                readout_norm_std=round(float(np.std(norms)), 6),
                readout_norms=[round(x, 6) for x in norms])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'PORT_RESULTS.json'))
    a = ap.parse_args()

    # ---- ① longctx 召回台（产物前写定档位）----
    Ls, pairs_list, seeds = [256, 1024, 4096], [4, 16], 3
    recall = []
    for L in Ls:
        for pairs in pairs_list:
            row = dict(L=L, pairs=pairs, arms={})
            for sd in range(seeds):
                codec = B.Codec(1000 + sd)
                for nm, arm in ((BASE, base_longctx()), (PORT, port_longctx())):
                    r = B.evaluate(codec, arm, sd + 1, L, pairs,
                                   n_eval=12, quick=True)
                    row['arms'].setdefault(nm, []).append(r)
            for nm in row['arms']:
                v = row['arms'][nm]
                row['arms'][nm] = dict(
                    em=round(float(np.mean([x['em'] for x in v])), 4),
                    em_seeds=[x['em'] for x in v],
                    us_per_token=round(float(np.mean(
                        [x['us_per_token'] for x in v])), 2),
                    state_bytes=v[0]['state_bytes'])
            recall.append(row)
            print('recall', L, pairs,
                  ' '.join(f'{k}={v["em"]:.3f}' for k, v in row['arms'].items()),
                  flush=True)

    # ---- ② real_corpus 真实语料台（产物前写定档位）----
    corpus = RC.Corpus(str(ROOT / 'corpus.txt'), V=96)
    cLs, n_train, n_eval = [128, 512], 12, 8
    quality = []
    for L in cLs:
        row = dict(L=L, arms={})
        for sd in range(seeds):
            codec = B.Codec(3000 + sd)
            codec.E = B.unitvec(np.random.default_rng(9000 + sd), corpus.V, B.D)
            for nm, arm in ((BASE, base_corpus()), (PORT, port_corpus())):
                c = corpus_cell(codec, arm, corpus, L, n_train, n_eval, sd)
                row['arms'].setdefault(nm, []).append(c)
        for nm in row['arms']:
            v = row['arms'][nm]
            pw = [x for c in v for x in c['per_window']]
            ns = [x for c in v for x in c['readout_norms']]
            row['arms'][nm] = dict(
                bpc=round(float(np.mean([c['bpc'] for c in v])), 4),
                bpc_seeds=[c['bpc'] for c in v],
                us_per_token=round(float(np.mean(
                    [c['us_per_token'] for c in v])), 2),
                state_bytes=v[0]['state_bytes'],
                readout_norm_cv=round(float(np.std(ns) / max(np.mean(ns), 1e-9)), 6),
                readout_norm_max_over_mean=round(float(max(ns) / max(np.mean(ns), 1e-9)), 6),
                readout_norm_mean=round(float(np.mean(ns)), 6),
                per_window=pw)
        quality.append(row)
        print('quality', L,
              ' '.join(f'{k}={v["bpc"]:.4f} cv={v["readout_norm_cv"]:.4f}'
                       for k, v in row['arms'].items()), flush=True)

    p = port_corpus()
    out = dict(
        generated_by='experiments/depth_bus_open_sgc/port_probe.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='PORT_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'PORT_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(D=D, TD=TD, CD=CD, S=S, M=M, DR=DR, rng_port=RNG_PORT,
                  longctx_Ls=Ls, longctx_pairs=pairs_list,
                  corpus_Ls=cLs, n_train=n_train, n_eval=n_eval,
                  seeds=seeds, corpus='corpus.txt', corpus_V=corpus.V,
                  frozen_port_scalars=p.frozen_port_scalars,
                  codec_probe_scalars=int(B.Codec(1).probe.size),
                  port_state_bytes=p.state_bytes(),
                  base_state_bytes=base_corpus().state_bytes(),
                  note='冻结混合器 + 闭式 ridge 机制对照；无 torch，torch 算子未改'),
        recall=recall, quality=quality,
        boundaries=['无 torch：不改 sgc_h_long.py 算子、不实例化 GateCache、'
                    'torch 测试 NOT_EXECUTED',
                    '冻结混合器 + 闭式 ridge，非端到端梯度真训',
                    '2 vCPU 无 GPU；us_per_token 台内相对成本，绝对 wall-clock 不外推',
                    '与既有各台并列登记、不冲抵；§9 不撤销；G1–G7 结论不变',
                    'Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，本台不宣称算力倍率'])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
