#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯度预算合同四臂对照台（纯 numpy；依据 simplcore.md 新做）。

把纯度从算子禁令改成预算合同：A=P0 纯 SGC，B/C=P1（放弃时不变核纯度，
允许无 softmax 的线性成对打分 delta 层），D=P3（1/k 层 softmax attention）。
四臂同 Codec、同 4 层预算、同 ridge 读出预算、同任务/语料/seed；
测质量 bpc、联想召回 EM、台内 us/token、状态字节、纯度守卫五条闸门。

判据产物前固定在 PREREG.md，由 check.py 原样复算，不按结果改判据。

    python3 purity_budget_bench.py --out RESULTS.json [--quick]
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# 单一真源：复用仓内冻结 Codec / 联想召回任务 / 正交投影，避免口径漂移
_spec = importlib.util.spec_from_file_location(
    'longctx', str(ROOT / 'scripts' / 'longctx_sgc_bench.py'))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

D, V, M = B.D, B.V, B.M           # 32 / 64 / 8
NL = 4                            # 层数 k=4：3 层 SGC + 1 层可寻址
H, DK = 2, 16                     # delta 头数 / 每头矩阵维
RNG_SEED = 20261231
CORPUS = ROOT / 'corpus.txt'


def unit(v):
    """RMSNorm 式标准稳定件：各层读出恒为单位向量，数值不发散。"""
    return v / (np.linalg.norm(v) + 1e-9)


def _frozen(seed=RNG_SEED):
    """冻结投影：所有臂共享同一套派生种子，不参与梯度、不进状态账。"""
    rng = np.random.default_rng(seed)
    # k 与 q 同一投影 ⇒ 线性成对打分 k·q（无 softmax、无归一化权重）
    Wk = np.stack([B.ortho(rng, DK, D) for _ in range(H)])
    return dict(Wk=Wk, Wq=Wk,
                Wv=np.stack([B.ortho(rng, DK, D) for _ in range(H)]),
                wb=np.stack([rng.standard_normal(D) / math.sqrt(D)
                             for _ in range(H)]),
                Wo=B.ortho(rng, D, H * DK))


FROZEN = _frozen()


# --------------------------------------------------------------------------
# 层：逐 token 流式，(st, x=codec.E[t], codec) -> (读出 ∈ R^D, new_st)
# 可寻址层用「前驱 token 的 k」作键、「当前 token 的 v」作值，
# 与 make_task 的 (key, value) 相邻绑定同构；查询 q 与 k 同投影。
# --------------------------------------------------------------------------
class SGCLayer:
    """P0：阻尼振荡基二阶 IIR，常数 (ρ,θ) ⇒ 严格 LTI，状态 (2,M,D)。"""
    tier = 'P0'
    addressable = False

    def init(self):
        return np.zeros((2, M, D), np.float32)

    def step(self, st, x, codec):
        y1, y2 = st[0], st[1]
        a = (2 * codec.rho * np.cos(codec.theta))[:, None]
        b = (-(codec.rho ** 2))[:, None]
        yn = a * y1 + b * y2 + x[None, :]
        r = (codec.coef * yn).sum(0) / math.sqrt(M)
        return unit(r), np.stack([yn, y1])

    def state_bytes(self):
        return 2 * M * D * 4


class HashAddressLayer:
    """P1 可寻址层：定容哈希槽 + 严格校验门 + delta 纠错写入（文档 P1 允许项）。

    状态 NS 槽 (值码 CD, 校验 tag TD)、occ/freq、前驱码寄存器；与 L 无关。
    writing（绑定感知）：键取「前驱 token 的 LSH 码」，值取「当前 token 的 z」，
      与 make_task 的 (key,value) 相邻绑定同构；同 key 复现按 delta 纠错
      V += β(z − V)，不同 key 高频碰撞才替换 ⇒ 表永远可写。
    readout：chk = sigmoid(gain·(dot(tag_slot, tag_query)/√TD − bias))·occ，
      命中槽值累加（线性成对打分 + 严格校验门），**无 softmax、无 (L×L) 打分矩阵、
      无跨槽归一化权重、无 RoPE / 位置表、无随 L 增长的 KV**。
    spectral=False：常数遗忘 α；True：α 按谱 (ρ,θ) 派生出快/慢两档逐槽衰减
      ——文档「谱衰减 delta」新赌注把 (ρ,θ) 字典降级为记忆的遗忘算子。
    """
    tier = 'P1'
    addressable = True
    NS, P = 128, 2

    def __init__(self, spectral=False):
        self.spectral = bool(spectral)
        self.gain, self.theta, self.beta = 12.0, 2.0, 0.5

    def alphas(self, codec):
        spec = np.array([1.0 - (1.0 - codec.rho[2]) * 0.02,
                         1.0 - (1.0 - codec.rho[-1]) * 0.02], np.float32)
        if not self.spectral:
            return np.full(self.NS, float(spec.mean()), np.float32)
        return spec[np.arange(self.NS) % 2].astype(np.float32)

    def init(self):
        return {'V': np.zeros((self.NS, B.CD), np.float32),
                'T': np.zeros((self.NS, B.TD), np.float32),
                'occ': np.zeros(self.NS, bool),
                'freq': np.zeros(self.NS, np.float32),
                'pj': np.zeros(self.P, np.int64),
                'pt': np.zeros(B.TD, np.float32)}

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        outs, hits = np.zeros(B.CD, np.float32), []
        for p in range(self.P):
            jj = int(j[p]) % self.NS
            chk = codec.chk(st['T'][jj], tag, self.gain) * float(st['occ'][jj])
            hits.append(chk)
            outs += chk * st['V'][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        # 谱遗忘：只作用于槽值，不改槽号/校验门（多时间尺度衰减，无输入依赖状态转移）
        st['V'] *= self.alphas(codec)[:, None]
        # 绑定感知写入：键 = 前驱 token 码，值 = 当前 token 的压缩码 z
        for p in range(self.P):
            jj = int(st['pj'][p]) % self.NS
            if not st['occ'][jj]:
                st['V'][jj] = z
                st['T'][jj] = st['pt']
                st['occ'][jj] = True
                st['freq'][jj] = 1.0
            elif codec.chk(st['T'][jj], st['pt'], self.gain) > 0.5:
                st['freq'][jj] += 1.0
                st['V'][jj] += self.beta * (z - st['V'][jj])   # delta 纠错写入
            elif st['freq'][jj] >= self.theta:
                st['V'][jj] = z
                st['T'][jj] = st['pt']
                st['freq'][jj] = 1.0
            else:
                st['freq'][jj] += 1.0
        st['pj'], st['pt'] = j[:self.P], tag
        # 门控路由（硬路由，非凸组合）：命中才写回内容读出，未命中不注入任何兜底项
        return (unit(r) if den > 1.0 else np.zeros(D, np.float32)), st

    def state_bytes(self):
        return (self.NS * (B.CD + B.TD) + 2 * self.NS + B.TD + self.P * 8) * 4


class SoftmaxLayer:
    """P3：1/k 层 softmax attention，KV cache 随 L 增长（破 O(1) 状态）。"""
    tier = 'P3'
    addressable = True

    def __init__(self):
        self.Wk, self.Wv = FROZEN['Wk'][0], FROZEN['Wv'][0]
        self.Wo = FROZEN['Wo']
        self.cur_L = 0

    def init(self):
        return {'K': np.zeros((0, DK), np.float32),
                'V': np.zeros((0, DK), np.float32),
                'prev_k': np.zeros(DK, np.float32)}

    def step(self, st, x, codec):
        k = unit(self.Wk @ x)
        v = self.Wv @ x
        K = np.vstack([st['K'], st['prev_k'][None, :]])
        Vc = np.vstack([st['V'], v[None, :]])
        logits = (K @ k) * math.sqrt(DK)
        w = np.exp(logits - logits.max())
        w /= w.sum()
        o = w @ Vc
        self.cur_L = len(K)
        st['prev_k'] = k
        return unit(self.Wo[:, :DK] @ o), {'K': K, 'V': Vc, 'prev_k': k}

    def state_bytes(self):
        return 2 * self.cur_L * DK * 4 + DK * 4


class StackArm:
    """k 层预算：主干 = 所有 SGC 层读出的平均；可寻址层读出按门控注入相加。

    文档 §35 的 gated_only / §34 硬路由精神：命中才用可寻址层读出
    （不凸组合、不注入兜底项），未命中退回谱态主干；状态账上 1/k 层付槽表的钱。
    """
    def __init__(self, name, layers):
        self.name, self.layers = name, layers

    def init(self):
        return [l.init() for l in self.layers]

    def step(self, st, x, codec):
        rs, inj = [], None
        for i, l in enumerate(self.layers):
            r, st[i] = l.step(st[i], x, codec)
            if l.addressable:
                inj = r
            else:
                rs.append(r)
        main = unit(sum(rs) / max(1, len(rs)))
        if inj is not None and np.linalg.norm(inj) > 0:
            return inj, st          # 命中：可寻址层读出主导（文档 §35 gated_only 精神）
        return main, st

    def state_bytes(self):
        return sum(l.state_bytes() for l in self.layers)

    def purity(self):
        return dict(tier=max((l.tier for l in self.layers),
                             key=lambda t: {'P0': 0, 'P1': 1, 'P3': 3}[t]),
                    paired_score_layers=sum(1 for l in self.layers if l.addressable),
                    layers=len(self.layers),
                    softmax_layers=sum(1 for l in self.layers
                                       if isinstance(l, SoftmaxLayer)),
                    state_bytes=self.state_bytes())


def arms():
    def mk(name, last, n_sgc=NL):
        return StackArm(name, [SGCLayer() for _ in range(n_sgc)] +
                        ([] if last is None else [last]))
    # A 用满 4 层 SGC；B/C/D 用 3 层 SGC + 1 层可寻址（状态预算均为 8192 B）
    return [mk('p0-sgc', None, NL),
            mk('p1-delta', HashAddressLayer(False), NL - 1),
            mk('p1-spectral-delta', HashAddressLayer(True), NL - 1),
            mk('p3-softmax', SoftmaxLayer(), NL - 1)]


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------
def boot_ci(d, n=2000, seed=20261231):
    rng = np.random.default_rng(seed)
    a = np.asarray(d, np.float64)
    if len(a) == 0:
        return 0.0, 0.0
    m = a[rng.integers(0, len(a), size=(n, len(a)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# --------------------------------------------------------------------------
# 闸门 2/3/4：联想召回 EM、台内 us/token、状态字节
# --------------------------------------------------------------------------
def recall_cell(arms_, seed, L, pairs, n_train, n_eval):
    rng = np.random.default_rng(seed * 7919 + L * 31 + pairs)
    codec = B.Codec(1000 + seed)
    tasks = [B.make_task(rng, L, pairs) for _ in range(n_train + n_eval)]
    out = {}
    for arm in arms_:
        X, Y = [], []
        t0, steps = time.perf_counter(), 0
        for seq, q, target in tasks[:n_train]:
            st = arm.init()
            for t in seq:
                r, st = arm.step(st, codec.E[t], codec)
            r, st = arm.step(st, codec.E[q], codec)
            steps += len(seq) + 1
            X.append(r)
            Y.append(codec.E[target])
        X, Y = np.stack(X), np.stack(Y)
        W = np.linalg.solve(X.T @ X + 1e-2 * np.eye(D, dtype=np.float32), X.T @ Y)
        oks = []
        for seq, q, target in tasks[n_train:]:
            st = arm.init()
            for t in seq:
                r, st = arm.step(st, codec.E[t], codec)
            r, st = arm.step(st, codec.E[q], codec)
            steps += len(seq) + 1
            oks.append(int(int(np.argmax(codec.E @ (W.T @ r))) == target))
        dt = (time.perf_counter() - t0) / max(steps, 1)
        out[arm.name] = dict(em=float(np.mean(oks)), per_item=oks,
                             us_per_token=round(dt * 1e6, 2),
                             state_bytes=arm.state_bytes())
    return out


# --------------------------------------------------------------------------
# 闸门 1：真实语料 char 级 held-out bpc（多类 ridge 闭式读出）
# --------------------------------------------------------------------------
def corpus_ids():
    # 冻结 char 级词表：字节值落入 V=64 的 token 桶，与 codec.E 同宽
    return np.frombuffer(CORPUS.read_bytes(), dtype=np.uint8).astype(np.int64) % V


def quality_cell(arms_, ids, seed, L, n_train, n_eval):
    rng = np.random.default_rng(seed * 104729 + L)
    pool = ids[rng.integers(0, len(ids) - L - 2,
                            size=(n_train + n_eval) * (L + 1))]
    wins = [pool[i * (L + 1):(i + 1) * (L + 1)]
            for i in range(n_train + n_eval)]
    codec = B.Codec(3000 + seed)
    out = {}
    for arm in arms_:
        t0, X, Y = time.perf_counter(), [], []
        for w in wins[:n_train]:
            st = arm.init()
            for j in range(L):
                r, st = arm.step(st, codec.E[w[j]], codec)
                X.append(r)
                y = np.zeros(V, np.float32)
                y[w[j + 1]] = 1.0
                Y.append(y)
        X, Y = np.stack(X), np.stack(Y)
        W = np.linalg.solve(X.T @ X + 1e-2 * np.eye(D, dtype=np.float32), X.T @ Y)
        per, steps = [], 0
        for w in wins[n_train:]:
            st, ce = arm.init(), []
            for j in range(L):
                r, st = arm.step(st, codec.E[w[j]], codec)
                logits = W.T @ r
                logits -= logits.max()
                p = np.exp(logits)
                p /= p.sum()
                ce.append(-math.log2(max(float(p[w[j + 1]]), 1e-12)))
                steps += 1
            per.append(float(np.mean(ce)))
        dt = (time.perf_counter() - t0) / max(steps, 1)
        out[arm.name] = dict(bpc=round(float(np.mean(per)), 4), per_window=per,
                             us_per_token=round(dt * 1e6, 2),
                             state_bytes=arm.state_bytes())
    return out


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'RESULTS.json'))
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    A = arms()
    Ls = [256, 1024] if a.quick else [256, 1024, 2048]
    pairs_list = [4, 16] if a.quick else [4, 8, 16]
    seeds = 3
    n_train, n_eval = (24, 12) if a.quick else (36, 24)
    qLs = [128, 256] if a.quick else [128, 256, 512]
    qn_train, qn_eval = (8, 6) if a.quick else (16, 12)
    ids = corpus_ids()
    corpus_sha = hashlib.sha256(CORPUS.read_bytes()).hexdigest()[:16]

    recall, quality = [], []
    for L in Ls:
        for pairs in pairs_list:
            cells = [recall_cell(A, sd + 1, L, pairs, n_train, n_eval)
                     for sd in range(seeds)]
            row = {'L': L, 'pairs': pairs, 'seeds': seeds,
                   'n_train': n_train, 'n_eval': n_eval, 'arms': {}}
            for arm in A:
                per = [x for c in cells for x in c[arm.name]['per_item']]
                row['arms'][arm.name] = {
                    'em': round(float(np.mean(per)), 4),
                    'us_per_token': round(float(np.mean(
                        [c[arm.name]['us_per_token'] for c in cells])), 2),
                    'state_bytes': cells[0][arm.name]['state_bytes'],
                    'per_item': per}
            base = np.array(row['arms']['p0-sgc']['per_item'])
            for arm in A[1:]:
                d = np.array(row['arms'][arm.name]['per_item']) - base
                lo, hi = boot_ci(d)
                row['arms'][arm.name].update(
                    diff_vs_p0=round(float(d.mean()), 4),
                    ci95=[round(lo, 4), round(hi, 4)],
                    wins=int((d > 0).sum()), n_items=int(len(d)))
            recall.append(row)
            print(f'recall L={L} pairs={pairs} ' +
                  ' '.join(f'{k}={v["em"]:.3f}' for k, v in row['arms'].items()),
                  flush=True)

    for L in qLs:
        cells = [quality_cell(A, ids, sd + 1, L, qn_train, qn_eval)
                 for sd in range(seeds)]
        row = {'L': L, 'seeds': seeds, 'n_train': qn_train,
               'n_eval': qn_eval, 'arms': {}}
        for arm in A:
            per = [x for c in cells for x in c[arm.name]['per_window']]
            row['arms'][arm.name] = {
                'bpc': round(float(np.mean(per)), 4),
                'us_per_token': round(float(np.mean(
                    [c[arm.name]['us_per_token'] for c in cells])), 2),
                'state_bytes': cells[0][arm.name]['state_bytes'],
                'per_window': per}
        base = np.array(row['arms']['p0-sgc']['per_window'])
        for arm in A[1:]:
            d = np.array(row['arms'][arm.name]['per_window']) - base
            lo, hi = boot_ci(d)
            row['arms'][arm.name].update(
                diff_vs_p0=round(float(d.mean()), 4),
                ci95=[round(lo, 4), round(hi, 4)],
                wins=int((d < 0).sum()), n_items=int(len(d)))
        quality.append(row)
        print(f'quality L={L} ' +
              ' '.join(f'{k}={v["bpc"]:.4f}' for k, v in row['arms'].items()),
              flush=True)

    out = {
        'generated_by': 'experiments/purity_budget/purity_budget_bench.py',
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'prereg': 'PREREG.md', 'prereg_sha256': hashlib.sha256(
            (HERE / 'PREREG.md').read_bytes()).hexdigest(),
        'meta': dict(D=D, V=V, M=M, NL=NL, H=H, DK=DK, seeds=seeds,
                     quick=a.quick, corpus=CORPUS.name, corpus_sha=corpus_sha,
                     Ls=Ls, pairs=pairs_list, qLs=qLs,
                     note='冻结混合器 + 闭式 ridge 读出头的机制对照；非端到端梯度真训'),
        'purity': {ar.name: ar.purity() for ar in A},
        'recall': recall, 'quality': quality,
        'boundaries': ['机制对照，不等于 30–100M / 1B token 规模化真训',
                       '2 vCPU / 无 torch / 无 GPU；us_per_token 是台内相对成本',
                       'L 档远小于 32k / 128k / 1M，绝对 wall-clock 不外推',
                       '不改判负轴、不冲抵既有台、README §9 不撤销']}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
