#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯度回收阶梯：在同一可寻址层内部把内容打分换成确定性原语（六臂）。

产物前固定判据见 `PURITY_RECLAIM_PREREG.md`，由 `purity_reclaim_check.py`
原样复算。单一真源 `purity_budget/purity_budget_bench.py`（PB）只读复用，
台架档位与其正式档逐项相同。

    python3 purity_reclaim_probe.py --out PURITY_RECLAIM_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PB = _load('pb_bench', str(HERE.parent / 'purity_budget' / 'purity_budget_bench.py'))
B = PB.B
D, NL = PB.D, PB.NL
RNG_PROTO = 20261231 + 77

U0 = 'p1-delta'
U1 = 'u1-det-write'
U2 = 'u2-prototype'
U3 = 'u3-lti'
ARMS = ['p0-sgc', U0, U1, U2, U3]
RECLAIM = {'p0-sgc': None, U0: 'content', U1: 'det_write',
           U2: 'prototype', U3: 'lti'}


def _proto():
    """冻结确定性原型：由槽号经固定种子派生，时不变、不进状态账。"""
    rng = np.random.default_rng(RNG_PROTO)
    P = rng.standard_normal((PB.HashAddressLayer.NS, B.TD)).astype(np.float32)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)


PROTO = _proto()


class PurityReclaimLayer(PB.HashAddressLayer):
    """参数化可寻址层：只替换读出/写入/槽表的内容依赖原语。

    mode ∈ {content(=U0 逐位复刻), det_write, prototype, lti}。
    状态字典结构与父类完全一致 ⇒ `state_bytes()` 逐位不变。
    """
    def __init__(self, mode='content'):
        super().__init__(spectral=False)
        if mode not in ('content', 'det_write', 'prototype', 'lti'):
            raise ValueError('bad mode')
        self.mode = mode
        self.read_score = (mode != 'lti')
        self.write_score = 'content' if mode == 'content' else 'deterministic'
        self.slot_tag = 'prototype' if mode in ('prototype', 'lti') else 'content'
        self.calls = (self.P if self.read_score else 0) + \
                     (self.P if self.write_score == 'content' else 0)
        self.dyn = 0 if self.slot_tag == 'prototype' else self.P
        self.chk_calls = 0

    def tag_source(self, jj, st):
        return PROTO[jj] if self.slot_tag == 'prototype' else st['pt']

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        outs, hits = np.zeros(B.CD, np.float32), []
        for p in range(self.P):
            jj = int(j[p]) % self.NS
            if self.read_score:
                self.chk_calls += 1
                chk = codec.chk(st['T'][jj], tag, self.gain) * float(st['occ'][jj])
            else:
                chk = float(st['occ'][jj])       # 确定性 0/1 门，完全 LTI
            hits.append(chk)
            outs += chk * st['V'][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        st['V'] *= self.alphas(codec)[:, None]
        for p in range(self.P):
            jj = int(st['pj'][p]) % self.NS
            tsrc = self.tag_source(jj, st)
            if not st['occ'][jj]:
                st['V'][jj] = z
                st['T'][jj] = tsrc
                st['occ'][jj] = True
                st['freq'][jj] = 1.0
            elif self.write_score == 'content':
                self.chk_calls += 1
                if codec.chk(st['T'][jj], st['pt'], self.gain) > 0.5:
                    st['freq'][jj] += 1.0
                    st['V'][jj] += self.beta * (z - st['V'][jj])
                elif st['freq'][jj] >= self.theta:
                    st['V'][jj] = z
                    st['T'][jj] = tsrc
                    st['freq'][jj] = 1.0
                else:
                    st['freq'][jj] += 1.0
            elif st['freq'][jj] >= self.theta:
                st['V'][jj] = z
                st['T'][jj] = tsrc
                st['freq'][jj] = 1.0
            else:
                st['freq'][jj] += 1.0
                st['V'][jj] += self.beta * (z - st['V'][jj])
        st['pj'], st['pt'] = j[:self.P], tag
        return (PB.unit(r) if den > 1.0 else np.zeros(D, np.float32)), st

    def purity_account(self):
        return dict(paired_score_calls=self.calls,
                    dynamic_content_writes=self.dyn,
                    reclaim_pct=round((4 - self.calls) / 4 * 100.0, 1),
                    mode=self.mode, read_score=self.read_score,
                    write_score=self.write_score, slot_tag=self.slot_tag)


def arms():
    """p0-sgc / U0 直接取 PB 原对象；U1–U3 用同一 StackArm 结构。"""
    base = {a.name: a for a in PB.arms()}
    out = [base['p0-sgc'], base[U0]]
    for nm in (U1, U2, U3):
        out.append(PB.StackArm(nm, [PB.SGCLayer() for _ in range(NL - 1)]
                               + [PurityReclaimLayer(RECLAIM[nm])]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'PURITY_RECLAIM_RESULTS.json'))
    a = ap.parse_args()
    A = arms()
    Ls, pairs_list, seeds = [256, 1024, 2048], [4, 8, 16], 3
    n_train, n_eval = 36, 24
    qLs, qn_train, qn_eval = [128, 256, 512], 16, 12
    ids = PB.corpus_ids()

    recall = []
    for L in Ls:
        for pairs in pairs_list:
            cells = [PB.recall_cell(A, sd + 1, L, pairs, n_train, n_eval)
                     for sd in range(seeds)]
            row = {'L': L, 'pairs': pairs, 'seeds': seeds,
                   'n_train': n_train, 'n_eval': n_eval, 'arms': {}}
            for arm in A:
                per = [x for c in cells for x in c[arm.name]['per_item']]
                row['arms'][arm.name] = dict(
                    em=round(float(np.mean(per)), 4),
                    us_per_token=round(float(np.mean(
                        [c[arm.name]['us_per_token'] for c in cells])), 2),
                    state_bytes=cells[0][arm.name]['state_bytes'],
                    per_item=per)
            recall.append(row)
            print('recall', L, pairs,
                  ' '.join(f'{k}={v["em"]:.3f}' for k, v in row['arms'].items()),
                  flush=True)

    quality = []
    for L in qLs:
        cells = [PB.quality_cell(A, ids, sd + 1, L, qn_train, qn_eval)
                 for sd in range(seeds)]
        row = {'L': L, 'seeds': seeds, 'n_train': qn_train,
               'n_eval': qn_eval, 'arms': {}}
        for arm in A:
            per = [x for c in cells for x in c[arm.name]['per_window']]
            row['arms'][arm.name] = dict(
                bpc=round(float(np.mean(per)), 4),
                us_per_token=round(float(np.mean(
                    [c[arm.name]['us_per_token'] for c in cells])), 2),
                state_bytes=cells[0][arm.name]['state_bytes'],
                per_window=per)
        quality.append(row)
        print('quality', L,
              ' '.join(f'{k}={v["bpc"]:.4f}' for k, v in row['arms'].items()),
              flush=True)

    acct = {}
    for nm in ARMS:
        lay = next((l for a in A if a.name == nm for l in a.layers
                    if getattr(l, 'addressable', False)), None)
        acct[nm] = (lay.purity_account() if isinstance(lay, PurityReclaimLayer)
                    else dict(paired_score_calls=(4 if nm == U0 else 0),
                              dynamic_content_writes=(2 if nm == U0 else 0),
                              reclaim_pct=(0.0 if nm == U0 else None),
                              mode=('content' if nm == U0 else 'none'),
                              read_score=(nm == U0),
                              write_score=('content' if nm == U0 else 'none'),
                              slot_tag=('content' if nm == U0 else 'none')))
        acct[nm]['state_bytes'] = next(a for a in A if a.name == nm).state_bytes()
        acct[nm]['paired_score_layers'] = int(nm != 'p0-sgc')

    out = dict(
        generated_by='experiments/depth_bus_open_sgc/purity_reclaim_probe.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='PURITY_RECLAIM_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'PURITY_RECLAIM_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(D=D, NL=NL, seeds=seeds, Ls=Ls, pairs=pairs_list,
                  qLs=qLs, n_train=n_train, n_eval=n_eval,
                  qn_train=qn_train, qn_eval=qn_eval,
                  rng_proto=RNG_PROTO, arms=ARMS,
                  note='冻结混合器 + 闭式 ridge 机制对照；PB 台架正式档逐项相同'),
        purity_account=acct, recall=recall, quality=quality,
        boundaries=['单一真源 PB 只读复用；不改既有算子/判据/主干 main',
                    '冻结混合器 + 闭式 ridge，非端到端梯度真训',
                    '2 vCPU 无 torch/GPU；us_per_token 台内相对成本，绝对 wall-clock 不外推',
                    '与既有各台并列登记、不冲抵；§9 不撤销；既有判据结论不变',
                    '即便 J0–J8 全过也仅限机制对照口径，不等于规模化真训',
                    'Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，本台不宣称算力倍率'])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('=== PURITY ===', json.dumps(acct, ensure_ascii=False), flush=True)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
