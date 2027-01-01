#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新原语轮：不依赖内容打分的槽置信度代理（六臂）。

产物前固定判据见 `CONFIDENCE_PREREG.md`，由 `confidence_check.py` 原样复算。
单一真源 `purity_budget_bench.py`（PB）与 `PurityReclaimLayer('lti')` 只读复用：
本轮**只改 readout 的置信度权重**，写入侧 / 状态结构 / 硬路由 / 纯度台账
一字不改，档位与 PURITY_RECLAIM 台逐项相同。

    python3 confidence_probe.py --out CONFIDENCE_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np

import purity_reclaim_probe as PR

PB = PR.PB
HERE = Path(__file__).resolve().parent
D, NL = PB.D, PB.NL

BASE = 'u3-lti'
C1, C2, C3, C4, CAND = 'c1-sqrt', 'c2-log', 'c3-freq', 'c4-inv', 'c5-selmax'
ARMS = [BASE, C1, C2, C3, C4, CAND]
MODES = {C1: 'sqrt', C2: 'log', C3: 'freq', C4: 'inv', CAND: 'selmax'}


def _conf(f: float, mode: str) -> float:
    """确定性计数 → 置信度。只用 freq，不碰任何内容/tag 打分。"""
    if f <= 0:
        return 0.0
    if mode == 'sqrt':
        return math.sqrt(f)
    if mode == 'log':
        return math.log1p(f)
    if mode == 'freq':
        return f
    if mode == 'inv':
        return 1.0 / (1.0 + f)
    if mode == 'selmax':
        return f
    raise ValueError('bad mode')


class ConfidenceLayer(PR.PurityReclaimLayer):
    """U3 的同构延伸：readout 用均值归一的确定性置信度权重。

    ∑w = 命中数 ⇒ 等权情形 (conf 全等) 与 U3 逐位一致；
    `selmax` 是硬选择（只留 max(freq) 的命中槽，w=命中数），
    相当于自适应 R=1，写入侧仍 W=2 不变。
    """
    def __init__(self, mode: str):
        super().__init__('lti')
        if mode not in ('sqrt', 'log', 'freq', 'inv', 'selmax'):
            raise ValueError('bad mode')
        self.conf_mode = mode

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        # ---- readout：唯一改动点 ----
        idx = [int(j[p]) % self.NS for p in range(self.P)]
        hits = [float(st['occ'][jj]) for jj in idx]
        confs = [_conf(float(st['freq'][jj]) if h else 0.0, self.conf_mode)
                 for jj, h in zip(idx, hits)]
        n_hit = sum(1 for h in hits if h > 0.5)
        if self.conf_mode == 'selmax' and n_hit > 0:
            mx = max(c for c, h in zip(confs, hits) if h > 0.5)
            ws = [float(n_hit) if (h > 0.5 and c >= mx) else 0.0
                  for c, h in zip(confs, hits)]
        else:
            mean = (sum(c for c, h in zip(confs, hits) if h > 0.5) / n_hit
                    if n_hit else 1.0)
            ws = [(c / mean if h > 0.5 and mean > 0 else 0.0)
                  for c, h in zip(confs, hits)]
        outs = np.zeros(PB.B.CD, np.float32)
        for jj, w in zip(idx, ws):
            outs += w * st['V'][jj]
        den = max(1.0, float(n_hit))
        r = codec.val_proj.T @ (outs / den)
        # ---- 以下与 PurityReclaimLayer('lti').step 逐字相同 ----
        st['V'] *= self.alphas(codec)[:, None]
        for p in range(self.P):
            jj = int(st['pj'][p]) % self.NS
            tsrc = PROTO[jj]
            if not st['occ'][jj]:
                st['V'][jj] = z
                st['T'][jj] = tsrc
                st['occ'][jj] = True
                st['freq'][jj] = 1.0
            elif st['freq'][jj] >= self.theta:
                st['V'][jj] = z
                st['T'][jj] = tsrc
                st['freq'][jj] = 1.0
            else:
                st['freq'][jj] += 1.0
                st['V'][jj] += self.beta * (z - st['V'][jj])
        st['pj'], st['pt'] = j[:self.P], tag
        return (PB.unit(r) if den > 1.0 else np.zeros(D, np.float32)), st


PROTO = PR.PROTO


def arms():
    out = [PB.StackArm(BASE, [PB.SGCLayer() for _ in range(NL - 1)]
                       + [PR.PurityReclaimLayer('lti')])]
    for nm in (C1, C2, C3, C4, CAND):
        out.append(PB.StackArm(nm, [PB.SGCLayer() for _ in range(NL - 1)]
                              + [ConfidenceLayer(MODES[nm])]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'CONFIDENCE_RESULTS.json'))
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
        lay = next(l for arm in A if arm.name == nm for l in arm.layers
                   if getattr(l, 'addressable', False))
        acct[nm] = dict(lay.purity_account())
        acct[nm]['state_bytes'] = next(arm for arm in A if arm.name == nm).state_bytes()
        acct[nm]['paired_score_layers'] = 1
        acct[nm]['conf_mode'] = MODES.get(nm, 'equal')

    out = dict(
        generated_by='experiments/u3_lti_landing/confidence_probe.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='CONFIDENCE_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'CONFIDENCE_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(D=D, NL=NL, seeds=seeds, Ls=Ls, pairs=pairs_list,
                  qLs=qLs, n_train=n_train, n_eval=n_eval,
                  qn_train=qn_train, qn_eval=qn_eval,
                  arms=ARMS, candidate=CAND,
                  note='冻结混合器 + 闭式 ridge 机制对照；只改 readout 确定性置信度权重'),
        purity_account=acct, recall=recall, quality=quality,
        boundaries=[
            '单一真源 PB / PurityReclaimLayer 只读复用；写入侧/状态/硬路由/纯度台账不变',
            '冻结混合器 + 闭式 ridge，非端到端梯度真训',
            '2 vCPU 无 torch/GPU；us_per_token 台内相对成本，绝对 wall-clock 不外推',
            '与既有各台并列登记、不冲抵；§9 不撤销；既有判据结论不变',
            '即便 M0-M6 全过也仅限本台，不等于规模化真训',
        ])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('=== CONFIDENCE ===', json.dumps(acct, ensure_ascii=False), flush=True)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
