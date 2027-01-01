#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解耦轮：读出探针数 R 与写入探针数 W 分离（七臂同场）。

产物前固定判据见 `DECOUPLE_PREREG.md`，由 `decouple_check.py` 原样复算。
只读复用 `purity_budget_bench`(PB)、`purity_reclaim_probe`(PR)、
`final_opt_probe`(FO) 的结构，不改任何既有实现/算子/判据。

    python3 decouple_probe.py --out DECOUPLE_RESULTS.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


FO = _load('final_opt_probe', str(HERE / 'final_opt_probe.py'))
PR, PB, B = FO.PR, FO.PB, FO.B
D, NL = FO.D, FO.NL

U3, V1 = 'u3-lti', 'v1-slim'
D1, D2, D3, D4 = 'd1-r3w2', 'd2-r4w2', 'd3-r4w3', 'd4-r4w4'
ARMS = ['p0-sgc', U3, V1, D1, D2, D3, D4]
LADDER = {D1: (3, 2), D2: (4, 2), D3: (4, 3), D4: (4, 4)}
CAND = D2


class DecoupledLTILayer(FO.SlimLTILayer):
    """把 `SlimLTILayer.P` 拆成读出 R / 写入 W；其余语义逐位同构。

    `st['pj']` 长度按 W 计（读出桶号由当前 x 现算、不进状态），
    故 state_bytes 只随 W 变。R=W 时退化为上一轮的耦合式。
    """
    def __init__(self, R=4, W=2):
        super().__init__(P=W)
        if not (2 <= R <= 4 and 2 <= W <= 4):
            raise ValueError('R,W must be 2..4 (Codec.probe has 4)')
        self.R, self.W = int(R), int(W)
        self.calls, self.dyn = 0, 0
        self.chk_calls = 0

    def init(self):
        d = super().init()
        d['pj'] = np.zeros(self.W, np.int64)
        return d

    def state_bytes(self):
        return (self.NS * B.CD + 2 * self.NS + self.W * 8) * 4

    def step(self, st, x, codec):
        j, tag, z = codec.codes(x)
        outs, hits = np.zeros(B.CD, np.float32), []
        for p in range(self.R):                 # 读出侧：R 个冻结视图
            jj = int(j[p]) % self.NS
            chk = float(st['occ'][jj])          # 确定性 0/1 门，无内容打分
            hits.append(chk)
            outs += chk * st['V'][jj]
        den = max(1.0, sum(1 for h in hits if h > 0.5))
        r = codec.val_proj.T @ (outs / den)
        st['V'] *= self.alphas(codec)[:, None]  # 常数谱遗忘，时不变
        for p in range(self.W):                 # 写入侧：W 个前驱码登记
            jj = int(st['pj'][p]) % self.NS
            if not st['occ'][jj]:
                st['V'][jj] = z
                st['occ'][jj] = True
                st['freq'][jj] = 1.0
            elif st['freq'][jj] >= self.theta:
                st['V'][jj] = z
                st['freq'][jj] = 1.0
            else:
                st['freq'][jj] += 1.0
                st['V'][jj] += self.beta * (z - st['V'][jj])
        st['pj'] = j[:self.W]
        return (PB.unit(r) if den > 1.0 else np.zeros(D, np.float32)), st

    def purity_account(self):
        return dict(paired_score_calls=0, dynamic_content_writes=0,
                    reclaim_pct=100.0, mode='lti+decoupled', R=self.R, W=self.W,
                    read_score=False, write_score='deterministic',
                    slot_tag='none', slimmed_bytes=self.slimmed_bytes)


def arms():
    base = {a.name: a for a in FO.arms()}
    out = [base['p0-sgc'], base[U3], base[V1]]
    for nm in (D1, D2, D3, D4):
        R, W = LADDER[nm]
        out.append(PB.StackArm(nm, [PB.SGCLayer() for _ in range(NL - 1)]
                               + [DecoupledLTILayer(R, W)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'DECOUPLE_RESULTS.json'))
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
        arm = next(a for a in A if a.name == nm)
        lay = next((l for l in arm.layers if getattr(l, 'addressable', False)), None)
        if isinstance(lay, DecoupledLTILayer):
            d = lay.purity_account()
        elif nm == V1:
            d = dict(paired_score_calls=0, dynamic_content_writes=0,
                     reclaim_pct=100.0, mode='lti+slim', R=2, W=2,
                     read_score=False, write_score='deterministic',
                     slot_tag='none', slimmed_bytes=4128)
        elif nm == U3:
            d = dict(paired_score_calls=0, dynamic_content_writes=0,
                     reclaim_pct=100.0, mode='lti', R=2, W=2,
                     read_score=False, write_score='deterministic',
                     slot_tag='prototype', slimmed_bytes=0)
        else:
            d = dict(paired_score_calls=0, dynamic_content_writes=0,
                     reclaim_pct=None, mode='none', R=0, W=0,
                     read_score=False, write_score='none',
                     slot_tag='none', slimmed_bytes=0)
        d['state_bytes'] = arm.state_bytes()
        d['paired_score_layers'] = int(nm != 'p0-sgc')
        acct[nm] = d

    out = dict(
        generated_by='experiments/depth_bus_open_sgc/decouple_probe.py',
        created=time.strftime('%Y-%m-%d %H:%M:%S'),
        prereg='DECOUPLE_PREREG.md',
        prereg_sha256=hashlib.sha256(
            (HERE / 'DECOUPLE_PREREG.md').read_bytes()).hexdigest(),
        meta=dict(D=D, NL=NL, seeds=seeds, Ls=Ls, pairs=pairs_list,
                  qLs=qLs, n_train=n_train, n_eval=n_eval,
                  qn_train=qn_train, qn_eval=qn_eval,
                  arms=ARMS, ladder_RW=LADDER, candidate=CAND,
                  note='PB 台架正式档逐项相同；候选产物前指定为 d2-r4w2'),
        purity_account=acct, recall=recall, quality=quality,
        boundaries=['只读复用 PB / PR / FO；不改既有算子/判据/主干 main',
                    '冻结混合器 + 闭式 ridge，非端到端梯度真训',
                    '2 vCPU 无 torch/GPU；us_per_token 台内相对成本，绝对 wall-clock 不外推',
                    '与既有各台并列登记、不冲抵；§9 不撤销；既有判据结论不变',
                    '即便 L0–L8 全过也仅限机制对照口径，不等于规模化真训',
                    'Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，本台不宣称算力倍率'])
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                           encoding='utf-8')
    print('=== ACCOUNT ===', json.dumps(acct, ensure_ascii=False), flush=True)
    print('written', a.out, flush=True)


if __name__ == '__main__':
    main()
