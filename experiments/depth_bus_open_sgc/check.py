#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""开放性主干：产物前固定判据 G1–G7 的只读复算（不训练、不写实验结果）。

判据数值与 PREREG.md §3 一一对应；读 RESULTS.json 复算，输出 CHECK.json，
任一闸 FAIL 则退出码非 0。

    python3 check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('db', str(HERE / 'depth_bus_bench.py'))
DB = importlib.util.module_from_spec(_s)
_s.loader.exec_module(DB)
PB = DB.PB

# ---- 判据（产物前固定，与 PREREG.md §3 一致） ----
G7_MAX_RATIO = 3.0
G6_MAX_BPC = 0.05
OPEN = 'sgc-depth-open'


def paired(a, b):
    return np.asarray(b, np.float64) - np.asarray(a, np.float64)


def gather(section, arm, field):
    return [x for row in R[section]
            for x in row['arms'][arm][field]]


def main():
    global R
    R = json.loads((HERE / 'RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256((HERE / 'PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}

    # ---- G1 缺省不变：bus=False 逐位委托上一轮 StackArm ----
    A = {a.name: a for a in DB.arms()}
    codec = PB.B.Codec(1001)
    rng = np.random.default_rng(42)
    seq = rng.integers(0, PB.V, 24)
    pairs = [('p0-sgc', [PB.SGCLayer() for _ in range(4)]),
             ('p1-addr', [PB.SGCLayer() for _ in range(3)]
              + [PB.HashAddressLayer(False)]),
             ('p3-softmax', [PB.SGCLayer() for _ in range(3)]
              + [PB.SoftmaxLayer()])]
    diffs = {}
    for name, layers in pairs:
        arm, ref = A[name], PB.StackArm(name, layers)
        st1, st2, mx = arm.init(), ref.init(), 0.0
        for t in seq:
            r1, st1 = arm.step(st1, codec.E[t], codec)
            r2, st2 = ref.step(st2, codec.E[t], codec)
            mx = max(mx, float(np.abs(r1 - r2).max()))
        diffs[name] = mx
    # 带总线臂关掉总线后，与同主干无总线臂逐位相同
    off = {}
    for name, layers, dyn in [('depth-static', [PB.SGCLayer() for _ in range(4)], False),
                              ('depth-dyn', [PB.SGCLayer() for _ in range(4)], True),
                              (OPEN, [PB.SGCLayer() for _ in range(3)]
                               + [PB.HashAddressLayer(False)], True)]:
        base = 'p1-addr' if name == OPEN else 'p0-sgc'
        a1 = DB.DepthBusArm(name, layers, dynamic=dyn, bus=False)
        st1, st2, mx = a1.init(), A[base].init(), 0.0
        for t in seq:
            r1, st1 = a1.step(st1, codec.E[t], codec)
            r2, st2 = A[base].step(st2, codec.E[t], codec)
            mx = max(mx, float(np.abs(r1 - r2).max()))
        off[name] = mx
    gates['G1'] = bool(all(v == 0.0 for v in list(diffs.values()) + list(off.values())))
    detail['G1'] = dict(bus_false_vs_stackarm=diffs, bus_off_vs_baseline=off,
                        max_abs_diff=max(list(diffs.values()) + list(off.values())))

    # ---- G2 序列状态 0 字节增加 ----
    st = {k: [row['arms'][k]['state_bytes'] for row in R['recall']]
          for k in R['purity']}
    s0, s1 = st['p0-sgc'][0], st['p1-addr'][0]
    eq = (st['depth-static'] == st['p0-sgc'] == [s0] * len(st['p0-sgc'])
          and st['depth-dyn'] == [s0] * len(st['depth-dyn'])
          and st[OPEN] == st['p1-addr'] == [s1] * len(st['p1-addr']))
    work = {k: v['bus_work_bytes'] for k, v in R['purity'].items()}
    gates['G2'] = bool(eq and all(work[k] in (0, 512) for k in work))
    detail['G2'] = dict(state_p0=s0, state_p1=s1,
                        constant_over_L=eq, bus_work_bytes=work,
                        workspace_bytes=R['meta']['bus_work_bytes'],
                        state_D_by_L=dict(zip([r['L'] for r in R['recall']],
                                              st['p3-softmax'])),
                        note='总线表是 per-token 工作缓冲，与 L 无关，不计入常驻序列状态')

    # ---- G3 参数账配平（共享冻结投影、不新增可训练参数/参数键） ----
    ports = {k: v['frozen_port_scalars'] for k, v in R['purity'].items()}
    bus_ports = [v for k, v in ports.items() if R['purity'][k]['bus']]
    src = (HERE / 'depth_bus_bench.py').read_text(encoding='utf-8')
    no_opt = not any(t in src for t in ('optimizer', 'Adam(', 'SGD(', '.step()'))
    # Wr(D,DD)=256 + Ww(DD,D)=256 + wg(D)=32 ⇒ 544
    gates['G3'] = bool(len(set(bus_ports)) == 1 and bus_ports[0] == 544 and no_opt)
    detail['G3'] = dict(frozen_port_scalars=ports, bus_port_scalars=bus_ports[0],
                        no_trainable_optimizer=no_opt,
                        note='冻结投影由全局种子派生，所有臂共享；端口生成器无新增可训练参数')

    # ---- G4 前缀敏感度 excess ----
    ex = {}
    for arm in R['purity']:
        ex[arm] = [x for e in R['excess']
                   for x in e['arms'][arm]['per_window_excess']]
    lo, hi = PB.boot_ci(ex[OPEN])
    lo0, _ = PB.boot_ci(ex['p0-sgc'])
    gates['G4'] = bool(lo > 0 and np.mean(ex[OPEN]) >= np.mean(ex['p0-sgc']))
    detail['G4'] = dict(excess_open=round(float(np.mean(ex[OPEN])), 5),
                        ci95_open=[round(lo, 5), round(hi, 5)],
                        excess_p0=round(float(np.mean(ex['p0-sgc'])), 5),
                        ci95_p0=list(PB.boot_ci(ex['p0-sgc'])),
                        excess_by_arm={k: round(float(np.mean(v)), 5)
                                       for k, v in ex.items()},
                        n_paired=len(ex[OPEN]),
                        note='复刻 longctx_lm_bench.context_sensitivity 口径；'
                             'frozen 特征 + 闭式 ridge，非梯度真训')

    # ---- G5 纯度守卫 ----
    # 本环境无 torch ⇒ 不能走 simplcore.core 包 __init__（它会 import torch）；
    # 直接按文件路径加载守卫模块本体（守卫实现本身是纯 stdlib + ast）。
    _p = importlib.util.spec_from_file_location(
        'purity_guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    tree = ast.parse(src)
    cls = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    def ids(name):
        return {x.id for x in ast.walk(cls[name]) if isinstance(x, ast.Name)} | \
               {x.attr for x in ast.walk(cls[name]) if isinstance(x, ast.Attribute)}
    bus_ids = ids('DepthBus')
    banned = ('softmax', 'scaled_dot_product_attention', 'past_key_values',
              'k_cache', 'v_cache', 'q_proj', 'k_proj', 'v_proj', 'rope')
    bus_hits = sorted(x for x in banned if any(x in str(i).lower() for i in bus_ids))
    no_ll = 'np.zeros((L' not in src and '(L, L)' not in src
    no_cross_token = 'MShift' not in src and 'prev_M' not in src
    tiers = R['purity']
    ledger = (tiers['p0-sgc']['tier'] == 'P0' and tiers['p1-addr']['tier'] == 'P1'
              and tiers['depth-static']['tier'] == 'P0'
              and tiers['depth-dyn']['tier'] == 'P1' and tiers[OPEN]['tier'] == 'P1'
              and tiers['p3-softmax']['tier'] == 'P3'
              and all(tiers[k]['softmax_layers'] == 0
                      for k in tiers if k != 'p3-softmax'))
    gates['G5'] = bool(not hits and not bus_hits and no_ll and no_cross_token and ledger)
    detail['G5'] = dict(source_attention_hits=hits[:8], bus_banned_hits=bus_hits,
                        no_LxL_score_matrix=no_ll,
                        no_cross_token_recurrence=no_cross_token,
                        ledger_ok=ledger, purity_ledger=tiers)

    # ---- G6 性能更高 ----
    em_a = gather('recall', 'p1-addr', 'per_item')
    em_o = gather('recall', OPEN, 'per_item')
    d = paired(em_a, em_o)
    lo_em, hi_em = PB.boot_ci(d)
    qa = gather('quality', 'p0-sgc', 'per_window')
    qo = gather('quality', OPEN, 'per_window')
    dq = paired(qa, qo)
    lo_q, hi_q = PB.boot_ci(dq)
    gates['G6'] = bool(lo_em > 0 and hi_q <= G6_MAX_BPC)
    detail['G6'] = dict(em_p1=round(float(np.mean(em_a)), 4),
                        em_open=round(float(np.mean(em_o)), 4),
                        diff_open_minus_p1=round(float(d.mean()), 4),
                        ci95_em=[round(lo_em, 4), round(hi_em, 4)],
                        bpc_p0=round(float(np.mean(qa)), 4),
                        bpc_open=round(float(np.mean(qo)), 4),
                        diff_bpc=round(float(dq.mean()), 4),
                        ci95_bpc=[round(lo_q, 4), round(hi_q, 4)],
                        max_bpc_upper=G6_MAX_BPC, n_paired=len(d))

    # ---- G7 便宜 ----
    def mean_us(sec, arm):
        return float(np.mean([r['arms'][arm]['us_per_token'] for r in R[sec]]))
    u0, uo = mean_us('recall', 'p0-sgc'), mean_us('recall', OPEN)
    gates['G7'] = bool(uo <= G7_MAX_RATIO * u0)
    detail['G7'] = dict(us_p0=round(u0, 2), us_open=round(uo, 2),
                        ratio=round(uo / u0, 3), max_ratio=G7_MAX_RATIO,
                        note='台内相对成本，不等于真机/GPU 跑分')

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(generated_by='experiments/depth_bus_open_sgc/check.py',
               prereg='PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               gates=gates, detail=detail, verdict=verdict,
               boundaries=R['boundaries'])
    (HERE / 'CHECK.json').write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                     encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'DEPTH_BUS_OPEN_CHECK {verdict} -> CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
