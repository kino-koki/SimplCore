#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 端口化：产物前固定判据 H1–H6 的只读复算。

读 `PORT_RESULTS.json`，按 `PORT_PREREG.md` §2 原样复算，输出 `PORT_CHECK.json`；
任一闸 FAIL 则退出码非 0。不测量、不写实验读数。

    python3 port_check.py
"""
from __future__ import annotations
import ast, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_s = importlib.util.spec_from_file_location('pp', str(HERE / 'port_probe.py'))
PP = importlib.util.module_from_spec(_s)
_s.loader.exec_module(PP)

BASE, PORT = PP.BASE, PP.PORT
MAX_EM_LOSS = -0.02          # H5 CI 下界不低于 -0.02
MAX_BPC_LOSS = 0.02          # H6 CI 上界不高于 +0.02
MAX_US_RATIO = 2.0           # H6 台内成本比


def main():
    R = json.loads((HERE / 'PORT_RESULTS.json').read_text(encoding='utf-8'))
    prereg_sha = hashlib.sha256(
        (HERE / 'PORT_PREREG.md').read_bytes()).hexdigest()
    gates, detail = {}, {}
    src = (HERE / 'port_probe.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == 'PortedCollisionAwareHashArm')
    cls_src = ast.get_source_segment(src, cls)

    # ---- H1 纯度守卫 ----
    _p = importlib.util.spec_from_file_location(
        'guard', str(ROOT / 'simplcore' / 'core' / 'arch' / 'purity.py'))
    guard = importlib.util.module_from_spec(_p)
    _p.loader.exec_module(guard)
    hits = guard.scan_source_attention_free(ROOT / 'simplcore' / 'core')
    banned = ('softmax', 'scaled_dot_product_attention', 'q_proj', 'k_proj',
              'v_proj', 'rope', 'past_key_values', 'k_cache', 'v_cache')
    ids = set()
    for n in ast.walk(cls):
        if isinstance(n, ast.Name):
            ids.add(n.id.lower())
        elif isinstance(n, ast.Attribute):
            ids.add(n.attr.lower())
    cls_bad = sorted(x for x in banned if any(x in i for i in ids))
    no_ll = '(L, L)' not in cls_src and 'np.zeros((L' not in cls_src
    no_cross_slot = 'softmax' not in cls_src and 'normalize' not in cls_src.lower()
    gates['H1'] = bool(not hits and not cls_bad and no_ll and no_cross_slot)
    detail['H1'] = dict(source_attention_hits=hits[:8], port_banned_hits=cls_bad,
                        no_LxL_score=no_ll, no_cross_slot_norm_weights=no_cross_slot,
                        tier='P1（无 softmax / 无跨槽归一化权重 / 状态与 L 无关）')

    # ---- H2 参数量级不变 ----
    frozen = R['meta']['frozen_port_scalars']
    probe = R['meta']['codec_probe_scalars']
    sb, sp = R['meta']['base_state_bytes'], R['meta']['port_state_bytes']
    # H2 原文是「与基线逐位相同」：两台旋钮不同（longctx 无 blend/local、
    # real_corpus 有 blend=0.1/local_kernel=4），状态值本就不同，须**逐台逐档**
    # 与同台基线比，不能拿两个台的绝对值互相比。
    state_pairs = [(x['arms'][BASE]['state_bytes'], x['arms'][PORT]['state_bytes'])
                   for x in R['quality'] + R['recall']]
    state_ok = all(b == p for b, p in state_pairs) and sb == sp
    no_trainable = not any(k in cls_src for k in ('optimizer', 'Parameter', 'nn.', 'grad'))
    gates['H2'] = bool(no_trainable and frozen <= probe and state_ok)
    detail['H2'] = dict(trainable_params_added=0, no_trainable_symbols=no_trainable,
                        frozen_port_scalars=frozen, codec_probe_scalars=probe,
                        corpus_state_bytes=sb, port_state_bytes=sp,
                        state_bytes_identical_per_cell=state_ok,
                        n_state_pairs=len(state_pairs),
                        note='复算口径修正：逐台逐档对拍（PREREG 判据与读数未改）')

    # ---- H3 去掉 magic number ----
    # 字符串常量与注释不参与判定（与 purity.py 的源码 AST 守卫同口径）：
    # 类 docstring 里「（gain=12 魔法常数）」是描述性文字，不是实现。
    doc = ast.get_docstring(cls, clean=False) or ''
    cls_code = cls_src.replace(doc, '')
    cls_code = '\n'.join(l for l in cls_code.splitlines()
                         if not l.lstrip().startswith('#'))
    magic = [k for k in ('gain=12', '12.0', 'check_gain', 'self.gain')
             if k in cls_code]
    baseline_kept = 'gain=12.0' in src
    arm = PP.port_longctx()
    st = arm.init()
    codec = PP.B.Codec(7)
    N = 50
    for i in range(N):
        _, st = arm.step(st, codec.E[i % PP.B.V], codec)
    mnorm_once = (arm.mnorm_calls == N)
    gates['H3'] = bool(not magic and baseline_kept and mnorm_once)
    detail['H3'] = dict(port_class_magic_hits=magic,
                        baseline_gain12_preserved=baseline_kept,
                        mnorm_calls=arm.mnorm_calls, steps=N,
                        mnorm_once_per_token=mnorm_once)

    # ---- H4 幅度漂移（MNorm 兑现） ----
    cv, mx, per = {}, {}, []
    for row in R['quality']:
        b, p = row['arms'][BASE], row['arms'][PORT]
        cv[row['L']] = (b['readout_norm_cv'], p['readout_norm_cv'])
        mx[row['L']] = (b['readout_norm_max_over_mean'], p['readout_norm_max_over_mean'])
        per.append(dict(L=row['L'], base_cv=b['readout_norm_cv'],
                        port_cv=p['readout_norm_cv'],
                        base_max_over_mean=b['readout_norm_max_over_mean'],
                        port_max_over_mean=p['readout_norm_max_over_mean'],
                        base_norm_mean=b['readout_norm_mean'],
                        port_norm_mean=p['readout_norm_mean']))
    cv_ok = all(p <= b for b, p in cv.values())
    mx_ok = all(p <= b for b, p in mx.values())
    gates['H4'] = bool(cv_ok and mx_ok)
    detail['H4'] = dict(cv_not_amplified=cv_ok, max_over_mean_not_amplified=mx_ok,
                        per_L=per)

    # ---- H5 现成 bench ① longctx 召回不劣化 ----
    d, per_cell = [], []
    for row in R['recall']:
        b, p = row['arms'][BASE], row['arms'][PORT]
        cell = [y - x for x, y in zip(b['em_seeds'], p['em_seeds'])]
        d.extend(cell)
        per_cell.append(dict(L=row['L'], pairs=row['pairs'],
                             base_em=b['em'], port_em=p['em'],
                             diff=round(float(np.mean(cell)), 4)))
    lo, hi = PP.RC.boot_ci(list(d), n=4000)
    gates['H5'] = bool(lo >= MAX_EM_LOSS)
    detail['H5'] = dict(mean_diff=round(float(np.mean(d)), 4),
                        ci95=[round(lo, 4), round(hi, 4)],
                        ci_lower_floor=MAX_EM_LOSS, n_paired=len(d),
                        per_cell=per_cell,
                        higher=bool(np.mean(d) > 0),
                        note='是否更高如实登记，不作硬闸')

    # ---- H6 现成 bench ② 真实语料不劣化 + 便宜 ----
    dq, per_q = [], []
    for row in R['quality']:
        b, p = row['arms'][BASE], row['arms'][PORT]
        cell = [y - x for x, y in zip(b['per_window'], p['per_window'])]
        dq.extend(cell)
        per_q.append(dict(L=row['L'], base_bpc=b['bpc'], port_bpc=p['bpc'],
                          mean_diff=round(float(np.mean(cell)), 4),
                          us_ratio=round(p['us_per_token'] / b['us_per_token'], 3),
                          state_equal=(b['state_bytes'] == p['state_bytes'])))
    loq, hiq = PP.RC.boot_ci(list(dq), n=4000)
    us_ratio = max(x['us_ratio'] for x in per_q)
    state_ok = all(x['state_equal'] for x in per_q)
    gates['H6'] = bool(hiq <= MAX_BPC_LOSS and us_ratio <= MAX_US_RATIO and state_ok)
    detail['H6'] = dict(mean_bpc_diff=round(float(np.mean(dq)), 4),
                        ci95=[round(loq, 4), round(hiq, 4)],
                        ci_upper_ceiling=MAX_BPC_LOSS, n_paired=len(dq),
                        max_us_ratio=us_ratio, max_us_ceiling=MAX_US_RATIO,
                        state_bytes_identical=state_ok, per_L=per_q)

    verdict = 'PASS' if all(gates.values()) else 'FAIL'
    out = dict(generated_by='experiments/depth_bus_open_sgc/port_check.py',
               prereg='PORT_PREREG.md', prereg_sha256=prereg_sha,
               results_prereg_sha256=R['prereg_sha256'],
               prereg_unchanged=bool(prereg_sha == R['prereg_sha256']),
               gates=gates, detail=detail, verdict=verdict,
               boundaries=R['boundaries'])
    (HERE / 'PORT_CHECK.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f'PORT_CHECK {verdict} -> PORT_CHECK.json', flush=True)
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
