#!/usr/bin/env python3
"""交付结果一致性自检（只读 JSON，路径基于本文件，不依赖训练环境）。

用法: python verify_results.py
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
ok = True
def chk(c, m):
    global ok
    print(('  OK  ' if c else '  FAIL') + '  ' + m)
    if not c: ok = False
def load(f): return json.load(open(os.path.join(R, f)))

print('=== 1 正式 6-seeds 三臂完整 ===')
for f in ['f_ring.json', 'f_nogate.json', 'f_hyb.json']:
    d = load(f); chk(len(d['per_seed']) == 6, f'{f}: 6 seeds')
    chk(all(not z.get('collapsed') for z in d['per_seed']), f'{f}: 崩塌 0/6')

print('\n=== 2 合并判定 ===')
v = load('formal_merged.json')
chk(v['meta']['state_bytes'] == 16384 and v['meta']['extra_cost'] == 0,
    '硬锁：16,384 B 状态 / 额外成本 0')
chk(v['meta']['fairness'].startswith('ring_kv 自由'), '公平对照口径已登记')
a = v['arms']['v20_nogate']
print(f"  v20_nogate: EM主={a['em_main']:.3f}±{a['std_em']:.3f} "
      f"EM泛={a['em_gen']:.3f} EM泄={a['em_leak']:.3f} "
      f"nll主={a['nll_main']:.4f} bpc混={a['bpc_mix']:.3f} bpc纯={a['bpc_pure']:.3f}")
chk(a['em_leak'] < 0.08, f"泄漏探针 EM={a['em_leak']:.3f} ≈ chance 0.016（无标签泄漏）")
chk(a['em_gen'] > 3/62, f"泛化 EM={a['em_gen']:.3f} > 3×chance")
q = v['paired']['v20_nogate']['nll_seed']
chk(q['ci95'][1] < 0,
    f"6-seeds 配对 Δnll={q['delta']:+.4f} CI[{q['ci95'][0]:+.4f},{q['ci95'][1]:+.4f}] 上界<0 ⇒ 显著超越")

print('\n=== 3 严格性审计 ===')
au = load('audit.json')
chk(au['all_pass'], '因果 / 状态恒定 / 前缀可加 / gradcheck ALL PASS')
chk(au['free_params']['content_arm'] < au['free_params']['ring_baseline'],
    f"内容臂自由参数 {au['free_params']['content_arm']} < ring {au['free_params']['ring_baseline']}")

print('\n=== 4 作废口径与负结果保留 ===')
txt = open(os.path.join(HERE, 'DEPRECATED_v22.md')).read()
for k in ['v21', '定向', 'bigram', '未超越', '结构性权衡']:
    chk(k in txt, '口径表含: ' + k)
for f in ['v21_screen.json', 'v21_key_pair.json', 'v21_cand_norm.json']:
    chk(os.path.exists(os.path.join(R, f)), '前版原始结果保留: ' + f)

print('\n=== 5 无凭证明文 ===')
import re
leak = []
for dp, dn, fn in os.walk(HERE):
    for q2 in fn:
        p = os.path.join(dp, q2)
        try: s = open(p, errors='ignore').read()
        except: continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}', s): leak.append(p)
chk(not leak, '无 ghp_ 明文' + (str(leak) if leak else ''))

print('\n=== 结论 ===')
print('  PASS' if ok else '  FAIL')
sys.exit(0 if ok else 1)
