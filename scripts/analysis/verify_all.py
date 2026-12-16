#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仓库内一键自检（纯标准库，无需 torch/GPU）。

在仓库任意位置运行：python3 scripts/analysis/verify_all.py
检查：脚本语法 / JSON 可解析 / 全链数值一致性 / 作废口径 / 凭证泄漏 /
      云端新版文件完整性（确认两版合并没丢东西）。
"""
import ast, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ok = True

def chk(cond, msg):
    global ok
    print(('  OK  ' if cond else '  FAIL') + '  ' + msg)
    if not cond: ok = False

print('=== 1. 脚本语法 ===')
pys = sorted(glob.glob(os.path.join(HERE,'*.py')))
for p in pys:
    try:
        ast.parse(open(p,encoding='utf-8').read()); chk(True, os.path.relpath(p,ROOT))
    except Exception as e:
        chk(False, os.path.relpath(p,ROOT)+' '+str(e))

print('\n=== 2. JSON 可解析 ===')
js = {}
for p in sorted(glob.glob(os.path.join(HERE,'*.json'))):
    try:
        js[os.path.basename(p)] = json.load(open(p,encoding='utf-8'))
        chk(True, os.path.basename(p))
    except Exception as e:
        chk(False, os.path.basename(p)+' '+str(e))

print('\n=== 3. 全链数值一致性 ===')
a=js.get('bounds_results.json',{}); b=js.get('limits_ladder_results.json',{})
c=js.get('breakthrough_results.json',{}); d=js.get('ultimate_bound_results.json',{})
e=js.get('omega_prime_results.json',{}); t=js.get('trained_bootstrap_results.json',{})
try:
    v2L5=[x for x in b['L4_L7_ladder'] if x['level'].startswith('L5')][0]['hours']
    t9_6N=[x for x in c['T9_variants'] if x['coef_times_N']==6][0]['hours_L5']
    chk(abs(v2L5-t9_6N)<1e-6, f'v2 L5 {v2L5:.4f}h == v3 6N档 {t9_6N:.4f}h（差 {abs(v2L5-t9_6N):.6f}）')
    q4=d['step2_Landauer']['Q_min_J']; q5=e['inputs']['Q_L0_J']
    chk(abs(q4-q5)<1e-12, f'定理Ω Landauer {q4:.4e} J == Ω′ 下确界 {q5:.4e} J')
    chk(d['step5_monotonicity']['Q_L0_le_Q_L4'], 'Q_L0 ≤ Q_L4（松弛链单调性）')
    print(f'       松弛 {d["step5_monotonicity"]["Q_actual_over_Q_min"]:.3e}×')
except KeyError as ex:
    chk(False,'理论 JSON 缺字段 '+str(ex))
try:
    ci=t['paired']['L4096']['slots_vs_attn_budget']
    chk(ci['ci95'][0]>0, f'训练式 L4096 配对 Δ={ci["mean_delta"]:+.3f} CI95=[{ci["ci95"][0]:+.3f},{ci["ci95"][1]:+.3f}]')
    decay=t['length_decay']['slots']['L64_to_L4096']
    chk(decay>-0.02, f'slots 长度外推 L64→L4096 衰减 {decay:+.3f}（不掉点）')
except KeyError as ex:
    chk(False,'训练式 JSON 缺字段 '+str(ex))

print('\n=== 4. 作废口径扫描（docs/theory/legacy 仅溯源）===')
for f in sorted(glob.glob(os.path.join(ROOT,'docs','theory','legacy','*.md'))):
    s=open(f,encoding='utf-8',errors='ignore').read()
    flags=[n for pat,n in [(r'17\s*J','17J'),(r'1\.75e.?16','t_ML'),
            (r'3\.381e.?37','量纲错误'),(r'10\.0\s*h|2\.26\s*h','条件乘积')]
            if re.search(pat,s,re.I)]
    print(f'  {os.path.basename(f):<28} {"⚠ 含作废 "+str(flags) if flags else "干净"}')
print('  → 对照 docs/theory/THEORY_CONSOLIDATED.md §6；legacy 仅溯源不引用（预期）')

print('\n=== 5. 主干文件完整性（已退役项改为校验归档路径）===')
cloud=['atlas/legacy_mixers/docs/MULTISCALE_MEMORY.md',
       'atlas/legacy_mixers/docs/EVIDENCE_MULTISCALE.json',
       'scripts/distill.py','scripts/speech_gate.py',
       'simplcore/core/arch/sgc.py','simplcore/core/arch/registry.py',
       'simplcore/core/arch/hsgc.py','simplcore/core/arch/htc.py',
       'simplcore/csrc/hash_table_core.h','simplcore/csrc/hash_table_core.c',
       'scripts/build_hash_core.sh','scripts/bench_hash_core.py',
       'simplcore/core/tests/test_hash_table_core.py',
       'docs/HASH_CORE_C.md','docs/REAL_CORPUS_PREREG.md',
       'docs/ALL_GATES_UNIFIED.md','scripts/summarize_all_gates.py',
       'scripts/build_multilingual_corpus.py','scripts/robustness_sweep.sh','scripts/prepare_paper_corpus.sh',
       'docs/FASTPATH_BENCH.md','scripts/bench_train_speed.py',
       'simplcore/core/model/config.py','simplcore/core/training/train/cli.py']
for f in cloud: chk(os.path.exists(os.path.join(ROOT,f)), f)

print('\n=== 6. 凭证泄漏扫描 ===')
leaks=[]
for dp,dn,fn in os.walk(ROOT):
    if '.git' in dp: continue
    for f in fn:
        p=os.path.join(dp,f)
        try: s=open(p,encoding='utf-8',errors='ignore').read()
        except: continue
        if re.search(r'ghp_[A-Za-z0-9]{20,}',s): leaks.append(os.path.relpath(p,ROOT))
chk(not leaks, '工作树无 ghp_ 明文' + (': '+str(leaks) if leaks else ''))

print('\n=== 结论 ===')
print('  PASS：两版合并完整，材料自洽' if ok else '  FAIL：请检查上面标 FAIL 的项')
sys.exit(0 if ok else 1)
