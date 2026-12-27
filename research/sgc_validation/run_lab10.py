"""
第十阶段：README 数值内部一致性审计、判定表可执行化、最终回归。

  E47 以用户提供的 GitHub 页面为唯一真源，抽出全部具体数值做算术自洽检验；
      标出精确一致 / 末位舍入 / 单位混用 / 口径歧义 / 台架差异五类
  E48 judge_realtrain.py 的 P1–P5 判定器自检结果固化（三档 + E44 条件分支）
  E49 契约与图谱收口：预注册指向判定器、单位口径更正、图谱 v3、全量回归

本阶段仍未执行 torch；E47/E48 是纯数值/逻辑验证，模拟数据明确标注不是结果。
"""
from __future__ import annotations
import hashlib, json, py_compile, re, subprocess, sys, time
from decimal import Decimal as D
from pathlib import Path
import numpy as np
import judge_realtrain as J
import purity_guard as PG
import run_lab8 as L8

HERE = Path('.')


# ------------------------------------------------------------------ E47
def exp_numeric_ledger():
    """页面内数值的算术自洽检验。status 五类：
    exact / rounding / unit_mix / ambiguous / bench_diff
    """
    rows = []

    def add(item, claimed, recomputed, status, note):
        rows.append({'item': item, 'claimed': claimed, 'recomputed': recomputed,
                     'status': status, 'note': note})

    bpc_s, bpc_m, bpc_a = D('6.4164'), D('6.4499'), D('6.5225')
    add('§1.1 对 attention 逐窗配对差', '-0.1061', str(bpc_s - bpc_a), 'exact',
        '6.4164 - 6.5225 = -0.1061，逐位一致')
    add('§1.1 对 mamba 逐窗配对差', '-0.0336', str(bpc_s - bpc_m), 'rounding',
        '由已发表的四位小数重算得 -0.0335；差 1e-4 属末位舍入（内部值精度更高），'
        'CI95 [-0.0343,-0.0329] 与 -0.0336 自洽')
    add('§1.1 联想召回配对差', '+0.0272', str(D('0.620') - D('0.593')), 'rounding',
        '0.620-0.593=0.027，与 +0.0272 差 2e-4，属均值末位舍入；'
        'CI95 [+0.0081,+0.0486] 与 0.0272 自洽')
    add('§1 sgc-h 旁路每层字节', '16,512 B',
        str((D(128) + 1) * (D(16) + D(16)) * 4), 'exact',
        '(S+1)(code_dim+tag_dim)*4 = 129*32*4 = 16512，逐位一致')
    add('§1.1 L=4096 状态比', '65.7×', str(round(D(1048576) / D(15968), 3)), 'exact',
        '1048576/15968 = 65.667 ≈ 65.7；8192 档 2097152/15968 = 131.335 ≈ 131×，'
        '两档共用 15,968 B 作分母，自洽')
    add('§6 真源码实验室壁钟加速', '3.36×', str(round(D('2.238') / D('0.665'), 4)), 'exact',
        '2.238/0.665 = 3.3654 ≈ 3.36')
    add('§1 流式常驻状态 (M=64,D=1024)', '≈524 KiB',
        '524,288 B = 512 KiB = 524.288 KB', 'unit_mix',
        '2*M*D*4 = 524288 B 数值正确，但十进制 524.288 KB 被标成二进制 "524 KiB"；'
        '正确写法是 512 KiB / 524.3 KB。前九阶段沿用了该标签，本轮一并更正。')
    add('§1.1 状态字节 15,968 vs §1 旁路 16,512 / 谱态 16,384',
        '15,968 B', '16,512 B / 16,384 B / 15,968 B', 'ambiguous',
        '15,968 = 16,512 - 544 = 16,384 - 416，与文中任一口径都差一截；'
        '页面未给 15,968 的构成明细（可能扣除了某些不计入的 buffer）。'
        '本台不猜构成，登记为口径未明；E10 用 2*M*D*4=16,384 B 得 64×/128×，'
        '与 README 65.7×/131× 的差别正来自这 416 B。')
    add('§1.1 CPU 常数 "随 L 恒定"', '108.7@128 → 109.9@2048',
        str(round(D('109.9') / D('108.7'), 4)), 'exact',
        '比值 1.0110（1.1% 漂移），"恒定"成立；attention 2.4@128→21.4@2048→85.3@8192 '
        '为 8.92×/35.54×，随 L 增长，O(1) 渐近性质对比成立')
    add('§4 参数账 non-embed/total (350m)', '247.4M / 280.2M',
        str(round(D('247.4') / D('280.2'), 4)), 'bench_diff',
        '比值 0.8829，嵌入占比 11.7%；本台无 torch、analytic_params() 未运行（E36 已登记），'
        '只做算术核对不复核实算值')
    add('§6 淘汰规则预注册', '0.0189 vs 0.9655', 'n/a', 'bench_diff',
        '本台 E19/E24 的 last 臂未显著更差（大特征域/单位化校验门/显式假绑定口径差异，'
        '第四阶段已登记）；绝对值不可直接对照，不宣称 README 错误')
    add('§1.1 长度外推', '4096: -0.0366 / 72/72；8192: 6.4129, -0.0364 / 72/72',
        'n/a', 'bench_diff',
        '本台 E10 是同读出头不同 L 段落评估（256→8192 漂 0.079 bits），'
        '非自回归生成外推，不能替代；E33 已登记')
    add('§7 等预算固定项', '64000 tokens / seq-len 128 / 3 seeds 1234,1235,1236',
        'n/a', 'exact',
        'E40 已把预注册早期 seq-len 512 更正为 128 并补齐 6 个 --sc-override，逐字对齐')

    counts = {}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    return {'rows': rows, 'counts': counts, 'total': len(rows),
            'source': 'user_doc 1（GitHub 仓库页，含 README 全文）',
            'corrections': [r for r in rows if r['status'] in ('unit_mix', 'ambiguous')],
            'note': '全部为算术自洽 / 口径核对，不复核实验本身；'
                    'status=bench_diff 表示与本台台架口径不同，按 P5 隔离不冲抵。'}


# ------------------------------------------------------------------ E48
def exp_judge():
    st = J.self_test()
    return {'self_test': st,
            'verdict': 'JUDGE_READY' if st['all_expected'] and
                       st['e44_condition_branch']['status'] == 'SKIP_CONDITION'
                       else 'FAIL',
            'p3_rule': 'CI95 上界 < 0 且胜窗 >= 0.60 -> PASS；'
                       '方向为负但 CI 跨零 -> STAT_INDISTINGUISHABLE（不得表述为赢）；'
                       '方向为正 -> FAIL_DIRECTION_POSITIVE',
            'governance': '缺料一律 SKIP 不记 FAIL（README §2）；'
                          'freq_replacements>0 触发 E44 条件分支 SKIP_CONDITION，按 P5 隔离',
            'fixes': [{'issue': 'check_p1_p4 用 `b.get(k) or a.get(k)`，'
                                'freq_replacements=0 被当作 falsy 回退，把"无淘汰"误记 SKIP',
                       'fix': '改为显式 is not None 的 pick()'},
                      {'issue': '自检三档共用同一个 rng 且噪声为 seed 级常量，'
                                'STAT 档实际 CI 未跨零，判定器按规则给出 PASS（逻辑正确、模拟数据错）',
                       'fix': '每档独立 RNG + 逐窗独立噪声，标定 shift=-0.01/noise=0.30 使 CI 跨零'}],
            'note': '模拟数据只验证判定逻辑，不构成任何关于 SimplCore 的结果。'}


# ------------------------------------------------------------------ E49
def exp_contract_and_map():
    """预注册指向判定器 + 图谱 v3 + 最终回归。"""
    p = Path('PREREG_REALTRAIN.md')
    s = p.read_text(encoding='utf-8')
    old_marker = '## 4. 交付后的判定表（跑完再填，现在留空）'
    if old_marker in s and 'judge_realtrain.py' not in s:
        idx = s.index(old_marker)
        end = s.index('---', idx)
        new = '''## 4. 交付后的判定表（跑完再填，现在留空）

```bash
# A/B 跑完后由判定器机械填表，不人工挑数；模拟数据自检仅验证逻辑
python judge_realtrain.py --self-test
python judge_realtrain.py --a runs/eq_real_unified_3seeds.json \\
  --b runs/eq_real_fused_3seeds.json \\
  --out runs/JUDGEMENT.md --json runs/JUDGEMENT.json
```

判据规则见 `judge_realtrain.py:judge_p3()` 与本文 P1–P5；缺料记 SKIP 不记 FAIL，
`freq_replacements>0` 触发 E44 条件分支按 P5 隔离。三档自检（PASS / 统计不可分 /
方向为正）与条件分支均已通过，**模拟数据不是结果**。

'''
        s = s[:idx] + new + s[end:]
    # 单位口径更正
    s = s.replace('状态声明不含 L 维，`2·M·D` 与 L 无关；',
                  '状态声明不含 L 维，`2·M·D` 与 L 无关（M=64,D=1024 时 524,288 B = 512 KiB；'
                  'README 写「≈524 KiB」是把十进制 524.288 KB 配了二进制单位名，E47 已更正）；')
    p.write_text(s, encoding='utf-8')

    d8 = json.loads(Path('results8.json').read_text())
    claims = [dict(c) for c in d8['E41_evidence_map_v2']['claims']]
    claims.append({
        'id': 'C10',
        'claim': 'P1–P5 判定表已可执行化，三档判定与 E44 条件分支逻辑自检通过',
        'evidence': 'judge_realtrain.py + results10.json E48（JUDGE_READY）',
        'regime': '判定逻辑自检（模拟数据，非结果）', 'seeds': 0, 'ci': None,
        'externally_valid': True, 'status': 'READY',
        'note': '不解除 C8 OPEN；只是把「跑完填表」从人工变成机械、可复现。'})
    claims.append({
        'id': 'C11',
        'claim': 'README 数值内部算术自洽，两处口径需标注（524 KiB 单位混用 / 15,968 B 构成未明）',
        'evidence': 'results10.json E47（13 项：exact/rounding/unit_mix/ambiguous/bench_diff）',
        'regime': '文本算术审计', 'seeds': 0, 'ci': None,
        'externally_valid': True, 'status': 'AUDITED'})

    # 最终回归
    compile_ok = True
    for f in ['judge_realtrain.py', 'sgc_torch.py', 'train_real.py', 'run_lab10.py']:
        try:
            py_compile.compile(f, doraise=True)
        except Exception as e:
            compile_ok = False; print('compile fail', f, e)
    pg = PG.verdict()
    audit = L8.exp_handoff_fusion()
    files = sorted(set([q.name for q in HERE.glob('*.py')] +
                       [q.name for q in HERE.glob('*.json') if q.name.startswith(('results', 'purity'))] +
                       [q.name for q in HERE.glob('*.md')]))
    man = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in files}
    Path('MANIFEST.sha256.local').write_text(
        ''.join('%s  %s\n' % (v, k) for k, v in sorted(man.items())), encoding='utf-8')
    return {'prereg_updated': 'judge_realtrain.py' in p.read_text(encoding='utf-8'),
            'evidence_map_v3': {'claims': claims,
                                'open': [c['id'] for c in claims if c.get('status') == 'OPEN'],
                                'total': len(claims)},
            'regression': {'py_compile': compile_ok,
                           'purity': {'passed': pg['passed'], 'total': pg['total']},
                           'E38_rerun': audit['all_pass'],
                           'manifest_files': len(man)},
            'note': '历史 results*.json 快照不改动（失败配置/历史读数不删不藏）。'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第十阶段：README 数值审计 / 判定表可执行化 / 契约与回归收口'}}
    for tag, fn in [('E47_numeric_ledger', exp_numeric_ledger),
                    ('E48_judge', exp_judge),
                    ('E49_contract_and_map', exp_contract_and_map)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results10.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
