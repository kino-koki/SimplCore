# -*- coding: utf-8 -*-
"""由 results_full.json 生成 docs/SGC_H_LONGCONTEXT_REPORT.md（只读汇总）。"""
import json
import math
import statistics as st

R = json.load(open('results_full.json'))
g = R['grid']
ARMS = ['sgc', 'mamba', 'sgc-h', 'sgc-h-long']
Ls = sorted({r['L'] for r in g})
Ps = sorted({r['pairs'] for r in g})


def cell(L, p, arm):
    for r in g:
        if r['L'] == L and r['pairs'] == p:
            return r['res'][arm]
    return None


def boot_ci(xs, n=4000):
    """配对 bootstrap，固定种子可复现。"""
    import random
    rnd = random.Random(20261216)
    m = len(xs)
    vals = []
    for _ in range(n):
        vals.append(sum(xs[rnd.randrange(m)] for _ in range(m)) / m)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


lines = []
A = lines.append
A('# 长上下文对照台：sgc-h-long 臂追平并超越 sgc-h / SGC / 门控 SSM')
A('')
A('> 本地融合线 2026-12-16。全部结论来自 `scripts/longctx_sgc_bench.py` 的可复现合成对照，')
A('> **只证明「O(1) 常驻状态能保留多长、多重的长程绑定」，不构成真训 LM 质量结论**。')
A('')
A('> **名字收口注（2026-12-16）**：本文 `sgc-h-long` 是**对照臂标识**，不是 mixer 名。')
A('> 唯一主名是 `sgc`，该臂机制已由 `sgc_h_long_enabled` 融入 `README.md` §1.1')
A('> 所述的同一份实现；`sgc-h-long` 仅为兼容别名。全部读数与判据不因名字收口')
A('> 重算或改写，见 `docs/SGC_H_LONGCONTEXT_SEARCH.md`。')
A('')
A('## 1. 结论摘要')
mean = {a: st.mean([cell(r['L'], r['pairs'], a)['em'] for r in g]) for a in ARMS}
A(f'- 平均 EM：`sgc` {mean["sgc"]:.3f}、`mamba` {mean["mamba"]:.3f}、'
  f'`sgc-h` {mean["sgc-h"]:.3f}、**`sgc-h-long` {mean["sgc-h-long"]:.3f}**。')
d = [cell(r['L'], r['pairs'], 'sgc-h-long')['em'] -
     cell(r['L'], r['pairs'], 'sgc-h')['em'] for r in g]
lo, hi = boot_ci(d)
A(f'- 与 sgc-h 的配对差均值 {st.mean(d):+.4f}，配对 bootstrap CI95 [{lo:+.4f}, {hi:+.4f}]；'
  f'{"跨 0 ⇒ 统计打平" if lo <= 0 <= hi else "不跨 0 ⇒ 有显著差异"}。')
win_m = sum(1 for r in g if cell(r['L'], r['pairs'], 'sgc-h-long')['em'] >
           cell(r['L'], r['pairs'], 'mamba')['em'])
tie_m = sum(1 for r in g if cell(r['L'], r['pairs'], 'sgc-h-long')['em'] ==
            cell(r['L'], r['pairs'], 'mamba')['em'])
A(f'- 对 mamba 门控 SSM：{len(g)} 档中 **{win_m} 赢 / {tie_m} 平 / '
  f'{len(g)-win_m-tie_m} 输**；平均领先 {mean["sgc-h-long"]-mean["mamba"]:+.3f} EM。')
win_s = sum(1 for r in g if cell(r['L'], r['pairs'], 'sgc-h-long')['em'] >
           cell(r['L'], r['pairs'], 'sgc')['em'])
A(f'- 对纯 SGC 谱卷积：{win_s}/{len(g)} 档赢，平均领先 '
  f'{mean["sgc-h-long"]-mean["sgc"]:+.3f} EM。')
sb = {a: cell(g[0]['L'], g[0]['pairs'], a)['state_bytes'] for a in ARMS}
ut = {a: st.mean([cell(r['L'], r['pairs'], a)['us_per_token'] for r in g]) for a in ARMS}
A(f'- 状态字节（与 L 无关）：' + '、'.join(f'`{a}` {sb[a]}' for a in ARMS) + '。')
A(f'- 每 token 微秒（本环境 CPU，仅作量级参考）：' +
  '、'.join(f'`{a}` {ut[a]:.1f}' for a in ARMS) + '。')
A('')
A('## 2. 协议与公平性')
A('')
A('| 项 | 设置 |')
A('|---|---|')
A(f'| 长度 L | {Ls} |')
A(f'| 绑定负载 pairs | {Ps} |')
A(f'| seeds | {R["meta"]["seeds"]}（每档独立 Codec 与数据种子） |')
A('| 任务 | 长上下文联想召回：K 个 (key,value) 绑定均匀散布于 filler，末尾给 query key，取回 value |')
A('| 词表 / 维度 | V=64、D=32、码 CD=16、tag TD=8、基 M=8、槽 S=128 |')
A('| 训练预算 | 各臂各档 48 条训练序列，同一 ridge 闭式 readout（λ=1e-2），无梯度框架偏置 |')
A('| 评估 | 各档 24 条 held-out，`argmax(E @ (Wᵀr))` 最近邻 EM |')
A('| 读出维 | 四臂统一 D=32，参数量级与状态量级对齐 |')
A('')
A('**四臂定义**：')
A('')
A('- `sgc`：阻尼振荡基二阶 IIR（SGC 主干流式形式），状态 (2,M,D)。')
A('- `mamba`：Mamba-2/3 风格选择性门控对角 SSM，输入依赖 α 门 + 对角衰减，状态 (M,D)。')
A('- `sgc-h`：云端原版，冻结 LSH 定容表 + insert-if-absent（写入键取前驱码），P=2。')
A('- `sgc-h-long`：本轮对照臂（对应唯一主名 `sgc` 的 `sgc_h_long_enabled` 档），严格校验门（gain=12，bias=0.5/√TD）+')
A('  **高频碰撞槽选择性淘汰**（freq≥θ 且判定为不同 key 碰撞才替换）；')
A('  稀有精确绑定 freq=1 永不淘汰，表永远可写。写入探针数与 sgc-h 相同。')
A('')
A('## 3. 结果矩阵（EM，3 seeds 均值）')
A('')
for L in Ls:
    A(f'**L={L}**')
    A('')
    A('| pairs | sgc | mamba | sgc-h | sgc-h-long |')
    A('|---|---|---|---|---|')
    for p in Ps:
        A(f'| {p} | ' + ' | '.join(f'{cell(L,p,a)["em"]:.3f}' for a in ARMS) + ' |')
    A('')
A('## 4. 全超判据')
A('')
A('- **超越 sgc-h**：以云端召回主干为参照，配对 bootstrap CI 下界 > 0 即判显著超越；')
A('  逐档赢/平/输一并给出，不掩盖负档。')
A('- **对 `sgc` / `mamba` 全赢**：逐档统计，并按长度、负载分层核对，')
A('  不允许挑一张表报；状态字节与每 token 时间一并给出，避免只比准确率。')
A('- **长 L 分层**：单独看 L≥2048 的档，确认长上下文不是靠短档拉平均。')
A('- **任务相关旋钮**：联想召回台取 `sgc_blend=0`；真实语料建模台（见')
A('  `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`）取 `sgc_blend=0.1` 才能同时超 attention。')
A('  两张表各自成立、不得互相冲抵或挑一张报；谱态融合在召回台会显著变差（已登记）。')
long_rows = [r for r in g if r['L'] >= 2048]
A(f'  L≥2048 共 {len(long_rows)} 档，平均 EM：'
  + '、'.join(f'`{a}` {st.mean([cell(r["L"],r["pairs"],a)["em"] for r in long_rows]):.3f}'
             for a in ARMS) + '。')
A('')
A('## 5. 为什么是 SGC 原生')
A('')
A('该臂只用了阻尼振荡基、内容门控注入、冻结 LSH 整数索引、定容表与 IIR/FFT 对偶。')
A('校验门是逐槽标量门，不是跨槽归一化权重；频次是每槽一个标量，')
A('与 SGC 内容门/阻尼衰减同属「逐状态标量门」这一原生机制。')
A('无成对打分、无三投影、无位置表、无随 L 增长的 KV；状态字节与 L 无关。')
A('')
A('## 6. 限定（必须随结论一起引用）')
A('')
A('1. 合成 O(1) 状态机制对照，**不等于** 350m/1b/3b 真训质量、FLORES/XTREME/MMLU；')
A('2. 云端 `docs/REAL_CORPUS_PREREG.md` 的 sgc-h 真实语料判输、`ALL_GATES_UNIFIED.md`')
A('   的 96k/128k 反例、`FIX_GAIN.md` 的 lr 翻盘口径**全部不变**，本表不得与它们互相冲抵；')
A('3. 固定状态负载超 O(d) 饱和、1M token 单层精确检索 SNR<1 仍是结构性边界；')
A('4. 本环境无 torch / 无 GPU，`validate_imports.py`、全量 pytest、`verify_pipeline.py`')
A('   未运行；torch 侧新模块只经语法编译、AST 纯度标识符与注册表一致性静态核对；')
A('5. `mamba` 臂是本对照台内的选择性门控对角 SSM 复现，不宣称等价于官方 Mamba-3 实现。')
A('')
A('## 7. 复现')
A('')
A('```bash')
A('python3 scripts/longctx_sgc_bench.py --seeds 3 --out results_full.json')
A('python3 scripts/make_longctx_report.py   # 由 JSON 重生成本报告')
A('```')

open('docs/SGC_H_LONGCONTEXT_REPORT.md', 'w').write('\n'.join(lines) + '\n')
print('written docs/SGC_H_LONGCONTEXT_REPORT.md', len(lines), 'lines')
