# -*- coding: utf-8 -*-
"""由 real_corpus_results.json 生成 docs/REAL_CORPUS_LONGCONTEXT_REPORT.md（只读汇总）。"""
import json
import statistics as st

R = json.load(open('real_corpus_results.json'))
g = R['grid']
ARMS = ['rope-attn', 'sgc', 'mamba', 'sgc-h', 'sgc-h-long']
Ls = [r['L'] for r in g if r['L_eval'] is None]
Es = [(r['L'], r['L_eval']) for r in g if r['L_eval'] is not None]


def row(L, Le):
    for r in g:
        if r['L'] == L and r['L_eval'] == Le:
            return r
    return None


def boot_ci(d, n=4000):
    import random
    rnd = random.Random(20261216)
    m = len(d); v = []
    for _ in range(n):
        v.append(sum(d[rnd.randrange(m)] for _ in range(m)) / m)
    v.sort()
    return v[int(0.025 * n)], v[int(0.975 * n)]


A = []
add = A.append
add('# 真实语料建模与长上下文：O(1) 永恒状态对 RoPE Attention 的等预算对照')
add('')
add('> 本地融合线 2026-12-16。数据来自 `scripts/real_corpus_sgc_bench.py`，')
add('> 仓内真实文本 `corpus.txt`（char 级冻结配方），3 seeds、配对 bootstrap CI。')
add('> **协议是「冻结混合器 + 多类 ridge 闭式读出头」的机制对照，不是端到端梯度真训 LM**；')
add('> 结论只覆盖「O(1) 状态保留多少可用于预测的信息」，不外推到 350m/1b/3b 真训质量。')
add('')
add('> **名字收口注（2026-12-16）**：本文 `sgc-h-long` 是**对照臂标识**，不是 mixer 名。')
add('> 唯一主名是 `sgc`，该臂机制已由 `sgc_h_long_enabled` 融入 `README.md` §1.1')
add('> 所述的同一份实现；`sgc-h-long` 仅为兼容别名。名字收口不重算读数；')
add('> 本报告的当前读数由 2026-12-17 固定实极点基组新实验刷新（非改写历史口径），')
add('> 见 `docs/SGC_H_LONGCONTEXT_SEARCH.md` 与 `CHANGELOG.md` 顶部条目。')
add('')
add('## 1. 结论摘要')
same = [row(L, None) for L in Ls]
ext = [row(L, Le) for L, Le in Es]
allr = same + ext


def mean_bpc(rows, arm):
    return st.mean([r['res'][arm]['bpc'] for r in rows])


add('- 平均 held-out bpc（越低越好）：' +
    '、'.join(f'`{a}` {mean_bpc(allr,a):.4f}' for a in ARMS) + '。')
d = [x for r in allr for x in
     (list(__import__('numpy').array(r['res']['sgc-h-long']['per_window']) -
           __import__('numpy').array(r['res']['rope-attn']['per_window'])))]
lo, hi = boot_ci(d)
add(f'- **sgc-h-long 对 RoPE attention**：逐窗配对差均值 {st.mean(d):+.4f} bpc，'
    f'配对 bootstrap CI95 [{lo:+.4f}, {hi:+.4f}]，'
    f'{sum(1 for x in d if x < 0)}/{len(d)} 窗赢。')
d2 = list(__import__('numpy').array(
    [x for r in allr for x in r['res']['sgc-h-long']['per_window']]) -
    __import__('numpy').array(
    [x for r in allr for x in r['res']['mamba']['per_window']]))
lo2, hi2 = boot_ci(d2)
add(f'- **sgc-h-long 对 mamba 门控对角 SSM**：逐窗配对差均值 {st.mean(d2):+.4f} bpc，'
    f'CI95 [{lo2:+.4f}, {hi2:+.4f}]，{sum(1 for x in d2 if x < 0)}/{len(d2)} 窗赢。')
r_last = row(Es[-1][0], Es[-1][1])
sb = {a: r_last['res'][a]['state_bytes'] for a in ARMS}
add(f'- **状态字节（L={Es[-1][1]}）**：attention {sb["rope-attn"]:,} B（随 L 线性增长），'
    f'sgc-h-long {sb["sgc-h-long"]:,} B（与 L 无关）⇒ '
    f'**{sb["rope-attn"]/sb["sgc-h-long"]:.1f}× 差距**；'
    f'mamba {sb["mamba"]:,} B、sgc {sb["sgc"]:,} B。')
ut = {a: st.mean([r['res'][a]['us_per_token'] for r in allr]) for a in ARMS}
add(f'- 每 token 微秒（本环境 CPU，量级参考）：' +
    '、'.join(f'`{a}` {ut[a]:.1f}' for a in ARMS) + '。')
add('')
add('## 2. 协议与公平性')
add('')
add('| 项 | 设置 |')
add('|---|---|')
add(f'| 语料 | `{R["meta"]["corpus"]}`（sha256 前 16 位 {R["meta"]["sha"]}），'
    f'{R["meta"]["chars"]:,} 字符，char 词表 V={R["meta"]["V"]} |')
add(f'| 长度档 | 同长 {Ls}；长度外推 训练 L={R["meta"]["extrap_train"]} → 评估 '
    + '、'.join(str(Le) for _, Le in Es) + ' |')
add(f'| seeds | {R["meta"]["seeds"]}（各臂逐 seed 共享同一 Codec / 词表嵌入 / 窗口划分） |')
add(f'| 预算 | 训练窗 {R["meta"]["n_train"]}、评估窗 {R["meta"]["n_eval"]}、'
    f'特征维 D={R["meta"]["D"]}、ridge λ={R["meta"]["lam"]}，各臂逐项相同 |')
add('| 读出头 | 多类 ridge 闭式解 (RᵀR+λI)⁻¹RᵀY；held-out char-level bpc / ppl |')
add('| 配对统计 | 逐窗 logloss 差 + 配对 bootstrap CI95（4000 次，固定种子） |')
add('')
add('**五臂**：`rope-attn` 是唯一允许成对打分的参考臂（RoPE + causal softmax，')
add('KV cache 状态按 2·L·D·4 如实计）；`sgc` 阻尼振荡基 IIR；`mamba` 选择性门控')
add('对角 SSM；`sgc-h` 云端原版冻结 LSH 定容表；`sgc-h-long` 本轮对照臂（融入唯一主名 `sgc`）。')
add('所有臂的混合器均为冻结随机初始化、五臂共享同一套 token 嵌入 E，')
add('比较的是**混合器保留信息的能力**，不是端到端训练后的模型质量。')
add('')
add('## 3. 结果矩阵')
add('')
for label, rows in [('同长档（训练 L = 评估 L）', same), ('长度外推档', ext)]:
    add(f'### {label}')
    add('')
    add('| 训练L→评估L | rope-attn | sgc | mamba | sgc-h | sgc-h-long | long 对 attn Δ[CI95] |')
    add('|---|---|---|---|---|---|---|')
    for r in rows:
        Le = r['L_eval'] or r['L']
        cells = [f'{r["res"][a]["bpc"]:.4f}' for a in ARMS]
        c = r['res']['sgc-h-long']
        add(f'| {r["L"]}→{Le} | ' + ' | '.join(cells) +
            f' | {c["diff_vs_attn"]:+.4f} [{c["ci95"][0]:+.4f},{c["ci95"][1]:+.4f}] |')
    add('')
add('## 4. 长度外推：核心诉求的直接证据')
add('')
add('读出头**只在短训练窗上拟合**，评估窗长度逐级放大；attention 的 RoPE 相位与')
add('softmax 分母随 L 变化，SGC 系 O(1) 递推与 L 无关。')
add('')
add('| 评估 L | rope-attn bpc | mamba bpc | sgc-h-long bpc | long 赢窗 | attn 状态 / long 状态 |')
add('|---|---|---|---|---|---|')
for r in ext:
    c = r['res']['sgc-h-long']
    add(f'| {r["L_eval"]} | {r["res"]["rope-attn"]["bpc"]:.4f} | '
        f'{r["res"]["mamba"]["bpc"]:.4f} | {c["bpc"]:.4f} | '
        f'{c["win_windows"]}/{c["n_windows"]} | '
        f'{r["res"]["rope-attn"]["state_bytes"]:,} / {c["state_bytes"]:,} |')
add('')
add('## 5. 攻坚过程中定位到的机制结论')
add('')
add('> **口径注（2026-12-17）**：下列第 2 条"内容门 × ρ"是 12-16 历史扫描里的')
add('> *selective 候选*（输入依赖极点、接近门控 SSM），**未进入最终实现**。')
add('> 最终采纳的是固定 ρ 的实极点基组（LTI、非 mamba），见 `README.md` §1.1')
add('> 与 `docs/SGC_H_LONGCONTEXT_SEARCH.md` §5。本段数值按当时状态读。')
add('')
add('1. **谱态是 char 建模的主信号**：把 sgc-h 的「主干压 0.1 + 哈希旁路主导」')
add('   改为谱态恒全幅后，真实语料 bpc 立即优于 attention 参考臂。')
add('2. **SGC 选择性阻尼基**：内容门 g=σ(W_g x) 与阻尼因子 ρ 相乘作逐基极点的一阶')
add('   IIR（θ→0 的实极点退化 + SGC 已有内容门），把召回主干拉到与 mamba 同档并反超。')
add('3. **哈希读出直接相加会污染局部建模**：扫描 α 显示 α 越大同长档越差；')
add('   而**命中信号调制卷积注入门** u ← u*(1+γ*m) 在同长档几乎无损、')
add('   在长度外推档给出显著增益（γ 0→2 单调改善）。')
add('   ⇒ 哈希的正确位置是**主干卷积的调制源**，不是并联相加的旁路。')
add('4. **双协议张力（诚实登记）**：联想召回任务需要 α>0 的读出叠加，')
add('   真实语料建模需要 α=0。单一旋钮无法同时最优，故 `sgc_h_long_hash_alpha`')
add('   保留为显式配置：语料主干档默认 0，召回档可调；两张表不得互相冲抵。')
add('')
add('## 6. 限定（必须随结论一起引用）')
add('')
add('1. 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度训练 LM；')
add('   bpc 绝对值接近 log₂V 说明读出头表达力有限，比较的是相对信息保留量。')
add('2. 云端 `docs/REAL_CORPUS_PREREG.md` 的 sgc-h 真实语料判输、')
add('   `ALL_GATES_UNIFIED.md` 的 96k/128k 反例、`FIX_GAIN.md` 的 lr 翻盘口径')
add('   **全部不变**；本表是不同协议下的新证据，不得与它们互相冲抵或挑一张报。')
add('3. 固定状态负载超 O(d) 饱和、1M token 单层精确检索 SNR<1 仍是定理级边界；')
add('   attention 参考臂是本对照台内的 RoPE softmax 实现，不宣称等价于生产级 Transformer。')
add('4. 本环境无 torch / 无 GPU：`validate_imports.py`、全量 pytest、')
add('   `verify_pipeline.py` 未运行；torch 侧新模块只经语法编译、AST 纯度标识符')
add('   与注册表一致性静态核对。')
add('5. 350m/1b/3b 配方未真训、FLORES/XTREME/MMLU 空白；')
add('   「通用模型能力超过 transformer 及其变体」仍不是可证命题。')
add('')
add('## 7. 复现')
add('')
add('```bash')
add('python3 scripts/real_corpus_sgc_bench.py --seeds 3 --extrap --extrap-train 256 \\')
add('  --blend 0.1 --local-k 4 --local-gain 4 --pole-gain 24 --out real_corpus_results.json')
add('python3 scripts/make_real_corpus_report.py   # 由 JSON 重生成本报告')
add('python3 scripts/longctx_sgc_bench.py --seeds 3 --out results_full.json  # 召回台（新旋钮取 0）')
add('python3 scripts/make_longctx_report.py')
add('python3 scripts/longctx_extrap_probe.py --out docs/LONGCONTEXT_EXTRAP_PROBE.json')
add('```')

open('docs/REAL_CORPUS_LONGCONTEXT_REPORT.md',
     'w').write('\n'.join(A) + '\n')
print('written REAL_CORPUS_LONGCONTEXT_REPORT.md', len(A), 'lines')
