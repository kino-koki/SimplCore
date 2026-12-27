# README 原文摘录（用户提供仓库页，2026-12-27）

来源：https://github.com/kino-koki/SimplCore 仓库首页 README 渲染正文。
用途：第十九阶段 E73 口径对账的机器可读输入片段。
治理：**页内被 `<truncated>` 截断处不猜、不补，一律 SKIP 不记 FAIL**；
本摘录只保留与判据/数字/命令相关的句子，段号沿用 README 原节号。

## §1 架构一句话
每层序列混合 = 内容门控输入 ⊙ M 个阻尼振荡基的全局核（FFT 并行 / IIR 流式）
+ 短程深度因果卷积 + 逐通道瞬时项，残差输出。
流式常驻状态与序列长度无关（M=64, D=1024 时每层 ≈ 524 KiB）；
sgc-h 另有 (S+1)(code_dim+tag_dim)·4 B 的哈希定容表旁路
（S=128、c=t=16 时每层 16,512 B）。
数值上整段前向与流式递推是同一算子（fp32 下 L ≤ 512 误差 < 4e-5）。

## §1.1 唯一主名 sgc
POLE_BANK=(0, 0.5, 0.9, 0.99)，状态只多 512 B，O(1) 每步、与 L 无关。
严格逐槽校验门：tag 单位化后 sigmoid(gain·(dot/√t − 0.5/√t))，gain=12，
压住云端默认 bias=0 时碰撞槽约 0.64 的半幅放行。
两条可复现实证线：scripts/real_corpus_sgc_bench.py →
docs/REAL_CORPUS_LONGCONTEXT_REPORT.md；scripts/longctx_sgc_bench.py →
docs/SGC_H_LONGCONTEXT_REPORT.md（纯 numpy、无 torch 依赖、同预算、3 seeds、配对 bootstrap CI）。

质量：平均 held-out bpc 6.4164 vs mamba 6.4499 / RoPE attention 6.5225；
对 attention 逐窗配对差 −0.1061、CI95 [−0.1070, −0.1052]、648/648 窗赢；
对 mamba −0.0336、CI95 [−0.0343, −0.0329]、648/648 窗赢。
训练 L=256 外推到 4096 对 mamba 仍 −0.0366、72/72 窗赢；
独立补测 8192 档 6.4129、对 mamba −0.0364、72/72 赢。
L=4096 状态 15,968 B vs attention 1,048,576 B（65.7×，8192 档 131×）。
联想召回：平均 EM 0.620 vs 0.593，配对差 +0.0272、CI95 [+0.0081, +0.0486]，
对 sgc 与 mamba 各 24/24 档赢。

旋钮两台各自成立、不得互相冲抵或挑一张报：
sgc_blend 0.1 / 0；local_read_k / local_read_gain 4 / 4 与 0 / 0；
pole_bank_gain 24 / 0。
谱态融合在召回台取 0.1 会使相对 sgc-h 的差从 +0.056 掉到 −0.090（已证伪）；
局部卷积在召回台启用会掉到 −0.35、实极点基组启用掉到 −0.389（均已证伪）。

没有做到的（如实登记）：上述质量结论只成立于「冻结混合器 + 闭式 ridge 读出头」
的机制对照，不是端到端梯度真训。350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白；
本环境 CPU 纯 numpy 逐步循环下 us/token 常数大于 mamba（120.9 vs 25.4），
但 us/token 与状态随 L 恒定（108.7@128 → 109.9@2048、15,968 B 五档恒定），
attention 则从 2.4@128 涨到 21.4@2048、8192 档到 85.3。
固定状态负载超 O(d) 饱和与 1M token 单层精确检索 SNR<1 仍是定理级边界。
mixer="sgc" 在 ALL_GATES_UNIFIED.md 里承载的是 sgc_u_* 统一档真训读数，
与本节的机制对照是不同口径，不得互相冲抵。

## §2 安装与自检
python scripts/validate_imports.py # 8 项独立架构自检，全 PASS 才算可用
自检内容：核心包导入 → 子包导入 → configs/**/*.yaml 全部 validate() →
前向/反向+梯度 → 严格因果 → 纯度三层 → FFT/IIR 双形式对偶 → 5 步训练 loss 下降。
全流程自检（scripts/verify_pipeline.py）共 14 项：算子层 5 项（分块 / 流式 /
因果 / 状态恒定 / ckpt 往返）无需备料；教师侧 5 项需要 runs/ts/ms/best.pt，
语料侧 4 项需要 data/ts.txt → data/processed/ts，这两样都不入库。
缺料记 SKIP、不记 FAIL。只想验代码本体用 --quick（5 项通过 + 2 项跳过，约 6 秒）。

## §4 / §5 训练与配方
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
字符词表用私用区哨兵做 EOS。
参数账（analytic_params() 在当前主干的实算值，mixer=sgc-h）：
configs/ci/tiny.yaml 0.63M / 0.50M；general-350m 280.2M / 247.4M；
general-1b 825.7M / 760.1M；general-3b 2863.9M / 2781.9M。
新训练推荐配方：sgc_init_mode=linear（cond≈1.04、秩满）+
sgc_kernel_norm=analytic_l2（消除注入幅度随长度漂移）+ num_bases=32。
已退役的 opt-in 轴：路由自由度退回均匀解（熵 1.31≈ln4、λ 锁死 0.982）、
多尺度在两组语料四个长度上净负约 1%；开启这些旋钮会明确报错，不做静默忽略。

## §6 内容寻址召回
算子为 scatter_ + cummin + gather，整段训练与流式递推逐位一致
（fp32 实测 < 6e-7），且长序列训练无 Python 逐步循环。
读数（CPU，dim 64 / 2 层 / batch 32 / 120 步 / 1 seed）：
sgc 0.055 / sgc-h 0.980 / RoPE attention 参考臂 0.246 / 随机 0.0625。
真源码实验室对照（300 步 / 3 seeds / dim 64 / 2 层）：mqar v64 sgc-h 0.9974
对归档 sgc-d 0.6198；mqar_hard v128 0.9805 对 0.2396；precise_pointer 1.000 对 1.000。
S=128 档为 0.963 / 0.954，同时 L=4096 单步训练壁钟 0.665s 对 2.238s（3.36×）。
协议的三条闸门（X-above-chance / X-param-budget / 参考臂必须有位置编码）。
淘汰规则对照：高负载档（pairs=8 / filler=128 / vocab=128）覆写档三 seed 全崩到
0.0189（first 0.9655），触发预注册 kill criteria ⇒ 默认仍是 insert-if-absent。

## §7 与注意力的等预算对照
python -m simplcore.core.eval.equal_budget \
 --preset small --baseline transformer --mode equal_token \
 --tokens 64000 --seq-len 128 --corpus data/processed/demo \
 --sc-override mixer=sgc --sc-override vocab_size=64 \
 --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
 --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
 --sc-override sgc_u_mimo_rank=4 --param-align \
 --seeds 1234 1235 1236 --out runs/eq_real_unified_3seeds.json
equal_budget 的 CLI 没有 --config；规模由 --preset 与 --sc-override 决定。
对照口径：同参数量（非嵌入权重，±5%）、同 token 预算、配对验证窗、
多 seed 配对 bootstrap CI；synthetic 报告带 claim_eligible_real_corpus=false。

追平、差距，以及为什么仍是 SGC：
在合格的小规模口径下优于同预算 RoPE Transformer（当前主干 sgc + sgc_u_* 统一档），
但优势有明确边界：**128k 预算档显著劣于**、独立 paper 语料档方向偏输且统计不可分
（见 docs/ALL_GATES_UNIFIED.md §1.5）；sgc-h 单召回通路未追平；
规模化质量与定理级能力仍有明确差距；主干仍然叫 SGC，是因为 sgc-h 只是 SGC 的一个子类。
首张过全部闸门的真实语料等预算表见 docs/FIRST_FULL_GATE_TABLE.md：
「6 语种 UD 树库 char 词表、3 seeds、64k ...」<truncated> —— 表体截断，不猜。
