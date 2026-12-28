# README 完整页面 v4 对账输入（用户 2026-12-28 提供的完整渲染页）

来源：https://github.com/kino-koki/SimplCore 完整页面 + README 全文渲染。
与 README_SNAPSHOT.md(v1) / README_PAGE_V2.md(v2) / README_FULL_V3.md(v3) 合用。
本文件只登记 **v1–v3 未覆盖的精确数值与命令/字段口径**；逐字保留关键句，
`<truncated>` 处不猜、不补，SKIP 不记 FAIL。历史结论不改写。

## N. §1.1 两条可复现实证线（纯 numpy、无 torch、同预算、3 seeds、配对 bootstrap CI）
脚本：scripts/real_corpus_sgc_bench.py / scripts/longctx_sgc_bench.py
报告：docs/REAL_CORPUS_LONGCONTEXT_REPORT.md / docs/SGC_H_LONGCONTEXT_REPORT.md

### N1 真实语料建模 + 长度外推
- 平均 held-out bpc **6.4164** vs mamba **6.4499** / RoPE attention **6.5225**
- 对 attention 逐窗配对差 **−0.1061**、CI95 **[−0.1070, −0.1052]**、**648/648** 窗赢
- 对 mamba **−0.0336**、CI95 **[−0.0343, −0.0329]**、**648/648** 窗赢
  （此前为 **+0.0314**、**0/648** 赢）
- 训练 L=256 外推到 4096 对 mamba 仍 **−0.0366**、**72/72** 窗赢
- 独立补测 8192 档 **6.4129**、对 mamba **−0.0364**、**72/72** 赢
  （docs/LONGCONTEXT_EXTRAP_PROBE.json）
- L=4096 状态 **15,968 B** vs attention **1,048,576 B**（**65.7×**，8192 档 **131×**），
  前者与 L 无关、后者随 L 线性增长

### N2 联想召回（v1–v3 完全未对账的新项）
- 超过历史 sgc-h 别名：平均 EM **0.620** vs **0.593**
- 配对差 **+0.0272**、CI95 **[+0.0081, +0.0486]**
- 对 sgc 与 mamba 各 **24/24** 档赢

### N3 旋钮两台与证伪读数
| 旋钮 | 真实语料建模台 | 联想召回台 |
|---|---|---|
| sgc_blend | 0.1 | 0 |
| local_read_k / local_read_gain | 4 / 4 | 0 / 0 |
| pole_bank_gain | 24 | 0 |

- 谱态融合在召回台取 0.1 会使相对 sgc-h 的差从 **+0.056** 掉到 **−0.090**（已证伪）
- 局部卷积在召回台启用掉到 **−0.35**、实极点基组启用掉到 **−0.389**（均已证伪）
- 失败配置全部登记在 docs/SGC_H_LONGCONTEXT_SEARCH.md，不删不藏

### N4 诚实边界 / us-per-token 序列（v1–v3 只对了点值）
- CPU 纯 numpy 逐步循环下 us/token 常数大于 mamba（**120.9 vs 25.4**）
- 但 us/token 与状态随 L 恒定（**108.7@128 → 109.9@2048**、**15,968 B 五档恒定**）
- attention 则从 **2.4@128** 涨到 **21.4@2048**、**8192 档到 85.3**
  ⇒ O(1) 渐近性质不变，常数上涨来自小数组开销而非复杂度
- 固定状态负载超 O(d) 饱和与 1M token 单层精确检索 SNR<1 仍是定理级边界
- 云端 docs/REAL_CORPUS_PREREG.md 的 sgc-h 判输、ALL_GATES_UNIFIED.md 96k/128k 反例、
  FIX_GAIN.md 的 lr 翻盘口径全部不变、各自成立
- mixer="sgc" 在 ALL_GATES_UNIFIED.md 里承载的是 sgc_u_* 统一档真训读数，
  与本节机制对照是不同口径，不得互相冲抵
- 本环境无 torch / 无 GPU，validate_imports.py、全量 pytest、verify_pipeline.py 未运行

## O. §2 自检项数
- python scripts/validate_imports.py # **8 项**独立架构自检，全 PASS 才算可用
- 自检内容：核心包导入 → 子包导入 → configs/**/*.yaml 全部 validate() →
  前向/反向+梯度 → 严格因果 → 纯度三层 → FFT/IIR 双形式对偶 → 5 步训练 loss 下降
  （**8 小项**）
- 全流程自检 scripts/verify_pipeline.py 共 **14 项**：算子层 **5** 项（分块 / 流式 /
  因果 / 状态恒定 / ckpt 往返）无需备料；教师侧 **5** 项需要 runs/ts/ms/best.pt；
  语料侧 **4** 项需要 data/ts.txt → data/processed/ts，两样都不入库
- 缺料记 SKIP、不记 FAIL；--quick（**5 项通过 + 2 项跳过**，约 6 秒）
- docs/MERGE_2026-12-11.md：云端与本地两条线的合并取舍

## P. §4 训练目录与规模
- python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
- 产物 *.bin + index.json + vocab.json；字符词表用私用区哨兵做 EOS
- python -m simplcore.core.train --config configs/ci/tiny.yaml \
   --data-dir data/processed/demo --seq-len 512 \
   --max-steps 200 --micro-batch 4 --eval-every 20 --out-dir runs/demo
- 模型规模只由 configs/**/*.yaml 决定；历史档位 tuan-1b / tuan-2b / tuan-30m …
  只读别名对应 configs/legacy/<name>.yaml（数值从旧表机械导出，逐位相同）
- train: 段里的键是命令行默认值（命令行显式给出即覆盖）
- 参数账命令：python -m simplcore.core.model.config configs/pretrain/general-1b.yaml
- 配方与预算推导见 docs/CONFIGS.md、docs/TRAINING.md
- 三份配方在本机（**2 vCPU / 3 GB / 无 GPU**）没有真的训过

## Q. §5 推荐配方（完整句）
新训练推荐配方：**sgc_init_mode=linear**（cond≈1.04、秩满）+
**sgc_kernel_norm=analytic_l2**（消除注入幅度随长度漂移）+ **num_bases=32**。
退役轴冻结数值、守护测试、协议与源码快照见 atlas/legacy_mixers/。

## R. §6 协议补充读数
- 真源码实验室对照（**300 步 / 3 seeds / dim 64 / 2 层**）：mqar v64
  sgc-h **0.9974** 对归档 sgc-d **0.6198**；mqar_hard v128 **0.9805** 对 **0.2396**；
  precise_pointer **1.000** 对 **1.000**。**S=128 档为 0.963 / 0.954**
- 同时 L=4096 单步训练壁钟 **0.665s** 对 **2.238s**（**3.36×**）
- CPU 协议命令：--arms sgc,sgc-h,ref --pairs 4 --steps 120 --batch 32 --dim 64
  --layers 2 --seeds 1 --out /tmp/mqar.json
- 三条闸门（X-above-chance / X-param-budget / 参考臂必须有位置编码）见 docs/MQAR_PROTOCOL.md
- 高负载档（pairs=8 / filler=128 / vocab=128）覆写档三 seed 全崩到 **0.0189**
  （first **0.9655**）；判据/逐 seed 读数见 experiments/last_occurrence/；
  --hash-last-write 默认关
- 已归档 sgc-d（delta 规则矩阵状态，属线性 attention 谱系）与
  sgc-bind（字面 softmax + 定容 KV 槽）不再进主干注册表

## S. §7 命令与字段口径（判定器真机契约）
- equal_budget 的 CLI **没有 --config**（早期文档里的
  --config configs/ci/tiny.yaml 会报 unrecognized arguments），
  规模由 --preset 与 --sc-override 决定，--corpus 指向打包好的语料目录
- 完整复现命令：--preset small --baseline transformer --mode equal_token
  --tokens 64000 --seq-len 128 --corpus data/processed/demo
  7 个 --sc-override（mixer=sgc / vocab_size=64 / sgc_init_mode=linear /
  sgc_kernel_norm=analytic_l2 / sgc_u_trapezoid=true / sgc_u_phase=true /
  sgc_u_mimo_rank=4）--param-align --seeds 1234 1235 1236
  --out runs/eq_real_unified_3seeds.json
- 对照口径：同参数量（非嵌入权重，±5%）、同 token 预算、配对验证窗、
  多 seed 配对 bootstrap CI；synthetic 报告带 claim_eligible_real_corpus=false
- 真实语料全闸门结果与稳健性扫描见 docs/ALL_GATES_UNIFIED.md
- §1.5：128k 预算档显著劣于、独立 paper 语料档方向偏输且统计不可分
- 首张过全部闸门的等预算表 docs/FIRST_FULL_GATE_TABLE.md：
  「口径｜6 语种 UD 树库 char 词表、3 seeds、64k ...」<truncated> —— 表体仍截断，SKIP

## T. 页面元数据（与 E45/E91 交叉）
0 stars / 0 watching / 0 forks；Apache-2.0；1 Branch；0 Tags；12 Commits；
Latest commit **c7c8c56 · Dec 17, 2026** Fusion Bot
（chore(manifest): refresh SHA-256 entries for CHANGELOG and readiness …）
外链 github.com/kino-koki/SimplCore-Phase
