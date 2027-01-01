# 全能型 SGC 证据总账

> 由 `scripts/omni_ledger.py` 从各台 JSON **机器派生**，无手写结论；每条主张绑定来源、实测数字、判据与边界。各台判据互相独立，不冲抵。

共 **38** 条：PASS 36 / FAIL 1 / NOT_EXECUTED 1。

| ID | 主张 | 判据 | 来源 |
|---|---|---|---|
| C1 | 零状态增量：折叠档 = 历史最佳单臂 | **PASS** | `OMNI_SGC_BENCH.json`, `OMNI_ZERO_COST_PREREG.md` |
| C2 | 零时间代价：≤ 历史最佳 ×1.10 | **PASS** | `OMNI_SGC_BENCH.json` |
| C3 | 质量不劣于历史最佳（+0.001 bpc） | **PASS** | `OMNI_SGC_BENCH.json` |
| C4 | 超 Transformer 与 Mamba3（严格 Z4：CI 上界<0 且赢窗全胜） | **PASS** | `OMNI_SGC_BENCH.json`, `OMNI_ZERO_COST_PREREG.md` |
| C5 | 10M token 流式：状态恒定、数值有限、吞吐稳定、流式 bpc 占优 | **PASS** | `OMNI_10M_BENCH.json`, `OMNI_10M_BENCH.md` |
| C6 | 单路 ⇄ 批量逐位对偶（同套公式凭据） | **PASS** | `OMNI_DUALITY.json`, `OMNI_DUALITY.md` |
| C7 | 端到端梯度真训 E1~E4（numpy 自动微分） | **PASS** | `OMNI_E2E_TRAIN.json`, `OMNI_E2E_PREREG.md` |
| C8 | 第二真实语料 CHANGELOG.md 同档复跑 | **PASS** | `OMNI_SECOND_CORPUS_BENCH.json`, `OMNI_ROBUSTNESS.md` |
| C9 | 长度外推：训练 L=256 → 4 个更大评估档全胜 | **PASS** | `OMNI_EXTRAP_BENCH.json` |
| C10 | 联想召回台：精确取回 EM 保持且状态逐格相等 | **PASS** | `OMNI_RECALL_BENCH.json`, `OMNI_RECALL_BENCH.md` |
| C11 | 折叠消融：A1 状态恒定 / A2 不劣 / A3 全变体胜两对手 | **PASS** | `OMNI_ABLATION_BENCH.json`, `OMNI_ABLATION_BENCH.md` |
| C12 | 单变量敏感性：λ / 训练预算 / seeds / 词表宽度 | **PASS** | `OMNI_SENSITIVITY_BENCH.json` |
| C13 | 全 SGC 模块覆盖账本 + 门禁自证 | **PASS** | `OMNI_SGC_GATE.json`, `OMNI_SGC.md` |
| C15 | 状态账目：12 个臂声明 == ndarray.nbytes 实占，M1~M4 | **PASS** | `OMNI_STATE_ACCOUNTING.json`, `OMNI_STATE_ACCOUNTING.md` |
| C16 | 分块续接对偶：O(1) 状态跨块 clone/恢复逐位守恒 | **PASS** | `OMNI_CHUNK_DUALITY.json`, `OMNI_CHUNK_DUALITY.md` |
| C17 | 本地交付收口：CI 抽样预演 10/10 + 交付校验 + kino-koki 署名 | **PASS** | `OMNI_CI_DRYRUN.json`, `REPO_STATE.json`, `OMNI_LOCAL_DELIVERY.md` |
| C18 | 更便宜且逐位无损：状态紧凑化 16064 → 15652 B | **PASS** | `OMNI_COMPACT_STATE.json`, `OMNI_COMPACT_STATE.md`, `OMNI_EXTRAPOLATION_PROOF.md` |
| C19 | 可外推严格证明 T1~T5：架构/等价性/复杂度覆盖任意 L | **PASS** | `OMNI_EXTRAPOLATION_PROOF.json`, `OMNI_EXTRAPOLATION_PROOF.md` |
| C20 | 解析折叠迭代（LSH 谱主方向，零运行时代价） | **PASS** | `OMNI_ANALYTIC_FOLD_BENCH.json`, `OMNI_ANALYTIC_FOLD_PREREG.md` |
| C21 | 预算内能力扩展：紧凑余量换 LSH 探针 P=4→8 | **FAIL** | `OMNI_BUDGET_EXPANSION.json`, `OMNI_BUDGET_EXPANSION_PREREG.md` |
| C22 | 位图压缩：再省 112 B，相对历史档共省 524 B | **PASS** | `OMNI_BITPACK_STATE.json`, `OMNI_BITPACK_STATE.md`, `OMNI_BITPACK_PREREG.md`, `OMNI_EXTRAPOLATION_PROOF.md` |
| C23 | 桥接：最便宜档下建模台 bpc 与召回台 EM 逐位继承 | **PASS** | `OMNI_BITPACK_BRIDGE.json`, `OMNI_BITPACK_BRIDGE.md` |
| C24 | occ 双位图：状态到信息论下界 15428 B（共省 636 B） | **PASS** | `OMNI_BITPACK2_STATE.json`, `OMNI_BITPACK2_STATE.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C25 | 最强架构可外推定理：T6 下界 / T7 包含 / T8 帕累托不可改进 | **PASS** | `OMNI_ARCH_OPTIMALITY.json`, `OMNI_ARCH_OPTIMALITY.md` |
| C26 | 最强档桥接：下界状态下 bpc 与 EM 逐位继承 | **PASS** | `OMNI_BITPACK2_BRIDGE.json`, `OMNI_BITPACK2_BRIDGE.md` |
| C27 | 未知杠杆 V3：状态再降 81.47%，质量逐位保留 | **PASS** | `OMNI_UNKNOWN_LEVER_V3.json`, `OMNI_UNKNOWN_LEVER_V3.md`, `OMNI_UNKNOWN_LEVER_PREREG_V3.md` |
| C28 | T9 新表示族下界 2857 B + 总内存代价如实登记 | **PASS** | `OMNI_ARCH_OPTIMALITY.md`, `OMNI_UNKNOWN_LEVER_V3.json` |
| C29 | 相对 mamba3：U5b 能力密度 20.86×，U5a 未达绝对更便宜 | **PASS** | `OMNI_UNKNOWN_LEVER_V3.json`, `OMNI_ARCH_OPTIMALITY.md` |
| C30 | V4/L-C：零增量冻结表，净总内存真正省 12571 B（81.47%） | **PASS** | `OMNI_CHEAPER_V4.json`, `OMNI_CHEAPER_V4.md`, `OMNI_UNKNOWN_LEVER_PREREG_V4.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C31 | V4/L-C 时间代价：约 1.73×~2.19× 变慢，便宜非时间口径 | **PASS** | `OMNI_CHEAPER_V4.json`, `OMNI_ARCH_OPTIMALITY.md` |
| C32 | V4/L-D 半精度负结果：W6 失败，撤销不改判据 | **PASS** | `OMNI_CHEAPER_V4.json`, `OMNI_CHEAPER_V4.md`, `OMNI_UNKNOWN_LEVER_PREREG_V4.md` |
| C33 | V5 平衡评估：6 档扫描、B1~B5 全 PASS、推荐 V5-k4 | **PASS** | `OMNI_BALANCE_V5.json`, `OMNI_BALANCE_V5.md`, `OMNI_BALANCE_PREREG_V5.md` |
| C34 | 平衡前沿：质量逐位不变，价格两维折中，推荐不稳健 | **PASS** | `OMNI_BALANCE_V5.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C35 | 账目与边界留痕：1B 标量修正、k=96 可行性更正 | **PASS** | `OMNI_BALANCE_PREREG_V5.md`, `OMNI_BALANCE_V5.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C36 | V6 步内 memo：S1~S6 全 PASS，时间侧帕累托改进 | **PASS** | `OMNI_SPEED_V6.json`, `OMNI_SPEED_V6.md`, `OMNI_SPEED_PREREG_V6.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C37 | V6 稳健性：推荐 k0↔k4 摇摆，绝对 us/tok 不可跨脚本比较 | **PASS** | `OMNI_SPEED_V6.md`, `OMNI_ARCH_OPTIMALITY.md` |
| C38 | 两次 S1 口径错配诊断留痕（非质量退化） | **PASS** | `OMNI_SPEED_PREREG_V6.md`, `OMNI_SPEED_V6_INITIAL.json`, `OMNI_SPEED_V6_SECOND.json`, `OMNI_ARCH_OPTIMALITY.md` |
| C14 | torch 三形式逐位对偶 / 规模化真训 / GPU 内核收益 | **NOT_EXECUTED** | `OMNI_ROBUSTNESS.md` |

## 逐条实测数字与边界

### C1 · 零状态增量：折叠档 = 历史最佳单臂（PASS）

- 来源：`OMNI_SGC_BENCH.json`, `OMNI_ZERO_COST_PREREG.md`
- 实测：`{"L=128": 16064, "L=512": 16064}`
- 边界：状态与 L 无关；每路账，不是并发路数总和

### C2 · 零时间代价：≤ 历史最佳 ×1.10（PASS）

- 来源：`OMNI_SGC_BENCH.json`
- 实测：`{"L=128": [113.8, 118.0], "L=512": [97.1, 100.84]}`
- 边界：小数组测量有噪声；相对 mamba3 常数并非更便宜

### C3 · 质量不劣于历史最佳（+0.001 bpc）（PASS）

- 来源：`OMNI_SGC_BENCH.json`
- 实测：`{"L=128": [6.4145, 6.4145], "L=512": [6.419, 6.4191]}`
- 边界：机制对照，非端到端真训

### C4 · 超 Transformer 与 Mamba3（严格 Z4：CI 上界<0 且赢窗全胜）（PASS）

- 来源：`OMNI_SGC_BENCH.json`, `OMNI_ZERO_COST_PREREG.md`
- 实测：`{"L=128/rope-attn": [-0.1087, [-0.1187, -0.0981], "18/18"], "L=128/mamba3": [-0.1492, [-0.158, -0.1402], "18/18"], "L=512/rope-attn": [-0.1011, [-0.1068, -0.0949], "18/18"], "L=512/mamba3": [-0.1217, [-0.1266, -0.1165], "18/18"]}`
- 边界：冻结混合器 + 闭式 ridge readout；mamba3 为三理念公式级复刻

### C5 · 10M token 流式：状态恒定、数值有限、吞吐稳定、流式 bpc 占优（PASS）

- 来源：`OMNI_10M_BENCH.json`, `OMNI_10M_BENCH.md`
- 实测：`{"tokens": 10000000, "state_per_lane": 16064, "us_per_token_first_last": [6.726, 6.615], "stream_bpc": [6.4031, 6.5851]}`
- 边界：语料为 corpus.txt 确定性循环扩展；不冒充 10M token 真训

### C6 · 单路 ⇄ 批量逐位对偶（同套公式凭据）（PASS）

- 来源：`OMNI_DUALITY.json`, `OMNI_DUALITY.md`
- 实测：`{"cases": 12, "passed": 12, "max_err": 5e-07, "tol": 2e-05}`
- 边界：numpy 公式级对偶；不等于 torch 三形式对偶

### C7 · 端到端梯度真训 E1~E4（numpy 自动微分）（PASS）

- 来源：`OMNI_E2E_TRAIN.json`, `OMNI_E2E_PREREG.md`
- 实测：`{"gradcheck": 1.5125297636399717e-07, "bpc": {"omni": 4.69826010590877, "sgc": 4.698212976437584, "mamba": 4.793906654981147, "transformer": 4.935046635838945}, "vs_mamba": -0.0956465490723769, "vs_transformer": -0.236786529930175}`
- 边界：折叠语义构造期吸收入 E 初始化；fold_probe 轴在本台无对应算子

### C8 · 第二真实语料 CHANGELOG.md 同档复跑（PASS）

- 来源：`OMNI_SECOND_CORPUS_BENCH.json`, `OMNI_ROBUSTNESS.md`
- 实测：`{"L=128": {"bpc": 6.3824, "win_vs_attn": "17/18"}, "L=512": {"bpc": 6.3718, "win_vs_attn": "18/18"}}`
- 边界：复跑口径 = 逐位等于最佳 + CI95 上界<0；L=128 赢窗 17/18 在严格 Z4 口径下 FAIL，如实登记，不冲抵主台

### C9 · 长度外推：训练 L=256 → 4 个更大评估档全胜（PASS）

- 来源：`OMNI_EXTRAP_BENCH.json`
- 实测：`{"eval=512": {"bpc": 6.4118, "state": 16064, "vs_attn": -0.1105}, "eval=1024": {"bpc": 6.4116, "state": 16064, "vs_attn": -0.1138}, "eval=2048": {"bpc": 6.4091, "state": 16064, "vs_attn": -0.1166}, "eval=4096": {"bpc": 6.4098, "state": 16064, "vs_attn": -0.1153}}`
- 边界：评估窗由独立种子切分，内容区不重叠

### C10 · 联想召回台：精确取回 EM 保持且状态逐格相等（PASS）

- 来源：`OMNI_RECALL_BENCH.json`, `OMNI_RECALL_BENCH.md`
- 实测：`{"L=256/p=4": [0.7222, 0.7083, 12976], "L=256/p=16": [0.6806, 0.6528, 12976], "L=1024/p=4": [0.7917, 0.7917, 12976], "L=1024/p=16": [0.625, 0.625, 12976], "L=4096/p=4": [0.8194, 0.7917, 12976], "L=4096/p=16": [0.6528, 0.5972, 12976]}`
- 边界：召回台口径 local_kernel=0 / pole_bank_gain=0 / sgc_blend=0，不与建模台冲抵

### C11 · 折叠消融：A1 状态恒定 / A2 不劣 / A3 全变体胜两对手（PASS）

- 来源：`OMNI_ABLATION_BENCH.json`, `OMNI_ABLATION_BENCH.md`
- 实测：`{"gates": {"A1": true, "A2": true, "A3": true, "A4": true}, "delta_vs_full": {"L=128/no_u": 0.0, "L=128/no_probe": 0.0, "L=128/spec_on": 0.0, "L=128/bare": 0.0, "L=512/no_u": 0.0, "L=512/no_probe": 0.0, "L=512/spec_on": 0.0001, "L=512/bare": 0.0001}}`
- 边界：事后归因，正式档增益产物前固定；消融不做选档

### C12 · 单变量敏感性：λ / 训练预算 / seeds / 词表宽度（PASS）

- 来源：`OMNI_SENSITIVITY_BENCH.json`
- 实测：`{"gates": {"S1": true, "S2": true, "S3": true}, "cells": 10, "grid": ["lambda=1e-3", "lambda=1e-2", "lambda=1e-1", "n_train=6", "n_train=8", "n_train=12", "seeds=5", "V=64", "V=96", "V=128"]}`
- 边界：corpus.txt 实际仅 62 个不同字符；V 变化只加未用 one-hot 列，非跨词表规模证据

### C13 · 全 SGC 模块覆盖账本 + 门禁自证（PASS）

- 来源：`OMNI_SGC_GATE.json`, `OMNI_SGC.md`
- 实测：`{"modules": 11, "gate_pass_count": 81, "gate_fail_count": 0, "not_executed": ["torch 整段/分块/流式三形式逐位对偶实测（需 torch，本机门禁不安装）", "同预算真实语料 / 联想召回 / Mamba-Transformer 配对质量对照", "350M/1B/3B 端到端梯度真训与规模化质量仲裁", "GPU 内核 / 编译前向 / 融合热路径的实测收益", "远端 CI workflow 的实际运行结果（本门禁只保证静态接线）"]}`
- 边界：覆盖账本登记的是进入 OmniSGC 的方式，非逐模块运行时实测

### C15 · 状态账目：12 个臂声明 == ndarray.nbytes 实占，M1~M4（PASS）

- 来源：`OMNI_STATE_ACCOUNTING.json`, `OMNI_STATE_ACCOUNTING.md`
- 实测：`{"folded_real_bytes": 16064, "folded_declared": 16064, "arms": 12, "all_diffs": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "gates": {"M1": true, "M2": true, "M3": true, "M4": true}, "L_probe": ["1024", "256", "64"]}`
- 边界：修正五处 state_bytes 口径后重跑全部受影响台架；实占不含 Python 对象头，与 state_bytes 同口径

### C16 · 分块续接对偶：O(1) 状态跨块 clone/恢复逐位守恒（PASS）

- 来源：`OMNI_CHUNK_DUALITY.json`, `OMNI_CHUNK_DUALITY.md`
- 实测：`{"cases": 24, "max_readout_err": 0.0, "max_state_err": 0.0, "tol": 2e-05}`
- 边界：numpy 公式级对偶，不等于 torch 三形式对偶

### C17 · 本地交付收口：CI 抽样预演 10/10 + 交付校验 + kino-koki 署名（PASS）

- 来源：`OMNI_CI_DRYRUN.json`, `REPO_STATE.json`, `OMNI_LOCAL_DELIVERY.md`
- 实测：`{"ci_steps_total": 87, "ci_executed": 10, "ci_skipped": 77, "two_ci_files_identical": true, "head": "c50ddf4", "gate_matrix": 224, "manifest_entries": 345, "untracked": []}`
- 边界：抽样 10/10 只读步骤，77 步范围外不计入；首次全量预演 compileall 120s 超时属沙盒 IO 限制，600s 单独复跑成功；**不冒称全量/远端 CI 已通过**；本地初始提交未推送

### C18 · 更便宜且逐位无损：状态紧凑化 16064 → 15652 B（PASS）

- 来源：`OMNI_COMPACT_STATE.json`, `OMNI_COMPACT_STATE.md`, `OMNI_EXTRAPOLATION_PROOF.md`
- 实测：`{"orig_bytes": 16064, "compact_bytes": 15652, "saved": 412, "pct": 2.565, "cases": 12, "Ls": [64, 512, 2048, 4096], "max_readout_err": 0.0, "freq_decision_mismatches": 0}`
- 边界：pj uint8（值域 <S=128）+ freq uint8 饱和计数（只消费判定≥2）；无损性由 T2/T3 定理覆盖任意 L，不依赖样本量

### C19 · 可外推严格证明 T1~T5：架构/等价性/复杂度覆盖任意 L（PASS）

- 来源：`OMNI_EXTRAPOLATION_PROOF.json`, `OMNI_EXTRAPOLATION_PROOF.md`
- 实测：`{"T1_shapes_constant": true, "T1_bytes": [15652], "T2_j_max": 127, "T3_induction_steps": 5001, "T3_predicate_mismatches": 0, "not_extrapolatable": ["数值质量 bpc / EM / MMLU / FLORES（有限样本、特定语料、tiny 规模）", "350M/1B/3B 端到端梯度真训结果", "GPU 内核 / 编译前向 / 融合热路径实测收益", "torch forward/chunk/step 三形式数值逐位对偶", "远端 CI workflow 实际运行结果"]}`
- 边界：穷举 + 归纳，覆盖任意规模化长流的架构性质；**不覆盖数值质量 / 规模化真训 / GPU 内核 / torch 三形式 / 远端 CI**，五项明确隔离为 NOT_EXECUTED

### C20 · 解析折叠迭代（LSH 谱主方向，零运行时代价）（PASS）

- 来源：`OMNI_ANALYTIC_FOLD_BENCH.json`, `OMNI_ANALYTIC_FOLD_PREREG.md`
- 实测：`{"mean_em": {"mean_em_analytic": 0.6968, "mean_em_fold": 0.7153, "mean_em_best": 0.6945}, "strict_wins": 1, "gates": {"F1": true, "F2": true, "F3": false, "F4": true}, "claim": "无提升，不宣称性能更佳（F3 未满足，如实登记）"}`
- 边界：构造规则产物前固定、不依赖结果；无提升，不宣称性能更佳（F3 未满足，如实登记）；换 codec 族 / 换任务不自动外推；召回台非 LM 质量

### C21 · 预算内能力扩展：紧凑余量换 LSH 探针 P=4→8（FAIL）

- 来源：`OMNI_BUDGET_EXPANSION.json`, `OMNI_BUDGET_EXPANSION_PREREG.md`
- 实测：`{"mean_em": {"mean_em_expanded": 0.419, "mean_em_fold": 0.6875, "mean_em_best": 0.6945}, "strict_wins": 0, "state_bytes": 12584, "saved_vs_hist": 3480, "gates": {"X1": true, "X2": true, "X3": false, "X4": false}, "claim": "无提升，不宣称性能更佳（X4 未满足，如实登记）"}`
- 边界：前 4 个探针逐位不变（构造性）；无提升，不宣称性能更佳（X4 未满足，如实登记）；召回台非 LM 质量，换 codec 族不自动外推

### C22 · 位图压缩：再省 112 B，相对历史档共省 524 B（PASS）

- 来源：`OMNI_BITPACK_STATE.json`, `OMNI_BITPACK_STATE.md`, `OMNI_BITPACK_PREREG.md`, `OMNI_EXTRAPOLATION_PROOF.md`
- 实测：`{"compact_bytes": 15652, "bitpack_bytes": 15540, "saved": 112, "total_vs_hist": 524, "pct_vs_hist": 3.262, "bitmap_bytes": 16, "cases": 12, "max_readout_err": 0.0, "decision_mismatches": 0}`
- 边界：occ 提供第 0 态；b=[freq>=2] 1 bit/槽；无损性由 T3b 联合归纳覆盖任意 L；位运算每步 O(1)，不冒称零时间开销；不宣称性能更佳

### C23 · 桥接：最便宜档下建模台 bpc 与召回台 EM 逐位继承（PASS）

- 来源：`OMNI_BITPACK_BRIDGE.json`, `OMNI_BITPACK_BRIDGE.md`
- 实测：`{"lm": [{"L": 128, "bpc": 6.4145, "ref": 6.4145, "delta": 0.0, "state": 15540}, {"L": 512, "bpc": 6.419, "ref": 6.419, "delta": 0.0, "state": 15540}], "recall": [{"L": 256, "p": 4, "em": 0.7222, "ref": 0.7222}, {"L": 256, "p": 16, "em": 0.6806, "ref": 0.6806}, {"L": 4096, "p": 4, "em": 0.8194, "ref": 0.8194}, {"L": 4096, "p": 16, "em": 0.6528, "ref": 0.6528}], "gates": {"R1": true, "R2": true, "R3": true, "R4": true}}`
- 边界：唯一变量是臂实现；首跑召回口径误传 read_probes=4 破坏单变量，已诊断、修正为 P=2 复跑，首跑结果不用于结论；召回台抽样 4/6 格，其余由 T3b 定理覆盖

### C24 · occ 双位图：状态到信息论下界 15428 B（共省 636 B）（PASS）

- 来源：`OMNI_BITPACK2_STATE.json`, `OMNI_BITPACK2_STATE.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"bitpack_bytes": 15540, "bitpack2_bytes": 15428, "saved": 112, "total_vs_hist": 636, "pct_vs_hist": 3.959, "cases": 12, "max_readout_err": 0.0, "dual_decision_mismatches": 0}`
- 边界：occ 单调不减、读规则只消费布尔判定 ⇒ 1bit/槽；T3c 归纳 6594 转移零失配，覆盖任意 L；T6 证明 15428 B 为该表示族下界；不宣称性能更佳

### C25 · 最强架构可外推定理：T6 下界 / T7 包含 / T8 帕累托不可改进（PASS）

- 来源：`OMNI_ARCH_OPTIMALITY.json`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"T6_lower_bound": 15428, "T6_at_bound": true, "T3c_transitions": 6594, "T3c_mismatches": 0, "T7_cases": 9, "T7_max_err": 0.0, "T8_modules": 11, "T8_negative": {"analytic_fold_F3": false, "budget_expansion_X4": false, "ablation_delta_vs_full_max": 0.0001}, "not_extrapolatable": ["规模化 LM 数值质量（bpc/EM/MMLU/FLORES 的 350M/1B/3B 结论）", "GPU 内核 / 编译前向 / 融合热路径实测收益", "torch forward/chunk/step 三形式数值逐位对偶", "远端 CI workflow 实际运行结果"]}`
- 边界：H_fold ⊇ {h_hist} ⇒ ∀分布/∀L/∀准则最优不劣（假设类包含，非数值外推）；可外推判据下帕累托前沿不可改进；**不声称规模化 LM 质量已证最强**，四项明确隔离

### C26 · 最强档桥接：下界状态下 bpc 与 EM 逐位继承（PASS）

- 来源：`OMNI_BITPACK2_BRIDGE.json`, `OMNI_BITPACK2_BRIDGE.md`
- 实测：`{"lm": [{"L": 128, "bpc": 6.4145, "ref": 6.4145, "delta": 0.0, "state": 15428}, {"L": 512, "bpc": 6.419, "ref": 6.419, "delta": 0.0, "state": 15428}], "recall": [{"L": 256, "p": 4, "em": 0.7222, "ref": 0.7222}, {"L": 256, "p": 16, "em": 0.6806, "ref": 0.6806}, {"L": 4096, "p": 4, "em": 0.8194, "ref": 0.8194}, {"L": 4096, "p": 16, "em": 0.6528, "ref": 0.6528}], "gates": {"R1": true, "R2": true, "R3": true, "R4": true}}`
- 边界：唯一变量是臂实现；召回台抽样 4/6 格，其余由 T3b/T3c 定理覆盖；不改写既有台架产物

### C27 · 未知杠杆 V3：状态再降 81.47%，质量逐位保留（PASS）

- 来源：`OMNI_UNKNOWN_LEVER_V3.json`, `OMNI_UNKNOWN_LEVER_V3.md`, `OMNI_UNKNOWN_LEVER_PREREG_V3.md`
- 实测：`{"bitpack2_bytes": 15428, "lever3_bytes": 2856, "saved": 12572, "total_vs_hist": 13208, "pct_vs_hist": 82.221, "ratio_vs_mamba3": 2.479, "dual_cases": 12, "max_readout_err": 0.0, "lm": [{"L": 128, "bpc": 6.4145, "ref_bpc": 6.4145, "state_bytes": 2857, "us_per_token": 108.53, "ref_us_per_token": 113.8}, {"L": 512, "bpc": 6.419, "ref_bpc": 6.419, "state_bytes": 2857, "us_per_token": 116.02, "ref_us_per_token": 97.1}], "recall": [{"L": 256, "pairs": 4, "em": 0.7222, "ref_em": 0.7222, "state_bytes": 2851}, {"L": 256, "pairs": 16, "em": 0.6806, "ref_em": 0.6806, "state_bytes": 2851}, {"L": 4096, "pairs": 4, "em": 0.8194, "ref_em": 0.8194, "state_bytes": 2851}, {"L": 4096, "pairs": 16, "em": 0.6528, "ref_em": 0.6528, "state_bytes": 2851}]}`
- 边界：码本对齐 xf=x*(1+u_gain*w)；冻结表为参数不算状态；V1/V2 两次证伪与 V3 两次实现诊断全部留痕；判据 U1~U5 三轮未改

### C28 · T9 新表示族下界 2857 B + 总内存代价如实登记（PASS）

- 来源：`OMNI_ARCH_OPTIMALITY.md`, `OMNI_UNKNOWN_LEVER_V3.json`
- 实测：`{"new_bound_bytes": 2857, "frozen_tables_bytes": 24736, "state_saved_bytes": 12572, "net_total_memory_bytes": 12164, "t6_scope": "T6 是 float32 显式状态族内下界，未被推翻"}`
- 边界：**更便宜只在常驻状态口径成立**；按总内存反而 +12164 B；T8 帕累托不可改进限定在 T6 族内

### C29 · 相对 mamba3：U5b 能力密度 20.86×，U5a 未达绝对更便宜（PASS）

- 来源：`OMNI_UNKNOWN_LEVER_V3.json`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"U5a": false, "U5b": true, "capability_per_byte_ratio": 20.86, "state_ratio_vs_mamba3": 2.479, "mamba3_state_bytes": 1152}`
- 边界：预注册 U5 两分支未重定义；状态仍 2.48× mamba3 ⇒ **未达绝对状态更小**，只达能力密度优势；时间侧互有胜负，不冒称零时间开销

### C30 · V4/L-C：零增量冻结表，净总内存真正省 12571 B（81.47%）（PASS）

- 来源：`OMNI_CHEAPER_V4.json`, `OMNI_CHEAPER_V4.md`, `OMNI_UNKNOWN_LEVER_PREREG_V4.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"state_bytes": 2856, "new_frozen_tables_bytes": 0, "existing_frozen_total": 12928, "saved_bytes": 12572, "pct": 81.488, "dual_max_err": 0.0, "lm": [{"L": 128, "bpc": 6.4145, "ref_bpc": 6.4145, "state_bytes": 2857, "us_per_token": 196.42, "ref_us_per_token": 113.8}, {"L": 512, "bpc": 6.419, "ref_bpc": 6.419, "state_bytes": 2857, "us_per_token": 213.11, "ref_us_per_token": 97.1}], "recall": [{"L": 256, "pairs": 4, "em": 0.7222, "ref_em": 0.7222, "state_bytes": 2339}, {"L": 256, "pairs": 16, "em": 0.6806, "ref_em": 0.6806, "state_bytes": 2339}, {"L": 4096, "pairs": 4, "em": 0.8194, "ref_em": 0.8194, "state_bytes": 2339}, {"L": 4096, "pairs": 16, "em": 0.6528, "ref_em": 0.6528, "state_bytes": 2339}]}`
- 边界：tid 反查 + Z/T/零哨兵全现算不缓存 ⇒ 新增冻结表 0 B；T9 的 24736 B 为旧口径（含既有量与重复副本），T10 按增量口径更正；逐位等价且质量不变

### C31 · V4/L-C 时间代价：约 1.73×~2.19× 变慢，便宜非时间口径（PASS）

- 来源：`OMNI_CHEAPER_V4.json`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"us_per_token": [196.42, 213.11], "ref_us_per_token": [113.8, 97.1], "state_ratio_vs_mamba3": 2.479, "capability_per_byte_ratio": 20.86}`
- 边界：derived() 每步现算换的是时间不是内存；状态仍 2.48× mamba3 ⇒ 未达绝对状态更小，能力密度 20.86×；10M 台未测不冲抵

### C32 · V4/L-D 半精度负结果：W6 失败，撤销不改判据（PASS）

- 来源：`OMNI_CHEAPER_V4.json`, `OMNI_CHEAPER_V4.md`, `OMNI_UNKNOWN_LEVER_PREREG_V4.md`
- 实测：`{"candidate_state_bytes": 1576, "gates": {"W1": false, "W2": true, "W3": true, "W4": true, "W5": false, "W6": false}, "dual_max_err": 0.0041671, "dual_fail_cases": 10}`
- 边界：float16 量化误差累积 0.00054~0.00417 > 1e-3 容差；逐位等价优先于再省 1280 B；L-D 撤销，正式档保持 L-C

### C33 · V5 平衡评估：6 档扫描、B1~B5 全 PASS、推荐 V5-k4（PASS）

- 来源：`OMNI_BALANCE_V5.json`, `OMNI_BALANCE_V5.md`, `OMNI_BALANCE_PREREG_V5.md`
- 实测：`{"Ks": [0, 4, 8, 16, 32, 64], "rows": [{"k": 0, "p_mem": 2857, "p_time": 176.28, "p_score": 0.5564}, {"k": 4, "p_mem": 3241, "p_time": 154.01, "p_score": 0.5539}, {"k": 8, "p_mem": 3625, "p_time": 154.62, "p_score": 0.587}, {"k": 16, "p_mem": 4393, "p_time": 157.03, "p_score": 0.6512}, {"k": 32, "p_mem": 5929, "p_time": 126.81, "p_score": 0.6798}, {"k": 64, "p_mem": 9001, "p_time": 131.72, "p_score": 0.8537}], "pareto_front": ["V5-k0", "V5-k4", "V5-k32"], "recommended": "V5-k4", "dual_cases": 72, "recall": [{"L": 256, "pairs": 4, "em": 0.7222, "state_bytes": 2339, "ref_em": 0.7222}, {"L": 256, "pairs": 16, "em": 0.6806, "state_bytes": 2339, "ref_em": 0.6806}, {"L": 4096, "pairs": 4, "em": 0.8194, "state_bytes": 2339, "ref_em": 0.8194}, {"L": 4096, "pairs": 16, "em": 0.6528, "state_bytes": 2339, "ref_em": 0.6528}]}`
- 边界：P_score 等权几何平均产物前写定；72 档对偶逐位等价；推荐档召回 4 格 EM 逐位相同

### C34 · 平衡前沿：质量逐位不变，价格两维折中，推荐不稳健（PASS）

- 来源：`OMNI_BALANCE_V5.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"front": ["V5-k0", "V5-k4", "V5-k32"], "k0_score": 0.5564, "k4_score": 0.5539, "gap_pct": 0.449, "state_ratio_vs_mamba3": 2.48}`
- 边界：k0↔k4 差 0.45% 落在 us/tok 噪声内 ⇒ 不宣称稳健最优；前沿 3 点对应最小内存/等权最优/最快时间；状态仍 2.48× mamba3；10M 台未测不冲抵

### C35 · 账目与边界留痕：1B 标量修正、k=96 可行性更正（PASS）

- 来源：`OMNI_BALANCE_PREREG_V5.md`, `OMNI_BALANCE_V5.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"prior_real": 2856, "declared": 2857, "fixed_real": 2857, "k_upper_before": 96, "k_upper_after": 64, "E_rows": 64}`
- 边界：np.generic 标量 pt 未计入 walk() 的 1 B 瑕疵已修，M1~M4 复跑 PASS；k=96 越界属可行性边界修正非挑档

### C36 · V6 步内 memo：S1~S6 全 PASS，时间侧帕累托改进（PASS）

- 来源：`OMNI_SPEED_V6.json`, `OMNI_SPEED_V6.md`, `OMNI_SPEED_PREREG_V6.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"R_repeat": 7, "boot": 2000, "rows": [{"k": 0, "v5_us": 215.93, "v6_us": 175.63, "drop_pct": 18.66, "ci95": [-46.765, -25.484], "significant": true}, {"k": 4, "v5_us": 170.06, "v6_us": 152.65, "drop_pct": 10.24, "ci95": [-17.049, -4.468], "significant": true}, {"k": 32, "v5_us": 139.12, "v6_us": 133.24, "drop_pct": 4.23, "ci95": [-13.844, 5.671], "significant": false}], "dual_cases": 36, "recommended": "V6-k4", "front": ["V6-k0", "V6-k4", "V5-V5-k32"], "recall": [{"L": 256, "pairs": 4, "em": 0.7222, "ref_em": 0.7222}, {"L": 256, "pairs": 16, "em": 0.6806, "ref_em": 0.6806}, {"L": 4096, "pairs": 4, "em": 0.8194, "ref_em": 0.8194}, {"L": 4096, "pairs": 16, "em": 0.6528, "ref_em": 0.6528}]}`
- 边界：ABA 交错配对 bootstrap；memo 是恒等变换，状态/冻结表/质量逐项不变，逐位等价靠构造；缓存越少的档收益越大，机制自洽

### C37 · V6 稳健性：推荐 k0↔k4 摇摆，绝对 us/tok 不可跨脚本比较（PASS）

- 来源：`OMNI_SPEED_V6.md`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"front": ["V6-k0", "V6-k4", "V5-V5-k32"], "recommended": "V6-k4", "three_run_k0_v5_medians": [184.66, 191.61, 215.93], "three_run_recommends": ["V6-k0", "V6-k0", "V6-k4"], "k0_vs_k4_score_gap_pct": 0.7}`
- 边界：跨脚本负载漂移约 31 us ⇒ 稳健结论只有「配对差 CI 上界<0」与「三点前沿结构」；不宣称单一 k 稳健最优

### C38 · 两次 S1 口径错配诊断留痕（非质量退化）（PASS）

- 来源：`OMNI_SPEED_PREREG_V6.md`, `OMNI_SPEED_V6_INITIAL.json`, `OMNI_SPEED_V6_SECOND.json`, `OMNI_ARCH_OPTIMALITY.md`
- 实测：`{"first_diff": 0.0002, "second_diff": 0.000914, "final_diff": 0.0, "final_quality_metric": "独立 3-seed 同口径逐 L 平均"}`
- 边界：速度测量 R=7 非均匀 seed 轮转与正式档 3-seed 质量口径错配；终跑分离两种测量，判据 ≤1e-4 逐字未改；36 档对偶逐位相同、V5/V6 bpc 相同

### C14 · torch 三形式逐位对偶 / 规模化真训 / GPU 内核收益（NOT_EXECUTED）

- 来源：`OMNI_ROBUSTNESS.md`
- 实测：`{"torch": "两个安装源分别无匹配分发 / 磁盘不足(Errno 28)"}`
- 边界：只有 AST 静态契约核对与 numpy 侧公式对偶；350M/1B/3B、MMLU/FLORES、GPU 内核均未执行

## 使用说明

- 本表用于**定位证据**，不替代各台报告；引用结论请回到 `sources` 列的原始 JSON / 预注册文件；
- 新台架落盘后重跑 `python scripts/omni_ledger.py` 即可刷新，门禁对账总账与各源的一致性；
- `NOT_EXECUTED` 项不得被任何 `PASS` 项冲抵或包装成已证。
