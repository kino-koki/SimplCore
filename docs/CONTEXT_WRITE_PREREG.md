# n-gram 哈希旁路写端注入区制：LM 建模表达力攻坚（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、
> 不得挑档、不得把不成立写成"趋势向好"**。
> 产物：`docs/CONTEXT_WRITE_DUAL.json`、`docs/CONTEXT_WRITE_BUDGET.json`、
> `docs/CONTEXT_WRITE_PROBE.json`、`docs/CONTEXT_WRITE_FORMAL.json`、
> `docs/CONTEXT_WRITE.json`、`docs/CONTEXT_WRITE_REPORT.md`。

## 0. 为什么换区制（上一台读数直接指向）

`CONTEXT_HASH` + `CONTEXT_HASH_SCALE` 两台端到端梯度真训均 `DENIED`：
四档 bpc128 几乎同值、6 seeds 配对 −0.0035 CI 跨 0、生成五判据 4/6。
诊断是**输出侧**（logits）额外特征被既有 LTI 核 + GLU FFN 的局部统计
能力覆盖，样本量已排除（6 seeds 仍平）。

用户档案里容量利用诊断给出另一半根因：**M 个阻尼振荡基的门控退回
均匀解、M 个基退化成一个有效核**；L2 空白格是「梯度学不了存到哪」，
但纯度内可做的是让**核的输入**携带局部组合身份。

**本台换区制，不加机制**：同一 n-gram 冻结整数地址 + 最后一次硬覆盖 +
可微槽内容 + 单槽 one-hot 读出，把固定维读出向量从**输出端**
改接到**内容门控输入**（LTI 核的输入），经既有 `L0.W1` 前 H 行切片
投影回 d 维。零新增参数/算子，核系数仍时不变常数 ⇒ LTI /
FFT-IIR 双形式对偶不破，与 Mamba 输入依赖状态转移（LTV）严格可分。

## 1. 不可破的两条底线

**纯度**（README §1.1 / §9）：核 ρ/θ 仍常数 ⇒ LTI；无 Q/K/V 三投影、
无 softmax 成对打分矩阵、**无跨槽归一化权重**（单槽 one-hot gather 的
固定维向量直接注入）、无 RoPE / 位置表、无随 L 增长 KV；
旁路状态输入依赖写入是 sgc-h 已论证的合规形态。
地址硬路由梯度为 0 ⇒ **名义 STE 如实登记**。

**保证便宜**（硬判据 W1，不是口号）：
- 静态权重账：零新增可学参数／算子，三臂 `make_params` 参数账逐位一致；
  投影矩阵是 `L0.W1[:H, :]` 既有切片；
- 动态状态账：旁路 `J·H·4 = 2048` B，与 L 无关，≤ 16,512 B 预算；
- 每步成本：无 Python 逐步循环，原生 FFT/Toeplitz 训练路径保持启用，
  每步 wall 相对 native 增幅 ≤ 10%；
- 同算力步数由产物前 20 步探测固定，不事后改。

零新增参数、零新增算子、默认关逐位不变。

## 2. 预注册档位（四档全列，不挑档）

基础 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / Toeplitz FFT、
200 步、lr 1e-3、3 seeds），与 `CONTEXT_HASH` 原台同源，
**系数一律不扫**（`beta=1.0` 为架构常数）。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `ctxlogit` | `sgc_context_hash=True`（原台主攻，作区制对照） |
| `ctxwrite` | `sgc_ctx_write=True`（主攻） |
| `ctxboth` | 两者（消融，是否需并存） |

另跑**同算力三臂对照**（`sgc/native`、`sgc/ctxwrite`、`mamba`、
`transformer`）：步数由产物前 20 步探测按
`docs/CONTEXT_WRITE_BUDGET.json` 固定，四臂各 3 seeds 真训。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **W0** | 契约：默认关逐位不变 / gradcheck / 严格因果 / FFT-逐步对偶 / 参数账三臂一致 / AST 纯度 / 零新增参数算子 / 状态与 L 无关 / 名义 STE | 纯度守住 |
| **W1** | **便宜**：状态 2048 B 且与 L 无关、≤16,512 B；静态参数账与 native 逐位相同；每步 wall ≤ native×1.10；同算力步数产物前固定 | 便宜底线 |
| **W2** | **LM 建模主判据**：`ctxwrite − native` 三 seed 逐窗配对 bpc(L128) CI95 **上界 < 0**（36 窗） | 换区制真的补上了建模表达力 |
| **W3** | **LM 真的学会**（用户核心痛点「看似 loss 降了但学不会」）：`ctxwrite` 生成质量五判据 3/3 seed 全过；采样 3-gram 命中 `ctxwrite−native` 配对 CI 下界 > 0；**前缀替换 `excess(L256)` 三 seed CI 下界均 > 0** | 不是口径错觉，O(1) 状态真携带可学习内容 |
| **W4** | **赢所有的**：同算力下 `sgc/ctxwrite − mamba` 与 `− transformer` 配对 CI95 **上界均 ≤ 0** | 用户要的"赢所有的"，如实判 |
| **W5** | 纪律：四档全列 / 三 seed 各自 CI / winner 机械（bpc128 最小）/ 安慰剂（transformer 开关两档逐位相同）/ 负控（native 前缀替换 CI 跨 0）/ Holm 口径登记 / 不按结果改规则 | 不挑档 |

通关 = **W0 ∧ W1 ∧ W2 ∧ W3 ∧ W4**。任一不成立即如实登记 `DENIED`，
**全部失败项列出**；不得用单 seed、单档、bpc 单表改善、长度台、
召回台、`CONTEXT_HASH` / `CONTEXT_HASH_SCALE` / `TOTAL_FAIR` /
`SELECTIVE_ADDR` 等既有台的有利读数冲抵主判据。
**W2/W3 成立只判"自身突破 + 真的学会"，不等于 W4 反超；
W4 是独立硬判据。**

## 4. 边界

- 已接受的先验不推翻：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对
  匹配项；B4 保对偶 ⟺ 核静态；TC⁰ 边界；固定状态容量上界。
  本台靠**确定性旁路接在写端**在纯度内补局部组合统计，
  不是把核改成 LTV。
- **EasyCore 的 18 seeds / 84 配对 / 71 赢 1 平 0 输 / FULL_WIN /
  便宜双账本读数只作方法论背景，不转移、不冒充本仓实证**；
  本台自己跑、自己判。上一台的「样本量坐实」形态已在本仓证伪，
  **本台不重跑扩 seeds**。
- 明确不重跑：`e2e_bpe_train.py` 所标注的 UNUSED_DIRECTION（BPE 轴）、
  读出侧输入依赖门、逐路可训门、乘性谱态兜底 / 命中调制注入门 /
  分段 LSH / 多尺度槽分区 / 读写解耦探针、ρ_t/θ_t 输入依赖、
  h_split 移植、已证伪的 evict / soft_gate / 容量利用项。
- 与既有全部台**各自成立、不得冲抵**；原台 `CONTEXT_HASH = DENIED`
  与 `CONTEXT_HASH_SCALE = DENIED` **不撤销**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步）；350m/1b/3b 未真训、
  标准 benchmark 空白、GPU/DCU 实机跑分空白；本环境无 torch ⇒
  `validate_imports.py` / `verify_pipeline.py` 未实跑。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
