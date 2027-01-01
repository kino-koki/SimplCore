# 冷存旁路 × 长程信号：攻 O(1) 状态信息通路瓶颈（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/COLD_KEYED_DUAL.json`、
> `docs/COLD_KEYED_PROBE.json`、`docs/COLD_KEYED_FORMAL.json`、
> `docs/COLD_KEYED.json`、`docs/COLD_KEYED_REPORT.md`。

## 0. 为什么是这个区制

`docs/KEYED_LM.json` 的预注册诊断分支已触发：**G0 成立而 G1 不成立 ⇒
确证 O(1) 常驻状态的信息通路是架构级瓶颈，非语料/优化借口**。
`docs/CAPACITY_WIRING.json` 又证明"把已有门控自由度用起来"的容量项
（C1/C2 均 False）补不上这个缺口。

README §1.1 同时给出架构**自己的赢面**：哈希定容表旁路在冻结+ridge
联想召回台 EM 0.980；§6 说明"按内容取址"必须另加一条通路，SGC 的
三条时不变卷积没有成对打分。keyed 语料的依赖恰好就是
「前缀 key → trigger 后 value」的精确绑定形式。

所以本台按「像当时 sgc-h-long 一样」的模板**只做一件事**：不改核、
不新增算子、原地复用唯一主名下**已存在**的冷存查询元数据旁路
（`sgc_cold_store` / `sgc_cold_inject`，冻结 LSH 定容表 + 零参数读出/注入
通道），在端到端梯度真训的 keyed 语料上检验它能否把 O(1) 谱态缺失的
长程信息通路补上。这是把架构自己的赢面接到被确证的瓶颈轴上，
**不是搜新旋钮**。

## 1. 不可破的契约

- 冷存旁路已在 `production_train_bench.py` 两条路径（FFT 与逐步）原生实现，
  冻结 LSH 位码 / 确定性桶号 / 定容表 / 严格逐槽，状态与 L 无关；
  **零新增参数、零新增算子、零新增文件级架构**。
- 不开时逐位不变（默认全关）；核的 ρ/θ 仍常数 ⇒ LTI，不越 Mamba 的
  LTV 分界；无 QKV / 无 softmax 成对打分 / 无跨槽归一化权重 /
  无 RoPE / 无随 L 增长 KV。
- **参数账三臂一致**由 `make_params` 同 seed 同形状派生保证；本台只跑
  sgc 臂的 A/B 与 1-seed 可判定性先验，**不宣称跨臂公平反超**。
- `sgc_cold_*` 是 sgc 专属结构先验，mamba/transformer 无对应轴 ⇒
  **如实登记该不对称存在、不宣称消除**；公平性只由 H3 契约保证。

## 2. 语料与判据来源

`keyed_lm_bench.KeyedCorpus`（V=62、K=8、key 严格均衡、trigger=K、
`value=K+1+key`、周期 4）。`docs/KEYED_LM_DUAL.json` 已证：trigger 后
value 的 bigram 分布极差 0.0、换前缀的 bigram 变化 3.66e-4、
key↔value ground truth 可复算 ⇒ **局部统计解释不了前缀敏感性**。

核心判据仍是 `longctx_lm_bench.context_sensitivity` 的 `excess`
（换前缀即换 key、目标区 token 不变，逐窗配对 bootstrap）。
**语料不是自然语言，只判定机制，不进 ICML 主表**。

## 3. 预注册档位（全列出，不扫系数、不按结果挑档）

基础配置 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / gain l2 /
read_balance / gate_skip / fft_train / Toeplitz，200 步，lr 1e-3，3 seeds）。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `cold_read` | `sgc_cold_store=True`（读出侧） |
| `cold_inject` | `sgc_cold_inject=True`（注入侧） |
| `cold_both` | 两通道全开 |

系数一律用源码默认值，不扫 `sgc_cold_beta` / `sgc_cold_inject_beta`。
另跑 `transformer` 1 seed 作**本批判据可判定性先验**（不计入正式判据、
不与既有 keyed 台冲抵）。

## 4. 正式档

四档 × 3 seeds、每格 12 窗 × 3 = 36 配对窗；
L∈{128,256,512} 的 mean bpc 与 `bpc512 − bpc128` 全列出；
`excess(L=256)` 三 seed 各自 CI95 全列出。

## 5. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **H0** | 本批 `transformer` 1-seed `excess` CI95 下界 > 0 | 判据在本批测得到信号 |
| **H1** | `cold_both` 三 seed `excess` CI95 下界全 > 0 | 冷存旁路让 sgc 真学会长程内容 |
| **H2** | `cold_both − native` 的逐 seed `excess` 差，配对 CI95 下界 > 0 | 自身突破成立（非基线噪声） |
| **H3** | 默认关逐位不变 / 参数账一致 / 双路径对偶 / AST 纯度 / 零新增算子 | 契约守住 |
| **H4** | 四档全列 / 两表全列 / winner 机械 / 不按结果改规则 | 不挑档 |

通关 = **H0 ∧ H1 ∧ H2**。任一不成立即如实登记 `DENIED`，全部失败项列出；
**不得**用单档/单 seed、长度台或既有 keyed / 召回台的有利读数冲抵主判据。
**H1∧H2 成立也只判"自身突破"，不等于反超 mamba，不等于通用 LM 质量已证实。**

## 6. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；预设可能找不到，不靠换胜利轴包装成"已解决"。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/命中调制注入门/
  分段 LSH/多尺度槽分区/读写解耦探针、ρ_t/θ_t 输入依赖、h_split 移植。
- 与 §1.1 冻结+ridge 机制对照（联想召回 EM 0.980）、
  `KEYED_LM` / `CAPACITY_WIRING` / `RHO_LADDER` / `NATIVE_BREAKTHROUGH`
  / 公平仲裁 / 冷存攻坚 / 两轴攻坚 / V1~V4 真训台
  **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台为理念映射不冒充同形实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
