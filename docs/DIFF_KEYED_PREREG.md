# 可微冷存槽内容 × 长程信号：攻 L2 空白格（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/DIFF_KEYED_DUAL.json`、
> `docs/DIFF_KEYED_PROBE.json`、`docs/DIFF_KEYED_FORMAL.json`、
> `docs/DIFF_KEYED.json`、`docs/DIFF_KEYED_REPORT.md`。

## 0. 区制：接续三台合并诊断顶到台前的 L2 空白格

`docs/SOFT_KEYED.json` 判 DENIED（K1/K2 False），报告 §6 给出三台合并诊断：
`COLD_KEYED` 原样注入拿 10.8× 增益；`EVICT_KEYED` 证伪表容量假设；
`SOFT_KEYED` 证伪读出侧硬匹配连续化假设 ⇒ **在冻结特征通路下，
改表写入或读出匹配规则都只会损害，原样注入是本批最佳**。
由此把方向指向你最早指出的 L2 空白格：

> 梯度学不了「存到哪 / 何时存」……这是唯一「有原生实现 + 有纯度论证 +
> 未被扫过」的空白格。冷存表输入目前是 `xp.data`（冻结），位码 STE 受
> 整数桶号截断为名义。

本台对这条假设做**可证伪检验**：不换胜利轴、不搜新旋钮、不叠加已证伪的
`sgc_cold_evict` / `sgc_cold_soft_gate`，只把冷存表输入从冻结 `.data`
改接**可微张量**，让槽内容本身带梯度，看三 seed 的 `excess` CI 下界
能否从 2/3 补齐到 3/3。

## 1. 不可破的契约与诚实前置

- **零新增参数、零新增算子、零新增架构文件**：冻结 LSH 投影 F/R、
  位码、桶号、首次写入位置 `p`、写规则（insert-if-absent）全部**不改**；
  只把 `cold_vec = v @ F` 与 `f2 = cos(z_t, v)` 的**槽内容** `v = z[p]`
  从冻结 numpy 数组改造成挂在 `xp` 上的自定义 Tensor 节点，
  用解析梯度把 `cold_vec`/`f2` 的梯度 scatter-add 回 `xp`。
  无 QKV / 无 softmax 成对打分矩阵 / 无跨槽归一化权重 / 无 RoPE /
  无随 L 增长 KV / 无新增可学权重 / 无输入依赖状态转移（核 ρ/θ 仍常数 ⇒ LTI）。
- **名义 STE 如实登记**：桶号 J 与首次写入位置 `p` 仍由 `xp.data` 的
  sign 硬路由 + scatter-min 决定，**梯度为 0**；位码 STE 受整数桶号截断
  为名义，**不宣称梯度学会「存到哪 / 何时存」**。可微的只是
  「槽里存的**什么码**」经冻结 F 回投影与余弦元数据的解析梯度。
  这是 L2 空白格的**一半**，不冒充全部解决。
- 默认 `sgc_cold_diff=False` ⇒ **逐位回到 `COLD_KEYED` 的冻结读出**，
  既有 10.8× 读数可复现。
- 向量化（scatter-min + gather + 自定义解析梯度节点）与逐步流式 B×S
  两条独立实现**前向逐位对偶**由 dual 自证；解析梯度另做
  **有限差分 gradcheck**（路由未跳变档）。
- **参数账三臂一致**由 `make_params` 同 seed 同形状派生保证；本台只跑
  sgc 臂 A/B 与 1-seed 可判定性先验，**不宣称跨臂公平反超**。
  `sgc_cold_*` 是 sgc 专属结构先验，**如实登记不对称存在、不宣称消除**。

## 2. 预注册档位（全列出，不按结果挑档）

基础配置 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / gain l2 /
read_balance / gate_skip / fft_train / Toeplitz，200 步，lr 1e-3，3 seeds）；
语料 `keyed_lm_bench.KeyedCorpus`（V=62、K=8、trigger=K、value=K+1+key）。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `cold_both` | `sgc_cold_store=True, sgc_cold_inject=True`（`COLD_KEYED` winner 复现） |
| `cold_diff` | 上两通道 + `sgc_cold_diff=True`（主攻） |
| `cold_diff_read` | 仅 `sgc_cold_store=True` + `sgc_cold_diff=True`（消融：两通道是否仍必要） |

另跑 `transformer` 1 seed 作**本批判据可判定性先验**（不计入正式判据、
不与既有 keyed 台冲抵）。无新系数可扫。

## 3. 正式档

四档 × 3 seeds、每格 12 窗 × 3 = 36 配对窗；
L∈{128,256,512} 的 mean bpc 与 `bpc512 − bpc128` 全列出；
`excess(L=256)` 三 seed 各自 CI95 全列出。

## 4. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **L0** | 本批 `transformer` 1-seed `excess` CI95 下界 > 0 | 判据在本批测得到信号 |
| **L1** | `cold_diff` 三 seed `excess` CI95 下界**全 > 0** | 槽内容带梯度补齐 2/3→3/3 的最后一档塌陷 |
| **L2** | `cold_diff − cold_both` 逐 seed `excess` 差，配对 CI95 下界 > 0 | 相对上轮 winner 真突破 |
| **L3** | 默认关逐位不变 / 参数账一致 / 双路径前向对偶 / gradcheck / AST 纯度 / 零新增算子 / 名义 STE 如实登记 | 契约守住 |
| **L4** | 四档全列 / 两表全列 / winner 机械 / 不按结果改规则 | 不挑档 |

另报 `cold_diff − native` 逐 seed 配对差（与上轮 H2 可比，不计入通关）。

通关 = **L0 ∧ L1 ∧ L2**。任一不成立即如实登记 `DENIED`，全部失败项列出；
**不得**用单档/单 seed、长度台、bpc 改善或既有 keyed / 冷存 / 表饱和 /
匹配连续化 / 召回台的有利读数冲抵主判据。**L1∧L2 成立也只判"自身突破"，
且只判槽内容可微这一半，不等于反超 mamba，不等于通用 LM 质量已证实。**

## 5. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；预设可能找不到，不靠换胜利轴包装成"已解决"。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/命中调制注入门/
  分段 LSH/多尺度槽分区/读写解耦探针、ρ_t/θ_t 输入依赖、h_split 移植、
  `sgc_cold_evict`（已证伪）、`sgc_cold_soft_gate`（已证伪）。
- 与 §1.1 冻结+ridge 机制对照（召回 EM 0.980）、
  `KEYED_LM` / `CAPACITY_WIRING` / `COLD_KEYED` / `EVICT_KEYED` /
  `SOFT_KEYED` / `RHO_LADDER` / `NATIVE_BREAKTHROUGH` / 公平仲裁 /
  冷存攻坚 / 两轴攻坚 / V1~V4 真训台 **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台为理念映射不冒充同形实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
