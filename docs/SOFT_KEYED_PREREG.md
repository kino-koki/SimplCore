# 匹配判据/读出侧连续化 × 长程信号（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/SOFT_KEYED_DUAL.json`、
> `docs/SOFT_KEYED_PROBE.json`、`docs/SOFT_KEYED_FORMAL.json`、
> `docs/SOFT_KEYED.json`、`docs/SOFT_KEYED_REPORT.md`。

## 0. 区制：接续上一台被读数改指的方向

`docs/EVICT_KEYED.json` 判 DENIED（J1/J2 False），**表饱和假设被证伪**：
让定容表永远可写反而把承载 key→value 绑定的槽内容替换掉，
mean excess `cold_both 0.01079 → cold_evict 0.00569`，J2 配对 −0.0051
CI 全负；但 bpc128 更低（4.6530 < 4.6634）⇒ 又一次「看似 loss 降了
但根本学不会」。报告 §6 由此把方向**改指「匹配判据/读出侧」而非「表容量」**：

> 冻结 LSH 位码与 `cos>0.5` 硬判都不带梯度，与
> `docs/WIRING_PROBE.json` 登记的名义 STE 同源；
> **本台未验证该因果，只登记为下一台预注册假设，不解释成已解决。**

本台就是对这条假设做**可证伪检验**：不换胜利轴、不搜新旋钮、
不叠加已证伪的淘汰机制，把 README §1.1 五项机制第 1 条
（严格逐槽校验门 `sigmoid(gain·(dot/√t − 0.5/√t))`，gain=12）
从**写入判据**搬到**读出侧作为连续乘子**，把硬匹配的槽内容
按匹配度压掉、只让高匹配槽放行，看三 seed 的 `excess` CI 下界能否全正。

**诚实前置**：冷存表整体是冻结特征通路（`xp.data` 进 `_cold_meta_vectorized`），
位码 STE 受整数桶号截断为**名义**（`WIRING_PROBE.json` 已登记）。
本台检验的是「读出侧匹配的连续化能否让固定维注入更贴切」，
**不是**「梯度学会路由到哪个槽」；不宣称解决 L2 的可微性缺口。
这与 README §1.1「哈希读出始终是一个固定维向量直接注入」一致。

## 1. 不可破的契约

- **零新增参数、零新增算子、零新增架构文件**：门 `g` 是
  `sigmoid(gain·(cos−0.5))` 的**单槽标量**，gain 取源码默认 12.0 不扫；
  无 QKV / 无 softmax 成对打分矩阵 / **无跨槽归一化权重**
  （`g` 只依赖当前 query 与那一个槽的内容，不在槽维做归一化）/ 无 RoPE /
  无随 L 增长 KV / 无新增可学权重。
- 读侧仍单槽 gather；`g` 同乘 `f2` 与 `cold_vec`，即
  `cold_vec = g·(v@F)`、`f2 = g·cos`；写规则**不改**，
  仍是默认 insert-if-absent（四档均**不含** `sgc_cold_evict`）。
- 核的 ρ/θ 仍常数 ⇒ LTI，不越 Mamba 的 LTV 分界；严格因果不变。
- 默认 `sgc_cold_soft_gate=False` ⇒ **逐位回到 `COLD_KEYED` 的
  insert-if-absent 读出**，既有 10.8× 读数可复现。
- 向量化（scatter-min + gather）与逐步流式 B×S 两条独立实现
  **逐位对偶**由 dual 自证，不是同一函数代跑。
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
| `cold_soft` | 上两通道 + `sgc_cold_soft_gate=True`（主攻） |
| `cold_soft_read` | 仅 `sgc_cold_store=True` + `sgc_cold_soft_gate=True`（消融：两通道是否仍必要） |

另跑 `transformer` 1 seed 作**本批判据可判定性先验**（不计入正式判据、
不与既有 keyed 台冲抵）。gain=12.0 固定不扫。

## 3. 正式档

四档 × 3 seeds、每格 12 窗 × 3 = 36 配对窗；
L∈{128,256,512} 的 mean bpc 与 `bpc512 − bpc128` 全列出；
`excess(L=256)` 三 seed 各自 CI95 全列出。

## 4. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **K0** | 本批 `transformer` 1-seed `excess` CI95 下界 > 0 | 判据在本批测得到信号 |
| **K1** | `cold_soft` 三 seed `excess` CI95 下界**全 > 0** | 匹配连续化消除 2/3→3/3 的最后一档塌陷（上轮 J1/H1 失败点） |
| **K2** | `cold_soft − cold_both` 逐 seed `excess` 差，配对 CI95 下界 > 0 | 相对上轮 winner 真突破 |
| **K3** | 默认关逐位不变 / 参数账一致 / 双路径对偶 / 向量化 vs 流式逐位对偶 / FFT vs 逐步 / AST 纯度 / 零新增算子 | 契约守住 |
| **K4** | 四档全列 / 两表全列 / winner 机械 / 不按结果改规则 | 不挑档 |

另报 `cold_soft − native` 逐 seed 配对差（与上轮 H2 可比，不计入通关）。

通关 = **K0 ∧ K1 ∧ K2**。任一不成立即如实登记 `DENIED`，全部失败项列出；
**不得**用单档/单 seed、长度台、bpc 改善或既有 keyed / 冷存 / 表饱和 /
召回台的有利读数冲抵主判据。**K1∧K2 成立也只判"自身突破"，
不等于反超 mamba，不等于通用 LM 质量已证实。**

## 5. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；预设可能找不到，不靠换胜利轴包装成"已解决"。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/命中调制注入门/
  分段 LSH/多尺度槽分区/读写解耦探针、ρ_t/θ_t 输入依赖、h_split 移植、
  `sgc_cold_evict`（上轮已证伪）。
- 与 §1.1 冻结+ridge 机制对照（召回 EM 0.980）、
  `KEYED_LM` / `CAPACITY_WIRING` / `COLD_KEYED` / `EVICT_KEYED` /
  `RHO_LADDER` / `NATIVE_BREAKTHROUGH` / 公平仲裁 / 冷存攻坚 /
  两轴攻坚 / V1~V4 真训台 **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台为理念映射不冒充同形实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
