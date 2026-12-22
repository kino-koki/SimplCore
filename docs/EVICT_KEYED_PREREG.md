# 冷存表饱和攻坚：高频碰撞槽选择性淘汰 × 长程信号（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/EVICT_KEYED_DUAL.json`、
> `docs/EVICT_KEYED_PROBE.json`、`docs/EVICT_KEYED_FORMAL.json`、
> `docs/EVICT_KEYED.json`、`docs/EVICT_KEYED_REPORT.md`。

## 0. 区制：接续上一台被读数定位的攻坚点

`docs/COLD_KEYED.json` 判 DENIED（H1 False），但拿到首个端到端梯度真训
下 sgc 原生长程信息增益：mean excess `native 0.0010 → cold_both 0.01079`
（10.8×），H2 配对 +0.0098 CI 全正，**2/3 seed CI 下界全正**，
seed2 [−0.0090,+0.0126] 跨 0。报告 §6 已把下一台攻坚点定位为：

> `_cold_meta_vectorized` 沿用 insert-if-absent（首次写入、不淘汰），
> keyed 语料 L 最长 512、filler 密集 ⇒ 定容表被 filler 饱和、
> 真绑定写不进去；与 README §1.1「高频碰撞槽选择性淘汰」恰好对应。
> **只登记为预注册假设，未验证因果，不解释成已解决。**

本台就是对这条假设做**可证伪检验**：不换胜利轴、不搜新旋钮，
把 README §1.1 五项机制里**已存在但未接进冷存表的第二条**
（每槽 freq 标量、稀有真绑定 freq=1 永不淘汰、表永远可写、
破除 insert-if-absent 的表满饱和）原地移植进 `_cold_meta_vectorized` /
`_cold_meta_stream` 的写入规则，看 seed2 那类信号塌陷能否被消除、
三 seed 的 `excess` CI 下界能否全正。

## 1. 不可破的契约

- **零新增参数、零新增算子、零新增架构文件**：freq 是每槽一个**状态标量**
  (B,S)，与 L 无关，与既有定容表状态 O(S·CD) 同阶；写入/读出仍走
  scatter-min / gather 同族，无 QKV / 无 softmax 成对打分矩阵 /
  无跨槽归一化权重 / 无 RoPE / 无随 L 增长 KV。
- 核的 ρ/θ 仍常数 ⇒ LTI，不越 Mamba 的 LTV 分界；严格因果
  （读事件在写事件之前，写键 = 前驱桶、写值 = 当前码，沿用原规则）。
- 默认 `sgc_cold_evict=False` ⇒ **逐位回到上一台 insert-if-absent 实现**，
  既有读数可复现；读侧 `f2`（余弦元数据）与 `cold_vec = v @ F`
  **不改**，只改写入规则，避免引入新打分。
- 同 key 判据与 `LongContextHashMemory.check` 硬化同源：
  tag 单位化后 `sigmoid(gain·(dot/√td − 0.5/√td)) > 0.5` ⇔ `cos > 0.5`，
  不引入新的可学权重。
- 事件展平实现（按 (槽, t, kind) 排序、读先写后、单遍扫描）
  与逐步流式 B×S 向量化实现**逐位对偶**由 dual 自证，不是同一函数代跑。
- **参数账三臂一致**由 `make_params` 同 seed 同形状派生保证；本台只跑
  sgc 臂 A/B 与 1-seed 可判定性先验，**不宣称跨臂公平反超**。
  `sgc_cold_*` 是 sgc 专属结构先验，**如实登记不对称存在、不宣称消除**。

## 2. 写入规则（机理，非判据）

每槽状态 `(v, occ, freq)`；对写事件 `(t, z_t)` 命中槽 `K[b,t]`：

| 条件 | 动作 |
|---|---|
| 空槽 | 写入 `v=z_t`，`freq=1` |
| 同 key 复现（`cos(z_t,v)>0.5`） | 只加固 `freq += 1`，不动值 |
| 不同 key 碰撞 且 `freq ≥ θ` | **替换** `v=z_t`，`freq=1` |
| 其余 | 丢弃，`freq += 1` |

θ 与 gain 一律取源码默认值（2.0 / 12.0），**不扫系数**。
稀有真绑定 freq=1 永不淘汰、表永远可写 ⇒ 这是与
「last-occurrence 无差别覆写」（已证伪）不同的机制。

## 3. 预注册档位（全列出，不按结果挑档）

基础配置 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / gain l2 /
read_balance / gate_skip / fft_train / Toeplitz，200 步，lr 1e-3，3 seeds）；
语料 `keyed_lm_bench.KeyedCorpus`（V=62、K=8、trigger=K、value=K+1+key）。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `cold_both` | `sgc_cold_store=True, sgc_cold_inject=True`（上轮 winner 复现） |
| `cold_evict` | 上两通道 + `sgc_cold_evict=True` |
| `cold_read_evict` | 仅 `sgc_cold_store=True` + `sgc_cold_evict=True`（消融：两通道是否仍必要） |

另跑 `transformer` 1 seed 作**本批判据可判定性先验**（不计入正式判据、
不与既有 keyed 台冲抵）。

## 4. 正式档

四档 × 3 seeds、每格 12 窗 × 3 = 36 配对窗；
L∈{128,256,512} 的 mean bpc 与 `bpc512 − bpc128` 全列出；
`excess(L=256)` 三 seed 各自 CI95 全列出。

## 5. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **J0** | 本批 `transformer` 1-seed `excess` CI95 下界 > 0 | 判据在本批测得到信号 |
| **J1** | `cold_evict` 三 seed `excess` CI95 下界**全 > 0** | 表饱和假设成立且塌陷消除（上轮 H1 失败点） |
| **J2** | `cold_evict − cold_both` 逐 seed `excess` 差，配对 CI95 下界 > 0 | 淘汰机制相对上轮 winner 真突破 |
| **J3** | 默认关逐位不变 / 参数账一致 / 双路径对偶 / 事件展平 vs 流式逐位对偶 / AST 纯度 / 零新增算子 | 契约守住 |
| **J4** | 四档全列 / 两表全列 / winner 机械 / 不按结果改规则 | 不挑档 |

另报 `cold_evict − native` 逐 seed 配对差（与上轮 H2 可比，不计入通关）。

通关 = **J0 ∧ J1 ∧ J2**。任一不成立即如实登记 `DENIED`，全部失败项列出；
**不得**用单档/单 seed、长度台、bpc 改善或既有 keyed / 冷存 / 召回台的
有利读数冲抵主判据。**J1∧J2 成立也只判"自身突破"，不等于反超 mamba，
不等于通用 LM 质量已证实。**

## 6. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；预设可能找不到，不靠换胜利轴包装成"已解决"。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/命中调制注入门/
  分段 LSH/多尺度槽分区/读写解耦探针、ρ_t/θ_t 输入依赖、h_split 移植。
- 与 §1.1 冻结+ridge 机制对照（召回 EM 0.980）、
  `KEYED_LM` / `CAPACITY_WIRING` / `COLD_KEYED` / `RHO_LADDER` /
  `NATIVE_BREAKTHROUGH` / 公平仲裁 / 冷存攻坚 / 两轴攻坚 / V1~V4 真训台
  **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台为理念映射不冒充同形实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
