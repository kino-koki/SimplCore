# 标记感知选择性寻址器 × 长程信号：借 EasyCore 合规区制（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/SELECTIVE_ADDR_DUAL.json`、
> `docs/SELECTIVE_ADDR_PROBE.json`、`docs/SELECTIVE_ADDR_FORMAL.json`、
> `docs/SELECTIVE_ADDR.json`、`docs/SELECTIVE_ADDR_REPORT.md`。

## 0. 区制：为什么这是"没扫过"且合规的一格

`docs/DIFF_KEYED_REPORT.md` 的四台合并诊断：表写入 / 读出匹配 /
槽内容可微三条原生杠杆系统性走完，**没有一个能补齐 2/3→3/3 的
excess**；并把下一台的合规边界写成「让路由真可微会引入跨槽归一化
权重、越 §1.1 纯度线，三约束下表达力缺口可能不存在解」。

本台借同用户名下 `kino-koki/EasyCore`（`easycore/core_sgc_lm3.py`、
`contracts/CONTRACT_Z.md`）在其自有 harness 上已验证的形态，
给出**不越纯度线的合规解**：不需要跨槽归一化权重，因为
**地址是语义标记硬映射、零碰撞**，梯度学「槽里存什么」就够了。

四条借来的理念（融理念，不复制其代码/权重/读数）：

1. **标记感知地址**（CONTRACT_Z 做法 A）：冻结 key 标记集合
   `0..K-1` 直接给 key 专属槽 0..K-1，其余符号取 `K+(x%(J-K))`。
   key 之间零碰撞、key 与 filler 零冲突；零参数查找、与 |V| 无关。
   这与本仓冷存表的冻结 LSH 位码 + 哈希表碰撞是**不同区制**。
2. **最后一次硬覆盖的状态银行**（EasyCore v3 `Z:(J,H)`）：
   写入地址取前一 token（严格因果），读出地址取当前 token，
   读出是 **one-hot 单槽 gather 的固定维向量直接注入**。
   与本仓 `insert-if-absent` 是不同写规则。
3. **可微写入内容**：槽里存的是内容门控输入的前 H 维（挂在训练
   图上、有解析梯度），不是冻结 `.data`；梯度 scatter-add 回 xp。
   硬路由地址本身仍不带梯度，**如实登记为名义 STE**，
   不宣称"梯度学会存到哪"。
4. **显式查询标记直通路**：`uk·(orr @ E[:, :H].T)` 直接加到 logits，
   精确绑定不经低通谱态（EasyCore `direct`）。

**纯度核对**：无 Q/K/V 三投影、无 softmax 成对打分矩阵、
**无跨槽归一化权重**（单槽 one-hot 取出、不在槽维归一化）、
无 RoPE / 位置表、无随 L 增长 KV；核 ρ/θ 仍常数 ⇒ LTI；
状态 `O(J·H)` 与 L 无关。符合 README §1.1，且正是其写明的
「O(1) 状态作为选择性寻址器 + sidecar 精确引用」。
**零新增可学参数、零新增算子**（beta 常数、uk 确定性标记、
`E[:, :H]` 复用已有嵌入切片）、默认关逐位不变。

## 1. 不可破的契约

- 默认 `sgc_selective_addr=False` ⇒ 逐位回到 `DIFF_KEYED` 基线。
- 三臂参数账 `make_params` 同 seed 同形状派生；本台只跑 sgc 臂 A/B
  与先验/安慰剂，**不宣称跨臂公平反超**。
- 语料 `keyed_lm_bench.KeyedCorpus`（V=62、K=8、trigger=8、
  value=9+key、period=4），与既有 keyed 台同源。
- 判据在产物前固定；四档全列、三 seed 各自 CI 全列、不挑档。
- 借 EasyCore 的判定纪律：**安慰剂轴**（把主臂换成 transformer
  自身）+ **负控轴**（相同 key 的前缀替换，excess 应 ≈ 0）
  + **Holm 校正**，防止"判定框架偏爱"或"泄漏"被包装成胜利。

## 2. 预注册档位（全列出）

基础配置 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / gain l2 /
read_balance / gate_skip / fft_train / Toeplitz，200 步，lr 1e-3，3 seeds）。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `cold_both` | `sgc_cold_store=True, sgc_cold_inject=True`（`COLD_KEYED` winner 复现） |
| `addr` | `sgc_selective_addr=True`（主攻） |
| `addr_cold` | `sgc_selective_addr=True` + 冷存两通道（消融：是否需叠加） |

另跑 `transformer` 1-seed 可判定性先验与 **安慰剂轴**（同判据套在
transformer 自身），各不计入正式判据、不与既有台冲抵。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **S0** | 契约：默认关逐位不变 / 参数账 / gradcheck / 严格因果 / FFT-逐步对偶 / AST 纯度 / 零新增参数算子 / 状态与 L 无关 | 纯度守住 |
| **S1** | `addr` 三 seed `excess(L=256)` CI95 下界**全 > 0** | 补齐 2/3→3/3 的最后一档（四台没过的） |
| **S2** | `addr − cold_both` 逐 seed excess 配对 CI95 下界 > 0 | 相对上轮 winner 真突破 |
| **S3** | 安慰剂轴 transformer 自身在**同一判定函数**下不出现 3/3 下界全正 | 不是框架偏爱 |
| **S4** | 负控轴（相同 key 前缀替换）`excess` CI95 跨 0 | 不是泄漏/统计假象 |
| **S5** | 四档全列 / 三 seed 各自 CI / winner 机械 / Holm 校正登记 / 不按结果改规则 | 不挑档 |

通关 = **S0 ∧ S1 ∧ S2 ∧ S3 ∧ S4**。任一不成立即如实登记 `DENIED`，
全部失败项列出；**不得**用单 seed、单档、bpc 改善、长度台、
既有 keyed / 冷存 / 表饱和 / 匹配连续化 / 可微槽内容 / 召回台
的有利读数冲抵主判据。**S1∧S2 成立也只判自身突破，
不等于反超 mamba，不等于通用 LM 质量已证实。**

## 4. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。
  本台**不推翻**这些：靠「语义标记硬映射 + sidecar 精确引用」
  在纯度内拿到精确绑定，不是把核改成 LTV。
- **EasyCore 的 18 seeds / 84 配对 / 71 赢 1 平 0 输 / FULL_WIN
  是其自有 harness 的读数，只作方法论背景，
  不转移、不冒充本仓实证**；本台自己跑、自己判。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/
  命中调制注入门/分段 LSH/多尺度槽分区/读写解耦探针、
  ρ_t/θ_t 输入依赖、h_split 移植、已证伪的 evict / soft_gate。
- 与 §1.1 冻结+ridge 机制对照（召回 EM 0.980）、
  `KEYED_LM` / `CAPACITY_WIRING` / `COLD_KEYED` / `EVICT_KEYED` /
  `SOFT_KEYED` / `DIFF_KEYED` / `TOTAL_FAIR` / `RHO_LADDER` /
  `NATIVE_BREAKTHROUGH` / 公平仲裁 / V1~V4 真训台
  **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台不冒充 GPU 实机实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
