# 局部上下文哈希旁路 × LM 建模表达力：另辟蹊径、保证便宜（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/CONTEXT_HASH_DUAL.json`、
> `docs/CONTEXT_HASH_BUDGET.json`、`docs/CONTEXT_HASH_PROBE.json`、
> `docs/CONTEXT_HASH_FORMAL.json`、`docs/CONTEXT_HASH.json`、
> `docs/CONTEXT_HASH_REPORT.md`。

## 0. 为什么这是"像 sgc-h 一样"的空格

`sgc-h` 的方法论是：**不改核，另加一条确定性旁路，补上 LTI 谱卷积
结构上做不到的东西**（内容寻址召回），原地融入唯一主名、缺省逐位不变、
两台各自成立不冲抵。

本台把同一模板对准**LM 建模表达能力**（用户指定的攻坚轴），
补的是另一半缺口：

- 前几轮的硬发现：「char 口径下训练越充分、序列越长 mamba 反超越多」
  被证明是**词表口径特性**；SGC 的**平滑历史统计对稠密语义 token 够用、
  对字符级局部统计不够**。
- LTI 低通核 + 内容门控输入擅长全局平滑统计，结构上没有
  **局部 token 组合的精确身份**（bigram/trigram 的条件统计）。
- 上一台 `SELECTIVE_ADDR` 的 logits 直通路拿到四档最佳
  bpc128（4.5337 vs native 4.7126），间接说明「精确旁路 + 直接注入
  输出分布」确实补了 LM 建模，但它补的不是长程依赖
  （excess 三 seed CI 全跨 0）。

**本台另辟的蹊径**：把确定性旁路的地址从「语义标记」换成
**局部上下文 n-gram 的冻结整数哈希**，并让它在**每个位置**直接注入
logits（不是只在查询标记处），专门承载局部组合统计。
这不是调旋钮、不是加归一化路由、不是改核，是**再开一条原生通路**。

融的理念（随便融、但不复制代码/权重/读数）：
EasyCore 的「标记感知地址 / 最后一次硬覆盖 / 可微槽内容 /
单槽读出 / 显查询标记直通路」+ 其 `contracts/`+`evidence/`
判定纪律（安慰剂、负控、Holm、产物前固定）+
其**便宜双账本**精神（静态权重账 / 动态状态字节账分开核）。

## 1. 不可破的两条底线

**纯度**（README §1.1 / §9）：核 ρ/θ 仍常数 ⇒ LTI；
无 Q/K/V 三投影、无 softmax 成对打分矩阵、
**无跨槽归一化权重**（单槽 one-hot gather 的固定维向量直接注入）、
无 RoPE / 位置表、无随 L 增长 KV；旁路状态输入依赖写入本就是
sgc-h 已论证的合规形态（纯度分界是「核仍时不变」，不是「所有状态 LTI」）。

**便宜**（本台硬判据，不是口号）：
- **静态权重账**：零新增可学参数／算子，三臂 `make_params` 参数账
  逐位一致；旁路只复用既有嵌入切片 `E[:, :H]`。
- **动态状态账**：旁路 `J·H·4 = 2048` B，与 L 无关，
  且 ≤ 既有 sgc 哈希旁路预算 16,512 B（TOTAL_FAIR 登记值）。
- **每步成本**：无 Python 逐步循环（向量化 cum），
  原生 FFT/Toeplitz 训练路径保持启用（T6 加速不退化），
  每步 wall 相对 native 增幅 ≤ 10%。

零新增参数、零新增算子、默认关逐位不变。

## 2. 预注册档位（四档全列，不挑档）

基础 `rho_ladder_bench.cfg_for()`（s64 / arch_v4 / Toeplitz FFT、
200 步、lr 1e-3、3 seeds），与既有 keyed/冷存/寻址台同源。

| 档 | 开关 |
|---|---|
| `native` | 全关（对照） |
| `addr` | `sgc_selective_addr=True`（上轮 bpc winner 作对照） |
| `ctxhash` | `sgc_context_hash=True`（主攻） |
| `ctxhash_addr` | 两者叠加（消融，是否需并存） |

另跑**同算力三臂对照**（`sgc/native`、`sgc/ctxhash`、`mamba`、`transformer`），
步数由产物前 20 步探测按 `docs/CONTEXT_HASH_BUDGET.json` 固定
（沿用 TOTAL_FAIR 的同算力定义，不事后改），三臂各 3 seeds 真训。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **Q0** | 契约：默认关逐位不变 / gradcheck / 严格因果 / FFT-逐步对偶 / 参数账三臂一致 / AST 纯度 / 零新增参数算子 / 状态与 L 无关 | 纯度守住 |
| **Q1** | **便宜**：旁路状态 2048 B 且与 L 无关、≤ 16,512 B 预算；静态参数账与 native 逐位相同；每步 wall ≤ native×1.10；三臂同算力步数产物前固定 | 便宜底线 |
| **Q2** | **LM 建模主判据**：`ctxhash − native` 三 seed 逐窗配对 bpc CI95 **上界 < 0**（36 窗/seed） | 真的补上了建模表达力 |
| **Q3** | **LM 真的学会**：`ctxhash` 的生成质量五判据（`beats_unigram` / `sampling_no_collapse` / `sampling_matches_corpus` / `learns_real_ngrams` / `teacher_forced_better_than_unigram`）全过；且采样 3-gram 命中相对 native 显著改善（配对 CI 下界 > 0） | 不是"loss 降了但学不会" |
| **Q4** | **赢所有的**：同算力下 `sgc/ctxhash − mamba` 与 `− transformer` 配对 CI95 **上界均 ≤ 0** | 用户要的"赢所有的"，如实判 |
| **Q5** | 纪律：四档全列 / 三 seed 各自 CI / winner 机械（bpc128 最小）/ 安慰剂（transformer 开关两档逐位相同）/ 负控（同 key 前缀替换 CI 跨 0）/ Holm 口径登记 / 不按结果改规则 | 不挑档 |

通关 = **Q0 ∧ Q1 ∧ Q2 ∧ Q3 ∧ Q4**。
任一不成立即如实登记 `DENIED`，**全部失败项列出**；
不得用单 seed、单档、bpc 单表改善、长度台、召回台、
既有 `SELECTIVE_ADDR`/`TOTAL_FAIR`/`DIFF_KEYED` 等台的有利读数
冲抵主判据。**Q2/Q3 成立只判"自身突破 + 真的学会"，
不等于 Q4 反超；Q4 是独立硬判据。**

## 4. 边界

- 已接受的先验不推翻：B1 可加分离 ⇒ 内容寻址不可达；
  B1.1 需成对匹配项；B4 保对偶 ⟺ 核静态；TC⁰ 边界；
  固定状态容量上界。本台靠**确定性局部上下文旁路**
  在纯度内补局部组合统计，不是把核改成 LTV。
- **EasyCore 的 18 seeds / 84 配对 / 71 赢 1 平 0 输 /
  FULL_WIN / 便宜双账本读数只作方法论背景，
  不转移、不冒充本仓实证**；本台自己跑、自己判。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底 /
  命中调制注入门 / 分段 LSH / 多尺度槽分区 / 读写解耦探针、
  ρ_t/θ_t 输入依赖、h_split 移植、已证伪的 evict / soft_gate /
  容量利用项、以及标为已证伪清单内的全部旋钮。
- 与 §1.1 冻结+ridge 召回台、`TOTAL_FAIR` / `SELECTIVE_ADDR` /
  `COLD_KEYED` / `EVICT_KEYED` / `SOFT_KEYED` / `DIFF_KEYED` /
  `KEYED_LM` / `CAPACITY_WIRING` / V1~V4 真训台
  **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台不冒充 GPU 实机实证；
  **名义 STE 如实登记**：地址硬路由梯度为 0，不宣称梯度学会「存到哪」。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
