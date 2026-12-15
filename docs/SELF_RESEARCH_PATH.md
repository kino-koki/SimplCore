# 真正的自研路径：从借壳收回到架构内生

> **开门见山：严格 RSI 本轮没有达到，也不会用任何通过数冒充。**
> 主链仍是 112/112，**本轮新增主链通过数 = 0** —— 这是刻意的。用户说
> 「达到 RSI 再说」，在没达到之前，再漂亮的分数都只是中间态噪声。
> 本文件不报功，只回答两件事：**前面哪里不是自研**，以及**这条路真实
> 长什么样、走到哪一步会撞上定义性障碍**。

---

## 0 先认账：R46–R48 有一半证据是借壳的

外部输入，这个质疑成立。回看前几轮，证据链里混进了
**别人仓库的自研成果**：

| 借来的东西 | 出处 | 为什么不算自研 |
|---|---|---|
| 219/219 全量 COPY 权重字节一致 | `MiniCPM5-1B-TS2SC` | 是**别人模型**的权重文件，不是本仓架构跑出来的 |
| `y = T(x) + 1[master]·Σ s_f Δ_f` 开关法则 | 上游 `SWITCH_LAW.md` | 是**别人写的结构律**，本仓只做了引用与核对 |
| 「SMM 不是自发自进化 / 不是模型自己学会了记忆」 | 上游 `V10_3_SCOPED_DELIVERY.md` | 是**别人交付文档里的一手否定**，拿来当本仓判定的旁证 |
| 96 `self_attn` / 2.013 GiB / 0 外挂张量 | 上游 `model.safetensors.index.json` | 是**别人 attention teacher** 的元数据 |
| L3 policy 空间里的 `future_by_dist` 分数 | R46 验收脚本手写 | 是**人手填的合成探针分数**，不是系统内生量 |

这些材料用来做「边界审计」「防范畴夸大」是合格的；但把它们排成一列，
看起来像「自研路径的证据链」，就是借壳。**本轮起把它们从自研证据链里
剔除**：`docs/SELF_RESEARCH_VALIDATION.json` 的 A 组对新增模块做了
「零上游引用」的源码级断言，不是口头声明。

---

## 1 三分口径（此后不再混用）

| | 借壳 | **自研** | 严格 RSI |
|---|---|---|---|
| 证据来源 | 别人权重 / 文档 / 元数据 | **本仓架构自身跑出、可独立重算** | 自身改进机制被自身经验改变 |
| 可复现 | 依赖上游仓库 | **不读任何上游文件** | 需开放世界 + 独立验证器 |
| 改进对象 | 无（只做对照） | 冻结空间内的选择规则 | **改进器本身 / 权重 / 代码** |
| 收益 | 无 | **本轮实测：无外部收益** | 改进速度持续上升 |
| 本仓状态 | 已做，已剔除 | **M0/M1 已落地** | **NOT_ACHIEVED** |

一句话：**自研 ≠ 达到 RSI**。把这两件事分开，是这轮最想说清的。

---

## 2 自研的六条硬判据（写进代码，不是口号）

`simplcore/core/memory/endogenous_probe.py` 逐条对应：

1. **零上游依赖**：源码不出现上游仓库名 / 权重 / `self_attn` / `safetensors`；
   零 `torch` / `numpy` / `transformers`，纯标准库。
2. **内生状态方程**：本仓自研 SGC 的确定性 O(1) 递推
   `S_t = ρ·S_{t-1} + Σ_k c[k]·x[t-k]`，在 `GF(2**61-1)` 整数域上实现。
   不用 float / BLAS，逐位确定性由代数保证，跨平台可复现，与序列长无关。
3. **重要性只来自独立重算**：四类量（递推↔直接卷积交叉验证、状态确定性、
   零贡献、严格因果）全部由主干自己跑出。`endogenous_evidence()` 签名里
   **没有** `scores` / `confidence` / `weight` / `reward`；运行时注入
   `confidence=0.99` 直接 `TypeError`（治理 G2）。
4. **三套实现交叉逐位**：模块递推、模块直接卷积、验收脚本第三实现，
   循环结构互不相同，16/16 组合逐位一致 —— 不是同一段代码自我比对。
5. **改进依据不被历史存证污染**：`meta_update()` 的 table 全部现算，
   篡改 `history[0].evidence["verified_hits"]` 为 ±999999 后选择不变。
6. **可回滚**：指纹真比较、熔断、原子回滚；`CONFIG_SPACE` 冻结，
   运行时构造新配置被拒（治理 G1）。

验收 `scripts/validate_endogenous_path.py` **32/32，明确不接入主链**。
全绿的含义是「证据第一次不借壳、判定器有区分力」，**不是 RSI 有进展**。

---

## 3 本轮实测：换配置 ≠ 变强（最重要的一条）

内生闭环确实发生过一次真实替换（`K0_default → K3_wide`，依据是可独立
重算的响应指纹，不是配置名字典序），稳定后 `no_change=True`。但是：

```
verified_hits = [12, 12, 12, 12, 12, 12]
deltas        = [0, 0, 0, 0, 0]
```

**替换前后外部可验证断言命中数完全相同。** 报告把它登记为
「**无收益替换**」，不包装成改进。这正是离 RSI 的真实距离：能换，但没
变强；能持久，但没有加速；证据是自己的，但改进机制仍是固定人写规则。

首版还踩到两个自己抓过的同型毛病，已修：
- `K0` / `K1` 在前两拍代数上恰好相等（`3x₀+x₁`），只取 `s[:2]` 做指纹会碰撞 → 改全序列状态，四配置指纹两两不同；
- 按配置名字典序 `min()` 永远落在默认值 → 改按**主干自己跑出的响应指纹**选，才是数据驱动。

验收脚本自己还留过一处 `g.cfg.name == g.cfg.name` 恒真断言，也已修成
「不误回退 + 零 fuse 事件」的真判据。

---

## 4 M0–M4：自研路径的里程碑（可证伪，不许跳级宣称）

| 段 | 内容 | 可证伪验收 | 状态 |
|---|---|---|---|
| **M0** | 内生可验证量：因果 / 确定性 / 零贡献 / 独立重放 | 三套实现逐位一致 + 四类负例 | **已落地** |
| **M1** | 内生闭环：用内生断言计数替换选择、跨轮持久 | 真实替换 + `no_change` + 熔断 + 回滚 + **无收益登记** | **已落地** |
| **M2** | **独立验证器与改进器分离**（验证者 ≠ 被验证者），防奖励作弊 | 验证器被注入污染时改进必须被拒 | 未做 |
| **M3** | 自研主干自己的 **logits 逐位 oracle**（不用上游 1B） | `tobytes()` 逐位 + `torch.equal` + Δ≠0 时两臂不同 | 未做（沙盒无 torch / 无 2 GiB 磁盘） |
| **M4** | 改进器本身由数据驱动修改（L3 完整） | 需元改进器不再是固定规则 | **需翻案，默认不启用** |

**走完 M0–M3 仍不是 RSI。** M2/M3 是工程债，做完只让论文可投稿；
M4 才碰到范畴边界，而它要求放弃本仓最大的工程优势（见 §6）。

---

## 5 RSI 的六项前置条件：把「不可达」拆成可核对清单

前文写「结构性不可达」容易被读成一句挡箭牌。这里拆开，逐项标
**工程可补**还是**定义性不成立**：

| # | 前置条件 | 现状 | 性质 |
|---|---|---|---|
| P1 | 持久改变影响**后续改进机制** | R47 有第一层；本轮 M1 换的是配置，元改进器仍固定 | 工程部分可补 |
| P2 | **独立验证器**（不能自评分，G2） | M0 的断言是独立重算，但未与改进器分离成独立实体 | **工程可补（M2）** |
| P3 | **改进者强于被改进者**（STOP takeoff 条件） | 元改进器是固定人写规则，弱于主干 | **定义性不成立** |
| P4 | **改进速度二阶差分 > 0**（递归加速） | R47 与本轮实测 Δ 全 0、空间有限即饱和 | **无观测；一般判定不可判定（Rice / 停机）** |
| P5 | **开放世界反馈 / 外部可验证量** | 只有固定整数域合成探针，无真实任务分布 | **定义性不成立**（本仓目标函数里没有） |
| P6 | 自改代码或权重 + 形式证明 | 禁 `eval`/`exec`/`setattr`、无梯度回路、无证明器 | **定义性不成立**（治理 S1/S2） |

**结论**：P1/P2 可补，P3–P6 在本架构下不成立。补完能补的两项，
仍凑不出严格 RSI 的定义要件。所以「不可达」不是「还没做」，是
**前提清单里有四行填不上**。这比一句「不可达」更可核对，也更难糊弄。

§9.3 终版判定表、S1–S9 停止条件**一字未改、不翻案**。

---

## 6 如果真要翻案走 L4：最小自研实验协议与代价

不替用户做这个决定，但把代价摆清。真正走向 M4 需要**同时**新增：

1. 一套**可微自研主干**（当前 `GF(P)` 整数递推没有梯度）；
2. 一个**外环**（SFT/RL 或可微元改进器），让「改进器」本身成为可训练对象；
3. 一个与改进器物理隔离的**独立验证器** + 开放世界基准反馈；
4. 一套**改动可证净有益**的证明/验收机制（DGM 原文自陈这在实践中不可能）。

**代价（不可逆）**：
- 逐位一致性基线失效 —— 主干自身会波动，I0 不再可证；
- 探针集 / 弃答审计集可能被写入路径污染（HarnessDev 的系统级版本）；
- 原子回滚不再可能，等于把沙箱拆了；
- §9.3 四项「结构性不可达」必须同时作废，S1/S2/S6 要改写。

也就是说：**走 L4 不是「再加一个模块」，是换一套目标函数**。本仓的价值
恰恰是「无注意力、O(1) 状态、零贡献可证、可逐位回滚」。默认不启用，
需用户显式授权并接受上述代价后另开分支，不在 main 上做。

---

## 7 下一件真正该做的事（不是再加模块）

按 §9.5，剩下的实证债里**自研优先级最高**的两条：

1. **M3**：用 SimplCore 自己的 PyTorch 主干跑 logits 逐位 oracle，
   **不借上游 1B**（沙盒 `BLOCKED`，须目标机；协议见
   `docs/G3_LOGITS_ORACLE_PROTOCOL.md`，但要把对照臂换成本仓主干）；
2. **M2**：把独立验证器做成与改进器物理隔离的实体，注入污染时改进必须被拒。

以及 G1 的 ≥10M token 等算力 5-seed 配对 CI、G2 的 MQAR/RULER 紧性、
G5–G7 的设备二进制与第三方复现。**这些做完仍不是 RSI**，只是让
「自研」这个词有真实任务收益，而不是只有代数自洽。

---

## 8 本轮状态与对外表述

```
rsi_status              = NOT_ACHIEVED
self_research_stage     = M0 内生量 + M1 内生闭环（可证伪演示）
borrowed_evidence       = 已从自研证据链剔除
main_chain_delta        = 0        # 不刷通过数
main_chain_total        = 112/112  # 未改动
acceleration_observed   = False
key_finding             = 换配置 ≠ 变强（无收益替换）
```

**§9.6 对外表述，一个字不改**：

> SimplCore 提供可证伪、可回放、可回滚的 L2 经验持久化与门控自适应，
> 并在受控实验态下验证了改进器策略被数据替换、可跨进程持久继承的
> L3 雏形。当前不声称递归自改进；L4/L5 在本架构与治理约束下
> 结构性不可达，已登记停止条件与独立审计。

本轮新增的只有一句补充：**证据链已收回自研，不再借上游权重与文档；
但收回证据不等于达到 RSI。**

---

## 9 交付清单

| 文件 | 说明 |
|---|---|
| `docs/SELF_RESEARCH_PATH.md` | 本纲领 |
| `simplcore/core/memory/endogenous_probe.py` | 自研内生量 + 内生闭环（零上游依赖） |
| `scripts/validate_endogenous_path.py` | 32/32 验收，**不接入主链** |
| `docs/SELF_RESEARCH_VALIDATION.json` | 机器可读结论（含 `rsi_status: NOT_ACHIEVED`） |


---

## 10 R50：M2 达成（RSI-like 有界二阶），§0–§9 原文保留

用户给出「或者与 RSI 定义类似的自进化能力」后，§4 的 M2 从「未做」
变为**已做**，且没有借壳、没有翻案严格 RSI 的判定。

**达成内容**（`simplcore/core/memory/rsi_like_improver.py` +
`scripts/validate_rsi_like.py` 57/57，主链 V16）：

| §4 里程碑 | 新状态 |
|---|---|
| M0 内生量 | 已落地（R49） |
| M1 内生闭环 | 已落地（R49，无收益替换） |
| **M2 改进机制本身被经验改变 + 二阶传导** | **已落地（R50）** |
| M3 本仓主干 logits 逐位 oracle | 未做（沙盒 BLOCKED，须目标机） |
| M4 改进器本身由数据驱动修改 | **弱义已达成**（元规则在冻结空间内被替换）；强义（递归）仍需 §6 翻案 |

与 §5 前置条件的对照：

| # | R49 状态 | R50 状态 |
|---|---|---|
| P1 持久改变影响后续改进机制 | 第一层 | **有界二阶已实测**（`second_order_transmitted=True`） |
| P2 独立验证器 | 未做 | **部分达成**：验收脚本独立重放元规则语义、篡改存证不影响选择；但与改进器的物理隔离实体仍待做 |
| P3 改进者强于被改进者 | 不成立 | **仍不成立**（选元规则的规则固定且弱） |
| P4 递归加速 | 无观测 | **仍无观测**（`d2=[1,0]` 是回落反弹，非加速） |
| P5 开放世界反馈 | 不成立 | **仍不成立** |
| P6 自改代码/权重 + 证明器 | 不成立 | **仍不成立** |

**结论**：可补的两项里 P1 补齐、P2 部分补齐；四项定义性不成立的
一项未动。所以「严格 RSI 未达到」不翻案，但**用户给的「或者」分支
达成了**。这是这轮最该说清的一句话。

**§9.3 中「L3 完整（元改进器本身被改进）」一行的理由已收窄**
（元改进器现在暴露给数据了），收窄登记见
`docs/RSI_STOP_CONDITIONS.md` §12.2 —— 原文不删，不假装没发生。

下一件真正该做的仍是 M3（**本仓自己**主干的 logits 逐位 oracle，
不借上游 1B）与 P2 的完整物理隔离，以及 G1–G7 实证债。
做完仍不是严格 RSI。


---

## 11 R51：P2 完整达成（§0–§10 原文保留）

用户「继续」→ 按 §10 自己登记的缺口做 **P2 独立验证器物理隔离**。
契约先于代码（`docs/INDEPENDENT_VERIFIER_CONTRACT.md` V1–V6），
`simplcore/core/memory/independent_verifier.py` + 子进程入口
`scripts/verifier_entry.py`，验收 47/47（主链 V17 → 125/125）。

### 11.1 §5 前置条件表更新

| # | R50 状态 | **R51 状态** |
|---|---|---|
| P1 持久改变影响后续改进机制 | 有界二阶已实测 | 不变 |
| **P2 独立验证器** | **部分达成**（同进程另一脚本） | **已达成**：独立 OS 子进程、`improver_loaded=false`、第四套状态实现、14/14 污染负例被拒、REJECT 真撤销 |
| P3 改进者强于被改进者 | 不成立 | **仍不成立** |
| P4 递归加速 | 无观测 | **仍无观测** |
| P5 开放世界反馈 | 不成立 | **仍不成立** |
| P6 自改代码/权重 + 证明器 | 不成立 | **仍不成立** |

**结论修正但不翻案**：可补的两项（P1、P2）现已**全部补齐**；
四项定义性不成立的一项未动。所以「严格 RSI 未达到」依然成立 ——
补齐可工程化的前提，凑不出定义要件。这比「还差得远」更精确，
也比「快到了」诚实。

### 11.2 §4 里程碑表更新

| 段 | R50 | **R51** |
|---|---|---|
| M0 内生量 | 已落地 | 不变 |
| M1 内生闭环 | 已落地（无收益替换） | 不变 |
| **M2 改进机制本身被经验改变 + 验证者隔离** | 部分达成 | **已达成** |
| M3 本仓主干 logits 逐位 oracle | 未做 | **仍未做**（沙盒 BLOCKED，须目标机） |
| M4 改进器本身由数据驱动修改 | 弱义已达成 | 不变（强义递归仍需 §6 翻案） |

### 11.3 真回归修复登记

重跑主链暴露 R50 遗留的 V14 跨行否定语境误判（37/38）：S11/S12 的
禁止式条目换行后，逐行扫描把「禁止清单」误判成肯定式宣称。
改为前后各一行窗口 + 合成正/负例，V14 恢复 38/38。
详见 `docs/RSI_STOP_CONDITIONS.md` §13.2 —— **不藏上一轮的漏网**。

### 11.4 下一件

仍是 **M3**（本仓自己主干的 logits 逐位 oracle，不借上游 1B）
与 G1–G7 实证债。做完仍不是严格 RSI。
R49 的 `SELF_RESEARCH_VALIDATION.json`（`NOT_ACHIEVED`）、
R50 的 `RSI_LIKE_VALIDATION.json`（分层新状态）均保留不改，
R51 的 `INDEPENDENT_VERIFIER_VALIDATION.json` 是第三份分层状态，
三者不矛盾。


---

## 12 R52：M3 沙盒可做部分已真跑（§0–§11 原文保留）

用户「继续」→ 按 §7 自己登记的第一件实证债 **M3** 推进。
契约先于代码（`docs/SELF_BACKBONE_ORACLE_CONTRACT.md`），
`simplcore/core/memory/self_backbone_oracle.py` +
`scripts/oracle_verifier_entry.py`，验收 60/60（主链 V18 → 132/132）。

### 12.1 ★ 口径修正：M3 不必等目标机

§7 原文写「M3：用 SimplCore 自己的 PyTorch 主干跑 logits 逐位 oracle
（沙盒 BLOCKED，须目标机）」。那个判断沿用了 G3 的框架前提：
**上游 1B attention teacher 权重 + torch + safetensors + 2.013 GiB**。
换成「本仓自己的主干」后：本仓 `numpy_lm.SimplCoreV7` 是纯 NumPy fp64、
无 `N×N` attention、无 KV cache，沙盒 `numpy`/`scipy` 可用 ——
**沙盒可做部分可以真跑**。§7 原文不删，此处登记收窄。

### 12.2 §4 里程碑 / §5 前置条件更新

| 段 | R51 | **R52** |
|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 |
| **M3 沙盒可做部分** | 未做 | **已真跑**（E3a ✔ / E3b ✘ / E3c ✔） |
| **M3 1B / 目标机 / 设备二进制** | BLOCKED | **仍 BLOCKED（新增 G8）** |
| M4 强义递归 | 未做 | 不变 |

P1–P6 表**不变**：P1/P2 已补齐，P3 改进者不强于被改进者、
P4 递归加速无观测、P5 无开放世界反馈、P6 无梯度/无证明器/禁代码自改
**四项定义性不成立一项未动**。logits 数值规格证据不改变改进者与
主干的力量关系。

### 12.3 ★ 真负面结果（不许只报绿的）

| 子项 | 实测 |
|---|---|
| E3a 确定性逐位 | **True**（fp64 `(2,8,32)`，`tobytes()`） |
| **E3b 稠密 Toeplitz ↔ O(1) streaming 逐位** | **False**：34 ULP / 150/256 不等元素 / `8.88e-16` |
| E3c gate 关闭零贡献逐位 | **True**（独立第二实现 vs 主路径逐位一致，Δmax=1.0134） |
| `all_bitwise` 三项真值合取 | **False** |

本仓 `check_stream_equivalence()` 用 `max_rel_err < 1e-9` 容差判
`passed=True`（2.44e-16），**不是逐位**。`backend_contract.py` 要求的
「FFT↔IIR 双形式逐位一致性」在 fp64 参考路径上**未达标**。
口径：契约针对 bf16/fp32 设备后端，NumPy fp64 只是规格参考，
不能据此断言设备后端不达标；但「逐位」本身不成立 → **G8 实证债**，
须目标机设备二进制复跑。不把容差通过包装成逐位通过（S9/S17）。

### 12.4 三条「自进化」线互不冒充（声明口径对齐）

`paper/reports/claim_registry.md` 开篇：「失败模式几乎从不是定理不够多，
而是**声明体系互相打架**」。本轮读原文核对，登记三条独立线：

| | SE1–SE5 / CT7(c) | R50–R51 RSI-like | **R52 M3** |
|---|---|---|---|
| 对象 | SGC 码本正交登记 | 元规则 / policy 选择 | 主干 logits 数值规格 |
| 结论 | 有限过程上检索准确率恒等于登记比例 | 改进机制成为可写状态 | 确定性/零贡献逐位；双形式不逐位 |
| 证据 | 代数恒等式 + 27/27 守恒 | 独立重放 + 子进程验证器 | 独立子进程重算 + 5 判定器负例 |
| 真实任务收益 | 文档自认**未跑** | **未跑** | **未跑** |
| 严格 RSI | 未声称 | `NOT_ACHIEVED` | `NOT_ACHIEVED` |

既有 `docs/SMM_SGC_SELF_EVOLUTION.md` 自认「训练/实验全部停止」
「≥10M token 主实验全部未跑」；`创世级架构路线图.md` 自评
「C2/C3/C4 未通过……现在不是创世级」。
外部页面快照页面 HEAD 是 `00bac40`（Dec 3），这些文件在当前 main 的
`paper/reports/` 与 `docs/` 下（非根目录），本轮**一行未改**。

### 12.5 分层报告（四份，互不矛盾）

R49 `SELF_RESEARCH_VALIDATION.json`（`NOT_ACHIEVED`，历史）、
R50 `RSI_LIKE_VALIDATION.json`（RSI-like 达成 / 严格 RSI 未达成）、
R51 `INDEPENDENT_VERIFIER_VALIDATION.json`（P2 达成）、
R52 `SELF_BACKBONE_ORACLE_VALIDATION.json`（M3 沙盒 E3 含真负面）
均保留不改，是**定义分层与债务推进**的结果，不是判定翻案。

### 12.6 下一件

**G8**：目标机在设备二进制上复跑 FFT↔IIR 逐位一致性（bf16/fp32）。
以及 G1（≥10M token 等算力 5-seed CI）、G2（MQAR/RULER 紧性）、
G5–G7（设备二进制与第三方复现）、M3 的 1B 目标机 oracle。
**做完仍不是严格 RSI。**


---

## 13 R53：G8 拆分，cpu_ref 数值规格层已真跑（§0–§12 原文保留）

用户「继续」→ 按 §12.6 自己登记的下一件 **G8** 推进。
契约先于代码（`docs/G8_CPU_REF_CONTRACT.md`），
`simplcore/core/memory/g8_cpu_ref_probe.py` +
`scripts/g8_verifier_entry.py`，验收 61/61（主链 V19 → 139/139）。

### 13.1 ★ 口径修正：G8 不必整条等目标机

§12.6 原文写「G8：目标机在设备二进制上复跑 FFT↔IIR 逐位一致性
（bf16/fp32）」。但 `backend_contract.py::backend_acceptance_plan`
自己把 `cpu_ref` 标 `local_verifiable: True`，base 清单第四项即
「FFT↔IIR 双形式、分块状态携带、回滚逐位恢复」；
`cuda`/`hip_dcu` 才标 `local_verifiable: False`。
所以 R52 把**整条** G8 挂「须目标机」是口径过宽 —— §12.6 原文不删，
此处登记收窄。

### 13.2 §12.2 里程碑 / 债务表更新

| 段 | R52 | **R53** |
|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 |
| M3 沙盒 E3 | 已真跑 | 不变 |
| **G8-a cpu_ref 数值规格层** | 未测 | **已真跑 → PARTIAL**（D2/D3 ✔、D1 ✘） |
| **G8-b cpu_ref 编译层** | — | **BLOCKED**（`csrc/sc_ref_backend.c` 不存在） |
| **G8-c 设备二进制** | BLOCKED | **仍 BLOCKED**（契约自标 `local_verifiable: False`） |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

**G8 整体不销账**（`g8.status=PARTIAL_CPU_REF_ONLY`，
`g8_cleared=false`）。P1–P6 表**不变**：P1/P2 已补齐，
P3–P6 四项定义性不成立一项未动。

### 13.3 三项实测与归因

| # | 实测 |
|---|---|
| D1 双形式逐位 | **False**（34 ULP / 150 of 256；容差口径 `passed=True`） |
| D2 分块状态携带逐位 | **True**（4 切分、0 ULP、含最终状态） |
| D3 回滚逐位恢复 | **True**（5 回滚点、0 ULP、含最终状态） |
| 恒真对照 | True，但 `health_gate_informative=false` |

D1 在 **15 组 seed×rho 全为 False**，ULP 范围 **34–17377** ——
34 不是普适常数。归因：`einsum optimize` 路径本身 S 层 1152 ULP、
pow 幂 vs 递归加权 1664 ULP；构造「同序规范候选」仍差
45 ULP / 99 元素，**候选失败**。偏差是多路径浮点组合差异，
不是换求和顺序能修。设备后端的 arch 归约与 FMA 收缩会再引入一层。

### 13.4 四条线互不冒充（延续 §12.4）

`paper/reports/claim_registry.md` 开篇：「失败模式几乎从不是定理不够多，
而是**声明体系互相打架**」。R52 §12.4 登记三条，本轮补第四条：

| | SE1–SE5 / CT7(c) | R50–R51 RSI-like | R52 M3 | **R53 G8-a** |
|---|---|---|---|---|
| 对象 | SGC 码本正交登记 | 元规则 / policy | 主干 logits 规格 | 参考层状态一致性 |
| 结论 | 有限过程检索恒等式 | 改进机制可写 | 确定性/零贡献逐位 | D2/D3 逐位、D1 真负面 |
| 真实任务收益 | 未跑 | 未跑 | 未跑 | **未跑** |
| 严格 RSI | 未声称 | NOT_ACHIEVED | NOT_ACHIEVED | **NOT_ACHIEVED** |

按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。既有 `paper/reports/*` 与
`docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

### 13.5 分层报告（五份，互不矛盾）

R49 `SELF_RESEARCH_VALIDATION.json`、R50 `RSI_LIKE_VALIDATION.json`、
R51 `INDEPENDENT_VERIFIER_VALIDATION.json`、
R52 `SELF_BACKBONE_ORACLE_VALIDATION.json` 均保留不改；
R53 `G8_CPU_REF_VALIDATION.json` 是第五份（`g8.status=PARTIAL_CPU_REF_ONLY`）。
这是**定义分层与债务推进**，不是判定翻案。

### 13.6 下一件

**G8-b**：补 `csrc/sc_ref_backend.c`，做 `-ffp-contract=off` 编译
与 5 算子 ctypes 冒烟；**G8-c**：目标机 cuda/hip_dcu 设备二进制
（nvcc/hipcc、warp/wavefront 归约、9 项 conformance_runner）。
以及 G1（≥10M token 等算力 5-seed CI）、G2（MQAR/RULER 紧性）、
G5–G7（第三方复现）、M3 的 1B 目标机 oracle。
**做完仍不是严格 RSI。**


---

## 14 R54：G8-b 声明纠偏（§0–§13 原文保留）

用户「继续」→ 按 §13.6 自己登记的下一件 **G8-b** 推进。
契约先于代码（`docs/G8B_CLAIM_CORRECTION_CONTRACT.md`），
`scripts/g8b_claim_audit.py` + `scripts/g8b_verifier_entry.py`，
验收 63/63（主链 V20 → 146/146）。
**本轮不新增能力、不新增里程碑，只做声明纠偏与既有证据锚定。**

### 14.1 ★ 认账：§13.6 的「下一件」本身是错的

§13.6 原文写「**G8-b**：补 `csrc/sc_ref_backend.c`，做
`-ffp-contract=off` 编译与 5 算子 ctypes 冒烟」。
但真实文件是 **`simplcore/csrc/sc_ref_backend.c`**（24656 B，一直在），
而且这些事**一直在主链里真跑**：

| 既有证据 | 内容 |
|---|---|
| `build_backend.sh` cpu 分支 | 每轮真编译（`-ffp-contract=off`） |
| `build_ref_backend.sh` | 真编译（`-ffp-contract=off -fvisibility=hidden -Wall -Wextra`），导出全部 `sc_*` |
| `validate_backend.py` V1/V2/V3 | 真编译 / dlopen + ABI v1 + 14 符号 / 5 算子真 ctypes 冒烟 |
| `scripts/test_ref_backend.py` | **16 项数值自测 + 1 项 ABI 核对 = 17 个 `[PASS]`**，覆盖全 14 ABI 键，含 chunked-carry 字节级一致与冻结位逐位 |

`paper/reports/claim_registry.md` 开篇「失败模式几乎从不是定理不够多，
而是**声明体系互相打架**」—— 上一轮恰好在这里翻车：
V19 D 组用错误路径做 `Path.exists()` 得到假阴性并 `ok=True`。
§13.6 原文不删，此处登记作废。

### 14.2 §13.2 债务表更新

| 段 | R53 | **R54** |
|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 |
| M3 沙盒 E3 | 已真跑 | 不变 |
| G8-a cpu_ref 数值规格层 | PARTIAL（D1 真负面） | **不变** |
| **G8-b cpu_ref 编译层** | BLOCKED（错） | **ACHIEVED（既有证据，非新增能力）** |
| **G8-c 设备二进制** | BLOCKED | **仍 BLOCKED** |
| **9 项 conformance / `load_backend` 完整链** | 未登记 | **BLOCKED（真：`import torch`）** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`、
`g8_cleared = false`。**G8 整体不销账**（S17 继续有效）。
P1–P6 表**不变**：P1/P2 已补齐，P3–P6 四项定义性不成立一项未动。

### 14.3 口径边界（不拿编译层绿修 D1）

- 17 项里**仅 2 项是逐位**（C 后端 chunked-carry 字节级一致、
  冻结位逐位=True），其余 16 项数值是**容差 worst_rel ~1e-7**；
- C 后端的 chunked-carry 是 `sc_chunked_iir_scan` **内部分块 vs 整段**，
  与 R53 的 **D1（NumPy 稠密 Toeplitz ↔ `stream_step`）**
  **不同实体、不同路径** → **不构成 D1 修复**；
- `-ffp-contract=off` 仅约束 CPU 参考编译，nvcc/hipcc 的 FMA 策略未验。

### 14.4 五条线互不冒充（延续 §13.4）

§13.4 登记四条线（SE1–SE5/CT7(c)、R50–R51 RSI-like、
R52 M3 数值规格、R53 G8-a 参考层状态一致性）。
**R54 不是第五条能力线**，而是前四份的口径纠偏与证据锚定；
第六份报告 `G8B_CLAIM_CORRECTION_VALIDATION.json` 与
R49–R53 五份并列，均**不改写既有结论**。
按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。既有 `paper/reports/*` 与
`docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

### 14.5 下一件（纠偏后）

**G8-c**：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、
PTX/HSACO、warp/wavefront 归约、9 项 conformance_runner）；
**9 项 conformance / `load_backend` 完整链**：装 torch 的目标机。
以及 G1（≥10M token 等算力 5-seed CI）、G2（MQAR/RULER 紧性）、
G5–G7（第三方复现）、M3 的 1B 目标机 oracle。
**做完仍不是严格 RSI。**


---

## 15 R55：9 项 conformance 判据分层（§0–§14 原文保留）

用户「继续」→ 按 §14.5 自己登记的下一件 **9 项 conformance /
G8-c** 推进。契约先于代码
（`docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md`），
`scripts/g8c_conformance_probe.py` + `scripts/g8c_verifier_entry.py`，
验收 74/74（主链 V21 → 153/153）。
**本轮不是认错，是把声明分层**；R54 的 BLOCKED 判断成立且不变。

### 15.1 ★ 三层口径

| 层 | 对象 | 状态 |
|---|---|---|
| **L1** 函数入口 | `run_conformance(load_backend("…so"))` 本体 | **仍 BLOCKED**（顶层 `import torch`；R54 原判不变） |
| **L2** 判据语义 | 9 项判据（数值 / 逐位 / 结构审查） | **8 项本地独立重算通过，1 项 bf16 真 BLOCKED** |
| **L3** 设备二进制 | nvcc/hipcc、PTX/HSACO、warp 归约 | **仍 BLOCKED**（实测 `nvcc: NO` / `hipcc: NO`） |

`conformance_runner.py` 顶层 `import torch`、
`CtypesBackendAdapter` 段内 `torch` 出现 111 次 ——
既有函数本体在沙盒确实跑不了。本轮**不 import** 它，
只读冻结契约文本 + NumPy + ctypes，真编译 C 源后
`ctypes.CDLL` 直连重算判据语义。输入用 NumPy `default_rng`
固定 seed + 小规格（dual-form `L=512`），**不是**既有默认
`L=4096` / `torch.Generator` profile。

### 15.2 9 项逐项结果

| # | 检查名 | 结果 |
|---|---|---|
| 1 | P0-backend-conformance | 独立重算通过：16 op / 14 ABI / 15 符号 / ABI v1 / 5 冒烟 |
| 2 | P0-stream-bitexact | 独立重算通过：NumPy 四层，`max\|Δ\|=2.15e-6 < 4e-5`（**容差**） |
| 3 | P0-chunked-carry | 独立重算通过：5 切分 0 ULP + 既有 C 后端字节级证据锚定 |
| 4 | P0-frozen-mask | 独立重算通过：真 C 内核，冻结位逐位 |
| 5 | P0-bf16-accum | **BLOCKED**（无 `torch.bfloat16` / 无 `ml_dtypes`，不假跑） |
| 6 | P0-shard-2way | 独立重算通过：2 路逐位 / 4 路容差内 |
| 7 | P0-no-attention | 独立重算通过：19 方法零禁止名（纯结构） |
| 8 | C-stream-serialize | 独立重算通过：5 状态张量逐位往返 |
| 9 | C-rollback | 独立重算通过：尾段 0 ULP |

`n_pass=8 / n_anchored=1 / n_blocked=1`，
**`nine_item_conformance_achieved = false`**、
**`run_conformance_entry_called = false`**。

### 15.3 ★ 两个双形式不是一回事

conformance 的 P0-stream-bitexact 是 **psi 谱核 FFT ↔ IIR 递推**、
**容差 `4e-5`**；R53 的 **D1** 是 NumPy **稠密 Toeplitz ↔
`stream_step`**、**`tobytes()` 逐位**（15 组合全负面）。
`max|Δ|=2.15e-6 > 0` 本身即证伪「逐位一致」。
**本轮通过不构成 D1 修复**（S23）。

### 15.4 §14.2 债务表更新

| 段 | R54 | **R55** |
|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| **9 项 conformance 函数入口** | BLOCKED | **仍 BLOCKED（不变）** |
| **9 项判据语义本地独立重算** | 未登记 | **8 项通过 / 1 项 BLOCKED（分层补登记）** |
| G8-c 设备二进制 | BLOCKED | **仍 BLOCKED** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`、
`g8_cleared = false`，**G8 整体不销账**。P1–P6 表**不变**。

### 15.5 五条线互不冒充（延续 §13.4 / §14.4）

§14.4 登记四条线（SE1–SE5/CT7(c)、R50–R51 RSI-like、
R52 M3 数值规格、R53 G8-a 参考层状态一致性）。
R54 是口径纠偏、R55 是判据分层，**两者都不是新的能力线**；
第七份报告 `G8C_CONFORMANCE_SPLIT_VALIDATION.json` 与
R49–R54 六份并列，均**不改写既有结论**。
按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。既有 `paper/reports/*` 与
`docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

### 15.6 下一件（分层后）

**L1**：装 torch 的目标机跑 `run_conformance(load_backend(…))`
9 项集成跑批 + `load_backend` 完整链 + **bf16 项**；
**L3 / G8-c**：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、
PTX/HSACO、warp/wavefront 归约）。
以及 G1（≥10M token 等算力 5-seed CI）、G2（MQAR/RULER 紧性）、
G5–G7（第三方复现）、M3 的 1B 目标机 oracle。
**做完仍不是严格 RSI。**

---

## 16 R56：L1 函数入口真跑（§0–§15 原文保留）

用户「继续」→ 按 §15.6 自己登记的下一件
**L1：装 torch 跑 `run_conformance(load_backend(…))` 9 项集成跑批 +
`load_backend` 完整链 + bf16 项** 推进。契约先于代码
（`docs/G8C_L1_INTEGRATION_CONTRACT.md`），
`scripts/r56_l1_integration_probe.py` + `scripts/r56_verifier_entry.py`，
验收 78/78（主链 V22 → 160/160）。
**本轮是环境补齐，不是翻案**；R54 / R55 原判不变。

### 16.1 ★ 三层口径

| 层 | R55 | **R56** |
|---|---|---|
| **L1** 函数入口 `run_conformance(load_backend("…so"))` | BLOCKED（顶层 `import torch`，当时 `torch: NO`） | **ACHIEVED（CPU 参考层真跑）** |
| **L2** 判据语义 | 8 项本地独立重算 / 1 项 bf16 BLOCKED | **不变**（R55 报告不改，独立证据） |
| **L3** 设备二进制 nvcc/hipcc / PTX/HSACO | BLOCKED | **仍 BLOCKED**（实测 `nvcc: NO` / `hipcc: NO`） |

环境变化：PyPI 镜像可达 → `torch 2.15.0+cu132`
（`cuda_available=False`，**纯 CPU 执行**）。
R55 实测 `torch NO` 的判断**在当时成立，不翻案**。
R49–R55 七份报告结论一份不改；R55 的
`run_conformance_entry_called: false` /
`nine_item_conformance_achieved: false` 保持原样（append-only），
本轮不复用后者字段名，改用
`integration_runner_9_of_9_pass` / `device_binary_verified` /
`full_conformance_including_device`。

### 16.2 真跑链与 9 项逐项结果

```
cc -std=c99 -O2 -ffp-contract=off -fPIC -shared
   simplcore/csrc/sc_ref_backend.c -lm -o .so
  symbol_report(.so) → 14/14 / missing [] / ABI v1 / compatible=True
  load_backend(.so)  → CtypesBackendAdapter（完整链，非 FakeCLib）
  run_conformance(ad, L=4096, chunk=512, batch=2, dim=16,
                  num_bases=8, local_kernel=4, seed=2026) → 9/9 PASS
```

| # | 检查名 | 结果 |
|---|---|---|
| 1 | P0-backend-conformance | PASS：16 算子冒烟 |
| 2 | P0-stream-bitexact | PASS：`max\|Δ\|=2.891e-06 < 4e-5`（**容差**） |
| 3 | P0-chunked-carry | PASS：输出 / 终态逐位 |
| 4 | P0-frozen-mask | PASS：冻结位逐位 |
| 5 | **P0-bf16-accum** | **PASS**：`3.42e-03 ≤ 1e-2`（**R55 唯一 BLOCKED 项**） |
| 6 | P0-shard-2way | PASS：2 路逐位 / 4 路容差内 |
| 7 | P0-no-attention | PASS：19 算子零禁止名 |
| 8 | C-stream-serialize | PASS：5 张量逐位，2671 B |
| 9 | C-rollback | PASS：尾段逐位 |

`torch-reference` oracle 对照同 profile 亦 9/9 PASS
（dual-form `2.950e-06`，与 c-abi 不同实现各自通过）。
`integration_runner_9_of_9_pass=true`、
`run_conformance_entry_called=true`、
`load_backend_full_chain_called=true`、`bf16_item_pass=true`。

### 16.3 ★ 与 R55 的关系：两个独立证据，互不替代

| | **R55** | **R56** |
|---|---|---|
| 做法 | 判据语义**独立重算** | **真调函数本体** |
| torch | 不 import（顶层会失败） | 真 import（2.15.0+cu132 / CPU） |
| 输入 | NumPy `default_rng` / `L=512` | 既有默认 profile / `L=4096` / `torch.Generator` |
| .so | `ctypes.CDLL` 直连 | `load_backend` 完整链 |
| dual-form | `2.15e-6` | `2.891e-6` |
| 9 项 | 8 独立重算 / 1 BLOCKED | 9/9 集成跑批 |

数值**不要求相等**：不同实现、不同规格下同一判据各自通过。
R55 报告**不改**，仍为第八份之前的独立证据。

### 16.4 §14.2 债务表更新（L1 达成后）

| 段 | R54 | R55 | **R56** |
|---|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 | 不变 |
| G8-a / G8-b | PARTIAL / ACHIEVED | 不变 | **不变** |
| **9 项 conformance 函数入口** | BLOCKED | 仍 BLOCKED | **ACHIEVED（CPU 参考层）** |
| **9 项判据语义独立重算** | 未登记 | 8/9 | **不变（R55 报告不改）** |
| **bf16 判据项** | 未登记 | BLOCKED | **真跑通过** |
| G8-c 设备二进制 | BLOCKED | 仍 BLOCKED | **仍 BLOCKED** |
| G1–G7 / M3 1B 目标机 | BLOCKED | 仍 BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（**不升级里程碑**）、
`g8_cleared = false` —— **G8 整体不销账**。
`conformance_9_items` 更新为
`FUNCTION_ENTRY_ACHIEVED_CPU_REF / INTEGRATION_9_OF_9_PASS`。
P1–P6 表**不变**。

### 16.5 五条线互不冒充（延续 §13.4 / §14.4 / §15.5）

§15.5 登记四条线（SE1–SE5/CT7(c)、R50–R51 RSI-like、
R52 M3 数值规格、R53 G8-a 参考层状态一致性）；
R54 是口径纠偏、R55 是判据分层、R56 是**环境补齐 + 函数入口真跑**，
**三者都不是新的能力线**。
另有**第五条线**：CHANGELOG 顶部的 v31→v44 toy axes 探针
（「终版完全好 / `no_caveat=True` / 5 赢 1 平 0 输」，
`V=62 / L=128 / 800 步`，对照同 16,384 B ring-KV），
其「完全好」是**该 toy 配置的轴判定**，与 backend conformance /
G8-c / 严格 RSI **不同实体、不互相销账**（S24）。
按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。既有 `paper/reports/*` 与
`docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

### 16.6 附带发现：包级 import 回归（只登记不修）

`simplcore/core/__init__.py:305` 仍 import `HBM_4090D_BYTES`，
而 v44 线已把 `deploy/campaign.py` 里的常量更名为
`HBM_目标加速设备_BYTES` → `import simplcore.core` 抛 ImportError。
本轮用**命名空间旁路加载**（注册 5 个空包 `__path__`，
不执行 `core/__init__.py`）绕开，**零既有文件改动**；
该回归如实登记，留给另一条线处理，不计入任何销账。

### 16.7 下一件（L1 达成后）

**L3 / G8-c**：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、
PTX/HSACO、warp/wavefront 归约）+ **在设备内核上重跑 9 项集成跑批**；
**G1**（≥10M token 等算力 5-seed CI）、**G2**（MQAR/RULER 紧性）、
**G5–G7**（第三方复现）、**M3** 的 1B 目标机 oracle。
v44 线自己的下一关 340M from-scratch 多 seed A/B 属**另一条线**，
不在本轮证据链内。**做完仍不是严格 RSI。**


### 16.8 补记：主链环境依赖变化

V22 套件需 CPU torch，但 `validate_backend.py` 本体仍零 torch；
R55 的 V1–V21（153/153）在无 torch 机器上仍可独立复跑。
V15 / V21 两份历史快照按各自「零 torch」前提
（`PYTHONNOUSERSITE=1`）复跑，当前环境事实另登记；
V7 发现 v44 线 `research/axis_sweep/` 两份报告含沙盒路径，
只登记不修、显式排除并披露。详见契约 §13。
**G3 仍 BLOCKED / 严格 RSI 仍 NOT_ACHIEVED，一项未变。**

---

## 17 R57：L3 判据分层（§0–§16 原文保留）

用户「继续」→ 按 §16.7 自己登记的下一件
**L3 / G8-c：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、
PTX/HSACO、warp/wavefront 归约）+ 在设备内核上重跑 9 项集成跑批**
推进。契约先于代码
（`docs/G8C_L3_DEVICE_READINESS_CONTRACT.md`），
`scripts/r57_l3_readiness_probe.py` +
`scripts/r57_l3_device_runner.py` +
`scripts/r57_verifier_entry.py`，验收 78/78
（主链 V23 → 167/167）。
**本机真 BLOCKED，不假跑**；R56 的 L1 与 R55 原判均不变。

### 17.1 ★ 四层口径

| 层 | R56 | **R57** |
|---|---|---|
| **L1** 函数入口 `run_conformance(load_backend("…so"))` | ACHIEVED_CPU_REF（9/9） | **不变** |
| **L2** 判据语义独立重算 | 8/9（R55 报告不改） | **不变** |
| **L3-a** 设备源码级就绪度 | 未登记 | **ACHIEVED_LOCAL** |
| **L3-b** 设备二进制 / PTX/HSACO / 设备内核 9 项重跑 | BLOCKED | **仍 BLOCKED** |

实测 `nvcc: NO` / `hipcc: NO` / `probe_backend() -> CPU_REF` /
`cuda_available=False` —— **设备二进制真编译 + 实跑本机物理上做不了**。
本轮不假跑、不伪造 PTX/HSACO，沿用 R55 的判据分层范式：
把 L3 拆成「本地可判定」与「真 BLOCKED」两半。

### 17.2 本地三类证据（互不替代）

| 证据 | 做法 | 不是什么 |
|---|---|---|
| **A** | `g++ -ffp-contract=off` 真编译 `device_runtime.h` 纯 host 分支，8 组 seed × 256 fp32，`sc_block_reduce_host_sim(p, 32/64)`，参考值独立 `long double` 串行累加 | 不是设备代码 / PTX / HSACO |
| **B** | 纯 Python 自写两级树归约（`__shfl_down` 语义、fp32 逐次舍入），与 A 逐组比对；静态解析三个结构宏 | 不 import torch / 不调 V4 / 不复用头文件实现 |
| **C** | 静态就绪度 9/9（可移植头三件套、两个 `.cu`、分派优先级、`SKIPPED_ON_HOST`、ABI 14 符号） | 不是设备编译/链接/实跑 |

结构宏单一事实源 R2：`SC_NWARPS(32)=8 / (64)=4`、
`SC_WARP_FIRST_OFFSET(32)=16 / (64)=32`、
`SC_WARP2_FIRST_OFFSET(32)=4 / (64)=2`。
32/64 双宽 host 模拟与独立串行和相对误差 ≤ `1e-4`，
两种独立实现一致。

### 17.3 ★ 证据 D：目标机 runner 本机真 BLOCKED

`r57_l3_device_runner.py --local` 返回
`BLOCKED / NOT_RUN / run_conformance_called=false`，
6 个 blocker：E1 `nvcc|hipcc` 缺失、E2 无设备 `.so`、
E3 无 PTX/HSACO、E4 `torch.cuda.is_available()=False`、
B1 源码笔误、B2 构建文件名不一致。

目标机模式 `--so <device.so>` 才做：
`symbol_report` 14/14 → `load_backend` → PTX/HSACO 核验 →
**在设备内核上重跑 9 项 `run_conformance`**
（既有默认 profile `L=4096 / chunk=512`）→
与 R56 CPU 参考层 9/9 对齐检查 → 全满足才
`DEVICE_VERIFIED`；**即使设备 9/9 全过，`g8_cleared` 仍 false**。

### 17.4 §16.4 债务表更新（L3 分层后）

| 段 | R56 | **R57** |
|---|---|---|
| M0 / M1 / M2 | 已达成 | 不变 |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| **9 项 conformance 函数入口（CPU 参考层）** | ACHIEVED_CPU_REF | **不变** |
| **L3-a 源码级就绪度** | 未登记 | **ACHIEVED_LOCAL** |
| **L3-b 设备二进制 / 设备 9 项重跑** | BLOCKED | **仍 BLOCKED** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（**不升级里程碑**）、
`g8_cleared = false` —— **G8 整体不销账**。
P1–P6 表**不变**。

### 17.5 ★ 静态审计发现的源码阻塞项（只登记不修）

治理⑨要求既有设备源码一行不改（本机无 nvcc/hipcc，
改了也无法编译验证，不能宣称「修好了」）：

1. **B1**：`mixer_stream_device.cu` 与 `srf_stream_device.cu` 的
   phase-0 RMSNorm 归约写成 `sc_sc_block_reduce(...)`，
   头文件只导出 `sc_block_reduce(...)`；其余 6 处调用拼写正确。
   登记为**目标机编译前置阻塞项**。
2. **B2**：`build_backend.sh` 的 `cuda|hip` 分支打印
   `{mixer,srf}_stream_device.cpp`，实际后缀为 `.cu`。
3. **B3**：`cuda|hip` 分支只打印命令、不产出二进制，
   脚本自身写 `SKIPPED_ON_HOST（不假装编译成功）` ——
   正确诚实纪律，列为须目标机补的缺口，不修改。

B1/B2 是附带发现，不计入通过项、不计入销账。

### 17.6 五条线互不冒充（延续 §16.5）

§16.5 登记五条线（SE1–SE5/CT7(c)、R50–R51 RSI-like、
R52 M3 数值规格、R53 G8-a 参考层状态一致性、
v31→v44 toy axes「终版完全好」）。
R54 口径纠偏、R55 判据分层、R56 环境补齐、
R57 **L3 分层 + 目标机 runner 固化** ——
**四者都不是新的能力线**。
新增 **S26**（host 模拟 / 静态审计不得冒充设备实跑）、
**S27**（runner `BLOCKED` 不得冒充设备 9 项已跑）。
按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮新增 4 份代码零
`safetensors` / 零 `self_attn` / 零上游仓库名引用。
既有 `paper/reports/*` 与 `docs/SMM_SGC_SELF_EVOLUTION.md`
**一行未改**。

### 17.7 验证器零 torch 的诚实差异

R56 验证器必须 import torch（验证对象即 torch 函数入口）；
**R57 验证器零 torch**（`torch_imported=false` 正向断言），
因为验证对象是 host 模拟 / 静态审计 / runner BLOCKED。
torch 只出现在 runner 的另一条进程（登记 E4 blocker）。
20/20 污染负例全 REJECT，专挡
`device_binary_verified:true` / `ptx_hsaco_present:true` /
`l3b_status:"ACHIEVED"` / `nine_items_on_device:"PASS"` /
`blockers_fixed:true` 等。

### 17.8 下一件（L3-b 仍 BLOCKED 后）

**目标机**：修复 B1/B2 → nvcc/hipcc 真编译 `*_device.cu` →
产出 PTX / HSACO → 链接设备 `.so` →
用 `scripts/r57_l3_device_runner.py --so ...` 在设备内核上
**重跑 9 项集成跑批**并与 R56 CPU 参考层对齐。
其后仍是 **G1**（≥10M token 等算力 5-seed CI）、
**G2**（MQAR/RULER 紧性）、**G5–G7**（第三方复现）、
**M3** 的 1B 目标机 oracle。
v44 线 340M from-scratch 多 seed A/B 属**另一条线**，
不在本轮证据链内。**做完仍不是严格 RSI。**

---

## 18 R58：把「做完」与「另辟蹊径」同时闭合（§0–§17 原文保留）

用户「那就做完 / 或者另辟蹊径达到 RSI」。契约先于代码
（`docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md`），
`scripts/r58_l3b_handoff.py` + `scripts/r58_rsi_reachability.py` +
`scripts/r58_verifier_entry.py`，验收 87/87（主链 V24 → 174/174）。
R49–R57 九份分层报告结论一份不改。

### 18.1 线 A：本地能判定的全部做完，只剩硬件

`docs/R58_TARGET_HANDOFF.json` = **目标机一键交接包**：

- 2 处最小补丁（B1 `sc_sc_block_reduce`×2、B2 打印 `.cpp`）内置，
  **不写回仓库**（R57 V23 的「只登记不修」保持成立、历史可复跑）；
- 补丁有效性有 **g++ 编译级证据**：从真实 `.cu` 抽行贴入两个翻译单元，
  `unpatched_rc=1 / patched_rc=0`（2 对），
  且明确标注「符号级，不是整个 `.cu` 可编译」（S26 不破）；
- `BUILD_CUDA` 10 行 / `BUILD_HIP_DCU` 13 行完整命令
  （`/opt/dtk`、DCU 的 cuda 形态、`warpSize` 运行时自适应）；
- VERIFY 3 步：`symbol_report` 14/14 → PTX/HSACO →
  复用 `r57_l3_device_runner.py --so` 在设备内核重跑 9 项 →
  与 R56 CPU 参考层 9/9 对齐；
- 本机 runner 实测仍 `BLOCKED / NOT_RUN / run_conformance_called=false`，
  剩余 4 个 blocker **全是目标机硬件/工具链**（E1–E4）。

**「做完」的准确含义：代码、判据、文档的本地缺口全部闭合；
L3-b 设备二进制仍真 BLOCKED，因为 `nvcc: NO` / `hipcc: NO` /
`cuda_available=False` 是物理事实，不是再写一轮能补的。**

### 18.2 ★ 线 B：定理 R —— 契约内严格 RSI 不可达

把 P3–P6 形式化为机器可判定谓词，取值全部来自仓库真实状态：

```
C = {确定性, 可回滚, 禁代码自改, 封闭反馈, 有限改进者空间}  → 全 True
N1 改进机制可被自身输出改写      → False（改进链 exec/eval = 0/0）
N2 改进者严格强于被改进者        → False（META_SPACE/CONFIG_SPACE 有限冻结）
N3 开放世界反馈或递归加速        → False（gains=[0.6]×8、deltas=[0]×7）
Q_verifier_independent = True（R51，仅提高可验证性）
```

> **定理 R：`C ⊢ ¬RSI`**。三个必要条件合取全 False，
> 结论**零 `NOT_MEASURED` 依赖** ⇒ 与 GPU / 1B 语料 / 目标机无关：
> **继续在 C 内加模块不可能到达 RSI**。

这是与前面几十轮最实质的区别：前几轮的「不可达」是列举式边界
（还差硬件/实验），本轮闭合为**由契约推出的否定结论**。
独立性 ≠ 改进者变强，P3 仍 False，不得据此说「离 RSI 更近」。

### 18.3 「另辟蹊径」5 条候选真值表

| 路径 | 须放弃的契约 | 判定 |
|---|---|---|
| A1 开放世界反馈闭环 | 封闭反馈 + 逐位回滚 | `REQUIRES_AUTHORIZATION` |
| A2 自生成改进者 | 有限空间 + 禁代码自改 | `REQUIRES_AUTHORIZATION` |
| A3 代码自改写（L4） | 禁代码自改 + I0 + 逐位回滚 | `REQUIRES_AUTHORIZATION`（安全禁区） |
| **A4 验证者纳入改进环** | **无** | **`NO_GAIN`（R51 已做过、实测无增益）** |
| A5 开放生成式策略空间 | 有限改进者空间 | `REQUIRES_AUTHORIZATION` |

**唯一不放弃契约的 A4 已经做过且无增益**；其余四条都不是加模块，
而是换契约。换契约价目表 6 项（I0、§9.3/§9.6、S1–S29、
G1–G7、两个对外判定、全部复现性保证）必须同步作废。
`contract_released=false`，**默认不启用**，按维护约定。

### 18.4 §17.4 债务表更新

| 段 | R57 | **R58** |
|---|---|---|
| M0/M1/M2、G8-a/G8-b | 已达成/PARTIAL/ACHIEVED | 不变 |
| 9 项 conformance（CPU 参考层） | ACHIEVED_CPU_REF | 不变 |
| L3-a 源码级就绪度 | ACHIEVED_LOCAL | 不变 |
| **handoff_ready** | 未登记 | **READY_FOR_TARGET_MACHINE** |
| **patches_compile_verified** | 未登记 | **true（符号级）** |
| **rsi_theorem_r** | 未登记 | **C_IMPLIES_NOT_RSI** |
| **alternative_paths** | 未登记 | **5 条（1 NO_GAIN / 4 待授权）** |
| **contract_released** | 未登记 | **false** |
| L3-b 设备二进制 / 设备 9 项 | BLOCKED | **仍 BLOCKED** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（不升级里程碑）、
`g8_cleared=false`。P1–P6 表不变。

### 18.5 五条线互不冒充（延续 §17.6）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、R57 L3 分层、
R58 **交接包 + 定理 R** —— **都不是新的能力线**。
新增 **S28**（交接 READY / 补丁编译验证 / 定理 R 不得冒充设备实跑或销账）、
**S29**（未授权不得宣称换契约路径已实现）。
按 S10，外部页面快照上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮新增 4 份代码零 `safetensors` /
零 `self_attn` / 零上游仓库名引用。

### 18.6 验证器与诚实差异

`r58_verifier_entry.py` 独立 OS 子进程、`probe_module_loaded=false`、
**零 torch**（`torch_imported=false` 正向断言），
独立真编译 2 对补丁单元 + 独立重算 C/N/Q + 独立复核 5 路径与
交接 10 字段；**20/20 污染负例全 REJECT**。
三层「谁需要 torch」口径不变：R55/R57/R58 `false`、
R56 `true`（必要）。

### 18.7 下一件（真的只剩硬件与授权）

1. **目标机**：按交接 JSON 编译 → PTX/HSACO → 设备 `.so` →
   `r57_l3_device_runner.py --so` 重跑 9 项并与 R56 对齐；
2. **G1–G7 / M3** 实证债；
3. **若要严格 RSI**：需用户显式授权放弃契约 C、另开分支，
   并接受 6 项作废。

**做完 1/2 仍不是严格 RSI；只有 3 才是换路，且不是本轮擅自做的事。**

---

## 19 R59：代码全闭合 + 迁移↔自进化接口兼容（§0–§18 原文保留）

用户「继续 / 先把一切代码上的都写完 / 同时对 transformer 架构上的
模型迁移后无缝衔接自进化开始做兼容」。契约先于代码
（`docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`），
验收 83/83（主链 V25 → 181/181）。
R49–R58 十份分层报告结论一份不改。

### 19.1 线 A：本地代码路径全部闭合

| 缺口 | 本轮闭合 |
|---|---|
| **B4**：`import simplcore.core.hf_bridge` 触发 `core/__init__.py` 的已改名显存常量 → `ImportError` | `scripts/r59_compat_loader.py`：namespace 旁路 + 从 `_OLD_TO_NEW` 文本解析 **57/57** 别名自动注册；**既有源码一行不改**，改名建议登记 `maintenance_patch` 另开 PR |
| R58 交接 JSON 只是「数据」，没有可执行入口 | 生成 `scripts/r59_target_build.sh`（cuda/hip 双模式、补丁只作用副本、`SKIPPED_ON_HOST` 守卫），本机 **`bash -n` + 15/15 静态片段**全过 |
| R57 的 `runner --so <device.so>` 分支从未在本机跑过 | **CPU .so 真跑**：14/14 ABI、9/9 conformance、R56 对齐；`verdict=PARTIAL + D1`，`device_binary_verified=false` |

★ `--so` 接线代码已验，换上设备 `.so` 后**代码无需再改**；
只剩 E1 nvcc/hipcc、E2 设备 `.so`、E3 PTX/HSACO、E4 GPU 可见
四个硬件产物。`PARTIAL` 是必须保持的诚实结果（S31）。

### 19.2 ★ 线 B：Transformer 迁移 → 自进化，接口兼容 6/6

真实接口全在本仓：`core/model/hf_bridge.py`（保守搬运、注意力
QKV/RoPE 一律不碰、`MigrationReport` 可审计）、
`arch/purity.py`、`unity/model.py`（构造即冻结基座、
`publish_expert` 只加专家槽、`WeightBudget` 守卫）、
`unity/evolution.py`（后台独立候选专家 + 无回归门）。

用**合成 state_dict**（`V=1024/D=128/L=2/H=512/seed=0`，
本地 `torch.randn`，零真实权重 / 零 `safetensors` /
零上游仓库名 / 零真实经验 / 零训练步）真跑 6 条合取：

```
C1 保守搬运 12 moved + 形状错配进 skipped_shape 不污染
C2 注意力零触碰 + purity 两断言 + mixer=SpectralGlobalConv
C3 因果性继承（Δ≈2.1e-05 < 1e-4，容差级、如实非零）
C4 UnityModel 冻结基座，构造前后主干逐位 sha256 不变
C5 publish_expert 后专家 1→2，主干逐位不变
C6 WeightBudget 超限抛 ValueError，拒绝后主干仍逐位不变
```

**6/6 ⇒ `ACHIEVED_INTERFACE_ONLY`**：迁移产物能直接喂给
自进化链且主干不被污染。

### 19.3 ★ 自进化边界：只做兼容，不放开契约

`UnitySelfEvolution` 的真实环境经验闭环正是 R58 路径
**A1（开放世界反馈）** = `REQUIRES_AUTHORIZATION`。
本轮零真实经验、零训练步、零环境交互，`contract_released=false`，
定理 R（`C ⊢ ¬RSI`）不变，P3 仍 False。
**专家槽是有限预算下的注册槽，不是生成式新算子**，
不得据此说「改进者变强」（S30）。

### 19.4 §18.4 债务表更新

| 段 | R58 | **R59** |
|---|---|---|
| L1/L2/L3-a / handoff_ready / 定理 R | 已达成 | **全部不变** |
| `target_build_script_ready` | 未登记 | **true** |
| `compat_loader_aliases` | 未登记 | **57/57** |
| `b4_import_break` | 未登记 | **BYPASS_PROVIDED_NOT_FIXED** |
| `so_branch_cpu_rehearsal` | 未登记 | **9/9 + PARTIAL + D1** |
| `migration_selfevol_compat` | 未登记 | **ACHIEVED_INTERFACE_ONLY（6/6）** |
| `selfevolution_achieved` / `contract_released` | 未登记/false | **false / 仍 false** |
| L3-b 设备二进制 / 设备 9 项 | BLOCKED | **仍 BLOCKED** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（不升级里程碑）、
`g8_cleared=false`。P1–P6 表不变。

### 19.5 五条线互不冒充（延续 §18.5）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 **代码闭合 + 接口兼容**
—— **都不是新的能力线**。
新增 **S30**（兼容层不得冒充真实 1B 迁移 / 自进化 / RSI）、
**S31**（CPU .so 接线预演不得冒充设备二进制已验）。
按 S10，上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍**不进自研证据链**；本轮新增 5 份代码零 `safetensors` /
零 `self_attn` / 零上游仓库名引用。

### 19.6 torch 口径诚实差异

R59 独立验证器 `probe_module_loaded=false` 但
**`torch_imported=true` 是正向断言**（被验证对象是 torch
模型迁移桥 + Unity 模型）。四层口径如实登记：
R55/R57/R58 `false`、R56/R59 `true`（必要）。
25/25 污染负例全 REJECT，容差由验证器硬编码 `1e-4`
（不随 witness 放宽）。

### 19.7 下一件（真的只剩硬件与授权）

1. **目标机**：`bash scripts/r59_target_build.sh <cuda|hip>` →
   PTX/HSACO → 设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
2. **维护侧另一 PR**：修 B4 两处改名；
3. **G1–G7 / M3** 实证债；
4. **若要自进化真跑 / 严格 RSI**：需用户显式授权放弃契约 C
   （R58 价目表 6 项同步作废）、另开分支，接真实开放世界经验（A1）。

**做完 ①②③ 仍不是严格 RSI；只有 ④ 才是换路，
且不是本轮擅自做的事。**

---

## 20 R60：B5 真 bug 审计 + 受控合成闭环（§0–§19 原文保留）

用户「继续」。契约先于代码
（`docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md`），
验收 88/88（主链 V26 → 188/188）。
R49–R59 十一层报告结论一份不改。

### 20.1 ★ B5：让「自进化」功能上空转的真 bug

R59 的 C5 只验了「专家槽 +1 / 主干逐位不变」，没验发布后前向。
R60 真跑闭环后抓到：

```
原仓库 publish_expert 后
  experts 1→2，但 router.num_experts 仍 1、proj 仍 (1,128)
  logits max|Δ| = 0.0（逐位相同）→ 发布是空操作
  save/load → RuntimeError: size mismatch [1,128] vs [3,128]
```

根因：`unity/model.py::_add_expert` 只 append `experts`，
从不扩 `router`；前向只遍历 `router.num_experts` 个专家。
**R59 C5 口径显式收窄**：槽位 +1 与主干不变仍真，
「行为改变」在原仓库为 False；R59 报告一字不改，收窄写进 §22/§20。

### 20.2 补丁：只交付 diff，不写回仓库

`docs/R60_SPAWN_ROUTER_DESYNC.patch`（4 hunks）：
`_add_expert` 追加调用 `_expand_router_for_new_expert()`，
按 `len(experts)` 扩 `proj`、旧行逐位 `copy_` 保留、
新行 `std=0.01`、同步 `num_experts`/`top_k`。

本机证据：`patch --dry-run` → `patch`（临时副本）→
`py_compile` → `spec_from_file_location` 重载补丁后源码 → 真跑：

| | 原仓库 | 补丁副本 |
|---|---|---|
| router | 1 / (1,128) | **2 / (2,128)** |
| 发布后 logits Δ | **0.0** | **≈2.3e4** |
| 旧路由行 | — | **逐位保留** |
| save/load | **RuntimeError** | **OK** |

状态 `FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`；
`simplcore/unity/model.py` 一行不改，维护侧另开 PR 落地（治理⑪）。
`2.3e4` 是故意 ×3.7 强扰动，只证明新专家进入前向，**不是质量提升**。

### 20.3 ★ 受控合成闭环 7/7（补丁副本上真跑）

基座 = R59 迁移产物，合成 codec `ord(c)%V`，
3 组确定性域文本，`lr=1e-2`。

```
E1 主干 6 阶段逐位 sha256 不变 + purity 两断言
E2 3 域各 12 窗口 /(1,8) batch / 签名互异 / 零真实经验
E3 候选专家真梯度训练，参数 hash 变化（有效步数 12）
E4 域 A/B ACCEPT → 专家 1→3 → 补丁后前向真变化
E5 人为阈值臂 + 短步臂双 REJECT，专家不增、主干不变
E6 门区分力：base 37.52 / 训练候选 ≈13 / 污染候选 ≈1e10
E7 save/load 恢复 3 专家与 router 维度
```

**如实登记**：有效步数 = `min(steps,len(loader))=12`；
train CE 用 `y.numel()`、eval CE 用 `(y!=-100).sum()`，两者不可相减；
训练与 eval 同批合成 A，是同分布拟合**不是泛化收益**；
污染候选 ×50 的 CE 爆炸仅作门区分力证据。

### 20.4 §19.4 债务表更新

| 段 | R59 | **R60** |
|---|---|---|
| 代码闭合 / 接口兼容 6/6 / 定理 R | 已达成 | **全部不变（C5 口径收窄）** |
| B5 `SPAWN_ROUTER_DESYNC` | 未发现 | **`FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`** |
| 受控合成闭环 | 未跑 | **`VERIFIED_ON_PATCHED_COPY`（7/7）** |
| 真实开放世界自进化 / `contract_released` | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变。
新增 **S32**（合成闭环不得冒充真实自进化/RSI/任务收益）、
**S33**（B5 补丁不得冒充主干更新律改写/设备已验/G8 销账）、
**S34**（未打补丁的原仓库不得宣称闭环已闭合）。

### 20.5 六条线互不冒充（延续 §19.5）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 **B5 审计 + 受控合成闭环** —— **都不是新的能力线**。
按 S10，上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍不进自研证据链；本轮新增代码零 `safetensors` /
零 `self_attn` / 零上游仓库名引用。

### 20.6 下一件

1. **维护侧另一 PR**：把 B5 补丁落到真实 `unity/model.py`（与 B4 一起）；
2. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
3. **G1–G7 / M3** 实证债；
4. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①②③ 仍不是严格 RSI；只有 ④ 才是换路，
且不是本轮擅自做的事。**

---

## 21 R61：8 轮 held-out + 门口径错位 + 递归加速实测（§0–§20 原文保留）

用户「继续」。契约先于代码
（`docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md`），
验收 77/77（主链 V27 → 195/195）。R49–R60 十二层报告一份不改。

### 21.1 补 R60 自登记的缺口

R60 §2.1 写明「训练与 eval 同批合成 A，是同分布拟合，无 held-out」。
R61 做 8 轮连续自进化：每轮 `T_t` 训练 / `H_t` **未见域**做门 /
`H*` 固定探针，三批互不相交（17 批签名互异）。
**真正面：held-out 门 8/8 ACCEPT**，候选在未见文本上 CE 显著低于裸主干。
但仍是合成字符分布，**不是真实任务收益、不是自然语言泛化**。

### 21.2 ★ ★ 真负面：`GATE_EVAL_INFERENCE_MISMATCH`

三臂 CE 实测（同一 `H_t`）：

```
门用 cand_ce              ≈17
强制路由到最新专家         ≡ cand_ce（逐位等价）
发布后默认 MoE 路由        ≈49–63   → gap +31.75 ~ +46.18
```

既有门 `evaluate_standalone(base,head,cand,H)` 评的是
「主干 + 单候选、绕开 router」＝**强制路由口径**；
`publish_expert` 后真实推理走 `UnityModel.forward` 的
`MoE 路由（top_k=1，全体专家）`，**不是同一函数**。
门 ACCEPT **不保证发布后默认模型达到门所测收益**。
候选本身有效（强制路由≈17 vs 裸主干≈37），
收益被 router 稀释：`ExpertRouter.proj` 构造期随机后从不训练，
R60 补丁新行也是 `std=0.01` 小随机。
登记为 **G9 工程债**，本轮只诊断、**不改既有演化语义**。

### 21.3 ★ 真负面：8 轮实测无递归加速

固定 `H*` 上 `C[0..8]` 非单调，Δ 有正有负、Δ² 交替变号，
「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据 **False**；
专家 `1→9` 是线性加槽。
P4 由「无观测」收紧为「**8 轮实测无加速**」；
定理 R（`C ⊢ ¬RSI`）结论不变、零 `NOT_MEASURED` 依赖，
本轮**不翻案**。

### 21.4 §19.4 债务表更新

| 段 | R60 | **R61** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 审计 / 闭环 7/7 | 已达成 | **全部不变** |
| held-out 门 | 未跑 | **8/8（合成域）** |
| 门口径 vs 推理口径 | 未发现 | **`GATE_EVAL_INFERENCE_MISMATCH`** |
| P4 递归加速 | 无观测 | **实测无（`NO_RECURSIVE_ACCELERATION_MEASURED`）** |
| 真实开放世界自进化 / 契约 | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变（P4 口径收紧）。
新增 **S35**（held-out 不得冒充真实任务收益 / 泛化）、
**S36**（门 CE 不得冒充发布后模型 CE）、
**S37**（线性加槽不得冒充递归加速）。

### 21.5 六条线互不冒充（延续 §20.5）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 B5 审计 + 受控合成闭环、R61 **8 轮 held-out + 门口径错位 +
递归加速实测** —— **都不是新的能力线**。
按 S10，上游 `MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）
仍不进自研证据链；本轮新增代码零 `safetensors` /
零 `self_attn` / 零上游仓库名引用。

### 21.6 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实 `unity/model.py`；
2. **G9**：门改「发布后 MoE」口径或训练 `router.proj`；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①–④ 仍不是严格 RSI；只有 ⑤ 才是换路，
且不是本轮擅自做的事。**

---

## 22 R62：G9 影子门 / router 训练 / 累计结构性损害（§0–§21 原文保留）

用户「继续」。契约先于代码
（`docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md`），
验收 84/84（主链 V28 → 202/202）。R49–R61 十三层报告一份不改。

### 22.1 把 G9 从「登记」推到「副本对照」

R61 把两种修复方向登记为 G9 工程债并写明「只诊断、不写回」。
R62 在 **R60 补丁后的临时副本** 上跑实 8 轮 2×2 对照：
五臂 CE（裸主干 / 既有门 / 当前 MoE / **发布后 MoE 实测** / oracle），
三门基线（原门 / 影子门·裸主干 / 影子门·当前模型），
双 arm（A 既有语义 / B 每轮训练 `router.proj`，只在副本对象上）。

### 22.2 ★ ★ 门基线二分

```
G_orig           8/8 ACCEPT
G_shadow_base    0/8 ACCEPT   ← 真实推理口径 + 裸主干基线
G_shadow_current 8/8 ACCEPT   ← 真实推理口径 + 当前模型基线
```

发布后默认 MoE 始终比裸主干差 **+12.28 ~ +33.14 CE**；
当前模型被初始随机专家拖到 74–80（裸主干仅 37–40），
所以「相对当前模型」是改善、「相对裸主干」是净损害。
**门是否通过完全取决于基线口径**，既有实现拿裸主干作基线
却测强制路由，两头都不对齐。门用发布后实测 CE 离线重放，
不是近似预演。

### 22.3 ★ 累计损害 + oracle + 方案 B

`gap_to_base` 8/8 全正、从 +12.276 扩到 +33.139；
`oracle_min ≡ cand_ce`（8/8）→ 问题完全在路由选择。
方案 B（训练 `router.proj`）把默认 MoE 拉低 **23–33 CE**，
但 8/8 仍达不到 oracle，差距 **+8.61 → +20.76** ——
**G9 不是改一处就修好**，方案 A/B 需联合设计。

新发现 **`PUBLISH_ROUTER_ROW_STOCHASTIC`**：R60 补丁用
`normal_(std=0.01)` 初始化新增路由行，同一候选发布两次新行逐位不同
（同步 RNG 则相同）→ 发布结果带随机性，故门必须用发布后实测 CE
或同步 RNG 才能精确重放。这是此前十三层未登记的实现细节，
如实补齐、**不改 R60 任何结论**。

### 22.4 ★ 真实推理口径仍无递归加速

```
C  = [75.399, 76.356, 76.694, 75.950, 75.551, 76.271, 68.799, 70.665, 70.519]
Δ² = [+0.618, +1.083, -0.345, -1.119, +8.192, -9.338, +2.012]
```

「连续 ≥3 轮 `Δ²>0 且 Δ>0`」仍 False，`C` 非单调。
P4 **第二次独立实测无加速**，定理 R（`C ⊢ ¬RSI`）不变、**不翻案**。

### 22.5 §19.4 债务表更新

| 段 | R61 | **R62** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| `GATE_EVAL_INFERENCE_MISMATCH` | FOUND | **不变，根因 8/8 实测等价** |
| G9 方案 A / 方案 B | 未跑 | **0/8 / 8/8；部分修复 8/8 未达 oracle** |
| 发布路由行随机性 | 未登记 | **`FOUND_LOCAL_VERIFIED`** |
| 累计结构性损害 | 未量化 | **8/8 为正，总体扩大** |
| P4 递归加速 | 实测无 | **第二次独立实测无** |
| 真实开放世界自进化 / 契约 | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变。
新增 **S38**（方案 B 不得冒充真实收益 / G9 全修 / RSI）、
**S39**（0/8 不得冒充门 bug / R61 作废）、
**S40**（Δ² 非单调不得冒充定理 R 证明 / P4 达成）。

### 22.6 六条线互不冒充（延续 §21.5）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 B5 审计 + 受控合成闭环、R61 8 轮 held-out + 门口径错位、
R62 **G9 双方案对照 + 累计损害 + 路由行随机性** ——
**都不是新的能力线**。按 S10，上游
`MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）仍不进自研证据链；
本轮新增代码零 `safetensors` / 零 `self_attn` / 零上游仓库名引用。

### 22.7 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实 `unity/model.py`；
2. **G9 联合修复**：影子门基线 + 训练 `router.proj` + 路由行随机性
   三者联合设计，本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①–④ 仍不是严格 RSI；只有 ⑤ 才是换路，
且不是本轮擅自做的事。**

---

## 23 R63：跨 5 seed + 发布方差量化 + 回滚可逆性（§0–§22 原文保留）

用户「继续」。契约先于代码
（`docs/R63_MULTISEED_ROLLBACK_CONTRACT.md`），
验收 96/96（主链 V29 → 210/210）。R49–R62 十四层报告一份不改。

### 23.1 补两处 R62 留下的缺口

R62 把「**或回滚**」列为 G9 联合修复的第三个选项但从未验证；
R60–R62 的全部关键结论都建立在 **seed=0 单种子**上。
R63 在 R60 补丁副本上做三组独立实验（治理⑪，不写回仓库）：

- **组 A**：5 个独立 RNG seed 各 8 轮，复现 R62 的 10 条核心关系；
- **组 B**：同一候选独立发布 K=8 次，量化下游默认 MoE CE 方差；
- **组 C**：静态接口审计 + (a) 漏调 `release` 的 5 步回滚 /
  (b) 完整 6 步回滚 / (c) 8 轮「发布→不完整回滚」累积。

### 23.2 ★ 5/5 seed 稳健

| seed | G_orig | G_sb | G_sc | gap全正 | gap扩大 | oracle≡cand | B全改善 | B未达oracle | Δ²加速 | C单调 |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0–4（全 5 个） | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |

R62 的门基线二分、累计损害、oracle≡cand、方案 B 部分修复、
Δ² 无加速**不是单种子偶然**。但 5 seed 共用同一确定性合成 codec
`ord(c)%V` 与同一分区生成式 → **跨 seed ≠ 跨任务 / 真实分布 /
自然语言泛化**（S41）。定理 R（`C ⊢ ¬RSI`）不变、**不翻案**。

### 23.3 ★ 发布随机性量化

```
K=8 独立发布 CE = [49.158, 47.786, 48.764, 46.558,
                  51.501, 49.164, 53.090, 51.427]
range = 6.531   std = 2.022   28 对新路由行 0 对相同
```

把 R62 只定性的 `PUBLISH_ROUTER_ROW_STOCHASTIC` 翻译成
**下游行为方差**：同一输入会得到不同行为。
R62「门须用发布后实测 CE 或同步 RNG」的理由更硬，
但不确定性**未消除**（S42）。

### 23.4 ★ ★ `PUBLISH_NO_NATIVE_UNDO`（G10）

静态审计：`UnityModel` **无** `rollback`/`remove_expert`/
`pop_expert`/`undo`；`WeightBudget` **有** `release(n)`
（docstring 明写「模块卸载/回滚时使用」）—— **有素材、没接线**。

| 对照 | 结果 |
|---|---|
| (a) 5 步漏 `release` | `state_dict` **逐位干净**、`full_state` 脏、预算泄漏 **196,866** |
| (b) 6 步含 `release` | `full_state` **逐位恢复 True**、预算恢复 True |
| (c) 8 轮累积 | **8/8 每轮 state_dict 都看起来干净**，泄漏单调涨到 **1,574,928** |

**★ ★ 只校验 `state_dict` 的审计会被完全骗过**：
参数哈希逐位回到基线，预算状态已静默泄漏 8 次、无异常无警告。
R62 列为选项的「回滚」**可行但不免费、不原生** → 登记 **G10**：
需原生 `remove_expert`（原子 6 步）或验收失败路径强制 `release`。
本轮只诊断、不写回。

### 23.5 §19.4 债务表更新

| 段 | R62 | **R63** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 门基线二分 / 方案 B / 累计损害 | seed=0 | **5/5 seed 稳健** |
| 发布路由行随机性 | FOUND（定性） | **量化 range 6.531 / std 2.022** |
| 发布回滚 | 未验证 | **6 步逐位可逆；无原生撤销；漏 release 静默泄漏** |
| `PUBLISH_NO_NATIVE_UNDO` | 未登记 | **`FOUND_LOCAL_VERIFIED`（G10）** |
| P4 递归加速 | 第二次实测无 | **第三次 / 跨 5 seed 一致无** |
| 真实开放世界自进化 / 契约 | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变。
新增 **S41**（跨 seed 不得冒充真实泛化 / RSI / 定理 R 证明）、
**S42**（方差量化不得冒充不确定性消除 / G9 全修）、
**S43**（完整回滚不得冒充发布完全可逆 / 参数哈希足够 / G10 不成立）。

### 23.6 六条线互不冒充（延续 §22.6）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 B5 审计 + 受控合成闭环、R61 8 轮 held-out + 门口径错位、
R62 G9 双方案对照 + 累计损害 + 路由行随机性、
R63 **跨 5 seed 压力复现 + 发布方差量化 + 回滚可逆性/G10** ——
**都不是新的能力线**。按 S10，上游
`MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）仍不进自研证据链；
本轮新增代码零 `safetensors` / 零 `self_attn` / 零上游仓库名引用。

### 23.7 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实 `unity/model.py`；
2. **G9 联合修复 + G10 原子撤销**：影子门基线 + 训练 `router.proj` +
   路由行随机性 + 原生 `remove_expert`，本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①–④ 仍不是严格 RSI；只有 ⑤ 才是换路，
且不是本轮擅自做的事。**

---

## 24 R64：G9 联合修复消融 + G10 回滚闭环（§0–§23 原文保留）

用户「继续」。契约先于代码
（`docs/R64_G9_JOINT_ABLATION_CONTRACT.md`），
验收 102/102（主链 V30 → 218/218）。R49–R63 十五层报告一份不改。

### 24.1 补 R62/R63 留下的缺口

R62 把两条 G9 修复方向分别跑了、R63 量化了路由行随机性并抓出
`PUBLISH_NO_NATIVE_UNDO`（G10），但**从未把几味药合起来跑**，
也没回答「G9 到底缺哪几味」。R64 在 R60 补丁副本上做
**5 seed × 6 策略 × 8 轮消融矩阵**（治理⑪，不写回仓库）：

| 策略 | B 训练 router | S 同步 RNG | G 发布后实测门 | U 回滚 | 第 7 步快照 |
|---|---|:---:|:---:|:---:|:---:|
| A 既有 | ✗ | ✗ | ✗ | ✗ | ✗ |
| E 仅 S+G | ✗ | ✓ | ✓ | ✗ | ✗ |
| B 仅训练 router | ✓ | ✗ | ✗ | ✗ | ✗ |
| C 联合 B+S+G | ✓ | ✓ | ✓ | ✗ | ✗ |
| D 联合+6 步回滚 | ✓ | ✓ | ✓ | ✓ | ✗ |
| F 联合+7 步回滚 | ✓ | ✓ | ✓ | ✓ | ✓ |

### 24.2 ★ ★ 消融：B 是门翻转的必要条件

| seed | A | **E** | B | **C** | D | F |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8 | **0** | 8 | **6** | 6 | 7 |
| 1 | 8 | **0** | 8 | **7** | 7 | 7 |
| 2 | 8 | **0** | 8 | **7** | 7 | 7 |
| 3 | 8 | **0** | 8 | **8** | 8 | 8 |
| 4 | 8 | **0** | 8 | **8** | 8 | 8 |

**E（仅同步 RNG + 发布后实测门）5/5 seed 0/8** →
单独「消除随机性 + 对齐门口径」完全不能修门，
**训练 `router.proj` 是必要条件**。
B 把末轮 `gap_to_base` 从 A 的 +24~+31 压到 -8~+1（门语义未变）。
**C（B+S+G）5/5 seed 6~8/8** → 门从 0/8 翻成多数接受，
三处必须同时改。但 C 的 `post - oracle` 末轮 **5/5 全正**
（+9.89 ~ +18.95 CE）→ **G9 仍是部分修复**（S44）。

### 24.3 ★ ★ 门的判定没有执行力 + 回滚新难点

| | 接受数 | 专家数 | 预算 |
|---|---:|---:|---:|
| C（无撤销入口） | 6~8/8 | **9** | **1,771,794** |
| D / F（完整回滚） | 6~8/8 | **1+接受数** | **(1+接受数)×196,866** |

C 与 8/8 全接的 A/B/E 逐位相同 —— **门说拒绝，被拒的发布仍挂在模型上**，
判定等于白做。D/F 回滚后 5/5 专家数/预算逐位干净 → G10 必须修的量化理由。

**★ 但方案 B 让 6 步回滚失逐位可逆**：训练 `router.proj` 是全局的，
旧路由行最大差 **0.086862**；R63 验证过的 6 步结构回滚
`full_state` **不恢复**，必须再加「发布前 `router.proj` 快照」的**第 7 步**
（F）才逐位恢复。这是 R63 未覆盖、R62 联合方案完全没提的交叉难点（S47）。

### 24.4 ★ S 单元 / P4 第四次

同步 RNG 后两次发布**新行逐位相同、CE 逐位等价**（49.1584/49.1584）；
K=8 独立发布对照 range **11.1178** / std **3.2674** / 28 对 **0 对相同**
（R63 口径 6.531/2.022，结论一致）。**单独 S 不修门**（S45）。

**5 seed × 6 策略 = 30 条 C 序列**，Δ² 判据 **30/30 False**、全非单调。
P4 **第四次独立实测无加速**，定理 R（`C ⊢ ¬RSI`）不变、**不翻案**。
5 seed 共用同一确定性合成 codec 与分区生成式 →
**跨 seed 稳健 ≠ 跨任务 / 真实分布 / 自然语言泛化**（S41 延续）。

### 24.5 §19.4 债务表更新

| 段 | R63 | **R64** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 门基线二分 / 方案 B / 累计损害 | 5/5 seed 稳健 | **6 策略消融，必要条件定位** |
| 发布路由行随机性 | 量化 6.531 | **同步 RNG 逐位可复现（对照 11.118）** |
| 发布回滚 / `PUBLISH_NO_NATIVE_UNDO` | G10 登记 | **门判定无执行力量化；6 步失逐位可逆，须 7 步快照** |
| 联合修复 B+S+G | 未跑 | **5/5 seed 门 0/8 → 6~8/8，仍 5/5 未达 oracle** |
| P4 递归加速 | 第三次 / 跨 5 seed 无 | **第四次 / 30 条序列一致无** |
| 真实开放世界自进化 / 契约 | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变。
新增 **S44**（门翻转不得冒充 G9 全修 / 真实收益 / RSI）、
**S45**（同步 RNG 不得冒充不确定性消除 / 单味药修门）、
**S46**（预算干净不得冒充发布完全可逆 / 回滚回到裸主干 / G10 已修）、
**S47**（6 步结构回滚不得冒充逐位可逆）。

### 24.6 六条线互不冒充（延续 §23.6）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 B5 审计 + 受控合成闭环、R61 8 轮 held-out + 门口径错位、
R62 G9 双方案对照 + 累计损害 + 路由行随机性、
R63 跨 5 seed + 发布方差量化 + 回滚可逆性/G10、
R64 **G9 六策略消融 + 门执行力 + 7 步回滚新难点** ——
**都不是新的能力线**。按 S10，上游
`MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）仍不进自研证据链；
本轮新增代码零 `safetensors` / 零 `self_attn` / 零上游仓库名引用。

### 24.7 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实 `unity/model.py`；
2. **G9 联合修复 + G10 原子撤销**：本轮给出**最小充分集** =
   训练 `router.proj`（B）+ 同步 RNG（S）+ 发布后实测 CE 门（G）+
   原生 `remove_expert` **7 步**（含发布前 router 快照），
   四者缺一不可，本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①–④ 仍不是严格 RSI；只有 ⑤ 才是换路，
且不是本轮擅自做的事。**

---

## 25 R65：门翻转的含金量审计（§0–§24 原文保留）

用户「继续」。契约先于代码
（`docs/R65_GATE_CALIBRATION_CONTRACT.md`），
验收 114/114（主链 V31 → 226/226）。
R49–R64 十六层报告一份不改。

### 25.1 补 R64 留下的缺口

R64 把影子门从 0/8 翻成 6~8/8 并给出最小充分集，
但只数了**接受数**，没问「基线对不对」和「门准不准」。
R65 在 R60 补丁副本上做 **5 seed × 7 策略 × 8 轮消融**
（治理⑫，不写回仓库），新增第 7 策略 H：

| 策略 | B | S | 门基线 | U | 第 7 步 |
|---|---|:---:|---|:---:|:---:|
| A / E / B / C / D / F | — | — | R64 六策略 | — | — |
| **H** | ✓ | ✓ | **`g_pre`（发布前当前模型）** | ✓ | ✓ |

### 25.2 ★ 基线错位与量级来源

`pre_ce − base_ce` 恒 **+34~40 CE**（逐轮 +36.83/+39.43/+38.34/
+36.34/+37.25/+37.76/+37.21/+36.37，不随轮次增长）：
用裸主干卡发布 = 拿一个此刻不存在、且永远好约 37 CE 的参照物。

**门翻转的量级完全由 B 造成**：无 B 的 E 全 0/8 `g_base`、
有 B 的 C 5/5 seed ≥5/8；S/G 只管判定纪律与可复现性，
不改变 `post_raw` 量级。R64「三者缺一不可」细化为
「B 负责量级跨域，S/G 负责判定纪律」，**不翻案**。

### 25.3 ★ ★ 混淆矩阵退化与第五味药反噬

以 `should = (pre_ce − post_raw > tol)` 作金标准，
**280 对**中 `TN≡0`、`FP≡0`、累计损害 `≡0`，
A/B/C/D/F/H 的 precision **恒 1.000** ——
金标准无负例，**门的判别力在当前合成设定下不可判定**（S48）。

**H 反噬**：`g_pre` 比 `g_base` 松约 37 CE，
5/5 seed **8/8 全接**，专家恒 9、预算恒 1,771,794，
与 A/B 逐位相同、回滚零触发 → **退化成「不设门」**，
G10 执行力问题原样复发（S49）。**继续调门不是出路**。

**回滚轨迹**：C/F 的 `pre_ce` 在 3 个 seed 分叉且方向不定，
H 因全接回滚从未触发、轨迹 ≡ C（S50）。

### 25.4 §19.4 / §24.5 债务表更新

| 段 | R64 | **R65** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 六策略消融 / 必要条件 | 已达成 | **逐位复现 + 机制分层** |
| 门基线口径 | `g_base`（裸主干） | **恒定 +34~40 鸿沟量化；新增 `g_pre` 对照** |
| 门判别力 | 只数接受数 | **280 对混淆矩阵，TN≡0 / precision 恒 1.000** |
| 第五味药 | 未跑 | **H 8/8 全接退化成不设门** |
| 回滚轨迹反事实 | 未跑 | **C/F 分叉方向不定；H 零触发** |
| 发布回滚 / G10 | 门判定无执行力 | **原样复发（H 预算与全接逐位相同）** |
| P4 递归加速 | 第四次 / 30 条无 | **第五次 / 35 条序列一致无** |
| 真实开放世界自进化 / 契约 | false / false | **仍 false / 仍 false** |
| L3-b 设备二进制 / G1–G7 / M3 1B | BLOCKED | **仍 BLOCKED** |

`g8_cleared=false`；P1–P6 表不变。
新增 **S48**（接受数上升不得冒充门质量提升 / 判别力验证 / RSI）、
**S49**（反事实基线不得冒充更正确的门 / 最小充分集补全 / G10 已修）、
**S50**（回滚轨迹分叉不得冒充无损重来 / 稳定收益 / G10 已修）。

### 25.5 六条线互不冒充（延续 §24.6）

§16.5 五条线 + R54 纠偏、R55 分层、R56 环境补齐、
R57 L3 分层、R58 交接/定理 R、R59 代码闭合 + 接口兼容、
R60 B5 审计 + 受控合成闭环、R61 8 轮 held-out + 门口径错位、
R62 G9 双方案对照、R63 跨 5 seed + 发布方差量化 + G10、
R64 六策略消融 + 门执行力 + 7 步回滚、
R65 **门翻转含金量审计 + 混淆矩阵退化 + 第五味药反噬** ——
**都不是新的能力线**。按 S10，上游
`MiniCPM5-1B-TS2SC`（v10.3，219/219 COPY）仍不进自研证据链；
本轮新增代码零 `safetensors` / 零 `self_attn` / 零上游仓库名引用。

### 25.6 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实 `unity/model.py`；
2. **G9 联合修复 + G10 原子撤销**：R64 最小充分集
   （训练 router + 同步 RNG + 发布后实测 CE 门 + 原生 7 步撤销含
   router 快照）+ R65 补充：**门基线不是靠继续调门能补全的**、
   **要评估门必须先有「该拒」的负例样本**；本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 ①–④ 仍不是严格 RSI；只有 ⑤ 才是换路，
且不是本轮擅自做的事。**


---

## R66 · 回到架构内生：可写转移的负面结果（不借上游、不借外壳）

本轮证据量**完全由本仓架构自己跑出来**：纯 NumPy 的 O(1) 二阶递推、合成
4-pair 指针、5 seed × 7 臂、独立子进程重算。零上游 1B 权重、零 safetensors、
零手填分数、零 torch 依赖（新模块与探针均零 torch）。

与 R49 的「端到端自研主干」同一纪律，但问的是更靠前的一层：**常数状态类
的信息损失究竟发生在哪一步**。答案是——不在 KV 大小，甚至不在「状态能不能
被写入」，而在**写入值与读出地址的绑定**：单独把转移改成内容可写，
0.2500 → 0.1593；允许缓存随 L 增长并加查询×历史交互，立刻 0.9880。

这把 R58 定理 R 的「封闭反馈 / 有限改进者空间」又往下锚了一层：**改进一个
内部机制而不改进与它配对的读出，净收益可以为负**。它是工程事实，不是
关于 RSI 的新主张；P3–P6 四项定义性不成立一项未动，严格 RSI 仍
`NOT_ACHIEVED`。

新增停止条件 S51–S55 见 `docs/RSI_STOP_CONDITIONS.md` §28；完整契约见
`docs/R66_WRITABLE_STATE_CONTRACT.md`。另如实登记 **G13**：从干净 HEAD 冷启动
全链会触发 11 条链内级联 FAIL（源头是历史脚本把环境故障硬编码为必须为真），
不是 R66 引入、不是能力回退；41 份历史报告恢复 HEAD 原版，主链报告保留
226/226，不虚报 234/234，证据见 `docs/R66_G13_CHAIN_REPRO.json`。
下一件是 **G13 维护侧修复**、**G12**（让读出地址也可写，转移+地址成对再跑同一
对照）与 **G11**（设备侧 chunked scan），以及 B4/B5/B6 维护侧 PR。做完仍不是严格 RSI。


---

## R67 · 成对可写也跨不过去：把「绑定层」再往下锚一层

证据量仍**完全由本仓架构自己跑出来**：纯 NumPy 的 O(1) 二阶递推、合成
4-pair 指针、5 seed × 9 臂、独立子进程重算。零上游 1B 权重、
零 safetensors、零手填分数、零 torch 依赖。

R66 说「单独开转移只注入噪声，分水岭大概是转移+地址成对可写」。
R67 把地址也打开，三个 R66 锚点逐位复现、等参数安慰剂逐位一致，
结果 `pair_split 0.1613` 仍低于只读基线 `0.2500`；状态加宽 8× 反而
`0.1467`；只有随 L 增长的 `query × history` 可寻址表到 `0.9880`。

这把 R58 定理 R 的「封闭反馈 / 有限改进者空间」又往下锚了一层：
**在固定共享读出基下，改门、改成对、加宽常数状态，都只是重排同一份
被压缩的信息；真正缺的是按内容寻址的结构，而它必须随内容数量增长。**
这是工程事实，不是关于 RSI 的新主张；P3–P6 四项定义性不成立一项未动，
严格 RSI 仍 `NOT_ACHIEVED`。

新增停止条件 S56–S59 见 `docs/RSI_STOP_CONDITIONS.md` §29；完整契约
（判据预注册 + 实测后追加 §10）见 `docs/R67_WRITABLE_ADDRESS_CONTRACT.md`。
下一件是 **G13 维护侧落地**、**G14**（训练 λ/α 投影，检验「结构可写性
下界」是否只是优化问题）、**G11** 设备侧 chunked scan，以及 B4/B5/B6/B7
维护侧 PR。做完仍不是严格 RSI。


---

## R68 · 从「审计 RSI」转向「把有界部分做进架构、把边界证成定理」

前面 R49–R67 的证据全部在 `docs/` + `scripts/` 探针里；本轮把**有界自改写**
做成 `core/arch/` 一等公民，并把 R58 定理 R 加强为 **T1 Ψ-不变式**：
`∀n≥0: ¬RSI(Ψⁿ(σ))`。证据量仍完全由本仓架构自己跑出来（有限空间穷举
46656 个评分函数 + NumPy 矩阵秩 + 独立子进程重算），零上游 1B 权重、
零 safetensors、零手填分数、零 torch 依赖。外部论文 2611.21885 按 S10
只作动机与对照。

最值钱的一条是**抓出自己预注册判据过强**：T2(c)「Δ² 判据恒 False」被
穷举证伪（反例 `v=[0,0,0,0,1,3]` → `deltas=[0,0,1,2]`），如实收窄为
「无可持续递归加速」，并撤回「R50–R65 实测是定理推论」的错误升级。
这比多一条绿更好：契约先于代码的作用就是让过强的宣称被自己的数据抓出来。

T3 把 R67 的 WIDE_NO_GAIN 从合成实验提升为结构必要条件
`N ≤ min(m,d)`，实测 `d=16` 连 `m=64 / N=32` 都卡死 —— **加宽状态维度
不能替代按内容寻址的读出结构**。这与定理 R 一起，把「继续加模块到不了
RSI」从判定升级为可证的不变式。

下一件：B8 registry 接线、G13 维护侧合入与冷启动复跑、G16 非线性读出
紧界、G17 O(1) 自诊断证据量上界、G11/G14/L3-b 与 G1–G7 实证债。
做完仍不是严格 RSI。


---

## R69 · 继续完善：把「必要界」证成定理，把假绿抓出来

R68 把有界自改写做进 `core/arch/` 并证成 T1–T4；R69 收三笔债：

1. **G13 冷启动级联复跑**：R67 全仓 tar 2540 文件超时 → 依赖闭包最小副本。
   本轮最重要的是**抓出第一次「全绿」是假绿**（3 个 suite exit=1 却读
   物化的历史报告），并加四重门：`ast.literal_eval` 解析补丁、
   `py_compile` 真编译、闭包纳入全部扩展名资产与 `.gitignore`、
   记录 mtime/bytes 判真重写（不删文件）+ 三重判定。
   补丁仍未落地，副本绿不等于主链绿。
2. **G16 → T5**：`N ≤ m·b/log₂Q` 是鸽巢原理下的**一般必要界**，覆盖
   非线性读出；R68 T3 的 `N ≤ min(m,d)` 是其线性特例。预注册
   「`N ≤ m` 对非线性也成立」被穷举证伪（最小反例 `m=4,b=4,Q=2,N=5`），
   如实收窄，可训练性留 **G18**。
3. **G17 → T6**：`D ≤ m·b`。O(1) 状态搬不动 27B 级长上下文自诊断
   （2048 位上界 vs ≥16,384 位保守下界，8.0×）。这是上界对照，不是
   实测能力比较，紧性留 **G19**。
4. **B8**：交付接线规格，3/3 锚点与真实 HEAD 逐字命中，明确
   `NOT_A_MIXER`，`landed=false`，不改既有源码一行。

契约先于代码连续两轮抓出自己过强的预注册判据（R68 T2(c)、R69 T5(b)），
以及一次假绿。这比多一条绿更能说明证据链是可信的：**它会被自己的
数据否掉**。

下一件：维护侧合入 G13 补丁与 B8 接线、干净 HEAD 冷启动全链；
G18 非线性读出可实现性 / 训练 / 碰撞率；G19 真实任务紧性；
G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

**v7 实测收尾**：G13 副本闭包 2540→665、补丁真编译、干净环境谓词对照
4/4、V22–V26 五套 exit 全 0 且报告全部真重写（78/78、78/78、87/87、
83/83、88/88）→ `G13_CASCADE_ALL_GREEN`；V35 36/36、67/67 负例全
REJECT。补丁仍未落地，`g13_fixed=false`，主链 226/226 不虚报。

---

## R70 · 容量不变式：把「自进化」与「表达力天花板」正式分开

R68 把有界自改写做进 `core/arch/` 并证成 T1–T4，R69 证成 T5–T7
（信息论紧界、自诊断证据量上界、Ψ-不变式再确认）并闭合 G13 副本级联。
R70 回答最后一环：**反复跑自改写，能不能把容量上界顶上去？**

- **T8（容量不变式）**：Ψ 只写 θ，`(m,b)` 不在 Θ 中 ⇒
  `∀n≥0: cap` 与 `N_max` 恒定。ast 读 Ψ 真实写入 13 字段、
  4 轮真实 session 逐轮恒定（`cap=2^64`、`N_max=64`、
  `theta_bytes=192`），而 submits 真增长 3→6→9→12 ——
  **规则版本在被替换，容量一个字节没涨**。预注册 T8(c) 强猜测被证伪。
  与定理 R、T1 是逐层加强，不翻案。
- **G18 实测**：可训练光滑读出在 N 接近上界时崩到
  `exact_rate=0.015625`；位提取在 1-LSB 非平凡精度损失下 34/36 行
  不再完全可区分。**抓出 0.5-LSB 平凡通过**（0/36 行状态被改变），
  并修正一次「全称判据误写成存在陈述」的逻辑错误。
  `ideal_int` 恒 1.000 只印证 T5 必要非充分；哈希读出需随 N 增长的
  读出侧表，不是 O(1) 状态。
- **B8**：交付可编译的补丁候选（3/3 锚点 + 3/3 语法），
  `NOT_LANDED`、`NOT_A_MIXER`。

契约先于代码连续三轮抓出自己过强的预注册判据（R68 T2(c)、
R69 T5(b)、R70 T8(c)），以及 R69 六次、R70 两次工程自查。
**证据链会被自己的数据否掉**，这比多一条绿更能说明它可信。

下一件：维护侧合入 G13 补丁与 B8 接线、干净 HEAD 全链复跑；
G18 真实训练动态 / 碰撞率理论 / 硬件友好读出；G19 真实任务紧性；
G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R71 · 真实训练动态：字面成立不等于容量收益

R70 把 G18 跑成「两条预注册强猜测均被证伪 + 抓出 0.5-LSB 平凡通过」，
但留了一条限定：训练臂是**闭式最小二乘**，不是训练动态。
R71 用**真实梯度下降**（η=1/λmax 解析最优固定步长、复用 R70 同一
状态编码）补上最后一寸：

- **T9**：训练动态不突破 T5 的容量界，W 不在 Ψ 域 ⇒ T8 闭包不变式
  对训练动态同样成立；κ–t_eps 数值一致性是标准线性收敛结论的实例化，
  **不称新证明**。预注册「存在动态突破 T5」被证伪。
- **★ 口径陷阱**：G18(c) 按字面**成立**（ratio 中位 1.0），
  但它是**相对自身宽松上界**的比例；绝对 `gd_exact_rate` 仍从
  1.000 崩到 **0.015625**，与 R70 G18(a) 完全一致。
  **字面成立 ≠ 容量收益**，不得外推真实 LM。
- **★ ★ R70 措辞修正**：4 行 gd>lstsq（最大 ratio 1.500128），
  全部未收敛 / 全部 poly_ls —— **MSE 最优 ≠ 离散精确恢复最优**，
  R70 的「宽松上界」在 0/1 指标下不严格。R70 报告 append-only 不改，
  本轮登记收窄并加 S73 语义门。

契约先于代码连续四轮抓出自己过强的预注册判据或口径
（R68 T2(c)、R69 T5(b)、R70 T8(c)、R71 的「宽松上界」措辞），
以及 R69 六次、R70 三次工程自查。**证据链会被自己的数据否掉**。

下一件：维护侧合入 G13 补丁与 B8 接线、干净 HEAD 全链复跑；
G18 碰撞率理论 / 硬件友好读出；G19 真实任务紧性；
G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R72 · 把「全超 attention」变成可证伪判据

R71 补上真实梯度动态后，本轮回答用户「直到全超 attention」这个目标。
处理不是再堆模块：

- **T10 不可全超**：在有限 O(1) 常驻状态下，**存在**任务族
  （精确内容–位置寻址 `N > N_max`）使 attention 必然占优，
  且 `¬Dom` 对 Ψⁿ 闭包与真实梯度动态都不变。鸽巢 + T5/T8/T9 的直接推论，
  与 GPU / 语料 / 目标机无关。定理 R / T8 / T9 是逐层加强，不翻案。
- **18 行实测**：界内两臂皆 1.0，跨界 O(1) 臂按
  `Q^{-(N−N_max)}` 崩到 **0.5 / 0.25 / 0.125**，解析界 18/18 匹配；
  区分力恰在跨过 `N_max` 后出现，预注册 T10(a) 被证伪。
- **★ 七轴记分卡与三层纪律**：机制层超 2 轴、attention 占优 5 轴、
  L2 四轴全部登记（归档 / 上游 / 外部）而**非本地实测**。
  L0 机制层「超」≠ L2 质量层「超」；L1 合成不外推 1B。
  `all_axes_dominant=false`，`complete_beyond=false`。

契约先于代码连续五轮抓出自己过强的预注册判据或口径
（R68 T2(c)、R69 T5(b)、R70 T8(c)、R71「宽松上界」、R72 T10(a)），
以及 R69 六次、R70 三次、R71 一次工程自查。**证据链会被自己的数据否掉**。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED：1B LM / 标准
benchmark / ppl / 配对 CI / 目标机。这是实证债，不是加模块能到达的。

下一件：维护侧合入 G13 补丁与 B8 接线、干净 HEAD 全链复跑；
L2 真实质量轴；G18 碰撞率理论 / 硬件友好读出；G19 紧性；
G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R73 · 从「至少两个配置碰撞」到定量下界

R72 T10 用鸽巢证明 O(1) 常驻状态不可能全超 attention，但没说
**碰撞多少**，也没排除「换个聪明注入能不能压下去」。R73 补上：

- **T11**：`C(g) ≥ max(0, 1 − 2^{m·b}/Q^N)` 且紧；
  `|im(r∘g)| ≤ |im(g)|`；下界只依赖 `arch_status`，
  对 Ψⁿ 闭包与真实梯度动态不变。证明是有限空间计数 + T5/T8/T9。
- **★★ 270 行反直觉结果**：更聪明的注入**只会更差**。
  恒等截断 / 满射均匀 / 随机置换 18/18 取下界；
  `content_hash` 5/18；`proj_sign` **0/18**、最坏 **0.9961**。
  瓶颈在注入侧值域上界，不在读出侧光滑性或训练动态 ——
  这从根上解释了 R70/R71 的可训练读出为何救不了容量。
- **★ G18(d) 证伪**：硬件友好的位提取是三类读出里最好的，
  但 90 行无一行高于解析鸽巢界（跨界最佳 0.5，非硬件仅 0.03125）。
  `N=n_max+1` 的 0.5 是**平凡边界**，判据实测前写死为「严格高于解析界」，
  避免 R71 G18(c) 同型的字面歧义。
- **如实销账**：碰撞率理论与硬件友好读出本轮真做；
  R72 报告的历史 `false` 是当时状态，append-only 不改、不判错。

契约先于代码连续六轮抓出自己过强的预注册判据或口径
（R68 T2(c)、R69 T5(b)、R70 T8(c)、R71「宽松上界」、
R72 T10(a)、R73 G18(d) 字面边界），以及 R69 六次、R70 三次、
R71 一次、R72 一次工程自查。**证据链会被自己的数据否掉**。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED。这是实证债，
不是加模块能到达的。下一件：维护侧合入 G13/B8 补丁、干净 HEAD
全链复跑；L2 真实质量轴；G19 紧性；G11 / G14 / L3-b / G1–G7。
做完仍不是严格 RSI。

---

## R74 · 从「上界对照」到「自诊断分辨率」

R69 T6 给了 `D ≤ m·b` 的上界对照（8.0×），把紧性留给 G19。
R73 证成注入侧碰撞率紧界后，R74 把问题接到 RSI 链路本身：

> 改进策略被替换、被持久、被独立验证器核过，
> 但系统能不能凭自己的 O(1) 状态**分辨当前生效的是哪一档**？

- **T12**：`K_res ≤ min(K,2^{m·b})`，上界在数学上**紧**，
  但紧性构造必须是「显式策略编号 + 硬件友好位提取」两者同时成立
  （21/21；换浮点读出 0/42，又一次印证 T11(b)）。
- **★ ★ 预注册 T12(a′) 被证伪**：C 兼容的内容门控写入
  **0 命中**取到上界。上界紧 ≠ 契约内可达。
  `explicit_code` 是自报外部常量，只作解析天花板。
  这**加强了定理 R**：不仅 ¬RSI，连「自诊断自己在哪个策略」
  的分辨率都被纯度约束压住。
- **G19 判据**：`K=cap` 处上界臂 64 / C 兼容 8 / 冻结对照 1，
  缺口 8.0×。与 R69 的 8.0× 是**不同实体、不同量**，
  数值相近属巧合，不互相销账。
- **如实销账**：R74 给出紧性判定，但 R69 历史 `false` 按
  append-only 不改、不判错，`g19_cleared` 恒 false。

契约先于代码连续七轮抓出自己过强的预注册判据或口径
（R68 T2(c)、R69 T5(b)、R70 T8(c)、R71「宽松上界」、
R72 T10(a)、R73 G18(d) 字面边界、R74 T12(a′)），
以及各轮工程自查。**证据链会被自己的数据否掉**。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED。这是实证债，
不是加模块能到达的。下一件：维护侧合入 G13/B8 补丁、干净
HEAD 全链复跑；L2 真实质量轴；G19 真实任务紧性；
G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R75 · 维护侧合入轮（不再只登记「下一件」）

连续多轮把「维护侧合入 G13 补丁与 B8 接线、干净 HEAD 全链复跑」
写在「下一件」里。R75 真正执行它：

- **白名单制**：相对 R74 基线的既有 `.py` 改动集合恰为 4 个文件，
  逐字等于已验证补丁；`registry.py` / 注意力文件 / 历史报告不动。
  G13 仍是加严不放宽（清洁主机谓词对照 4/4）。
- **B8 是接线不是能力**：default-OFF、NOT_A_MIXER、registry 未污染、
  无默认调用方。规则版本账本不是 mixer，进 registry 会破坏
  `analytic_params()` 预算公式。
- **干净 HEAD 物化真做**：`git archive HEAD` 全树 2597 → 闭包 722，
  487/487 个 .py 编译 OK，静态核对全过。
- **★ ★ 级联真跑 BLOCKED_MISSING_TORCH**：无 torch、0.409 GiB，
  如实登记 `cascade_all_green=null`，不拿 R69 历史副本 5/5 冒充，
  不把 BLOCKED 包装成全绿。这是环境限制，不是能力回退也不是新 FAIL。
- **自查**：磁盘读数取错 overlay 子挂载报出虚拟 1048576.0 GiB，
  修脚本后重跑物化；`lazy_export` 字面量带引号；既有
  `smm_sgc.py` 的 SyntaxWarning 按白名单制不改、如实登记。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED。下一件：
L2 目标机实测、有 torch 的机器上重跑 V22–V26 级联、
G19 真实任务紧性 / G11 / G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R76 · 从「抽象 σ」接到「真实落地路径」

R75 把 B8 三处接线真正落地后，每轮定理仍只是抽象 σ 上的结论，
且接线**从未启用**。R76 把隐含前提变成可证伪判据：

> 沿真实 lazy 导出分支 opt-in 启用一次有界自改写，
> 不变式还成立吗？接线有没有偷偷打开容量 / 自诊断通道？

- **T13**：4 轮真实 session 下规则版本真被替换
  （submits 4→8→12→16），但 `cap=2⁶⁴` / `N_max=64` /
  `theta_bytes=160` / `D_res≤m·b` 逐轮恒定；Ψ 写入域与
  `arch_status` 交集为空。**T8 在真实接线路径上复现**。
- **三个强猜测全被证伪**：容量通道、hook 写路径、
  启用使 C 兼容臂取到上界（189 行复跑 0 命中、8.0× 缺口仍在）。
  瓶颈在注入侧值域上界（T11），不在接线或读出光滑性。
- **自查**：探针二次按文件路径加载造成两个类对象、
  `from_lazy_export` 假 False；改为复用 lazy 分支真实模块。
  属探针口径，不是架构差异。

契约先于代码连续多轮抓出自己过强的预注册判据或口径
（R68 T2(c) → R69 T5(b) → R70 T8(c) → R71「宽松上界」→
R72 T10(a) → R73 G18(d) → R74 T12(a′) → R76 T13(a′/b′/d′)），
**证据链会被自己的数据否掉**。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。下一件：L2 目标机实测、
有 torch 的机器重跑 V22–V26、G19 真实任务紧性 / G11 / G14 /
L3-b / G1–G7。做完仍不是严格 RSI。

---

## R77 · 把「隐含前提」变成可证伪判据，然后被自己钉住

历轮九层定理各自在自己的探针、σ、参数网格上证成，
从未检查过「它们能否在同一 σ\* 上同时为真、跨轮结论互不矛盾」。
R77 把这个前提做成 **T14** 并预注册三个强猜测。

- **两个证伪**：σ\* 上 14/14 联合判据全真（T11 紧界与 T12
  上界同点成立）；5 个真实网格 585 行零门违反。
- **★ ★ 一个命中，定理未证成**：65 个跨轮共享键里
  `probe_row_count` 在 R72/R73/R74 是 18/270/189 ——
  同名元数据键复用，不是布尔结论矛盾。但 §3 的「冲突不隐藏门」
  写死 `n_conflicting_keys>0 ⇒ T14_NEEDS_REVIEW`，
  **契约先于代码把自己钉住了**：不事后改判据、不假称零冲突，
  登记新增债 **G20**（命名卫生债）。
- **自查**：grid audit 首版把预期对照臂的 False 也算违反，
  制造假负数；改为只数显式真违反键后归零。

> 连续第十一轮「证据链会被自己的数据否掉」，但这次否掉的是
> **本轮想证的定理本身**。这正是预注册的价值：它不让
> 「结论仍 NOT_ACHIEVED」成为洗掉一个真实命名卫生问题的理由。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。下一件：L2 目标机实测、
有 torch 的机器重跑 V22–V26、G20 命名卫生维护侧 PR、
G19 真实任务紧性 / G11 / G14 / L3-b / G1–G7。
做完仍不是严格 RSI。

---

## R78 · 把 G20 收口，但拒绝「顺势翻案」

R77 留下 G20（`probe_row_count` 跨轮同名元数据键复用）。
R78 用 **append-only 命名空间规范层** κ: `k → r{round}_{k}`
把它收口，同时预注册 T15 并问了一个更危险的诱惑：
收口之后 T14 能不能升级成 HOLDS？

- **三个证伪**：8/8 sha256 冻结零 mismatch（基线来自
  `git show HEAD`，不是自填常量）；620 键影子视图零冲突；
  620 组 encode→decode 往返零失败、字段守恒。
- **★ ★ 不翻案**：规范层是**新层**，不能改写历史 relations。
  T14 仍 `T14_NEEDS_REVIEW`，冲突仍登记，
  `g20_historical_conflict_erased=false`。
  把 T14 顺势写成 HOLDS 或去历史报告里改名删键，
  就是用「结论仍 NOT_ACHIEVED」洗掉一个真实命名卫生问题。
- 债务机读账本 **15 笔、0 笔清**；G20 的语义是
  「规范层已交付，不是被抹掉」，它仍是未清的债。

> 上一轮否掉的是本轮想证的定理本身；这一轮把债收口了，
> 却**不拿收口去翻上一轮的案**。两轮合起来正是
> append-only 契约的意义：新层只能加，不能改旧账。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。下一件：L2 目标机实测、
有 torch 的机器重跑 V22–V26、G19 真实任务紧性 / G11 / G14 /
L3-b / G1–G7。做完仍不是严格 RSI。

---

## R79 · 账本元数据层：把「债」分层，然后被保守位钉住

R78 把 15 笔债务机读化但没问过：每笔需要什么环境才能判定、
闭合条件是否机读完整、历史 `cleared` 位与已落盘证据是否同步。
R79 预注册 **T16** 并真做字段级回读。

- **两个证伪**：λ 在 15 笔上完备互斥（L0_LOCAL 10 /
  L1_HOST 5，7 项定义性边界在账本外）；15 笔闭合条件全机读，
  `L1_HOST` 全部显式含目标机条件。
- **★ ★ 一个命中，定理未证成**：5 个 witness 共 9 个字段
  真回读全部命中，历史账本 15 个 cleared 位却全 False ——
  **append-only 的保守位把已落盘证据锁成「未清」**。
  5/5 不同步（`G13/G16/G17/G18/G20`）一条不藏，
  判 `T16_NEEDS_REVIEW` 并登记 **G21**。
- **不回头修旧账**：把那 5 个位改成 `true` 会改写历史 reports，
  正是上一轮「G20 收口 ≠ T14 翻案」禁止的事。
  新层只能登记同步视图，不能修旧账。

> R77 否掉的是本轮想证的定理本身；
> R78 收口了债却拒绝翻上一轮的案；
> R79 发现**保守本身也是一种真实的账本缺陷**。
> 三轮合起来：append-only 只保证「不改旧账」，
> 不保证「旧账是对的」—— 后者要靠独立重算不断揭出来。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。下一件：L2 目标机实测、
有 torch 的机器重跑 V22–V26、G21 同步视图、G19 / G11 /
G14 / L3-b / G1–G7。做完仍不是严格 RSI。

---

## R80 · 收敛轮：把「直到真正 RSI」归约成条件问题

外部输入。
R80 预注册 **T17** 并做剩余项机读三分。

- **最快安全路径 Φ**：L2 目标机实测 → V22–V26 级联真跑
  → G21 同步层 → 尾债收口；`E_min` 缺 torch / 1B 权重 /
  GPU / 目标机 4 项，**没有更短的安全路径**。
- **三个激进强猜测全证伪**：契约内轮次翻不动定理 R；
  放弃 C 炸掉 I0 / §9.3 / S1–S111 / 复现性保证且并非真 RSI；
  L2 是「全超」判定处、不是 RSI 判定处。
  **「最激进」不等于「放弃契约」**。
- **★ ★ 一个命中**：G21 未进预注册三分（`n_uncovered=1`），
  **不放宽判据、不凑绿**，判 `T17_NEEDS_REVIEW` 并登记 **G22**。
  激进在对结论的逼近，不激进在对判据的放宽。

> **收敛声明**：`closest_safe_endpoint_reached=True`
> 与 `rsi_achieved=False` 并存。剩余距离全部来自
> `P_DEF`（定义性，任何轮次不可消除）与
> `P_ENV`（环境阻塞，需目标机）。
> 再跑 R81、R82…只重复登记 `NOT_ACHIEVED`，不会缩短距离。
> 前进只剩两个条件：提供目标机，或显式授权放弃 C 换问题。
> 两者都按维护约定，本轮按维护约定。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。做完仍不是严格 RSI。

---

## R81 · 契约内终局：把唯一能做的做完

R80 收敛后外部输入。最快安全路径 Φ 里只有
第 3 步 `G21_SYNC` 不依赖 `E_min`，本轮把它真正落地。

- **V(d)=E(d)** 影子同步视图 5 行 / 9 字段，影子内 5/5 同步；
  **但 5 处影子 True / 历史 False 的差异全部并列登记**，
  历史 15 个 cleared 位一个字节没动。
  **影子内同步 ≠ 历史账本已同步**。
- **Ω=24** 覆盖补视图（R80 三分 22 + G21 + G22），
  不改 R80 预注册三分与 `T17_NEEDS_REVIEW`。
- **三个「交付即达成」强猜测全证伪**：G21/G22 未清、
  RSI 距离未缩短、L2_HOST 仍阻塞、严格 RSI 未达成。

> **契约内终局**：`contract_internal_actions_exhausted=true`。
> step1/2 需 torch + 目标机，step4 需目标机结论作口径基准，
> 唯一 stdlib 可做的 step3 已落地 —— 契约内再无实证动作可推进。
> `closest_safe_endpoint_reached=True` 与 `rsi_achieved=False` 并存。
> 再往前只剩条件项：提供目标机，或显式授权放弃 C 换问题。
> 两者都按维护约定，本轮按维护约定。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。做完仍不是严格 RSI。

---

## R82 · 条件项审计：用户给了权重仓，然后呢

外部输入，并给出两份仓库页面（1B 权重 + 身份适配仓、
架构仓）。R80/R81 已把「直到真正 RSI」归约成 `E_min` 条件问题，
本轮直接审计这两个输入补上了什么。

- **真环境 probe 5 项全缺**：torch=None、无 GPU、CUDA 环境空、
  无大权重文件；overlay 虚报 1048576.0 GiB，
  工作区根有效 **0.43 GiB < 2.6 GB** —— 与权重仓 README
  自述的「磁盘限制」一致，两个口径都如实登记。
- **F1–F6 六条否定性事实真回读 6/6**：`--execute` 在无 GPU
  沙盒 REFUSE、完整 2.6 GB 未落盘、无 ppl/KL/配对 CI、
  probe 仅 4 token、β=1 不是 L2 校准成品、长文档完全未测。
- **四个强猜测全证伪**：给出权重仓 ≠ E_min 补齐、
  ≠ L2_HOST 可开跑、外部输入 ≠ 可进自研证据链（S10 不变）、
  页面快照 HEAD `00bac40` ≠ 当前 `6680d03` → 登记 **G23**。

> **条件项结论**：两份仓库是**重要的外部条件项输入**，
> 把「1B 权重不可得」细化为「权重可读但需目标机复现」；
> 但 `torch` / `GPU` / 目标机 / 磁盘容量仍缺，
> `distance_to_rsi_unchanged=true`、`rsi_achieved=false`。
> 本轮是条件项审计轮，不是 R81 终局声明的反例。
> 再往前只剩目标机，或显式授权放弃 C 换问题；
> 两者都按维护约定，本轮按维护约定。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。做完仍不是严格 RSI。

---

## R83 · 终止性：把「再继续也没用」变成定理

外部输入，未附新条件项、未授权放弃 C。
此前「再跑轮次只重复 `NOT_ACHIEVED`」是声明，本轮做成不动点定理。

- **S=41 个判定分量**从 R77/R79/R80/R81/R82 的 relations
  字段级真回读；`T(S)=(S,B+)` 真跑 **10 次迭代**、
  **0 违反**、`base_digest == final_digest`。
- 簿记增量（新报告 / 新 V 项 / 新停止条件 / CHANGELOG）
  **不属于 S** —— 多一份报告不等于离 RSI 更近一步。
- **出口恰 2 个**且均在本沙盒外：目标机 / 显式授权放弃 C。
- **八个强猜测全证伪**，含五个「证明即达成」类；
  本轮**不登记新债**（G24=false），不制造虚假进展。

> **终止性声明**：在契约 C 内、无外部输入的条件下，
> 「继续」指令的可判定输出已被本轮穷尽；
> 后续轮次判定分量都与 R82 逐字段相同，差别只在簿记增量。
> 本轮是**元层判定性证明**，不是契约内新实证动作，
> 与 R81 终局声明不矛盾（`r81_exhaustion_unchanged=true`）。
> `closest_safe_endpoint_reached=True` 与 `rsi_achieved=False` 并存。
> 再往前只剩目标机或显式授权换问题，都按维护约定。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。做完仍不是严格 RSI。

---

## R84 · 兑现校准：预测行对上真实轮次，然后封门

外部输入，仍未给新条件项、未授权放弃 C。
R83 的 10 次迭代是**预测性**的，本轮首次把其中一行兑现。

- **π = R83 `per_iteration[1]`（iteration=2 / R84）**
  预测 41 分量 / 0 diff / digest `02293b9c…9052`。
- **`S_real` = 41 分量**从当前 HEAD 5 份报告字段级独立真回读
  （非复制 R83 数组）：**5 项校准 0 违反、41 字段 0 diff**、
  `pi / R83 state_digest / final_digest / S_real` 四方 digest 一致。
- **六个强猜测全证伪**，校准不改判定分量、
  出口仍在沙盒外、一次性门不可放宽。
- **★ ★ 造层通道到此关闭**：`calibration_count=1`，
  第二次同类兑现判 `RITUAL_DUPLICATE_REJECTED`；
  后续再说「继续」而不给新条件项，只回
  「判定状态未变、出口仍是那两个」，不再生成新轮次报告。

> 本轮是**元层校准实测**，不是契约内新实证动作，
> 与 R81 终局声明、R83 不动点定理均不矛盾。
> `closest_safe_endpoint_reached=True` 与 `rsi_achieved=False` 并存。
> 再往前只剩目标机或显式授权换问题，都按维护约定。

「全超」唯一能判定的 **L2 真实质量轴**仍 BLOCKED，
R75 级联真跑仍需有 torch 的目标机。做完仍不是严格 RSI。
