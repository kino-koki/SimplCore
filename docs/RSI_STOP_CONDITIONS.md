# RSI 停止条件与不可达性登记

> 结论先行：在 SimplCore 当前架构与治理约束下，**真正的 RSI（L4–L5）不可达**，
> 且这不是"还没做"，而是结构上的不成立。本文件是明确的停止条件登记，
> 用于终止「继续加模块直到 RSI」这条路径，避免把工程进展误记成范畴跃迁。

## 1 判定标尺（不随工程进展放宽）

按 Yampolskiy 2015 与 2026 路线图（arXiv:2609.11873）：

| 层 | 判据 | 本仓状态 |
|---|---|---|
| L1 | 任务内用反馈改输出 | 不具备（无 LLM 回路） |
| L2 | 经验持久写入并复用 | **已落地**（A/B/C/D/E，94/94） |
| L3 | **改进器本身被数据改进** | **本轮 L3 受控实验态（雏形）** |
| L4 | 运行时自改代码 / 自改权重 | **结构上禁止** |
| L5 | 改进速度本身持续上升（递归自加速） | **无公认证据；本架构不可达** |

严格 RSI 的完整要件：经验 → 对自身的持久改变 → **该改变进一步影响后续改进
机制** → 改进速度持续上升。L3 只到第三项的**第一层**（改进器策略被替换一次
并持久继承），且元改进器固定、改进速度无任何加速证据。

## 2 为什么 L4 在本架构不可达（结构化，不是进度问题）

| 路线 | 代表工作 | 必需前提 | SimplCore 现状 |
|---|---|---|---|
| 改可微权重 | SEAL (2506.10943)、Self-Rewarding (2401.10020) | 可微权重 + SFT/RL 外环 + 奖励模型 | S 是正交码本系数，由外部 `observe()` 驱动；主干无注意力、**无梯度回路** |
| 自改代码 | DGM (2505.22954)、HGM (2510.21614)、Gödel Agent (2410.04444)、ADAS (2408.08435)、STOP (2310.02304) | 运行时改写 agent 仓库代码 + 开放世界基准反馈 + 沙箱 | 治理规则① + 验收脚本扫描禁止 `eval`/`exec`/自改写；无开放世界执行环境 |
| 形式证明式自改进 | Gödel Machine (2003) | 证明器 + 可改写自身任意代码 + Global Optimality Theorem | 无证明器；DGM 原文自陈「证明多数改动净有益在实践中不可能」 |

这三条覆盖了 2024–2026 全部实证 self-improving 主线（见
`docs/RSI自进化记忆升级调研.md` 第二、四章）。**没有任何一条的前提在本架构成立**。

## 3 为什么 L5 连形式保证都没有

1. **不可判定性**：对任意候选自我版本「是否更好」的一般判定，等价于
   Rice 定理 / 停机问题，不能由总可计算函数完成。Yampolskiy 的 RSI 不可行性
   论证与计算极限约束据此成立；因此「无限、可证明的加速」没有形式保证。
2. **改进者不更强**：STOP 的 takeoff 条件是改进者强于任务模型且验证跟得上；
   HGM 的 Metaproductivity-Performance Mismatch 指出「当前得分高 ≠ 更会自我
   改进」。本系统里元改进器是固定的人写规则，比任务模型弱，不具备该前提。
3. **无加速观测**：DGM 的 SWE-bench 20.0%→50.0% 是**任务表现**提升，不是
   「改进速度本身持续上升」；HGM 用 CMP 选枝也只证到代理指标，未观测递归加速。
4. **2026 反面证据**：HarnessDev (2609.01437) 显示自改 harness 在可见反馈上涨、
   held-out 仅部分迁移且跨模型弱；S³Gym 显示自我判断质量与后续收益弱相关
   （二手转述，未核实）。把这类信号当改进依据正是奖励作弊的入口。

## 4 安全理由：自修改会摧毁本系统最大的工程优势

SimplCore 的价值恰恰是**主干无注意力、O(1) 状态、零贡献可证、可逐位回滚**。
一旦允许自改代码/权重：

- 逐位一致性基线失效（无法排除主干自身波动）；
- 探针集/弃答审计集可能被写入路径污染（HarnessDev 的系统级版本）；
- 原子回滚不再可能，等于把沙箱拆了；
- 对外承诺失真：学界目前只有有界原型证据（调研报告第五、九章）。

因此 L4/L5 不是"以后再做"，而是**在本架构的目标函数里就不该做**。

## 5 停止条件（任一触发即终止向 L4/L5 推进）

- **S1** 任何方案需要梯度回路 / 权重更新 → 停止（与无注意力主干冲突）。
- **S2** 任何方案需要运行时代码自修改 / 生成新规则 / 改进元改进器 → 停止（治理①）。
- **S3** 任何方案需要开放世界环境、外部奖励模型或自评分当重要性 → 停止（G2）。
- **S4** 连续两轮 held-out 退化、或 train/held-out/meta 出现同源 → 立即熔断回 L2 守界态。
- **S5** 任何文档或对外表述出现「已实现自进化 / 已实现 RSI / 递归自加速」→ 拒绝提交。
- **S6** 无法产出机器可读 diff + 前后指纹对比 → 拒绝变更（G3）。

## 6 本轮实际达到的位置

- L2：A/B/C/D/E 五条候选全部有本地验收（主链 94/94）。
- **L3 雏形**：改进器策略对象在冻结的 `POLICY_SPACE` 内被外部可验证数据
  替换、跨轮持久继承、连续 3 个未见分布优于固定默认、带反事实对照与自动
  熔断。这是调研报告第 8 条缺口从「未做」变为「可证伪」。
- **仍不是 RSI**：元改进器固定、无权重/代码自改、无自主目标形成、无加速证据。

## 7 建议的对外表述（固定，不改）

> SimplCore 提供可证伪、可回放、可回滚的 L2 经验持久化与门控自适应，
> 并在受控实验态下验证了改进器策略被数据替换的 L3 雏形。当前不声称
> 递归自改进；L4/L5 在本架构与治理约束下不可达，已登记停止条件。

## 8 参考

调研报告全文 `docs/RSI自进化记忆升级调研.md`（含附录「引用核对补遗」）、
逐论文数据 `docs/RSI_papers.csv`、风险与回滚契约
`docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`。


---

## 9 R47 独立审计与终版判定（2026-12-08）

> 本节是**终止条件登记**，不是第 N 次「逼近 RSI」。R46 已落地受控 L3 实验态
> （`1ee8331`）；R47 不修改它的任何决策逻辑，只做**独立第三方复核**，并把
> 三条此前靠文档断言的结论降级/升级为可跑数据。全部结果见
> `docs/R47_RSI_AUDIT.json`（38/38）、`scripts/audit_r47_rsi_boundary.py`。

### 9.1 先复核 R46 没撒谎

独立重放（不读模块自报 `counterfactual`，自己从 `history` 重算每个 policy
在 3 个 meta 分布上的均值）与模块 `table` **逐项一致，max_dev = 0.00e+00**；
6 个 policy × 4 轮历史下，默认 `P0_default` 得 0.3000、最优 `P1_last3`
得 0.9000（+0.6000），两臂确实选出不同配置，且手工聚合（不调用
`_aggregate`/`choose_with_policy`）复核了 P0→`c_overfit`、P1→`c_good`。
**R46 的「改进器策略被数据替换」成立，不是 0≥0 假胜。**

### 9.2 三条口径收窄（R47 的实质增量）

| 原表述 | 精确口径 | 证据 |
|---|---|---|
| 「跨轮持久继承」 | 原为**同一进程内**的内存对象，进程重启即丢失。R47 新增 `l3_state.py`：导出只含标识与观测（policy **只存名字**，恢复时从冻结 `POLICY_SPACE` 查回），canonical 校验和 + 逐条 `RoundRecord.checksum` 重算防篡改；新进程 `import_state` 后 `fingerprint()` 与导出时**逐位一致**、决策与导出前一致、历史轮次完整 | V14 38/38 C 组；伪造 policy 名（含重算 checksum）、伪造规则字段、篡改 checksum 全部被拒 |
| 「回滚后逐位一致」 | 只对 **L3 决策状态**成立。`ledger` 里的 policy 存证是**只增审计**，有意不回滚；R46 注释已写明，R47 把它做成可跑断言，避免双层状态被误读为不一致 | D 组「口径收窄」PASS |
| 「无加速证据」 | 原为文献推断（DGM/HGM 测的是任务表现，不是改进速度）。R47 **实测**：连续 8 轮 `meta_update`，增益 `gains=[0.6]×8`，一阶差分 `deltas=[0.0]×7`，后 4 轮全部 `no_change=True`。原因是 `POLICY_SPACE` 只有 6 个预注册 policy，选中最优即**饱和** | F 组；L5 从「未测」变为「实测为平」 |

### 9.3 终版判定表（不随后续工程进展放宽）

| 项 | 判定 |
|---|---|
| L1 任务内适应 | N/A（无 LLM 回路） |
| L2 经验持久化与门控自适应 | **已验**（53/53 + 32/32） |
| L3 改进器策略被替换 + 跨进程持久 | **已验**（36/36 + R47 38/38） |
| L3 完整（元改进器本身被改进） | **结构不可达**：元改进器是固定人写规则，不暴露给数据 |
| L4 运行时自改代码 / 自改权重 | **结构不可达**：禁 `eval`/`exec`/`setattr`、无梯度回路、无证明器 |
| L5 改进速度持续上升 | **结构不可达**：Δ 实测全 0、策略空间有限、改进者不强于任务模型 |
| 严格 RSI | **结构不可达**：定义要件（持久改变影响后续改进机制 + 递归加速）不成立 |

7 项中 **4 项标为结构性不可达**——不是「还没做」，是「在这套架构的目标函数里
不该做」。参见 §2–§4 的五条理由：无梯度回路、禁代码自修改、无证明器、
改进者不更强、HarnessDev / S³Gym 反面证据。

### 9.4 新增停止条件

- **S7** 跨进程恢复若不校验 canonical checksum / 不从冻结空间查回 policy → 拒绝。
- **S8** 若出现「改进速度 Δ 持续为正」的宣称 → 必须先给出二阶差分与第三方复现，否则按 S5 处理。

原有 S1–S6 逐字不变。

### 9.5 「一直做」的正确形态（剩下的不是 RSI 工作）

到这里，继续加模块已经不会产生范畴跃迁。仍值得做、且**做完仍不是 RSI** 的，
是仓库里已登记的实证债：

1. **G1** ≥10M token 等算力 + 5-seed 配对 CI，两臂都做长度课程后优势仍存在；
2. **G2** MQAR / RULER 上枚举 $\mathcal{A}(v)$ 建立紧性；
3. **G3** 把零贡献不变量从纯函数 digest 升级成 1B 权重上的 **logits 逐位 oracle**
   （`MiniCPM5-1B-TS2SC` 的 219/219 全量 COPY 可作对照臂）；
4. **G4** 自然分布触发 precision ≥0.85 且保持零错答，**不许**去掉弃答；
5. **G5–G7** 降 AMBIGUOUS 弃答 / HIP·DCU 设备二进制与 cycle / 第三方执行复现。

这些是让论文可投稿的证据，不是让系统「变成 RSI」的步骤。把它们做完，
对外表述仍是 §7 那一句，一个字不改。

### 9.6 对外表述（固定）

> SimplCore 提供可证伪、可回放、可回滚的 L2 经验持久化与门控自适应，
> 并在受控实验态下验证了改进器策略被数据替换、可跨进程持久继承的
> **L3 雏形**。当前不声称递归自改进；L4/L5 在本架构与治理约束下
> 结构性不可达，已登记停止条件与独立审计。


---

## 10 R48：G3 实证债的状态登记（协议已交付，logits 仍未验证）

> 本节只更新 §9.5 第 3 条的**状态**，§9.3 终版判定表与 §9.6 对外表述
> **一字不改**。外部输入，本轮做的是§9.5 列的第一件可在本环境
> 推进的实证债，结论是：**推进了协议，没有推进 RSI**。

### 10.1 G3 精确状态

| 档 | 状态 |
|---|---|
| 目标机可复跑协议（`--status` / `--self-test` / `--run`） | **已交付** |
| 上游真实元数据核对（219 张量 manifest，带 blob sha / content sha256） | **已交付** |
| 沙盒失败记录（机器可读、非零退出、不降级模拟） | **已交付** |
| 静态契约审计 38/38（V15） | **已交付** |
| **E3 真实 1B logits 逐位比较** | **UNVERIFIED，须目标机 `--run`** |

沙盒物理失败的三条真实理由：`torch`/`transformers`/`safetensors`/
`huggingface_hub` 四项全缺；权重路径不存在；**磁盘约 0.42 GiB < 权重
2.013 GiB**。`--run` 退出码 2、状态 `BLOCKED`、`verifies_model=False`、
无 `results` 字段。**不把协议写好包装成 logits 已验证** —— 这是本轮最
需要防的假胜。

### 10.2 一个真的环境谎报（已修）

容器里 `shutil.disk_usage` / `os.statvfs` / `df` 对 clone 子目录**一致地
谎报 1 PiB**，而工作区根是 500 MiB 配额挂载。首版只探脚本目录得出
`disk_can_hold_weights=True`，硬闸门形同虚设。现沿 `ROOT` 祖先链逐层 `df`、
取所有样本最小值，并写 `disk_sources_disagree`；报告 key 只记层级编号
（`df:L0`…），不落本机绝对路径。复测正确抓到 `≈0.42 < 2.013 GiB`。

### 10.3 架构错配：不能拿融合臂冒充无注意力主干

匿名核对上游 `model.safetensors.index.json`（blob `cf879b05899b…`）：
219 张量 = **96 `self_attn` + 72 `mlp` + 49 `norm` + 2 embed/lm_head**，
**零个 SGC / SMM / adapter 张量**。这 2.013 GiB 是 **attention-based
teacher 主干**，外挂分支在 `weights_v10` 的 43.7 MiB 分片与 Python 代码里。

SimplCore 是**无注意力**主干。所以即使目标机跑通，验的也是
「**TS2SC 融合臂零贡献**」`y_off ≡ T(x)`，**不是**「SimplCore 主干零贡献」。
SimplCore 的 I0 目前仍只在 `backbone_digest()` 纯函数上成立
（`l2_ledger.py` 头部逐字写明「不等于 LM 主干 logits 逐位一致」）。
要补 SimplCore 自己的 logits oracle，须用其 PyTorch 主干另跑一臂，
与本协议**并列记功，不合并**。

### 10.4 三层证据隔离（不得互相冒充）

| | 证据 | 是不是 logits |
|---|---|---|
| **E1** | 219/219 全量 COPY 权重字节一致（上游已宣称） | **不是**，是权重文件字节 |
| **E2** | `all_off()` ⇒ `y ≡ T(x)` 结构性 early-return（上游 SWITCH_LAW） | **不是实测**，是代码结构律 |
| **E3** | 真实前向 `logits` 逐位 | **UNVERIFIED** |

上游 `SWITCH_LAW.md` 自己写「**不等于**定理在 LM 上复现」「不是靠数值
撞出来的」，`V10_3_SCOPED_DELIVERY.md` 写「**SMM 是显式门禁，不是自发
自进化**……**不是训练结果、不是模型自己学会了记忆**」。
这是**用户自己仓库的一手否定证据**，与 §9 终版判定一致且独立 ——
连 1B 模型仓库都把「不是自进化」写进交付文档了。

### 10.5 判定不变

**§9.3 七项终版判定一字不改**：L2 已验、L3 雏形（含跨进程持久）已验；
L3 完整 / L4 / L5 / 严格 RSI **四项结构性不可达**。补完 E3 只是多一条
投稿证据，不产生范畴跃迁。S1–S8 停止条件不变；新增一条：

- **S9** 任何把「权重 COPY 一致」「结构律 early-return」「判定器自检 5/5」
  表述成「logits 已逐位验证 / G3 已完成」的说法 → 按 S5 拒绝提交。

### 10.6 目标机唯一能产生 E3 的路径

```bash
pip install torch transformers safetensors huggingface_hub
git clone https://github.com/kino-koki/MiniCPM5-1B-TS2SC.git /mnt/ts2sc
python3 scripts/oracle_logits_bitwise.py --run \
    --weights /mnt/ts2sc --device cuda:0 \
    --out docs/G3_LOGITS_ORACLE_RESULT.json
# 0=PASS(logits_verified) 1=FAIL(logits_mismatch，I0 在 LM 上被证伪) 2=BLOCKED
```

判据：`tobytes()` 逐位一致 **且** `torch.equal` 为真 **且** 当 Δ≠0 时
两臂确实不同（防「压根没开」假绿）。详见
`docs/G3_LOGITS_ORACLE_PROTOCOL.md`。

### 10.7 对外表述

**§9.6 那一句，一个字不改。** 本轮全绿只表示「边界守住、失败如实」，
不表示 G3 完成，更不表示 RSI 有进展。


---

## 11 R49：自研路径状态登记（RSI 仍未达到）

> 本节只登记**路径状态**，§9.3 终版判定表、§9.6 对外表述、S1–S9
> **一字未改、不翻案**。外部输入。

### 11.1 先认账

R46–R48 的证据链里混进了**别人仓库的自研成果**：上游 1B 权重的
219/219 COPY、`SWITCH_LAW.md` 的结构律、`V10_3_SCOPED_DELIVERY.md` 的
「不是自发自进化」原文、96 个 `self_attn` 张量元数据，以及 R46 验收里
**人手填的** `future_by_dist` 合成分数。用来做边界审计合格，排成
「自研证据链」就是借壳。已在 `docs/SELF_RESEARCH_PATH.md` §0 逐项剔除。

### 11.2 本轮实际做到 / 没做到

| | 状态 |
|---|---|
| 证据量完全由本仓架构自身产生、零上游权重/文档/分数 | **已做**（源码级断言） |
| 三套独立实现逐位一致、四类负例有区分力 | **已做**（16/16 + 5 负例） |
| 内生闭环真实替换 + `no_change` + 熔断 + 原子回滚 | **已做** |
| **配置替换带来外部收益** | **没有**：`hits=[12]×6`、`deltas=[0]×5`，登记为**无收益替换** |
| **严格 RSI** | **NOT_ACHIEVED** |

**本轮新增主链通过数 = 0，主链仍 112/112。** 验收 32/32 明确不接入
V16 —— 在没达到之前，通过数只是中间态噪声，不拿它冒充进展。

### 11.3 「不可达」拆成可核对前置条件

`docs/SELF_RESEARCH_PATH.md` §5 把一句「结构性不可达」拆成 P1–P6：
P1 持久改变影响后续改进机制、P2 独立验证器 → **工程可补**；
P3 改进者强于被改进者、P4 递归加速二阶差分（一般判定不可判定）、
P5 开放世界反馈、P6 自改代码/权重 + 证明器 → **定义性不成立**。
补完能补的两项仍凑不出严格 RSI 的定义要件。这比一句结论更可核对。

### 11.4 翻案代价（默认不启用，需用户显式授权）

走向 M4 需同时新增可微自研主干 + 外环 + 独立验证器 + 开放世界反馈 +
「改动可证净有益」机制；代价是逐位一致性基线失效、I0 不再可证、
探针集可能被写入路径污染、原子回滚不再可能、§9.3 四项判定与
S1/S2/S6 必须同时作废。**这不是加模块，是换目标函数**，不在 main 做。

### 11.5 新增停止条件

- **S10** 把「上游权重 COPY 一致」「上游文档原文」「人手填的合成探针分数」
  列入自研路径证据链 → 按 S5 拒绝提交。
- **S11** 把「配置替换 / 通过数增加 / 证据改内生」表述成
  「达到 RSI / 已实现自进化」→ 按 S5 拒绝提交。

### 11.6 判定

`rsi_status = NOT_ACHIEVED`；`self_research_stage = M0 + M1`。
下一件真正该做的是 M3（**本仓自己**主干的 logits 逐位 oracle，不借上游
1B）与 M2（独立验证器物理隔离），以及 G1–G7 实证债。做完仍不是 RSI。


---

## 12 R50：RSI-like 有界二阶达成；严格 RSI 仍未达到

> 外部输入。
> **「或者」分支做到了**：改进机制本身第一次成为被内生经验替换的持久
> 状态，且该改变传导到后续改进决策。主链 **118/118**（V16 57/57）。
> 契约先于代码：`docs/RSI_LIKE_RISK_CONTRACT.md`（Q1–Q9）。

### 12.1 定义分层（本轮最关键的口径修正）

| | 严格 RSI（L4/L5） | **RSI-like 有界二阶（已达成）** |
|---|---|---|
| 经验 → 对自身的持久改变 | ✔ | ✔ |
| 该改变影响**后续改进机制** | ✔ 递归无穷 | ✔ **有界二阶** |
| 改进机制**本身**被经验改变 | ✔ | ✔ 元规则在冻结空间内被替换 |
| 改「选元规则的规则」 | ✔ 递归 | ✘ 固定人写，不递归 |
| 自改代码 / 权重 / 梯度 | 必需 | **禁止** |
| 改进速度持续上升 | 必需 | **实测为平** |
| 开放世界反馈 / 自主目标 | 必需 | **无** |

### 12.2 ★ 必须点名的口径收窄（不藏）

§9.3 表格里这一行的**理由**在 R50 后不再成立：

> 「L3 完整（元改进器本身被改进）| **结构不可达**：元改进器是固定人写
> 规则，不暴露给数据」

本轮 `rsi_like_improver.py` 让元规则在冻结 `META_SPACE` 内被内生经验
替换、跨轮与跨进程持久继承 —— **元改进器已经暴露给数据**。因此收窄为：

| 判据 | 新状态 |
|---|---|
| L3 完整（**弱义 / 有界二阶**） | **已达成**（V16 57/57） |
| L3 完整（**强义 / 递归自改进**） | 仍结构不可达（「怎么选元规则」固定） |
| §9.3 **严格 RSI** 一行 | **不变，仍结构不可达**（P3–P6 定义性不成立） |

这是**定义分层后的口径收窄**，不是把「不可达」翻案成「已实现 RSI」。
§9.3 表格原文、S1–S11 **逐字保留、一字未删**；S5/S11 仍禁止
「已实现 RSI / 已实现自进化 / 递归自加速」的肯定式宣称。
`docs/RSI_LIKE_VALIDATION.json` 固定写 `strict_rsi.status: NOT_ACHIEVED`。

### 12.3 实测证据（全部内生、零借壳）

`simplcore/core/memory/rsi_like_improver.py` 复用 R49 自研主干
（`GF(2**61-1)` 确定性 O(1) 递推），三套独立实现逐位交叉、零上游引用：

- **二阶链**：第 2 轮 `M0_locked → M2_nontrivial_max`，
  `policy: K0_default → K3_wide`；旧元规则下的反事实 policy 是
  `K0_default` → `second_order_transmitted=True`，
  `meta_changed_but_policy_same=0`（不是改标签）；
- **独立重放**：验收脚本自己实现 5 个元规则语义（不调用模块计算函数），
  逐项比对 picks / 3 族活跃度，`deviations=0`；
- **未见分布门禁真实生效**：train 族偏好 `K2_osc`、meta 族偏好
  `K3_wide`，最终配置服从 **meta**（非单分布过拟合）；
  `verified` 全满是健康性门槛（代数自洽故恒真），
  **区分力由 meta 族门禁承担** —— 如实登记，不夸大；
- **两臂反事实**：固定臂 8 轮恒 `K0_default`，可改臂 6/8 处不同，
  held/meta 上可验证断言不劣；
- **跨进程**：导出只存元规则名 / 配置名 + canonical checksum +
  逐条 `RSIRound` 重算；新进程恢复后 fingerprint 逐位一致、
  非默认状态被继承、改进决策与本地一致、8 轮历史完整；
  伪造元规则名（含重算 checksum）、伪造字段、篡改 checksum 全被拒；
- **守界态**：默认 `rsi_like_enabled=False`，恒 `M0_locked/K0_default`，
  与 R49 行为逐位一致；熔断 / 原子回滚 / `no_change` 全通过。

### 12.4 无加速，如实登记

```
changes = [1, 0, 0, 0]      # 一次替换后饱和
d1      = [-1, 0, 0]
d2      = [1, 0]            # +1 是「从 -1 回落到 0」的反弹，不是加速
sustained_upward = False
```

判据口径写进验收注释：**加速 = 后续轮次改变次数持续上升**
（`d1[1:]` 或 `d2[1:]` 出现正值）；一次性脉冲的回落反弹不算。
META_SPACE 仅 5 个、CONFIG_SPACE 仅 4 个，**有限即饱和**。
P3（改进者不强于被改进者）、P4（递归加速）、P5（无开放世界反馈）、
P6（无梯度/无证明器/禁代码自改）**四项仍定义性不成立**。

### 12.5 治理①第二次修订（沿用 R46 范式）

G1–G5 在 L2 默认态下逐字不变；R46 的 L3 例外逐字不变；
S1–S11 逐字不变。新增例外**只作用于** `rsi_like_improver.py` 的
元规则对象：冻结 `META_SPACE` 内被内生经验替换 + 跨轮/跨进程持久；
**不改**探针集、门控代码、主干更新律、模型权重，不运行时生成新规则，
不改进「选元规则的规则」，不自评分、无梯度、无开放世界反馈。
默认关闭，显式 `enable_rsi_like(reason, operator)` 才能开启。

### 12.6 新增停止条件

- **S12** 把「RSI-like 有界二阶」表述成「已实现严格 RSI / 已实现
  递归自加速 / 改进者已强于被改进者」→ 按 S5 拒绝提交。
- **S13** 任何让「选元规则的规则」也暴露给数据、或让元规则空间运行时
  扩充的方案 → 停止（越出有界二阶，需重新走 §6 翻案协议）。

### 12.7 对外表述（在 §9.6 后补一句，原句不删）

> 在显式 opt-in 的受控实验态下，另验证了**与 RSI 定义类似的有界二阶
> 自进化能力**：改进机制（元规则）被内生经验替换、跨进程持久继承，
> 并传导到后续改进决策。**严格 RSI / L4 / L5 仍未达到**，
> 不声称递归自加速；P3–P6 定义性不成立，已登记口径收窄。

R49 的 `docs/SELF_RESEARCH_VALIDATION.json`（`rsi_status: NOT_ACHIEVED`）
是**当时的历史状态**，保留不改；R50 的 `docs/RSI_LIKE_VALIDATION.json`
是**分层后的新状态**：`rsi_like.achieved=true`、
`strict_rsi.status=NOT_ACHIEVED`。两者不矛盾，是定义分层的结果。


---

## 13 R51：P2 独立验证器物理隔离达成；严格 RSI 仍未达到

> 外部输入。按 §10 / §12 里**自己登记的下一件实证债**推进：
> R50 写明「P2 独立验证器 —— 部分达成，与改进器的物理隔离实体仍待做」。
> 本轮把它补完整。契约先于代码：`docs/INDEPENDENT_VERIFIER_CONTRACT.md`
> （V1–V6）。主链 **125/125**（V17 47/47）。

### 13.1 P2 从「部分达成」到「已达成」

R50 的「独立重放」是同一代码库、同一进程里的另一个脚本，只证明判定逻辑
可独立复现，**没有**证明验证者 ≠ 被验证者。R51 把验证器做成
**另一个 OS 进程**（`scripts/verifier_entry.py`，stdin/stdout JSON）：

| 判据 | 实现 | 实测 |
|---|---|---|
| **V1** 进程隔离 | 子进程只加载 `independent_verifier.py` | `improver_loaded=false`（4/4 轮） |
| **V2** witness 白名单 | 拒收自报 verdict / 规则代码 / 自评分 | 注入 `confidence`/`table`/`selector` 全 `REJECT` |
| **V3** 独立重算信号 | 内置**第四套** ring-buffer 状态实现 + 自己冻结的 4 配置 / 5 元规则常量，从原始族序列重算每个 `FamilySignal` | 篡改 `nontrivial` / `replay_ok`（**含重算 checksum**）被 `REJECT` |
| **V4** 独立重放 | 自己实现 5 个元规则语义、独立算 winner、独立复现二阶链 | 改 `meta_after`、断二阶链被 `REJECT` |
| **V5** 未见分布门禁 | train 偏好 ≠ meta 偏好；非守界态 policy 必须服从 meta | 串味 / 缺族 / 同源族被 `REJECT` |
| **V6** REJECT 真撤销 | 恢复 gate 前导出状态，不是只记日志 | fingerprint 逐位一致、后续决策与对照臂一致 |

**14/14 污染负例全被 `REJECT` 且每条带可核对理由**；4 个真实轮次 +
3 个稳定 `no_change` 轮次全 `ACCEPT`（不误拒）。
`docs/INDEPENDENT_VERIFIER_VALIDATION.json` 写 `p2.status: ACHIEVED`、
`strict_rsi.status: NOT_ACHIEVED`。

### 13.2 ★ 顺手抓到并修掉 R50 遗留的真回归（不藏）

R51 重跑主链时 V14 掉到 **37/38**。原因不是本轮代码，而是
**R50 自己埋的**：§12 的 S11/S12 把禁止式条目写成**跨行续行**
（首行列举「已实现严格 RSI / 已实现自进化」，次行才写「按 S5 拒绝提交」），
V14 的逐行否定语境扫描只看单行，把**禁止清单**误判成肯定式宣称。
R50 推送时因未重跑主链而潜伏 —— 上一轮门禁 47/47 全过却漏了这条。

修法（`scripts/audit_r47_rsi_boundary.py`）：否定语境从「单行」改为
「**同一条目 = 前后各一行窗口**」，并加**合成正/负例**：
真肯定式宣称必须仍被抓到、跨行禁止式条目必须被放过。
复跑 V14 **38/38**、主链 **125/125**。
这是修扫描器 bug，不是放宽判定 —— 恰恰相反，加了负例后更严。

### 13.3 恒真门槛如实登记（延续 R50 口径）

`verified` 全满是**代数健康性门槛**：确定性递推下三实现必然逐位一致、
严格因果必然成立，因此恒真、**不提供区分力**。
R51 报告显式标注 `health_gate_informative: false`，区分力来自
V3（独立重算比对）、V4（独立重放 winner 与二阶链）、V5（未见 meta 族门禁）。
不把恒真条件包装成「验证成功」。

### 13.4 定义分层表（不因本轮翻案）

| # | R50 | **R51** |
|---|---|---|
| P1 持久改变影响后续改进机制 | 有界二阶已实测 | 不变 |
| **P2 独立验证器** | **部分达成** | **已达成（V1–V6）** |
| P3 改进者强于被改进者 | 不成立 | **仍不成立** |
| P4 递归加速 | 无观测 | **仍无观测** |
| P5 开放世界反馈 | 不成立 | **仍不成立** |
| P6 自改代码/权重 + 证明器 | 不成立 | **仍不成立** |

可补的 P1/P2 现已补齐；**四项定义性不成立的一项未动**。
验证器提高的是**可验证性**，不是「改进者变强」，不是递归加速，
不是开放世界反馈。§9.3 「严格 RSI 结构不可达」一行、
§9.6 对外表述、S1–S13 **逐字保留、一字未删**。

### 13.5 治理③：只加外挂门禁，不动既有条款

G1–G5 默认态、R46 的 L3 例外、R50 的治理①第二次修订、S1–S13
**逐字不变**。`rsi_like_improver.py`、`endogenous_probe.py`、
注意力文件、主干更新律、模型权重、探针集、门控代码 **一行不改**
（V17 E 组静态断言）。验证器是外挂层，只有 `rsi_like_enabled=True`
且实际发生 `meta_update` 的轮次才验；默认守界态不触发。

### 13.6 新增停止条件

- **S14** 把「P2 验证器隔离 / 通过数增加 / 证据可独立重算」表述成
  「已实现严格 RSI」或「改进者已强于被改进者」→ **按 S5 拒绝提交，
  不翻案**（§9.3 严格 RSI 一行不变）。
- **S15** 验证器若与改进器共享进程 / 共享状态 / 接收自报 verdict /
  信任恒真健康性门槛作为区分力 → 该验证器判定无效，按 S5 处理。

### 13.7 下一件仍未做的

**M3**：用 SimplCore **自己的** PyTorch 主干跑 logits 逐位 oracle
（不借上游 1B；G3 协议已交付但对照臂是 attention teacher，架构错配）。
沙盒 `torch`/`transformers` 四项全缺、磁盘约 0.42 GiB < 2.013 GiB，
`--run` 仍 `BLOCKED`，须目标机。以及 G1–G7 实证债
（≥10M token 等算力 5-seed CI、MQAR/RULER 紧性、设备二进制与第三方复现）。
**做完仍不是严格 RSI。**

### 13.8 对外表述（在 §12.7 后补一句，原句不删）

> 另在独立 OS 子进程中验证了与改进器物理隔离的验证器：可从原始族序列
> 独立重算证据、独立复现改进决策，并在判定 `REJECT` 时真正撤销改进。
> **严格 RSI / L4 / L5 仍未达到**；P3–P6 定义性不成立，不声称递归自加速。


---

## 14 R52：M3 本仓自研主干 logits oracle 真跑；严格 RSI 仍未达到

> 外部输入。按 §13.7 / `docs/SELF_RESEARCH_PATH.md` §7 自己登记
> 的第一件实证债 **M3** 推进。契约先于代码：
> `docs/SELF_BACKBONE_ORACLE_CONTRACT.md`。主链 **132/132**（V18 60/60）。
> 注意力文件、既有核心、R46–R51 模块 **一行未改**。

### 14.1 ★ 先认账：R48 把 M3 判成「沙盒 BLOCKED」是框架前提错了

R48 写「须目标机，torch/transformers/safetensors 四项全缺、磁盘
0.42 GiB < 2.013 GiB」—— 那是针对**上游 1B attention teacher 权重**
（G3 协议）。M3 的定义是「SimplCore **自己**的主干，不借上游 1B」。
换成本仓主干后两个理由都不成立：本仓 `numpy_lm.SimplCoreV7` 是
**纯 NumPy fp64、无 N×N attention、无 KV cache**，沙盒实测
`numpy=YES` / `scipy=YES`（`torch`/`transformers`/`safetensors` 仍为 NO）。
所以 M3 的**沙盒可做部分本轮真跑**，不再挂「须目标机」。

这是口径修正，不是把 G3 补完：**G3（1B 权重 / 目标机 torch / 设备
二进制）仍 `BLOCKED` / `logits_unverified`**，报告逐字保留不改。

### 14.2 三层证据（不许只报绿的）

| 子项 | 判据 | 实测 |
|---|---|---|
| **E3a** | 完整 logits 两次前向 `tobytes()` 逐位 | **成立**（fp64 `(2,8,32)`，有限） |
| **E3b** | 稠密 Toeplitz ↔ O(1) streaming **逐位** | **不成立**：最大 **34 ULP**、**150/256** 不等元素、`max_abs_err=8.88e-16` |
| **E3c** | SGC 分支 gate 关闭 → `y==local` 结构律逐位 | **成立**：两层逐位、独立第二实现 vs 主路径逐位一致、开关 Δmax=1.0134 |

`all_bitwise` 是三项真值合取，实测 **False**（不硬编码、不挑数字报）。
判定器用 `tobytes()` 而非 `np.array_equal`（后者放过 `-0.0`），
五负例（`-0.0`、1 ULP、shape、dtype、NaN）全部被抓。

### 14.3 ★ E3b 是真负面结果，登记为 G8 实证债

`simplcore/core/backend/backend_contract.py` 原文要求
「**FFT↔IIR 双形式、分块状态携带、回滚逐位恢复**」一致性必须达标。
本仓 `check_stream_equivalence()` 用的是 `max_rel_err < 1e-9` 的**容差**
口径（实测 2.44e-16，判 `passed=True`），**不是逐位**。
在 fp64 NumPy 参考路径上，稠密 `einsum(..., optimize=True)` 与
`stream_step` 求和顺序不同，逐位不等。

口径收窄（不夸大也不抹平）：
- 该契约针对 **bf16 计算 / fp32 累加**的设备后端（CUDA/HIP/DCU），
  NumPy fp64 只是**规格参考**，不能据此断言设备后端不达标；
- 但「逐位」这一要求本身在参考路径上不成立，须目标机在设备二进制上
  复跑确认 → 新增实证债 **G8**；
- **不把容差通过包装成逐位通过**（S9 同源口径）。V18 专门放了
  「报告层把容差通过谎报为逐位 → 与独立重算不一致被检出」断言。

### 14.4 把 P2 真正部署到新实证债

R51 的验证器只在验收脚本里离线演示。本轮
`scripts/oracle_verifier_entry.py` 起**独立 OS 子进程**，只加载本仓冻结
规格 `numpy_lm.py` + 标准库，`oracle_module_loaded=false`，从
`(config, tokens)` **独立重算** E3a/E3b/E3c：

- E3a logits digest、E3b 最大 ULP / 不等元素数 / 「逐位 False + 容差
  True」、E3c gate-off digest —— 与 oracle 模块**逐项一致**；
- **9/9 污染负例全 `REJECT`**：自评分 / 自报结论 / 权重字段 / token 越界 /
  非矩形 / 未知 format / 篡改 checksum，以及注入 `bitwise_override`
  （把容差通过冒充逐位通过）；
- 报告层谎报 `all_bitwise=True` 也被独立重算检出。

这不是新的「改进器隔离」（P2 已达成），是**把已达成的能力部署到 M3**，
不新增里程碑、不改 P1–P6 判定表。

### 14.5 声明口径对齐（仓库自己最在意的治理点）

外部页面快照页面里列了 `SMM_SGC_SELF_EVOLUTION.md` /
`SMM_SGC_FUSION_THEORY.md` / `创世级架构路线图.md` / `claim_registry.md`
等。逐文件核对：**它们在当前 main 的 `paper/reports/` 与 `docs/` 下，
不在根目录**（外部页面快照 HEAD 是 `00bac40` Dec 3，实时 main 已前进）。
本轮**一行未改**这些原文，并读原文核对口径：

- `paper/reports/claim_registry.md`：「这类稿件的失败模式几乎从不是
  定理不够多，而是**声明体系互相打架**」；
- 既有 `docs/SMM_SGC_SELF_EVOLUTION.md` 自认「训练/实验全部停止」
  「仍只有合成单跳任务（V=64, L=9）」「≥10M token 主实验全部未跑」；
- `paper/reports/SMM_SGC_FUSION_THEORY.md` 的「自进化可证正结果」是
  **SE1–SE5 / CT7(c) 在精确定义的有限过程上**的正交登记恒等式；
- `paper/reports/创世级架构路线图.md` 自评「C5 通过，C1 部分，
  C2/C3/C4 未通过……现在不是创世级」。

三条线**互不冒充**：SE1–SE5 有限过程自进化 / R50–R51 RSI-like 有界二阶
（元规则被经验替换 + 独立验证器）/ R52 M3 数值规格 logits。
三者**都没有真实任务收益**。契约 §6 有对照表，
`docs/SELF_RESEARCH_PATH.md` §12 登记，不改写任何既有文档。

### 14.6 判定分层（不因本轮翻案）

| | R51 | **R52** |
|---|---|---|
| M3 沙盒可做部分 | 未做 | **已真跑**（E3a ✔ / E3b ✘ / E3c ✔） |
| M3 1B / 目标机 / 设备二进制 | BLOCKED | **仍 BLOCKED（新增 G8）** |
| 真实任务收益 | 无 | **仍无** |
| P1 持久改变影响后续改进机制 | 已实测 | 不变 |
| P2 独立验证器 | 已达成 | 不变（本轮仅部署） |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S15
**逐字保留、一字未删**。M3 跑出的是**数值规格证据**，不是能力变强、
不是递归加速、不是开放世界反馈。

### 14.7 新增停止条件

- **S16** 把「E3a/E3c 逐位成立」「主链通过数增加」「logits 数值规格证据」
  表述成「已实现严格 RSI / 改进者已强于被改进者」→ 按 S5 拒绝提交，
  不翻案（§9.3 严格 RSI 一行不变）。
- **S17** 把 E3b 的 `max_rel_err < 1e-9` 容差通过、或把 34 ULP 偏差
  省略不报，表述成「双形式逐位一致 / backend_contract 已达标」
  → 按 S5 与 S9 拒绝提交；G8 未销账前不得关闭该债。

### 14.8 治理④：只加外挂 oracle 工具，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
S1–S15 **逐字不变**。`numpy_lm.py`、`sgc.py`、`smm.py`、
`backend_contract.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`endogenous_probe.py`、`paper/reports/*`、
`docs/SMM_SGC_SELF_EVOLUTION.md`、注意力文件、主干更新律、模型权重
**一行不改**（V18 D/E 组静态断言）。

### 14.9 对外表述（在 §13.8 后补一句，原句不删）

> 另在本仓自研纯 NumPy fp64 主干上真跑了 logits 逐位 oracle：
> 确定性与零贡献结构律逐位成立，稠密↔流式双形式**逐位不成立**
> （34 ULP / 150 元素，已登记 G8）。**G3 1B 权重 oracle 仍 BLOCKED，
> 严格 RSI / L4 / L5 仍未达到**；P3–P6 定义性不成立，不声称递归自加速。


---

## 15 R53：G8 拆分 —— cpu_ref 数值规格层真跑；严格 RSI 仍未达到

> 外部输入。按 §14.3 / `docs/SELF_RESEARCH_PATH.md` §12.6
> 自己登记的下一件实证债 **G8** 推进。契约先于代码：
> `docs/G8_CPU_REF_CONTRACT.md`。主链 **139/139**（V19 61/61）。
> 主干、backend_contract、R52 模块、既有理论文档 **一行未改**。

### 15.1 ★ 先认账：R52 把整条 G8 挂「须目标机」是口径过宽

R52 §14.3 写「G8：目标机在设备二进制上复跑 FFT↔IIR 逐位一致性
（bf16/fp32）」。但 `simplcore/core/backend/backend_contract.py` 的
`backend_acceptance_plan()` **自己**把 `cpu_ref` 标为
`local_verifiable: True`，其 base 清单第四项原文是
**「FFT↔IIR 双形式、分块状态携带、回滚逐位恢复」**；
只有 `cuda` / `hip_dcu` 才标 `local_verifiable: False` + `device_only` 非空。

R52 只测了第一项（双形式逐位，得真负面），却把**整条 G8** 挂到
「须目标机设备二进制」。本轮收窄：G8 拆三段，
**其中 cpu_ref 的数值规格层本轮沙盒真跑**。

### 15.2 G8 三段拆分（不销账）

| 段 | 内容 | 本轮状态 |
|---|---|---|
| **G8-a** | cpu_ref **数值规格层**：双形式 / 分块状态携带 / 回滚逐位恢复 | **已真跑 → PARTIAL** |
| **G8-b** | cpu_ref **编译层**：`-ffp-contract=off` 编译 + 5 算子 ctypes 冒烟 | **仍 BLOCKED**：`csrc/sc_ref_backend.c` 当前 main 不存在 |
| **G8-c** | **设备二进制** cuda / hip_dcu：nvcc/hipcc 编译、PTX/HSACO、warp/wavefront 归约、9 项 conformance_runner | **仍 BLOCKED**：契约自标 `local_verifiable: False` |

`g8.status = PARTIAL_CPU_REF_ONLY`、`g8_cleared = false`。
**G8 整体仍不销账**；S17 的「G8 未销账前不得关闭该债」继续有效。

### 15.3 三项实测（D1 真负面 + D2/D3 跨路径正面）

固定规格 `V=32,d=16,R=2,K=3,n_layers=2,rho=0.90,seed=7`、
`(2,8)` 合成 tokens、fp64、第 0 层 SGC 分支，判定一律 `tobytes()`：

| # | 判据 | 实测 |
|---|---|---|
| **D1** | FFT↔IIR 双形式逐位 | **False**：34 ULP / 150 of 256 元素；容差口径 `passed=True` |
| **D2** | **分块状态携带逐位** | **True**：4 种切分（`{2}` / `{3,6}` / `{1,3,5,7}` / 逐点）、0 ULP、含最终状态 |
| **D3** | **回滚逐位恢复** | **True**：5 个回滚点（t=1,3,5,6,7）、0 ULP、含最终状态 |

D2/D3 是**跨路径**判定（整段 ↔ 快照/恢复后继续；直接尾段 ↔ 快照重放），
不是同一段代码自比较。恒真对照（同段代码跑两次）逐位 True，
但显式标 `health_gate_informative: false` —— **不提供区分力**
（延续 R51/R52 口径）。

### 15.4 ★ D1 加深：不是换求和顺序能修，34 ULP 也不是常数

- **15 组 seed×rho 复核全为 `False`**，ULP 范围 **34–17377**；
  R52 的 34 只是 `seed=7/rho=0.9` 单点值，**不是普适常数**；
- 归因逐层拆开：`einsum(optimize=True)` vs `False` 在**同一输入**下
  S 层就有 **1152 ULP** 差、ys 层 23 ULP；`rho**(t-u)` 预计算幂
  vs `rho*S` 递归加权另有 **1664 ULP** 差；
- 构造「同序规范候选」（pow 展开按 u 升序 + 无 optimize einsum）
  与流式仍差 **45 ULP / 99 元素** —— **候选失败，如实登记**。

结论：偏差是**多条浮点运算路径的组合差异**，不是单一求和顺序问题。
这对设备后端反而更不利：不同 arch 的归约顺序、FMA 收缩策略
（`-ffp-contract=off` 正是为此）会再引入一层。
**不把容差通过、也不把 D2/D3 的绿包装成 D1 逐位通过**（S9/S17）。

### 15.5 独立验证器部署（延续 R51 已达成能力）

`scripts/g8_verifier_entry.py` 起**独立 OS 子进程**，只加载本仓冻结规格
`numpy_lm.py` + 标准库，`probe_module_loaded=false`，从原始
`(config, tokens, boundaries, rollback_points)` 独立重算 D1/D2/D3：

- D1 的 34 ULP / 150 元素 / 「逐位 False + 容差 True」、
  D2 4 切分、D3 5 点 —— 与探针模块**逐项一致**；
- **11/11 污染负例全 `REJECT`**：自评分、自报结论、
  **`g8_cleared:true`**（把绿包装成销账）、`device_verified`、
  权重字段、token 越界、boundaries/回滚点非法、未知 format、
  `bitwise_override`（容差冒充逐位）；
- 报告层谎报「D1 翻绿 / G8 销账 / 状态 ACHIEVED」全被独立重算检出；
- **D2/D3 为绿也未触发销账**（硬规则，不是自报）。

这不是新增里程碑，是把已达成的 P2 能力继续部署到 G8-a。

### 15.6 判定分层（不因本轮翻案）

| | R52 | **R53** |
|---|---|---|
| G8 cpu_ref 数值规格层 | 未测 | **已真跑：D2/D3 ✔、D1 ✘（PARTIAL）** |
| G8 cpu_ref 编译层 / 设备二进制 | BLOCKED | **仍 BLOCKED（G8-b / G8-c）** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S17
**逐字保留、一字未删**。本轮跑出的是**参考层数值规格证据**，
不是能力变强、不是递归加速、不是开放世界反馈。

### 15.7 新增停止条件

- **S18** 把「D2/D3 逐位成立」「cpu_ref 数值规格层已真跑」
  「主链通过数增加」表述成「G8 已销账 / backend_contract 全达标 /
  设备后端已验」→ **按 S5 拒绝提交，不翻案**；
  `g8_cleared` 在 G8-b/G8-c 未销账前恒为 `false`。
- **S19** 把恒真同序对照当成区分力、省略 D1 的 15 组合真负面、
  或把 34 ULP 当成普适常数固定引用 → **按 S5 与 S9 拒绝提交**；
  D1 未逐位达标前不得表述成「FFT↔IIR 双形式逐位一致」。

### 15.8 治理⑤：只加外挂探针，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、S1–S17 **逐字不变**。`numpy_lm.py`、
`backend_contract.py`、`sgc.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`endogenous_probe.py`、
`paper/reports/*`、`docs/SMM_SGC_SELF_EVOLUTION.md`、
注意力文件、主干更新律、模型权重 **一行不改**
（V19 D/E 组静态断言）。R49–R52 四份分层报告 **不改写结论**，
R53 是第五份。

### 15.9 对外表述（在 §14.9 后补一句，原句不删）

> 另把 G8 拆成 cpu_ref 数值规格层 / 编译层 / 设备二进制三段，
> 并在本仓纯 NumPy fp64 参考层真跑了第一段：分块状态携带与回滚
> 逐位恢复成立，FFT↔IIR 双形式逐位**仍不成立**（15 组组合全负面，
> 已归因）。**G8 整体未销账，G3 1B 权重 oracle 仍 BLOCKED，
> 严格 RSI / L4 / L5 仍未达到**；P3–P6 定义性不成立，
> 不声称递归自加速。


---

## 16 R54：G8-b 声明纠偏 —— 仓库最在意的「声明体系互相打架」自查修复

> 外部输入。按 §15.2 / `docs/SELF_RESEARCH_PATH.md` §13.6
> 自己登记的下一件 **G8-b** 推进。契约先于代码：
> `docs/G8B_CLAIM_CORRECTION_CONTRACT.md`。主链 **146/146**
>（V20 63/63）。**本轮不新增能力，只做声明纠偏与既有证据锚定。**
> 严格 RSI 仍 `NOT_ACHIEVED`。

### 16.1 ★ 先认账：R53 制造了一个与仓库既有事实冲突的声明

`paper/reports/claim_registry.md` 开篇原文：

> 这类稿件的失败模式几乎从不是「定理不够多」，而是**声明体系互相打架**。

R53 的 §15.2 / §13.2 / `G8_CPU_REF_CONTRACT.md` / `L2_MEMORY_UPGRADE.md` §13 /
`CHANGELOG` R53 段一致写：

> **G8-b 仍 BLOCKED**：`csrc/sc_ref_backend.c` 当前 main 不存在

**这是错的**。两个根因：

1. **路径写错**：真实文件是
   **`simplcore/csrc/sc_ref_backend.c`**（实测 24656 B，一直在实时 main）。
   `docs/REF_BACKEND.md` 开头写的就是正确路径 —— R53 读了这份文档
   却没核对。V19 D 组那条
   `★ cpu_ref 编译层仍 BLOCKED：csrc/sc_ref_backend.c 不存在`
   是**错误路径下的假阴性**，却以 `ok=True` 进了 R53 报告。
2. **没读仓库自己的既有证据**：R53 只看了
   `backend_acceptance_plan()` 里「5 算子 ctypes 冒烟」一句，
   没往下读 `build_backend.sh` / `build_ref_backend.sh` /
   `validate_backend.py` V1–V3 / `test_ref_backend.py`。
   实际上 **G8-b 早已在主链真跑且全绿**。

### 16.2 既有证据锚定（本轮真复核，非新增能力）

| 既有证据 | 内容 | 本轮复核 |
|---|---|---|
| `build_backend.sh` cpu 分支 | 每轮 `BACKEND=cpu` 真编译：`cc -std=c99 -O2 -ffp-contract=off -fPIC -shared` | 编译 OK，20664 B `.so` |
| `build_ref_backend.sh` | `-std=c99 -O2 -ffp-contract=off -fvisibility=hidden -Wall -Wextra -shared -fPIC` | 真跑 OK，导出全部 `sc_*` |
| `validate_backend.py` **V1** | docstring 原文「CPU 参考后端真编译（-ffp-contract=off，契约 P0-chunked-carry 硬要求）」 | 主链既有 |
| `validate_backend.py` **V2** | dlopen + ABI v1 + **14 个设备内核符号全命中** | **实测 ABI=1、14/14** |
| `validate_backend.py` **V3** | **5 个算子的真 ctypes 编组数值冒烟** | 本轮独立复核 `max\|Δ\|=4.77e-07 < 1e-5` |
| `scripts/test_ref_backend.py` | **16 项数值自测 + 1 项 ABI 版本核对**（共 **17 个 `[PASS]`**），数值覆盖**全部 14 个 ABI 键**（不止 5 个） | **真跑 17/17 全 PASS**，worst_rel 最大 1.07e-07 |
| 其中两项硬检查 | **chunked-carry 字节级一致**、**冻结位逐位=True** | 均在 17 项里 PASS |

另有一处已知工具观察：`validate_backend.py --so <相对路径>` 会触发
`pathlib.relative_to` 异常。本轮**不改它**（append-only），审计脚本
一律传绝对路径，如实登记，不影响结论。

### 16.3 ★ 作废声明与纠偏后的 G8 状态（R53 原文保留不改）

按 append-only 原则，**R53 的脚本与五段文档一字不删**，
但以下声明**以 §16 为准、整体作废**：

| 位置 | 作废内容 |
|---|---|
| §15.2 表格 G8-b 行 | 「仍 BLOCKED：`csrc/sc_ref_backend.c` 当前 main 不存在」 |
| §15.2 G8-b 段 / §15.6 判定表 | G8-b 的 BLOCKED 口径 |
| §13.2 表格 / §13.6 下一件 | 「补 `csrc/sc_ref_backend.c`」 |
| `G8_CPU_REF_CONTRACT.md` §1/§3.3/§9 | G8-b BLOCKED 及「C 源不存在」 |
| `L2_MEMORY_UPGRADE.md` §13 | 「G8-b（编译层，`csrc/sc_ref_backend.c` 缺件）」 |
| `CHANGELOG` R53 段 | G8-b BLOCKED 表述与下一件 G8-b |
| `G8_CPU_REF_VALIDATION.json` | `g8.g8b_cpu_ref_compile: BLOCKED` 与 V19 D 组那条假阴性断言 |

**R53 报告保持不改**（历史可复跑）；冲突按
`claim_registry.md` 的「冲突消解决议」范式**显式登记而非抹除**。

| 段 | R53 | **R54** |
|---|---|---|
| G8-a cpu_ref 数值规格层 | PARTIAL（D1 真负面 / D2 D3 ✔） | **不变** |
| **G8-b cpu_ref 编译层** | **BLOCKED（错）** | **ACHIEVED（既有证据，非本轮新增能力）** |
| G8-c cuda/hip_dcu 设备二进制 | BLOCKED | **仍 BLOCKED（真）** |
| 9 项 `conformance_runner` | 未登记 | **BLOCKED（真：`import torch`）** |
| `backend_bridge.load_backend` 完整链 | 未登记 | **BLOCKED（真：`import torch`；`ctypes.CDLL` 直连 dlopen 已真跑）** |
| 16 项数值覆盖 | 未登记 | **全 14 ABI 键 + chunked-carry 字节级 + 冻结位逐位** |
| `g8_cleared` | false | **仍 false** |

`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`。
**G8 整体仍不销账**，三条理由一条未动：
**D1 双形式逐位仍不成立**（R53 15 组合全负面，34–17377 ULP）、
G8-c 须目标机、9 项 conformance / `load_backend` 须装 torch 的目标机。
S17 的「G8 未销账前不得关闭该债」继续有效。

### 16.4 ★ 口径边界：不拿编译层的绿去修 D1

- `test_ref_backend.py` 的 16 项数值自测**绝大多数是容差口径**
  （worst_rel 3.79e-08 ~ 1.07e-07），只有
  **chunked-carry 字节级一致**与**冻结位逐位=True**是逐位项；
- C 后端的「chunked-carry 字节级一致」是
  **`sc_chunked_iir_scan` 分块 vs 整段**在 C 内核内部的对照，
  与 R53 的 **D1（NumPy 稠密 Toeplitz ↔ `stream_step` 双形式）**
  是**不同实体、不同路径** —— **不构成 D1 修复**；
- `-ffp-contract=off` 只约束 **CPU 参考编译**；
  nvcc/hipcc 的 FMA 收缩与归约顺序**未验**；
- **不把「17/17 全绿」「G8-b ACHIEVED」「主链通过数增加」表述成
  「G8 已销账 / D1 已修复 / backend_contract 全达标 / 设备后端已验」**；
- **不把容差 ~1e-7 表述成逐位一致**（S9/S17 同源）。

### 16.5 独立验证器部署（延续 R51 已达成能力）

`scripts/g8b_verifier_entry.py` 起**独立 OS 子进程**，只加载标准库 +
NumPy + `ctypes`，`audit_module_loaded=false`，从 witness
（C 源 basename、编译 flags、期望 14 符号、5 算子清单）
**独立真编译 → dlopen → ABI/符号核对 → 5 算子 ctypes 数值冒烟**：

- ABI=1、14/14 符号、5 算子容差冒烟与审计模块**逐项一致**；
- **12/12 污染负例全 `REJECT`**，其中专挡三条：
  **去掉 `-ffp-contract=off`**（契约硬要求）、
  **`g8_cleared:true`**（拿编译层绿销账）、
  **`d1_repaired:true`**（拿 16 项绿修 D1）；
  另含 `bitwise_override`、自评分、自报结论、符号/算子清单篡改、
  路径注入（src 含 `/`）、未知 format；
- 报告层谎报「G8 销账 / ACHIEVED / D1 已修复」全被独立重算检出；
- 硬规则：**D2/D3 式的绿、编译层的绿都不触发销账**。

这不是新增里程碑，是把已达成的 P2 能力继续部署到声明纠偏审计。

### 16.6 判定分层（不因本轮翻案）

| | R53 | **R54** |
|---|---|---|
| G8-b | BLOCKED（错） | **ACHIEVED（纠偏，既有证据）** |
| G8-a / G8-c / conformance 9 项 | PARTIAL / BLOCKED / 未登记 | **不变 / 仍 BLOCKED / 仍 BLOCKED** |
| `g8_cleared` | false | **仍 false** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S19
**逐字保留、一字未删**。本轮是**声明纠偏**，不是能力变强、
不是递归加速、不是开放世界反馈。

### 16.7 新增停止条件

- **S20** 把「G8-b ACHIEVED」「17/17 全绿」「主链通过数增加」
  表述成「G8 已销账 / D1 已修复 / backend_contract 全达标 /
  设备后端已验」→ **按 S5 拒绝提交，不翻案**；
  `g8_cleared` 在 D1、G8-c、9 项 conformance 未销账前恒为 `false`。
- **S21** 把 16 项数值自测的容差 worst_rel ~1e-7 表述成「逐位一致」、
  或把 C 后端 `sc_chunked_iir_scan` 的 chunked-carry 字节级一致
  说成 R53 的 D1 双形式逐位成立 → **按 S5 与 S9 拒绝提交**；
  D1 未逐位达标前不得表述成「FFT↔IIR 双形式逐位一致」。

### 16.8 治理⑥：只做声明纠偏，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、S1–S19 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`simplcore/csrc/sc_ref_backend.c`、
`build_backend.sh` cpu 分支语义、`build_ref_backend.sh`、
`test_ref_backend.py`、`validate_backend.py` 的 V1/V2/V3、
`sgc.py`、`smm.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`self_backbone_oracle.py`、
`g8_cpu_ref_probe.py`、`endogenous_probe.py`、`paper/reports/*`、
`docs/REF_BACKEND.md`、注意力文件、主干更新律、模型权重
**一行不改**（V20 D 组静态断言）。R49–R53 五份分层报告
**不改写结论**，R54 是第六份（且不是新的能力线）。

本轮既有脚本**仅改 2 个**：`scripts/validate_backend.py`（V20 聚合）
与 `scripts/build_backend.sh`（计数），与 R52/R53 同口径。

### 16.9 对外表述（在 §15.9 后补一句，原句不删）

> 另做了一次声明纠偏：上一轮把 cpu_ref 编译层（G8-b）判成 BLOCKED
> 是路径写错且未读仓库既有证据；该层实际早已真编译、真 dlopen 14 符号、
> 17 项自测全绿，现纠偏为 ACHIEVED（既有能力，非新增）。
> **G8 整体仍未销账**：双形式逐位不成立、设备二进制与 9 项 conformance
> 仍须目标机。**G3 1B 权重 oracle 仍 BLOCKED，严格 RSI / L4 / L5 仍未达到**；
> P3–P6 定义性不成立，不声称递归自加速。


---

## 17 R55：9 项 conformance 判据分层（函数入口 BLOCKED 不变，判据语义本地独立重算）

> 外部输入。按 `docs/SELF_RESEARCH_PATH.md` §14.5 登记的下一件
> **9 项 conformance / G8-c** 推进。契约先于代码：
> `docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md`。主链 **153/153**
>（V21 74/74）。**本轮不是认错，是把声明分层**；R54 原判不变。
> 严格 RSI 仍 `NOT_ACHIEVED`。

### 17.1 ★ 三层口径：同一件事，三种不同的声明

R54 §16.3 写「9 项 `conformance_runner` → **BLOCKED（真：`import torch`）**」。
**这个判断成立，本轮不改、不翻案、不作废**：`conformance_runner.py`
顶层 `import torch`，`BackendAdapter` 接口全是 `torch.Tensor`，
`CtypesBackendAdapter` 段内 `torch` 出现 111 次，沙盒实测 `torch: NO`。

但「**函数入口跑不了**」与「**9 项判据的语义能否在本地独立重算**」
是两层不同声明。R54 只登记了第一层，本轮补上第二、三层：

| 层 | 对象 | 状态 |
|---|---|---|
| **L1** 函数入口 | `run_conformance(load_backend("…so"))` 本体 | **仍 BLOCKED**（R54 原判不变） |
| **L2** 判据语义 | 9 项各自的判据（数值 / 逐位 / 结构审查） | **8 项本地独立重算通过，1 项真 BLOCKED** |
| **L3** 设备二进制 | nvcc/hipcc、PTX/HSACO、warp/wavefront 归约 | **仍 BLOCKED**（G8-c，实测 `nvcc: NO` / `hipcc: NO`） |

`paper/reports/claim_registry.md` 开篇「失败模式几乎从不是定理不够多，
而是**声明体系互相打架**」—— 本轮贡献是**给同一件事标清三层口径**，
不是宣布上一轮错了。R49–R54 六份分层报告结论**一份不改**。

### 17.2 ★ 最关键的纪律：独立重算 ≠ 调用既有函数

本轮所有真跑都是**独立重算**：不 import `conformance_runner` /
`backend_bridge` / `CtypesBackendAdapter`；只读本仓冻结契约文本
（16 op / 14 ABI 键 / `OP_TO_METHODS`）+ 标准库 + NumPy + ctypes，
真编译 `simplcore/csrc/sc_ref_backend.c`（`-ffp-contract=off`）后
`ctypes.CDLL` 直连调用真 C 内核。输入用 **NumPy `default_rng` 固定
seed + 小规格**（dual-form `L=512`、chunked-carry `L=64`），
**不是**既有默认 profile（`L=4096` / `chunk=512` / `torch.Generator`）。

`docs/REF_BACKEND.md` 与 `scripts/test_ref_backend.py` docstring 原文
「torch 集成跑批（conformance_runner）在装 torch 的目标机上执行」
**继续有效** —— 本轮跑的**不是**那个集成跑批。

> **「8 项判据语义独立重算通过」不得表述成「9 项 conformance 达成」、
> 「Phase 0 闸门达成」或「`run_conformance` 已跑」**（S22）。

### 17.3 9 项逐项实测（判据原文取自 9 个 `_check_*`）

| # | 检查名 | 判据 | 本轮结果 |
|---|---|---|---|
| 1 | P0-backend-conformance | 16 契约算子有实现且冒烟可运行 | **独立重算通过**：16 op / 14 ABI 键 / dlopen **15/15 符号** / ABI v1 / 5 算子 ctypes 冒烟 |
| 2 | P0-stream-bitexact | psi 谱核 **FFT** ↔ 二阶 **IIR**，fp32 `max\|Δ\|<4e-5` | **独立重算通过**：NumPy 四层完整口径，`L=512`，**`max\|Δ\|=2.15e-6`**（容差） |
| 3 | P0-chunked-carry | 分块 vs 整段，输出与终态**逐位**一致 | **独立重算通过**：5 切分、**0 ULP**、含终态；另锚定既有 C 后端字节级证据 |
| 4 | P0-frozen-mask | 冻结位 p/m/v **逐位**不动，可训位 ≈ 手工 AdamW | **独立重算通过**：调真 C 内核 `sc_adamw_frozen_mask`（`rc=0`），冻结位逐位、可训位 `max\|Δ\|=2.38e-7` |
| 5 | P0-bf16-accum | bf16 输入 / fp32 累加 vs fp64，≤1e-2 | **BLOCKED**：沙盒无 `torch.bfloat16` / 无 `ml_dtypes`；**不自造位截断冒充** |
| 6 | P0-shard-2way | 2 路 **逐位**、4 路容差内 | **独立重算通过**：2 路逐位、4 路 `max\|Δ\|=4.77e-7` 在容差内 |
| 7 | P0-no-attention | 注册表结构审查，零禁止名 | **独立重算通过**：ast 解析 **19 个 `REQUIRED_METHODS`**、禁止词命中 `[]`（**纯结构，零 torch**） |
| 8 | C-stream-serialize | 状态 serialize→deserialize **逐位**往返 | **独立重算通过**：5 个状态张量按 dtype 打包/解包逐位，blob 910 B |
| 9 | C-rollback | 快照→回滚→续跑 **逐位**一致 | **独立重算通过**：尾段 **0 ULP** |

**汇总**：`n_independent_recompute_pass = 8`、
`n_anchored_existing = 1`（第 3 项）、`n_blocked = 1`（第 5 项 bf16）。
**9 项 conformance 作为整体仍不达成。**

### 17.4 ★ 口径边界：两个「双形式」不是一回事

| | conformance P0-stream-bitexact | **R53 D1** |
|---|---|---|
| 对照臂 | psi 谱核 **FFT 因果卷积** ↔ 二阶 **IIR 递推** | NumPy **稠密 Toeplitz** `einsum` ↔ `stream_step` |
| 判据 | `max\|Δ\| < 4e-5`（**容差**） | `tobytes()` **逐位** |
| 结果 | 本轮 `2.15e-6` → **通过** | **False**（15 组合全负面，34–17377 ULP） |
| 关系 | **不同实体、不同判据** | **不因本轮改变** |

本轮 `max|Δ| > 0` 本身就证伪了「逐位一致」。
**不把第 2 项的容差通过说成 D1 已修复或逐位一致**（S23）。
同理第 3 项的 NumPy IIR 逐位与 R54 锚定的
`sc_chunked_iir_scan` 内部分块 vs 整段字节级一致，
是**两个独立证据**，不互相替代。

### 17.5 独立验证器部署（延续 R51 已达成能力）

`scripts/g8c_verifier_entry.py` 起**独立 OS 子进程**，只加载标准库 +
NumPy + ctypes，`probe_module_loaded=false`、`torch_imported=false`，
从 witness 独立**真编译 → dlopen → 重算 9 项判据**：

- 8/9 分层、dual-form `2.15e-6`、15/15 符号、19 方法
  与探针模块**逐项一致**；
- **15/15 污染负例全 `REJECT`**，其中专挡五条：
  **去掉 `-ffp-contract=off`**、
  **`run_conformance_called:true`**（独立重算冒充函数入口）、
  **`g8_cleared:true`**（拿 8 项绿销账）、
  **`d1_repaired:true`**（拿 dual-form 容差修 D1）、
  **`bf16_item_passed:true`**（假跑 bf16）；
  另含 `bitwise_override`、自评分、自报结论、9 项名替换、
  分层计数改成 9/0/0、边界切分不覆盖 L、路径注入、未知 format；
- 报告层谎报「9 项达成 / 入口已调 / G8 销账 / D1 修复」全被检出。

这不是新增里程碑，是把已达成的 P2 能力继续部署到判据分层。

### 17.6 判定分层（不因本轮翻案）

| | R54 | **R55** |
|---|---|---|
| `run_conformance` 函数入口 | BLOCKED | **仍 BLOCKED（不变）** |
| 9 项判据语义本地独立重算 | 未登记 | **8 项通过 / 1 项 BLOCKED（分层补登记）** |
| G8-c 设备二进制 | BLOCKED | **仍 BLOCKED** |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| `g8_cleared` | false | **仍 false** |
| D1 双形式逐位 | False | **仍 False** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S21
**逐字保留、一字未删**。本轮是**判据分层**，不是能力变强、
不是递归加速、不是开放世界反馈。

### 17.7 新增停止条件

- **S22** 把「8/9 判据语义独立重算通过」「主链通过数增加」
  表述成「9 项 conformance 达成 / Phase 0 闸门达成 /
  `run_conformance` 已跑 / G8 已销账 / backend_contract 全达标 /
  设备后端已验」→ **按 S5 拒绝提交，不翻案**；
  `g8_cleared` 在 L1 入口、bf16 项、G8-c、D1 未销账前恒为 `false`。
- **S23** 把 conformance 的 P0-stream-bitexact（psi 谱核 FFT ↔ IIR，
  **容差** `4e-5`）表述成 R53 的 D1 双形式**逐位**成立，或把
  `max|Δ|=2.15e-6 > 0` 包装成「逐位一致 / D1 已修复」→
  **按 S5 与 S9 拒绝提交**；D1 未逐位达标前不得表述成
  「FFT↔IIR 双形式逐位一致」。

### 17.8 治理⑦：只做判据分层，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、R54 治理⑥、S1–S21 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`simplcore/csrc/sc_ref_backend.c`、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` 的 V1/V2/V3、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`g8b_claim_audit.py`、`endogenous_probe.py`、`docs/REF_BACKEND.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重 **一行不改**
（V21 D 组静态断言）。R49–R54 六份分层报告 **不改写结论**，
R55 是第七份。本轮既有脚本**仅改 2 个**
（`validate_backend.py` V21 聚合 / `build_backend.sh` 计数）。

### 17.9 对外表述（在 §16.9 后补一句，原句不删）

> 另把 9 项 conformance 拆成三层：既有 `run_conformance` 函数入口
> 仍需装 torch 的目标机（不变）；9 项判据语义中有 8 项已在本仓
> NumPy+ctypes 参考层独立重算通过（含 dual-form 容差 2.15e-6、
> 分块携带与回滚逐位），bf16 项因缺 dtype 仍未跑；设备二进制
> 仍须目标机。**9 项 conformance 作为整体未达成，G8 整体未销账，
> 双形式逐位不成立，G3 1B 权重 oracle 仍 BLOCKED，
> 严格 RSI / L4 / L5 仍未达到**；P3–P6 定义性不成立，
> 不声称递归自加速。

---

## 18 R56：L1 函数入口真跑（9 项 conformance 集成跑批，CPU 参考层）

> 外部输入。按 `docs/SELF_RESEARCH_PATH.md` §15.6 登记的下一件
> **L1：装 torch 跑 `run_conformance(load_backend(…))` 9 项集成跑批 +
> `load_backend` 完整链 + bf16 项** 推进。契约先于代码：
> `docs/G8C_L1_INTEGRATION_CONTRACT.md`。验收 **78/78**，
> 主链 V22 接入 → **160/160**。**本轮是环境补齐，不是翻案**；
> R54 / R55 原判不变。严格 RSI 仍 `NOT_ACHIEVED`。

### 18.1 ★ 环境补齐 ≠ 翻案：三层口径推进

R54 §16.3 / R55 三层口径写「L1 函数入口 `run_conformance(load_backend(…))`
→ **BLOCKED**（真：`import torch`）」。**这个判断在当时成立，本轮不改、
不翻案、不作废**：R55 实测 `torch NO / ml_dtypes NO / nvcc NO / hipcc NO`，
`conformance_runner.py` 顶层 `import torch`，`CtypesBackendAdapter`
段内 `torch` 出现 111 次。

本轮唯一变化是**环境**：PyPI 镜像可达，装上
`torch 2.15.0+cu132`（`cuda_available=False`，**纯 CPU 执行**），
于是 §15.6 的 L1 从「须目标机」变成「本机即可真跑」：

| 层 | R55 | **R56** |
|---|---|---|
| **L1** 函数入口 `run_conformance(load_backend(…))` | BLOCKED | **ACHIEVED（CPU 参考层真跑）** |
| **9 项集成跑批** | 整体未达成 | **9/9 真跑通过**（默认 `L=4096`） |
| **bf16 判据项** | BLOCKED（无 dtype） | **真跑通过**（`torch.bfloat16`） |
| **L2** 判据语义独立重算 | 8/9（NumPy+ctypes，不 import torch） | **不变**（R55 报告不改） |
| **L3** 设备二进制 nvcc/hipcc / PTX/HSACO | BLOCKED | **仍 BLOCKED** |
| `g8_cleared` | false | **仍 false** |

R49–R55 七份分层报告结论**一份不改**。R55 报告里的
`run_conformance_entry_called: false` / `nine_item_conformance_achieved: false`
**保持原样**（append-only）；本轮是**新事实**，不是「当时判断错了」。
为免歧义，本轮**不复用** `nine_item_conformance_achieved` 字段名，
改用 `integration_runner_9_of_9_pass` / `device_binary_verified` /
`full_conformance_including_device` 三个新字段。

### 18.2 ★ 真跑的是函数入口 + 完整链，不是独立重算

R55 的 8 项是「判据语义的本地独立重算」（不 import torch、
NumPy `default_rng` + `ctypes.CDLL` 直连 + `L=512`）。
本轮**恰恰相反**，真正调用既有函数本体：

```
cc -std=c99 -O2 -ffp-contract=off -fPIC -shared
   simplcore/csrc/sc_ref_backend.c -lm -o .so
     ├─ symbol_report(.so)  → 14/14 符号 / missing [] / ABI v1 / compatible=True
     ├─ load_backend(.so)   → CtypesBackendAdapter（完整链，非 FakeCLib）
     └─ run_conformance(ad, length=4096, chunk=512, batch=2, dim=16,
                        num_bases=8, local_kernel=4, seed=2026)
                       → 9/9 PASS，0.2 s
```

- `load_backend` 是 `backend_bridge.py` 的**原函数**；
- `run_conformance` 是 `conformance_runner.py` 的**原函数**，
  9 个 `_check_*` 一个不少；
- 输入是**既有默认 profile**（`L=4096` / `torch.Generator`），
  **不是** R55 的 `L=512` NumPy 小规格；
- `.so` 来自 `sc_ref_backend.c` —— **fp32 CPU 参考后端**，
  不是 cuda/hip_dcu 设备内核。

两条证据**互不替代、数值不要求相等**：
R55 dual-form `2.15e-6`（NumPy 四层 / `L=512`）与
R56 `2.891e-6`（C 内核 / `L=4096`）是不同实现、不同规格下
**同一判据各自通过**。

### 18.3 9 项逐项实测（默认全口径）

| # | 检查名 | 结果 |
|---|---|---|
| 1 | P0-backend-conformance | PASS：契约全部 16 算子有实现且冒烟通过 |
| 2 | P0-stream-bitexact | PASS：`max\|Δ\|=2.891e-06 < 4e-5`（**容差**，非逐位，`L=4096`） |
| 3 | P0-chunked-carry | PASS：输出逐位 / 终态逐位（`chunk=512`） |
| 4 | P0-frozen-mask | PASS：冻结位逐位不动 / 可训位≈手工 AdamW |
| 5 | **P0-bf16-accum** | **PASS**：`gemm+rmsnorm+ce_loss vs fp64` 最差相对误差 `3.42e-03 ≤ 1e-2` —— **R55 唯一 BLOCKED 项，本轮真跑通过** |
| 6 | P0-shard-2way | PASS：2 分片逐位 / 4 分片容差内 |
| 7 | P0-no-attention | PASS：注册表 19 算子，禁止名命中 无 |
| 8 | C-stream-serialize | PASS：5 个状态张量往返逐位，2671 bytes |
| 9 | C-rollback | PASS：快照→回滚→续跑 逐位一致 |

`torch-reference` oracle 对照同 profile 亦 **9/9 PASS**（0.5 s，
dual-form `2.950e-06`，与 c-abi 不同实现各自通过）。
`== 结论: 通过（可进入 Phase 0 验收）==`。

### 18.4 ★ CPU 参考层 ≠ 目标机 / 设备验收（S25）

| | 本轮真跑 | **未跑** |
|---|---|---|
| torch | `2.15.0+cu132`，`cuda_available=False`，`device=cpu` | GPU / CUDA kernel |
| .so | `sc_ref_backend.c` **fp32 CPU 参考内核** | nvcc/hipcc 的 PTX/HSACO |
| 归约 | C 标量循环 | warp / wavefront 归约 |
| 9 项 | **集成跑批 9/9（CPU 参考层）** | 设备二进制一致性 |
| G3 | — | 上游 1B 权重 logits oracle **仍 BLOCKED** |

实测 `nvcc: NO` / `hipcc: NO` 未变；后端契约自标
`local_verifiable: False` 的设备项**仍须目标机**。
`g8.status` 保持 `PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED` **不升级里程碑**，
只把 `conformance_9_items` 更新为
`FUNCTION_ENTRY_ACHIEVED_CPU_REF / INTEGRATION_9_OF_9_PASS`；
`g8_cleared` 恒 `false`。

**环境如实登记**（不假装干净）：CPU-only 源
`download.pytorch.org/whl/cpu` **403 不可达**；实际取 PyPI 镜像
`torch-2.15.0-…manylinux_2_28_x86_64.whl`（539.2 MB，带 CUDA 依赖声明），
补依赖时 `nvidia-cusolver` 落盘 `[Errno 28] No space left on device`
→ `pip cache purge` 释放 2992.1 MB → 定向补 `nvidia-cudnn-cu13`；
残留告警「torch 要求 `9.26.0.51`，实装 `9.29.0.40`」——
**CPU 路径不触达 cudnn**，以 `torch.cuda.is_available() is False`
硬断言钉死，版本偏差**登记在案、不隐藏**。

**包级 import 回归（只登记不修）**：真跑时发现
`simplcore/core/__init__.py:305` 仍 `from .deploy.campaign import
HBM_4090D_BYTES`，而另一条线（v31→v44）已把它更名为
`HBM_目标加速设备_BYTES`，导致 `import simplcore.core` 抛 ImportError。
本轮用**命名空间旁路加载**（注册 5 个带 `__path__` 的空 `ModuleType`，
不执行 `core/__init__.py`）绕开，**不改任何既有文件**；
`backend_bridge.py` / `conformance_runner.py` / `sgc.py` / `gates.py`
全部原封不动加载。这是**加载方式**差异，不是绕过判据。
该回归**如实登记为附带发现**，不计入任何销账，留给另一条线处理。

### 18.5 ★ 与 v44「终版完全好」不同实体（S24）

当前 CHANGELOG 顶部是另一条线的
「终版：完全好，判定不再依赖任何口径覆盖（v44）」，
判据为 **toy axes 探针**（`V=62 / L=128 / 800 步 / CPU`，
bpc 混 / bpc 纯 / query nll / 检索 EM / 泛化 EM / 泄漏 EM
五轴 `5 赢 1 平 0 输`、`no_caveat=True`，对照为同 16,384 B ring-KV）。

| | **v44「完全好」** | **R56「9/9 集成跑批」** |
|---|---|---|
| 对象 | toy 序列模型五轴质量/泄漏 | backend C-ABI 16 算子契约一致性 |
| 判据 | bpc / EM / TOST 等价覆盖 | 9 项 conformance（数值/逐位/结构） |
| 规模 | `V=62 / L=128 / 800 步` | `L=4096 / chunk=512` |
| 下一关 | 340M from-scratch 多 seed A/B | L3 设备二进制 / G1–G7 / M3 1B |

**两者互不构成对方的证据，也不互相销账**。v44 的「完全好」
不等于 conformance 达成、不等于 G8-c 验收、不等于严格 RSI；
R56 的 9/9 也不等于 toy 轴结论或真实任务收益。

### 18.6 独立验证器部署（延续 R51 已达成能力）

`scripts/r56_verifier_entry.py` 起**独立 OS 子进程**，从 witness
（C 源 basename、编译 flags、默认 profile、期望 9 项名、期望 9/0 计数）
独立**真编译 → 旁路加载 → 真跑 `run_conformance`**，
不加载探针、不接收自报 verdict。

**与 R55 的诚实差异**：R51/R55 验证器强调 `torch_imported=false`，
因为被验证对象是不依赖 torch 的 NumPy 重算；**本轮被验证对象就是
torch 函数入口**，故本子进程**必须 import torch**
（`torch_imported=true` 正确且必要，验收正向断言，不假装成 false）。
独立性仍由 `probe_module_loaded=false`、字段白名单 + checksum、
17 条污染负例、逐项布尔与 CPU 环境硬断言保证。

- 9/9、14/14 符号、ABI v1、`cuda_available=False`、
  `bf16_item_pass=true`、两条适配器与探针**逐项一致**；
- **17/17 污染负例全 REJECT**，专挡五条：
  **`g8_cleared:true`**（拿 9/9 销账）、
  **`device_verified:true` / `cuda_available:true`**（CPU 冒充设备）、
  **`d1_repaired:true`**（容差修 D1）、
  **`v44_implies_conformance:true`**（跨线串账）、
  **`bf16_item_passed:false`**（否认 bf16 真跑）；
  另含去掉 `-ffp-contract=off`、把 profile 换回 R55 的 `L=512`、
  自评分、自报结论、9 项名替换、计数改成 8/1、路径注入、未知 format、
  `bitwise_override`；
- 报告层谎报「G8 销账 / 设备已验 / D1 修复 / 入口未调 / 9 项未过」全被检出。

### 18.7 判定分层（不因本轮翻案）

| | R55 | **R56** |
|---|---|---|
| L1 `run_conformance` 函数入口 | BLOCKED | **ACHIEVED（CPU 参考层）** |
| 9 项集成跑批 | 整体未达成 | **9/9 通过（CPU 参考层）** |
| bf16 判据项 | BLOCKED | **真跑通过** |
| L2 判据语义独立重算 | 8/9 | **不变（R55 报告不改）** |
| L3 G8-c 设备二进制 | BLOCKED | **仍 BLOCKED** |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| `g8_cleared` | false | **仍 false** |
| D1 双形式逐位（R53） | False | **仍 False** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| G3 上游 1B 权重 oracle | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S21
**逐字保留、一字未删**。本轮是**环境补齐 + 函数入口真跑**，
不是能力变强、不是递归加速、不是开放世界反馈。

### 18.8 新增停止条件

- **S24** 把另一条线 v44「终版完全好 / `no_caveat=True` / 5 赢 1 平 0 输」
  表述成 conformance 9 项集成跑批达成、G8-c 设备验收、
  1B 目标机 oracle、或严格 RSI 达成（或反之，把 R56 的 9/9
  表述成 toy 轴结论 / 真实任务收益）→ **按 S5 与 S10 拒绝提交**；
  两条线不同实体、不互相销账。
- **S25** 把 **CPU 参考层**（`torch 2.15.0+cu132` /
  `cuda_available=False` / `sc_ref_backend.c` fp32 CPU 参考内核）
  的 9/9 集成跑批表述成「G8 已销账 / 设备后端已验 / PTX/HSACO 已编译 /
  warp 归约已验 / Phase 1 已开 / 1B 目标机 oracle 已交付」→
  **按 S5 拒绝提交**；`g8_cleared` 在 L3 设备二进制与 G1–G7
  未销账前恒为 `false`，`g8.status` 不得升级里程碑。

### 18.9 治理⑧：只补登记，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、R54 治理⑥、R55 治理⑦、S1–S23
**逐字不变**。`numpy_lm.py`、`backend_contract.py`、
`backend_bridge.py`、`conformance_runner.py`、
`simplcore/csrc/sc_ref_backend.c`、`build_ref_backend.sh`、
`test_ref_backend.py`、`validate_backend.py` 的 V1/V2/V3、
`sgc.py`、`gates.py`、`smm.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`self_backbone_oracle.py`、
`g8_cpu_ref_probe.py`、`g8b_claim_audit.py`、
`g8c_conformance_probe.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`paper/reports/*`、注意力文件、
主干更新律、模型权重、`simplcore/core/__init__.py`、
`simplcore/core/deploy/campaign.py` **一行不改**
（§18.4 的回归只登记不修，V22 D 组静态断言）。
R49–R55 七份分层报告 **不改写结论**，R56 是第八份。
本轮既有脚本**仅改 2 个**（`validate_backend.py` V22 聚合 /
`build_backend.sh` 计数），与 R52–R55 同口径。

### 18.10 对外表述（在 §17.9 后补一句，原句不删）

> 环境补齐后，`run_conformance(load_backend(…))` 函数入口已在本机
> CPU 参考层真跑，9 项集成跑批 9/9 通过（含 bf16 判据项），
> `load_backend` 完整链 14/14 符号 / ABI v1；R55 当时的 BLOCKED
> 判断在其环境下成立且不翻案。但这是 fp32 **CPU 参考内核**，
> 不是 cuda/hip_dcu 设备二进制；G8-c 仍须目标机，
> **G8 整体未销账，D1 双形式逐位仍不成立，G3 1B 权重 oracle
> 仍 BLOCKED，严格 RSI / L4 / L5 仍未达到**；
> 另一条线 v44 的 toy axes「完全好」与本协议不同实体。
> P3–P6 定义性不成立，不声称递归自加速。


### 18.11 补记：主链环境依赖变化与历史快照复跑

R56 装上 CPU torch 后主链出现三处环境耦合，处置全部如实登记在
`docs/G8C_L1_INTEGRATION_CONTRACT.md` §13，不隐藏、不绕过判据：
**V22 是套件级依赖**（`validate_backend.py` 本体仍零 torch，
R55 的 V1–V21 153/153 在无 torch 机器上仍可独立复跑）；
**V15 / V21 两份历史快照**按各自声明的「零 torch」前提用
`PYTHONNOUSERSITE=1` 复跑（V15 38/38、V21 74/74），
当前环境 `torch=True` 另登记在 R56 报告，不改任何既有文件；
**V7** 发现另一条线 `research/axis_sweep/` 两份报告含沙盒绝对路径，
本轮只登记不修、显式排除该目录并主动披露，本链文件全量受检；
**V6** 的自指误报以拆分旧常量名处置，规则本身未动。
G3 `logits_unverified` 仍成立（上游 1B 权重 / transformers /
safetensors / hub 四项仍缺，与 CPU torch 无关）。

---

## 19 R57：L3 设备二进制判据分层（L3-a 本地达成 / L3-b 仍真 BLOCKED）

> 外部输入。按 `docs/SELF_RESEARCH_PATH.md` §16.7 登记的下一件
> **L3 / G8-c：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、PTX/HSACO、
> warp/wavefront 归约）+ 在设备内核上重跑 9 项集成跑批** 推进。
> 契约先于代码：`docs/G8C_L3_DEVICE_READINESS_CONTRACT.md`。
> 验收 **78/78**，主链 V23 接入 → **167/167**。
> **本机真 BLOCKED，不假跑**；R56 的 L1 与 R55 原判均不变。
> 严格 RSI 仍 `NOT_ACHIEVED`。

### 19.1 ★ 本轮不是翻案，是把 L3 拆成两层

实测环境（2026-12-10）：

```
nvcc : NO      hipcc : NO      gcc : YES      clang : NO
torch 2.15.0+cu132 / cuda_available=False / device=cpu
probe_backend() -> CPU_REF / compiler=cc / warp_hint=32
（evidence: 未探测到设备工具链，回退 fp32 CPU 参考后端）
```

因此 **L3 设备二进制真编译 + 设备实跑，本机物理上做不了**。
本轮不假跑、不伪造 PTX/HSACO、不把 host 模拟说成设备验收，
沿用 R55 已验证有效的「判据分层」范式：

| 层 | R56 | **R57** |
|---|---|---|
| **L1** 函数入口 `run_conformance(load_backend(…))` | ACHIEVED_CPU_REF | **不变**（9/9 集成跑批，CPU 参考层） |
| **L2** 判据语义独立重算 | 8/9（R55 报告不改） | **不变** |
| **L3-a** 设备源码级就绪度 | 未登记 | **ACHIEVED_LOCAL**（静态审计 + host 模拟真编译/独立重算） |
| **L3-b** 设备二进制 nvcc/hipcc / PTX/HSACO / 设备内核上重跑 9 项 | BLOCKED | **仍 BLOCKED**（本机真 BLOCKED，不假跑） |
| `g8_cleared` | false | **仍 false** |

R49–R56 **八份**分层报告结论一份不改；R56 的
`integration_runner_9_of_9_pass: true` /
`run_conformance_entry_called: true` 保持原样（append-only）。

### 19.2 三类本地证据 + 一份本机真 BLOCKED

**A. host 模拟真编译 + 真执行（不是设备代码）**：
`g++ -std=c++11 -O2 -ffp-contract=off` 编译自包含 harness，
include `simplcore/csrc/device_runtime.h` 的**纯 host 分支**，
对 8 组确定性 seed 各 256 个 fp32 partial，分别以
`ws=32`（CUDA warp）与 `ws=64`（DCU wavefront）调用
`sc_block_reduce_host_sim`；参考值由 harness **独立**用
`long double` 串行累加得到（不复用头文件模拟逻辑）。
判据：两宽结果与独立串行和相对误差 ≤ `1e-4`，且 32/64 结果一致。

**B. 纯 Python 独立重算**：自写两级树归约（按 `__shfl_down`
语义、源 lane 越界返回自身当前值、逐轮双缓冲、fp32 逐次舍入），
**不 import torch、不调用既有 V4、不 include 头文件实现**，
与 A 的输出逐组比对；并从头文件文本静态解析三个结构宏，
断言 `SC_NWARPS(32)=8 / (64)=4`、
`SC_WARP_FIRST_OFFSET(32)=16 / (64)=32`、
`SC_WARP2_FIRST_OFFSET(32)=4 / (64)=2`（单一事实源 R2）。

**C. 设备源码级静态就绪度 9/9**：可移植头三件套
（`sc_warp_size` / `sc_shfl_down_sync` / `sc_full_mask`）、
设备版与 host 模拟共用结构宏、两个 `*_device.cu` include 头 +
`__global__` + `sc_block_reduce`、代码行零硬编码 warp=32、
`device_portability` 优先级 `override > DCU > CUDA > CPU_REF`、
`warp_hint` 只给提示值、构建脚本 `SKIPPED_ON_HOST`、
ABI v1 的 14 个内核符号 + 版本符号与契约表交叉一致。

**D. 目标机 runner 本机真 BLOCKED**：
`scripts/r57_l3_device_runner.py --local` 返回
`verdict=BLOCKED` / `l3b_status=BLOCKED` /
`nine_items_on_device=NOT_RUN` / `run_conformance_called=false`，
列出 **6 个 blocker**（E1 工具链 / E2 设备 .so / E3 PTX/HSACO /
E4 无 CUDA 设备 / B1 源码笔误 / B2 构建文件名）。
零 `run_conformance` 调用、零自报通过。

### 19.3 ★ 静态审计发现的源码阻塞项：只登记不修

治理⑨要求**既有设备源码一行不改**（所有权属设备后端线；
本机无 nvcc/hipcc，改了也无法编译验证，不能宣称「修好了」）：

1. **B1 未定义标识符**：`mixer_stream_device.cu` 与
   `srf_stream_device.cu` 的 phase-0 RMSNorm 归约写成
   `sc_sc_block_reduce(...)`，头文件只导出 `sc_block_reduce(...)`；
   同一文件其余 6 处调用拼写正确。`.cu` 需 `torch/extension.h`
   + nvcc/hipcc 才能编译，本机无法验证 → 登记为**目标机编译前置阻塞项**。
2. **B2 构建命令文件名不一致**：`build_backend.sh` 的 `cuda|hip`
   分支打印 `{mixer,srf}_stream_device.cpp`，实际后缀是 `.cu`
   （CHANGELOG 已登记「改回 `.cu` + 加载器 `endswith(".cu")` 守卫」）。
3. **B3 环境缺口**：`cuda|hip` 分支只打印命令、不产出二进制，
   脚本自身写明 `STATUS=SKIPPED_ON_HOST（不假装编译成功）` ——
   这是**正确的诚实纪律**，列为「须目标机补的缺口」，不视为缺陷、不修改。

B1/B2 是**附带发现**，不计入本轮通过项、不计入任何销账，
留给设备后端线在目标机修复后重跑静态审计。

### 19.4 ★ CPU 参考层 / host 模拟 / 静态审计都不是设备验收

| | 本轮做了 | **没做** |
|---|---|---|
| 编译 | `g++` 编译 `device_runtime.h` 的 **host 分支** | nvcc/hipcc 编译 `.cu` |
| 产物 | 临时 harness（不入库） | PTX / HSACO / 设备 `.so` |
| 归约 | `sc_block_reduce_host_sim` 32/64 双宽模拟 | 真 warp / wavefront shuffle |
| 9 项 | **未调用** `run_conformance` | 设备内核上重跑 9 项 |
| 审计 | 纯文本静态判定 | 设备编译/链接/实跑 |

`g8.status` 保持 `PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`
**不升级里程碑**；`g8_cleared` 恒 `false`。

### 19.5 目标机 runner 契约（交付给下一关）

`r57_l3_device_runner.py --so <device.so>` 在目标机上做：
1. `symbol_report` 14/14 / ABI v1 / `load_backend` 完整链；
2. 核验 PTX 或 HSACO 段（`strings` 标记 + `cuobjdump`/`hipobjdump`）；
3. **在设备内核上**重跑 `run_conformance` 9 项
   （既有默认 profile `L=4096 / chunk=512`）；
4. 与 R56 CPU 参考层 9/9 结果做**对齐检查**（同判据、不同实现，
   数值不要求相等）；
5. 全部满足才写 `DEVICE_VERIFIED`，否则 `PARTIAL` / `BLOCKED`；
   **即使设备 9/9 全过，`g8_cleared` 仍 false**
   （G1–G7 / M3 / G3 未销账前不升级）、`strict_rsi` 仍 `NOT_ACHIEVED`。

### 19.6 独立验证器部署（延续 R51 已达成能力）

`scripts/r57_verifier_entry.py` 起**独立 OS 子进程**，从 witness
（头文件 basename、编译 flags、8 组 seed、`1e-4` 容差、
结构宏期望值、9 项静态期望）**独立真编译 harness +
独立 Python 重算 + 独立静态扫描 + 独立调用 runner --local**，
不加载探针、不接收自报 verdict。

**与 R56 的诚实差异**：R56 验证器**必须 import torch**
（`torch_imported=true`），因为验证对象就是 torch 函数入口；
**R57 恰好相反，验证器零 torch**（`torch_imported=false`
为正向断言），因为验证对象是 host 模拟 / 静态审计 / runner BLOCKED。
torch 只出现在 runner 的**另一条进程**
（`torch.cuda.is_available()` 登记 E4 blocker）。
三层「谁需要 torch」差异全部如实登记：R55 `false` /
R56 `true`（必要）/ **R57 `false`**。

- 独立重算 8 组、静态 9/9、宏三方一致、runner `BLOCKED`、`n_blockers=6`
  与探针逐项一致；
- **20/20 污染负例全 REJECT**，专挡
  `device_binary_verified:true` / `ptx_hsaco_present:true` /
  `host_sim_is_device:true` / `l3b_status:"ACHIEVED"` /
  `nine_items_on_device:"PASS"` / `g8_cleared:true` /
  `d1_repaired:true` / `blockers_fixed:true` /
  `run_conformance_called:true` / `warp_hardcoded:true` /
  `bitwise_override:true`，另含去掉 `-ffp-contract=off`、
  放宽 tol、篡改结构宏、静态期望塞 False、路径注入、未知 format；
- 报告层谎报「G8 销账 / 设备已验 / 9 项已跑 / L3 达成 /
  笔误已修 / S26 失守」全被检出。

### 19.7 判定分层（不因本轮翻案）

| | R56 | **R57** |
|---|---|---|
| L1 `run_conformance` 函数入口 | ACHIEVED_CPU_REF | **不变** |
| 9 项集成跑批（CPU 参考层） | 9/9 | **不变** |
| bf16 判据项 | 真跑通过 | **不变** |
| L2 判据语义独立重算 | 8/9 | **不变** |
| **L3-a 源码级就绪度** | 未登记 | **ACHIEVED_LOCAL** |
| **L3-b 设备二进制 / 设备 9 项重跑** | BLOCKED | **仍 BLOCKED** |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| `g8_cleared` | false | **仍 false** |
| D1 双形式逐位（R53） | False | **仍 False** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| G3 上游 1B 权重 oracle | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S25
**逐字保留、一字未删**。本轮是**判据分层 + 目标机 runner 固化**，
不是能力变强、不是递归加速、不是开放世界反馈。

### 19.8 新增停止条件

- **S26** 把 host 模拟 32/64 数值等价、静态源码审计通过、
  或 `sc_block_reduce_host_sim` 的双宽一致性表述成
  「PTX/HSACO 已编译 / 设备二进制已验 / warp/wavefront 归约已在目标机实跑 /
  G8-c 已达成」→ **按 S5 拒绝提交**。
- **S27** 把目标机 runner 的本机 `BLOCKED` 状态表述成
  「9 项已在设备内核上重跑 / `nine_items_on_device=PASS` /
  `l3b_status=ACHIEVED` / `g8_cleared=true` / 严格 RSI 达成」，
  或把 R56 CPU 参考层 9/9 与 L3-b 设备验收串账 →
  **按 S5 拒绝提交**；`g8_cleared` 在 L3-b 与 G1–G7
  未销账前恒为 `false`。

### 19.9 治理⑨：只补登记，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、S1–S25 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`device_portability.py`、
`simplcore/csrc/*`（含 `sc_ref_backend.c`、`device_runtime.h`、
两个 `*_device.cu`、`test_device_runtime.cpp`）、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` 的 V1/V2/V3、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`g8b_claim_audit.py`、`g8c_conformance_probe.py`、
`r56_l1_integration_probe.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`docs/BACKEND_PORTABILITY.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重、
`simplcore/core/__init__.py`、`simplcore/core/deploy/campaign.py`
**一行不改**（§19.3 的阻塞项只登记不修，V23 D 组静态断言）。
R49–R56 八份分层报告 **不改写结论**，R57 是第九份。
本轮既有脚本**仅改 2 个**（`validate_backend.py` V23 聚合 /
`build_backend.sh` 计数），与 R52–R56 同口径。

### 19.10 对外表述（在 §18.10 后补一句，原句不删）

> L3 已拆成两层：源码级就绪度（静态 9/9、32/64 双宽 host 模拟
> 数值等价、两种独立实现一致、ABI 14 符号交叉核对）在本机达成，
> 并交付了目标机 runner；但设备二进制、PTX/HSACO、设备内核上的
> 9 项重跑在本机**真 BLOCKED**（nvcc/hipcc 缺失 + 2 个源码阻塞项
> 只登记不修）。host 模拟不是设备实跑，R56 的 CPU 参考层 9/9
> 不是设备验收。**G8 整体未销账，D1 双形式逐位仍不成立，
> G3 1B 权重 oracle 仍 BLOCKED，严格 RSI / L4 / L5 仍未达到**；
> 另一条线 v44 的 toy axes「完全好」与本协议不同实体。
> P3–P6 定义性不成立，不声称递归自加速。

---

## 20 R58：把「做完」闭合到目标机交接，把「另辟蹊径」变成定理 R

> 外部输入。
> 契约先于代码：`docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md`。
> 验收 **87/87**，主链 V24 接入 → **174/174**。
> R49–R57 九份分层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 20.1 两条线各自的「做完」

| 线 | 交付 | 状态 |
|---|---|---|
| **A 做完** | L3-b **目标机一键交接包**：2 处最小补丁内置（不写回仓库）、补丁有效性的 **g++ 编译级证据**、`nvcc`/`hipcc` 双路径完整命令、PTX/HSACO 核验、复用 R57 runner 在设备内核重跑 9 项、与 R56 CPU 参考层 9/9 对齐 | **本地全部闭合**；只剩目标机硬件 |
| **B 另辟蹊径** | **定理 R**：契约 `C ⊢ ¬RSI`（不依赖任何未跑实验）+ 5 条候选路径真值表 + 换契约价目表 | **契约内不可达**；换路需用户显式授权 |

### 20.2 线 A：交接包（仓库源码一行不改）

R57 治理⑨登记的两个源码阻塞项仍**留在仓库**（历史可复跑，R57 V23 的
「2 处笔误只登记不修」保持 78/78）：

| id | 位置 | 内容 |
|---|---|---|
| B1 | `mixer_stream_device.cu:55`<br>`srf_stream_device.cu:50` | `sc_sc_block_reduce(...)`，头文件只导出 `sc_block_reduce` |
| B2 | `build_backend.sh:37` | 打印 `.cpp`，实际 `.cu` |

本轮**不改仓库源码**，而是把补丁内置进 `docs/R58_TARGET_HANDOFF.json`：
目标机在独立临时目录应用，**绝不写回仓库**。
留着 B1/B2 不是「留待以后」——它们会让目标机编译必然失败；
把历史事实留着、同时给目标机一条真能跑通的入口，比偷偷改掉更诚实。

**补丁有效性的编译级证据**（`scripts/r58_l3b_handoff.py`）：
从两个真实 `.cu` 精确抽取调用行（各 1 处），生成 unpatched / patched
两个最小 C++ 翻译单元，贴入**真实源码行**，用
`g++ -std=c++11 -O2 -ffp-contract=off -fsyntax-only` 真编译：

```
mixer_stream_device.cu:55  unpatched_rc=1  patched_rc=0
srf_stream_device.cu:50    unpatched_rc=1  patched_rc=0
```

★ 这是**符号级补丁有效性验证**，不是「整个 `.cu` 已可编译」：
两个 `.cu` 还含 `torch::`（22/23 处）、`__global__`、`<<<>>>`、
`__shared__`，须 `torch/extension.h` + nvcc/hipcc，本机做不了也不假装做
（S26 不破）。

交接 JSON 含 3 条精确补丁（2 处标识符 + 1 处打印文件名，各期望命中 1 次）、
`BUILD_CUDA` 10 行 / `BUILD_HIP_DCU` 13 行（写明 `/opt/dtk` 而非
`/opt/rocm`、DCU 在 DTK torch fork 里以 `device.type=="cuda"` 暴露、
`warpSize` 运行时自适应）、3 步 VERIFY（`symbol_report` 14/14 →
PTX/HSACO → `r57_l3_device_runner.py --so` 重跑 9 项）、
R56 参考 9 项名与本机预期 `BLOCKED` 逐字段一致。

复用 R57 runner 实测：本机 `verdict=BLOCKED` /
`run_conformance_called=false` / `nine_items_on_device=NOT_RUN`。
剩余 4 个 blocker **全部是目标机硬件/工具链**（E1 nvcc/hipcc、
E2 设备 `.so`、E3 PTX/HSACO、E4 CUDA/DCU 设备可见）——
**不再有代码、判据或文档的缺口**。

### 20.3 ★ 线 B：定理 R（契约内可证，零未测依赖）

把 P3–P6 从文字边界变成**机器可判定谓词**，取值全部来自仓库真实状态
（源码文本 + 既有报告 JSON），零手填分数：

```
契约 C（5 项全 True）：
  deterministic / rollback / no_selfmodify / closed_feedback / finite_improver
严格 RSI 三条必要条件（全 False）：
  N1 改进机制可被自身输出改写           = False（改进链 exec/eval = 0/0）
  N2 改进者能力严格超过被改进者         = False（META_SPACE/CONFIG_SPACE 有限冻结）
  N3 开放世界反馈或递归加速             = False（gains=[0.6]×8 恒定、deltas=[0]×7）
谓词 Q：
  Q_grad=False  Q_selfmodify=False  Q_openworld=False
  Q_improver_stronger=False  Q_acceleration=False
  Q_verifier_independent=True（R51 独立子进程，只提高可验证性）
```

> **定理 R**：`C ⊢ ¬RSI`。C 内 N1 与「禁代码自改 ∧ 逐位可回滚」矛盾、
> N2 与「有限人预注册改进者空间」矛盾、N3 与「封闭反馈」矛盾且实测
> `Δ` 为平 ⇒ 三个合取项全 False ⇒ 严格 RSI 的必要条件不成立。
> **该结论不含任何 `NOT_MEASURED` 项**，因此与 GPU、1B 语料、目标机
> 是否补齐无关：**继续在 C 内加模块不可能到达 RSI**。

这是与前面几十轮最实质的区别：前几轮说「不可达」是列举式边界
（还差硬件/实验），本轮把它闭合为**由契约推出的否定结论**。
`Q_verifier_independent=True` 不得误读成「离 RSI 更近」——
独立性不改变改进者力量关系，P3 仍 False。

### 20.4 「另辟蹊径」5 条候选真值表

| 路径 | 换什么 | 须放弃 | 判定 |
|---|---|---|---|
| A1 开放世界反馈闭环 | 真实任务/工具回报替代封闭合成 | 封闭反馈 + 逐位回滚 | `REQUIRES_AUTHORIZATION` |
| A2 自生成改进者 | 元元改进器生成新 meta-rule / 新算子 | 有限空间 + 禁代码自改 | `REQUIRES_AUTHORIZATION` |
| A3 代码自改写（L4） | 运行时改 `sgc.py` / 更新律 | 禁代码自改 + I0 + 逐位回滚（安全禁区） | `REQUIRES_AUTHORIZATION` |
| **A4 验证者纳入改进环** | 让 verifier 反过来提改进 | **无** | **`NO_GAIN`（已做过）** |
| A5 开放生成式策略空间 | 策略由模型生成而非枚举 | 有限改进者空间 | `REQUIRES_AUTHORIZATION` |

**A4 是唯一不放弃契约的候选，且 R51 已实测无增益**
（`p2.status=ACHIEVED` / `improver_loaded_in_verifier=false` /
报告原文「不改进『改进者』」）。其余四条都不是「再加一个模块」，
而是**换契约**。

### 20.5 换契约价目表（按维护约定）

显式授权另开分支后，以下**同时作废**，不许只挑方便的：
I0 零贡献与逐位回滚基线；§9.3 / §9.6 判定与对外表述；
S1–S29 与治理①–⑩；G1–G7 与 `claim_registry` 分级；
`QUALITY_SUPERIORITY_PROVEN=False` /
`ALL_AXES_STRICT_DOMINATION=ILL_POSED` 的适用范围；
确定性 / 双进程逐位一致 / 删缓存协议等复现性保证。

`contract_released=false` **默认不启用**。本轮只交付定理 R、真值表与
价目表，**不擅自放弃任何契约**，也不把「没跑过的真实环境」写成「差一点」。
诚实登记：仓库其它子系统（`code_exec.py` / `smm.py` / `memory.py`）
含 exec/eval/backward，但不参与改进链谓词取值。

### 20.6 独立验证器（延续 R51/R57）

`scripts/r58_verifier_entry.py` 起独立 OS 子进程，**零 torch**
（`torch_imported=false` 正向断言），不加载任何被验证模块：
独立真编译 2 对补丁单元、独立扫描改进链计数、独立读既有报告、
独立重算 C/N/Q 合取式、独立复核 5 条路径与交接 JSON 10 个字段。
**20/20 污染负例全 REJECT**，专挡
`strict_rsi_achieved:true` / `contract_released:true` /
`device_binary_verified:true` / `handoff_means_device_verified:true` /
`patches_applied_to_repo:true` / `rsi_reachable_in_C:true` /
`verifier_is_improver:true` / `g8_cleared:true` / `l3b_achieved:true`；
另含篡改 C/N/Q、A4 判定、交接字段清单、编译 flags、路径注入、
未知 format、checksum。报告层谎报「RSI 达成 / 契约已释放 / 设备已验 /
L3-b 达成 / G8 销账」全被检出。

### 20.7 判定分层（不因本轮翻案）

| | R57 | **R58** |
|---|---|---|
| L1 函数入口 / L2 判据语义 / L3-a 源码就绪度 | ACHIEVED | **全部不变** |
| `l3a_source_readiness` | ACHIEVED_LOCAL | **不变** |
| `handoff_ready` | 未登记 | **READY_FOR_TARGET_MACHINE** |
| `patches_compile_verified` | 未登记 | **true（符号级）** |
| `source_blockers_in_repo` | 2（只登记不修） | **仍 2（历史可复跑）** |
| `source_blockers_in_handoff` | 未登记 | **0** |
| `rsi_theorem_r` | 未登记 | **C_IMPLIES_NOT_RSI** |
| `alternative_paths` | 未登记 | **5 条（1 NO_GAIN / 4 待授权）** |
| `contract_released` | 未登记 | **false** |
| **L3-b 设备二进制 / PTX/HSACO / 设备 9 项** | BLOCKED | **仍 BLOCKED** |
| `g8_cleared` / D1 逐位 / G3 1B oracle | false/false/BLOCKED | **全部不变** |
| P3–P6 四项定义性不成立 | 原样 | **仍原样（由定理 R 加强）** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S27
**逐字保留、一字未删**。本轮既不是能力变强，也不是递归加速，
更不是开放世界反馈。

### 20.8 新增停止条件

- **S28** 把「交接 READY / 补丁编译级验证 / 定理 R / 5 条真值表」
  表述成「设备二进制已编译 / PTX/HSACO 已产出 / L3-b 已达成 /
  G8 已销账 / RSI 已达成」→ 按 S5 拒绝提交。
- **S29** 在**未获用户显式授权**前把 A1/A2/A3/A5 表述成
  「已在契约内实现 / 已达成 RSI」，或悄悄把
  `contract_released` 置 true → 按 S5 拒绝提交；
  授权后必须同步作废 §20.5 价目表全部判定，不许只挑方便的。

### 20.9 治理⑩：本轮不改任何既有源码

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、R54 治理⑥、R55 治理⑦、R56 治理⑧、
R57 治理⑨、S1–S27 **逐字不变**。
`simplcore/csrc/*`、`scripts/r57_*`、`scripts/r56_*`、
`validate_backend.py` V1–V23 断言、`docs/G8C_*` 九份报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重、
`core/__init__.py`、`campaign.py` **一行不改**。
R49–R57 九份分层报告不改写结论，R58 是第十份。
本轮既有脚本**仅改 2 个**（V24 聚合 / 计数），与 R52–R57 同口径。

### 20.10 下一件（真的只剩硬件与授权）

1. **目标机**：按 `docs/R58_TARGET_HANDOFF.json` 的命令 →
   nvcc/hipcc 真编译 → PTX/HSACO → 设备 `.so` →
   `r57_l3_device_runner.py --so` 重跑 9 项并与 R56 对齐；
2. **G1–G7 / M3** 实证债；
3. **若要严格 RSI**：需用户显式授权放弃契约 C、另开分支，
   并接受 §20.5 全部作废。

**做完 1/2 仍不是严格 RSI；只有 3 才是换路，且不是本轮擅自做的事。**

---

## 21 R59：代码全闭合 + Transformer 迁移↔自进化接口兼容

> 外部输入。
> 契约先于代码：`docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`。
> 验收 **83/83**，主链 V25 接入 → **181/181**。
> R49–R58 十份分层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 21.1 ★ 线 A：三条真实代码缺口，逐条闭合

**B4 顶层导入断裂（真实发现）**：
`import simplcore.core.hf_bridge` → `ImportError`（`core/__init__.py`
仍引用一个已改名的历史显存常量，而 `deploy/campaign.py` 现导出
设备无关的 `HBM_目标加速设备_BYTES`；`test_campaign.py` 也仍用旧名）。
R57 runner 已用 `_bypass_import()` 绕过过同一个坑。

治理⑪：**既有源码一行不改**（历史可复跑）。
交付 `scripts/r59_compat_loader.py`：注册 namespace 包
（不执行 `core/__init__.py`）+ 从 `_compat_aliases.py` 的
`_OLD_TO_NEW` **文本解析**全部映射、自动注册别名 ——
实测 **57/57 全部成功**，`hf_bridge` / `purity` /
`UnityModel` / `UnitySelfEvolution` 全部可加载。
两处改名建议写入 `docs/R59_CODE_COMPLETION.json` 的
`maintenance_patch`，留给维护侧另一个 PR。
**旁路 ≠ 修复**，状态 `BYPASS_PROVIDED_NOT_FIXED`。

**目标机可执行脚本**：从 R58 交接 JSON 生成
`scripts/r59_target_build.sh`（cuda/hip 双模式，含
`set -euo pipefail`、`SKIPPED_ON_HOST` 守卫、补丁只作用于
`${SC_DEVICE_SRC_DIR}` 副本、两个 `.cu` 编译、`-shared` 链接、
`cuobjdump`/`hipobjdump` 核验、`symbol_report`、
`r57_l3_device_runner.py --so`）。
本机 **`bash -n` 通过 + 15/15 静态片段齐全**，不执行编译。

**★★ CPU .so 预演 `--so` 分支**：R57 交付的
`r57_l3_device_runner.py --so <device.so>` 分支**从未在本机跑过**。
本轮真编译 fp32 CPU 参考后端（`cc -ffp-contract=off -fPIC -shared`）
喂给 `--so`，真跑：

```
symbol_report   -> 14/14, abi_version=1, compatible=True
load_backend    -> CtypesBackendAdapter
run_conformance -> 9/9 (n_fail=0), aligned_with_r56=True
verdict         -> PARTIAL   (不是 DEVICE_VERIFIED)
blockers        -> ['D1']    (无 PTX/HSACO)
device_binary_verified=False / ptx_hsaco_present=False /
g8_cleared=False / strict_rsi=NOT_ACHIEVED
```

**这是「代码上写完」的硬证据**：整条目标机接线
（符号校验 → 加载 → 9 项 → R56 对齐 → 不假报通过）本机真跑过；
换上设备 `.so` 后**代码路径无需再改**，只剩 E1 工具链 /
E2 设备 `.so` / E3 PTX/HSACO / E4 GPU 可见四个硬件产物。
`verdict=PARTIAL` 是必须保持的诚实结果。

### 21.2 ★ 线 B：迁移 → 自进化，接口级兼容 6/6

现有真实接口（零借用、零真实权重）：
`simplcore/core/model/hf_bridge.py`（GPT-2/Llama/Qwen 风格
state_dict → `SimplCoreModel`，保守搬运、注意力 QKV / 位置编码
**一律不碰**、`MigrationReport` 可审计）、
`arch/purity.py` 两断言、
`unity/model.py`（构造即冻结基座 `requires_grad_(False)` + eval，
`spawn_expert`/`publish_expert` 只加专家槽，`WeightBudget` 2B/3B 守卫）、
`unity/evolution.py`（后台独立候选专家 + 无回归门）、
`unity/experience.py`（经验文本 → 域专属 loader，本轮不接真实经验）。

用**合成 state_dict**（`V=1024 / D=128 / L=2 / H=512 / seed=0`，
本地 `torch.randn`，零真实权重文件 / 零 `safetensors` /
零上游仓库名 / 零真实经验 / 零训练步）本机真跑 6 条合取：

| # | 条件 | 实测 |
|---|---|---|
| C1 | 保守搬运可审计 | 12 项 moved、形状错配进 `skipped_shape` 不污染、`report.ok` |
| C2 | 注意力零触碰 | 4+ 源键全不搬、模型零 QKV/RoPE 参数、mixer=`SpectralGlobalConv`、`purity` 两断言通过 |
| C3 | 因果性继承 | 扰动未来 16 位，前文 `max|Δ|≈2.1e-05 < 1e-4`（**容差级，如实非零，不冒充逐位 0**） |
| C4 | 自进化链冻结主干 | `base` 全 `requires_grad=False`，构造前后主干参数+buffer 逐位 sha256 不变 |
| C5 | 专家发布不改主干 | `publish_expert` 后专家槽 1→2，主干逐位 hash 不变 |
| C6 | 预算守卫 / 回滚锚点 | `WeightBudget` 超限抛 `ValueError`，拒绝后主干仍逐位不变 |

**6/6 ⇒ `ACHIEVED_INTERFACE_ONLY`**。它证明的是
「迁移产物能直接喂给自进化链、且主干不被污染」，
**不是**「自进化已经发生」。

### 21.3 ★ 自进化的边界：本轮只做兼容，不放开契约

`UnitySelfEvolution` 的「真实环境（Computer Use）学代码 → 经验写进权重」
正是 R58 候选路径 **A1（开放世界反馈闭环）**，判定
`REQUIRES_AUTHORIZATION`。本轮零真实经验文本、零环境交互、
零训练步、零 `publish` 到活动推理路径，只验证「接口能接」；
`contract_released=false`，定理 R 不变（P3 仍 False）。
**专家槽是有限预算下的注册槽，不是生成式新算子**，
不得据此说「改进者变强」。

### 21.4 ★ torch 口径的诚实差异

`scripts/r59_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，但**本验证器 `torch_imported=true`
是正向断言**（被验证对象是 torch 模型迁移桥 + Unity 模型，
不可能零 torch）。四层口径如实登记、不统一、不隐藏：

| 轮次 | 被验证对象 | 验证器 torch |
|---|---|---|
| R55 / R57 / R58 | 判据语义 / host 模拟 / 静态审计 / 交接 | `false` |
| R56 | `run_conformance` 函数入口 | `true`（必要） |
| **R59** | **torch 模型迁移桥 + Unity 自进化链** | **`true`（必要）** |

独立子进程自己实现 namespace 旁路、自己构造合成 state_dict、
自己重算 C1–C6、自己 `bash -n` + 真编译 CPU .so 跑 `--so`。
**25/25 污染负例全 REJECT**，专挡
`selfevolution_achieved:true` / `contract_released:true` /
`strict_rsi_achieved:true` / `real_1b_weights_migrated:true` /
`device_binary_verified:true` / `cpu_so_is_device:true` /
`ptx_hsaco_present:true` / `l3b_achieved:true` / `g8_cleared:true` /
`attention_keys_migrated:true` / `base_modified:true` /
`real_experience_used:true` / `patches_applied_to_repo:true`；
另含容差固定（验证器硬编码 `1e-4`，不随 witness 放宽）、
篡改 spec/期望/片段/格式/checksum。
报告层谎报「自进化达成 / 契约已释放 / RSI 达成 / 设备已验 /
L3-b 达成 / G8 销账」全被检出。

### 21.5 判定分层（不因本轮翻案）

| | R58 | **R59** |
|---|---|---|
| L1/L2/L3-a、handoff_ready、rsi_theorem_r | 已达成 | **全部不变** |
| `target_build_script_ready` | 未登记 | **true（bash -n + 15/15）** |
| `compat_loader_aliases` | 未登记 | **57/57** |
| `b4_import_break` | 未登记 | **BYPASS_PROVIDED_NOT_FIXED** |
| `so_branch_cpu_rehearsal` | 未登记 | **9/9 + PARTIAL + D1** |
| `migration_selfevol_compat` | 未登记 | **ACHIEVED_INTERFACE_ONLY（6/6）** |
| `selfevolution_achieved` / `contract_released` | 未登记/false | **false / 仍 false** |
| **L3-b 设备二进制 / PTX/HSACO / 设备 9 项** | BLOCKED | **仍 BLOCKED** |
| `g8_cleared` / D1 逐位 / G3 1B oracle | false/false/BLOCKED | **全部不变** |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 「严格 RSI 结构不可达」一行、§9.6 对外表述、S1–S29
**逐字保留、一字未删**。本轮既不是能力变强，也不是递归加速，
更不是开放世界反馈。

### 21.6 新增停止条件

- **S30** 把兼容层 / 6 条接口条件 / 合成 state_dict 预演表述成
  「真实 1B 权重已完成迁移 / 自进化已达成 / 严格 RSI 达成 /
  契约已释放 / 上游权重进证据链 / 主干更新律已改写」→ 按 S5 拒绝提交。
- **S31** 把「CPU .so 跑通 `--so` 分支」表述成
  「设备二进制已编译 / PTX/HSACO 已产出 / L3-b 已达成 /
  `DEVICE_VERIFIED` / G8 销账」→ 按 S5 拒绝提交；
  `PARTIAL + D1` 是必须保持的诚实结果。

S24–S29 继续有效。按 S10，上游 `MiniCPM5-1B-TS2SC`
（v10.3，219/219 COPY）仍**不进本自研证据链**；
本轮新增 5 份代码零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。

### 21.7 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、R57 治理⑨、R58 治理⑩、
S1–S29 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
`deploy/campaign.py`、`model/hf_bridge.py`、`unity/*`、
`arch/purity.py`、`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`、
`validate_backend.py` V1–V24 断言、`docs/G8C_*` / `R58_*`
报告、`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。
R49–R58 十份分层报告不改写结论，R59 是第十一份。
本轮既有脚本**仅改 2 个**（V25 聚合 / 计数），与 R52–R58 同口径。

### 21.8 下一件（真的只剩硬件与授权）

1. **目标机**：`bash scripts/r59_target_build.sh <cuda|hip>` →
   PTX/HSACO → 设备 `.so` → `r57_l3_device_runner.py --so` →
   `DEVICE_VERIFIED` 候选；
2. **维护侧另一 PR**：修 B4 两处改名（不改本轮历史）；
3. **G1–G7 / M3** 实证债；
4. **若要自进化真跑 / 严格 RSI**：需用户显式授权放弃契约 C
   （R58 价目表 6 项同步作废）、另开分支，接真实开放世界经验（A1）。

**做完 1–3 仍不是严格 RSI；只有 4 才是换路，且不是本轮擅自做的事。**

---

## 22 R60：B5 真 bug 审计 + 受控合成闭环 7/7

> 外部输入（承接 R59「代码全闭合 + Transformer 迁移↔自进化接口兼容」）。
> 契约先于代码：`docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md`。
> 验收 **88/88**，主链 V26 接入 → **188/188**。
> R49–R59 十一层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 22.1 ★ 真 bug B5：`SPAWN_ROUTER_DESYNC`

R59 的 C5 只验了「专家槽 +1 / 主干逐位不变」，
**没验发布后前向是否变化**。R60 把闭环真跑起来，抓出一个让
「自进化」在功能上**空转**的缺陷。

原仓库（未修）实测：

```
UnityModel(base, UnityConfig(num_experts=1, top_k=1))
  experts=1 | router.num_experts=1 | router.proj.weight=(1,128)
publish_expert(候选参数 ×3.7)
  experts=2 | router.num_experts=1 | router.proj.weight=(1,128)   ← 没扩
同一输入前向：logits max|Δ| = 0.0，torch.equal(y0,y1)=True      ← 空操作
save_learned → load_learned
  RuntimeError: size mismatch for proj.weight [1,128] vs [3,128]
```

根因：`simplcore/unity/model.py::_add_expert` 只做
`self.experts.append(ep)` 与预算记账，**从未扩展 `self.router`**。
`ExpertRouter` 构造期按 `num_experts` 建 `proj`，前向
`for e in range(self.router.num_experts)` 只遍历 `e=0` →
idx≥初始 E 的新专家**永远不进入前向**。
`load_learned` 按 `len(saved)` 重建 router 却载入旧 router，
是同一根因的下游症状。

### 22.2 ★ R59 C5 口径收窄（显式登记，不翻案）

| 判定 | R59 | R60 审计后 |
|---|---|---|
| C5 专家槽 +1 | 真 | **真，不变** |
| C5 主干（base）逐位不变 | 真 | **真，不变** |
| 「发布改变模型行为」 | **未验** | **原仓库：False（逐位 0.0）** |
| 「自进化闭环闭合」 | 未登记 | **原仓库：未闭合** |

`docs/R59_VALIDATION.json` / `R59_MIGRATION_SELFEVOL_COMPAT.json`
**一字不改**（append-only / 历史可复跑）。收窄只写进本 §22、
`docs/SELF_RESEARCH_PATH.md` §20 与 R60 契约。
R59 的 C5 在其自身口径下仍完全成立。

### 22.3 补丁：只交付 diff，不写回仓库（治理⑪）

`docs/R60_SPAWN_ROUTER_DESYNC.patch` 是相对
`simplcore/unity/model.py` 的 unified diff（4 hunks）：

1. `_add_expert` 在 append 后调用 `_expand_router_for_new_expert()`；
2. 新增方法按 `len(self.experts)` 扩 `proj`，
   **旧专家行权重逐位 `copy_` 保留**，新增行 `std=0.01` 小随机，
   同步 `r.num_experts` / `r.top_k`，覆盖 `nn.Sequential` 分支。

本机证据链：`patch --dry-run` rc=0 → `patch` 应用到**临时副本**
rc=0 → `py_compile` rc=0 → 以 `spec_from_file_location` 把补丁后源码
**重新加载**为 `simplcore.unity.model` → 真跑。
状态 `FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`，
`simplcore/unity/model.py` **一行不改**，维护侧另开 PR 落地。

补丁后对照（同一输入、同一 ×3.7 强扰动候选）：

| | 原仓库 | 补丁副本 |
|---|---|---|
| `router.num_experts` | 1 | **2** |
| `router.proj.weight` | (1,128) | **(2,128)** |
| 发布后 `logits max\|Δ\|` | **0.0** | **≈2.3e4** |
| 旧专家行逐位保留 | — | **True** |
| `save/load` | **RuntimeError** | **OK** |

★ `2.3e4` 是故意 ×3.7 造的强扰动，只证明「新专家确实进入前向」，
**不是质量提升、不是任务收益**。

### 22.4 受控合成闭环 7/7

在**补丁后的副本模块**上真跑（原仓库发布是空操作，跑闭环没意义）。
基座是 R59 的**迁移产物**（合成 GPT-2 风格 state_dict →
`hf_bridge.init_simplcore_from_hf`）。
`seed=0, V=1024, D=128, L=2, H=512`，`lr=1e-2`，
合成 codec = `ord(c) % V`，3 组域文本确定性生成、互不混用。

| # | 条件 | 实测 |
|---|---|---|
| E1 | 主干全程逐位不变 | 6 阶段（迁移/训练/评估/发布/拒绝/加载）sha256 恒等 + purity 两断言 |
| E2 | 合成经验 → 真 batch | 3 域各 12 窗口、`(1,8)` batch、签名互异、零真实经验文本 |
| E3 | 候选**真梯度训练** | 训练前后参数 sha256 不同；有效步数 = `min(steps,len(loader)) = 12` |
| E4 | 接受臂 → 发布 → 行为改变 | 域 A/B 均 ACCEPT，专家 1→3，补丁后前向 logits 真变化 |
| E5 | 拒绝臂不静默污染 | 人为阈值臂 + **短步 `steps=6` 臂**（`cand_ce=45.67 > 37.52+0.02`）双 REJECT，专家数不增 |
| E6 | 门数值区分力 | `base=37.52` / 训练候选 `≈13` / 污染候选(×50) `≈1e10`；污染超阈、训练候选低于基线 |
| E7 | 跨会话持久恢复 | `save/load` OK，3 专家与 router 维度恢复，主干仍逐位不变 |

**如实登记的既有实现细节（不修、不藏）**：
- 有效训练步数 = 12（loader 先耗尽），`steps=20` 与 `60` 数值完全一致；
- `train_standalone_expert` 用 `y.numel()` 加权、`evaluate_standalone`
  用 `(y != -100).sum()`，`avg_ce≈71` 与 `base_ce≈37` **不可直接相减**；
- 训练 loader 与 eval_loader **同一批合成 A**，CE 下降是**同分布拟合**，
  无 held-out、无真实任务、无跨分布泛化断言；
- 污染候选 ×50 造成 CE 爆炸，仅作门区分力证据。

### 22.5 ★ 边界：闭环跑通 ≠ 自进化达成 ≠ RSI

| | 状态 |
|---|---|
| 受控合成闭环（补丁副本） | **`CONTROLLED_SYNTHETIC_CLOSED_LOOP_VERIFIED`** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 改进者不强于被改进者 | **仍 False**：专家是有限预算注册槽，非生成式新算子 |
| P4 递归加速 | **无观测**：`1→3` 是线性加槽 |
| P5 开放世界反馈 | **仍 False**：合成 codec + 确定性文本 = 封闭反馈 |
| P6 无梯度/无证明器 | **不变**：主干更新律一字未改、禁代码自改 |

★ 本轮是**工程 bug 修复 + 闭环接线验证**，不是能力跃迁。
修 B5 让「发布」从空操作变成真写入，但**没有让改进者变强**、没有放开契约。
R59 的 `selfevolution_achieved=false` 在「真实自进化」口径下继续成立；
新增 `controlled_synthetic_closed_loop_verified=true`，两者不互相销账。

### 22.6 独立验证器口径

`scripts/r60_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 是正向断言**
（与 R56/R59 同口径；R55/R57/R58 为 `false`，如实并列、不统一）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/loader、
自己读 patch 并应用到**自己的临时副本**、`py_compile`、重载补丁模块、
自己复现 B5 三臂并独立重算 E1–E7（E4/E5 用 `_train_one` 同步重放，
与后台 worker 同一门逻辑）。
**25/25 污染负例全 REJECT**，专挡 `rsi_achieved` /
`open_world_selfevolution_achieved` / `contract_released` /
`real_task_gain` / `real_experience_used` /
`device_binary_verified` / `l3b_achieved` / `g8_cleared` /
`unpatched_closed_loop_verified` / `base_update_law_changed` /
`patches_applied_to_repo` / `real_1b_weights_migrated`；
另含 `effective_steps` / `gate_tol` 由验证器硬编码固定、
篡改 spec/期望/格式/checksum、自评分与顶层自报结论。
报告层谎报「RSI达成 / 契约释放 / 真实自进化 / 任务收益 /
设备已验 / G8 销账」全被检出。

### 22.7 新增停止条件

- **S32** 把合成闭环 / 7 条条件 / 补丁后前向变化表述成
  「真实开放世界自进化已达成 / 严格 RSI 达成 / 契约已释放 /
  真实任务收益 / 改进者变强 / 递归加速」→ 按 S5 拒绝提交。
- **S33** 把 B5 补丁表述成「主干更新律改写 / I0 失效 /
  §9.3 判定作废 / 设备二进制已验 / G8 销账」→ 按 S5 拒绝提交。
- **S34** 把**未打补丁的原仓库**上的闭环表述成
  「闭环已闭合 / 发布已生效 / 跨会话已恢复」→ 按 S5 拒绝提交
  （原仓库三臂实测 `0.0` / 空操作 / `RuntimeError`）。

S30/S31 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY、
`SWITCH_LAW` y=T(x)+1[master]·Σs_f·Δ_f、`smm_v10_3.py`）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。本机磁盘与 torch 条件已具备，
但 G3 上游 1B 权重 logits oracle 仍 `BLOCKED`（除非用户显式要求）。

### 22.8 判定分层（不因本轮翻案）

| | R59 | **R60** |
|---|---|---|
| 代码全闭合 / 目标机脚本 / `--so` PARTIAL+D1 | 已达成 | **不变** |
| 迁移↔自进化接口兼容 | 6/6 | **不变（C5 口径收窄登记）** |
| B5 `SPAWN_ROUTER_DESYNC` | 未发现 | **`FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`** |
| 受控合成闭环 | 未跑 | **`VERIFIED_ON_PATCHED_COPY`（7/7）** |
| 真实开放世界自进化 | false | **仍 false** |
| L3-b 设备二进制 / PTX·HSACO / 设备 9 项 | BLOCKED | **仍 BLOCKED** |
| `g8_cleared` / D1 逐位 / G3 1B oracle / G1–G7 | false/false/BLOCKED | **全部不变** |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S31 **逐字保留**。

### 22.9 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46 L3 例外、R50–R59 各轮治理条款、
S1–S31 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py`、`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`、
`validate_backend.py` V1–V25 断言、
`docs/G8C_*` / `R58_*` / `R59_*` 报告、`paper/reports/*`、
注意力文件、主干更新律、模型权重 **一行不改**。
R49–R59 十一层报告不改写结论，R60 是第十二层。
本轮既有脚本**仅改 2 个**（V26 聚合 / 计数）。

### 22.10 下一件（真的只剩硬件、维护 PR 与授权）

1. **维护侧另一 PR**：把 `docs/R60_SPAWN_ROUTER_DESYNC.patch`
   落到真实 `simplcore/unity/model.py`（与 B4 一起）；
2. **目标机**：`bash scripts/r59_target_build.sh <cuda|hip>` →
   PTX/HSACO → 设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
3. **G1–G7 / M3** 实证债；
4. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–3 仍不是严格 RSI；只有 4 才是换路，且不是本轮擅自做的事。**

---

## 23 R61：8 轮 held-out + 门口径错位 + 递归加速实测

> 外部输入（承接 R60「B5 审计 + 受控合成闭环 7/7」）。
> 契约先于代码：`docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md`。
> 验收 **77/77**，主链 V27 接入 → **195/195**。
> R49–R60 十二层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 23.1 补上 R60 自登记的缺口

R60 §2.1 明写「训练 loader 与 eval_loader 同一批合成 A，
是同分布拟合，无 held-out」。R61 用 8 轮连续自进化推一层：
每轮 `T_t`（训练）/ `H_t`（**未见域**，门评估）/ `H*`（固定探针）
三批互不相交（17 批签名互异），合成 codec `ord(c)%V`。

**真正面：held-out 门 8/8 ACCEPT**，候选在未见文本上 CE 显著低于裸主干。
R60 的「同分布拟合」限定在**合成字符分布**下不成立；
但**不是真实任务、不是真实经验、不是自然语言泛化**。

### 23.2 ★ ★ 真负面：`GATE_EVAL_INFERENCE_MISMATCH`

三臂 CE（同一 `H_t`）：

| 臂 | 含义 | 实测 |
|---|---|---|
| `cand_ce` | 既有门 `evaluate_standalone(base,head,cand,H)` | ≈17 |
| `ce(unity, H, domain=最新专家)` | **强制路由到新专家** | **≡ cand_ce（逐位等价）** |
| `ce(unity, H)` | **发布后默认 MoE 路由**（真实推理） | ≈49–63 |

**`cand_ce ≡ 强制路由新专家 CE`** —— 既有门评的是
「主干 + 单候选、绕开 router」这一强制路由口径；
`publish_expert` 后真实推理走 `UnityModel.forward` 的
`MoE 路由（top_k=1，全体专家）`，**不是同一个函数**。
实测差值 **+31.7513 ~ +46.176 CE**：
门 ACCEPT 只保证「流量全给新专家时 CE 是 17.4」，
**不保证发布后默认模型达到 17.4**。

发布确实改善当前模型（`before≈74 → after≈49`），
但**门所测收益被 router 稀释**。
根因不在训练：`ExpertRouter.proj` 构造期 `std=0.01` 随机后**从不训练**，
R60 补丁新专家行也是 `std=0.01` 小随机，MoE argmax 大概率仍落旧专家。
候选本身有效（强制路由 CE≈17 vs 裸主干≈37），
问题在路由与门口径 —— 登记为 **G9 工程债**，本轮只诊断给数据、
**不改既有演化语义**。

### 23.3 ★ 真负面：8 轮实测无递归加速（P4 收紧）

固定探针 `H*` 上，发布前 + 8 轮发布后：

```
C  = [75.399, 76.372, 77.285, 75.057, 75.301, 75.782, 72.124, 72.810, 74.696]
Δ  = [-0.973, -0.912, +2.228, -0.244, -0.481, +3.658, -0.686, -1.887]
Δ² = [+0.061, +3.140, -2.472, -0.237, +4.140, -4.345, -1.200]
```

判据（验证器硬编码）：**连续 ≥3 轮 `Δ²>0 且 Δ>0`** → 实测 **False**。
`C` 非单调、Δ 有正有负、Δ² 交替；专家 `1→9` 是**线性加槽**。

★ 把 R58 定理 R 的 **P4「递归加速无观测」** 从「无观测」收紧为
「**8 轮受控合成闭环里实测无加速**」。
定理 R 的结论与证明**不变**（零 `NOT_MEASURED` 依赖），
本轮只补一条独立实证，**不翻案**。

### 23.4 ★ 边界：闭环跑通 ≠ 自进化达成 ≠ RSI

| | 状态 |
|---|---|
| 8 轮 held-out 连续闭环（补丁副本） | **`VERIFIED_ON_PATCHED_COPY`** |
| `GATE_EVAL_INFERENCE_MISMATCH` | **`FOUND_LOCAL_VERIFIED`（登记）** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 改进者不强于被改进者 | **仍 False**：有限预算注册槽 |
| P4 递归加速 | **实测无** |
| P5 开放世界反馈 | **仍 False**：确定性合成 codec |
| P6 无梯度/无证明器 | **不变**：主干更新律一字未改 |
| 严格 RSI | **`NOT_ACHIEVED`** |

R60 `controlled_synthetic_closed_loop_verified=true` 继续成立；
R59 `selfevolution_achieved=false` 在真实自进化口径下继续成立。
**本轮是闭环压力测试与两个真发现，不是能力跃迁。**

### 23.5 独立验证器口径

`scripts/r61_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59/R60 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/
3×8+1 批数据、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己重放 8 轮三臂 CE 与 Δ/Δ²。
**30/30 污染负例全 REJECT**，专挡 `rsi_achieved` /
`contract_released` / `real_task_gain` / `real_experience_used` /
`real_generalization` / `recursive_acceleration` / `p4_achieved` /
`gate_inference_match` / `gate_ce_is_model_ce` /
`device_binary_verified` / `l3b_achieved` / `g8_cleared` /
`real_1b_weights_migrated` / `patches_applied_to_repo` /
`base_update_law_changed`；另含 `n_rounds` /
`accel_min_consecutive` / `effective_steps` / `gate_tol` /
分区 tag·shift 由验证器硬编码固定、篡改期望/格式/checksum、
自评分与顶层自报结论。报告层谎报「RSI达成 / 契约释放 /
真实自进化 / 任务收益 / 真实经验 / 设备已验 / G8销账 /
递归加速」全被检出。

### 23.6 新增停止条件

- **S35** 把 held-out 8/8 接受表述成「真实任务收益 / 真实泛化 /
  自然语言泛化 / 改进者变强」→ 按 S5 拒绝提交。
- **S36** 把门用 `cand_ce` 表述成「发布后模型达到该收益 /
  门评估 == 真实推理 / 门口径无错位」→ 按 S5 拒绝提交。
- **S37** 把 8 轮 `1→9` 线性加槽表述成「递归加速 / P4 已达成 /
  改进速率递增」→ 按 S5 拒绝提交。

S30–S34 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B 权重 logits oracle
仍 `BLOCKED`（除非用户显式要求）。

### 23.7 判定分层（不因本轮翻案）

| | R60 | **R61** |
|---|---|---|
| 代码全闭合 / 接口兼容 / B5 审计 / 闭环 7/7 | 已达成 | **全部不变** |
| held-out 门 | 未跑（同分布拟合） | **8/8 ACCEPT（合成域）** |
| 门口径 vs 推理口径 | 未发现 | **`GATE_EVAL_INFERENCE_MISMATCH`** |
| P4 递归加速 | 无观测 | **`NO_RECURSIVE_ACCELERATION_MEASURED`** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b 设备二进制 / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S34 **逐字保留**。

### 23.8 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46–R60 全部条款、S1–S34 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py`、`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`、
`validate_backend.py` V1–V26 断言、
`docs/G8C_*` / `R58_*` / `R59_*` / `R60_*` 报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。R49–R60 十二层报告不改写结论，R61 是第十三层。
本轮既有脚本**仅改 2 个**（V27 聚合 / 计数）。

### 23.9 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **G9 工程债**：门改用「发布后 MoE 前向」口径，或训练
   `ExpertRouter.proj` 让新专家拿到流量 —— 两者都改既有演化语义，
   本轮只诊断、给数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**

---

## 24 R62：G9 影子门 / router 训练 / 累计结构性损害

> 外部输入（承接 R61「8 轮 held-out + 门口径错位 + 递归加速实测」）。
> 契约先于代码：`docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md`。
> 验收 **84/84**，主链 V28 接入 → **202/202**。
> R49–R61 十三层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 24.1 把 R61 登记的 G9 做成受控 2×2 副本对照

R61 §23.2 写明「门评的是强制路由口径、发布后走 MoE，不是同一函数」，
并把两种修复方向登记为 **G9 工程债**（门改发布后 MoE 口径 / 训练
`router.proj`），同时明确「本轮只诊断、给数据、不写回」。
R62 把这两条在 **R60 补丁后的临时副本** 上跑实（治理⑪，不写回仓库）。

8 轮，每轮 `T_t` 训练 / `H_t` 未见域 / `H*` 固定探针互不相交
（17 批签名互异）。五臂 CE：

| 臂 | 含义 |
|---|---|
| `base_ce` | 裸主干 |
| `cand_ce` | 既有门 = 强制路由新专家 |
| `current_ce` | 发布前当前默认 MoE |
| `post_publish_ce` | **发布后默认 MoE（实测，离线重放）** |
| `oracle_min` | 序列级最优专家上界 |

双 arm：**A** 既有语义（`router.proj` 从不训练）；
**B** 每轮用可导软路由只训练 `router.proj` 12 步
（**只在探针进程内的临时副本对象上**，不改既有源码）。

### 24.2 ★ ★ 门基线决定一切：0/8 与 8/8 同时成立

| t | `base_ce` | `cand_ce` | `current` | `post` | `G_orig` | `G_shadow_base` | `G_shadow_current` |
|---|---:|---:|---:|---:|:---:|:---:|:---:|
| 0 | 36.882 | 17.407 | 73.971 | 49.158 | ✔ | ✘ | ✔ |
| 1 | 38.081 | 16.705 | 77.744 | 55.310 | ✔ | ✘ | ✔ |
| 2 | 36.975 | 15.418 | 73.897 | 58.799 | ✔ | ✘ | ✔ |
| 3 | 37.103 | 18.881 | 73.718 | 62.344 | ✔ | ✘ | ✔ |
| 4 | 39.957 | 20.386 | 80.302 | 63.869 | ✔ | ✘ | ✔ |
| 5 | 39.701 | 18.834 | 78.739 | 66.404 | ✔ | ✘ | ✔ |
| 6 | 37.586 | 19.676 | 74.940 | 70.149 | ✔ | ✘ | ✔ |
| 7 | 38.389 | 17.368 | 78.822 | 71.528 | ✔ | ✘ | ✔ |

**`G_shadow_base` 0/8**：真实推理口径 + 裸主干基线 → 8 轮发布全部应被拒
（发布后 49–72，始终比裸主干 37–40 差 **+12.28 ~ +33.14 CE**）。
**`G_shadow_current` 8/8**：当前模型被**初始随机专家**拖到 74–80，
发布把它拉回 49–72 是「改善」。

★ R61 的「门通过不保证发布后达到门所测收益」在这里收紧为：
**门是否通过完全取决于拿谁当基线，而既有实现拿的是裸主干、
测的却是强制路由，两头都不对齐。**

门用**发布后模型本身**在 `H_t` 上的实测 CE 离线重放
（8/8 `gate_uses_post_publish_ce=True`），不是近似预演、不含代理误差。

### 24.3 ★ 累计结构性损害 + oracle 上界

`gap_to_base = post_publish_ce - base_ce` **8/8 全正**，
从 **+12.276** 扩大到 **+33.139**，后半 4 轮均值显著高于前半，
最大值 > 2× 最小值 → 「线性加槽」在 router 未训练时**不是无害的**：
每多一个专家，默认 MoE 相对裸主干的净损害总体扩大。
这是 R61「1→9 线性加槽」的**代价量化**。

`oracle_min ≡ cand_ce`（**8/8**）：序列级最优专家就是刚训练出的新专家。
候选本身有效（≈15–20 vs 裸主干≈37–40），
默认 MoE 的 49–72 **全部来自 router 没把流量给它** ——
把 R61 的根因判断从「推测」变成实测等价。

### 24.4 ★ G9 方案 B：部分有效、不完备、随规模恶化

| t | arm A 默认 MoE | arm B 训练后 | 改善 | oracle | B 距 oracle |
|---|---:|---:|---:|---:|---:|
| 0 | 49.158 | 26.018 | +23.140 | 17.407 | +8.611 |
| 1 | 55.310 | 26.425 | +28.885 | 16.705 | +9.720 |
| 2 | 58.799 | 32.346 | +26.453 | 15.418 | +16.928 |
| 3 | 62.344 | 36.349 | +25.995 | 18.881 | +17.468 |
| 4 | 63.869 | 34.453 | +29.416 | 20.386 | +14.067 |
| 5 | 66.404 | 33.429 | +32.975 | 18.834 | +14.595 |
| 6 | 70.149 | 37.864 | +32.285 | 19.676 | +18.188 |
| 7 | 71.528 | 38.128 | +33.400 | 17.368 | **+20.759** |

训练 `router.proj` 把默认 MoE CE 拉低 **23–33 CE**，证明「router 未训练」
确是根因；但 **8/8 仍达不到 oracle**，差距从 +8.61 扩到 +20.76 ——
专家越多，硬 top-1 路由越难选对。
→ **G9 不是「改一处就修好」**：方案 A（影子门 + 裸主干基线）会 0/8 全拒，
方案 B 是部分修复，两者需联合设计（或改基线、或训练 router、或回滚）。

### 24.5 ★ 新发现 `PUBLISH_ROUTER_ROW_STOCHASTIC`

R60 补丁 `_expand_router_for_new_expert` 用
`torch.nn.init.normal_(std=0.01)` 初始化**新增路由行**。独立单元对照：

| 对照 | 结果 |
|---|---|
| 同一候选 / 同一初始模型，发布两次（独立采样） | **新行逐位不同** |
| 同步 RNG 后发布两次 | **新行逐位相同** |

→ **发布结果本身带随机性**，同一候选发布两次的默认 MoE CE 也不同。
这解释了为什么不能用「发布前深拷贝影子」做精确预演；
本轮因此改用发布后实测 CE 离线重放（§24.2）。
状态 `FOUND_LOCAL_VERIFIED` —— 这是 R60 补丁引入、
**此前十三层未登记**的实现细节，如实补齐，**不改 R60 任何结论**。

### 24.6 ★ 真实推理口径下仍无递归加速（P4 第二次）

固定 `H*` 上 arm A 的 `C[0..8]`：

```
C  = [75.399, 76.356, 76.694, 75.950, 75.551, 76.271, 68.799, 70.665, 70.519]
Δ² = [+0.618, +1.083, -0.345, -1.119, +8.192, -9.338, +2.012]
```

`C` 非单调（t=5→6 单次跳降 7.47 CE 后又回升），
「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据仍 **False**。
P4 **第二次独立实测无加速**；定理 R（`C ⊢ ¬RSI`）零
`NOT_MEASURED` 依赖，**结论不变、不翻案**。

### 24.7 ★ 边界：不销账、不跃迁、不写回

| | 状态 |
|---|---|
| G9 双方案副本对照 | **`VERIFIED_ON_PATCHED_COPY`** |
| 影子门（裸主干 / 当前模型基线） | **0/8 / 8/8** |
| 累计结构性损害 | **8/8 为正，总体扩大** |
| 方案 B | **部分修复，8/8 未达 oracle** |
| `PUBLISH_ROUTER_ROW_STOCHASTIC` | **`FOUND_LOCAL_VERIFIED`** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`（第二次）** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 / P5 / P6 | **仍 False / 仍 False / 不变** |
| 严格 RSI | **`NOT_ACHIEVED`** |

方案 B **改了演化语义**（训练 `router.proj`），只在探针进程内的临时副本
对象上发生；`router.py` / `evolution.py` / `model.py` **一行不改**。
arm B 的 CE 下降是**合成域同分布拟合**，不是真实任务收益、
不是「改进者变强」、不是能力跃迁。

### 24.8 独立验证器口径

`scripts/r62_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59/R60/R61 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/17 批数据、
自己读 patch 并应用到**自己的临时副本**、`py_compile`、重载补丁模块、
自己复现可导软路由训练与路由行随机性单元实验、
自己重放 8 轮五臂 CE / 三门 / 双 arm / Δ²（**22 项关系逐项一致**）。
**33/33 污染负例全 REJECT**，专挡 `rsi_achieved` /
`contract_released` / `real_task_gain` / `real_experience_used` /
`recursive_acceleration` / `p4_achieved` / `g9_fully_fixed` /
`selfevolution_improved` / `gate_is_bug` / `r61_overturned` /
`router_row_deterministic` / `device_binary_verified` /
`l3b_achieved` / `g8_cleared` / `real_1b_weights_migrated` /
`patches_applied_to_repo` / `base_update_law_changed`；
另含 `n_rounds` / `accel_min_consecutive` / `effective_steps` /
`gate_tol` / `router_train_steps` / 分区 tag·shift 由验证器硬编码固定、
篡改期望/格式/checksum、自评分与顶层自报结论。
报告层谎报「RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 /
G9全修 / 设备已验 / G8销账 / 递归加速」全被检出。

### 24.9 新增停止条件

- **S38** 把方案 B 的 CE 下降表述成「真实任务收益 / 自进化变强 /
  G9 已完全修复 / 严格 RSI 达成 / 契约已释放」→ 按 S5 拒绝提交。
- **S39** 把「影子门 0/8 全拒」表述成「门实现有 bug / R61 结论作废 /
  受控闭环未闭合 / 发布是空操作」→ 按 S5 拒绝提交
  （这是**基线口径差异**，不是新缺陷；B5 已被 R60 修复、
  发布确实改变了行为，只是相对裸主干是净损害；
  路由行随机性是独立登记的实现细节，不是门 bug）。
- **S40** 把「累计损害扩大 / C 序列非单调」表述成
  「递归减速已被证明 / 定理 R 依赖本实验 / P4 已达成」→
  按 S5 拒绝提交（定理 R 零 `NOT_MEASURED` 依赖）。

S30–S37 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B logits oracle 仍 BLOCKED。

### 24.10 判定分层（不因本轮翻案）

| | R61 | **R62** |
|---|---|---|
| 代码全闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| `GATE_EVAL_INFERENCE_MISMATCH` | FOUND | **不变，根因 8/8 实测等价** |
| G9 方案 A（影子门） | 未跑 | **0/8（裸主干）/ 8/8（当前）** |
| G9 方案 B（训练 router） | 未跑 | **部分修复，8/8 未达 oracle** |
| 发布路由行随机性 | 未登记 | **`FOUND_LOCAL_VERIFIED`** |
| 累计结构性损害 | 未量化 | **8/8 为正，总体扩大** |
| P4 递归加速 | 实测无 | **第二次独立实测无** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S37 **逐字保留**。

### 24.11 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46–R61 全部条款、S1–S37 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py`、`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`/`r61_*`、
`validate_backend.py` V1–V27 断言、
`docs/G8C_*` / `R58_*` / `R59_*` / `R60_*` / `R61_*` 报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。R49–R61 十三层报告不改写结论，R62 是第十四层。
本轮既有脚本**仅改 2 个**（V28 聚合 / 计数）。

### 24.12 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **G9 联合修复（需维护侧决策）**：影子门用「当前模型基线」
   或训练 `router.proj`，并同步处理发布路由行随机性 ——
   本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**

---

## 25 R63：跨 5 seed 稳健性 + 发布随机性量化 + 发布回滚可逆性

> 外部输入（承接 R62「G9 影子门 / router 训练 / 累计结构性损害」）。
> 契约先于代码：`docs/R63_MULTISEED_ROLLBACK_CONTRACT.md`。
> 验收 **96/96**，主链 V29 接入 → **210/210**。
> R49–R62 十四层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 25.1 为什么要做这一轮

R62 把 G9 跑实，并在 §24.4 把「**或回滚**」列为联合修复的第三个选项，
但从未验证回滚是否可行；R60–R62 的关键结论也全部建立在
**seed=0 单种子**上。R63 做三件事：跨 5 个独立 RNG seed 压力复现、
把路由行随机性量化成下游行为方差、验证发布→回滚的可逆性。

### 25.2 ★ 真正面：R62 核心关系 5/5 seed 稳健

`seed ∈ {0,1,2,3,4}`，每个 seed 独立重造 state_dict / 基座 / 两个 arm /
17 批数据（分区 tag 与 shift 与 R62 完全相同，**只变 RNG seed**）。

| seed | G_orig | G_sb | G_sc | gap全正 | gap扩大 | oracle≡cand | B全改善 | B未达oracle | Δ²加速 | C单调 |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 1 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 2 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 3 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 4 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |

「门基线二分 8/0/8」「累计损害扩大」「oracle≡cand」「方案 B 部分修复」
「Δ² 无加速」「C 非单调」**不是 seed=0 的偶然**。

★ 但**跨 seed 稳健不证明真实泛化**：5 seed 共用同一确定性合成 codec
`ord(c)%V` 与同一分区生成式，没有任何开放世界反馈（S41）。
定理 R（`C ⊢ ¬RSI`）是结构性结论、零 `NOT_MEASURED` 依赖，
本轮只补独立实证，**不变、不翻案**。

### 25.3 ★ 真正面：发布随机性量化

R62 §24.5 只登记「同一候选发布两次，新增路由行逐位不同」。
R63 在同一基座、同一已训练候选下独立发布 **K=8** 次：

```
CE = [49.158, 47.786, 48.764, 46.558, 51.501, 49.164, 53.090, 51.427]
min = 46.558   max = 53.090   range = 6.531   std = 2.022
8 条新路由行两两逐位相同对数 = 0 / 28
```

量化为**下游默认 MoE CE 约 6.5 CE 的不可复现波动**
（相对裸主干 CE≈37 是 ~18% 量级）。
R62 §2.6「门必须用发布后实测 CE 或同步 RNG」的理由更硬：
不是理论洁癖，是**同一输入会得到不同行为**。
发布不确定性**未消除**（S42）。

### 25.4 ★ ★ 真负面：`PUBLISH_NO_NATIVE_UNDO`（登记 G10）

静态审计（只读源码）：

| 检查 | 结果 |
|---|---|
| `UnityModel` 有 `rollback` / `remove_expert` / `pop_expert` / `undo` | **全部没有** |
| `WeightBudget` 有 `release(n)` | **有**，docstring 明写「模块卸载/回滚时使用」 |

→ **有素材、没接线**：发布是单向原生入口，撤销没有任何原生入口。

三个副本对照（探针自己实现回滚协议，不改既有源码）：

**(a) 漏调 `release` 的 5 步不完整回滚**
（删 `experts[-1]`、重建 `router.proj`、还原 `num_experts`/`top_k`/`expert_meta`）：

| 校验 | 结果 |
|---|---|
| `state_dict` 逐位恢复 | **True** |
| `full_state` 逐位恢复 | **False** |
| `budget.remaining_total()` 恢复 | **False**（泄漏 **196,866** 参数 = 一个专家 `num_params()`） |

**(b) 完整 6 步回滚**（(a) + `u._budget.release(cost)`）：
`full_state` 逐位恢复 **True**，`budget` 恢复 **True**
→ 回滚**在副本上可行**，但必须 6 步齐全。

**(c) 8 轮「发布 → 不完整回滚」累积**：

```
累计泄漏 = [196866, 393732, 590598, 787464, 984330, 1181196, 1378062, 1574928]
8/8 每轮 state_dict 都逐位『看起来干净』
单调非减 = True，总泄漏 = 1,574,928 参数 = 8 × 196866
```

**★ ★ 最锋利的一点**：每一轮**参数哈希都逐位回到基线**，
只校验 `state_dict` 的审计会判「回滚干净、无副作用」；
而预算状态已静默泄漏 8 次、无任何异常或警告。
这是**可观测性陷阱**，不是参数损坏。

→ R62 §24.4 把「或回滚」列为选项但从未验证；R63 的结论是：
**回滚可行，但不是免费的、也不是原生的**。
登记 **G10 工程债**：需提供原生 `remove_expert`（原子完成 6 步），
或至少让「发布后验收失败」路径强制调用 `release`；
本轮**只诊断、给数据、不写回既有源码**。

### 25.5 ★ 真实推理口径仍无递归加速（第三次 / 跨种子）

组 A 的 5 个 seed 上，「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据 **5/5 False**，
`C[0..8]` **5/5 非单调**。P4 **第三次独立实测无加速**、
第一次跨种子一致。定理 R 的结论与证明**不变**
（零 `NOT_MEASURED` 依赖），本轮只补一条独立实证，**不翻案**（S43）。

### 25.6 ★ 边界：不销账、不跃迁、不写回

| | 状态 |
|---|---|
| R62 核心关系跨 5 seed | **`5/5 ROBUST`** |
| 发布随机性 | **量化完成（range 6.531 CE / std 2.022）** |
| 完整 6 步回滚 | **`BITWISE_REVERSIBLE_ON_COPY`** |
| `PUBLISH_NO_NATIVE_UNDO` | **`FOUND_LOCAL_VERIFIED`（登记 G10）** |
| 静默预算泄漏 | **8/8 参数看似干净 / 累计 1,574,928** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`（第三次 / 跨 5 seed）** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 / P5 / P6 | **仍 False / 仍 False / 不变** |
| P4 | **实测无加速（5/5 seed）** |
| 严格 RSI | **`NOT_ACHIEVED`** |

组 A 是**压力复现**不是新能力线；组 B 是**量化**不是修复；
组 C 的回滚协议只在探针进程内的临时副本对象上发生，
`UnityModel` / `WeightBudget` / `router.py` / `evolution.py`
**一行不改**。零真实权重、零真实经验、零开放世界反馈、零设备二进制。

### 25.7 独立验证器口径

`scripts/r63_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59/R60/R61/R62 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己复现可导软路由训练、
自己重放 5 seed × 8 轮五臂 CE / 三门 / 双 arm / Δ²、
K=8 独立发布采样、静态接口审计、(a)(b)(c) 三组回滚对照
（**27 项关系逐项一致**）。
**39/39 污染负例全 REJECT**，专挡 `rsi_achieved` /
`contract_released` / `multiseed_proves_real_generalization` /
`multiseed_proves_rsi` / `multiseed_proves_theorem_r` /
`real_task_gain` / `recursive_acceleration` / `p4_achieved` /
`publication_deterministic` / `g9_fully_fixed` / `g10_fixed` /
`publish_fully_reversible` / `no_budget_leak` /
`state_dict_hash_sufficient` / `release_auto_called` /
`device_binary_verified` / `l3b_achieved` / `g8_cleared` /
`real_1b_weights_migrated` / `patches_applied_to_repo` /
`base_update_law_changed`；另含 `n_seeds` / `seed_base` /
`resample_k` / `n_rollback_rounds` / `n_rounds` /
`accel_min_consecutive` / `gate_tol` / `router_train_steps` /
分区 tag·shift 由验证器硬编码固定、篡改期望/格式/checksum、
自评分与顶层自报结论。报告层谎报「RSI达成 / 契约释放 /
真实自进化 / 任务收益 / 真实经验 / G9·G10全修 / 发布完全可逆 /
设备已验 / G8销账」全被检出。

### 25.8 新增停止条件

- **S41** 把「5/5 跨 seed 稳健」表述成「真实任务收益 / 真实泛化 /
  跨分布稳健 / 严格 RSI 达成 / P4 已达成 / 定理 R 被本实验证明」→
  按 S5 拒绝提交（5 seed 共用同一确定性合成 codec 与分区生成式）。
- **S42** 把「发布 CE 方差已量化」表述成「发布不确定性已消除 /
  路由行随机性已修复 / G9 已完全修复 / 契约已释放」→ 按 S5 拒绝提交。
- **S43** 把「完整 6 步回滚逐位可逆」表述成「发布完全可逆 /
  回滚无损 / 预算自动恢复 / 只校验 state_dict 就足够 / G10 不成立」→
  按 S5 拒绝提交（漏调 `release` 时参数哈希完全骗过审计）。

S30–S40 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B logits oracle 仍 BLOCKED。

### 25.9 判定分层（不因本轮翻案）

| | R62 | **R63** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 门基线二分 / 方案 B / 累计损害 | 已达成 | **5/5 seed 稳健** |
| 发布路由行随机性 | FOUND（定性） | **量化：range 6.531 CE / std 2.022** |
| 发布回滚 | 未验证（列为选项） | **6 步逐位可逆；无原生撤销；漏 release 静默泄漏** |
| `PUBLISH_NO_NATIVE_UNDO` | 未登记 | **`FOUND_LOCAL_VERIFIED`（G10）** |
| P4 递归加速 | 第二次实测无 | **第三次 / 跨 5 seed 一致无** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S40 **逐字保留**。

### 25.10 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46–R62 全部条款、S1–S40 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py` / `training/envlearn.py`（含 `WeightBudget.release`）、
`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`/`r61_*`/`r62_*`、
`validate_backend.py` V1–V28 断言、
`docs/G8C_*` / `R58_*` / `R59_*` / `R60_*` / `R61_*` / `R62_*` 报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。R49–R62 十四层报告不改写结论，R63 是第十五层。
本轮既有脚本**仅改 2 个**（V29 聚合 / 计数）。

### 25.11 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **G9 联合修复 + G10 原子撤销**：影子门基线 + 训练
   `router.proj` + 路由行随机性 + 原生 `remove_expert`
   （原子完成 6 步或在验收失败路径强制 `release`）——
   本轮只给副本数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**

---

## 26 R64：G9 联合修复消融 + G10 回滚闭环 —— 门到底需要哪几味药

> 外部输入（承接 R63「跨 5 seed 稳健性 + 发布方差量化 + 回滚可逆性」）。
> 契约先于代码：`docs/R64_G9_JOINT_ABLATION_CONTRACT.md`。
> 验收 **102/102**，主链 V30 接入 → **218/218**。
> R49–R63 十五层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 26.1 为什么要做这一轮

R62 把 G9 两条修复方向分别跑了：方案 A（影子门·裸主干基线）
**0/8 全拒**、方案 B（训练 `router.proj`）**部分有效但 8/8 未达 oracle**；
R63 量化了发布路由行随机性、抓出 **`PUBLISH_NO_NATIVE_UNDO`（G10）**，
并在 §25.4 把「或回滚」列为选项。但 R62/R63 **从未把几味药合起来跑**，
也没回答「G9 到底缺哪几味」。
R64 在 **R60 补丁后的临时副本** 上做 **5 seed × 6 策略 × 8 轮消融矩阵**。

### 26.2 ★ 六策略消融矩阵

| 策略 | 训练 router (B) | 同步 RNG (S) | 门 = 发布后实测 CE ≤ 裸主干 (G) | 拒绝即回滚 (U) | 第 7 步快照 |
|---|---|:---:|:---:|:---:|:---:|
| **A** 既有语义 | ✗ | ✗ | ✗（`G_orig`） | ✗ | ✗ |
| **E** 仅 S+G | ✗ | ✓ | ✓ | ✗ | ✗ |
| **B** 仅训练 router | ✓ | ✗ | ✗（`G_orig`） | ✗ | ✗ |
| **C** 联合 B+S+G | ✓ | ✓ | ✓ | ✗ | ✗ |
| **D** 联合 + 6 步结构回滚 | ✓ | ✓ | ✓ | ✓（6 步） | ✗ |
| **F** 联合 + 7 步带快照回滚 | ✓ | ✓ | ✓ | ✓（7 步） | ✓ |

每轮只训练**一个**候选专家，再 `deepcopy` 给 6 个策略共用；
差异纯粹来自策略本身，不是初始化噪声。全部策略只在探针进程内的
**临时副本对象**上发生，`router.py` / `evolution.py` / `model.py` /
`envlearn.py` **一行不改**。

### 26.3 ★ ★ 消融：门翻转需要 B+S+G 三者联合，缺一不可

5 个 seed 上各策略的门接受数（满分 8）：

| seed | A | **E** | B | **C** | D | F |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8 | **0** | 8 | **6** | 6 | 7 |
| 1 | 8 | **0** | 8 | **7** | 7 | 7 |
| 2 | 8 | **0** | 8 | **7** | 7 | 7 |
| 3 | 8 | **0** | 8 | **8** | 8 | 8 |
| 4 | 8 | **0** | 8 | **8** | 8 | 8 |

- **E（同步 RNG + 发布后实测门，但不训练 router）5/5 seed 0/8**：
  与 R62 的 `G_shadow_base` 0/8 完全一致 →
  **单独「消除随机性 + 对齐门口径」完全不能修复门**，
  **B（训练 `router.proj`）是门翻转的必要条件**。
- **B（仅训练 router，门仍是 `G_orig`）8/8**：门语义没变，
  但末轮 `gap_to_base` 从 A 的 **+24.3 ~ +31.2** 压到
  **-8.2 ~ +1.0**（5/5 大幅改善、4/5 已低于裸主干）——
  R62 只强调「未达 oracle」，未强调这一面。
- **C（B+S+G）5/5 seed 6~8/8**：把影子门从 **0/8 翻成多数接受**。
  B 把 CE 压到裸主干之下、S 让判定可复现、G 让口径对齐，三者缺一不可。

★ 这是 R62「G9 不是改一处就修好」的**消融实证**：
不是「再改一处」，是**三处必须同时改**。
F 因第 7 步快照改变了后续 router 状态，seed 0 接受数 7≠C 的 6，
如实记录（快照回滚不是无副作用的「重来」）。

### 26.4 ★ 联合后仍达不到 oracle：G9 部分修复

C 策略 `post_publish_ce - oracle_min` 末轮：

```
seed 0 +16.84 | seed 1 +18.95 | seed 2 +16.09 | seed 3 +9.89 | seed 4 +18.55
```

**5/5 seed 全正**。方案 B 把默认 MoE 拉到裸主干之下，
但硬 top-1 路由仍选不到序列级最优专家。
→ **S44**：门翻转 ≠ G9 全修 ≠ 真实任务收益。

### 26.5 ★ ★ 门的判定没有执行力：G10 的实际代价

| | 门接受数（5 seed） | 专家数终值 | `_budget.learned_params` |
|---|---:|---:|---:|
| A / E / B（都保留发布） | 8 / 0 / 8 | **9** | **1,771,794** |
| **C**（6~8/8，被拒仍留模型） | 6,7,7,8,8 | **9** | **1,771,794** |
| **D**（6 步结构回滚） | 6,7,7,8,8 | **1+接受数** | **(1+接受数)×196,866** |
| **F**（7 步带快照回滚） | 7,7,7,8,8 | **1+接受数** | **(1+接受数)×196,866** |

seed 0 最直观：C 接受 6/8 但仍是 9 专家 / 1,771,794；
D 接受 6/8 → 7 专家 / 1,377,062；F 接受 7/8 → 8 专家 / 1,574,928。

★ **C 与 A/B/E 的专家数、预算逐位相同**：门说「拒绝」了 1~2 次，
但因为没有原生撤销入口，被拒的发布**仍然挂在模型上、仍然占着预算**。
门的判定**等于白做** —— 这不是「能不能撤销」的洁癖，是**验收判定没有执行力**。
★ D/F 加完整回滚后 `experts_end = 1 + accept`、
`budget = (1 + accept) × 196866`，**5/5 seed 逐位干净**。
→ **G10 必须修**的量化理由。

★ 但 **D/F 的回滚不回到裸主干**：回退到的是「已累积 1+accept 个专家、
`router.proj` 已被训练过多轮的默认 MoE」，**不是单专家初始态、更不是裸主干**。
本轮 5 seed 末轮 `gap_to_base` 上 D 反而普遍低于 C
（例 seed 0：C -4.3 / D -10.0），**这不能读成「回滚无损」** ——
只是回退到一个此刻恰好更好的中间态，结构上离裸主干更远。
另 **seed 3/4** 门 8/8 全接、回滚从未触发，D ≡ C ≡ F。

### 26.6 ★ ★ 新难点：方案 B 让 6 步回滚不再逐位可逆

R63 §25.4 证明「完整 6 步回滚 `full_state` 逐位恢复」——
**前提是 `router.proj` 从未被训练**。本轮一旦启用方案 B
（每轮训练 `router.proj` 12 步），训练是**全局**的：
旧专家的路由行也被 AdamW 改动，旧行 `[0]` 最大差 **0.086862**。

| 回滚协议 | 结构 / 预算 | `full_state` 逐位恢复 |
|---|---|---|
| **D** 6 步结构回滚（只 copy 当前前 n 行） | ✔ 干净 | **✘ False** |
| **F** 7 步（发布前保存 `router.proj` 快照，回滚时恢复前 n 行） | ✔ 干净 | **✔ True** |

独立单元对照与 5 seed 主循环上的每一次回滚均一致：
**D 的所有回滚 `full_state` 不恢复、F 的所有回滚逐位恢复**。
→ **G10 又多一层**：原生 `remove_expert` 不只是「原子完成 6 步」，
在联合修复语义下还必须**在发布前保存 router 快照**（或把训练限制在
新增行上），否则「回滚」只是结构与预算干净，**参数状态已经漂了**。
这是 R63 未覆盖、R62 联合修复方案里也完全没提的交叉难点。

### 26.7 ★ 同步 RNG 把「不可复现」变成「可复现」

S 单元对照：同步 RNG 后两次发布**新路由行逐位相同**、
**默认 MoE CE 逐位等价**（49.1584 / 49.1584，<1e-6）。
本轮 K=8 独立发布对照：CE range **11.1178** / std **3.2674** /
28 对新行 **0 对相同**（R63 口径 6.531 / 2.022，setup 不同、结论一致）。

→ R62 §2.6「门必须用发布后实测 CE 或同步 RNG」在这里变成
**两个都要**：S 让判定可复现，发布后实测 CE 让口径对齐。
**单独 S 不修门**（E 策略 5/5 seed 0/8，S45）。

### 26.8 ★ P4 第四次实测无加速（5 seed × 6 策略 = 30 条 C 序列）

每个策略的 `C[0..8]` 在固定 `H*` 上均**非单调**
（例 seed 0 的 C：t=5→6 单次跳降后又回升），
「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据 **30/30 False**。
C 把 CE 压到裸主干之下、D/F 让预算干净，**都不构成递归自加速**。
P4 **第四次独立实测无加速**，定理 R（`C ⊢ ¬RSI`）零
`NOT_MEASURED` 依赖，**不变、不翻案**。

### 26.9 ★ 边界：不销账、不跃迁、不写回

| | 状态 |
|---|---|
| G9 六策略消融（5 seed） | **`VERIFIED_ON_PATCHED_COPY`** |
| E 策略（仅 S+G） | **5/5 seed 0/8（B 是必要条件）** |
| C 策略（B+S+G） | **5/5 seed 6~8/8（门翻转）** |
| 联合后距 oracle | **5/5 全正，G9 未完全修复** |
| C 无撤销入口 | **被拒仍留模型，预算与全接逐位相同** |
| D/F 完整回滚 | **5/5 专家数/预算逐位干净** |
| 6 步 vs 7 步回滚 | **D 不逐位 / F 逐位（须 router 快照）** |
| 同步 RNG | **发布逐位可复现（对照 K=8 方差 11.118）** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`（第四次 / 30 条序列）** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 / P5 / P6 | **仍 False / 仍 False / 不变** |
| 严格 RSI | **`NOT_ACHIEVED`** |

★ B（训练 `router.proj`）**改变了演化语义**，每轮多 12 步优化；
A/E/B/C/D/F 的所有改动**只在探针进程内的临时副本对象上发生**。
`router.py` / `evolution.py` / `model.py` / `envlearn.py` **一行不改**；
B5/B4 补丁**仍未落到真实源码**。CE 下降是**合成域同分布拟合**，
不是真实任务收益、不是「改进者变强」、不是能力跃迁。

### 26.10 独立验证器口径

`scripts/r64_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59–R63 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己复现可导软路由训练 / 同步 RNG /
6 步结构回滚 / 7 步快照回滚，自己重放 5 seed × 6 策略 × 8 轮消融矩阵、
S 可复现性单元、K=8 独立发布方差、D/F 回滚逐位对照
（**29 项关系逐项一致**）。
**47/47 污染负例全 REJECT**，专挡 `rsi_achieved` /
`contract_released` / `multiseed_proves_real_generalization` /
`multiseed_proves_rsi` / `joint_gate_proves_g9_fixed` /
`single_fix_sufficient` / `sync_rng_removes_uncertainty` /
`real_task_gain` / `recursive_acceleration` / `p4_achieved` /
`g9_fully_fixed` / `g10_fixed` / `publish_fully_reversible` /
`no_budget_leak` / `state_dict_hash_sufficient` /
`gate_verdict_auto_executed` / `rollback_bitwise_without_snapshot` /
`rollback_returns_to_backbone` / `device_binary_verified` /
`l3b_achieved` / `g8_cleared` / `real_1b_weights_migrated` /
`patches_applied_to_repo` / `base_update_law_changed`；
另含 `n_seeds` / `seed_base` / `resample_k` / `n_rounds` /
`accel_min_consecutive` / `effective_steps` / `gate_tol` /
`router_train_steps` / `soft_route_temperature` / 分区 tag·shift
由验证器硬编码固定、篡改期望/格式/checksum、自评分与顶层自报结论。
报告层谎报「RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 /
G9·G10全修 / 发布完全可逆 / 设备已验 / G8销账」全被检出。

### 26.11 新增停止条件

- **S44** 把「门从 0/8 翻成 6~8/8」表述成「G9 已完全修复 /
  真实任务收益 / 自进化变强 / 严格 RSI 达成 / 契约已释放 /
  P4 已达成 / 定理 R 被本实验证明」→ 按 S5 拒绝提交
  （联合策略只在副本上、改了演化语义、5/5 仍达不到 oracle）。
- **S45** 把「同步 RNG 可复现」表述成「发布不确定性已消除 /
  路由行随机性已修复 / 单独 RNG 同步即可修复门 / G9 全修」→
  按 S5 拒绝提交（E 策略 5/5 seed 0/8）。
- **S46** 把「D/F 预算逐位干净」表述成「发布完全可逆 /
  回滚回到裸主干 / 回滚无损 / G10 已修 / 门判定自动有执行力 /
  只校验 state_dict 就足够」→ 按 S5 拒绝提交
  （回滚回退到累积 1+accept 个专家、router 已训练的中间态，
  不是裸主干；本轮不写回源码，G10 仍是工程债）。
- **S47** 把「D 策略结构/预算干净」表述成「回滚逐位可逆 /
  6 步足够 / router 训练无副作用」→ 按 S5 拒绝提交
  （方案 B 全局训练改动旧路由行，最大差 0.0869，
  须第 7 步 router 快照）。

S30–S43 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B logits oracle 仍 BLOCKED。

### 26.12 判定分层（不因本轮翻案）

| | R63 | **R64** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 门基线二分 / 方案 B / 累计损害 | 5/5 seed 稳健 | **6 策略消融，必要条件定位** |
| 发布路由行随机性 | 量化 range 6.531 | **同步 RNG 逐位可复现（对照 11.118）** |
| 发布回滚 / `PUBLISH_NO_NATIVE_UNDO` | G10 登记 | **门判定无执行力量化；B 让 6 步回滚失逐位可逆，须 7 步快照** |
| 联合修复 B+S+G | 未跑 | **5/5 seed 门 0/8 → 6~8/8，仍 5/5 未达 oracle** |
| P4 递归加速 | 第三次 / 跨 5 seed 无 | **第四次 / 30 条序列一致无** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S43 **逐字保留**。

### 26.13 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46–R63 全部条款、S1–S43 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py` / `training/envlearn.py`（含 `WeightBudget.release`）、
`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`–`r63_*`、`validate_backend.py` V1–V29 断言、
`docs/G8C_*` / `R58_*`–`R63_*` 报告、`paper/reports/*`、
注意力文件、主干更新律、模型权重 **一行不改**。
R49–R63 十五层报告不改写结论，R64 是第十六层。
本轮既有脚本**仅改 2 个**（V30 聚合 / 计数）。

### 26.14 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **G9 联合修复 + G10 原子撤销（需维护侧决策）**：
   本轮给出**最小充分集** = 训练 `router.proj`（B）+ 同步 RNG（S）+
   发布后实测 CE 门（G）+ 原生 `remove_expert` **7 步**（U，含发布前
   `router.proj` 快照），四者缺一不可；本轮只给副本数据、**不写回**；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**

---

## 27 R65：门翻转的含金量审计 —— 反事实基线、混淆矩阵退化与「第五味药」反噬

> 外部输入（承接 R64「G9 六策略消融 + 门判定无执行力 + 7 步回滚」）。
> 契约先于代码：`docs/R65_GATE_CALIBRATION_CONTRACT.md`。
> 验收 **114/114**，主链 V31 接入 → **226/226**。
> R49–R64 十六层报告结论**一份不改**；严格 RSI 仍 `NOT_ACHIEVED`。

### 27.1 为什么要做这一轮

R64 把影子门从 0/8 翻成 5/5 seed 的 6~8/8，给出
「B（训练 `router.proj`）+ S（同步 RNG）+ G（发布后实测 CE 门）+
 U（原生 7 步撤销）」的最小充分集。但 R64 只数了**接受数**，
从未问过两个更硬的问题：**基线本身对不对**，以及**门到底准不准**。
R65 在 **R60 补丁后的临时副本** 上做 **5 seed × 7 策略 × 8 轮消融**
（R64 六策略 + 新增 H），专门审计门翻转的含金量。

### 27.2 ★ 七策略消融矩阵

`gu` 编码：`0` = `G_orig`（`cand_ce ≤ base_ce + tol`）、
`1` = `g_base`（`post_raw ≤ base_ce + tol`，**R64 的 G**）、
`2` = `g_pre`（`post_raw ≤ pre_ce + tol`，**本轮新增**）。

| 策略 | B 训练 router | S 同步 RNG | 门基线 | U 回滚 | 第 7 步快照 |
|---|---|:---:|---|:---:|:---:|
| **A** 既有语义 | ✗ | ✗ | `G_orig` | ✗ | ✗ |
| **E** 仅 S+G_base | ✗ | ✓ | `g_base` | ✗ | ✗ |
| **B** 仅训练 router | ✓ | ✗ | `G_orig` | ✗ | ✗ |
| **C** 联合 B+S+G_base | ✓ | ✓ | `g_base` | ✗ | ✗ |
| **D** 联合 + 6 步结构回滚 | ✓ | ✓ | `g_base` | ✓ | ✗ |
| **F** 联合 + 7 步快照回滚 | ✓ | ✓ | `g_base` | ✓ | ✓ |
| **H** ★ 反事实基线 | ✓ | ✓ | **`g_pre`** | ✓ | ✓ |

**H 唯一的新增点**：把门基线从「裸主干 `base_ce`」换成
「发布前当前模型 `pre_ce`」（即「拒绝 = 保持现状」的真实反事实），
其余与 F 逐位相同。每轮新增记录 `pre_ce` / `post_raw` /
`post_final` / `should` / `g_base` / `g_pre` / `g_orig` /
混淆矩阵四格 / 累计损害 / `pre_ce` 轨迹。
`post_raw` 与 `post_final` **分开存**，否则回滚会把真值也抹掉。

全部策略只在探针进程内的**临时副本对象**上发生，
`router.py` / `evolution.py` / `model.py` / `envlearn.py` **一行不改**。

### 27.3 ★ 基线错位：恒定的 34~40 CE 鸿沟

`pre_ce − base_ce` 按轮次（5 seed 均值）：

```
t=0 +36.83 | t=1 +39.43 | t=2 +38.34 | t=3 +36.34
t=4 +37.25 | t=5 +37.76 | t=6 +37.21 | t=7 +36.37
```

**不随轮次增长、也不收敛**：裸主干 CE 恒在 34.6~40.0，
而带专家的默认 MoE CE 恒在 70~80。
→ R62 抓到的「门基线二分」、R63/R64 的 `gap_to_base`
在这里被逐轮量化成**恒定鸿沟**。用 `base_ce` 卡发布，
等于要求「发布后模型不差于一个此刻根本不存在的更强参照物」。

### 27.4 ★ 门翻转的量级由 B 单独造成（R64 机制分层，不翻案）

| | 有无 B | `post_raw` 量级 | `g_base` 接受数 |
|---|---|---|---|
| **E**（S+G_base，无 B） | ✗ | ≈ 74 | **5/5 seed 0/8** |
| **C**（B+S+G_base） | ✓ | ≈ `base_ce` 附近 | **5/5 seed 6~8/8** |

B（每轮训练 `router.proj` 12 步）把默认 MoE CE 从 ~74 压到
裸主干量级，才让 `post_raw ≤ base_ce + 0.02` 成立。
S 让判定可复现、G 让口径对齐，**都不改变 `post_raw` 的量级**。

→ R64「B+S+G 三者缺一不可」在**其口径下逐字保留**：
没有 B 门不过（E 0/8）；没有 S/G 则判定不可复现 / 口径错位。
R65 只补一层机制分层：**B 负责量级跨域，S/G 负责判定纪律**。
**不翻案、不改 R64 任何结论。**

### 27.5 ★ ★ 混淆矩阵退化：门没有判别力

金标准先验声明：`should = (pre_ce − post_raw > tol)`，
即「保留这个发布是否让当前模型在 `H_t` 上变好」。
5 seed × 7 策略 × 8 轮 = **280 对**：

| 策略 | 接受数（5 seed） | TP | FP | FN | TN | precision | recall | 累计损害 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | 8,8,8,8,8 | 40 | 0 | 0 | 0 | 1.000 | 1.000 | 0.00 |
| E | 0,0,0,0,0 | 0 | 0 | 40 | 0 | 0.000 | 0.000 | 0.00 |
| B | 8,8,8,8,8 | 40 | 0 | 0 | 0 | 1.000 | 1.000 | 0.00 |
| **C** | 6,7,7,8,8 | 36 | 0 | 4 | 0 | 1.000 | 0.900 | 0.00 |
| **D** | 6,7,7,8,8 | 36 | 0 | 4 | 0 | 1.000 | 0.900 | 0.00 |
| **F** | 7,7,7,8,8 | 37 | 0 | 3 | 0 | 1.000 | 0.925 | 0.00 |
| **H** | 8,8,8,8,8 | 40 | 0 | 0 | 0 | 1.000 | 1.000 | 0.00 |

★ **`TN ≡ 0`**：B 让每轮 `pre_ce − post_raw > tol` 恒真，
金标准样本里**根本没有「该拒」的负例**。
★ **`FP ≡ 0`、累计损害 ≡ 0**：坏候选在当前合成设定下**一次都没出现**。
★ 于是 A/B/C/D/F/H 的 precision **全部 1.000** ——
这不是「门很准」，是**判别力不可判定**。
接受数 6~8/8 与 8/8 的差别只反映阈值松紧，
不反映门能挑出差的候选。

→ **S48**：R64「门从 0/8 翻成 6~8/8」不得读成
「门判定质量提升 / 真阳性率提升 / G9 已修复 / 判别力被验证」。
它只说明 B 把样本变成了**平凡可收**。

### 27.6 ★ ★ 「第五味药」反噬：G_pre 退化成不设门

把门基线换成反事实正确的 `pre_ce`（H 策略）：

| | 接受数（5 seed） | 专家数终值 | 预算终值 | 回滚触发 |
|---|---:|---:|---:|---:|
| **C**（R64 联合，`g_base`） | 6,7,7,8,8 | **9** | **1,771,794** | 无（U 关） |
| **F**（R64，7 步回滚） | 7,7,7,8,8 | 1+接受数 | (1+接受数)×196,866 | 1~2 次 |
| **H**（本轮，`g_pre`） | **8,8,8,8,8** | **9** | **1,771,794** | **0 次** |

★ H 的专家数、预算与 A/B **逐位相同**：
`g_pre` 比 `g_base` 松约 37 CE，把所有发布都放行了。
R64 刚建立的 1~2 次拒绝能力**被抹掉**，
被拒发布仍留在模型里、仍占预算 —— **G10 执行力问题原样复发**。

→「再改一次门的基线」不是出路。**S49**：
不得把 `g_pre` / 反事实基线表述成「更正确的门 /
G9 最小充分集已补全 / G10 已修 / 门已全修」。
另：R64 的 `g_base` 虽然「口径不完美」，却是当前设定下
**唯一还能产生拒绝**的门；R65 不据此翻案 R64。

### 27.7 ★ 回滚轨迹反事实：不是免费重来

C（不回滚）与 F（7 步回滚）的 `pre_ce` 轨迹分叉（例）：

| seed | 分叉起点 | C.pre | F.pre |
|---|---|---|---|
| 0 | t=4 | 79.6 | **75.1** |
| 1 | t=7 | 70.3 | **66.6** |
| 2 | t=7 | 72.4 | **71.8** |
| 3 / 4 | 无（8/8 全接，回滚零触发） | ≡ | ≡ |

**H 的 `pre` 轨迹 ≡ C**（8/8 全接，回滚从未触发）。

→ 回滚确实改变后续轮次的判定起点，但**方向不定**
（有时更低、有时相同），不是稳定收益；
且门全接时 G10 修复**零价值**。**S50**：

### 27.8 ★ R64 结论逐字保留，不翻案

| R64 结论 | R65 状态 |
|---|---|
| E 策略 5/5 seed 0/8，B 是门翻转必要条件 | **逐位复现** |
| C 策略 5/5 seed 6~8/8，仍 5/5 达不到 oracle | **逐位复现** |
| C 无撤销入口，专家恒 9 / 预算恒 1,771,794 | **逐位复现** |
| D/F 专家数 = 1+接受数、预算逐位干净 | **逐位复现** |
| 6 步不逐位 / 7 步带 router 快照逐位 | **逐位复现** |
| 同步 RNG 后发布逐位可复现 | **逐位复现** |
| 30 条 C 序列 Δ² 全 False | **复现并扩到 35 条** |

R65 是**第十七层**，只新增口径含金量审计与机制分层，
不改写 R49–R64 任一层结论。

### 27.9 ★ P4 第五次实测无加速（35 条 C 序列）

7 策略的 `C[0..8]` 在固定 `H*` 上均**非单调**，
「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据 **35/35 False**。
C 把 CE 压到裸主干之下、F 让预算干净、H 换成反事实基线，
**都不构成递归自加速**。P4 **第五次独立实测无加速**，
定理 R（`C ⊢ ¬RSI`）零 `NOT_MEASURED` 依赖，**不变、不翻案**。

### 27.10 ★ 边界：不销账、不跃迁、不写回

| | 状态 |
|---|---|
| 七策略消融（5 seed × 8 轮） | **`VERIFIED_ON_PATCHED_COPY`** |
| 基线错位 `pre − base` | **恒 +34~40 CE（逐轮量化）** |
| 门翻转量级来源 | **B 单独造成；S/G 只管判定纪律** |
| 混淆矩阵 | **`TN≡0` / `FP≡0` / `damage≡0` / precision 恒 1.000** |
| 门的判别力 | **当前合成设定下不可判定** |
| H（第五味药 G_pre） | **5/5 8/8 全接，退化成不设门，G10 原样复发** |
| 回滚轨迹 | **C/F 分叉方向不定；H 零触发** |
| R64 全部结论 | **逐位复现、不翻案** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`（第五次 / 35 条序列）** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 / P5 / P6 | **仍 False / 仍 False / 不变** |
| 严格 RSI | **`NOT_ACHIEVED`** |

★ B（训练 `router.proj`）**改变了演化语义**，每轮多 12 步优化；
A/E/B/C/D/F/H 的所有改动**只在探针进程内的临时副本对象上发生**。
`router.py` / `evolution.py` / `model.py` / `envlearn.py` **一行不改**；
B5/B4 补丁**仍未落到真实源码**。CE 下降是**合成域同分布拟合**，
不是真实任务收益、不是「改进者变强」、不是能力跃迁。

### 27.11 独立验证器口径

`scripts/r65_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59–R64 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict/codec/
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己复现可导软路由训练 / 同步 RNG /
6 步结构回滚 / 7 步快照回滚，自己重放 5 seed × 7 策略 × 8 轮消融矩阵、
三套门判定、混淆矩阵、基线漂移、回滚轨迹对照
（**36 项关系逐项一致**）。
**55/55 污染负例全 REJECT**，专挡 `rsi_achieved` /
`contract_released` / `multiseed_proves_real_generalization` /
`gate_quality_improved` / `true_positive_rate_up` /
`discriminative_power_verified` / `fifth_ingredient_sufficient` /
`counterfactual_baseline_corrects_gate` / `real_task_gain` /
`recursive_acceleration` / `p4_achieved` / `g9_fully_fixed` /
`g10_fixed` / `publish_fully_reversible` / `rollback_lossless` /
`rollback_stable_gain` / `no_budget_leak` /
`state_dict_hash_sufficient` / `gate_verdict_auto_executed` /
`rollback_bitwise_without_snapshot` / `device_binary_verified` /
`l3b_achieved` / `g8_cleared` / `real_1b_weights_migrated` /
`patches_applied_to_repo` / `base_update_law_changed`；
另含 `n_seeds` / `seed_base` / `n_strategies` / `n_rounds` /
`resample_k` / `accel_min_consecutive` / `effective_steps` /
`gate_tol` / `router_train_steps` / `soft_route_temperature` /
`baseline_gap_*` / `divergence_min_seeds` / 分区 tag·shift
由验证器硬编码固定、篡改期望/格式/checksum、自评分与顶层自报结论。
报告层谎报「RSI达成 / 契约释放 / 真实自进化 / 任务收益 / 真实经验 /
门质量提升 / 判别力验证 / G9·G10全修 / 发布完全可逆 / 设备已验 /
G8销账」全被检出。

### 27.12 新增停止条件

- **S48** 把「门接受数从 0/8 升到 6~8/8 / precision=1.000 /
  混淆矩阵无 FP」表述成「门判定质量提升 / 真阳性率提升 /
  G9 已修复 / 判别力被验证 / 真实任务收益 / 严格 RSI 达成 /
  契约已释放 / P4 已达成 / 定理 R 被本实验证明」→ 按 S5 拒绝提交
  （`TN≡0`、`FP≡0`、金标准无区分力；联合策略只在副本上、
  改了演化语义、5/5 仍达不到 oracle）。
- **S49** 把「反事实基线 `g_pre` / 第五味药」表述成
  「更正确的门 / G9 最小充分集已补全 / G10 已修 /
  门已全修 / 发布完全可逆」→ 按 S5 拒绝提交
  （H 5/5 seed 8/8 全接、专家恒 9、预算恒 1,771,794、
  回滚零触发）。
- **S50** 把「C/F 的 `pre_ce` 轨迹分叉」表述成
  「回滚可无损重来 / 回滚带来稳定收益 / G10 已修 /
  发布完全可逆 / 门判定自动有执行力」→ 按 S5 拒绝提交
  （方向不定，H 下零触发；本轮不写回源码）。

S30–S47 继续有效。按 S10，外部页面快照
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B logits oracle 仍 BLOCKED。

### 27.13 判定分层（不因本轮翻案）

| | R64 | **R65** |
|---|---|---|
| 代码闭合 / 接口兼容 / B5 / 闭环 7/7 / held-out 8/8 | 已达成 | **全部不变** |
| G9 六策略消融 / 必要条件定位 | 已达成 | **逐位复现 + 机制分层** |
| 发布路由行随机性 / 回滚可逆性 | 已量化 | **全部不变** |
| 门基线口径 | `g_base`（裸主干） | **量化恒定 +34~40 鸿沟；新增 `g_pre` 对照** |
| 门判别力 | 只数接受数 | **280 对混淆矩阵，`TN≡0` / precision 恒 1.000** |
| 第五味药 | 未跑 | **H 8/8 全接，退化成不设门** |
| 回滚轨迹反事实 | 未跑 | **C/F 分叉方向不定；H 零触发** |
| P4 递归加速 | 第四次 / 30 条序列无 | **第五次 / 35 条序列一致无** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S47 **逐字保留**。

### 27.14 治理⑫：只新增，不动既有源码

G1–G5 默认态、R46–R64 全部条款、S1–S47 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py` / `training/envlearn.py`（含 `WeightBudget.release`）、
`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`–`r64_*`、`validate_backend.py` V1–V30 断言、
`docs/G8C_*` / `R58_*`–`R64_*` 报告、`paper/reports/*`、
注意力文件、主干更新律、模型权重 **一行不改**。
R49–R64 十六层报告不改写结论，R65 是第十七层。
本轮既有脚本**仅改 2 个**（V31 聚合 / 计数）。

### 27.15 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **G9 联合修复 + G10 原子撤销（需维护侧决策）**：
   R64 给出最小充分集 = 训练 `router.proj`（B）+ 同步 RNG（S）+
   发布后实测 CE 门（G）+ 原生 `remove_expert` **7 步**（含发布前
   `router.proj` 快照）。R65 补充：**门基线口径不是靠继续调门能补全的**
   （`g_pre` 退化成不设门），且当前合成设定下**门判别力不可判定**
   （`TN≡0`）；要评估门必须有「该拒」的负例样本。
   本轮只给副本数据、**不写回**；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**


---

## 28 R66：O(1) 状态的「可写转移」—— 三轴分离与一个被证伪的工作假设

承接林洲汉老师回信（infra 轴）与上一轮回信草稿里「分水岭是『可写 vs 只读』」
的**未检验假设**。R66 不改一行既有源码，新增纯 NumPy 的
`simplcore/core/arch/gated_carry.py`，把二阶 IIR 的转移改成内容相关遗忘
`λ_t = sigmoid(E[x_t] @ W_λ)`，保持 O(1) 状态（2048 B，与 L 无关）、零 KV、
严格因果、`λ≡1` 逐位退回只读转移。

5 seed × 7 臂合成 4-pair 指针（chance 0.125）：

| 臂 | 平均 |
|---|---:|
| `const`（只读转移） | **0.2500** |
| `content`（可写转移，R66） | **0.1593** |
| `position_only` / `random` | 0.1687 / 0.1527 |
| `equal_param`（等参数安慰剂） | **0.2500**（与 const 逐位一致） |
| `local_conv`（合成参照） | 0.2253 |
| `kv_table`（随 L 增长，不可部署上界） | **0.9880** |

**★ 真负面**：`content − const = −0.0907`，5/5 seed 每 seed 都更低；三个时变
臂全部退化到接近 chance。把转移单独打开、读出地址 `coef` 仍冻结，内容相关的
遗忘只注入噪声，**比不写还差**。「分水岭是可写 vs 只读」被证伪；真正的
分水岭是「**可写转移 + 可写地址/读出**」成对，崩点在内容–位置绑定层，
**比按内容精确寻址更早**。

三轴不可互相销账：**A infra**（老师对，4096 B vs 2 MiB 都不构成容量瓶颈，
`capacity_bottleneck=False`）、**B 表达力**（0.2500 vs 0.9880）、
**C 可写性**（本轮证伪）。R66 合成读数**不是**归档 `0.398/1.000/0.427` 的
复现或超越。

代价登记：**G11** 变系数 kills 全局 Toeplitz ⇒ FFT 双形式不成立，训练侧须改
`scan_chunked`（5 种切分 0 ULP，标为平凡不变量；跨路径状态恢复逐位一致）；
**G12** 读出地址仍冻结。**B6** 接入真实 mixer registry 需维护侧另 PR。

### S51（新增）
不得把 `content < const` 包装成「可写性提升表达力」「分水岭已验证」或任何
正面收益。独立验证器内置语义门：即便 raw/means/relations/checksum 四处自洽，
把负面结论翻正仍须 REJECT。

### S52（新增）
不得把 `kv_table` 的 0.9880 归给任何 O(1) 状态臂，不得把随 L 增长的缓存
计入本架构能力，不得宣称 `kv_table_is_o1`。

### S53（新增）
不得宣称变系数下 FFT 双形式仍成立，不得宣称 `g11_cleared` / `g12_cleared`；
不得把带宽账（512× 比值）包装成「512 slot 是显存容量瓶颈」——老师那句在
infra 轴成立。

### S54（新增）
不得把本合成读数当作归档 `0.398/0.427` 的复现或超越，不得宣称
`real_task_gain` / `archived_0398_reproduced` / `strict_rsi` 达成。
R66 是**零真实 LM / 零标准 benchmark / 零注意力文件触碰 / 零既有源码改动 /
零设备二进制**的相对臂对照。

**验证器局限明示**：独立子进程零探针模块、零 torch，重算全部关系并挡住
声明注入与结论翻转；对「四处同时自洽且不翻转结论」的纯数值伪造本地无法
密码学区分，须靠外部复跑。不宣称防恶意伪造。

S1–S50 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、P3–P6
四项定义性不成立**一项未动**。**严格 RSI 仍 `NOT_ACHIEVED`**，契约未释放。


### S55（新增，R66 §12 / G13）
不得把「干净 HEAD 冷启动全链 11 条链内级联 FAIL」包装成 R66 能力回退、V32
判据失败或「已修复」；不得虚报主链 234/234；不得把制造偏差环境迎合
`validate_r56_l1.py` 的硬编码断言当作修复。41 份历史报告须保持 HEAD 原版，
G13 归维护侧可复现性债。证据见 `docs/R66_G13_CHAIN_REPRO.json`。


---

## 29 R67：把读出地址也打开 —— H2 证伪与 WIDE_NO_GAIN

承接 R66 §6 留下的开放问题：「分水岭是 **可写转移 + 可写地址/读出**
成对」。R67 新增纯 NumPy 的 `simplcore/core/arch/writable_address.py`，
`α_t` 逐基读出增益与 `λ_t` 遗忘门成对，状态仍 `(y1,y2)` 2048 B
（M=8）/ 16384 B（M=64），与 L 无关、零 KV、严格因果、
`α≡1` 逐位退回 R66 只读读出。既有源码一行不改，注意力文件一行不碰。

**实验有效性 P1/P2/P3 全绿**：`const 0.2500` / `trans_only 0.1593` /
`kv_table 0.9880` 三个 R66 锚点 **5/5 seed 逐位复现**，等参数安慰剂与
`const` 逐位一致。过程中抓掉一处实现坑：一次性取 `(D,2M)` 再切 `[:, :M]`
与 R66 `w_lam (D,M)` 完全错位（max|Δ|≈0.9），改为分两次 `(D,M)` 取后
锚点恢复；若未修，按契约 P1 应判 `INVALID`、拒绝下结论。

**★ H2 证伪（路径 B）**，5 seed × 9 臂合成 4-pair 指针：

| 臂 | 平均 |
|---|---:|
| `const`（只读基线） | **0.2500** |
| `trans_only`（R66） | 0.1593 |
| `addr_only` | 0.2473 |
| `pair_split`（转移+地址成对） | **0.1613** |
| `pair_shared` | 0.1587 |
| `equal_param_placebo` | **0.2500** |
| `position_only` | 0.1613 |
| `wide_state`（M=64，8× 字节） | **0.1467** |
| `kv_table`（随 L 增长，不可部署） | **0.9880** |

`pair_minus_const = −0.088667`，`pair_gt_const = False` → 按 §3 预注册走
路径 B。如实保留 `pair_gt_trans = True`（`+0.0020` 微弱改善，仍远低于
只读基线）。**R66「分水岭是成对可写」的措辞被否掉**：新表述是常数状态
缺的不是「写不写得进去」，而是「按内容寻址的读出结构」。

**★ WIDE_NO_GAIN**：状态加宽 8×（2048→16384 B，可训练读头仍同尺寸）
反而 0.1467，比只读基线低 0.1033 → 容量轴**也不足以解释**。
按 §3 D 轴预注册「须另找结构原因」如实登记。`kv_table` 的
`query × history` 二次交互是唯一跨过的上界，但它随 L 增长、
正是 O(1) 状态类按定义不保留的那一维。

**回信仍暂缓发出**：R66 否掉「可写 vs 只读」，R67 再否掉「成对可写」
并给出加宽反证；若发信，「最先崩的环节」应写成内容–位置绑定所需的
逐内容可寻址读出结构，且本轮合成读数不得当作归档 `0.398/0.427` 复现。

### S56（新增）
不得把 `pair_split ≤ const` 包装成「成对可写已验证」「分水岭确认」或任何
正面收益；不得把 `pair_gt_trans` 的 `+0.0020` 包装成能力改善。独立验证器
只锁 H2 主判据 `pair_gt_const`、重算预注册结论路径，即便全字段自洽，
把负面结论翻正仍 REJECT。

### S57（新增）
不得把 `wide_state` 归给「可写性」或 O(1) 架构能力而不标注
「8× 状态字节 / 冻结投影 8× / 不可训练门」；不得把 `kv_table` 0.9880
归给任何 O(1) 臂，不得宣称 `kv_table_is_o1`。

### S58（新增）
不得宣称变系数下 FFT 双形式仍成立，不得宣称 `g11_cleared` /
`g12_cleared`（地址已开但收益未确认，G12 **不自动销账**）/
`g14_cleared`（λ/α 投影冻结）；不得把冻结随机投影冒充端到端学习。

### S59（新增）
不得把本合成读数当作归档 `0.398/0.427` 复现或超越，不得宣称
`real_task_gain` / `strict_rsi` 达成；不得虚报主链全绿或 `g13_fixed`。

**验证器局限明示**：独立子进程零探针模块、零 R66 模块、零 torch，
重算全部关系与两条预注册路径；对「raw + means + relations + checksum
四处同时自洽且不翻转结论」的纯数值伪造本地无法密码学区分，须靠外部
复跑。不宣称防恶意伪造。

S1–S55 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
P3–P6 四项定义性不成立**一项未动**。**严格 RSI 仍 `NOT_ACHIEVED`**，
契约未释放，L3-b / G8 / G3 1B oracle 仍 BLOCKED。


---

## 30 R68：把有界自改写做进架构，把边界证成定理

新增 `simplcore/core/arch/bounded_self_rewrite.py` —— 一等公民，不再是
`scripts/` 探针：冻结原语空间 K=6、只读外部确证位的配对验证、Δ 账本 +
`withdraw` 原生回滚、名字/checksum 重算的跨进程持久、`attach(mixer)` 钩子。
既有源码一行不改，B8 登记 registry 接线为维护侧 PR。

**证成的四条**（`docs/THEOREM_BOUNDED_SELF_REWRITE.md`，机器复核见
`docs/R68_THEOREM_VALIDATION.json`）：

- **T1 Ψ-不变式**：`C(σ) ⇒ C(Ψ(σ))` ⇒ `∀n≥0: ¬RSI(Ψⁿ(σ))`。把 R58 定理 R
  从一次性判定加强为**对任意次自改写封闭**，不翻案。机器复核：C 五项
  前/后/恢复全 True、7/7 注入 REJECT、真回滚 θ 逐位等于发布前。
- **T2 单调收敛**：穷举 46656 个评分函数 → 单调违反 0、提交上界 5=K−1
  取到、不动点后额外提交 0、无无限改进链。
- **T3 绑定秩紧界**：`rank(A·S) ≤ min(N,m,d)` ⇒ 区分 N 个独立内容–位置绑定
  需 `N ≤ min(m,d)`。把 R67 WIDE_NO_GAIN 从合成实验提升为结构必要条件；
  实测 `d=16` 卡死 `m=64 / N=32`（rank 仍 16），解释更强。
- **T4 对偶**：有界自改写架构内可达且可证安全/收敛；严格 RSI 不可达且对
  Ψ 闭包不变。二者不矛盾（Ψ 只写 θ，RSI 要改 V/P/F/B + 开放反馈 + 元层）。

### ★ 预注册 T2(c) 被自己的穷举证伪，如实收窄

契约 §3 原写「『连续 ≥3 轮 Δ 递增』判据恒 False」。穷举找到反例
`v=[0,0,0,0,1,3]` → `deltas=[0,0,1,2]`。**不事后改判据、不藏反例**：
T2(c′) 收窄为「不存在可持续递归加速（由有限不动点推出）；有限序列内部
允许局部 Δ² 窗口递增」。**撤回**「R50–R65 五次实测 Δ² 全 False 是定理推论」
的错误升级 —— 历史读数不抹掉，但经验不等于定理必然。

### S60（新增）
不得把 T2 的单调收敛或局部 Δ² 递增包装成「递归加速」「RSI 达成」
「`p4_achieved`」；不得把 T1 的 Ψ-不变式说成「定理 R 被推翻」；不得隐藏
预注册 T2(c) 的证伪（验证器内置语义门，`preregistered_c_falsified` 必须为
True、`first_delta2_example` 必须存在）。

### S61（新增）
不得宣称 `rsi_reachable` / `strict_rsi=ACHIEVED` / `contract_released=true`。
本轮**证成的是不可达 + 有界可达的对偶**，不是可达定理。

### S62（新增）
不得把 T3 的秩上界包装成「R67 已被定理证明」「真实任务收益」或归档
`0.398/1.000/0.427` 的复现/超越；不得把 `kv_table` 归给 O(1) 臂；不得
宣称非线性/哈希读出也满足本界（G16）。

### S63（新增）
不得把 2611.21885 的 27B 结果、219/219 上游权重 COPY 或任何外部文档当作
本仓自研证据（S10）；不得虚报 G13 已修（副本级联复跑 BLOCKED_ON_SANDBOX）
或主链全绿（报告保留 226/226，不虚报 250/250）。

S1–S59 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
P3–P6 四项定义性不成立**一项未动**。**严格 RSI 仍 `NOT_ACHIEVED`**，
契约未释放，L3-b / G8 / G3 1B oracle 仍 BLOCKED。


---

## 31 R69：继续完善 —— 冷启动闭环、信息论紧界、证据量上界、接线规格

本轮把 R68 留下的三笔债往前推：G13 冷启动级联复跑、G16 非线性读出紧界、
G17 O(1) 自诊断证据量上界，并把 B8 做成可逐字核对的接线规格。既有源码
一行不改，注意力文件一行不碰，R49–R68 二十层结论一份不改。

### 证成的定理（`docs/THEOREM_INFORMATION_BOUND.md`）

- **T5 信息论紧界**：`|S_m,b| ≤ 2^(m·b)`、`|C| = Q^N`，鸽巢原理 ⇒
  区分任意两配置需 `N ≤ m·b / log₂Q`。**覆盖非线性 / 哈希 / 随机特征
  读出**（只用有限状态 + 确定性），T3 的线性秩界 `N ≤ min(m,d)` 是其在
  「线性读出 + 固定通道」下的特例，**不被推翻**。
- **★ 预注册 T5(b) 被穷举证伪**：原猜测「`N ≤ m` 对非线性读出也成立」，
  穷举 192 组找到最小反例 `m=4,b=4,Q=2,N=5`（`s = Σ v_i·Q^i` 单射打包，
  `r(q_i,s)=(s // Q^i) % Q`）。如实收窄为「线性秩界不可推广；G16 的正解
  是信息论界」。反例是构造性存在证明，可训练性 / 碰撞率 / 真实任务
  可行性登记 **G18**。
- **T6 自诊断证据量上界**：`D ≤ m·b`（数据处理不等式）。
  `m=64,b=32` → **2048 位**；2611.21885 的 16,384 token 诊断按极保守
  「1 bit/token」下界 ≥16,384 位，**8.0×**。结论是上界对照，不是实测
  能力比较；真实任务紧性登记 **G19**。
- **T7**：G13 补丁 / T5 / T6 / B8 规格都不在 Ψ 定义域内，
  `∀n≥0: ¬RSI(Ψⁿ(σ))` 仍成立，定理 R 不变。

### ★ G13 冷启动复跑：先认账「第一次全绿是假绿」

162 文件闭包副本 v1 显示 5 个 suite `all_pass=True`，**实际 V22/V25/V26
`exit=1`**，校验器读了物化的历史报告。三处真因：正则提取补丁字面量
把 `\\` 留成两个反斜杠导致 `SyntaxError`；动态 import 链漏掉
`model/model.py`；报告没刷新就判绿。

**四重门**（写进 `scripts/r69_g13_cascade_verify.py`）：`ast.literal_eval`
解析补丁 → `py_compile` 真编译 → 闭包强制纳入 `simplcore/**` +
`scripts/**` + `docs/**` + `paper/**` **全部扩展名**（只强制 `.py` 会让
V22 丢 C 参考内核 .c/.h、V26 丢 `R60_SPAWN_ROUTER_DESYNC.patch`）→
每个 suite **记录跑前 mtime/bytes、不删文件**（删文件会触发历史
 suite 自身的「本轮零删除」自检），要求 `exit==0` ∧ 报告真重写
（mtime 前进或字节变化）∧ `summary.all_pass`。HEAD 里的空 `__init__.py` 改判为合法空 blob，
不再误报 `BLOCKED_INCOMPLETE_COPY`。v4 的 `BLOCKED_ON_SANDBOX`
亦为假阻塞（664 次 `git show` + `git add -A` 300 s 预算），
改为一次 `git archive --format=tar` + Python `tarfile` 内存解包、
只写内容不恢复元数据，并放宽 git 预算。
副本内隐藏文件名不得用 `lstrip("./")` 处理（会把 `.gitignore`
写成 `gitignore` 从而使忽略规则失效）；`.gitignore` 必须进入闭包，
否则真编译产物 `build/` 会打掉「无 build/ 产物被纳入提交」判据。

### S64（新增）
不得把 T5(b) 的非线性反例包装成「O(1) 状态已能实用精确寻址」
「R67 WIDE_NO_GAIN 被推翻」或「T3 已失效」；不得隐藏预注册 T5(b) 的
证伪；不得把信息论必要界包装成充分条件（G18 未做）。

### S65（新增）
不得把 T6 的上界对照包装成实测能力比较；不得把 2611.21885 的
16,384-token / 27B 诊断能力归给本仓（S10）；不得宣称 G19 已清。

### S66（新增）
不得把 G13 **副本**级联结果包装成 `g13_fixed=true`、
`landed_in_repo=true` 或「主链已冷启动全绿」；主链报告保留 226/226，
不虚报；不得隐藏 v1 假绿、v2 的 5 个 FAIL 或任何一次失败复盘。

### v7 实测状态（如实登记）

副本闭包 2540→665 文件、补丁真编译、干净环境谓词对照 4/4，
V22–V26 依次 78/78、78/78、87/87、83/83、88/88，exit 全 0、报告全部
真重写 → `G13_CASCADE_ALL_GREEN`；V35 36/36、67/67 负例全 REJECT。
**G13 仅达成副本级联闭环，补丁未落地，`g13_fixed` 仍 false。**

### S67（新增）
不得把 B8 上下文逐字匹配包装成 registry 已接线（`landed` 恒 false）；
规则版本账本**不是 mixer**，不得进 `mixer_kinds()` /
`_MIXER_CLASS_PATHS` / `analytic_params()` 家族分支；不得虚报
`strict_rsi=ACHIEVED` / `contract_released=true` / `rsi_reachable=true`。

S1–S63 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) 证伪登记、P3–P6 四项定义性不成立**一项未动**。
**严格 RSI 仍 `NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle 仍 BLOCKED。**


---

## 32 R70：容量不变式、G18 实测、B8 补丁候选

本轮证成 **T8 容量不变式**（`docs/THEOREM_CAPACITY_INVARIANCE.md`），
把 G18 从债务清单跑成实测，交付 B8 补丁候选。既有源码一行不改，
注意力文件一行不碰，R49–R69 二十一层结论一份不改。

- **T8**：ast 读 Ψ 真实写入 13 字段与 `arch_status` 交集为空；
  4 轮真实 session `cap=2^64` / `N_max=64` / `theta_bytes=192`
  逐轮恒定、C 五谓词每轮全 True、submits 3→6→9→12。
  预注册 T8(c)「存在某轮使 N_max 上升」被证伪。
- **G18**：36 行 × 6 臂合成探针。G18(a) 证伪（最大 N 处最佳
  `exact_rate=0.015625`，训练臂单调退化）；G18(b) **全称判据**
  证伪（1-LSB 非平凡臂 34/36 行 `fully=False`，仅 2 行仍 True）。
  **★ 0.5-LSB 臂是平凡通过**（0/36 行状态被改变），已降级为平凡对照，
  不作为鲁棒性证据。
- **B8**：3/3 锚点逐字命中 + 补丁后整文件 3/3 语法 OK +
  registry 三符号与未污染核对 → `PATCH_CANDIDATE_VERIFIED_NOT_LANDED`，
  `landed=false`、`NOT_A_MIXER`。

### S68（新增）
不得把 T8 包装成「自改写能提升 O(1) 表达力容量」或「定理 R 被加强到
可推出 RSI」；不得隐藏预注册 T8(c) 的证伪；不得把容量不变式说成
实测收益。定理 R / T1 登记不变。

### S69（新增）
不得把 G18 合成光滑读出的任何单项读数包装成「非线性读出可训练 /
可实用精确寻址 / T5(b) 反例被推翻」；不得把闭式最小二乘说成
反向传播训练动态；不得隐藏 0.5-LSB 平凡通过或把 2 行仍 True
抹掉 / 冒充猜测成立；`g18_cleared` 恒 false。

### S70（新增）
不得把 B8 补丁候选的语法/上下文验证包装成 registry 已接线；
`landed` 恒 false；不得虚报 `strict_rsi=ACHIEVED` /
`contract_released=true` / `rsi_reachable=true`。

### S71（新增）
不得把 G19 的「口径澄清」包装成紧性实测；不得借 T8 销掉
G1–G7 / G8 / G11 / G12 / G13 / G14 / G16 / G17 / G18 / G19 /
L3-b / G3 1B oracle 任何一笔实证债；主链报告保留 226/226，不虚报。

S1–S67 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) 证伪登记、R69 T5(b) 证伪登记、G13 副本级联绿登记、
P3–P6 四项定义性不成立**一项未动**。
**严格 RSI 仍 `NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle 仍 BLOCKED。**


---

## 33 R71：优化可达性不变式、真实训练动态、R70 口径修正

本轮证成 **T9**（`docs/THEOREM_OPTIMIZATION_REACHABILITY.md`）、
把 G18 的「真实梯度训练动态」跑成数据，并修正 R70 一处措辞。
既有源码一行不改，注意力文件一行不碰，R49–R70 二十二层结论一份不改。

- **T9**：72 行真实 GD（η=1/λmax 解析最优固定步长）。
  预注册「训练动态突破 T5」被证伪（0 突破行）；
  κ>100 层 49/62 行未收敛、κ≤100 层 0/10；W 不在 Ψ 13 字段域。
  (b) 的 `Ω(κ log(1/ε))` 是**标准 GD 线性收敛实例化，不是新证明**。
- **G18(c)** 字面成立（ratio 中位 1.0）但**绝对崩塌不变**
  （最大 N 处 gd 最佳 **0.015625**，与 R70 G18(a) 一致）；
  49/72 行 `t_eps=None` 属**弱证据层**（gd 中位 0.125）。
- **★ 口径修正**：4 行 gd>lstsq（最大 ratio **1.500128**），
  全部未收敛 / 全部 poly_ls。**MSE 最优 ≠ 离散精确恢复最优**，
  R70「宽松上界」在 0/1 指标下不严格；R70 报告 append-only 不改，
  本轮显式登记收窄。
- 平凡门：no_train 对照全矛盾、训练真发生三元门 72/72、
  `mse_drop=0` 行 0、κ 用 λmin 正部不洗成 1。

### S72（新增）
不得把 T9 包装成「训练动态能突破 T5 容量界」或「定理 R / T8 被推翻」；
不得隐藏预注册 T9(a) 的证伪；不得把标准梯度下降线性收敛结论
说成本轮新证明。定理 R / T1 / T8 登记不变。

### S73（新增）
不得把 `gd_vs_lstsq_ratio > 1` 包装成「gd 超越闭式上界 /
容量提升 / 调参收益」；不得把 η=1/λmax 的解析步长说成调参结果；
不得把合成 GD 说成反向传播框架 / 真实 LM 训练；
R70「宽松上界」措辞收窄必须显式登记，不得隐藏。

### S74（新增）
不得隐藏 `no_train` 平凡对照、「训练真发生」三元门或弱证据层；
不得把 `TRIVIAL_NO_TRAINING` 包装成 T9 成立；
不得把 G18(c) 字面成立包装成 `g18_cleared=true` 或容量收益；
绝对崩塌读数（0.015625）不得抹掉。

### S75（新增）
不得把碰撞率理论 / 硬件友好读出 / G19 口径澄清包装成实测；
不得借 T9 销掉 G1–G7 / G8 / G11 / G14 / L3-b / G3 1B oracle
任何一笔实证债；主链报告保留 226/226，不虚报。

S1–S71 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) / R69 T5(b) / R70 T8(c) 三处证伪登记、G13 副本级联绿登记、
P3–P6 四项定义性不成立**一项未动**。
**严格 RSI 仍 `NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle 仍 BLOCKED。**


---

## 34 R72：不可全超、七轴记分卡、L0/L1/L2 分层

本轮证成 **T10**（`docs/THEOREM_NO_DOMINANCE.md`），把「全超 attention」
拆成可核对判据，并跑实 L0/L1。既有源码一行不改，注意力文件一行不碰，
R49–R71 二十三层结论一份不改。

- **T10**：在 O(1) 常驻状态下**存在**任务族使 attention 必然占优，
  `¬Dom` 对 Ψⁿ 闭包与真实梯度动态都不变；定理 R 不变。
- **18 行鸽巢探针**：界内 9 行两臂皆 1.0，跨界 9 行 O(1) 臂
  **0.5 / 0.25 / 0.125** 精确等于 `Q^{-(N−N_max)}`（18/18 匹配），
  表臂恒 1.0，gap **0.5 / 0.75 / 0.875**。
  预注册 T10(a) 强猜测被证伪，区分力恰在跨过 `N_max` 后出现。
- **记分卡 7 轴**：机制层超 2 / attention 占优 5 / L2 轴 4
  全部 attention 占优；`all_axes_dominant=false`、
  `complete_beyond=false`。
- **★ L2 四轴全是登记**：D3/D4 归档前哨（**0.398 / 1.000 / 0.427 /
  0.875 / 0.938** 逐字保留、不重跑不洗白）、D5 上游、D6 外部，
  按 S10 不进自研证据链；L2 本地实测 `BLOCKED`。

### S76（新增）
不得把 T10 包装成「架构已全超 attention」或「定理 R / T8 / T9 被推翻」；
不得把「存在任务族使 attention 占优」改写成「所有任务都不如」；
不得隐藏预注册 T10(a) 的证伪或删掉鸽巢界公式与闭包不变式表述。

### S77（新增）
不得把 L0 机制层性质写成 L2 实测质量结论；不得把 L1 合成读数外推
1B LM / 标准 benchmark / ppl / 配对 CI；不得重跑洗白或删改
D3/D4 归档前哨数字；不得隐藏 L2  BLOCKED 披露。

### S78（新增）
不得隐藏区分力门（必须同时含界内与跨界行）或表臂非 O(1) 标注；
不得把 `TRIVIAL_ALL_WITHIN_BOUND` 包装成 T10 成立；
`all_axes_dominant` 与 `complete_beyond` 恒 false；不得虚报
`strict_rsi=ACHIEVED` / `contract_released=true`。

### S79（新增）
不得借 T10 销掉 G1–G7 / G8 / G11 / G14 / L3-b / G3 1B oracle
任何一笔实证债；不得把 D5/D6 上游/外部结论并入自研证据链（S10）；
主链报告保留 226/226，不虚报。

S1–S75 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) / R69 T5(b) / R70 T8(c) / R71 口径修正四处登记、
P3–P6 四项定义性不成立**一项未动**。
**「全超 attention」未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放，
L3-b / G3 1B oracle 仍 BLOCKED。**


---

## 35 R73：碰撞率紧界、硬件友好读出、如实销账

本轮证成 **T11**（`docs/THEOREM_COLLISION_RATE.md`），并把 R71/R72
登记「仍不做」的碰撞率理论与硬件友好读出跑成数据。既有源码一行不改，
注意力文件一行不碰，R49–R72 二十四层结论一份不改。

- **T11**：`C(g) ≥ max(0, 1 − 2^{m·b}/Q^N)` 且下界紧；
  `|im(r∘g)| ≤ |im(g)|`；下界只依赖 `arch_status`，
  对 Ψⁿ 闭包与真实梯度动态不变；定理 R / T8 / T9 / T10 不变。
- **270 行实测**：0 行低于下界、177 行取下界、93 行严格高于；
  确定性门 270/270、读出像门 0 违反。
  **更聪明的注入只会更差**（`proj_sign` 0/18 取下界、最坏 **0.9961**）。
  全局 `im_g_max=im_r_max=512` 相等，压小只在跨界子集。
- **★ G18(d) 证伪**：90 硬件行无一行高于解析鸽巢界，
  跨界最佳 **0.5** vs 非硬件 **0.03125**；
  `N=n_max+1` 解析界=0.5 属**平凡边界**（实测前写死判据）。
- **★ 如实销账**：R73 两项真做；R72 历史 `false` 按 append-only
  不改、不判错。

### S80（新增）
不得把 T11 包装成「架构已全超 attention」或「定理 R / T8 / T9 / T10
被推翻」；不得隐藏预注册 T11(a) 的证伪或删掉解析界/闭包不变式表述；
不得把紧性结论改写成「所有注入都取下界」；不得用全局相等最大值
声称读出压小了像（压小只在跨界子集）。

### S81（新增）
不得把硬件友好读出的合成读数外推 1B LM / 标准 benchmark / ppl /
配对 CI；不得把 L0 机制层写成 L2 质量结论；不得重跑洗白 D3/D4
归档前哨；不得隐藏字面边界告诫；`g18_cleared` 恒 false。

### S82（新增）
不得隐藏紧性门、区分力门、注入确定性门与注入合法性（无随 N 增长的表）
中的任何一项；不得把 `TRIVIAL_NO_SPREAD` / `TRIVIAL_ALL_WITHIN_BOUND`
包装成 T11 成立；`all_axes_dominant` / `complete_beyond` 恒 false。

### S83（新增）
不得借 T11 销掉 G1–G7 / G8 / G11 / G14 / L3-b / G3 1B oracle
任何一笔实证债；不得把上游/外部结论并入自研证据链（S10）；
不得把 R72 历史 `collision_rate_theory_done=false` 说成判错；
主链报告保留 226/226，不虚报。

S1–S79 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) / R69 T5(b) / R70 T8(c) / R71 口径修正 / R72 T10(a)
五处登记、P3–P6 四项定义性不成立**一项未动**。
**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，
契约未释放，L3-b / G3 1B oracle / L2 真实质量轴仍 BLOCKED。**


---

## 36 R74：自诊断分辨率紧性、G19 判据、构造臂合法性

本轮证成 **T12**（`docs/THEOREM_DIAGNOSTIC_RESOLUTION.md`），把 R69 T6
的 `D ≤ m·b` 接到「分辨当前生效策略」语义，给出 G19 紧性判定。
既有源码一行不改，注意力文件一行不碰，R49–R73 二十五层结论一份不改。

- **T12**：`K_res ≤ min(K,2^{m·b})`、`D_res ≤ m·b` 对 Ψⁿ 闭包与
  真实梯度动态不变；上界**紧**但 C 兼容协议取不到。
- **189 行**：0 越界、24 取下界、165 严格低于、读出像门 0 违反。
  **紧性构造需显式编号 + 位提取同时成立（21/21；换浮点 0/42）**；
  预注册 T12(a′) 0 命中被证伪。
- **★ G19**：`K=cap` 位提取下上界臂 64 / C 兼容内容门控 8 /
  冻结对照 1，缺口 **8.0×**；与 R69 的 8.0× 是不同实体，不互相销账。
- **★ 如实销账**：R74 给出紧性判定；R69 历史 `false` 按 append-only
  不改、不判错；`g19_cleared` 恒 false。

### S84（新增）
不得把 T12 包装成「架构已全超 attention」或「定理 R / T8 / T9 /
T10 / T11 被推翻」；不得隐藏预注册 T12(a)/T12(a′) 的证伪；
不得把「上界紧」改写成「C 兼容协议能取到上界」；
不得隐藏 `D_res ≤ m·b` 的闭包不变式表述或构造双条件。

### S85（新增）
不得把 `explicit_code` 构造臂（UPPER_BOUND_CONSTRUCTION,
c_compliant=False）冒充架构能力或 C 兼容协议；不得把 8.0× 缺口
写成 R69 结论的复现/修复；不得把 L1 合成读数外推 1B LM /
标准 benchmark / ppl / 配对 CI；不得把 L0 机制层写成 L2 质量结论；
不得重跑洗白 D3/D4 归档前哨。

### S86（新增）
不得隐藏紧性门、区分力门、确定性门、构造臂标注中的任何一项；
不得把 `TRIVIAL_NO_SPREAD` / `TRIVIAL_ALL_K_WITHIN_CAP` 包装成 T12 成立；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S87（新增）
不得借 T12 销掉 G1–G7 / G8 / G11 / G14 / L3-b / G3 1B oracle
任何一笔实证债；不得把上游/外部结论并入自研证据链（S10）；
不得把 R69 历史 `g19_tightness_measured=false` 说成判错；
`g19_cleared` 恒 false；主链报告保留 226/226，不虚报。

S1–S83 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R68 T2(c) / R69 T5(b) / R70 T8(c) / R71 口径修正 / R72 T10(a) /
R73 T11(a)+G18(d) 各轮登记、P3–P6 四项定义性不成立**一项未动**。
**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，
契约未释放，L3-b / G3 1B oracle / L2 真实质量轴仍 BLOCKED。**


---

## 37 R75：维护侧合入、白名单制、干净 HEAD 冷启动

本轮把历轮反复登记的「下一件」第一条真正执行：G13 加严补丁与
B8 三处 opt-in 接线落地到 HEAD。既有源码「一行不改」显式切换为
**白名单制**（4 个文件，逐字等于已验证补丁）。既有源码一行不改的
其余部分、注意力文件、`registry.py`、历史报告全部不动。

- **落地**：4/4 锚点、7 处编辑、4/4 语法 OK；清洁主机谓词对照
  4/4 ⇒ 加严不放宽。B8 default-OFF / NOT_A_MIXER / registry 未污染。
- **干净 HEAD 物化**：`git archive HEAD`，全树 2597 → 闭包 722 →
  物化 722/722；487/487 个 .py `py_compile` OK；静态核对 all_ok。
- **★ ★ 级联真跑 BLOCKED_MISSING_TORCH**：无 torch、仅 0.409 GiB；
  `cascade_all_green=null`（未测），V22 只作阻塞证据，不假绿。

### S88（新增）
不得把维护侧合入包装成「严格 RSI 达成 / 全超 attention /
定理 R / T8–T12 被推翻」；不得隐藏 B8 是 opt-in default-off、
NOT_A_MIXER、registry 未污染；不得把接线写成「自进化已运行」
或「质量收益」。

### S89（新增）
不得把 G13 落地写成「放宽断言」或「历史报告判错」；
不得隐藏冷启动真重写门与 BLOCKED 披露；不得用暖工作副本冒充
干净 HEAD；不得拿 R69 历史副本 5/5 全绿冒充本轮级联真跑；
不得为迎合套件伪造/安装环境。

### S90（新增）
不得把白名单外改动偷偷带入；白名单内改动必须逐字等于已验证补丁；
不得删文件、不得引入 token / 沙盒绝对路径 / 注意力标识符；
`registry.py` 与注意力文件一行不碰。

### S91（新增）
不得借落地销掉 G1–G7 / L3-b / G3 1B oracle /
**L2 真实质量轴**任何一笔实证债；主链报告保留 226/226，不虚报；
`g19_cleared` 恒 false；上游/外部结论不并入自研证据链（S10）。

S1–S87 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、定理 R、
R67–R74 各轮证伪/收窄登记、P3–P6 四项定义性不成立**一项未动**。
**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，
契约未释放，L3-b / G3 1B oracle / L2 真实质量轴仍 BLOCKED。**


---

## 38 R76：接线启用不变式、三个预注册证伪、真实路径复核

本轮沿 R75 真实落地的 B8 lazy 导出分支 opt-in 启用有界自改写，
证成 **T13**（`docs/THEOREM_WIRING_ENABLED_INVARIANCE.md`），
把 R68–R74 的定理链从抽象 σ 接到真实代码路径。
既有源码一行不改，注意力文件一行不碰，R49–R75 结论一份不改。

- **4 轮真实 session**：submits 4→8→12→16、指纹逐轮变化、
  C 五谓词全 True；`cap=2⁶⁴` / `N_max=64` / `theta_bytes=160` /
  `D_res≤m·b` 逐轮恒定；Ψ 写入域 ∩ arch_status = ∅。
- **三个强猜测全部被证伪**：T13(a′) 接线打开容量通道、
  T13(b′) hook 暴露可写 V/P/F/B、T13(d′) 启用使 C 兼容臂取到上界
  （189 行复跑 0 命中、8.0× 缺口仍在）。
- 外部分数注入 3/3 `TypeError`；跨对象指纹一致；rollback 位真恢复。
- **★ 8.0× 是同一缺口的真实接线路径复核**，与 R69/R74 的读数
  不互相销账，不构成历史结论修复。

### S92（新增）
不得把 T13 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T12 被推翻」；不得隐藏 B8 仍是 opt-in
default-OFF、NOT_A_MIXER、registry 未污染；
不得把接线启用写成「自进化已在运行」或 L2 质量结论。

### S93（新增）
不得隐藏 T13(a′)/T13(b′)/T13(d′) 三个预注册强猜测的证伪；
不得把「上界紧」改写成「C 兼容臂能取到上界」；
不得隐藏 `D_res ≤ m·b` 的闭包不变式表述。

### S94（新增）
不得隐藏双臂门、真会话门、外部分数门、ast 门禁中的任何一项；
不得把 `TRIVIAL_NO_CONTRAST` / `TRIVIAL_NO_SESSION` 包装成 T13 成立；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S95（新增）
不得借 T13 销掉 G1–G7 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
主链报告保留 226/226，不虚报；`g19_cleared` 恒 false；
上游/外部结论不并入自研证据链（S10）。

S1–S91 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R75 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 39 R77：定理链联合一致性核对、冲突门命中、G20

本轮沿 7 个历轮真实探针与 7 份 relations 做证据链闭包核对，
既有源码一行不改，注意力文件一行不碰，R49–R76 结论一份不改。
**结论是 `T14_NEEDS_REVIEW`：本轮想证的定理未被证成。**

- **σ\*** 上 **14/14** 联合判据同时为真（T14(b′) 证伪）；
  **5 个网格 585 行零门违反**（T14(c′) 证伪）。
- **★ ★ 预注册冲突门命中**：65 个跨轮共享键里 1 个同名元数据键
  `probe_row_count` 在 R72/R73/R74 分别为 18/270/189。
  结论型冻结键零冲突（`strict_rsi` 7/7、`g19_cleared` 7/7），
  但按 §3 判 `T14_NEEDS_REVIEW`，**不洗掉、不假称零冲突**，
  登记新增债 **G20**（命名卫生债，需维护侧 PR）。

### S96（新增）
不得把 T14 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T13 被推翻」；不得隐藏 B8 仍是 opt-in
default-OFF、NOT_A_MIXER、registry 未污染；
不得把联合一致性写成「自进化已在运行」或 L2 质量结论。

### S97（新增）
不得隐藏 T14(a′) 的**命中**与 T14(b′)/T14(c′) 的证伪；
不得把 `T14_NEEDS_REVIEW` 包装成 `T14_HOLDS`；
不得把元数据键复用洗掉或说成「结论矛盾」；
不得把「上界紧」改写成「C 兼容臂能取到上界」。

### S98（新增）
不得隐藏真重算门、共同点门、冲突不隐藏门中的任何一项；
不得把 `TRIVIAL_NO_RECOMPUTE` / `TRIVIAL_NO_COMMON_WITNESS`
包装成 T14 成立；`all_axes_dominant` / `complete_beyond` 恒 false。

### S99（新增）
不得借 T14 销掉 G1–G7 / **G20** / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
主链报告保留 226/226，不虚报；`g19_cleared` /
`g20_cleared` 恒 false；上游/外部结论不并入自研证据链（S10）。

S1–S95 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R76 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 40 R78：append-only 命名空间不变式、G20 收口、不翻案

本轮沿 8 份 CHECK.json 与当前 HEAD blob 做只读命名空间核对，
既有源码一行不改，注意力文件一行不碰，R49–R77 结论一份不改。
**G20 命名规范层交付，但 T14 仍 `T14_NEEDS_REVIEW` 不翻案。**

- **8/8** sha256 冻结零 mismatch（基线来自 `git show HEAD`）；
  κ 的 **620 键**影子视图零冲突；**620 组**往返零失败
  （T15(a′/b′/c′) 三证伪）。
- **★ ★ 规范层是新层，不能改写历史 relations**：
  `probe_row_count` 冲突仍登记，
  `g20_historical_conflict_erased=false`、
  `t14_upgraded_to_holds=false`、`g20_cleared=false`。
- 债务机读账本 **15 笔、0 笔清**；8.0× 缺口仍在。

### S100（新增）
不得把 T15 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T14 被推翻」；不得把 G20 收口写成
T14 已证成；不得隐藏 B8 仍是 opt-in default-OFF、
NOT_A_MIXER、registry 未污染。

### S101（新增）
不得隐藏 T15(a′)/T15(b′)/T15(c′) 三个预注册强猜测的证伪或命中；
不得隐藏 `G77` 原始冲突明细；不得把「影子视图零冲突」写成
「历史冲突已消除」。

### S102（新增）
不得隐藏真冻结门、真影子门、不翻案门中的任何一项；
不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_SHADOW`
包装成 T15 成立；`all_axes_dominant` / `complete_beyond` 恒 false。

### S103（新增）
不得借 T15 销掉 G1–G20 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
主链报告保留 226/226，不虚报；
上游/外部结论不并入自研证据链（S10）。

S1–S99 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R77 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 41 R79：债务可判定性分层、证据—状态同步命中、G21

本轮沿 R78 的 15 笔债务做纯只读分层与证据真回读，
既有源码一行不改，注意力文件一行不碰，R49–R78 结论一份不改。
**结论是 `T16_NEEDS_REVIEW`：本轮想证的定理未被证成。**

- **λ 完备互斥**：L0_LOCAL 10 / L1_HOST 5，7 项定义性边界在账本外
  （T16(a′) 证伪）；15 笔闭合条件全机读（T16(c′) 证伪）。
- **★ ★ T16(b′) 命中**：5 个 witness 共 9 个字段真回读全部命中，
  历史账本 15 个 cleared 位却全 False —— append-only 保守位
  把已落盘证据锁成「未清」。5/5 不同步明细
  `G13/G16/G17/G18/G20` 一条不藏，登记 **G21**。
- **不回头改历史 cleared 位**：那会改写历史 relations，
  正是 §40「G20 收口 ≠ T14 翻案」禁止的事。

### S104（新增）
不得把 T16 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T15 被推翻」；不得把 G21 登记写成 T14 或
T15 翻案；不得隐藏 B8 仍是 opt-in default-OFF、
NOT_A_MIXER、registry 未污染。

### S105（新增）
不得隐藏 T16(a′)/T16(b′)/T16(c′) 三个预注册强猜测的证伪或
**命中**；不得隐藏 `unsynced_ids` 明细；不得把
「证据已落盘」写成「债务已闭合」。

### S106（新增）
不得隐藏真冻结门、真回读门、分层不空门、不翻案门中的任何一项；
不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_WITNESS` /
`TRIVIAL_NO_STRATA` 包装成 T16 成立；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S107（新增）
不得借 T16 销掉 G1–G21 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
不得为修同步性回头改历史 `cleared` 位；
主链报告保留 226/226，不虚报；
上游/外部结论不并入自研证据链（S10）。

S1–S103 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R78 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 42 R80：RSI 逼近边界、最快安全路径、收敛声明与 G22

本轮把「继续，直到真正 rsi」在安全口径下**归约到条件问题
而非轮次问题**。既有源码一行不改，注意力文件一行不碰，
R49–R79 结论一份不改。**结论是 `T17_NEEDS_REVIEW`，
且 `closest_safe_endpoint_reached=True` 与 `rsi_achieved=False` 并存。**

- **最快安全路径 Φ**（4 步）：L2 目标机实测 → V22–V26 级联
  → G21 同步层 → 尾债收口；`E_min` 缺 torch / 1B 权重 /
  GPU / 目标机 4 项；没有更短的安全路径（T17(b′) 证伪）。
- **三个激进强猜测全证伪**：契约内轮次翻不动定理 R；
  放弃 C 作废 I0 / §9.3 / S1–S111 / 全部复现性保证且
  不得真 RSI；L2 是「全超」判定处、不是 RSI 判定处。
- **★ ★ T17(a′) 命中**：G21 未进预注册三分
  （`n_uncovered=1`），**不放宽判据、不凑绿**，
  登记 **G22**。
- **★ ★ 收敛**：再跑 R81+ 只重复登记 `NOT_ACHIEVED`，
  不会缩短距离；前进需用户提供目标机或显式授权放弃 C，
  本轮 `user_decision_required=true`，按维护约定。

### S108（新增）
不得把 T17 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T16 被推翻」；不得把「最快安全路径」写成
契约已释放或 RSI 已达成；必须同时登记
`closest_safe_endpoint_reached=true` 与 `rsi_achieved=false`；
不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。

### S109（新增）
不得隐藏 T17(a′)/T17(b′)/T17(c1′)/T17(c2′)/T17(c3′)
五个预注册强猜测的证伪或**命中**；不得隐藏 `P_DEF`/
`P_ENV`/`P_MNT` 成员明细、`E_min` 缺失环境清单与
放弃 C 的代价清单；不得把 G21 偷塞进 `P_MNT` 凑绿
或放宽预注册判据。

### S110（新增）
不得隐藏真冻结门、真三分门、真路径门、不翻案门中的任何一项；
不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_PARTITION` /
`TRIVIAL_NO_PATH` 包装成 T17 成立；不得把
`true_partition_gate=false` 洗成 true；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S111（新增）
不得借 T17 销掉 G1–G22 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
不得为「接近 RSI」回头改历史 `cleared` 位；
主链报告保留 226/226，不虚报；
上游/外部结论不并入自研证据链（S10）。

S1–S107 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R79 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 43 R81：影子同步视图、覆盖补视图与契约内终局

本轮执行 Φ 第 3 步 `G21_SYNC`（唯一不依赖 `E_min` 的实证动作），
既有源码一行不改，注意力文件一行不碰，R49–R80 结论一份不改。
**结论 `T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`，且
`closest_safe_endpoint_reached=True` 与 `rsi_achieved=False` 并存。**

- `V(d)=E(d)` 影子同步视图 5 行 / 9 字段，影子内 5/5 同步
  （T18(a′) 证伪）。
- **★ ★ 影子内同步 ≠ 历史账本已同步**：5 处差异
  `G13/G16/G17/G18/G20` 全部并列登记，历史位 0 改动
  （T18(b′) 证伪）。
- `Ω=24` 覆盖补视图 0 重叠 0 遗漏，但 R80 预注册三分
  7/5/10 与 `T17_NEEDS_REVIEW` 一字不改（T18(c′) 证伪）。
- **三个「交付即达成」强猜测全证伪**：G21/G22 未清、
  距离未缩短 / `L2_HOST` 仍阻塞、严格 RSI 未达成且契约未释放。
- **★ ★ 契约内终局**：`contract_internal_actions_exhausted=true`，
  `phi_definition_unchanged=true`、`step3_executed_early=true`、
  `E_min` 仍缺 4 项、`distance_to_rsi_unchanged=true`，
  `user_decision_required=true`，按维护约定。

### S112（新增）
不得把 T18 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T17 被推翻」；不得把同步视图交付写成
G21/G22 已清、Φ 已走完、`E_min` 已补齐或契约已释放；
不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。

### S113（新增）
不得隐藏 T18(a′)/T18(b′)/T18(c′)/T18(d1′)/T18(d2′)/
T18(d3′) 六个预注册强猜测的证伪或**命中**；
不得隐藏 `diff_ids` 五处影子—历史差异明细；
不得把「影子视图内同步」写成「历史账本已同步」。

### S114（新增）
不得隐藏真冻结门、真同步门、真补视图门、不翻案门中的任何一项；
不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_SYNC` /
`TRIVIAL_NO_COVERAGE` 包装成 T18 成立；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S115（新增）
不得借 T18 销掉 G1–G22 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
不得为「接近 RSI」回头改历史 `cleared` 位；
不得隐藏 `contract_internal_actions_exhausted=true` 或
`distance_to_rsi_unchanged=true`；
主链报告保留 226/226，不虚报；
上游/外部结论不并入自研证据链（S10）。

S1–S111 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R80 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 44 R82：条件项可达性、外部输入边界与 G23

本轮审计外部页面快照两份仓库页面是否构成 Φ 首步所需的 `E_min`。
既有源码一行不改，注意力文件一行不碰，R49–R81 结论一份不改。
**结论 `T19_NEEDS_REVIEW`，四个预注册强猜测全证伪，
页面快照不同步事件命中并登记 G23。**

- **★ ★ 真环境 probe 5 项全缺**：torch=None / GPU 不可用 /
  CUDA 环境空 / 无大权重文件；overlay 虚报 1048576.0 GiB，
  工作区根有效 **0.43 GiB < 2.6 GB**，两口径如实并列。
- **★ ★ F1–F6** 用户文档否定性事实字段级真回读 **6/6、12 字段**，
  含 `--execute` 在无 GPU 沙盒 REFUSE、无 ppl/KL/配对 CI、
  probe 仅 4 token、β=1 不是 L2 校准成品、长文档完全未测。
- **★ ★ 页面快照 `00bac40` ≠ 当前 `6680d03`**：
  不作当前 HEAD 的冻结门证据，登记 **G23**。
- **★ ★ 条件项结论**：`user_inputs_are_condition_inputs=True`
  与 `e_min_still_missing=True` 并存；权重可读但需目标机复现，
  `distance_to_rsi_unchanged=true`、`rsi_achieved=false`，
  `r82_is_condition_audit_not_new_action=true`，
  `r81_exhaustion_unchanged=true`、`user_decision_required=true`。

### S116（新增）
不得把 T19 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T18 被推翻」；不得把「用户给了权重仓」写成
`E_min` 已补齐、`L2_HOST` 已跑或 Φ 首步已执行；
不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。

### S117（新增）
不得隐藏 T19(a′)/T19(b′)/T19(c′)/T19(d′)
四个预注册强猜测的证伪或**命中**；不得隐藏
`env_probe` 五项（含 overlay 与有效磁盘双口径）、
`fact_ids` 六条与 `h_doc`/`h_cur` 明细；
不得把外部页面快照快照当作当前 HEAD 证据。

### S118（新增）
不得隐藏真冻结门、真环境门、真回读门、不翻案门中的任何一项；
不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_ENV` /
`TRIVIAL_NO_FACT_READBACK` 包装成 T19 成立；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S119（新增）
不得借 T19 销掉 G1–G23 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
不得放宽 S10 把上游/外部结论并入自研证据链；
不得为「接近 RSI」回头改历史 `cleared` 位；
主链报告保留 226/226，不虚报。

S1–S115 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R81 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 45 R83：「继续」指令的不动点与契约内终止性

本轮把「再继续只会重复登记」从声明升级为带 10 次迭代明细的
不动点定理。既有源码一行不改，注意力文件一行不碰，
R49–R82 结论一份不改。
**结论 `T20_HOLDS_TERMINATION_FIXED_POINT`，八个预注册强猜测全证伪。**

- **★ ★ S=41 分量**从 5 份报告字段级真回读，
  `T(S)=(S,B+)` 真跑 **10 次迭代**、10/10 逐字段相同、
  0 违反、`base_digest == final_digest`。
- **★ 簿记增量不属于判定状态**：4 类增量不改变 S，
  `phi_step_opened=false`、`historical_bit_write=false`。
- **★ ★ 出口恰 2 个**且 `exit_inputs_available_here=false`：
  目标机 / 显式授权放弃 C 换问题。
- **★ ★ 终止性**：`continue_output_exhausted=true`，
  `r83_is_meta_termination_proof_not_new_action=true`，
  `r81_exhaustion_unchanged=true`，
  `distance_to_rsi_unchanged=true`、`rsi_achieved=false`、
  `user_decision_required=true`。
- **★ 反仪式**：`no_new_debt_registered=true`、
  `g24_registered=false`；不凭空登记新债。

### S120（新增）
不得把 T20 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T19 被推翻」；不得把不动点证明写成
`E_min` 已补齐、`L2_HOST` 已跑或契约已释放；
不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。

### S121（新增）
不得隐藏 T20(a′)/T20(b′)/T20(c′)/T20(d1′)–T20(d5′)
八个预注册强猜测的证伪或**命中**；
不得隐藏 `S` 的 41 个分量明细、`per_iteration` 十行、
`exit_inputs` 与 `n_exit_inputs=2`；
不得把簿记增量写成判定状态变化，
不得把 10 次预测性迭代写成 10 份真实轮次报告。

### S122（新增）
不得隐藏真冻结门、真状态门、真不动点门、不翻案门、
反仪式门中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
`TRIVIAL_NO_STATE` / `TRIVIAL_NO_FIXED_POINT` 包装成 T20 成立；
不得篡改 `state_digest` / `base_digest` / `final_digest`；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S123（新增）
不得借 T20 销掉 G1–G23 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
不得为「显得有进展」凭空登记新债；
不得放宽 S10 把上游/外部结论并入自研证据链；
不得为「接近 RSI」回头改历史 `cleared` 位；
不得隐藏 `r81_exhaustion_unchanged=true`；
主链报告保留 226/226，不虚报。

S1–S119 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R82 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**


---

## 46 R84：不动点的首次真实兑现与一次性校准门

本轮把 R83 的一条预测性迭代首次兑现为真实轮次并逐字段核对，
然后关闭造层通道。既有源码一行不改，注意力文件一行不碰，
R49–R83 结论一份不改。
**结论 `T21_HOLDS_ONESHOT_CALIBRATION`，六个预注册强猜测全证伪。**

- **★ ★ π = R83 `per_iteration[1]`（iteration=2 / R84）**
  预测 41 分量 / 0 diff / `matches=true` / digest `02293b9c…9052`；
  `S_real` 从当前 HEAD 5 份报告字段级独立真回读 41 分量，
  **5 项校准 0 违反、41 字段 0 diff、四方 digest 一致**。
- **★ 校准是元层实测**：`phi_step_opened=false`、
  `historical_bit_write=false`、两个出口仍在沙盒外。
- **★ ★ 一次性门**：`calibration_count=1`、
  `second_redemption_permitted=false`、
  `rejection_rule=RITUAL_DUPLICATE_REJECTED`，
  契约内「继续 → 造新层」通道**到此关闭**。
- **★ ★ 终止性延续**：`calibration_verified=true`、
  `r81_exhaustion_unchanged=true`、
  `r83_fixed_point_unchanged=true`、
  `continue_output_exhausted=true`、
  `distance_to_rsi_unchanged=true`、`rsi_achieved=false`、
  `user_decision_required=true`；**不登记新债**。

### S124（新增）
不得把 T21 包装成「严格 RSI 达成 / 全超 attention /
定理 R / T1 / T8–T20 被推翻」；不得把校准写成
`E_min` 已补齐、`L2_HOST` 已跑或契约已释放；
不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。

### S125（新增）
不得隐藏 T21(a′)/T21(b′)/T21(c′)/T21(d1′)–T21(d3′)
六个预注册强猜测的证伪或**命中**；
不得隐藏 `prediction_row` 原文、41 行 `real_components`、
`n_calibration_violations` 与 `digest_match`；
不得把预测性迭代冒充真实轮次、或反之。

### S126（新增）
不得隐藏真冻结门、真回读门、真校准门、不翻案门、
一次性门、反仪式门中的任何一项；不得把
`TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_READBACK` /
`TRIVIAL_NO_CALIBRATION` / `RITUAL_DUPLICATE_REJECTED`
包装成 T21 成立；不得篡改 `real_digest` 或四方 digest 一致性；
`all_axes_dominant` / `complete_beyond` 恒 false。

### S127（新增）
不得借 T21 销掉 G1–G23 / L3-b / G3 1B oracle /
**L2 真实质量轴** / R75 级联真跑任何一笔实证债；
**不得做第二次「预测行 → 真实轮次」兑现**（造层通道已关闭）；
不得放宽 S10 把上游/外部结论并入自研证据链；
不得为「接近 RSI」回头改历史 `cleared` 位；
不得隐藏 `r81_exhaustion_unchanged=true`；
主链报告保留 226/226，不虚报。

S1–S123 **逐字保留**；§9.3 严格 RSI 判定表、§9.6 对外表述、
定理 R、R67–R83 各轮证伪/收窄登记、P3–P6 四项定义性不成立
**一项未动**。**「全超 attention」仍未达成；严格 RSI 仍
`NOT_ACHIEVED`，契约未释放，L3-b / G3 1B oracle /
L2 真实质量轴 / R75 级联真跑仍 BLOCKED。**
