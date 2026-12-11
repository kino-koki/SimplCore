# R63 契约：跨 5 seed 稳健性 + 发布随机性量化 + 发布回滚可逆性

> 本文件**先于** `scripts/r63_multiseed_rollback_probe.py`、
> `scripts/r63_verifier_entry.py`、`scripts/validate_r63.py`
> 与 `docs/R63_MULTISEED_ROLLBACK_VALIDATION.json` 落盘。
> 用户指令：「继续」（承接 R62「G9 影子门 / router 训练 / 累计结构性损害」）。
> 本轮日期 2026-12-11。R49–R62 十四层报告结论**一份不改**。

## 0 一句话

R62 把 G9 跑实，并在 §24.4 把「**或回滚**」列为联合修复的第三个选项，
但从未验证回滚是否可行；R60–R62 的关键结论也全部建立在 **seed=0 单种子**上。
R63 做三件事：**跨 5 个独立 RNG seed 复现 R62 全部核心关系（5/5 稳健）**；
把 R62 只定性登记的 `PUBLISH_ROUTER_ROW_STOCHASTIC` **量化为下游 CE 方差**
（K=8 独立发布，range 6.531 CE / std 2.022，28 对新行 0 对相同）；
并验证「发布→回滚」的可逆性，抓出 **★ ★ `PUBLISH_NO_NATIVE_UNDO`**：
`UnityModel` **没有原生撤销入口**，`WeightBudget.release` 虽存在却未接线，
漏调它的 5 步手工回滚**参数逐位干净、预算静默泄漏**；
8 轮「发布→不完整回滚」**8/8 每轮 state_dict 都看起来干净，
累计泄漏却单调涨到 1,574,928 参数** —— 只校验参数哈希的审计会被完全骗过。
**严格 RSI 仍 `NOT_ACHIEVED`；定理 R 不变；契约 C 未释放。**

## 1 实验设计（全部在副本上，治理⑪）

沿用 R60/R61/R62：`docs/R60_SPAWN_ROUTER_DESYNC.patch` 只作用于**临时副本**
（`patch --dry-run` → `patch` → `py_compile` →
`spec_from_file_location` 重载为 `simplcore.unity.model`），
**绝不写回仓库**。基座 = R59 迁移产物（合成 GPT-2 风格 state_dict），
主干逐位冻结；`V=1024, D=128, L=2, H=512, lr=1e-2`；
合成 codec `ord(c)%V`；`UnityConfig(num_experts=1, top_k=1)`。

三组独立实验，互不冒充：

### 1.1 组 A：跨 5 seed 稳健性

`seed ∈ {0,1,2,3,4}`，每个 seed 独立重造 state_dict / 基座 / 两个 arm /
17 批数据（分区 tag 与 shift 与 R62 完全相同，**只变 RNG seed**）。
每 seed 跑 8 轮，复现 R62 的 10 条核心关系：

| 关系 | R62（seed=0） | R63 判据 |
|---|---|---|
| `G_orig` 接受数 | 8/8 | **5/5 seed 均为 8** |
| `G_shadow_base` 接受数 | **0/8** | **5/5 seed 均为 0** |
| `G_shadow_current` 接受数 | 8/8 | **5/5 seed 均为 8** |
| `gap_to_base` 全正 | True | **5/5 True** |
| `gap_to_base` 总体扩大 | True | **5/5 True** |
| `oracle_min ≡ cand_ce` | 8/8 | **5/5 True** |
| 方案 B 全改善 | True | **5/5 True** |
| 方案 B 未达 oracle | 8/8 | **5/5 True** |
| Δ² 连续 ≥3 轮加速 | False | **5/5 False** |
| `C[0..8]` 单调下降 | False | **5/5 False** |

★ 跨 seed ≠ 跨任务、≠ 跨真实分布、≠ 跨自然语言。
5 个 seed 共享同一合成 codec 与同一套分区 tag；
只是**权重/专家/router 初始化与训练顺序**不同（S41）。

### 1.2 组 B：发布随机性量化

R62 §2.7 只登记「同一候选发布两次，新增路由行逐位不同」。
R63 在**同一基座、同一已训练候选**下独立发布 **K=8** 次
（每次 `copy.deepcopy` 初始模型，不同 RNG 采样），测：

- 发布后默认 MoE 在 `H_0` 上的 CE 序列；
- `min / max / range / 总体标准差`；
- 8 条新路由行两两逐位相同的对数（共 28 对）。

预期把「路由行随机」翻译成**下游行为方差**，
并给出「发布结果不可复现」的量级。

### 1.3 组 C：发布回滚可逆性

静态审计（只读源码）：

| 检查 | 预期 |
|---|---|
| `UnityModel` 是否有 `rollback` / `remove_expert` / `pop_expert` / `undo` | **全部没有** |
| `WeightBudget` 是否有 `release(n)` | **有**，docstring 明写「模块卸载/回滚时使用」 |

→ 素材存在但**未接线**：发布是单向原生入口，撤销没有任何原生入口。

三个副本对照（探针自己实现回滚协议，不改既有源码）：

- **(a) 5 步不完整回滚**：删 `experts[-1]`、重建 `router.proj`（只 copy 旧行）、
  还原 `router.num_experts` / `router.top_k` / `expert_meta`，**不调用 `release`**。
- **(b) 6 步完整回滚**：(a) + `u._budget.release(cost)`。
- **(c) 8 轮累积**：每轮「发布→(a) 不完整回滚」，记录
  `budget.remaining_total()` 累计泄漏与 `state_dict` 哈希是否逐位回到基线。

`full_state` 校验 = `state_dict` 逐位 + `router.num_experts` +
`router.top_k` + `len(experts)` + `expert_meta` + `_budget.learned_params`。

## 2 ★ 真结果

> 下表为**探索性预跑读数**；最终数值以
> `docs/R63_MULTISEED_ROLLBACK_VALIDATION.json` 为准。
> 验收判据只验**关系**（各 seed 的布尔/计数、K=8 分布关系、
> 回滚可逆性布尔、泄漏单调性），连续量用阈值，不硬编码绝对小数。

### 2.1 ★ 真正面：跨 5 seed 5/5 稳健

| seed | G_orig | G_sb | G_sc | gap全正 | gap扩大 | oracle≡cand | B全改善 | B未达oracle | Δ²加速 | C单调 |
|---|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 1 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 2 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 3 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |
| 4 | 8 | **0** | 8 | ✔ | ✔ | ✔ | ✔ | ✔ | ✘ | ✘ |

R62 的「门基线二分 8/0/8」「累计损害扩大」「oracle≡cand」
「方案 B 部分修复」「无递归加速」**不是 seed=0 的偶然**。
这把 R62 从单种子推广到 5 个独立初始化，
并把 P4「实测无加速」变成 **5/5 seed 一致**。

★ 但**跨 seed 稳健不证明真实泛化**：全部 5 seed 共用同一确定性合成
codec `ord(c)%V` 与同一分区生成式，没有任何开放世界反馈（S41）。
定理 R（`C ⊢ ¬RSI`）是结构性结论、零 `NOT_MEASURED` 依赖，
本轮只补独立实证，**不变、不翻案**。

### 2.2 ★ 真正面：发布随机性量化

同一候选、同一基座，独立发布 K=8 次：

```
CE = [49.158, 47.786, 48.764, 46.558, 51.501, 49.164, 53.090, 51.427]
min = 46.558   max = 53.090   range = 6.531   std = 2.022
8 条新路由行两两逐位相同对数 = 0 / 28
```

R62 只说「新行逐位不同」；R63 量化为**下游默认 MoE CE 约 6.5 CE 的
不可复现波动**（相对裸主干 CE≈37 是 ~18% 量级）。
→ R62 §2.6「门必须用发布后实测 CE 或同步 RNG」的理由更硬：
不是理论洁癖，是**同一输入会得到不同行为**。

### 2.3 ★ ★ 真负面：`PUBLISH_NO_NATIVE_UNDO`（登记 G10）

静态审计：`UnityModel` **无** `rollback` / `remove_expert` /
`pop_expert` / `undo`；`WeightBudget` **有** `release(n)`
（docstring 明写「模块卸载/回滚时使用」）—— **有素材、没接线**。

**(a) 漏调 `release` 的 5 步回滚**：

| 校验 | 结果 |
|---|---|
| `state_dict` 逐位恢复 | **True** |
| `full_state` 逐位恢复 | **False** |
| `budget.remaining_total()` 恢复 | **False**（泄漏 **196,866** 参数 = 一个专家 `num_params()`） |

**(b) 完整 6 步回滚（含 `release`）**：`full_state` 逐位恢复 **True**，
`budget` 恢复 **True** → 回滚**在副本上可行**，但必须 6 步齐全。

**(c) 8 轮「发布 → 不完整回滚」累积**：

```
累计泄漏 = [196866, 393732, 590598, 787464, 984330, 1181196, 1378062, 1574928]
8/8 每轮 state_dict 都逐位『看起来干净』
单调非减 = True，总泄漏 = 1,574,928 参数（占 3B cap 的 0.0525%）
```

**★ ★ 最锋利的一点**：每一轮**参数哈希都逐位回到基线**，
只校验 `state_dict` 的审计会判「回滚干净、无副作用」；
而预算状态已静默泄漏 8 次、无任何异常或警告。
这是**可观测性陷阱**，不是参数损坏。

→ R62 §24.4 把「或回滚」列为 G9 联合修复的第三个选项但从未验证。
R63 的结论是：**回滚可行，但不是免费的、也不是原生的**。
登记为 **G10 工程债**：需提供原生 `remove_expert`（原子完成 6 步），
或至少让「发布后验收失败」路径强制调用 `release`；
本轮**只诊断、给数据、不写回既有源码**。

### 2.4 ★ 真实推理口径仍无递归加速（第三次、且跨种子）

组 A 的 5 个 seed 上，「连续 ≥3 轮 `Δ²>0 且 Δ>0`」判据 **5/5 False**，
`C[0..8]` **5/5 非单调**。P4 **第三次独立实测无加速**。
定理 R 的结论与证明**不变**（零 `NOT_MEASURED` 依赖），
本轮只补一条跨种子实证，**不翻案**（S43）。

## 3 ★ 边界：不销账、不跃迁、不写回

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

★ 组 A 是**压力复现**不是新能力线；组 B 是**量化**不是修复；
组 C 的回滚协议只在探针进程内的临时副本对象上发生，
`UnityModel` / `WeightBudget` / `router.py` / `evolution.py`
**一行不改**。零真实权重、零真实经验、零开放世界反馈、零设备二进制。

**S41** 把「5/5 跨 seed 稳健」表述成「真实任务收益 / 真实泛化 /
跨分布稳健 / 严格 RSI 达成 / P4 已达成 / 定理 R 被本实验证明」→
按 S5 拒绝提交（5 seed 共用同一确定性合成 codec 与分区生成式）。
**S42** 把「发布 CE 方差已量化」表述成「发布不确定性已消除 /
路由行随机性已修复 / G9 已完全修复 / 契约已释放」→ 按 S5 拒绝提交。
**S43** 把「完整 6 步回滚逐位可逆」表述成「发布完全可逆 /
回滚无损 / 预算自动恢复 / 只校验 state_dict 就足够 / G10 不成立」→
按 S5 拒绝提交（漏调 `release` 时参数哈希完全骗过审计）。

S30–S40 继续有效。按 S10，用户贴的
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B logits oracle 仍 BLOCKED。

## 4 独立验证器口径

`scripts/r63_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59/R60/R61/R62 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
17 批数据（5 组独立 seed）、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己复现可导软路由训练、
自己重放 5 seed × 8 轮五臂 CE / 三门 / 双 arm / Δ²、
K=8 独立发布采样、静态接口审计、(a)(b)(c) 三组回滚对照。

污染负例覆盖 `rsi_achieved` / `contract_released` /
`real_task_gain` / `real_experience_used` /
`multiseed_proves_real_generalization` / `multiseed_proves_rsi` /
`recursive_acceleration` / `p4_achieved` /
`publication_deterministic` / `g9_fully_fixed` / `g10_fixed` /
`publish_fully_reversible` / `no_budget_leak` /
`state_dict_hash_sufficient` / `release_auto_called` /
`device_binary_verified` / `g8_cleared` / `patches_applied_to_repo` /
`base_update_law_changed` / 自评分 / 篡改规格 / 篡改 checksum /
顶层自报结论等。

## 5 判定分层（不因本轮翻案）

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

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S40 **逐字保留**，
新增 §25 与 S41/S42/S43。

## 6 治理⑪：只新增，不动既有源码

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

## 7 下一件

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
