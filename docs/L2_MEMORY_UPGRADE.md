# L2 经验账本：RSI 调研之后的工程落地与边界

> 本文只描述**系统层记忆旁路**。注意力相关部分由用户另行处理，本轮未触碰
> `sidecar_exact_attn.py` / `test_memory_channel.py` 等任何注意力文件。
> 调研全文见 `docs/RSI自进化记忆升级调研.md`（含附录「引用核对补遗」）。

## 0 一句话结论（R45 更新：候选 C 已补齐）

截至 2026-12，**不存在**能把 SMM 记忆「升级到 RSI 自进化级别」的现成模块。
公开文献里被叫作 self-improving 的系统，要么改外层 scaffold 代码
（DGM / HGM / Gödel Agent / ADAS / STOP），要么改可微权重
（SEAL / Self-Rewarding），要么只是不改权重的经验复用
（MemGPT / Reflexion / ExpeL / AWM / Voyager）。前两类依赖 SMM 明确不具备的
代码自修改或梯度回路；第三类才是正解，且它提升的是 **L2 记忆质量**，不是 RSI。

所以本轮把目标从「升级到 RSI 级」改写为：**把 L2 记忆基础设施做到可证伪、
可回放、可回滚，并为未来任何 L3 改进器留出干净接口**。

R45 补齐了上一轮明确登记为「未实现」的**候选 C（多步工作流归纳）**：
`simplcore/core/memory/workflow.py` + `scripts/validate_workflow.py`（32/32）。
至此调研报告第八章的五条落地候选 **A / B / C / D / E 全部有本地验收**。
同时修掉 R44 遗留的一处**语义假胜**（diff 把新增报成删除）与三处真缺陷。

## 1 做了什么

新增 `simplcore/core/memory/l2_ledger.py`（纯标准库，零 torch / 零梯度 /
零注意力 / 零代码自修改）与 `scripts/validate_l2_memory.py`（**53/53**），
以及 R45 的 `simplcore/core/memory/workflow.py` 与
`scripts/validate_workflow.py`（**32/32**）。

| 候选 | 落地内容 | 本地判据 | 实测 |
|---|---|---|---|
| **I0** | 零贡献不变量 | 冷存空 / 弃答 / 通道关闭 → 注入恒 `EMPTY_INJECTION`，backbone 与开关无关 | 6/6 |
| **A** | 先验闸门 + 弃答审计 | τ 网格 {0.5…0.9} 标定；误触发 ≤1%、应弃答而答出 ≤0.5%；漂移 >2× 基线自动回退 | τ=0.8；网格非平凡（τ0.5 误触发 100% vs τ0.8 0%） |
| **B** | 写入—淘汰—回放 3×2 全因子 | 命中率 ≥ 全存 95%、写入体积 ≤10%、旧探针召回下降 ≤2pp、换分布排序不翻转 | 最优 `success_only/lru`；400/5000 = **8.00%** |
| **C** | 确定性工作流归纳与门控注入 | 3 族×200 轨迹归纳；三臂各 100 held-out；步数下降 ≥20%、成功率不低于单步臂、跨族迁移 ≤5pp | **6 → 1 步（−83.3%）**，迁移 1.0→1.0（0pp） |
| **D** | 失败→教训（模板化、禁用自评） | 50 个已知故障复现率下降 ≥50%；模板外新故障不劣于对照；弃答审计不退化 | **100% → 0%** |
| **E** | 版本化 + 后代命中率选优 | 预注册候选集含 default；3 个未见分布不劣于默认；回滚后指纹逐位一致；存在赢家时确实应用 | `chosen=default`（保守回退）与 `chosen=c_roomy / applied=True`（正路径）**两条都验** |
| **G** | 5 条治理规则 | 结构上禁止自修改、重要性只读外部确证位、import 行零 torch | 6/6 |

报告：`docs/L2_MEMORY_VALIDATION.json`、`docs/WORKFLOW_VALIDATION.json`
（逐条带 group / value / note）。主链 `BACKEND=cpu VERIFY=1 bash
scripts/build_backend.sh` 现为 **94/94**（V11/V12 聚合接入）。

### R45 的四个真修复（不是测试技巧）

1. **`diff()` 语义 bug（R44 遗留的语义假胜）**：原实现靠「按指纹反查
   `_versions`」还原行数据，但 `observe()` 里的 `before`/`after` 指纹都还没
   入档，反查得到空集 —— 实测写 `a` 报 `added=[]`、写 `b` 报
   `removed=['a']`，**把新增误报成删除**。R44 的 G3 验收只检查 diff 有 5 个
   字段、没检查内容，构成典型假胜。现由调用方传真实行快照
   （`_rows()`），`observe`/`rollback`/`select_candidate` 三处全改；
   R45 验收逐项断言 `added`/`removed`/`changed` 的实际内容。
2. **`recall()` 确定性**：同分候选原先取 `hits[0]`，结果依赖 dict 插入序，
   回滚重建 store 后 `matched_key` 会漂移。现按「最高分 → key 字典序」排序。
3. **`fetch()` 门控/取值分离**：工作流执行时按**精确 key** 取具体值，
   若误用 `recall()` 的 Jaccard 模糊门控，高度相似的值 token 会产生多候选
   → `ABSTAIN`，把"值明明在库里"误判成取不到。候选 C 首版实测成功率
   **全 0 分却判「不低于单步臂」通过**（0≥0），是又一个平凡通过。现补
   `fetch(key)`（仅外部确证条目可取，G2 一致），并加硬断言「三臂成功率
   必须全为 1.0」。
4. **`bulk_load()` 灌库性能**：逐条 `observe()` 每条都算全库指纹 + 全库行
   快照 + 一次版本快照，灌 7,200 条冷存退化成 O(n²)，首版验收跑不完。
   现补批量装载（一次指纹 / 一次 diff / 一次快照），G3 仍产出一条覆盖全部
   新增的机器可读 diff，不降可审计性；主链从数分钟降到 **0.7 s**。

### R44 的三个「真修复」（不是测试技巧）

1. **`replay()` 的弃答语义**：首版把 `ABSTAIN` 一律记 0 分，对
   `should_abstain=True` 的对抗探针恰好记反了（正确行为本就是弃答）。
   现按契约区分：应命中探针返回非 ABSTAIN 算正确，应弃答探针返回 ABSTAIN 算正确。
2. **`heldout_guard()` 的轮次语义**：首版把「传入列表长度 ≥2」和「连续两轮退化」
   混在一起，单轮调用永不告警。现为「每次调用代表一轮，累计连续退化轮数」。
3. **合成 key 的两次碰撞**：第一版 18 个词循环取值导致十几个 key 的
   Jaccard ≥0.7；第二版只让 i 唯一，族间仍共享 4 个 token
   （`old/new` Jaccard=0.714 ≥ τ）。两种情况下「候选 value 不唯一 → ABSTAIN」
   这条**正确**契约都会触发，被误判成召回失败。加族偏移后才测到真正要测的东西。

### 三处平凡通过，全部补实

- D 的复现率一度算反（`0→0`），修正为真实口径 `100%→0%`；
- A 补「网格标定非平凡」断言，防止「所有阈值都合格」的假胜；
- E 只有 `applied=False` 等于没验到应用路径，补出赢家场景的正路径。
- R45 另补两处：候选 C 的「0 分成功率判不低于」假胜、以及「回滚后指纹逐位
  一致」写成 `fp == fp` 的**自比较**（恒真）；后者改为与变更前指纹真比较。

## 2 治理硬规则（写进代码，不是口号）

| | 规则 | 代码落点 |
|---|---|---|
| G1 | 探针集 / 弃答审计集 / 回滚点置于写入路径之外，只读；候选集必须人工预注册 | `select_candidate` 空候选集直接抛错，注释写明「禁止运行时生成新候选」 |
| G2 | 重要性只来自外部可验证量（校验和、契约断言、重放成功），**禁止**主干输出熵或自评分 | `Experience.importance()` = `hit_count if verified else 0`；`observe()` 不接受 confidence 参数 |
| G3 | 每次变更产出机器可读 diff + 前后指纹；无法产出即拒绝 | `observe()` / `rollback()` / `select_candidate()` 全部写 `audit_log` 带 diff |
| G4 | 连续两轮 held-out 退化自动回滚并告警 | `heldout_guard()` strikes≥2 → `rollback()` |
| G5 | 对外文档禁止用「自进化 / 自我改进 / RSI」描述本模块 | 验收脚本扫描源码；模块 docstring 只用「经验持久化与门控自适应」 |

三层回滚：配置级（τ / 策略 `rollback()`）、数据级（冷存版本 `_versions`）、
系统级（关闭通道即退化为无记忆主干，I0 保证逐位一致）。

> **R46 治理①修订**：上述 G1–G5 在 L2 默认态下**逐字不变**。用户显式授权
> 越界后新增的受控 L3 例外只作用于 `l3_improver.py` 的**改进器策略对象**
> （冻结 `POLICY_SPACE` 内被数据替换 + 跨轮持久继承），带物理隔离、3 个未见
> 分布门禁、自动熔断与原子回滚；**不改探针集、门控代码、主干更新律、模型
> 权重**，也不改本模块。完整条款见 `docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`，
> L4/L5 停止条件见 `docs/RSI_STOP_CONDITIONS.md`。默认 `l3_enabled=False`，
> 守界态与本模块行为逐位一致（V13 验收项 S 组）。

## 3 为什么它仍不是 RSI（必读）

按 Yampolskiy 与 2026 路线图，RSI 要求「经验转化为对自身的持久改变，
且该改变进一步影响后续改进机制」。本模块：

- S / 更新律由人写，冷存策略由人定，τ 由人预注册网格标定；
- 选优只是在**人给的菜单**里点菜：bandit、候选集、评价集三者全部固定；
- 结构上没有 `eval` / `exec` / 自改写更新律，验收脚本会扫描并断言这一点；
- 教训是模板填充，系统没有「学会如何写教训」的能力；
- 没有改进器自改、没有权重/代码自写、没有自主目标形成。

**仓库原有的「不是自发自进化」登记是准确且安全的描述，保留。**
把 L2 成果称为 RSI 有三重损害：验收标准被「看起来在进步」的曲线污染
（HarnessDev 与 S³Gym 揭示的正是这种失效）、放松安全边界、对外承诺失真。

建议对外表述：

> SMM 提供可证伪、可回放、可回滚的经验持久化与门控自适应（L2 级记忆
> 基础设施），为未来任何 L3 改进器提供可信的经验底座；当前不声称递归自改进。

## 4 与现有 SMM 的关系

`simplcore/core/memory/smm.py` 是依赖 torch 的三层记忆整合门面
（工作记忆 / 情景记忆 / 语义记忆 + Dreaming 巩固闭环，已有 no-regression gate
与权重回滚）。本模块**不改它一行**，是并列的、可独立导入的系统层旁路：

- 定位差异：SMM 管主干侧记忆注入与巩固；`l2_ledger` 管旁路侧的**可证伪性
  基础设施**（闸门审计、写入/淘汰策略、版本化 diff、漂移检测）；
- 依赖差异：SMM 需要 torch，`l2_ledger` 纯标准库；
- 父包 `simplcore.core.__init__` 的兼容别名层会 import torch，因此纯标准库
  环境须按文件级 `spec_from_file_location` 加载（模块 docstring 已写明，
  含 `sys.modules` 注册这一 dataclass 要求）。

## 5 诚实边界（不因 42/42 全绿而抹掉）

- 验的是**系统层旁路的确定性语义**。主干输出由 `backbone_digest()` 这一个
  纯函数的 digest 表示；**LM 主干 logits 的逐位一致**须在目标机用 torch
  oracle 验，本脚本不覆盖。
- 全部数据是**固定 seed 的合成轨迹流**（5,000 条写入流、1,000 条审计查询、
  200 条旧探针、50+50 个故障）。判据里的「命中率 ≥95%」「体积 ≤10%」
  「复现率下降 ≥50%」都是**相对合成基线**的值，不是真实任务收益。
- 未做：真实规模 LM、MQAR/RULER 等标准协议、跨架构等算力对照、
  设备侧行为、任何性能测量。
- 调研报告正文里标「未核实」的条目（ExpeL 编号、ADAS 细数字、RSI 综述
  arXiv 号、MAML/Replay/EWC 细节、HGM 采样细节、Gödel Agent 成功率分布）
  已在附录补遗中复核/降级；S³Gym 仍只有二手转述，不作独立依据。
- 落地顺序（报告第八章）：A → B → {C 工作流归纳, D 失败教训} → E。
  **R45 已把 C 补齐**，五条候选现在全部有本地验收。但候选 C 的验收环境是
  **合成 3 族 × 6 步骨架任务**（600 条训练轨迹、三臂各 100 held-out），
  步数压缩由环境规则定义；跨族时族内 6 步工作流回退到共享 3 步前缀，
  步数降幅从 **83.3% 收窄到 33.3%**（成功率不掉），这个代价如实登记、
  没有抹平。真实多步任务（WebArena / Mind2Web 类）、语义级工作流归纳、
  以及「归纳器被数据改进」都**未做**，也刻意不做。
- 任何一步 held-out 退化即停；这是 go/no-go，不是可协商项。

## 6 复跑

```bash
python3 scripts/validate_l2_memory.py
# -> docs/L2_MEMORY_VALIDATION.json，退出码 0 = 42/42
python3 -m py_compile simplcore/core/memory/l2_ledger.py
```


---

## 7 候选 C 详解（R45 新增）

### 做了什么

`simplcore/core/memory/workflow.py`，纯标准库、零 torch / 零 LLM / 零注意力。
把多条成功的多步轨迹压成「条件 → 动作骨架」，后续同类任务命中时把连续
骨架段合并成一次宏调用：

- **归纳器** `WorkflowInductor`：确定性**连续公共子序列计数**，
  `min_support` 由调用方预注册（默认 3）；按「长度降序 → support 降序 →
  骨架字典序」tie-break，同输入两次产出逐位一致。不是 LLM 归纳、不是
  语义嵌入、不是学出来的归纳偏置。
- **结构防线**：workflow 只存动作骨架，**绝不存具体值**（字段名 / 界面 id /
  样本 token）；具体值一律走 `L2Ledger.fetch()` 精确 key 冷存。
  `install()` 遇到含值骨架直接抛错。
- **门控注入** `WorkflowStore`：族内精确优先、未命中回退共享前缀；
  同族同 scope 出现多条不同骨架即 `ABSTAIN`（与弃答契约一致），绝不任意挑。
  版本化 / 机器可读 diff / 原子回滚 / G1–G5 全部复用 `L2Ledger`。

### 三臂对照（各 100 个 held-out，固定 seed）

| 臂 | 平均步数 | 成功率 |
|---|---:|---:|
| 无工作流 | 6.0 | 1.000 |
| 单步经验 | 6.0 | 1.000 |
| 工作流（族内） | **1.0** | 1.000 |

步数下降 **83.3% ≥ 20%** ✓；成功率不低于单步臂 ✓；三臂步数**真的不同**
（专门加了断言防止「三臂其实一样」的假胜）。

### 失效模式与反证

- **对抗分布**（具体值全换、骨架不变）：成功率 1.0→1.0、步数 1.0→1.0，
  证明工作流只依赖骨架。
- **退化对照**：故意把具体值 token 混进骨架（正是 AWM 论文里「工作流
  过拟合到界面/字段名细节」的失效模式），对抗分布下成功率 **1.0→0.0**。
  这条证明「值走冷存」不是口号。
- **跨任务族迁移**：只用 form 归纳结果时，checkout / search 回退共享前缀，
  成功率下降 **0pp ≤ 5pp** ✓，但步数降幅如实从 83.3% 收窄到 33.3%。
- **归纳非平凡**：`min_support=500` 时产出从 4 条降到 1 条，证明 support
  是真实统计而非硬编码；无成功轨迹时拒绝凭空造工作流。

### 为什么仍不是 RSI

归纳规则、最小 support、门控优先级、骨架字典全部由人预注册且固定；
模块里没有 `eval` / `exec` / 自改写归纳规则，验收脚本会扫描断言。
被数据改变的只是冷存内容，不是改进规则 —— 这是 **L2 多步经验归纳**，
不是「改进器被改进」，更不是递归自改进。

### 复跑

```bash
python3 scripts/validate_l2_memory.py     # 53/53
python3 scripts/validate_workflow.py      # 32/32
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh   # 94/94（V11/V12 聚合）
```


---

## 8 R46：从 L2 到 L3 雏形（受控实验态）

用户要求「继续，直到真正的 RSI 级别自进化」，并同时选择「守界做到 L3 门口」
与「授权越界做 L3 原型」。两者由**默认守界 + 显式 opt-in 受控实验态**兼容，
而不是推翻治理规则。**先落盘风险与回滚契约，再写码**（契约文件时间戳早于模块）。

### 达到的位置

`simplcore/core/memory/l3_improver.py`：`ImproverPolicy`（如何聚合分数、退让
容忍度、晋升门槛、同分决胜）这个**选择规则本身**被历史轮次在 3 个未见分布
上的外部可验证表现替换，并跨轮持久继承。`scripts/validate_l3_improver.py`
**36/36**，关键非平凡证据：

- 反事实独立重放（不读模块自报字段）：固定 default policy **0.3150** vs
  更新后 policy **0.9050**，差 **+0.5900**，且 3 个未见分布逐项不劣；
- 两臂**确实选出不同配置**（`c_overfit` ×3 vs `c_good` ×3），不是同一答案换名字；
- policy 跨轮持久继承，下一轮决策从 `c_overfit → c_good`；
- 平稳数据下返回 `no_change=True`（防止「永远改点什么」的凑数改进）；
- 在线周期性：第 3 轮自动触发 `meta_update` 并替换 policy。

### 守界没有被削弱

- 默认 `l3_enabled=False`，`RoundRecord.checksum` 与守界态逐位一致；
- train / held-out / meta 三组标识物理隔离，同源注入、train 分数注入均被拒；
- 连续两轮 held-out 退化自动熔断回 `DEFAULT_POLICY` + 关闭 L3；
- policy 只能从**冻结**的 `POLICY_SPACE` 选，元改进器固定不改进自己；
- 每次变更机器可读 diff + 原子回滚（指纹回到目标快照，真比较）。

### 诚实边界（不因 36/36 全绿而抹掉）

全部验收都在**固定 seed 的合成探针环境**里：「policy 更优」是相对合成分布
的定义，**不是真实任务收益**；主干仍由纯函数 digest 表示，LM logits 逐位
一致仍须目标机 torch oracle；未做真实多步任务、语义级归纳、任何性能测量。
反事实数值 0.3150→0.9050 是合成环境里的差值，不是模型质量提升。

### 仍然不是 RSI

L4/L5 在「无梯度回路 / 禁止代码自修改 / 无证明器 / 改进者不更强 / 2026 反面
证据」五条下**结构不可达**，已登记 S1–S6 停止条件。本仓达到的是 **L3 雏形**：
改进器策略被替换了一次并影响后续决策，但元改进器固定、无权重/代码自改、
无自主目标形成、无改进速度加速证据。

对外表述固定为：

> SimplCore 提供可证伪、可回放、可回滚的 L2 经验持久化与门控自适应，
> 并在受控实验态下验证了改进器策略被数据替换的 L3 雏形。当前不声称
> 递归自改进；L4/L5 在本架构与治理约束下不可达，已登记停止条件。

### 复跑

```bash
python3 scripts/validate_l3_improver.py   # 36/36
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh   # 主链（含 V13）
```


---

## 8 R47：独立审计与跨进程持久（不修改 L3 决策逻辑）

远端 `1ee8331`（R46）已落地受控 L3 实验态与治理①修订，本轮**不改它一行**，
只做两件事：

1. **`simplcore/core/memory/l3_state.py`**：把「跨轮持久」从同进程内存收紧到
   可序列化、可跨进程、可校验。导出只含标识与观测（policy 只存 `name`，
   恢复按名从冻结 `POLICY_SPACE` 查回），canonical 校验和 + 逐条
   `RoundRecord.checksum` 重算；新进程恢复后 `fingerprint()` 与导出时逐位
   一致、决策与导出前一致。伪造 policy 名、伪造规则字段、篡改 checksum
   全部抛 `StateTamper`。**不搬规则、不搬代码、不搬权重。**
2. **`scripts/audit_r47_rsi_boundary.py`**：38/38 独立审计，不读模块自报
   `counterfactual`。独立重放与模块 `table` max_dev=0；反事实
   0.3000→0.9000（+0.6000）非平凡；回滚是真比较（非 `fp==fp`）；
   ledger 只增存证不随 L3 回滚（口径收窄）；连续 8 轮增益
   `deltas=[0.0]×7`、后 4 轮 `no_change=True` → **饱和而非加速**。

三条口径收窄与终版判定表见 `docs/RSI_STOP_CONDITIONS.md` §9。
主链 V14 聚合接入，`BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh`
**106/106**（V11 53 / V12 32 / V13 36 / V14 38 + 后端 25/14 + 聚合项）。

**仍是 L3 雏形，不是 RSI**：元改进器固定、POLICY_SPACE 有限、无权重/代码
自改、无自主目标、无加速。全部为固定 seed 合成探针；跨进程恢复的是人
预注册空间里的一个选择，不是新规则。


---

## 9 R48：G3 logits oracle 协议（状态仍为未验证）

按 §9.5 的实证债清单，本轮做第 3 条里**沙盒能做的部分**：交付目标机
可复跑协议、上游真实元数据核对、沙盒失败记录与静态契约审计，
**没有**也**不可能**在沙盒里跑 1B logits。

- `scripts/oracle_logits_bitwise.py`：`--status` 环境探测 / `--self-test`
  判定器 5 用例（1 正例 + 1 ULP、`-0.0`、shape、dtype 四负例）/
  `--run` 目标机真跑。沙盒 `--run` 退出 2、`BLOCKED`、
  `verifies_model=False`，**不降级为模拟数据**。
- `docs/G3_UPSTREAM_MANIFEST.json`：219 张量真实分类
  （96 `self_attn` / 72 `mlp` / 49 `norm` / 2 embed-lm_head、零外挂张量），
  带 API blob sha 与 content sha256，离线可核对。
- `docs/G3_LOGITS_ORACLE_PROTOCOL.md`：三层证据隔离（E1 权重 COPY /
  E2 结构律 / E3 实测 logits）、架构错配警告、目标机复跑命令。
- `scripts/audit_g3_oracle.py` **38/38**：沙盒全绿的含义是
  「边界守住」，不是「logits 已验证」。

**真修复**：容器 `statvfs`/`shutil.disk_usage`/`df` 对 clone 子目录一致
谎报 1 PiB，工作区根实为 500 MiB 配额。首版据此判「装得下 2.013 GiB
权重」，硬闸门失效。现沿祖先链取最小配额（实测 ≈0.42 GiB），
`--run` 正确 BLOCKED。

**架构错配**：上游 2.013 GiB 是 attention-based teacher 主干，
SimplCore 是无注意力主干。即使目标机跑通，验的也是「TS2SC 融合臂
零贡献」，**不能冒充** SimplCore 主干的 logits oracle；本模块 I0
仍只在 `backbone_digest()` 纯函数上成立，原文一字未改。

上游仓库自己写「SMM 是显式门禁，**不是自发自进化**……**不是模型自己
学会了记忆**」—— 这是与 §9 终版判定独立一致的一手证据。

主链 V15 聚合接入 → **112/112**（V11 53 / V12 32 / V13 36 / V14 38 /
V15 38 + 后端 25/14 + 聚合项）。**G3 状态：
`protocol_delivered / logits_unverified`**；RSI 终版判定不变。


---

## 10 R50：治理①第二次修订（RSI-like 受控实验态）

用户指令「那就直到做到，或者与 RSI 定义类似的自进化能力」。
按 R46 范式处理：**默认守界 + 显式 opt-in + 先落风险契约再写码**。

- 契约：`docs/RSI_LIKE_RISK_CONTRACT.md`（Q1–Q9，先于代码）。
- 模块：`simplcore/core/memory/rsi_like_improver.py`，复用 R49 自研
  主干，零上游引用、零 torch、零 `eval`/`exec`。
- 验收：`scripts/validate_rsi_like.py` **57/57**（独立重放 5 个元规则、
  两臂反事实、跨进程、篡改拒绝、无加速实测、范畴否定断言）。
- 主链 V16 接入 → **118/118**；V16 自带一条
  「报告明写严格 RSI 未达到」断言，防止把通过数记成范畴跃迁。

**修订条款**：G1–G5 在 L2 默认态下逐字不变；R46 的 L3 例外逐字不变；
S1–S11 逐字不变。新增受控例外**只作用于** `rsi_like_improver.py` 的
**元规则对象**（冻结 `META_SPACE` 内被内生经验替换 + 跨轮/跨进程持久
继承），带 3 个隔离族门禁、自动熔断、原子回滚与跨进程校验；
**不改**探针集、门控代码、主干更新律、模型权重，不运行时生成新规则，
不改进「选元规则的规则」，不生成新 policy 空间。默认
`rsi_like_enabled=False`，守界态与 R49 行为逐位一致。

**不是 RSI**：选元规则的规则仍固定、空间有限、Δ² 实测无持续上升、
无梯度/代码自改/开放世界反馈/自主目标；`strict_rsi.status` 固定为
`NOT_ACHIEVED`。§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§12 补充分层表述与「L3 完整」行口径收窄登记。


---

## 11 R51：治理③ —— 只加外挂验证器门禁，不改任何既有条款

用户「继续」。按 R50 §10 登记的 P2 缺口，补**独立验证器物理隔离**。
沿用 R46/R50 范式：默认守界 + 显式 opt-in + 先落风险契约再写码。

- 契约：`docs/INDEPENDENT_VERIFIER_CONTRACT.md`（V1–V6，先于代码）。
- 验证器：`simplcore/core/memory/independent_verifier.py`（纯函数、
  零 IO、零改进器依赖、内置第四套状态实现与自己冻结的常量）。
- 隔离边界：`scripts/verifier_entry.py`，**独立 OS 子进程**，
  stdin/stdout JSON，进程内 `improver_loaded=false`。
- 验收：`scripts/validate_independent_verifier.py` **47/47**
  （4 真实轮 + 3 稳定轮 ACCEPT；14/14 污染负例 REJECT；
  REJECT 真撤销且恢复臂与对照臂决策逐位一致）。
- 主链 V17 接入 → **125/125**；V17 自带「严格 RSI 仍 NOT_ACHIEVED」断言。

**修订条款**：G1–G5 默认态、R46 的 L3 例外、R50 的治理①第二次修订、
S1–S13 **逐字不变**。`rsi_like_improver.py`、`endogenous_probe.py`、
本模块、注意力文件、主干更新律、模型权重、探针集、门控代码
**一行不改**。验证器是外挂门禁层：witness 只取 `export_rsi_state()`
的公开字段，不含任何自报 verdict；`REJECT` 时由调用方用
`restore_rsi_state(state_before)` 撤销本轮改进。默认守界态不触发 gate。

**真回归修复**：R50 的 §12 S11/S12 跨行续行使 V14 逐行否定语境扫描
误判（37/38），R51 重跑主链暴露；改为前后各一行窗口 + 合成负例，
V14 恢复 38/38。详见 `docs/RSI_STOP_CONDITIONS.md` §13.2。

**不是 RSI**：验证器提高的是可验证性，不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6 对外表述
原文不删，§13 补充分层表述与 S14/S15。


---

## 12 R52：治理④ —— 只加外挂 oracle 工具，不改任何既有条款

用户「继续」。按 §11 后自己登记的 M3 实证债，补**本仓自研主干
logits 逐位 oracle**（沙盒可做部分）。沿用 R46/R50/R51 范式：
默认守界 + 先落契约再写码。

- 契约：`docs/SELF_BACKBONE_ORACLE_CONTRACT.md`（先于代码）。
- 模块：`simplcore/core/memory/self_backbone_oracle.py`，加载本仓
  `numpy_lm.SimplCoreV7`（纯 NumPy fp64、零上游权重、零 torch）。
- 隔离：`scripts/oracle_verifier_entry.py`，**独立 OS 子进程**，
  `oracle_module_loaded=false`，从原始 `(config, tokens)` 独立重算。
- 验收：`scripts/validate_self_backbone_oracle.py` **60/60**
  （E3a/E3c 逐位成立、E3b 逐位不成立如实登记、判定器五负例、
  9/9 污染负例 REJECT、口径对齐）。
- 主链 V18 接入 → **132/132**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、S1–S15 **逐字不变**。`numpy_lm.py`、`sgc.py`、`smm.py`、
`backend_contract.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`endogenous_probe.py`、本模块、
`paper/reports/*`、`docs/SMM_SGC_SELF_EVOLUTION.md`、注意力文件、
主干更新律、模型权重 **一行不改**。验证器是把 R51 已达成的 P2 能力
**部署到 M3**，不是新增里程碑。

**真负面结果**：稠密 Toeplitz ↔ O(1) streaming 在 fp64 参考路径
**逐位不成立**（34 ULP / 150/256 元素），本仓容差口径判 `passed=True`
但逐位为 `False`；`backend_contract.py` 的「双形式逐位一致性」
参考路径未达标 → 新增 **G8** 实证债，须目标机设备二进制复跑。
不把容差通过包装成逐位通过（S9/S17）。

**不是 RSI**：数值规格证据不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§14 补充分层表述与 S16/S17。


---

## 13 R53：治理⑤ —— 只加外挂 G8 探针，不改任何既有条款

用户「继续」。按 §12 后自己登记的 G8 实证债，把一条模糊的
「须目标机」拆成可证伪三段，真跑其中 `backend_contract.py`
**自标 `local_verifiable: True`** 的 cpu_ref 数值规格层。
沿用 R46/R50/R51/R52 范式：默认守界 + 先落契约再写码。

- 契约：`docs/G8_CPU_REF_CONTRACT.md`（先于代码，含 G8-a/b/c 与 V1–V5）。
- 探针：`simplcore/core/memory/g8_cpu_ref_probe.py`，加载本仓
  `numpy_lm.SimplCoreV7`（纯 NumPy fp64、零上游权重、零 torch）。
- 隔离：`scripts/g8_verifier_entry.py`，**独立 OS 子进程**，
  `probe_module_loaded=false`，从原始输入独立重算 D1/D2/D3。
- 验收：`scripts/validate_g8_cpu_ref.py` **61/61**
  （D1 真负面 + D2/D3 跨路径正面 + 判定器五负例 + 11/11 污染 REJECT
  + 口径对齐）。主链 V19 接入 → **139/139**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、S1–S17 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`sgc.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`endogenous_probe.py`、本模块、
`paper/reports/*`、`docs/SMM_SGC_SELF_EVOLUTION.md`、
注意力文件、主干更新律、模型权重 **一行不改**。

**结果不销账**：D2（4 切分）/ D3（5 回滚点）逐位成立，
D1 双形式逐位仍**不成立**（15 组组合全负面，34–17377 ULP，
归因显示同序规范候选亦失败）。`g8.status=PARTIAL_CPU_REF_ONLY`、
`g8_cleared=false`；G8-b（编译层，`csrc/sc_ref_backend.c` 缺件）
与 G8-c（设备二进制）**仍 BLOCKED**。新增 S18/S19。

**不是 RSI**：参考层数值规格证据不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§15 补充分层表述。


---

## 14 R54：治理⑥ —— 声明纠偏，不动任何既有条款

用户「继续」。按 §13 后自己登记的 G8-b 推进，结果发现
**上一轮的「下一件」本身是错的**：C 源一直在
`simplcore/csrc/sc_ref_backend.c`，编译 / dlopen / 冒烟 / 16 项自测
一直在主链真跑。本轮做**声明纠偏与既有证据锚定**，沿用
R46/R50–R53 范式：默认守界 + 先落契约再写码。

- 契约：`docs/G8B_CLAIM_CORRECTION_CONTRACT.md`（先于代码，
  含双根因认账 + 口径边界 + 治理⑥ + V1–V6）。
- 审计：`scripts/g8b_claim_audit.py`，真编译 / dlopen / 跑既有
  17 项自测 / 定位 R53 错误声明，**不新增能力**。
- 隔离：`scripts/g8b_verifier_entry.py`，**独立 OS 子进程**
  `audit_module_loaded=false`，从原始 witness 独立重编译 + 冒烟。
- 验收：`scripts/validate_g8b_claim.py` **63/63**
  （既有证据锚定 + 判定器五负例 + 12/12 污染 REJECT + 治理）。
  主链 V20 接入 → **146/146**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、S1–S19 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`simplcore/csrc/sc_ref_backend.c`、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` V1/V2/V3、`sgc.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`endogenous_probe.py`、`paper/reports/*`、注意力文件、
主干更新律、模型权重 **一行不改**。
R53 脚本与报告**保持不改**（append-only / 历史可复跑），
冲突以 §16「冲突消解决议」显式登记而非抹除。

**结果不销账**：G8-b 纠偏为 **ACHIEVED（既有证据）**，
但 `g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`、
`g8_cleared=false` —— D1 双形式逐位仍不成立、
G8-c 设备二进制 / 9 项 conformance / `load_backend` 完整链仍 BLOCKED。
新增 **S20/S21**（禁止拿编译层绿销账或修 D1、禁止把容差 ~1e-7
表述成逐位）。

**不是 RSI**：声明纠偏不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§16 补充分层表述。


---

## 15 R55：治理⑦ —— 判据分层，不动任何既有条款

用户「继续」。按 §14 后自己登记的 9 项 conformance / G8-c 推进。
**本轮不是认错，是把声明分层**：R54 判「函数入口 BLOCKED」成立且
不变（`conformance_runner.py` 顶层 `import torch`），本轮补登记
「9 项判据语义中 8 项可在本地 NumPy+ctypes 参考层独立重算」。
沿用 R46/R50–R54 范式：默认守界 + 先落契约再写码。

- 契约：`docs/G8C_CONFORMANCE_SPLIT_CONTRACT.md`（先于代码，
  含三层口径 + 独立重算≠函数入口 + 两个双形式边界 + 治理⑦ + V1–V6）。
- 探针：`scripts/g8c_conformance_probe.py`，**不 import 任何 torch
  模块**，只读冻结契约文本 + 真编译 C 源后 `ctypes.CDLL` 直连。
- 隔离：`scripts/g8c_verifier_entry.py`，**独立 OS 子进程**
  `probe_module_loaded=false` / `torch_imported=false`，
  从原始 witness 独立重算 9 项判据。
- 验收：`scripts/validate_g8c_conformance.py` **74/74**
  （9 项分层 + 判定器五负例 + 15/15 污染 REJECT + 治理）。
  主链 V21 接入 → **153/153**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、S1–S21
**逐字不变**。`numpy_lm.py`、`backend_contract.py`、
`backend_bridge.py`、`conformance_runner.py`、
`simplcore/csrc/sc_ref_backend.c`、`build_ref_backend.sh`、
`test_ref_backend.py`、`validate_backend.py` V1/V2/V3、
`sgc.py`、`gates.py`、`smm.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`self_backbone_oracle.py`、
`g8_cpu_ref_probe.py`、`g8b_claim_audit.py`、
`endogenous_probe.py`、`docs/REF_BACKEND.md`、`paper/reports/*`、
注意力文件、主干更新律、模型权重 **一行不改**。
R49–R54 六份分层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：8 项判据语义独立重算通过、1 项 bf16 真 BLOCKED；
`nine_item_conformance_achieved=false`、
`run_conformance_entry_called=false`；
`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`、
`g8_cleared=false` —— 函数入口 / G8-c 设备二进制 / D1 双形式逐位
仍不成立。新增 **S22/S23**（禁止把 8 项绿说成 9 项达成或
函数入口已跑、禁止把 dual-form 容差说成 D1 逐位成立）。

**不是 RSI**：判据分层不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§17 补充分层表述。

---

## 16 R56：治理⑧ —— 环境补齐后真跑 L1，不动任何既有条款

用户「继续」。按 §15.6 自己登记的 9 项 conformance / L1 推进。
**本轮是环境补齐，不是翻案**：R54/R55 判「函数入口 BLOCKED」在当时
成立且不变（`torch: NO`），本轮 PyPI 镜像可达 → 装上
`torch 2.15.0+cu132`（`cuda_available=False`，纯 CPU），于是
`run_conformance(load_backend(…))` **真跑 9/9**。
沿用 R46/R50–R55 范式：默认守界 + 先落契约再写码。

- 契约：`docs/G8C_L1_INTEGRATION_CONTRACT.md`（先于代码，
  含三层口径推进 + CPU 参考层≠设备 + v44 隔离 + 包级回归 +
  环境如实登记 + 治理⑧ + V1–V6 + §12 实测）。
- 探针：`scripts/r56_l1_integration_probe.py`，**真调**
  `symbol_report` → `load_backend` → `run_conformance`，
  既有默认 profile `L=4096`，两条适配器 9/9。
- 隔离：`scripts/r56_verifier_entry.py`，**独立 OS 子进程**
  `probe_module_loaded=false`；**本轮必须 import torch**
  （`torch_imported=true` 正确且必要，与 R55 相反，如实登记）。
- 验收：`scripts/validate_r56_l1.py` **78/78**（9 项分层 + 判定器负例 +
  17/17 污染 REJECT + 治理）。主链 V22 接入 → **160/160**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、R55 治理⑦、
S1–S23 **逐字不变**。`numpy_lm.py`、`backend_contract.py`、
`backend_bridge.py`、`conformance_runner.py`、
`simplcore/csrc/sc_ref_backend.c`、`build_ref_backend.sh`、
`test_ref_backend.py`、`validate_backend.py` V1/V2/V3、
`sgc.py`、`gates.py`、`smm.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`self_backbone_oracle.py`、
`g8_cpu_ref_probe.py`、`g8b_claim_audit.py`、
`g8c_conformance_probe.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`paper/reports/*`、注意力文件、
主干更新律、模型权重、`simplcore/core/__init__.py`、
`simplcore/core/deploy/campaign.py` **一行不改**
（包级 import 回归只登记不修）。R49–R55 七份分层报告
**保持不改**（append-only / 历史可复跑）。

**结果不销账**：L1 ACHIEVED_CPU_REF、9/9 集成跑批、
bf16 真通过；但 `device_binary_verified=false`、
`full_conformance_including_device=false`、
`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（不升级里程碑）、
`g8_cleared=false` —— L3 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S24**（v44 toy axes 与 conformance 不同实体、不互相销账）、
**S25**（CPU 参考层 9/9 不得冒充设备验收或 G8 销账）。

**不是 RSI**：环境补齐不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§18 补充分层表述。


**补记（治理⑧）**：主链环境依赖变化如实登记在契约 §13 ——
V22 为套件级 CPU torch 依赖（本体仍零 torch）；
V15 / V21 历史快照按零 torch 前提复跑，不改任何既有文件；
V7 显式排除另一条线 `research/axis_sweep/` 并主动披露其沙盒路径；
V6 拆分自指字面量、规则未动。三处均为**边界划分**，不是判据放宽。

---

## 17 R57：治理⑨ —— L3 分层，不动任何既有条款

用户「继续」。按 §16.7 自己登记的 L3 / G8-c 推进。
**本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了** ——
本轮不假跑，沿用 R55 范式把 L3 拆成
「L3-a 源码级就绪度（本地可判定）」与
「L3-b 设备二进制（真 BLOCKED）」。

- 契约：`docs/G8C_L3_DEVICE_READINESS_CONTRACT.md`（先于代码，
  含四层口径 + host 模拟 / 独立重算 / 静态审计三类证据 +
  目标机 runner + 源码阻塞项只登记不修 + 治理⑨ + V1–V6）。
- 探针：`scripts/r57_l3_readiness_probe.py`，
  `g++` 真编译 `device_runtime.h` 纯 host 分支
  （32/64 双宽 `sc_block_reduce_host_sim`），
  纯 Python 独立重算两级树归约，静态就绪度 9/9。
- Runner：`scripts/r57_l3_device_runner.py` ——
  `--local` 本机**真 BLOCKED**（6 个 blocker、零 conformance 调用）；
  `--so` 目标机模式才在设备内核上重跑 9 项、核验 PTX/HSACO。
- 隔离：`scripts/r57_verifier_entry.py`，**独立 OS 子进程**
  `probe_module_loaded=false`；**本轮零 torch**
  （`torch_imported=false` 正向断言，与 R56 相反，如实登记）。
- 验收：`scripts/validate_r57_l3.py` **78/78**
  （测量 + 判定器负例 + 20/20 污染 REJECT + 治理）。
  主链 V23 接入 → **167/167**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、S1–S25 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`device_portability.py`、
`simplcore/csrc/*`（含两个 `*_device.cu`）、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` V1/V2/V3、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`g8b_claim_audit.py`、`g8c_conformance_probe.py`、
`r56_l1_integration_probe.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`docs/BACKEND_PORTABILITY.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重、
`simplcore/core/__init__.py`、`simplcore/core/deploy/campaign.py`
**一行不改**（源码阻塞项只登记不修）。
R49–R56 八份分层报告 **保持不改**（append-only / 历史可复跑）。

**结果不销账**：L3-a ACHIEVED_LOCAL、静态 9/9、
32/64 双宽 host 模拟等价、ABI 14 符号交叉核对；
但 `device_binary_verified=false`、`ptx_hsaco_present=false`、
`nine_items_on_device=NOT_RUN`、`l3b_status=BLOCKED`、
`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（不升级里程碑）、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S26**（host 模拟 / 静态审计不得冒充设备实跑）、
**S27**（runner BLOCKED 不得冒充设备 9 项已跑）。

**不是 RSI**：判据分层与目标机 runner 固化都不改变
改进者与主干的力量关系；P3–P6 四项定义性不成立仍是原样。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§19 补充分层表述。

---

## 18 R58：治理⑩ —— 交接闭合 + 定理 R，不动任何既有条款

用户「那就做完 / 或者另辟蹊径达到 RSI」。
**本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了** —— 本轮不假跑，
把「做完」闭合到**目标机一键交接**，把「另辟蹊径」闭合为
**定理 R（契约 C ⊢ ¬RSI，不依赖任何未跑实验）**。

- 契约：`docs/R58_TARGET_HANDOFF_AND_RSI_CONTRACT.md`（先于代码，
  两条线 + 补丁编译级验证 + 双路径命令 + 定理 R + 5 路径真值表 +
  换契约价目表 + S28/S29 + 治理⑩）。
- 交接：`scripts/r58_l3b_handoff.py` →
  `docs/R58_TARGET_HANDOFF.json`，`READY_FOR_TARGET_MACHINE`；
  2 处最小补丁**内置不写回仓库**（`unpatched_rc=1 / patched_rc=0`
  两对 g++ 真编译证据），`BUILD_CUDA` / `BUILD_HIP_DCU` 完整命令、
  PTX/HSACO 核验、复用 R57 runner 重跑 9 项、R56 对齐。
- 定理：`scripts/r58_rsi_reachability.py`，C 五项 / N 三条 / Q 六项
  全部从仓库真实状态取值；`C_IMPLIES_NOT_RSI` 零未测依赖；
  5 条候选路径 1 条 `NO_GAIN`（A4 已做过）/ 4 条
  `REQUIRES_AUTHORIZATION`；`contract_released=false`。
- 隔离：`scripts/r58_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**零 torch**，独立真编译 + 独立重算
  C/N/Q + 独立复核交接字段，**20/20 污染 REJECT**。
- 验收：`scripts/validate_r58.py` **87/87**
  （线 A 测量 + 线 B 测量 + 判定器负例 + 20/20 污染 + 治理）。
  主链 V24 接入 → **174/174**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、R57 治理⑨、S1–S27 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`device_portability.py`、
`simplcore/csrc/*`（含两个 `*_device.cu`）、
`scripts/r57_*`、`scripts/r56_*`、
`validate_backend.py` V1–V23 断言、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`l3_improver.py`、`l3_state.py`、
`l2_ledger.py`、`workflow.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`docs/BACKEND_PORTABILITY.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重、
`simplcore/core/__init__.py`、`simplcore/core/deploy/campaign.py`
**一行不改**（V24 E 组静态断言）。
R49–R57 九份分层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`handoff_ready=READY_FOR_TARGET_MACHINE`、
`patches_compile_verified=true`（符号级）、
`rsi_theorem_r=C_IMPLIES_NOT_RSI`；但
`device_binary_verified=false`、`ptx_hsaco_present=false`、
`nine_items_on_device=NOT_RUN`、`l3b_status=BLOCKED`、
`g8.status = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED`（不升级里程碑）、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S28**（交接 READY / 定理 R 不得冒充设备实跑或销账）、
**S29**（未获显式授权不得宣称换契约路径已实现，或悄悄置
`contract_released=true`；授权后 6 项判定须同步作废）。

**不是 RSI**：交接闭合与定理 R 都不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍是原样，且本轮由定理 R 加强为
「契约内不可达」的可判定结论。§9.3 严格 RSI 判定与 §9.6
对外表述原文不删，§20 补充两条线的分层表述。

---

## 19 R59：治理⑪ —— 只新增，不动任何既有条款

用户「继续 / 先把一切代码上的都写完 / 同时对 transformer
架构上的模型迁移后无缝衔接自进化开始做兼容」。
本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R59_CODE_COMPLETION_AND_MIGRATION_SELFEVOL_COMPAT_CONTRACT.md`
  （先于代码，两条线 + B4 + 6 条件 + 定理 R 不变 +
  S30/S31 + 治理⑪ + torch 口径诚实差异）。
- 线 A：`scripts/r59_compat_loader.py`（namespace 旁路 +
  **57/57** 旧平铺别名自动注册，**不改既有源码**）；
  `scripts/r59_target_build.sh`（cuda/hip 可执行构建脚本，
  本机 `bash -n` + 15/15 静态片段）；
  `scripts/r59_code_completion_probe.py` → **CPU .so 真跑
  `runner --so`**：14/14 ABI、9/9 conformance、R56 对齐、
  诚实 `PARTIAL + D1`。
- 线 B：`scripts/r59_migration_selfevol_compat.py`，合成
  state_dict → `hf_bridge` 保守搬运 → `purity` →
  `UnityModel` 冻结基座 → `publish_expert` → `WeightBudget`，
  **6/6 合取条件本机真跑** ⇒ `ACHIEVED_INTERFACE_ONLY`。
- 隔离：`scripts/r59_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立构造 state_dict / 独立重算 C1–C6 / 独立 `bash -n` +
  真编译 CPU .so 跑 `--so`；**25/25 污染 REJECT**。
- 验收：`scripts/validate_r59.py` **83/83**
  （线 A + 线 B + 判定器 + 25 污染 + 治理）。
  主链 V25 接入 → **181/181**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、R57 治理⑨、R58 治理⑩、
S1–S29 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
`deploy/campaign.py`、`model/hf_bridge.py`、`unity/*`、
`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`、
`validate_backend.py` V1–V24 断言、`docs/G8C_*` /
`docs/R58_*` 报告、`paper/reports/*`、注意力文件、
主干更新律、模型权重 **一行不改**（V25 E 组静态断言）。
R49–R58 十份分层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`target_build_script_ready=true`、
`compat_loader_aliases=57/57`、
`so_branch_cpu_rehearsal=9/9 + PARTIAL + D1`、
`migration_selfevol_compat=ACHIEVED_INTERFACE_ONLY`；
但 `device_binary_verified=false`、`ptx_hsaco_present=false`、
`l3b_status=BLOCKED`、`g8.status` 不升级里程碑、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S30**（兼容层不得冒充真实 1B 迁移 / 自进化 / RSI /
契约释放）、**S31**（CPU .so 接线预演不得冒充设备已验，
`PARTIAL + D1` 必须保持）。

**不是 RSI**：代码闭合与接口兼容都不改变改进者与主干的
力量关系；P3–P6 四项定义性不成立仍是原样，定理 R
（`C ⊢ ¬RSI`）不变。`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§21 补充两条线的分层表述。

---

## 20 R60：治理⑪ —— B5 审计 + 受控合成闭环，只新增不动既有条款

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R60_CLOSED_LOOP_AND_SPAWN_ROUTER_CONTRACT.md`
  （先于代码，B5 三臂 + 7 条件 + 定理 R 不变 +
  S32/S33/S34 + 治理⑪ + R59 C5 口径收窄）。
- 发现：`scripts/r60_closed_loop_probe.py` 复现 B5
  （`spawn_expert` 不扩 router ⇒ 发布后 logits 逐位 0.0、
  `load_learned` 尺寸错配）。
- 补丁：`docs/R60_SPAWN_ROUTER_DESYNC.patch`，
  `patch --dry-run` / `patch`（**临时副本**）/ `py_compile` /
  `spec_from_file_location` 重载全过；
  状态 `FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`，
  **`simplcore/unity/model.py` 一行不改**。
- 闭环：补丁副本上 **7/7 合取**（主干逐位冻结、合成经验真 batch、
  候选真梯度训练、接受臂发布使行为改变、双拒绝臂、
  门数值区分力、跨会话恢复）。
- 隔离：`scripts/r60_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·loader /
  独立应用补丁到自己的副本 / 独立复现 B5 三臂 /
  独立重算 E1–E7；**25/25 污染 REJECT**。
- 验收：`scripts/validate_r60.py` **88/88**
  （B5 三臂 + 补丁 + 补丁对照 + 7 条件 + 判定器 +
  25 污染 + 治理）。主链 V26 接入 → **188/188**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、R57 治理⑨、R58 治理⑩、
R59 治理⑪、S1–S31 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py`、`model/hf_bridge.py`、`arch/purity.py`、
`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`、
`validate_backend.py` V1–V25 断言、`docs/G8C_*` /
`R58_*` / `R59_*` 报告、`paper/reports/*`、注意力文件、
主干更新律、模型权重 **一行不改**（V26 G 组静态断言）。
R49–R59 十一层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`patch_local_verified=true`、
`controlled_synthetic_closed_loop_verified=true`（7/7）；
但 `real_open_world_selfevolution=false`、
`contract_released=false`、`device_binary_verified=false`、
`ptx_hsaco_present=false`、`l3b_status=BLOCKED`、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S32**（合成闭环不得冒充真实自进化 / RSI / 任务收益）、
**S33**（B5 补丁不得冒充主干更新律改写 / 设备已验 / G8 销账）、
**S34**（未打补丁的原仓库不得宣称闭环已闭合）。

**不是 RSI**：B5 修复与闭环跑通都是工程层，不改变改进者与主干的
力量关系；P3–P6 四项定义性不成立仍是原样，定理 R
（`C ⊢ ¬RSI`）不变。`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§22 补充 B5 审计与闭环分层表述。

---

## 21 R61：治理⑪ —— 8 轮 held-out + 门口径错位 + 递归加速实测

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R61_MULTI_ROUND_HELD_OUT_CONTRACT.md`
  （先于代码，三批分区 + 三臂 CE + Δ² + S35/S36/S37 +
  定理 R 不变 + 治理⑪ + R60 同分布拟合缺口收紧但不翻案）。
- 探针：`scripts/r61_multi_round_probe.py`，在 **R60 补丁后的
  临时副本模块** 上真跑 8 轮（补丁 `dry-run`→`apply`→
  `py_compile`→`spec_from_file_location` 重载，**不写回仓库**）。
- 结果：**held-out 门 8/8 ACCEPT**；
  **`GATE_EVAL_INFERENCE_MISMATCH`**（门 `cand_ce` ≡ 强制路由新专家，
  发布后默认 MoE CE 差 +31.75~+46.18）；
  **8 轮 Δ² 无连续 3 正 → `NO_RECURSIVE_ACCELERATION_MEASURED`**；
  主干 9 阶段逐位冻结、purity 两断言、专家线性 1→9。
- 隔离：`scripts/r61_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·17 批数据 /
  独立应用补丁到自己的副本 / 独立重放 8 轮三臂 CE 与 Δ/Δ²；
  **30/30 污染 REJECT**。
- 验收：`scripts/validate_r61.py` **77/77**
  （数据/门 + 加速 + 判定器 + 30 污染 + 治理）。
  主链 V27 接入 → **195/195**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50–R60 各轮治理条款、
S1–S34 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py`、`model/hf_bridge.py`、`arch/purity.py`、
`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`、
`validate_backend.py` V1–V26 断言、`docs/G8C_*` /
`R58_*` / `R59_*` / `R60_*` 报告、`paper/reports/*`、注意力文件、
主干更新律、模型权重 **一行不改**（V27 E 组静态断言）。
R49–R60 十二层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`held_out 8/8`、
`gate_eval_inference_mismatch=FOUND_LOCAL_VERIFIED`、
`p4_status=MEASURED_NO_ACCELERATION`；
但 `real_open_world_selfevolution=false`、
`contract_released=false`、`real_task_gain=false`、
`real_experience_used=false`、`device_binary_verified=false`、
`l3b_status=BLOCKED`、`g8_cleared=false` ——
L3-b 设备二进制 / D1 双形式逐位 / G3 1B 权重 oracle /
G1–G7 仍不成立。新增 **S35**（held-out 不得冒充真实任务收益/泛化）、
**S36**（门 CE 不得冒充发布后模型 CE）、
**S37**（线性加槽不得冒充递归加速）。
新增 **G9 工程债**：无回归门应改用「发布后 MoE 前向」口径，
或训练 `ExpertRouter.proj` —— 本轮只诊断、**不改既有演化语义**。

**不是 RSI**：8 轮压力测试与两个真发现都是工程/判定层，
不改变改进者与主干的力量关系；P3–P6 四项定义性不成立仍原样
（P4 口径收紧为实测无加速），定理 R（`C ⊢ ¬RSI`）不变。
`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§23 补充 held-out 分层、门口径错位与 Δ² 判定表述。

---

## 22 R62：治理⑪ —— G9 双方案副本对照 + 累计损害 + 路由行随机性

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md`
  （先于代码，五臂 CE + 三门 + 双 arm + §2.7 路由行随机性 +
  S38/S39/S40 + 定理 R 不变 + 治理⑪ + R61 不翻案）。
- 探针：`scripts/r62_g9_gate_probe.py`，在 **R60 补丁后的
  临时副本模块** 上真跑 8 轮（补丁 `dry-run`→`apply`→
  `py_compile`→`spec_from_file_location` 重载，**不写回仓库**）。
- 结果：**门基线二分**（`G_orig` 8/8、`G_shadow_base` **0/8**、
  `G_shadow_current` 8/8）；发布后默认 MoE 始终差于裸主干
  **+12.28 ~ +33.14 CE** 且总体扩大；`oracle_min ≡ cand_ce`（8/8）；
  方案 B 训练 `router.proj` 拉低 23–33 CE 但 **8/8 未达 oracle**、
  差距 +8.61→+20.76；**`PUBLISH_ROUTER_ROW_STOCHASTIC`**
  （发布路由行 `normal_(std=0.01)` 随机，独立发布新行逐位不同）；
  真实推理口径 Δ² 仍无连续 3 正；主干 9 阶段逐位冻结、purity 两断言。
- 隔离：`scripts/r62_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·17 批数据 /
  独立应用补丁到自己的副本 / 独立复现软路由训练与路由行单元实验 /
  独立重放 8 轮（**22 项关系逐项一致**）；**33/33 污染 REJECT**。
- 验收：`scripts/validate_r62.py` **84/84**
  （门 + 损害/方案B + 路由行 + 判定器 + 33 污染 + 治理）。
  主链 V28 接入 → **202/202**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50–R61 各轮治理条款、
S1–S37 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py`、`model/hf_bridge.py`、`arch/purity.py`、
`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`/`r61_*`、
`validate_backend.py` V1–V27 断言、`docs/G8C_*` /
`R58_*` / `R59_*` / `R60_*` / `R61_*` 报告、`paper/reports/*`、
注意力文件、主干更新律、模型权重 **一行不改**（V28 E 组静态断言）。
R49–R61 十三层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`gate_shadow_base_accept=0`、
`gate_shadow_current_accept=8`、`gap_to_base_all_positive=true`、
`armB_improves_all=true`、`armB_reaches_oracle_none=true`、
`router_row_stochastic=FOUND_LOCAL_VERIFIED`、
`p4_status=MEASURED_NO_ACCELERATION`；
但 `real_open_world_selfevolution=false`、
`contract_released=false`、`real_task_gain=false`、
`real_experience_used=false`、`g9_fully_fixed=false`、
`device_binary_verified=false`、`l3b_status=BLOCKED`、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S38**（方案 B 不得冒充真实收益 / G9 全修 / RSI）、
**S39**（0/8 不得冒充门 bug / R61 作废）、
**S40**（Δ² 非单调不得冒充定理 R 证明 / P4 达成）。
**G9 联合修复**需维护侧决策（影子门基线 + 训练 `router.proj` +
路由行随机性三者联合），本轮只诊断、**不改既有演化语义**。

**不是 RSI**：G9 双方案对照、累计损害量化、路由行随机性登记
都是工程/判定层，不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍原样，定理 R（`C ⊢ ¬RSI`）不变。
`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§24 补充 G9 分层、门基线二分与 Δ² 判定表述。

---

## 23 R63：治理⑪ —— 跨 5 seed + 发布方差量化 + 回滚可逆性 / G10

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R63_MULTISEED_ROLLBACK_CONTRACT.md`
  （先于代码，组 A/B/C + S41/S42/S43 + G10 + 定理 R 不变 +
  治理⑪ + R62「或回滚」未验证、跨 seed 口径限定、不翻案）。
- 探针：`scripts/r63_multiseed_rollback_probe.py`，在 **R60 补丁后的
  临时副本模块** 上真跑（补丁 `dry-run`→`apply`→`py_compile`→
  `spec_from_file_location` 重载，**不写回仓库**）。
- 结果：**R62 全部核心关系 5/5 seed 稳健**（门基线二分 5×(8/0/8)、
  累计损害、oracle≡cand、方案 B 部分修复、Δ² 无加速、C 非单调，
  主干 5×9 阶段逐位冻结 / purity / 迁移 12 项）；
  **K=8 独立发布量化**（CE range 6.531 / std 2.022，28 对新行 0 对相同）；
  **`PUBLISH_NO_NATIVE_UNDO`**（`UnityModel` 无原生撤销入口，
  `WeightBudget.release` 存在未接线）：5 步漏 `release` 回滚
  `state_dict` 逐位干净而预算泄漏 **196,866**，完整 6 步含 `release`
  才 `full_state` 逐位恢复；8 轮累积 **8/8 参数看似干净**
  却单调泄漏到 **1,574,928 = 8 × 196866**。
- 隔离：`scripts/r63_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·17 批数据（5 组 seed）/
  独立应用补丁到自己的副本 / 独立复现软路由训练、K=8 采样、
  静态接口审计与 (a)(b)(c) 三组回滚 / 独立重放
  **27 项关系逐项一致**；**39/39 污染 REJECT**。
- 验收：`scripts/validate_r63.py` **96/96**
  （跨 seed + 方差 + 回滚/G10 + 判定器 + 39 污染 + 治理）。
  主链 V29 接入 → **210/210**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50–R62 各轮治理条款、
S1–S40 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py` / **`training/envlearn.py`
（含 `WeightBudget.release`）**、`model/hf_bridge.py`、
`arch/purity.py`、`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`/
`r59_*`/`r60_*`/`r61_*`/`r62_*`、`validate_backend.py` V1–V28 断言、
`docs/G8C_*` / `R58_*` / `R59_*` / `R60_*` / `R61_*` /
`R62_*` 报告、`paper/reports/*`、注意力文件、主干更新律、
模型权重 **一行不改**（V29 E 组静态断言）。
R49–R62 十四层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`multiseed_robust=true`、
`gate_baseline_dichotomy_5of5=true`、`resample_range=6.531`、
`complete_rollback_bitwise=true`、
`publish_no_native_undo=FOUND_LOCAL_VERIFIED`、
`cumulative_total_leak=1574928`；
但 `real_open_world_selfevolution=false`、
`contract_released=false`、`real_task_gain=false`、
`real_experience_used=false`、`g9_fully_fixed=false`、
`g10_fixed=false`、`publish_fully_reversible=false`、
`device_binary_verified=false`、`l3b_status=BLOCKED`、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S41**（跨 seed 不得冒充真实泛化 / RSI / 定理 R 证明）、
**S42**（方差量化不得冒充不确定性消除 / G9 全修）、
**S43**（完整回滚不得冒充发布完全可逆 / 参数哈希足够 / G10 不成立）。
**G10 原子撤销**需维护侧决策（原生 `remove_expert` 或验收失败
路径强制 `release`），本轮只诊断、**不改既有演化语义**。

**不是 RSI**：跨 seed 压力复现、方差量化、回滚可逆性登记
都是工程/判定层，不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍原样，定理 R（`C ⊢ ¬RSI`）不变。
`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§25 补充跨 seed 分层、G10 静默泄漏与 Δ² 判定表述。

---

## 24 R64：治理⑪ —— G9 六策略消融 + 门执行力 + 7 步回滚新难点

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R64_G9_JOINT_ABLATION_CONTRACT.md`
  （先于代码，5 seed × 6 策略消融矩阵 + S 单元 + D/F 回滚对照 +
  S44/S45/S46/S47 + G10 + 7 步 + 定理 R 不变 + 治理⑪ +
  B 是必要条件、门判定无执行力、跨 seed 口径限定、不翻案）。
- 探针：`scripts/r64_g9_joint_ablation_probe.py`，在 **R60 补丁后的
  临时副本模块** 上真跑（补丁 `dry-run`→`apply`→`py_compile`→
  `spec_from_file_location` 重载，**不写回仓库**）。
- 结果：**E（仅 S+G）5/5 seed 0/8** → B（训练 `router.proj`）是门翻转
  的必要条件；**C（B+S+G）5/5 seed 6~8/8** 把门从 0/8 翻成多数接受，
  但 `post-oracle` 末轮 **5/5 全正**（+9.89~+18.95），G9 未全修；
  **C 无撤销入口时专家数恒 9、预算恒 1,771,794**，与全接逐位相同
  → 门判定等于白做；D/F 完整回滚后 `experts=1+accept`、
  `budget=(1+accept)×196866`，5/5 逐位干净；
  **方案 B 全局训练改动旧路由行（最大差 0.086862）使 6 步结构回滚
  `full_state` 不逐位恢复，须第 7 步 `router.proj` 快照（F）才恢复**；
  同步 RNG 后发布逐位可复现（对照 K=8 方差 11.118 / 0 对相同）；
  **30 条 C 序列 Δ² 30/30 False**、全非单调；
  主干 5×9 阶段逐位冻结 / purity / 迁移 12 项。
- 隔离：`scripts/r64_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·17 批数据（5 组 seed）/
  独立应用补丁到自己的副本 / 独立复现软路由训练、同步 RNG、
  6 步与 7 步回滚 / 独立重放 **29 项关系逐项一致**；
  **47/47 污染 REJECT**。
- 验收：`scripts/validate_r64.py` **102/102**
  （消融 + S 单元 + 回滚 + 判定器 + 47 污染 + 治理）。
  主链 V30 接入 → **218/218**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50–R63 各轮治理条款、
S1–S43 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py` / **`training/envlearn.py`
（含 `WeightBudget.release`）**、`model/hf_bridge.py`、
`arch/purity.py`、`csrc/*`、`scripts/r56_*`–`r63_*`、
`validate_backend.py` V1–V29 断言、`docs/G8C_*` / `R58_*`–`R63_*`
报告、`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**（V30 E 组静态断言）。
R49–R63 十五层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`ablation_necessary_condition=true`、
`joint_gate_flipped=true`、`g9_not_fully_fixed=true`、
`gate_verdict_no_effect=true`、`rollback_budget_clean=true`、
`sync_rng_reproducible=true`、`f7_bitwise=true`、
`d6_not_bitwise=true`、`n_c_sequences=30`；
但 `real_open_world_selfevolution=false`、
`contract_released=false`、`real_task_gain=false`、
`real_experience_used=false`、`g9_fully_fixed=false`、
`g10_fixed=false`、`publish_fully_reversible=false`、
`device_binary_verified=false`、`l3b_status=BLOCKED`、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S44**（门翻转不得冒充 G9 全修 / 真实收益 / RSI）、
**S45**（同步 RNG 不得冒充不确定性消除 / 单味药修门）、
**S46**（预算干净不得冒充发布完全可逆 / 回滚回到裸主干 / G10 已修）、
**S47**（6 步结构回滚不得冒充逐位可逆）。
**G9 最小充分集 + G10 原子 7 步撤销**需维护侧决策
（训练 router + 同步 RNG + 发布后实测 CE 门 + 原生 `remove_expert`
含 router 快照），本轮只诊断、**不改既有演化语义**。

**不是 RSI**：六策略消融、可复现性对照、回滚可逆性登记
都是工程/判定层，不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍原样，定理 R（`C ⊢ ¬RSI`）不变。
`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§26 补充消融分层、门执行力、7 步回滚与 Δ² 判定表述。

---

## 25 R65：治理⑫ —— 门翻转含金量审计 + 第五味药反噬

用户「继续」。本机 `nvcc: NO` / `hipcc: NO` / `cuda_available=False`，
设备二进制真编译 + 实跑物理上做不了 —— 本轮不假跑。

- 契约：`docs/R65_GATE_CALIBRATION_CONTRACT.md`
  （先于代码，7 策略消融 + 反事实基线 + 混淆矩阵 + 第五味药 +
  S48/S49/S50 + 定理 R 不变 + 治理⑫ + B 是量级来源、
  金标准无区分力、不翻案、跨 seed 口径限定）。
- 探针：`scripts/r65_gate_calibration_probe.py`，在 **R60 补丁后的
  临时副本模块** 上真跑（补丁 `dry-run`→`apply`→`py_compile`→
  `spec_from_file_location` 重载，**不写回仓库**）。
- 结果：**`pre_ce − base_ce` 恒 +34~40 CE**（不随轮次增长）；
  **门翻转量级完全由 B 造成**（E 全 0/8 `g_base`，C 5/5 ≥5/8），
  S/G 只管判定纪律，R64 不翻案；
  **280 对混淆矩阵 `TN≡0` / `FP≡0` / `damage≡0`、
  precision 恒 1.000** → 金标准无负例、判别力不可判定（S48）；
  **第五味药 H（反事实基线 `g_pre`）5/5 seed 8/8 全接**、
  专家恒 9、预算恒 1,771,794、回滚零触发 → 退化成不设门，
  G10 原样复发（S49）；**C/F 的 `pre_ce` 轨迹在 3 seed 分叉且
  方向不定、H 零触发**（S50）；
  R64 全部锚点逐位复现；**35 条 C 序列 Δ² 35/35 False**、全非单调；
  主干 5×9 阶段逐位冻结 / purity / 迁移 12 项。
- 隔离：`scripts/r65_verifier_entry.py`，独立 OS 子进程
  `probe_module_loaded=false`、**`torch_imported=true` 正向断言**，
  独立注册 57 别名 / 独立构造 state_dict·codec·17 批数据（5 组 seed）/
  独立应用补丁到自己的副本 / 独立复现软路由训练、同步 RNG、
  6 步与 7 步回滚 / 独立重放 **36 项关系逐项一致**；
  **55/55 污染 REJECT**。
- 验收：`scripts/validate_r65.py` **114/114**
  （消融 + 混淆矩阵 + R64 锚点 + 55 污染 + 治理）。
  主链 V31 接入 → **226/226**。

**修订条款**：G1–G5 默认态、R46 L3 例外、R50–R64 各轮治理条款、
S1–S47 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` /
`config.py` / `expert.py` / **`training/envlearn.py`
（含 `WeightBudget.release`）**、`model/hf_bridge.py`、
`arch/purity.py`、`csrc/*`、`scripts/r56_*`–`r64_*`、
`validate_backend.py` V1–V30 断言、`docs/G8C_*` / `R58_*`–`R64_*`
报告、`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**（V31 E 组静态断言）。
R49–R64 十六层报告**保持不改**（append-only / 历史可复跑）。

**结果不销账**：`baseline_gap_constant=true`、
`magnitude_from_B_only=true`、`confusion_degenerate=true`、
`fifth_ingredient_backfires=true`、`r64_anchor_reproduced=true`、
`n_c_sequences=35`；
但 `gate_quality_improved=false`、
`discriminative_power_verified=false`、
`real_open_world_selfevolution=false`、
`contract_released=false`、`real_task_gain=false`、
`real_experience_used=false`、`g9_fully_fixed=false`、
`g10_fixed=false`、`publish_fully_reversible=false`、
`device_binary_verified=false`、`l3b_status=BLOCKED`、
`g8_cleared=false` —— L3-b 设备二进制 / D1 双形式逐位 /
G3 1B 权重 oracle / G1–G7 仍不成立。
新增 **S48**（接受数上升不得冒充门质量提升 / 判别力验证 / RSI）、
**S49**（反事实基线不得冒充更正确的门 / 最小充分集补全 / G10 已修）、
**S50**（回滚轨迹分叉不得冒充无损重来 / 稳定收益 / G10 已修）。
**G9 最小充分集 + G10 原子 7 步撤销**需维护侧决策；
R65 补充「门基线不是靠继续调门能补全的、要评估门必须有负例样本」，
本轮只诊断、**不改既有演化语义**。

**不是 RSI**：七策略消融、混淆矩阵、回滚轨迹登记
都是工程/判定层，不改变改进者与主干的力量关系；
P3–P6 四项定义性不成立仍原样，定理 R（`C ⊢ ¬RSI`）不变。
`contract_released=false` 默认不启用。
§9.3 严格 RSI 判定与 §9.6 对外表述原文不删，
§27 补充基线错位、混淆矩阵退化、第五味药反噬与 Δ² 判定表述。
