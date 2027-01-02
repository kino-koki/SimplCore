# 统一实现全轴合并轮：产物前预注册（U1~U10）

> 在跑任何门禁与探针**之前**写定判据，不放宽、不按结果改口径、
> 不挑档、不回填或改写任何既有判负档。

## 0. 目标、边界与不冲抵条款

目标：让 `simplcore/core/arch/sgc_omni.py`（名字仍叫 `sgc-omni`）成为
**真正的 Omni** —— 把全部分支的 SGC 最佳部分**无冲突**并入同一份实现、
同一条内容总线、同一个 `content_state` 容器，配齐所有优势；
并接入上一轮 `gate-bridge` 的构造期常量包杠杆。

- 本轮是**独立研究分支上的另开一轮**，产物前预注册、同轮全臂对账、
  可复现证据（与 `docs/SGC_UNIFICATION.md` §4「接入须另开一轮并
  产物前预注册」一致）；
- **不动 `main`、不动他人分支、不建 PR、不改分支保护配置**；
  `main` 上 `docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 的**双门槛门禁
  未解除**，本轮不主张解禁、不把实验台结论升级为主干宣称；
- 既有 `docs/CLAIMS.md`、`README.md` §9、`NAMING_POLICY.md` §6、
  `docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 原文、224/224 门禁口径、
  全部 `DENIED` / `PARTIAL` / `NOT_EXECUTED` 与历史判负档**逐字保留**；
- 各分支各轮读数**并列登记、不冲抵**；建模台 / 10M 流式台 /
  step 中位 / torch 三形式口径不冲抵；
- 缺省行为逐位不变：不开 `sgc_omni_enabled` 与原路径一致；
  开启但 `sgc_omni_axes` 为空时仍为历史四轴、零初始化互补增益。

## 1. 合并对象（产物前固定，非按结果挑选）

| 轴 | 来源分支 | 采用的最佳部分 | 明确不 adopt |
|---|---|---|---|
| `u` / `hash_long` / `hash` / `spectral` | main | 历史全能四轴、单一总线 | — |
| `diffusion` | exp/diffusion-sgc | D1 双边谱核、D3 谱态跨步复用、D4 哈希旁路 | `DENIED` 主判据的质量宣称 |
| `depth_bus` | exp/depth-bus-open-sgc | `u3-lti` 单端口 + 纯度回收 J0–J8 | 多端口、MNorm、解析校准、P=3/4 阶梯 |
| `fresh_bind` | exp/u3-lti-landing | `r1-rev` 确定性置信度权重（只改 readout） | 硬选 max(f)、高置信度优先 |
| `purity_budget` | maint/purity-budget-contract | P1 预算合同、C1–C5、1/k 层线性成对打分 | P3 softmax、随 L 增长的状态 |
| `guarded_sleep` | experiment/guarded-sleep-guard | 守护谓词语义映射（能量阈值 + 静止计数） | 复制 1260 行实现、新增跨槽权重 |
| `gate_bridge` | feat/omni-linear-gate-bridge | 构造期常量包折叠，零字节/零状态/零每步算术 | 把折叠伪装成运行时动态轴 |

## 2. 冲突矩阵（产物前固定，逐对给消解机制）

| # | 历史冲突 | 消解机制 | 源码证据 |
|---|---|---|---|
| C1 | diffusion ↔ omni 互斥（`config.validate` 抛错） | 互斥改为轴消费，`diffusion` 由 `sgc_omni_axes` 显式启用 | `if _omni:` 分支不再 raise 互斥 |
| C2 | 多视图等权累加 ↔ 精确绑定（DECOUPLE L6 结构性冲突） | 互补轴`axis_gain` **零初始化可学**，冻结态不注入，非等权累加 | `axis_gain` 构造 + `_bus` |
| C3 | P1 线性成对打分 ↔ 纯度 (0,0) 守卫 | 只在轴内逐位置标量门；AST 定义级扫描无禁用标识符 | `purity_score` / BANNED 扫描 |
| C4 | 多端口 / 多探针阶梯 ↔ 单调反向的负结果 | 只保留单端口 `u3-lti` 形态，P>1 走既有通用路径 | `depth_port` 单端口 |
| C5 | 扩散整段迭代 ↔ 流式 O(1) | 扩散只在 `full` 语义登记；`gate_bridge` 纯构造期轴 `o is None` 由 `_bus` 跳过 | `_bus` 的 `if o is None` |
| C6 | 状态账 ↔ 无损瘦身（`v1-slim`） | 零状态轴显式登记 0 字节；`declared=real` 静态对账 | `_axis_bytes` 分支 |
| C7 | 折叠档 ↔ 全轴共存档 | `sgc_omni_fold` 缺省不变，全轴需显式列出 | registry 默认四轴 |

## 3. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| U1 | `OMNI_AXES` 十轴与 `config.OMNI_AXES`、`omni_sgc_gate.AXES`、`AXIS_SOURCES` 键集合**四处一致**（单一真源，静态对账） |
| U2 | 每轴有 `_full_*` / `_chunk_*` / `_step_*` 三形式；`_bus` 单一 `getattr` 分发；单一 `LayerStreamState.content_state` 容器 |
| U3 | 每轴 `_axis_init` / `_axis_bytes` 显式分支齐全；纯构造期轴与只读轴显式登记 0 字节；状态账 `declared=real` 静态对账 |
| U4 | 十轴各有来源分支、证据路径与采用的最佳部分；覆盖 7 个分支；各分支判负档明确登记为「不 adopt」 |
| U5 | 冲突矩阵 C1~C7 逐对有消解机制的源码证据；断言无互斥残留、无等权累加、无新增禁用标识符 |
| U6 | 缺省不变：`sgc_omni_enabled=false` 路径逐字未改；`sgc_omni_axes` 空 ⇒ 历史四轴；`axis_gain` 主轴 1.0 其余 0.0；构造期轴不在缺省轴内 |
| U7 | 命名 §6：主名 `sgc` 与模块名 `sgc_omni.py` 不变；config 字段集合与既有**完全相同**（不新增 `sgc_*_enabled` 式字段）；新能力由轴名追加 |
| U8 | 纯度：定义级标识符扫描无命中；无新增 softmax / 跨槽归一化权重 / 成对打分矩阵；`purity` 二元守卫仍适用 |
| U9 | numpy 数值探针：零增益档与主线逐位等价（max&#124;Δ&#124;=0）；任意轴组合状态键集合不变、状态字节恒定、全有限；并给出「等权累加稀释 vs 零初始化可学增益」的同台数值对照；复用既有 10M 台证据（gate-bridge / linear-gate / omni）不重跑、不冲抵 |
| U10 | 治理与诚实边界：`EXPERIMENT_BRANCH_MERGE_GATE.md` 未改写、双门槛未解除；本轮不动 main / 他人分支 / 不建 PR；torch 三形式、规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`，静态自证不得代替 |

## 4. 台架

- 静态门禁 `scripts/unified_axes_gate.py`（torch-free、只读 AST/源码对账）；
- 数值探针 `scripts/unified_axes_probe.py`（纯 numpy，真实数值，不作质量宣称）；
- 复用 `scripts/omni_sgc_gate.py --check` 的既有门禁读数与
  `docs/GATE_BRIDGE_10M.json` 的同轮全臂对照，不重跑 10M 台、
  不按结果挑档；
- 输出 `docs/UNIFIED_AXES_GATE.json` / `docs/UNIFIED_AXES_PROBE.json` /
  `docs/UNIFIED_AXES_REPORT.md`。

## 5. 诚实边界（先写定）

- 全轴合并是**源码层构造性对偶 + 静态账本 + numpy 机制对照**，
  不等于 torch 三形式逐位对偶实测、端到端梯度真训或规模化质量仲裁；
- 扩散轴、深度轴、新鲜绑定轴、纯度预算轴、守护轴都是**可选轴**，
  其正向结论仅限各自原台口径，合并后不产生「叠加收益」宣称；
- 各实验分支的判负档（`DENIED` / `PARTIAL` / 未触发轮）一字不改、
  不撤销、不冲抵、不升级为主干宣称；
- 「真正的 Omni」指**所有最佳轴无冲突共存于同一份实现**，
  不指「在所有能力、价格等一切上超越当期 Omni 的 SGC」——
  后者属 `EXPERIMENT_BRANCH_MERGE_GATE.md` 门槛 A，本轮不主张达成。
