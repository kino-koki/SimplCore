# 统一实现全轴无冲突合并审计（真正的 Omni）

> 产物前预注册 `docs/UNIFIED_AXES_PREREG.md`（U1~U10）；门禁读数
> `docs/UNIFIED_AXES_GATE.json` / `docs/UNIFIED_AXES_REPORT.md`；
> 数值探针 `docs/UNIFIED_AXES_PROBE.json`。
> 本文件是**合并审计与无冲突论证**，不是新算子宣称；torch 三形式、
> 规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`。

## 1. 一句话

`simplcore/core/arch/sgc_omni.py`（名字仍叫 `sgc-omni`）从"四轴全能档"
扩为**十轴统一实现**：全部 7 个分支的 SGC 最佳部分落在同一条内容总线、
同一个 `LayerStreamState.content_state` 字典、同一组整段/分块/流式适配器、
同一个零初始化可学 `axis_gain` 上，由 `sgc_omni_axes` 逐轴裁剪。
**无冲突**不是靠挑档，而是靠各分支已登记的负结果反推出来的接口纪律。

## 2. 全轴来源与"最佳部分"映射（单一真源 `AXIS_SOURCES`）

| 轴 | 分支 | 采用的最佳部分 | 明确不 adopt |
|---|---|---|---|
| `u` | main | 三理念等价实现 | — |
| `hash_long` | main | 历史最佳主轴（全幅 1.0） | — |
| `hash` | main | 冻结 LSH 定容表 | — |
| `spectral` | main | LTI 谱态 + product-key | — |
| `diffusion` | exp/diffusion-sgc | D1 双边谱核 / D3 跨步复用 / D4 哈希旁路 | `DENIED` 主判据的质量宣称 |
| `depth_bus` | exp/depth-bus-open-sgc | `u3-lti` 单端口 + 纯度回收 J0–J8 | 多端口、MNorm、解析校准、P=3/4 阶梯 |
| `fresh_bind` | exp/u3-lti-landing | `r1-rev` 确定性置信度权重 | 硬选 max(f)、高置信度优先 |
| `purity_budget` | maint/purity-budget-contract | P1 预算合同 C1–C5、1/k 层线性成对打分 | P3 softmax、随 L 增长状态 |
| `guarded_sleep` | experiment/guarded-sleep-guard | 守护谓词语义映射 | 复制实现、新增跨槽权重 |
| `gate_bridge` | feat/omni-linear-gate-bridge | 构造期常量包折叠（零字节/零状态/零每步算术） | 伪装成运行时动态轴 |
| `linear-gate` 六恒等式 | main | 由 `gate_bridge` 承载，不另开状态 | 改 `G`/`gb` 破坏 σ-free 判定 |

**判负档并列登记、不冲抵**：`SGC_DIFFUSION_REPORT.md`（DENIED）、
`FINAL_OPT_REPORT`（K2/K7 FAIL）、`DECOUPLE_REPORT`（L2/L7 FAIL）、
`ITERATION_REPORT`（CONFIDENCE/NEWBIND/GATED/REVGATE 的 R4 等未触发）、
`OMNI_SGC.md`（79/81 静态门禁、2 项 CI 接线 FAIL）、
`GRAM_LINEARIZATION_10M.json`（S6=FAIL）、
`LINEAR_GATE_10M_*`（两次 FAIL）全部保留原状，不回填、不撤销。

## 3. 冲突矩阵（C1~C7）与消解证明

**引理 19（无冲突合并律）**：设总线 `B = inject · Σ_a g_a o_a`，
状态容器 `S = ⋃_a S_a`，其中 `g_hash_long=1`、`g_{a≠hash_long}=0`
（零初始化可学），构造期轴 `o_gate_bridge = None`。则：

1. **冻结态逐位等价**：`B = inject · o_hash_long`，与历史最佳主轴一致；
2. **无等权稀释**：任意互补轴在冻结态不注入，故 DECOUPLE L6 的
   "R 视图等权累加稀释目标绑定"在结构上不发生；
3. **无互斥残留**：各轴由 `active_axes` 集合共存，`config.validate`
   不再因 `_omni` 抛 diffusion 互斥；
4. **状态账闭合**：纯构造期轴与只读轴 `S_a = ∅`、字节 0，
   其余轴 `declared=real`，总和由 `streaming_state_bytes` 单点给出。

*证明*：(1)(2) 由 `g` 的零初始化与 `_bus` 的 `term = g * o` 直接得到；
(3) 由 `sgc_omni_axes` 的子集校验与 `diffusion` 轴消费得到；
(4) 由 `_axis_init` / `_axis_bytes` 的逐轴显式分支得到。∎

| # | 历史冲突 | 消解机制 | 源码落点 |
|---|---|---|---|
| C1 | diffusion ↔ omni 互斥抛错 | 互斥改为轴消费，`diffusion` 显式启用 | `config.validate` 的 `if _omni` 分支 |
| C2 | 多视图等权累加 ↔ 精确绑定（DECOUPLE L6） | 互补轴零初始化可学增益，非等权累加 | `axis_gain` + `_bus` 的 `g * o` |
| C3 | P1 线性成对打分 ↔ 纯度 (0,0) | 逐位置标量门；定义级标识符扫描无命中 | `purity_score`，BANNED 扫描 |
| C4 | 多端口/P 阶梯 ↔ 单调反向负结果 | 只留 `u3-lti` 单端口形态 | `depth_port` 单个 `nn.Linear` |
| C5 | 扩散整段迭代 ↔ 流式 O(1) | 构造期轴 `o is None` 被总线跳过，零每步算术 | `_bus` 的 `if o is None` |
| C6 | 状态账 ↔ `v1-slim` 无损瘦身 | 零状态轴显式 0 字节，`declared=real` | `_axis_bytes` 三处 `return 0` |
| C7 | 折叠档 ↔ 全轴共存档 | `sgc_omni_fold` 缺省不变，全轴需显式列出 | registry 默认四轴 |

**推论 19.1（正交可叠加）**：本轮是继"换族降 N / 常数项折叠 /
Gram 分解 / 实现修正 / 常量包能力轴折叠"之后的**第六条杠杆：
全轴无冲突共存**。它只改轴集合与构造期常量取值，不改 `G`/`gb`、
不改判定式、不改缺省四轴、不新增 config 字段 ⇒ 与五条既有杠杆
互不冲突、互不冲抵，可叠加。

## 4. 缺省与命名（NAMING_POLICY §6）

- `sgc_omni_enabled=false`：`_build_sgc` 原路径逐字不变；
- 开启但 `sgc_omni_axes` 为空：registry 仍用历史四轴
  `("u","hash_long","hash","spectral")`，`gate_bridge` 不在缺省内
  ⇒ 构造期折叠不改 `self.coef` / `probe`，冻结态逐位等价；
- 全轴需**显式**列出：`sgc_omni_axes=diffusion,depth_bus,fresh_bind,purity_budget,guarded_sleep,gate_bridge`；
- `sgc_omni_axis_gain` 沿用既有字符串字段，新增轴名作为取值追加，
  **不新增** `sgc_*_enabled` 式字段；config 字段集合与 `main` 基线
  逐项相同（门禁 U7 用 `git show main:...` 对账）；
- 主名 `sgc`、模块名 `sgc_omni.py`、类名 `OmniSGC` / `FoldedOmniSGC`
  全部不变；新能力以轴名 + 懒导入组件融入既有门面。

## 5. 配齐的优势账（不冲抵）

| 优势来源 | 在本实现中的落点 |
|---|---|
| linear-gate：930 B / 1.637 us/tok / 6.3963 bpc / 15808 B 线性冻结表 | 由 `gate_bridge` 构造期折叠承载，不改 `G`/`gb`，判定逐位保持 |
| sgc-omni：四轴全能、单一总线、三形式、零初始化可学增益 | `OMNI_AXES` 前四轴与 `_bus` 原样保留 |
| 扩散分支：双边谱核 / 跨步复用 / 哈希旁路 | `diffusion` 轴（可选，`DENIED` 结论并列） |
| 深度总线分支：`u3-lti` 纯度回收、无损瘦身纪律 | `depth_bus` 单端口 + 零状态轴 0 字节账 |
| u3 落地分支：`r1-rev` 置信度权重 | `fresh_bind` 只读既有状态，不改写侧 |
| 纯度预算合同：C1–C5、AST 守卫 | `purity_budget` 逐位置线性门 |
| 守护分支：能量阈值 + 静止计数 | `guarded_sleep` 语义映射，零跨槽权重 |
| 全分支负结果：接口纪律 | 冲突矩阵 C1~C7 与"明确不 adopt"列 |

## 6. 治理边界（必须随本轮一起读）

- `main` 上 `docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 的**双门槛门禁未解除**；
  本文件不主张门槛 A（一切超越）或门槛 B（SGC 自身巨大突破）达成，
  不改该声明一字、不建 PR、不动 `main` 与任何他人分支；
- 本轮是**独立研究分支上的另开一轮**（与 `SGC_UNIFICATION.md` §4
  「接入须另开一轮并产物前预注册」一致）；若日后要并入主链，
  须按该声明 §3 的五步流程单列合并审计与解禁决定；
- 全轴合并是**源码层构造性对偶 + 静态账本 + numpy 机制对照**，
  不等于 torch 三形式逐位对偶实测、端到端梯度真训或规模化质量仲裁；
  各轴正向结论仅限各自原台口径，**不宣称合并后叠加收益**；
- 数值探针为冻结混合器 + 确定性输出的机制对照，不是 LM 质量对照；
  10M 台证据复用 `docs/GATE_BRIDGE_10M.json`（同轮全臂对照），
  不重跑、不挑档、不与建模台 / step 中位口径冲抵；
- 既有 `DENIED` / `PARTIAL` / `NOT_EXECUTED`、`README.md` §9、
  `docs/CLAIMS.md` 原表行、224/224 门禁口径与全部历史判负档保持原状。
