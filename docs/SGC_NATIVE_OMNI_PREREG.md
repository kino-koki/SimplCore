# 完全 SGC 原生的最佳 Omni：产物前预注册（N1~N9）

> 在改任何实现、跑任何门禁**之前**写定判据，不放宽、不按结果改口径、
> 不挑档、不回填或改写任何既有判负档与历史资产。

## 0. 目标、边界与不冲抵条款

目标：在 `simplcore/core/arch/sgc_omni.py`（名字仍叫 `sgc-omni`）上整理出
**完全 SGC 的最佳 SGC，且仍是 Omni**：十轴全部分支最佳部分不缩水，
但**不引入 softmax、不引入其他模块/其他原语**——所有轴只由 SGC 原生
原语（阻尼振荡基因果卷积 + LTI 谱态 + 冻结哈希寻址定容表）表达。

- 本轮是独立研究分支上的**另开一轮**，产物前预注册、同轮对账、可复现证据；
- **不动 `main`、不动他人分支、不建 PR、不改分支保护配置**；
  `main` 上 `docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 的**双门槛未解除**，
  本轮不主张解禁、不把实验台结论升级为主干宣称；
- 既有 `docs/CLAIMS.md`、`README.md` §9、`NAMING_POLICY.md` §6、
  `docs/SGC_UNIFICATION.md`、`docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 原文、
  `docs/UNIFIED_AXES*.md` 全轮产物、224/224 门禁口径、
  全部 `DENIED` / `PARTIAL` / `NOT_EXECUTED` 与历史判负档**逐字保留**；
- 建模台 / 10M 流式台 / step 中位 / torch 三形式口径不冲抵；
  各分支各轮读数并列登记、不冲抵；不按结果挑档、不重跑 10M 台。

## 1. 产物前固定的"完全 SGC 最佳档"定义

**SGC 原生原语集合**（唯一允许的实现材料）：

1. 阻尼振荡基因果卷积（训练 FFT / 推理 O(1) IIR 流式），核时不变（LTI）；
2. LTI 谱态（`coef` / `rho` / `theta` / `pb`），McMillan 度与 L 无关；
3. 冻结哈希寻址定容表（冻结 LSH `probe`、严格校验门、高频碰撞槽选择性淘汰、
   值投影 `val_proj`、极点基组），状态与 L 无关；
4. 构造期常量重参数化与零初始化可学增益（不新增运行时状态键）。

**明确禁止引入**（产物前固定，非按结果挑选）：

- `softmax` / `F.softmax` / 任何输出采样 softmax（含 §9 豁免也不借道）；
- Q/K/V 三投影、成对打分矩阵、跨槽归一化权重、注意力/KV cache/位置嵌入表、
  随 L 增长的常驻缓冲；
- **其他模块**：`sgc_diffusion.py` 的 `HashBoundedTable`、`DiffusionSGC`、
  `simplcore/core/memory/*`（含 `guarded_probe.py`）、任何 attention/SSM
  外部家族的懒导入；
- 任何新建 mixer 名、家族名、平行实现目录、`sgc_*_enabled` 式新字段。

**最佳档**（产物前固定，不按结果挑）：十轴统一总线 + `gate_bridge`
构造期常量包折叠 + 零初始化可学 `axis_gain` + 缺省冻结态逐位等价
历史最佳主轴；其在 10M 同口径台上的族内帕累托前沿证据由 §3 复用登记。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| N1 | `sgc_omni.py` 的 import 集合 ⊆ 允许白名单（`torch` / `typing` / `math` + 六个 SGC 原生 arch 模块）；**零** `sgc_diffusion` / `memory` / attention 家族懒导入；AST 全文件（含函数体内 ImportFrom）逐条核对 |
| N2 | 全文件 AST：`softmax` / `F.softmax` 精确调用 0 命中；定义级标识符扫描 0 命中；无 Q/K/V 投影、跨槽归一化权重、`(L,L)` 打分矩阵、位置嵌入表；`purity: sgc-native` 标记保留 |
| N3 | 十轴 Omni 不缩水：`OMNI_AXES` 十轴、`AXIS_SOURCES` 覆盖 7 分支、每轴 `_full_*`/`_chunk_*`/`_step_*` 三形式、`_bus` 单一 `getattr` 分发、单一 `content_state` 容器、逐轴 `_axis_init`/`_axis_bytes` 分支齐全 |
| N4 | 冲突消解 C1~C7 不回退：互斥改轴消费、零初始化可学增益（非等权累加）、AST 纯度守卫、单端口形态、构造期轴 `o is None` 跳过、零状态轴显式 0 字节、折叠缺省不变 |
| N5 | 缺省与命名 §6：缺省四轴、`sgc_omni_enabled=false` 原路径逐字未改、config 字段集合与 `main` 基线逐项相同、不新增字段、主名 `sgc` 与模块名 `sgc_omni.py` 不变 |
| N6 | 最佳性证据链：复用既有同轮 JSON（`GATE_BRIDGE_10M.json` / `LINEAR_GATE.json` / `UNIFIED_AXES_GATE.json` / `UNIFIED_AXES_PROBE.json`），逐项登记 10M 状态/时间/质量/冻结表/对偶/召回/门禁；**不重跑、不挑档、不冲抵**，并写定族内帕累托前沿的适用族与不可外推边界 |
| N7 | 纯度与 LTI：`purity` 二元守卫适用、核时不变、状态与 L 无关、McMillan 度 5 阶/维（新族）、冻结表 `O(V·TD)`；构造期重参数化不触碰 `G`/`gb` ⇒ 引理 12/13 判定逐位保持 |
| N8 | 治理：不动 `main` / 他人分支 / 不建 PR；`EXPERIMENT_BRANCH_MERGE_GATE.md` 与 `git show main:` 基线逐字一致；`CLAIMS.md` / §9 / 历史判负档不改写；本轮不主张门槛 A/B 达成 |
| N9 | 诚实边界：`torch` 三形式逐位对偶、规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`；静态自证与 numpy 机制对照不得代替；复算口径修正须留痕且判据文本逐字不改 |

## 3. 台架

- 静态门禁 `scripts/sgc_native_omni_gate.py`（torch-free、只读 AST/源码对账，
  延迟导入 `unified_axes_gate`/`unified_axes_probe` 复用上一轮 U1~U10 判据）；
- 复用 `scripts/omni_sgc_gate.py --check` 与 `scripts/unified_axes_gate.py --check`
  的既有读数，不改写其判据；
- config 运行时核验用 registry stub 隔离 torch，只验格式/互斥/轴子集；
- 输出 `docs/SGC_NATIVE_OMNI_GATE.json` / `docs/SGC_NATIVE_OMNI_REPORT.md`；
- 审计与最佳性证明 `docs/SGC_NATIVE_OMNI.md`（产物前写定 §1 定义，
  实测后只追加门禁读数，不改判据）。

## 4. 诚实边界（先写定）

- 「完全 SGC 的最佳 SGC」指**固定嵌入表 + 冻结探针 + 冻结校验门 +
  5 阶/维显式谱态新族内的帕累托前沿**，不指跨族全局最优
  （V7 信息论下界 1514.8 B > 1152 B 对 19 阶旧族仍成立，
  V8/V13 旧族结论不撤销）；
- 十轴共存是**源码层构造性对偶 + 静态账本 + numpy 机制对照**，
  不等于 torch 三形式逐位对偶实测或端到端梯度真训质量仲裁；
  各轴正向结论仅限各自原台口径，**不宣称合并后叠加收益**；
- 10M 台语料为 `corpus.txt` 确定性循环扩展（非独立语料），
  台架只在 V=96 执行；约 0.8% 时间余量属噪声边界，不作跨机器外推；
- 冻结表 15,808 B 属构造期参数，按总足迹口径是真实代价，不与 930 B
  常驻状态或时间/质量收益冲抵。
