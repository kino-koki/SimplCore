# 完全 SGC 原生的最佳 Omni（真正的 sgc-omni）

> 产物前预注册 `docs/SGC_NATIVE_OMNI_PREREG.md`（N1~N9）；门禁读数
> `docs/SGC_NATIVE_OMNI_GATE.json` / `docs/SGC_NATIVE_OMNI_REPORT.md`。
> 本文件是**原语收口论证与最佳性登记**，不是新算子宣称；torch 三形式、
> 规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`。

## 1. 完全 SGC 的最佳档定义（产物前写定）

**SGC 原生原语集合**（唯一允许的实现材料）：

1. 阻尼振荡基因果卷积（训练 FFT / 推理 O(1) IIR 流式），核时不变（LTI）；
2. LTI 谱态（`coef` / `rho` / `theta` / `pb`），McMillan 度与 L 无关；
3. 冻结哈希寻址定容表（冻结 LSH `probe`、严格校验门、高频碰撞槽选择性淘汰、
   值投影 `val_proj`、极点基组），状态与 L 无关；
4. 构造期常量重参数化与零初始化可学增益（不新增运行时状态键）。

**明确不引入**：`softmax` / `F.softmax`（含 §9 豁免也不借道）；
Q/K/V 三投影、成对打分矩阵、跨槽归一化权重、注意力 / KV cache /
位置嵌入表、随 L 增长缓冲；`sgc_diffusion.py` 的 `HashBoundedTable` /
`DiffusionSGC`、`simplcore/core/memory/*`、任何外部家族懒导入；
任何新 mixer 名、家族名、平行目录、`sgc_*_enabled` 式新字段。

**最佳档**（产物前固定，不按结果挑）：`sgc-omni` 十轴统一总线 +
`gate_bridge` 构造期常量包折叠 + 零初始化可学 `axis_gain` +
缺省冻结态逐位等价历史最佳主轴。

## 2. 原语收口：本轮实际改了什么

上一轮十轴已经无冲突共存，但 `diffusion` 轴借了
`from .sgc_diffusion import HashBoundedTable`（唯一外部模块依赖），
且 `fresh_bind` 是"只读占位、恒零输出"的轴。本轮做三处收口：

| 轴 | 上一轮 | 本轮（完全 SGC 原生） |
|---|---|---|
| `diffusion` | 懒导入 `sgc_diffusion.HashBoundedTable` | 冻结 LSH `diffusion_probe` (D,TD) + 固定维 `diffusion_read` (TD,D) + LTI 谱态 `carry` 衰减；全部 `torch` 原语在本文件内构造，零外部 import |
| `fresh_bind` | 只读 `st.get("freq")`，恒零输出 | 冻结 D 维 `fresh_w` 逐通道确定性调制，真实 SGC 原生输出、零状态键 |
| `purity_budget` / `guarded_sleep` | 带"语义映射"措辞 | 明确为逐位置标量门与常数阈值+静止计数门，不引用 `memory` 实现、不引入 softmax 或跨槽权重 |

`depth_bus`（正交单端口）、`gate_bridge`（纯构造期）、前四轴
（历史全能总线）一字未改其算子性质。

**引理 20（原语封闭律）**：十轴的输出张量均由上述四类 SGC 原生原语
生成，全部为逐位置或构造期常量操作；无跨位置成对打分，故不需要
softmax 或跨槽归一化；`_bus` 只做 `g_a · o_a` 求和与单一 `inject`。

*证明*：逐轴检查 `_{full,chunk,step}_{axis}` 适配器——前四轴复用
既有 SGC 原生模块；`diffusion` 为 `tanh(h@P)@R + c·carry`；
`depth_bus` 为 `h@W`；`fresh_bind` 为 `h⊙w`；`purity_budget` 为
`(h@w_s)⊙h`；`guarded_sleep` 为 `1[e<τ]⊙h`；`gate_bridge` 返回
`None`。全部不含 `(B,T,T)` 中间量、不含 `softmax` 调用、
不含跨槽权重。∎

## 3. 定理 16（完全 SGC 原生 Omni 律）

设十轴集合 `A`（`OMNI_AXES`），增益 `g_hash_long=1`、`g_{a≠hash_long}=0`
（零初始化可学），构造期轴 `o_gate_bridge=None`。则：

1. **完全 SGC 原生**：由引理 20，`∀a∈A` 的输出都在原语集合内；
2. **冻结态逐位等价**：`B = inject·o_hash_long`，与历史最佳主轴一致；
3. **纯度与 LTI 保持**：无新原语 ⇒ `purity` 二元守卫与 LTI/LTV 分界不变，
   状态与 L 无关，McMillan 度仍 5 阶/维（新族）；
4. **状态账闭合**：纯构造期轴与只读轴 0 字节，其余 `declared=real`，
   总和由 `streaming_state_bytes` 单点给出；
5. **判定逐位保持**：本轮不改 numpy 台架 `G`/`gb`，引理 12（σ-free）
   与引理 13（Gram 因子恒等式）不受影响。

*证明*：(1) 引理 20；(2) 零初始化与 `_bus` 的 `term = g·o`；
(3) 原语封闭即无 LTV 输入依赖状态转移、无随 L 增长缓冲；
(4) `_axis_init`/`_axis_bytes` 逐轴显式分支；(5) 本轮改动文件集合不含
`scripts/gate_bridge.py` / `scripts/linear_gate_readout.py`。∎

**推论 16.1（第七条正交杠杆）**：本轮是"换族降 N / 常数项折叠 /
Gram 分解 / 实现修正 / 常量包能力轴折叠 / 全轴无冲突共存"之后的
**原语收口**。它只改轴内表达材料与构造期常量，不改轴集合、判定式、
缺省四轴、config 字段或状态账 ⇒ 与前六条杠杆互不冲突、互不冲抵。

## 4. 最佳性登记（族内帕累托前沿，不冲抵）

证据链**复用既有同轮 JSON，不重跑 10M 台、不按结果挑档**：

| 口径 | 读数 | 来源 |
|---|---|---|
| 10M 流式时间 | **1.678 us/tok**（mamba3 1.692、omni 6.181、linear-gate 1.683） | `GATE_BRIDGE_10M.json` |
| 对原版 omni | **3.6836× 加速**、`time_vs_omni=0.2715` | 同上 |
| 对 linear-gate | `0.997×`、流式 bpc 差 **0.0** | 同上 |
| 常驻状态 | **930 B**（omni 16064 B，`state_ratio_to_omni=0.0579`） | 同上 |
| 流式 bpc | **6.3963**（omni 6.4031、mamba3 6.5851） | 同上 |
| 冻结表 | **15,808 B**，`O(V·TD)`，逐项与 linear-gate/判负档一致 | `GATE_BRIDGE.json` B4 |
| 状态/判定对偶 | 12 档状态 `max|Δ|=0`、召回 4 格逐位相同不劣 | `GATE_BRIDGE.json` B2/B7 |
| 全轴合并门禁 | **37/37 PASS**，零初始化 `max|Δ|=0` | `UNIFIED_AXES_GATE.json` / `UNIFIED_AXES_PROBE.json` |
| 等权稀释对照 | 等权余弦 0.113999 vs 可学增益 0.999966 | `UNIFIED_AXES_PROBE.json` |

**适用族**：固定嵌入表 + 冻结探针 + 冻结校验门 + 5 阶/维显式谱态新族。
在此族内，最佳档同时给出状态最小、时间最省、质量逐位不劣的
帕累托前沿点，并额外承载十轴全部分支最佳部分（可选共存）。

**不可外推**：V7 信息论下界 1514.8 B > 1152 B 对 19 阶旧族仍成立，
V8/V13 旧族结论不撤销；跨族全局最优、规模化真训质量均不宣称。
冻结表按总足迹口径是真实代价，不与 930 B 状态或时间/质量收益冲抵。

## 5. 治理边界（必须随本轮一起读）

- `main` 上 `docs/EXPERIMENT_BRANCH_MERGE_GATE.md` 的**双门槛未解除**；
  本轮不主张门槛 A（一切超越）或门槛 B（SGC 自身巨大突破）达成，
  不改该声明一字、不建 PR、不动 `main` 与任何他人分支；
- 本轮是独立研究分支上的另开一轮，与 `SGC_UNIFICATION.md` §4
  「接入须另开一轮并产物前预注册」一致；若日后并入主链，
  须按合并门禁声明 §3 走五步解禁流程；
- 十轴共存仍是**源码层构造性对偶 + 静态账本 + numpy 机制对照**，
  不等于 torch 三形式逐位对偶实测、端到端梯度真训或规模化质量仲裁；
  各轴正向结论仅限各自原台口径，**不宣称合并后叠加收益**；
- 既有 `DENIED` / `PARTIAL` / `NOT_EXECUTED`、`README.md` §9、
  `docs/CLAIMS.md` 原表行、`docs/UNIFIED_AXES*.md` 全轮产物、
  224/224 门禁口径与全部历史判负档保持原状；
- 10M 台语料为 `corpus.txt` 确定性循环扩展（非独立语料），
  台架只在 V=96 执行；约 0.8% 时间余量属噪声边界，不作跨机器外推。
