# JEPA 理念融入的四条可证命题（架构性质，非质量结论）

> 配套 `docs/JEPA_IDEA_INTEGRATION.md`。上一份文档回答「融了什么理念、形状如何」，
> 本文件把其中**可严格判别**的部分抽成命题：每条给公式/证明思路 + 证据锚点
> （门禁项 / 微缩台），并明确**哪些没被证明**。
>
> 判别标准是架构定义本身：ρ/θ 是否常数、是否存在成对打分、状态形状是否含 L、
> 部署计算图是否引用 predictor。这些都**不依赖训练、不依赖数据分布、不依赖跑没跑**；
> 反过来，它们也**不构成任何质量结论**。

## P1 · 时不变单步短转移 ⇒ 部署剥离是精确对偶

**命题**：设 `a = 2ρcosθ`、`b = −ρ²`，ρ/θ 为训练后常数。部署递推
`y = a·y₁ + b·y₂ + u` 与训练期「时间分解多步短转移」是同一 LTI 算子的两种用法；
因此从完整模型移除 predictor 后，输出逐位不变。

**证明思路**
1. `a, b` 只由常数 ρ/θ 决定，与输入 `x_t`、动作块、时间步 `t` 均无关 ⇒ LTI；
   这与 Mamba/selective SSM 的输入依赖状态转移（LTV）在定义上可分，不是调参差异。
2. `TemporalFactorizedPredictor.step(z, y₁, y₂, action)` 的返回值只依赖
   `(y₁, y₂, action)` 与常数 `(A, B, C, gain)`；`z` 不参与状态转移矩阵。
3. `deploy_action(obs, proprio, task_id, W)` 的计算图不引用 `A/B/C/gain`；
   `full_model_deploy_branch` 显式不构造、不调用 predictor。
4. 故 `deploy_action ≡ full_model_deploy_branch`（同输入逐位一致）；剥离不是近似。

**证据锚点**：台 B `deploy_bit_identical` / `payload_keys=("W",)` /
`lti_matrices_input_independent`；门禁第 43 项；`docs/MICRO_JEPA_REPORT.md` §2。

**不能推出**：不代表 predictor 在真机上"没有用"——来源项目报告去掉未来预测
下降约 1.3 个百分点，那是**质量**口径；本命题只说部署计算图的对偶性。

## P2 · 固定状态下切空间头对文本严格线性 ⇒ 无成对打分

**命题**：固定 `z_t` 时 `m̂_t(z_t, u) = M(z_t)·e_c(u)`，其中 `M` 与 `e_c` 无关；
因此不存在 `score(q_i, k_j)`、softmax 归一化权重或跨槽归一化。

**证明思路**
1. `J(z) = J_w ⊙ tanh(probe(z))` 是确定性状态条件化（常数权重、无参数训练、无打分），
   `probe` 是实极点组加权 + 前 `sem_dim` 维的确定性摘要。
2. `M(z) = W_lin + J(z)·P_sem` ⇒ `m̂ = W_lin·e_c + J_ψ(sg(z))·P_sem·e_c`，
   即来源项目双线性切头的 SGC 原生表述；`sg` 语义由 `linear_map` 显式固化：
   给定状态先算好 `M`，文本侧只有一次矩阵乘。
3. 故对任意 `α, β` 与 `e₁, e₂`，`head.tangent(z, αe₁+βe₂) = αm̂₁+βm̂₂`（线性封闭）。
4. 无 QKV 三投影、无 softmax 成对打分矩阵、无跨槽归一化 ⇒ 不越 attention 纯度线；
   核仍时不变 ⇒ 也不是 Mamba 变体。

**证据锚点**：台 A `strict_linear_err` / `map_err`（实测 ~1e-17）、
`pass_angle_task` / `pass_length_speed` / `pass_four_slot`；门禁第 42 项的 AST
标识符纯度检查与「缺省服务路径不导入」断言；`docs/JEPA_IDEA_INTEGRATION.md` §1.2。

**不能推出**：严格线性是**架构纯度**性质，不等于语言建模质量；
来源项目自报的 46.7% / 75.0% 与本台读数口径不同，不得冲抵。

## P3 · O(1) 常驻状态 ⇒ 历史上下文固定维且与 L 无关

**命题**：`memory_context(state, out_dim)` 的输出维度只由 `out_dim` 决定，
与对话轮数、累计 token 数、序列长度 L 无关；且可经 `migrate.py` 跨实例无损搬运。

**证明思路**
1. `InferenceEngine.init_state` 的每个张量形状固定
   （`y1/y2: (B,M,d)`、`pb: (B,P,d)`、`buf: K×(B,d)`、`t: scalar`），**不含 L**。
2. `memory_context` 对各张量取均值 → 拼接 → `pad/truncate` 到 `out_dim`；
   输出形状恒为 `(out_dim,)`，与 `t` 的累计值无关。
3. `migrate.export_state` 把同一组固定形状张量序列化为带 SHA-256 的 blob；
   实测 8→40 步 blob 字节恒定，`import_state` 逐位恢复，`memory_context` 不变。
4. `state_conditioned_tangent` 是 `m̂ ⊙ (1+tanh(h))` 的**逐通道确定性缩放**，
   不是对历史 token 动态生成权重再加权求和 ⇒ 不引入 KV cache。

**证据锚点**：台 C `context_fixed_dim` / `migrate_context_preserved` /
`state_disambiguates`；门禁第 41 项（迁移）、第 42 项（固定维与消歧）；
`docs/PRODUCTION_READINESS.md` §13。

**不能推出**：只证明「任务历史状态」这一**结构条件存在**，
不等于 open_solved_jepa 自报的 LIBERO-10 23.3% 被修复；
白桌伺服≠开放世界、文本几何/数据支撑边界等其余局限同样不撤销。

## P4 · 部署解耦的渐近成本为零（SGC 独有）

**命题**：在保持 `O(1)` 每 token 解码、状态字节与 L 无关、可 FFT 训练三条性质的
前提下，训练期附着 predictor、部署期剥离，不改变部署侧的渐近复杂度与状态界。

**证明思路**
1. 由 P1，剥离前后部署计算图等价，不新增或减少任何算子 ⇒ 每步复杂度不变。
2. 部署侧状态仍是 `init_state` 的固定形状（P3）⇒ 状态界不变。
3. 训练侧时间分解的多步短转移仍是常数 ρ/θ 的 IIR，不改变 FFT/IIR 对偶；
   predictor 的 `C/A/B/gain` 只在训练期存在（`deployment_payload` 只含 `W`）。
4. 对照：attention 系 predictor 依赖随 L 增长的 KV cache / 成对打分，
   剥离会改变算子本身；SGC 的 predictor 与部署递推是同一 LTI 算子的两种用法。

**证据锚点**：台 B `payload_keys` / `deploy_bit_identical` / `no_collapse_ops`；
台 A 的纯度断言；`docs/TRAIN_EFFICIENCY_PLAN.md` 的 `6·N` 硬边界与
`docs/PRODUCTION_READINESS.json` 的状态恒定性门禁。

**不能推出**：渐近性质 ≠ 实测吞吐。CPU 纯 numpy 小数组常数仍大于 Mamba
（120.9 vs 25.4 us/token），换优化内核/GPU 后常数结论需重新实测；
`MFU=0.4 / 480 TFLOPS` 是假设值，真机须 `--dry-run` 回填。

---

## 未被证明 / 明确不宣称（口径护栏）

| 条目 | 状态 |
|---|---|
| Δz 对齐是否缓解固定状态饱和 | **未验证**；只是理念层面的可能用法 |
| JEPA 自监督目标是否改善问→答映射 | **要真训才算数**；本轮只有机制性质自证 |
| 台 C 是否修复 LIBERO-10 23.3% | **不等于**；只证明结构条件存在 |
| 规模化质量 / 350m·1b·3b 真训 / 标准 benchmark | **空白**；§9 不撤销 |
| 微缩四台是否等同 LIBERO/MuJoCo 复现 | **否**；规则可判合成台，真值由同一时不变转移生成 |
| 来源项目数字（96.70% / 46.7% / 75.0% / 4.49× / 1.62 ms 等） | **仅作背景**，两项目设定不同，不横向排名、不冲抵 |
| 本仓 tiny 真训台 / 机制对照台 / 条件计算算力台 / 200M 协议 / 微缩四台 | **各自成立、不得互相冲抵** |
| 工程门禁完成度 | **≠ 整体生产可用度 100%** |

**一句话**：这四条命题证明的是「便宜、高效、无注意力」三条本性在理念融入后
**仍然成立**（且部署解耦被放大为精确对偶）；它们一条也不能拿去当质量证据。
