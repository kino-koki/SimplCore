# 文本扩散-SGC 神经网络架构：折叠画布（Folded Canvas Diffusion SGC）

> **性质**：自主设计的完整架构说明（模块、张量流、训练目标、推理采样器、纯度守卫、
> 状态账、成本口径）。**不是宣称、不是结果**；实测与判定见
> `docs/DIFFUSION_SGC_CANVAS_PREREG.md` / `docs/DIFFUSION_SGC_CANVAS_REPORT.md`。
> 基线为**云端最新** `main` @ `2568681`（`linear-gate`：930 B / 1.637 us/tok /
> 流式 bpc 6.3963 / 冻结表 15,808 B）。本分支只新增文件，不改 `main` 或既有分支。
> 参考：Google DiffusionGemma 技术报告与开发者指南（encoder-decoder 权重共享、
> 256-token canvas、block-AR、self-conditioning、entropy-bound sampler、自适应停止），
> 以及本仓 `docs/SGC_DIFFUSION_FOLD_AND_GATE_PREREG.md` 的 C1~C6。
> 用户提供的 Notion 页 `dllm-2026-07-29` 需 JavaScript 才能渲染，抓取只得到占位提示，
> **未取得正文**；本架构不引用该页未核实的任何内容。

## 0. 设计命题

前两轮扩散-SGC 实验把扩散臂做成**独立主干**、整段均匀 T 步迭代，判负且接线后更差。
DiffusionGemma 给出的反向证据是：扩散的价值在于**一次并行画布上的双向上下文 +
高置信位置提交**，而不是"逐步传播的迭代本身"；速度收益来自**把逐 token 的
memory-bound 串行解码换成一次 compute-bound 的块并行前向**。

本架构把两者接起来，得到一条与 Omni 完全不同的主干：

> **Causal Spectral Encoder 跨块常驻 O(1) 谱态；Bidirectional Canvas Denoiser
> 只在块内做一次闭式折叠的双向精修；Entropy-Bound 硬提交只在高置信位置改动特征；
> Identity 路径保留离散内容绑定。** T 步迭代被折叠成一次算子作用（C1），
> 全局双向信息由对偶精确取得（C2），绑定与平滑职责分离（C3），
> 极点谱隙给出低秩快速作用（C4），触发/并发摊薄成本（C5/C6）。

与 DiffusionGemma 的**结构性差异**（如实登记，不冒充复刻）：

| 维度 | DiffusionGemma | 本架构 |
|---|---|---|
| 骨干 | Gemma 4 26B-A4B MoE，encoder-decoder 共享权重 | SGC 谱卷积，无 Q/K/V、无 softmax 路由、无 KV cache |
| 画布 | 256 token 随机占位，块内双向 attention 看未来 | 16 token **已消费历史**画布（流式，不看未来，不泄漏答案） |
| 噪声 | uniform-state 离散扩散，随机 token 占位 | 吸收态掩码 / 谱态精修，CE 只在掩码位 |
| 提交 | 熵预算内低熵位置 accept，其余 re-noise | 谱能量熵门硬提交，其余逐位保持（C3 结构保证） |
| 停止 | 最多 48 步、自适应提前停止（12 步） | **T 步折叠为一次闭式作用**，无迭代循环 |
| 加速来源 | GPU 上少 forward pass、compute-bound | numpy/CPU 上 BLAS 块矩阵乘 + 更小常驻状态 |

## 1. 模块总览

```
token id ──> Embedding E (V,D) ──────────────────────────────┐
                                                            │ Identity 路径
                         ┌──────────────────────────────┐    │ (保留离散绑定)
                         │ Causal Spectral Encoder      │    │
   E ──> Pin (M,D) ────> │ z = α⊙z + u  (LTI 一阶复递推) │ ──> spec ──> Pout ──┐
                         │ 常驻状态 z: (M,) complex64   │                     │
                         └──────────────┬───────────────┘                     │
                                        │ 每步 z 写入 ring                     │
                         ┌──────────────▼───────────────┐                     │
                         │ Bidirectional Canvas Denoiser│                     │
                         │ buf: (C,M) complex64         │                     │
                         │ F = 𝓖(A)·buf  (一次闭式折叠)  │ ──> EntropyBound ──┤
                         │ 自条件 sc 回灌 (不动点解)     │      硬提交        │
                         └──────────────┬───────────────┘                     │
                                        └──────────────────────────────────────┤
                                                                               ▼
                                                        r = x + g⊙spec + α(τ)⊙refine
                                                                               │
                                                        Ridge / LM Head（评估台共享）
```

五个自主设计模块：

| 模块 | 职责 | 构造期常数 | 常驻状态 |
|---|---|---|---|
| `SpectralEncoder` | LTI 复极点递推，压缩全部历史 | `α` (M,), `Pin` (M,D), `Pout` (D,M), `a` (M,) | `z` (M,) complex64 |
| `CanvasBuffer` | 已消费历史的分块 ring | `C`（画布长） | `buf` (C,M) complex64, `pos` |
| `FoldedDenoiser` | 一次闭式双向精修 = T 步迭代的不动点 | `𝓖(A)=(I−βA)^{-1}(1−β)` (C,C), `β` | 无新增 |
| `EntropyBoundCommit` | 谱能量熵门、硬提交、σ-free 判定 | `θ_gate`, `refine_gain` | `sc` (M,) complex64, `τ` 统计量 |
| `IdentityBinding` | 逐位保留 token 嵌入，防低通平滑糊掉绑定 | `inst_gain` | 无 |
| `PrevTokenBinding` | 前驱 tid + 冻结嵌入表精确反查，承担离散绑定（C3 职责分离） | `codec.E`（复用，无独立内容表）、`bind_gain` | `ptid` (1,) uint8 |

## 2. 前向（训练 / 评估共用入口）

记号：`D=32`（与云端台一致）、`M=5`（新族 5 阶/维）、`C=16`（CPU 预算画布档）、
`β=0.1`、`γ=0.1`、`θ_gate` 为谱能量中位数、
`refine_gain=0.1`、`inst_gain=1.0`、`bind_gain=0.2`。
`α = [0.97·e^{0.35i}, 0, 0.5, 0.9, 0.99]`（1 振荡块 + 3 实极点 + 1 零极点，
构造期常数，**不含输入、不含 λ**）；`a_m = 1/√M`。

每步（同一批 token，B 路并发）：

```
x   = E[tok]                           # (B,D)
u   = x @ Pin.T                        # (B,M)  LTI 递推输入（自条件不注入，避免正反馈发散）
z   = α⊙z + u                          # (B,M) complex64，O(1) 常驻
spec= (Re(a⊙z)) @ Pout.T               # (B,D)  谱读出，LTI
buf[:, pos] = z ;  pos = (pos+1) % C
if 块满（每 C 步）:
    F     = 𝓖(A) @ buf                 # (B,C,M)，一次闭式折叠，无迭代
    τ     = |F|² 的批内相对能量
    gate  = (τ > θ_gate)               # 硬门，σ-free
    refine= (F⊙gate).sum(1) @ Pout.T   # (B,D)
    sc    = (F⊙gate).mean(1)           # (B,M) 自条件摘要
    r     = x + inst_gain·g·spec + γ·(Re(sc)@Pout.T)
            + bind_gain·E[ptid] + refine_gain·refine
else:
    r     = x + inst_gain·g·spec + γ·(Re(sc)@Pout.T) + bind_gain·E[ptid]
ptid  = tid                            # 前驱 token id，1 字节常驻

自条件摘要 `sc` 以**读出侧加性项**进入（不改变 LTI 递推输入）：若注入 `u`，
则 `γ/(1−ρ_max) > 1` 形成正反馈使谱态发散；此为实现层的数值稳定修正，
`γ=0.1` 等全部旋钮与产物前判据均未改动。
```

**纯度守卫**：全程 Linear / Embedding / 逐元素乘 / 固定矩阵乘；无 Q/K/V、无 softmax
成对打分、无跨槽归一化权重、无 RoPE、无 KV cache；λ 只以乘性增益 `g⊙spec` 出现；
`α` 与 `𝓖(A)` 均为构造期常数。输出采样层 softmax 沿用 §9 豁免，只在候选 token 提议处。

**与 C1 的关系**：`𝓖(A)` 由 `A` 的有理谱预计算；上轮数学自检已证
`state_space(A) ≡ dense(A)`（≤8.9e-16）、T 步轨迹收敛到不动点（≤4.7e-11）。
本架构直接取不动点，不做 T 步循环 ⇒ 信息面保留、过程面消去。

## 3. 训练目标（torch 侧架构，NOT_EXECUTED）

- **离散扩散前向**：`κ_t` 单调噪声调度，每位置以 `1−κ_t` 保留原 token、以 `κ_t`
  替换为 `[M]` 吸收态哨兵（或 uniform-state 随机占位，参考 DiffusionGemma 的
  uniform corruption）；提示词/条件位恒定不变。
- **反向去噪**：一次 `FoldedDenoiser` 前向预测干净 token 分布，`CE` 只在 `[M]` 位
  （`z = g(λ)⊙spec + inst·h + α(τ)⊙refine`）；λ 只走逐通道乘性增益。
- **两阶段后训练**（参考 DiffusionGemma）：SFT 教双向去噪 → 采样器蒸馏/强化学习
  联合优化质量与步数；本架构因折叠为**一次**前向，蒸馏目标退化为"提交顺序与门限"。
- **自条件**：上一步 logits 摘要 `sc` 回灌（DiffusionGemma `self_conditioning_logits`
  的谱态压缩版），训练与评估共用同一入口，防死构造。
- **块自回归（Block-AR）**：画布提交后编码器谱态继续推进，不重编码历史、无 KV cache；
  状态与已消费长度 L 无关、与画布数线性于时间但**常驻形状恒定**。

诚实边界：torch 侧构造、运行时对偶、`validate_imports.py` / 全量 pytest /
`verify_pipeline.py`、350M/1B/3B 规模化、`MMLU/FLORES/XTREME`、GPU 内核收益
**全部 `NOT_EXECUTED`**。本轮 numpy 台架是**冻结混合器 + 闭式 ridge readout 的
机制对照**，与端到端梯度真训不冲抵。

## 4. 推理采样器（Entropy-Bound Commit）

对齐 DiffusionGemma 的 `Gemma4Renoise` / `EntropyBound` / `StableAndConfident`，
但换成谱态口径、且**无迭代循环**：

1. 画布填满 C 个已消费谱态 → 一次 `𝓖(A)` 双向精修；
2. 按谱能量 `|F|²` 排序，接受 `τ > θ_gate` 的位置（低熵优先），其余**逐位保持**
   （不 re-noise，避免历史答案被改写）；
3. 提交结果的摘要 `sc` 作为下一步自条件；`pos` 归零继续下一画布；
4. 无温度/top-p 启发式、无多步 solver：折叠解即不动点，天然"稳定且自信"。

`θ_gate` 与 `refine_gain` **产物前固定**，不按结果调门限。

## 5. 状态账与成本口径

常驻状态（每路，`ndarray.nbytes` 实占，declared=real）：

| 键 | 形状 / dtype | 字节 |
|---|---|---|
| `z` | (M,) complex64 | 40 |
| `buf` | (C,M) complex64 | 640 |
| `sc` | (M,) complex64 | 40 |
| `pos` | (1,) int64 | 8 |
| `τ` 统计量 | (2,) float32 | 8 |
| `ptid` | (1,) uint8 | 1 |
| **合计** | | **737** |

对照云端最新 `linear-gate` 930 B ⇒ **0.792×**，且 `state_constant`、与 L 无关。

冻结表（构造期参数，**不计常驻状态、单独登记、不冲抵**）：

| 项 | 形状 | 字节 |
|---|---|---|
| `Pin` | (M,D) float32 | 640 |
| `Pout` | (D,M) float32 | 640 |
| `α` | (M,) complex64 | 40 |
| `𝓖(A)` | (C,C) float32 | 1024 |
| 标量 | 4×float | 24 |
| **合计** | | **2368** |

对照 `linear-gate` 15,808 B ⇒ **0.150×**；且**无 O(V²) / O(V·TD) 项**，冻结表与词表 V 无关
（`Pin/Pout/𝓖(A)` 只依赖 M、D、C）；内容绑定复用 `codec.E`（各臂共享的嵌入表，
不重复计入本架构冻结表）。这是把 DiffusionGemma 式双向画布与 SGC 谱态结合后
独有的成本性质：不需要 Gram 因子表、不需要 O(V) 桶号表、不需要 LUT、无独立内容表。

"便宜"按三口径分别报，不合并叙事：常驻状态字节、10M 同口径台 `us/tok`、冻结表总足迹。
"更强"按同轮同批 token 的配对 bpc 与建模台 held-out bpc、召回 EM 分别报。

## 6. 与既有证据的关系（不冲抵）

| 既有结论 | 处置 |
|---|---|
| 两轮扩散-SGC `DENIED` | 原样保留；本架构改变形态（主干→编码器/画布、迭代→折叠、均匀→硬门），属新预注册 |
| `Fold-and-Gate` C1~C6 主张 | 作为理论前提复用，不重新计分 |
| `linear-gate` FULL_U5A / Gram 判负档 | 作为**云端最新 Omni 基线**同轮对照，不改写、不删除 |
| V8/V13 旧族不可达定理、§9、224/224 门禁 | 不撤销、不冲抵 |
| `NAMING_POLICY.md` | 语义名，无「字母+数字」轮次编号 |

## 7. 明确不做

不改 `main` / 任何既有分支；不改 `EXPECTED_GATES`；不改三份
`configs/pretrain/general-*.yaml`；不新增迭代名；不按结果调 `θ_gate`、误差界与判据；
不拿历史读数翻案；不把冻结表节省与状态/时间收益互相冲抵；不把机制对照冒充真训质量。
