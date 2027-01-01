> **收敛注记（2026-12-15，正文逐字保留）**：本页是 2026-12-02 的历史实现报告。
> 其中 `simplcore/moa/` 编排层（能力路由 / `draft_verify` / 仲裁 / 状态隔离）
> 及其 10 条守护测试**已从主干删除**，不属于当前 `sgc` + `sgc-h` 口径；
> 目录树、§五「24 条守护测试」与 moa 测试清单仅作历史快照，不再是可执行指引。
> 当前测试入口以 `python3 -m simplcore.mm.run_tests` 的实际条目为准。
> 本文其余多模态结构与参数对齐结论不受影响。

# SimplCore 原生多模态支持 + MoA：实现、对齐与实测

状态时间：2026-12-02。范围：本地代码（`/home/user/ts2sc_work/SimplCore`），不含云端权重迁移。

## 结论先说

1. **SimplCore 现在原生支持三类多模态模型**：视频生成（H3 形状）、图像生成（U1.6 形状）、原生多模态文本（MoT 形状），外加可独立使用的视觉编码器。全部是**纯谱卷积**：`audit_purity` 扫遍子模块与参数名，四个多模态模型零注意力残留，并用一个真的 `MultiheadAttention` 做负控证明审计器不是空检查。
2. **24 条守护测试全绿**（mm 14 + moa 10，`python3 -m simplcore.mm.run_tests`，约 5 秒）。
3. **参数对齐是硬核对过的**：H3 实算 33.04B vs 公开 33.1B（差 0.06B / 0.2%）；U1.6 实算 17.21B vs 公开 17.53B（差 0.32B / 1.8%，层数是反解的，已标注）。
4. **还没做的**：真实权重没下载、没训练、没生成样片。这一轮只把"能装、能训、能迁"的结构和工具做通，等云端环境恢复再上真权重。

## 一、两个目标模型的结构对齐

### MiniMax-H3（33.1B 全模态生成）

| 项 | 公开值 | 来源 |
|---|---|---|
| 形态 | dense flow-matching DiT，非 MoE | AMD ROCm Day-0 技术文 |
| 参数 | 33.1B 总 / 单次前向激活约 20B / 约 13B 在 adaLN 分支 | 官方发布页 + 第三方 |
| hidden / 层数 | 5376 / 50（+2 token-refiner） | AMD 表 |
| attention | 56 头 × 128 = 7168 维 | AMD 表 |
| FFN | 14336 | AMD 表 |
| 视频 latent | 24 通道，patch (1,2,2)，VAE 16×空间/4×时间 | AMD 表 + 官方 |
| 音频 latent | 32 通道，32 kHz → 40 Hz | AMD 表 |
| 文本条件 | 5120 维，H3-Encoder（基于 Qwen3-VL-32B） | AMD 表 |
| 位置 | 3D MM-RoPE | 第三方规格表 |

**实算核对**（`specs.param_breakdown("h3_attn")`）：

- 单层 = qkv 115.6M + o 38.5M + FFN 231.2M = 385.3M；50 层 19.27B + refiner 0.77B = **20.04B**（对上"激活约 20B"）
- 加 13.0B adaLN 分支 = **33.04B**，与公开 33.1B 差 **0.06B（0.2%）**

这条算术把公开的三个数字互相咬住了，说明拿到的规格表不是拼凑的。

### SenseNova-U1.6（8B MoT 统一理解与生成）

| 项 | 公开值 | 来源 |
|---|---|---|
| 形态 | Mixture of Transformers：理解专家 + 视觉合成专家，共享多模态层 | 商汤官方 + 第三方模型卡 |
| 参数 | 17.53B（BF16）/ 每专家 8B | 官方 + 模型卡 |
| 精度/步数 | BF16 / 默认 50 步 flow matching | 模型卡 |
| 许可 | Apache 2.0 | 官方 |
| 关键新能力 | 原生图像自修正（生成→对照 prompt 审图→用首稿+原 prompt 出修正版） | 官方发布页 |
| 后训练 | 多专家多奖励 RL + MOPD | 官方发布页 |

官方**没有**公开 layer 数、FFN 宽度、latent 通道、hidden。这里的做法是**反解并标注**：

- 取 d=4096、ffn=11008，单层 = 4d² + 3d·ffn = 202M；要让单专家到 8B，`depth ≈ 40`（40 层 = 8.09B）
- 两专家 16.19B + 词表嵌入（248320×4096 = 1.017B）= **17.21B**，与公开 17.53B 差 0.32B
- 所以 `U1_6Spec.depth = 40`、`image_latent_channels = 16` 都是**推断值**，文档与代码里都标了 `assumption`，不冒称官方

### 换成谱卷积后的参数量（这是设计选择，不是损失）

| 版本 | 实算总量 | 相对原版 |
|---|---|---|
| H3 原版（注意力） | 33.04B | — |
| H3 → 谱卷积 | **29.54B** | −3.56B |
| U1.6 原版（MoT 注意力） | 17.21B | — |
| U1.6 → 谱卷积 MoT | **15.88B** | −1.65B |

省下来的差额全部来自 token-mixing：H3 单层 qkv+o 是 154.1M，谱核是 86.7M（3d² + 32 基 + 4 抽头局部卷积）。FFN 与 adaLN 一分没动。

## 二、逐部件替换映射

| 原版部件 | 本实现 | 说明 |
|---|---|---|
| latent 内 3D 全注意力 | `SpectralConv3D`（轴分解：T/H/W 各一条长核，相加） | O(N log max(T,H,W))；替代 H3 必须 8 路序列并行的 O(N²) |
| 图像 2D 全注意力 | `SpectralBidirectionalConv`（双向） | 图像 latent 拉平后用 |
| cross-attention（文本 5120） | `CondPool`（1D 卷积 + mean/max 池化）+ adaLN + `SpectralCondMixer`（核读出偏移 Δcoef） | 跨模态信息进**核**，不进 QKV 打分 |
| 时间步 adaLN（6 路） | `AdaLNModulation`，zero-init | **逐位保留**，迁移直搬 |
| 3D MM-RoPE | 无位置表；时空次序由各轴核的相位表达 | 换分辨率不需要重算位置插值 |
| 音视频单流交替 | 视频走 3D 核、音频走 1D 核，**拼成一条序列过同一个 FFN** + 共享 adaLN | 跨模态混合发生在 FFN 通道，不在打分矩阵 |
| MoT 双专家（U1.6） | 文本/理解段用因果 SGC；视觉/生成段用**段内双向** SGC；FFN 各一套（容量不打架），层深与条件通路共享 | 视觉段硬隔离，不回流偷看未来 token |
| ViT 塔自注意力 | `SGCVisionEncoder`（T=1 的 3D 核 = 2D） | 可直接替 Loop-9B 那 0.92B 视觉塔 / Qwen3-VL 编码器 |

## 三、代码地图（新增，全部新文件）

```
simplcore/mm/
  bidir.py      双向/分段双向谱卷积、3D 轴分解、精确 FFT 双边卷积
  modulation.py adaLN、条件池化、核读出条件（cross-attn 的替代）
  patchify.py   视频(24ch,1×2×2)/音频(32ch)/图像(16ch) patch 化与逆变换
  blocks.py     adaLN 调制的「谱卷积 + SwiGLU」双残差块
  dit.py        SGCVideoDiT（H3 形状，含 2 层 refiner）/ SGCImageDiT（含自修正二轮）
  mot.py        SGCMoT：单流 [文本 ‖ 图像]，文本因果 + 视觉段双向
  encoder.py    SGCVisionEncoder
  convert.py    权重映射规则 + 频域辨识 + 响应拟合
  train.py      flow-matching（线性插值路径、CFG 丢弃、梯度裁剪、Euler 采样）
  specs.py      H3 / U1.6 / Loop-9B 对齐表与参数实算
  purity.py     零注意力审计（带负控）
  run_tests.py  无 pytest 环境的测试入口
simplcore/moa/
  registry.py   专家登记（能力分显式、成本、上下文上限、优先级）
  router.py     需求向量 → 打分 → single / draft_verify
  arbiter.py    硬约束 → 一致性 → 定序 + 冲突记账
  orchestrator.py 预算切分、状态隔离、失败转移
```

## 四、实现里真正踩过的坑（都写进了代码注释）

1. **FFT 双边卷积的相位**：核数组从 lag `-(L-1)` 开始排，循环卷积必须把负 lag **绕回到缓冲区尾部**，否则结果整体错位；另外 FFT 的设计矩阵与算子传递函数差一个线性相位 `e^{iω(L-1)}`，不补这一项，最小二乘会去拟合相位斜坡（实测 `rel_err` 从 1e-10 量级掉到 6~8 倍）。
2. **频域辨识在"截断算子"上失效**：真实模块把输出截断到长度 L，等于乘窗，频域上 `H·U` 被窗的 sinc 卷积，估计本身有偏。在 L=16 的**线性谱核**教师上，频域拟合 `rel_err` 仍有 1.6~1.8。改用**时域响应拟合**（对整条 mixer 做梯度优化）后同条件降到 0.30；只拟合 `coef` 时几乎不动（0.995→0.915），因为教师的复合算子是 `out_proj ∘ conv ∘ in_proj`。
3. **adaLN 乘在 RMSNorm 之后**：先调制再归一等于没调制。
4. **残差门与逐样本条件要 `unsqueeze(1)`**：`(B,D)` 直接乘 `(B,L,D)` 在 batch>1 时会按错误的维广播，报的是 "8 vs 2" 这种看不懂的错。
5. **音频逆 patch 化用重排，不用转置卷积**：`Conv1d(k=stride,stride=stride)` 是无重叠分块，逆变换就是维度拆分；转置卷积只会把这一步写复杂，还会引入核。
6. **双边核能量闭式**：`E_two = 2·E_causal − sin²θ`，保证归一化后注入幅度不随 L 膨胀（因果版踩过同一个坑）。

## 五、守护测试（24 条，逐条对应一个承诺）

mm（14）：
- FFT 双边卷积 == 朴素翻转卷积（float64，rel err < 1e-10）
- 双向 mixer 确实非因果（改末位能影响首位）
- 分段双向隔离（改视觉段外的 token 不影响段内输出）
- 3D 轴卷积形状/梯度
- patchify 往返形状
- adaLN zero-init 时整块恒等
- 视频 DiT 前向+反向（24ch / 32ch 音频 / 16 帧 latent）
- 图像 DiT + 自修正第二轮（首稿作 ref）
- MoT 三条边界：文本因果、视觉双向、视觉不回流文本
- 视觉编码器
- 权重映射（q/k/v 合并、未覆盖键入报告）
- 响应拟合（0.995 → <0.4，且优于按比例下降）
- 纯度过检（负控）
- 四个多模态模型全部零注意力

moa（10）：
- 难任务路由到 Loop 且走 draft_verify；日常任务路由到 27B
- 上下文超限跳过 27B
- 未声明多模态能力时**拒绝**派单（视觉塔没迁完，不能假装看得见）
- 别名解析
- 状态按 (session, expert) 隔离，同键复取同对象
- 共识/分歧仲裁；硬约束淘汰；端到端 determinism；失败转移

## 七、诚实边界（必须知道）

- **没有真权重、没有训练、没有样片**。这一轮交付的是结构 + 迁移工具 + 测试，不是"H3/U1.6 已经能用"。
- **轴分解卷积不等于 3D 注意力**。它表达不了"联合的时空斜向依赖"（如对角线运动），只能靠堆层 + FFN 间接表达。文档里不吹等价。
- **跨模态条件是"任务级"的**：`SpectralCondMixer` 的 Δcoef 是批共享的，逐样本语义由 adaLN 承担。逐样本物化核在 2K 网格上是 `B×(2L-1)×D`，直接爆内存，明确不做。
- **U1.6 的 latent 16ch、depth 40、ffn 11008 是反解推断**，不是官方值。
- **谱卷积版参数少 3.56B（H3）/1.65B（U1.6）**，这是 token-mixing 变小，不是"模型被砍"；但少掉的容量需要靠响应拟合+训练补，不能假设无损。
- **全尺寸模型没在本机实例化**：H3 33B bf16 约 66GB，本机 4GB/2 核只能跑小尺寸形状验证；全尺寸要上 BW 双卡（64GB×2）并分片。

## 八、下一步（等云端登录后按序做）

1. 环境恢复：`rsh.py` 连通性 + `HIPBLASLT_TENSILE_LIBPATH` 指向 `library_bw` + 只用 HCU1。
2. **优先做用户指定的 9B 再训练**（SenseNova-Loop-9B 第三/四版恢复训练，解决身份句复读），期间并行下载 H3 / U1.6 权重。
3. H3/U1.6 迁移：先跑 `convert_state_dict` 出映射覆盖率报告，再逐层 `fit_response`（记录每层 `rel_err_before/after`），最后小步 flow-matching 微调 + 单帧/短视频生成对照。
4. 视觉塔：把 Loop-9B 那 0.92B ViT 用 `SGCVisionEncoder` 迁进来做逐层蒸馏（这一步做完，9B 才真正是 9.41B）。
5. MoA：等两个专家都有可用权重后接真实后端，跑路由准确率与仲裁一致性的离线评测。

## 九、SenseNova-Loop 原生看视频（2026-12-03 新增）

参照 LLaVA-OneVision-2-8B-Instruct 的分工，把视觉塔接到 Loop-9B 上：`simplcore/mm/video_vlm.py`。

| 项 | 取值 | 依据 |
|---|---|---|
| 视觉塔 | dim 1152 / 27 层 / ffn 4304 / patch 14 | SigLIP-so400m（OneVision 用的就是它） |
| 图像 token | 384² → 27×27 = **729** | 与 OneVision 图预算一致 |
| 视频 token | 每帧 2×2 池化 → 13×13 = **169**（8 帧 1352） | 视频要省 token，图要细 |
| 帧间建模 | `TemporalSGCFusion` 2 层轴分解谱卷积，网格 (T,13,13) | 原版靠 LLM 因果注意力跨帧；我们换成纯谱卷积 |
| 投影 | 2 层 MLP（GELU），1152→4096 | LLaVA 一贯做法 |
| 实算参数 | **0.543B**；零注意力（`audit_purity` 通过） | `cost_report()` + 测试 |

诚实边界：轴分解表达不了时空斜向依赖；时间融合在池化后进行，细粒度动作会损失；
这台机器答"发生了什么/谁先动/大概几步"，不承诺读秒级细节。
