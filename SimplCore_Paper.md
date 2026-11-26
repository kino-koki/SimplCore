# 稿件状态

**本文件不再是论文正文。** 它曾是 0.1-α / 0.2-β 工作稿的载体，现已按
「原稿留档作证据链、另立投稿稿」的方式整理：

- 唯一投稿稿：[`simplcore.pdf`](simplcore.pdf)（英文、匿名、ICML 版式）
- 实际进展与实测结论：[`CHANGELOG.md`](CHANGELOG.md)
- 口径变更、定理重标与撤回记录：[`REVISION_LOG.md`](REVISION_LOG.md)
- 全部文档角色与证据链索引：[`MANUSCRIPT_INDEX.md`](MANUSCRIPT_INDEX.md)
- 历史稿逐字节归档：`docs/SimplCore_Paper_v0.1alpha.md`、
  `docs/SimplCore_Paper_v0.2beta.md`

其余 `README_*.md`、复现报告、原始 JSON 均为证据链材料，不是稿件。
若旧稿表述与投稿稿冲突，以 `simplcore.pdf` 与 `REVISION_LOG.md` 为准。

投稿前硬门槛（语言建模主实验、≥5 seed 配对 CI、等算力对标等）仍未补齐，
见 `CHANGELOG.md` 末节。


---

## 附录 X：外部独立复现补充（2026-11-26，append-only）

> 本附录为**外部第三方独立复现**记录，非主稿原有论证的一部分，不改变主稿 0.2-β
> 「表达力边界刻画」的任何章节编号、定理或结论。所有材料与可复现脚本见
> `repro/independent_v8/`。本附录**不支持**「SGC 在 LM 质量上超越 Transformer」的主张。

### X.1 方法

以仓库 `corpus.txt` 为真实语料（train/test = 80/20，62 字符词表），构建
numpy fp64 **数学等价**主干（沙盒无 torch，非仓库 PyTorch 源码执行），对照臂为
端到端训练的 causal softmax attention（可学 QKV + 可学位置表 + ALiBi 相对位置偏置
+ 共享 RMSNorm）。两臂**唯一差别是主干混合算子**：静态 Toeplitz 谱全局卷积
`ψ_m[τ]=ρ_m^τ·sin((τ+1)θ_m)` vs 数据依赖的 `softmax(q_t·k_s)`。
纯度由**真调用**仓库 `simplcore/core/arch/purity.py` 的函数守护（配置 / 实例 /
源码三层 + 负向变异），12/12 PASS。

判定阈值固定：A1 同分布 Δ≤0.05；A2 长度外推至少一个 L 上 Δ<−0.05；
A3 不规则 Δt Δ≤0.05。三轴全成立才记 `QUALITY_COMPLETE`。

### X.2 与主稿边界刻画的关系

独立复现**支持**主稿关于 O(1) 定态表达力边界的刻画：静态核的成对交互由
O(M) 个谱基生成的 Toeplitz 结构决定且与输入无关；attention 的 `A[t,s]`
为 O(L²) 自由度且随输入变化。把谱基数 M 从 32 加到 1024（参数可超对手）
可把同分布差距从 +0.32 收窄到 +0.05 附近，但无法补上「随输入变化」——
因为那正是破坏 Toeplitz / FFT↔IIR 对偶的定义。

补充了三项**纯度内的工程修正**（核一字未动）：因果长度归一化
`n[t]=(t+1)^−α`（流式只需 1 个标量计数器，仍 O(1) 状态）、补 residual、
两臂共享 RMSNorm。修复前实跑：SGC ‖Y‖ 随 L 由 30.58 漂至 275.42，
attention 稳定在 1.70~1.89；且早期 SGC 臂漏了 residual，属公平性缺陷。

### X.3 实测结果（3 seeds）

| 轴 | 结果 | 判定 |
|---|---|---|
| A2 长度外推 bpc（无课程） | −0.46 ~ −0.76，8 checkpoints × 3 seeds 稳定 | **严格优** |
| A2 长度外推 bpc（两臂均做长度课程） | −0.725 → **+0.002** | 优势归零 |
| A1 同分布 bpc（400–6000 步） | +0.058 ~ +0.180，best step1600 | 未达不劣 |
| A1（给 attention 2× 训练步数） | +0.269 | 对手越训越强 |
| A3 不规则 Δt | 大多 +0.04 ~ +0.21，配置依赖 | 不稳定 |
| `QUALITY_COMPLETE_STABLE` | 最长连续三轴全过 = 0 | **False** |
| `QUALITY_COMPLETE_CURRICULUM` | — | **False** |
| 常驻状态 | 43,784 B，与 L 无关 | O(1) |
| L=8192 单步（REAL_RUN） | SGC 0.027 s / 1,024 B vs attention 1.435 s / 541 MB | 53.6× |
| 确定性可行性（代数） | 0.5 GiB → attention L_max 8,192；80 GiB → 103,621；SGC 无上限 | 成立 |

长 L 绝对 bpc 诊断显示 A2 优势的性质：无课程时 attention 在 L=96 崩到 5.32
（SGC 4.45）；两臂均在长 L 训练后 attention 反超（4.33 vs 4.59，L=384 为 4.07 vs 4.25）。
因此该优势**来自 SGC 无位置表 / 无 max_len 带来的零成本长度泛化**，是条件性的，
不能表述为「长度外推质量无条件超越」。

### X.4 证据强度与局限

`REAL_RUN`：端到端训练 / 评测 / 计时 / 独立复跑；两臂反传中心差分 ~5e-11，
FFT↔IIR 5.3e-15，独立复跑数值字段零差异，seed / 环境 / sha256 全固定。
`IDENTITY`：解析自由度计数、双形式等价。
`LEDGER_ALGEBRAIC`：HBM 上界（替代因复跑翻转而被弃用的 wall-clock 判据）。

**必须随结论一起读的局限**：等价 numpy 实现而非仓库源码执行，CI 真调
`purity.py` 但未跑仓库 pytest 套件；语料 240 KB / 62 字符 / D=32 / L≤384 /
≤6000 步，PPL 与通用 LM 质量结论不适用；对照臂为单层 attention，非完整
Transformer；1B+、中文语料、LRA、长文档、多 needle、层级运算完全未测；
精确逐字指向仍是 O(1) 定态的信息论上限（主仓 README 自承）；fp16/bf16、
长核误差累积、HIP 16-op 契约、`--train-chunk`、多卡 DDP 未测；无第三方独立
复现、未经同行评审。三次自我推翻与一项弃用判据均留档，未事后抹除。

### X.5 结论

**在完全保留 SGC 全部特性与仓库纯度的硬约束下，成本 / 可行性 / 纯度 /
确定性四轴的「完全超越」成立；LM 质量三轴的「完全超越」不可达。**
要全轴成立必须放弃「静态 Toeplitz 核」「O(1) 定态」「纯度」三者之一
（分别对应 SRF/Mamba 选择性 SSM、KV/外挂档案、注意力混合层），
而任取一条即不再属于本仓库定义的架构。该边界是定义性的，不是工程未及。
