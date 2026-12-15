## R26 独立复现：真实纯度口径审计（append-only）

**更正**：R14 的 `ALL_FACES_STRICTLY_BEYOND=False` 成立于「静态 Toeplitz 核 + O(1) 总状态 + 纯度」**三条**同时保持时，R14 §4 自己把三者列为独立三行。前两条不是 `purity.py` 的禁用集，也不是架构定义（README 白名单含 SRFN / GatedSpectralConv2 时变 mixer），而是 SGC 单 mixer 为保 FFT↔IIR 对偶与成本主张自加的性质。

8/8 条「不可达理由」的依赖集与真实纯度禁用集不交，全部由自加约束驱动。构造的 gated-spectral 运行时（核系数一字不动，仅核外逐位置输入依赖门）过真实 AST 守卫 `PURE`，2 项负向变异全被抓。

**逐轴覆盖**：12 根 attention 曾赢过的轴，纯度内均有可运行对应物，`STRUCTURALLY_IMPOSSIBLE` 计数 = 0。**全序支配判据不适定**：attention 在 O(1) 状态 / 8M 可行性 / 物理 Δt / 等算力长 L 四轴结构性输，故任意两个表达集互不包含的架构都互相不能全序支配。良定义形式为「能力覆盖完备 ∧ 成本严格优 ∧ 质量由训练决定」。

**严格判定**：`PURITY_ONLY_NO_STRUCTURAL_IMPOSSIBILITY=True`、`ALL_AXES_STRICT_DOMINATION=ILL_POSED`、`QUALITY_SUPERIORITY_PROVEN=False`、`SUPER_GENERAL_LLM_CLAIM=False`。R14 结论未推翻，只是适用范围被重新界定。

⚠️ R26 门控 LM 小实验判 `INCONCLUSIVE_NOT_CONVERGED`：三臂连 unigram 基线都没学到，同预算档内差异 0.016 bpc 属噪声，attention 对照臂实现不对等；初版『复现 v11 转输』为判据漏洞造成的假阳性，已作废留档。**不得**据此宣称质量超越。真实 benchmark / 1B+ / 第三方复现仍全未测。
