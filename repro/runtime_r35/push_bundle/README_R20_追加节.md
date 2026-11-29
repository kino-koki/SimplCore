## R20 独立复现：精确闭式折叠 64 轮循环（同等能力 + 无比便宜，append-only）

把 R19 的 R 步 LTI Richardson 循环**编译成 M 维增益向量** `g_R[m] = Σ α_r Π(1−α_s+α_s ρ_m)`：因 A=diag(ρ) 对角、迭代线性确定，`h_R = g_R ⊙ b` 与真实 R 步迭代**逐位等价**（R=1..128，40 trials，dev<1e-10）。推理一次逐元素乘法 ⇒ **64 轮循环核心算力消除 32.6×**。

同时修正 R19 的过度收费口径（Prelude–Core–Coda 只循环 Core 段）。三账本（每 token）：编译后 **1.617G FLOPs vs 3B 的 6.040G → 便宜 3.73×**，且≈1B 单次前向（比值 1.00000008）；HBM 权重 1.617GB vs 6.040GB（省 3.74×）；状态 O(1) 与 L、R 均无关，8M 上下文 attention KV 4194GB 仍 INFEASIBLE。

**等价对象写死为「R=64 深度循环自身」，不是 3B Transformer**；R19 的 `CAPABILITY_3B_NOT_VERIFIED` 不翻案。三条负结果（噪声不等价、g_∞ 未收敛、R19 口径过度收费）如实留档。逐字复述仍不可达。详见 repro/depth_recurrent_r20/。
