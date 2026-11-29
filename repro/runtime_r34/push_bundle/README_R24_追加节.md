## R24 独立复现：连续时间表达力分离（append-only）

不与 attention 比同一任务 bpc（R14 已证静态核+O(1)+纯度下不可达），改在其**结构性盲区**上做无条件严格分离。命题 T：`Rep(x)=Embed[x_i]+PE(pos_i)` 只依赖离散位置；两个 token 完全相同、仅真实经过时间 Δt 不同的事件流，Rep 逐位相同 ⇒ 任意确定性 attention（任意深度/CoT/算力）必错其一，acc≤0.5。四种 PE（绝对表/sinusoid/RoPE/ALiBi）全部实测 dev=0.0。带 CfC 液态门 `a=exp(−Δt/τ(x))` 的冻结谱主干：T-A 判别 3 seeds **1.000** vs 离散位置 0.500、去门 0.500；T-B 无界精确累计到 **258 位**全对，去主干/去 bigint 工具各自必败；闭式 a^n 跳跃到 2^20 与逐步递推逐位相等；L→8M 状态恒定、系数指纹不变。

**纯度一字未动**：静态 Toeplitz 系数、FFT↔IIR、因果、O(1) 状态、无 Q/K/V；Δt 只进液态门与状态。

**严格判定**：`STRICT_SEPARATION_ON_TEMPORAL_FAMILY=True`（定理级、与算力无关）；`ALL_FACES_STRICTLY_BEYOND=False`（R14 不翻案）、`QUALITY_DOMINATION=False`、`SUPER_GENERAL_LLM_CLAIM=False`。**逃逸边界如实写明**：若把 Δt 作为额外输入通道喂 attention，表达力分离消失（对抗检查实测 acc→1.0），此时由 R13 的 O(L) KV 资源分离接管。通用 LM 质量 / MMLU / 1B+ / 真实流 Δt 学出 / 第三方执行复现全未测。
