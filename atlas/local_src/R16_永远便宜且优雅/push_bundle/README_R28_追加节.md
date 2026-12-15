## R28 独立复现：SGC × CHM 深度融合（append-only）

**不是替代**：CHM 是系统层代数状态 / 内容寻址读出，SGC 是序列混合主干；R27 的 CHMRuntime 本就是「冻结谱主干 + 同调特征」共生。CHM 的 GF(2) 原语不可微，扛不了 LM 主干。

**不合并状态对象**：R17 已证把外挂状态并进主干 S 会破坏 SE1 零串扰，2 对象是下限。DRF 走接口 / 生命周期一体化：原子步 Φ(x)=(h,b)，`h` 由静态 Toeplitz 唯一决定、`b` 由 ∂1 边界事件唯一决定，雅可比块对角（∂h/∂b=0、∂b/∂h=0）；联动门与可微边界 PU 只作用 readout，不写回任一寄存器。闭合面守恒与 FFT↔IIR 对偶在同一原子步内同时成立。

**补 R27 开放项**：定理 H 的 `U` 经 `∂2=P_ker(∂1)·U` 接进前向，做成端到端可微软边界通道；与不可微 GF(2) 精确态并存。

**完全保留逐项回归 18/18**：SGC 侧 10 项（静态核、FFT↔IIR、Toeplitz、因果、纯度、编译折叠+δ-LCG、液态门、主干不被写坏、O(1) 状态、8M KV 账本）；CHM 侧 8 项（∂1∂2=0 逐位守恒、闭合面不改 b、16 B、query、定理 H、冷存、无标签泄露、精确态+可微 PU 双通道）。命题 F 全 PASS，真实 AST 守卫 PURE。

⚠️ **两次自我修正留档**：① 首跑 `w_gate` 零初始化 ⇒ u=σ(0)=0.5 常数被 readout 偏置吸收，`full/no_gate` 逐位相同，是**假联动**；修为非零初始化后 u_std=0.00224、梯度非零。② 若为此放大门幅度或拍 0.001 bpc 阈值凑 PASS，就是 R27 已作废的「事后挑判据」；改用结构性判据，门幅度 1.6e-05 bpc 如实标注 `NEGLIGIBLE_IN_THIS_PROBE`。

**四臂收敛 LM（等宽 D+H+K / 同 E0/W0/lr/步数/数据顺序，3 seeds，阈值 4.535）**：
| 臂 | val bpc |
|---|---|
| spectral | 3.9211 |
| chm | 3.8422 |
| **drf** | **3.8480** |
| control (exact attention) | 3.7950 |

DRF 赢纯谱基线 **−0.0731 bpc**（3/3），但**略输 chm +0.0057（3/3）**、**输 attention +0.0530（3/3）**。→ **融合的价值是结构与守恒，不是质量白拿**；额外软边界/门参数带来轻微优化负担，如实记录，不包装。control 每步 MAC 是 DRF 的 14.83×，属「等宽等信号、control 更贵」，非严格等算力。

**严格判定**：`CHM_DOES_NOT_REPLACE_SGC=True`、`BOTH_SIDES_ALL_PROPERTIES_PRESERVED=True`、`ALL_AXES_STRICT_DOMINATION=ILL_POSED`、`QUALITY_SUPERIORITY_PROVEN=False`、`SUPER_GENERAL_LLM_CLAIM=False`、`WORLD_FIRST_CLAIM=False`。不宣称全轴超、SOTA、首创。
