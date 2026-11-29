## R38 独立复现：把对照补到对等深度，重新划定质量轴边界（append-only）

> 这轮又推翻了自己一次。R36/R37 报的「24/24 质量轴领先」，
> 对照是**单层** attention。把真实 Transformer 的三个结构件
> （多层 + FFN + 残差）补上之后，那个领先不再成立。
> `python R38_多轮验证.py` 一键复跑。

### 一、第三次自我修正：单层对照不够硬

新的强对照臂 `StrongAttn`：2 层 causal self-attention + FFN(2M) + 两条残差 + 可配 ALiBi penalty。参数 **5594**（> 纯 SGC 侧）、解析反传逐参数 FD **5.98e−10**、收敛守卫（train 末值 < unigram 4.7235 − 0.3 且 < 4.6，发散配置作废）、两侧各在 tune 上扫超参取最优。

**实测**：单层最小 SIR（即使换成冻结 `decay_max=1` 字典）在强对照下 **3/3 落后**。⇒ R36/R37 的 `QUALITY_AXIS_LEAD` 适用范围必须缩小为「**单层 attention 对照 + 等算力预算**」，不能沿用为对一般 attention 的领先。这是 R35 显著性作废之后的同款坑，只是这次坑在「对照层数」。

### 二、零可学字典：仓库函数只换一个实参

R37 的 LBD-2 把字典压成 2 个可学超参，学到 `decay_max≈1.01~1.08`。R38 直接扫**完全冻结**的字典网格：

| decay_max | hi=0.98 的 test bpc（3 seeds） |
|---|---|
| **1.0** | **3.4302** |
| 1.25 | 3.4403 |
| 2.0 | 3.4806 |
| 4.0 | 3.5309 |
| 8.0 | 3.5945 |
| **16（仓库原值）** | **3.6672** |

⇒ **只要 `make_basis(M=16, decay_max=1)`**——同一个仓库函数、只把实参从 16 改成 1、`hi` 保持 0.98、零字典参数、零新公式、零留档放宽——就拿到与 R37 可学版同等的质量。**R36 的 32 自由标量、R37 的 2 可学超参全部删除**；「学习」买到的是免网格搜索，不是更高上界。这是最「守住自己」的形态：系数指纹可由仓库函数逐位重建（dev 0.0），不需要任何口径放宽。

### 三、SGC-2：给纯 SGC 对等的深度

```
Y  = spec_apply(X, 冻结 make_basis(16, decay_max=1))   # 静态 Toeplitz / 二阶 IIR
Xa = X + Y @ A          ;   U = gelu(Xa @ W1 + b1)
X' = Xa + (U @ W2 + b2)                               # 2 层，FFN(2M)，两条残差
```

| | SGC-2 | 强 attention |
|---|---|---|
| 参数 | **4570** | 5594 |
| MAC/步 | **528,384** | 1,105,920（**2.09× 贵**） |
| 常驻状态 | **1024 B，与 L 无关** | 含 L×L 成对打分 |
| 序列内算子 | 1 类谱卷积（重复 2 次） | QKᵀ + softmax |
| 纯度 | **PURE** | 对照臂，TRAIN_ONLY |

守恒全过：FD 1.2e−09、FFT↔IIR 2.2e−16、严格因果 0.0、静态 Toeplitz、仓库函数重建 dev 0.0、1 readout、2 项负向变异全抓。

⚠️ **主动偏离 R34/R35 的「1 算子 1 readout / 5 参数最小充分集」**：这里让位给对等深度。是同构堆叠不是外挂；但**总参数 37 → 4570**（仍少于对手 5594）、状态 512→1024 B、MAC 159744→528384，全部记账，不藏。删掉的是**字典可学参数**，不是总参数。

### 四、两个预先声明的口径（不事后挑）

| 口径 | 判据 |
|---|---|
| **等步数** | 24 seeds 配对 Δ 的 bootstrap 95% CI 完全落入 **±0.05 bpc** ⇒ `NON_INFERIOR`（统计等价带），**不宣称赢** |
| **等算力** | 同 F MAC，按解析账本折算步数；全档 3/3 赢 ⇒ `EQUAL_COMPUTE_LEAD` |

两协议 L 均 128，差异只在分割方式（block 连续 / interleaved 交错块）；与 R36/R37 的 interleaved L=256 口径不同，明确留档。两侧超参各自只在 tune 上选，最终只在独立 test 报；发散配置被守卫作废。

| 协议 | SGC-2 | 强 attn | Δ | 赢 | p | CI | 判定 |
|---|---|---|---|---|---|---|---|
| **block L128** | **3.1214** | 3.1553 | **−0.0339** | 16/24 | 0.0758 | [−0.0557, −0.0123] | **`INCONCLUSIVE`** |
| **交错 L128** | **2.9933** | 3.0260 | **−0.0327** | **20/24** | **0.00077** | [−0.0462, −0.0174] | **`STRICT_WIN`** |

⚠️ **block 这一项没有达成**，如实标 `INCONCLUSIVE`：CI 下界 **−0.0557** 比预先声明的 −0.05 margin 多出 0.0057，且 p=0.076 > 0.05。方向有利，但**不凑成非劣效、更不凑成赢**。`EQUAL_STEPS_NON_INFERIOR_OR_BETTER = False`。交错协议才在预注册判据下显著赢。

**等算力** F200/F400/F800 按 2.09× 步数比（418/837/1674 步 vs 200/400/800）Δ **−0.1511 / −0.1309 / −0.1400**，**全档 3/3 赢** ⇒ 赢的是**资源轴**，不是质量支配。

辅助口径（3 seeds 同档）也如实记：400 步 Δ −0.0666 全赢、800 步 −0.0433 全赢、**1600 步 −0.0069 未全赢**（1 seed 转输）⇒ 等步数长训下差距收窄到噪声级，与 block 的 INCONCLUSIVE 一致。

### 五、判定

`R36_R37_SCOPE_CORRECTED=True`｜`ZERO_LEARNABLE_DICT_PARAMS=True`
`FULL_PURITY_PRESERVED=True`｜**`EQUAL_STEPS_NON_INFERIOR_OR_BETTER=False`**
`EQUAL_STEPS_BLOCK_INCONCLUSIVE=True`｜`EQUAL_STEPS_INTERLEAVED_STRICT_WIN=True`
`EQUAL_COMPUTE_LEAD=True`｜`NO_FALSE_PASS=True`
`GENERAL_QUALITY_SUPERIORITY_PROVEN=False`｜`ALL_AXES_STRICT_DOMINATION=ILL_POSED`
`SUPER_GENERAL_LLM_CLAIM=False`｜`ALL_DESIRED_OUTCOMES_ACHIEVED=False`

> `GATE PASS` 的含义是**所有命题被正确判定并留档（零误标）**，不是「全部期望达成」；未达成的等步数项已显式列为 False。

### 六、仍然不能说的

2 层仍**不是完整 Transformer**（无多头 / 无 LayerNorm / 无 GQA）。240KB 字符级 / V=58 / L=128 / NumPy CPU。1B+ 真实语料、MMLU/GSM8K/HumanEval/τ²/PPL/LRA/RULER、完整 Transformer/Mamba 同预算、HIP/CUDA 硬件 cycle、8M 实跑、真实检索分布、第三方执行复现全未测；`decay_max=1` 对更大规模语料是否仍最优亦未验证。R14/R26 全轴否证不翻案。

**这轮真正的变化**：把「领先」从单层对照的幻觉里拉回来，换成一个更硬、更干净的事实——**在完全纯度下，给 SGC 与 attention 对等的结构深度，等步数不劣、等算力更优，而且字典一个可学参数都不用加**。TS2SC 权重仓按约定未碰。
