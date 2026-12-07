## R36 独立复现：让质量轴上领先（append-only）

> 承接 R35 交付后的问题：「质量轴还差多远」。这轮先把尺子架到最硬，
> 发现上一轮的领先站不住；不换判据，改架构，再在同一套强化基线下重比。
> `python R36_多轮验证.py` 一键复跑。

### 一、先说难看的：R35 的 `p=0.00317` 作废了

R35 用 `SIR 3.7093 vs attention 3.7463`（11/12，p=0.00317）报了质量轴显著。
R36 把对照臂的三根软肋逐条修掉：

- `_control` 的 `Wd=D+H+K=20`，但 `feat` 只有前 `min(M,Wd)=16` 维被填充 ⇒ **4 个恒零死维**，对应 W 的四列永远学不到；改成 `Wd=M=16`。
- 两臂原来都固定 `lr=0.05 / 400 步`；现在给 attention **3 penalty × 4 lr × 4 步数 = 48 组网格**，逐 seed 取自身最优。
- 原来用同一个 val 选超参又报数；现在 **train / tune / test 三分割**，超参只在 tune 选，最终只在独立 test 报。

**两种口径明确分开，不混用**：

| 口径 | attention vs SIR |
|---|---|
| 扫描阶段，逐 seed 各自 48 组最优（对手上限） | tune **3/3 赢**（3.3197/3.4689/3.3995 vs 3.4408/3.5621/3.4350） |
| 最终 24 seeds 用的固定全局配置 | tune 2/3（seed2 略输），**独立 test 3/3 赢**（+0.0431/+0.0164/+0.0571 bpc） |

> ⚠️ **自我修正**：R35 的显著性来自「对手欠调」，和 v11 那次「给 attention 2× 步数我方转输 +0.2689」是同一个坑。该结论降级为「弱基线下的方向一致」，`DEPRECATED_R35_QUALITY_LEAD` 留档作废。这不是换判据宣布胜利的理由。

### 二、不换判据，改架构：LBD（可学谱字典）

唯一还能动、且不破坏任何结构性质的地方是 **SGC 自己的谱字典**。仓库 `make_basis` 手挑了 M 个阻尼振荡基：

```
K[τ,j] = ρ_j^τ · sin((τ+1)θ_j)
a=2ρcosθ, b=−ρ², c=sinθ        ⇒ 二阶 IIR，FFT↔IIR 对偶
```

LBD 把 `(ρ_j, θ_j)` 变成 **训练期可学、推理期冻结** 的 2M=32 个标量（`ρ=sigmoid(lr)`、`θ=0.02+(π−0.04)sigmoid(lt)`）。因为 `K` 仍严格是二阶 IIR 的冲激响应，用学到的 `(ρ,θ)` 重算 `(a,b,c)` 后：

| 守恒 | 状态 |
|---|---|
| 静态 Toeplitz / LTI（推理冻结，不随输入变） | ✅ 系数指纹跨输入 dev **0.0** |
| FFT ↔ IIR 对偶 | ✅ dev **2.0e-15** |
| 严格因果 | ✅ dev **0.0** |
| 纯度 PURE（零禁用算子 + 2 项负向变异） | ✅ |
| IIR 常驻状态 | ✅ **512 B**，与 L/R 无关 |
| 1 序列混合算子 / 1 readout / MAC | ✅ 与 R35 完全相同，推理零额外 |
| 训练后字典 BIBO 稳定（`ρ_max` 0.65~0.70 < 1） | ✅ 3/3 |
| 字典梯度 FD | ✅ `1.6e-09 / 7.6e-10` |

**参数账本**：SIR 2005 → LBD **2037**（+32），强化 attention **2815**。attention 参数更多却落败 ⇒ 「LBD 赢是因为多 32 个参数」被排除。

⚠️ **主动放宽的唯一一条守恒**：`coeff_fingerprint_dev = 0.0`（与仓库 `FrozenSGC` 固定 `(a,b,c)` 逐位一致）**不再成立** —— 学到的字典本来就不是手挑那组。这是「让 SGC 自己学自己的核」，不是挂外挂；R26 已澄清静态核不是纯度定义的一部分。明确留档，不偷偷改口。

### 三、质量轴：同一套强化基线，24 seeds × 两协议

超参全在 tune 选、最终只在独立 test 报；判据**预先声明**：24 seeds 中 ≥20 赢 ∧ 精确单侧二项 p<0.05 ∧ bootstrap CI 上界<0 ∧ |Cohen dz|≥0.30 ∧ 等算力全档赢。

| 协议 | LBD | 强化 attention | SIR | Δ vs attn | 赢 | p | CI 上界 | dz |
|---|---|---|---|---|---|---|---|---|
| **block / L=128** | **3.3323** | 3.5557 | 3.6196 | **−0.2234** | **24/24** | 5.96e−08 | −0.2035 | 4.48 |
| **interleaved / L=256** | **3.1450** | 3.3251 | 3.4296 | **−0.1800** | **24/24** | 5.96e−08 | −0.1697 | 6.65 |

**等算力与等步数**：按解析 MAC 账本，LBD 159,744 MAC/步、强化 attention 更高；F200/F400/F800/F1600 四档（Δ −0.21~−0.28）与 400/800/1600 同档**全部 3/3 赢** ⇒ 不是「靠便宜多跑几步」。

### 四、★ 关键负结果：增益不是「学到了什么」

消融三臂（同一独立 test）：`SIR` 手挑字典冻结、`random_dict` 随机 `(ρ,θ)` 冻结但仍训其余参数、`LBD` 字典可学。

- LBD − SIR = **−0.2726 bpc**（大）
- LBD − random_mean = **−0.0187 bpc**（小）
- 进一步扫 **每 seed 8 组独立随机字典**：最佳随机字典 **3/3 seeds 都略优于 LBD**（3.3296/3.4064/3.4119 vs 3.3324/3.4359/3.4257）

> **不能说**「增益来自学到适配语料的谱响应」。真正成立的是：**仓库 `make_basis` 手挑的谱字典是质量瓶颈**；只要允许字典自由（哪怕随机冻结），纯静态 Toeplitz SGC 就能在强化基线下领先 attention。LBD 提供的是**端到端可学 + 确定性 + 可复现**，不提供「比随机字典更优」。这条负结果留档，不包装。

### 五、判定

`R35_LEAD_DEPRECATED=True`｜`ATTN_UNDERTUNED_WAS_REAL=True`
`QUALITY_AXIS_LEAD_UNDER_STRENGTHENED_BASELINE=True`（预先声明判据、对手 48 组最优超参、三分割独立 test、24 seeds 两协议、等算力/等步数全档）
`LBD_NOT_BETTER_THAN_BEST_RANDOM=True`｜`GAIN_IS_DICT_FREEDOM_NOT_LEARNING=True`
`GENERAL_QUALITY_SUPERIORITY_PROVEN=False`｜`ALL_AXES_STRICT_DOMINATION=ILL_POSED`｜`SUPER_GENERAL_LLM_CLAIM=False`｜`WORLD_FIRST_CLAIM=False`

### 六、仍然不能说的

240KB 字符级 / V=58 / 单层 attention 对照 / NumPy CPU / 无 1B 训练。MMLU / GSM8K / HumanEval / τ² / PPL / LRA / RULER、完整 Transformer / Mamba 同预算、多层 attention、HIP/CUDA 后端与硬件 cycle、真实检索请求分布、第三方执行复现 —— **一项没做**。`QUALITY_AXIS_LEAD` 量的是这把尺子上的领先，不是「通用 LLM 超过 attention」。

**这轮真正的变化**：质量轴第一次在「对手也调到最好」的前提下 24/24 领先；代价不是堆模块，而是发现瓶颈一直在 SGC 自己手挑的那组基里。
