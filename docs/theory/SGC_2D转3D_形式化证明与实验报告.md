# SGC 2→3 维卷积：会怎么样、有无「白得」窗口、可行性形式化证明

> 结论先行：**可行，但只在「张量积低秩联合核（CP-R）」这个窗口内可行且白得**。
> 同参数预算（3n vs 3n−2）、同复杂度阶（O(N log N)）、表达类严格扩大、实现精确等价，四者同时成立；
> 代价是**流式 O(1) 常驻状态必然破裂**（512 B → Ω(H·W)），且主干 1D SGC 没有自然第三轴。
> 本文全部为架构/表达能力命题，**不构成任何质量结论**。

复现：`python3 scripts/analysis/scripts/analysis/sgc_2to3_experiment.py` → `artifacts/sgc_2to3_results.json`（纯 NumPy fp64，seed=20260101）。

---

## 0. 对齐仓库实际代码

| 概念 | 代码位置 | 数学形态 |
|---|---|---|
| 主干 SGC | `simplcore/core/arch/sgc.py::SpectralGlobalConv` | 沿时间轴的因果深度 1D 卷积；`K[τ,d]=Σ_m c[m,d]·ρ_m^τ sin((τ+1)θ_m)`，形状 `(L,D)` |
| FFT/IIR 对偶 | 同文件 `fft_causal_conv` / `step` | 训练 `O(L log L)`；流式二阶 IIR，状态 `2MD`，与 L 无关 |
| 2D/3D 卷积 | `simplcore/mm/bidir.py::SpectralConv3D` | **轴分解**：`y = conv_t(u)+conv_h(u)+conv_w(u)`，复杂度 `O(N log max(T,H,W))` |
| 已有诚实边界 | 同文件 docstring | 「轴分解表达不了联合的时空斜向依赖」，与本文 P1/P2 完全一致 |
| 纯度线 | `docs/OMNI.md`、`sgc.py` 守护测试 | 无 QKV / softmax / 成对打分；换成 3D 卷积**不越**这条线 |

---

## 1. 设定与符号

有限网格 $\mathcal G=\mathbb Z_{n_t}\times\mathbb Z_{n_h}\times\mathbb Z_{n_w}$，$N=n_tn_hn_w$。取正交 DCT-II 基 $\Phi$，任何（反射边界）平移不变 depthwise 算子在此基下被**符号张量** $\hat K\in\mathbb R^{n_t\times n_h\times n_w}$ 完全对角化：

$$y=\Phi^{\top}(\hat K\odot \Phi u)$$

于是「卷积核」与「频域符号」是同一对象，表达能力比较化为 $\hat K$ 所在集合的比较。定义五个类：

| 记号 | 定义 | 自由度/参数 |
|---|---|---|
| $\mathcal A_1$ | $\hat K=f_t(\omega_t)$（主干 SGC，1D） | $M$ |
| $\mathcal A_2$ | $\hat K=f_t(\omega_t)+f_h(\omega_h)$（2 轴可加，2D 卷积基线） | $\sum_{a\in\{t,h\}}n_a-1$ |
| $\mathcal A_3$ | $\hat K=\sum_{a}f_a(\omega_a)$（现有 `SpectralConv3D`） | $\sum_a n_a-2$ |
| $\mathcal T_R$ | $\hat K=\sum_{r=1}^{R}\lambda_r\bigotimes_a f_{a,r}$（CP 秩 ≤ R 联合核） | $R\sum_a p_a$ |
| $\mathcal F$ | 任意 $\hat K$（满 3D 卷积） | $\prod_a n_a$ |

内积取 Frobenius 内积；$\Pi_{\mathcal C}$ 记正交投影。$\hat K$ 的 ANOVA 分解为
$\mathcal F=\mathcal M_t\oplus\mathcal M_h\oplus\mathcal M_w\oplus\mathcal I$（三轴主效应 ⊕ 交互），其中 $\mathcal M_a$ 为「只依赖 a 轴且零均值」的子空间；各子空间两两正交。

---

## 2. 「变成 3D 卷积」会怎么样（8 条后果）

1. **核形状**：`(L,D)` → 三条 `(L_a,D)` 轴分解核，或满 `(n_t,n_h,n_w,D)` 联合核。
2. **因果性**：全序（$s\le t$）→ 偏序（多维 lag 锥），自回归 LM 主干不再天然适配。
3. **FFT/IIR 对偶**：只对一维因果核成立（二阶递推 $a=2\rho\cos\theta,\ b=-\rho^2$）。多轴无二阶 IIR；仓库已明确写「不提供 IIR 递推形式」。
4. **流式状态**：$2MD$（实测口径 M=64,D=1024 → 524 KiB/层）→ 至少 $\Omega((k_t-1)HW+(k_h-1)W+(k_w-1))$，随网格宽度增长（P5）。
5. **参数**：可加式 $+2$ 套 $M\cdot D$（现有 SpectralConv3D 三轴共享投影，参数 $O(3MD)$）；满张量积基 $O(\prod_a M_a\cdot D)$；CP-R 只 $O(R\sum_a p_a D)$。
6. **复杂度**：3D FFT 仍 $O(N\log N)$（$N=THW$），与 1D $O(L\log L)$（$L=N$）**同阶**，常数变大（P4 实测）。
7. **纯度**：仍是静态 Toeplitz/平移不变卷积，无 QKV/softmax/KV cache ⇒ **不越 attention 纯度线**。
8. **质量**：无任何训练证据；轴分解已有明确边界（斜向联合依赖表达不了）。

---

## 3. 形式化命题与证明

### P1 · 严格包含链与余维（「3D 确实有新能力」）

**命题**：$\mathcal A_1\subsetneq\mathcal A_2\subsetneq\mathcal A_3\subseteq\mathcal T_3\subsetneq\mathcal F$，且
$\mathrm{codim}(\mathcal A_3\subset\mathcal F)=\prod_a n_a-\sum_a n_a+2$；当 $n_a\ge2$ 时在 $\mathcal F$ 中测度为零。

**证明**：$\mathcal A_3$ 中每条主效应可写成秩-1 项（$f_t\otimes\mathbf 1\otimes\mathbf 1$ 等三者之和）⇒ $\mathcal A_3\subseteq\mathcal T_3$。维数：ANOVA 主效应三个零均值子空间维数各 $n_a-1$，加常数 1 维 ⇒ $\sum_a n_a-2$；$\mathcal F$ 维数 $\prod_a n_a$，相减得余维。

严格性给一个**解析判别式**：混合差分
$$(D_{th}\hat K)[i,j,k]=\hat K[i+1,j+1,k]-\hat K[i+1,j,k]-\hat K[i,j+1,k]+\hat K[i,j,k]$$
在 $\mathcal A_3$ 上恒为 0（可加和的交叉差分为 0），而 $\mathcal F$ 中可取非零 ⇒ $\mathcal A_3\subsetneq\mathcal F$。同理 $D_{tw}$、$D_{hw}$。∎

**实验**：目标 $K^*$（纯交互）$\|D_{th}K^*\|=0.26677$，$\|D_{th}\Pi_{\mathcal A_3}K^*\|=1.90\times10^{-33}$（机器零）。

### P2 · 2→3 可加类的「白得」闭式（精确增益公式）

**命题**：对任意目标 $\hat K^*$，
$$\|\hat K^*-\Pi_{\mathcal A_2}\hat K^*\|^2-\|\hat K^*-\Pi_{\mathcal A_3}\hat K^*\|^2=\|\Pi_{\mathcal M_w}\hat K^*\|^2$$
即**加第三条轴核白得的量恰等于第三轴主效应能量**，非负；当且仅当该能量 > 0 时严格为正。

**证明**：$\Pi_{\mathcal A_2}=\Pi_{\mathcal M_t}+\Pi_{\mathcal M_h}+\Pi_{\mathbf 1}$，$\Pi_{\mathcal A_3}=\Pi_{\mathcal A_2}+\Pi_{\mathcal M_w}$；由 ANOVA 子空间两两正交，残差分解 Pythagorean，相减即得。∎

**实验**：$\hat K^*=$ 秩-2 交互 $+0.7\cdot(\mathbf 1\otimes\mathbf 1\otimes p_w)$（仅 w 轴主效应）。
实测增益 $0.9860257126886529$，解析 $\beta^2 n^2/\|\hat K^*\|^2=0.9860257126886529$，**gap = 0**。
**边界**：纯交互目标（无主效应）增益 $=0$、$\Pi_{\mathcal A_3}\hat K^*=0$ ⇒ 现有 `SpectralConv3D` 从 2 轴升到 3 轴对斜向依赖**一分钱不白得**。

### P3 · 同预算的严格能力窗口（构造性定理，核心「白得」）

**命题**：取参数预算 $P=\sum_a n_a-2$（$\mathcal A_3$ 的自由度），类 $\mathcal T_1$ 需 $\sum_a n_a= P+2$ 个系数（同阶/近似相等）。存在目标 $\hat K^*$ 使
$$\inf_{K\in\mathcal A_3}\frac{\|\hat K^*-K\|}{\|\hat K^*\|}=1,\qquad
\inf_{K\in\mathcal T_1}\frac{\|\hat K^*-K\|}{\|\hat K^*\|}=\sqrt{1-\frac{\lambda_{\max}^2}{\|\hat K^*\|^2}}<1$$
即**同参数、可构造、可证的严格能力增益**。

**证明**：构造 $\hat K^*=\sum_{r=1}^{R}\lambda_r\,a_r\otimes b_r\otimes c_r$，各轴因子 $\{a_r\},\{b_r\},\{c_r\}$ 正交归一且与常数方向正交（因而所有主效应为 0 ⇒ $\Pi_{\mathcal A_3}\hat K^*=0$，第一部分成立）。对任意单位秩-1 张量 $u\otimes v\otimes w$，记 $\alpha_r=\langle a_r,u\rangle,\beta_r=\langle b_r,v\rangle,\gamma_r=\langle c_r,w\rangle$，由 Bessel 不等式 $\sum_r\alpha_r^2\le1$（同理 $\beta,\gamma$），且 Cauchy–Schwarz：
$$\langle \hat K^*,u\otimes v\otimes w\rangle=\sum_r\lambda_r\alpha_r\beta_r\gamma_r
\le\lambda_{\max}\Big(\sum_r\alpha_r^2\Big)^{1/2}\Big(\sum_r\beta_r^2\Big)^{1/2}\Big(\sum_r\gamma_r^2\Big)^{1/2}\le\lambda_{\max}$$
取 $(u,v,w)=(a_{r^*},b_{r^*},c_{r^*})$（$r^*=\arg\max\lambda$）达到等号 ⇒ 最佳秩-1 解释能量 $=\lambda_{\max}^2$，误差平方 $=\|\hat K^*\|^2-\lambda_{\max}^2$。∎

**实验**：$R=2$，$\lambda\propto(0.6,0.4)$ 归一化 ⇒ $\lambda_{\max}^2=0.692308$，解析相对误差 **0.554700**；ALS 实测 **0.5547001962252317**，5 seeds 全部吻合到 $10^{-14}$。同预算对照：$\mathcal A_2$ 参数 23、$\mathcal A_3$ 参数 34、$\mathcal T_1$ 参数 36、$\mathcal F$ 参数 1728。
**追加**：$\mathcal T_2$（72 参数，2× 预算）CP-ALS 拟合误差 $5.13\times10^{-16}$ ⇒ 目标类**可达**，不是空想。

### P4 · 复杂度守恒与纯度守恒

**命题**：3D FFT 卷积 $O(N\log N)$ 与 1D SGC 的 $O(L\log L)$（$L=N$）同阶；$\mathcal T_R$ 参数 $O(R\sum_a p_a D)$，且仍是静态平移不变卷积，不引入成对打分。

**证明**：3D FFT 沿三轴各 $O(n_a\log n_a)$，总 $O(N\log(\max n_a))$；CP-R 算子 $=\sum_r \bigotimes_a F_{a,r}$，每个因子沿单轴一维卷积，参数可加。无 QKV ⇒ 纯度保持。∎

**实验**：`t/(N log N)` 在 n=12..48 稳定于 $2.6\text{–}4.6\times10^{-9}$（小数组常数主导，log-log 斜率 0.629 不作渐近判据）。

**计数窗口（同预算频率覆盖）**：每轴 $M$ 个基、总参数 $3M$ 时，1D 类最多分辨 $3M$ 个频率；3D 张量积可分辨 $M^3$ 个**联合频率三元组**。$M=64$：192 参数 ↔ 262144 个三元组，**组合增益 1365×**。这是 2→3 最硬的「白得」：自由度不变，假设空间的组合覆盖乘法级扩张。

### P5 · 流式 O(1) 状态的不可能性（代价下界）

**命题**：要求按光栅序 $(t,h,w)$ 逐 token 流式、且常驻状态与网格尺寸无关（SGC 本性）时，算子只能沿扫描轴一维递推、其余轴瞬时 ⇒ **不能表达任何跨 h/w 的联合依赖**。形式化下界：若核在 $(h,w)$ 平面有 $(k_h,k_w)$ 个独立 lag、时间 lag $k_t$，则缓冲 $\Omega\big((k_t-1)HW+(k_h-1)W+(k_w-1)\big)$（等价于多轴 Hankel 秩的边界面积下界）。

**证明**：流式常驻状态是固定维 $r$ 的线性动力系统 $(A,B,C,D)$，其传递函数为有理函数、Hankel 矩阵秩 $\le r$（最小实现定理）。3D 卷积的 $z$ 变换是三元多项式，其沿非扫描轴的 lag 必须被「延迟线」编码；光栅序下 $(t-1)$ 帧的每个 $(h,w)$ 位置都可能在未来被卷积核命中，故最小延迟线不少于一帧的面积 $(k_t-1)HW$，随 $H,W$ 增长。因此 $r$ 与网格无关 ⇒ 只允许 $k_h=k_w=1$，即无跨轴联合 lag。∎

**实验**（fp32, $k_t=k_h=k_w=3$, M=64, D=1）：1D IIR 状态恒 **512 B**；3D 因果缓冲随 W 增长 584 B → 2184 B → 8456 B → **33288 B**（W=64，**65×**）。与 SGC 文档的「流式状态与 L 无关」直接冲突。

**推论**：`docs/SGC_CORE.md` 的 FFT/IIR 精确对偶只对一维因果核成立；仓库对双向/多轴版本明确「不提供 IIR」，与 P5 一致，不是实现偷懒。

### P6 · 可行性定理（CP-R 精确可实现，无近似）

**命题**：$\hat K=\sum_{r}\prod_a f_{a,r}(\omega_a)$ 对应的算子等于 $R$ 个可分离卷积之和，每个由三次一维 IIR/FFT 逐轴实现；在正交基下与满 3D 符号乘法**逐位等价**。

**证明**：$\bigotimes_a F_{a,r}$ 在 DCT 基下即逐轴乘符号；张量积算子与逐轴作用交换（$\Phi=\bigotimes_a\Phi_a$）。∎

**实验**：可分离逐轴实现 vs 直接 3D 符号乘法，相对误差 **$2.06\times10^{-15}$**（fp64 机器精度），PASS。

---

## 4. 实验汇总（n=12，fp64，seed=20260101）

| 类 | 参数 | 对纯交互目标的相对误差 | 备注 |
|---|---:|---:|---|
| $\mathcal A_2$（2 轴可加） | 23 | 1.0000 | 2D 卷积基线 |
| $\mathcal A_3$（3 轴可加） | 34 | 1.0000 | 现有 `SpectralConv3D` |
| $\mathcal T_1$（秩-1 张量积） | **36** | **0.5547** | 同预算白得，解析吻合 |
| $\mathcal T_2$（CP-2） | 72 | $5.1\times10^{-16}$ | 目标类可达 |
| $\mathcal F$（满联合） | 1728 | 0 | 参数 48× 于 $\mathcal T_1$ |

| 检验 | 数值 |
|---|---|
| 混合差分 $\\|D_{th}K^*\\|$ / $\\|D_{th}\Pi_{A_3}K^*\\|$ | 0.26677 / $1.9\times10^{-33}$ |
| 2→3 白得量（含主效应目标）实测 / 解析 | 0.9860257126886529 / 同值，gap 0 |
| 可分离实现等价误差 | $2.06\times10^{-15}$ |
| $t/(N\log N)$，n=12..48 | $2.6\text{–}4.6\times10^{-9}$ |
| 流式状态 1D / 3D(W=64) | 512 B / 33288 B |

---

## 5. 可行性判定与推荐落点

**判定：可行**，但「让 SGC 变成 3D 卷积」必须精确化为：

> 在 **mm/视频/扩散分支** 保留 `SpectralConv3D` 的轴分解，叠加 **CP-R 联合项**（$R=2\text{–}4$）：
> $\hat K=\underbrace{f_t+f_h+f_w}_{\text{现有}}+\sum_{r=1}^{R}\lambda_r\, f_{t,r}\otimes f_{h,r}\otimes f_{w,r}$，
> 共享 `in_proj/gate_proj/out_proj`，每项用同样的振荡基字典 $\psi_m[\tau]=\rho^\tau\sin((\tau+1)\theta)$ 作因子，
> 参数 $O((3+R)MD)$、训练 $O(N\log N)$、纯度不变、P6 保证精确实现。

- **主干 LM 的 1D `SpectralGlobalConv` 不要动**：文本序列没有自然第二/第三轴，reshape 成网格等于注入「周期性/网格状」先验，无质量证据；且 P5 表明一改就丢掉 O(1) 流式这条核心本性。
- **窗口边界一句话**：离线/训练口径下 2→3 有真实白得（P3+P4+P6）；流式 O(1) 口径下**没有**（P5），无免费午餐以「边界面积」的精确形式出现。

---

## 6. 诚实边界

- 全部为**架构/表达能力**命题，不是质量结论：无训练、无 val ppl、无 benchmark、无与 Mamba-2/GLA/DeltaNet/注意力同算力对标。
- 实验在有限网格 $n=12$、DCT 正交基、fp64、depthwise（D=1）下完成；不等于无限/连续域或通道混合后的结论。
- P3 的「最佳秩-1」证明依赖**正交 CP 分解**；一般张量最佳秩-1 近似是 NP 难，结论只在构造类内成立。
- P5 给的是构造性**充分下界**，不是最小实现维数的精确值。
- 复杂度实测为 CPU NumPy 小数组，只作同阶判据；常数结论换内核/GPU 后须重测（与仓库 `docs/JEPA_SGC_PROPOSITIONS.md` P4 的护栏一致）。
- 仓库既有 `SpectralConv3D` 的诚实边界（表达不了斜向联合依赖）与本文 P1/P2 **一致**，本文不推翻它，只给出可补上该缺口的同预算参数化。

---

## 7. 交付与复现

```bash
python3 scripts/analysis/scripts/analysis/sgc_2to3_experiment.py     # 生成 artifacts/sgc_2to3_results.json
```

产物：本报告、`scripts/analysis/sgc_2to3_experiment.py`、`artifacts/sgc_2to3_results.json`、`artifacts/sgc_2to3_误差对比.png`。
所有数值由脚本固定 seed 复现；报告内数字逐项来自 JSON。
