# SGC 多模态分支换 CP-R 联合核 + 1D 文本 / 多维卷积共存路线：形式化证明与实验

> **一句话结论**：两件事都成立，而且第二件**已经是仓库现状**。
> `simplcore/mm/mot.py::SGCMoT` 就是「文本段因果 1D SGC + 视觉段双向谱卷积、一条残差流、两套 FFN」的共存实现；
> 缺的只是把视觉段从「1D 双向 / 3 轴可加」升级为「可加 + CP-R 联合核」，并显式管理 `grid` 段。
> 替换面精确落在 **mm 包内 7 个调用点**，主干 `registry.py::_build_sgc` / `SGC_FAMILY` / 署名 / 守护测试**逐位不动**。
>
> 在完整架构口径下，上一轮 P5 的「O(1) 流式状态必然破裂」被**限制在视觉域**：文本 LLM 解码路径的状态恒 `2M`，
> 不随视觉网格变化 —— 这就是「SGC 只是底架、SimplCore 才是完整形态」这句话的形式化版本：
> 不可兼得的两种本性按域分开，各自只在需要它的分支里声明。

复现：`python3 scripts/analysis/scripts/analysis/sgc_coexist_experiment.py` → `artifacts/sgc_coexist_results.json`（纯 NumPy fp64，seed=20260102，约 3 秒）。
前置报告：`docs/theory/SGC_2D转3D_形式化证明与实验报告.md`（P1–P6）。

---

## 0. 仓库实际接线（静态核对，非推测）

| 层 | 文件 | 现状 |
|---|---|---|
| 主干 mixer 注册表 | `core/arch/registry.py` | `_build_sgc` 只产 `SpectralGlobalConv` / `UnifiedSGC` 等 1D 家族；`SGC_FAMILY` 管别名/纯度 |
| 主干块 | `core/model/model.py::SimplCoreBlock` | `build_mixer(config)` → 1D mixer + SwiGLU |
| **共存实现** | `mm/mot.py::SGCMoT` | `text_mix = SpectralGlobalConv`（因果）+ `vis_mix = SegmentBidirectionalConv`（段内双向），`text_ffn` / `vis_ffn` 各一套，**一条残差流、一次前向** |
| 视觉/扩散块 | `mm/blocks.py::SGCMMBlock(mode="3d")` | `self.mixer = SpectralConv3D(...)`，契约 `mixer(x, grid)` |
| 视觉 3D 核 | `mm/bidir.py::SpectralConv3D` | 三轴**可加**：`y = conv_t(u)+conv_h(u)+conv_w(u)`，`O(N log max(T,H,W))`；docstring 自承「表达不了联合的时空斜向依赖」 |
| 分段隔离 | `mm/bidir.py::SegmentBidirectionalConv` | 按段切 → 段内双向 → 拼回；**核按段长物化** |
| 纯度审计 | `mm/purity.py::audit_purity` | 扫子模块类名 + 参数名的 attention hints，带负控 |
| 条件注入 | `mm/modulation.py::SpectralCondMixer` | Δcoef 走核读出偏移，不进 QKV 打分 |

`SpectralConv3D(` 的 7 个调用点（脚本静态扫描结果）：
`bidir.py:309`（定义）、`blocks.py:89`、`cost.py:73`、`dit.py:67`、`encoder.py:56`、`omni.py:429`、`video_vlm.py:93`。
**全部在 `simplcore/mm/` 内**，主干 `core/arch/registry.py` 不在其中 —— 这是「局部替换」的直接证据。

契约：`mixer(x: (B,T*H*W,D), grid: (T,H,W)) -> (B,T*H*W,D)`；残差由外层 block 加（`SGCMMBlock` 用 `x + gate*mixed`）。

---

## 1. 直接回答

### Q1：SGC 本身的多模态能不能换成新卷积？

**能，且是最小侵入替换。** 三点理由：

1. mm 层与主干注册表是**两条独立装配路径**：`SGCMMBlock` 直接 `from .bidir import SpectralConv3D`，不查 `build_mixer(config)`。改 bidir.py 不碰 `_build_sgc`。
2. 新 CP-R 项满足同一契约（`(B,N,D)+grid → (B,N,D)`），残差/adaLN/调制/FFN 全在外层，调用点一个签名都不用改。
3. 纯度审计只看类名与参数名；CP-R 组件用 `cp_lambda / cp_factors_t/h/w` 一类命名，负控有效、审计通过（实验第 6 节）。

**推荐的落地形态（融入，不新建家族，对齐仓库「融入不是覆盖」纪律）**：

```
K̂ = (f_t + f_h + f_w)            # 现有 SpectralConv3D 可加项，逐位保留
   + Σ_{r=1..R} λ_r f_{t,r}⊗f_{h,r}⊗f_{w,r}   # 新增 CP-R 联合项，R=2~4
```

`SpectralConv3D` 增加 `cp_rank: int = 0` 旋钮（默认 0 ⇒ 逐位不变、全部既有测试原样通过），
联合项复用同一套振荡基字典 `ψ_m[τ]=ρ^τ sin((τ+1)θ)` 作每轴因子，共享 `in_proj/gate_proj/out_proj`。
参数 `O((3+R)MD)`，训练 `O(N log N)`，纯度不变，P6 保证精确实现（无近似）。

### Q2：1D 文本做 LLM、多维卷积共存如何？

**这就是 `SGCMoT` 已在做的事。** 用户的判断准确：`SpectralGlobalConv` 只是底架（1D 因果 mixer），
SimplCore 的完整形态在 `mm/` + `core/model/` 的装配层。共存不是新设计，而是既有分工：

| 域 | mixer | 本性 |
|---|---|---|
| 文本/理解段 `S_txt` | `SpectralGlobalConv`（1D 因果） | FFT/IIR 对偶、严格因果、`2M` 状态与 L 无关、流式 O(1) |
| 视觉/生成段 `S_vis` | `SegmentBidirectionalConv` → 升级为「可加 + CP-R 3D」 | 段内双向、`grid=(T,H,W)`、离线、`O(N log N)` |

**升级点只有三个**：① 视觉段从「1D 双向」变成「带 grid 的多维」；② 视觉核从「可加」补上「CP-R 联合」；
③ 段描述从 `(start,end)` 扩成 `(start,end,grid)` 以携带网格。文本侧一行不动。

---

## 2. 形式化设定

单条残差流 `x ∈ R^{B×L×D}`，被不相交段分割 `S_txt ∪ S_vis`，`L = L_txt + N_vis`，`N_vis = T·H·W`。
定义分段复合算子（掩码投影 `P_txt, P_vis`，`P_txt+P_vis=I`，`P_txt P_vis=0`）：

$$M(x) = M_{txt}(P_{txt}x) \oplus M_{vis}(P_{vis}x;\ \text{grid})$$

其中 `M_txt` = 1D 因果谱卷积（LTI，冲激响应 `K_txt[τ]=Σ_m c_m ψ_m[τ]`），
`M_vis` = 可加项 `Σ_a f_a` + CP-R 项 `Σ_{r=1}^R λ_r ⊗_a f_{a,r}`，在正交基（DCT/DFT）下由符号张量 `K̂` 对角化。
外层 FFN、norm、adaLN 按段作用（`SGCMoT` 现状）。

---

## 3. 命题与证明

### C1 · 分段复合保持文本域的全部本性

**命题**：`M` 满足 (a) 文本段输出只依赖文本段**因果前缀**；(b) 文本段 FFT/IIR 对偶与 `2M` 状态不变；(c) 视觉段输出只依赖视觉段。

**证明**：`P_txt x` 只取 `x[:, :L_txt]`；`M_txt` 的核支撑 `τ≥0` ⇒ 因果；其对偶来自二阶递推
`a=2ρcosθ, b=−ρ²`（只依赖常数 ρ/θ，与另一段存在与否无关），状态 `2M` 由递推阶数决定。
`P_vis x` 与 `P_txt x` 支撑不交、`M_vis` 按段读取 ⇒ (c)。∎

**实验**：FFT↔IIR 相对误差 `4.15e-16`；扰动文本段未来半段、过去半段输出差 `2.56e-16`；
`2M=32 floats` 在 `L` 与 `3L` 上相同；`leak_vis_to_txt = 0.0`、`leak_txt_to_vis = 0.0`；
视觉段内部双向响应 `0.7033`（设计如此，非泄漏）。

### C2 · 状态账分域（完整形态下的「白得」）

**命题**：共存总常驻状态

$$r_{total} = \underbrace{2MD}_{\text{文本流式，与 }L_{txt},T,H,W\text{ 全无关}} + \underbrace{\Omega\big((k_t-1)HW+(k_h-1)W+(k_w-1)\big)}_{\text{视觉离线缓冲，随网格面积}}$$

且**改变视觉 grid 不改变文本段任一输出数值**。即上一轮 P5 的不可能性下界被隔离在视觉域，不与 LLM 的 O(1) 流式本性冲突。

**证明**：由 C1 的掩码分解，文本递推的最小实现维数只由 `M_txt` 的 Hankel 秩决定，与 `P_vis` 无关；
视觉域按 Hankel/延迟线边界面积下界（前一报告 P5）需 `Ω(HW)`。两段状态空间直和 ⇒ 可加。∎

**实验**（fp32, M=16, D=1, `k=3`）：文本恒 `128 B`；视觉缓冲 584 → 2184 → 8456 → **33288 B**（W=64）；
`grid (6,6,6) → (4,8,8)`（核按段长重建）后**文本段输出差恰为 0.0**。

> 这条是「SGC 只是底架」的严格说法：底架层面的 P5 是全局不可能性；架构层面把不可能性放进**本来就不需要流式**的分支
> （视觉塔/扩散/视频全是离线前向，仓库明确「不提供 IIR 递推形式」），文本 LLM 一分钱代价不付。

### C3 · 增益落在视觉域、文本逐位不变

**命题**：对纯交互（斜向联合）目标 `K*`，可加类误差 `≈1`，秩-1 张量积（同预算量级）误差
`√(1−λ_max²/‖K*‖²)`，CP-R 精确项误差 0；且该增益**不改变文本段任何前向数值**。

**证明**：目标支撑在 `S_vis`；由 C1 掩码分解，`M_txt` 的输入不含 `P_vis x`。
同预算严格增益由前一报告 P3（Bessel + Cauchy–Schwarz，正交 CP 分解下达等号）给出。∎

**实验**（grid 6³，λ∝(0.6,0.4)，正交 lag 因子）：
`A3 可加 0.98497` → `T1 秩-1 0.5547001962252291`（解析 `0.5547001962252293`）→ `CP2 0.0`；
混合差分 `‖D K*‖=1.8662` vs `‖D Π_A3 K*‖=2.17e-17`；可分离逐轴实现等价误差 `4.68e-16`。

### C4 · 纯度与主干守护不变

**命题**：CP-R 项不引入 QKV/softmax/成对打分/N×N 矩阵；`audit_purity` 通过；主干 `SGC_FAMILY`、`_build_sgc` 及其守护测试逐位不变。

**证明**：CP-R 是 `Σ_r λ_r ⊗_a F_{a,r}`，每个因子沿单轴一维卷积（LTI 静态核），无内容相关的成对打分；
由第 0 节静态扫描，替换面 ⊆ `mm/`，与 `core/arch/registry.py` 无调用关系；
参数名取 `cp_lambda / cp_factors_*` 不命中 hints。∎

**实验**：模拟审计 `pure=true, violations=[]`；负控注入 `MultiheadAttention` + `q_proj.weight` 后 `pure=false`（审计器非空检查）。

### C5 · 复杂度守恒

**命题**：共存前向 `O(L_txt log L_txt + N_vis log N_vis)`，与全部 token 拉平做 1D `O((L_txt+N_vis) log(⋯))` 同阶，无 `N²` 项。

**证明**：文本域 `fft_causal_conv` 零填充 `2L`；视觉域三轴 FFT 各 `O(n_a log n_a)`，CP-R 项是 R 次可分离逐轴卷积，
`R` 为常数；两段由掩码拼接，成本可加。∎（前一报告 P4 已实测 `t/(N log N)` 近似常数。）

### C6 · 契约兼容 / 局部可替换

**命题**：存在满足 `mixer(x, grid) → (B,N,D)` 的实现 `CPJointSpectralConv3D`，使 7 个调用点的调用签名与外层残差语义不变。

**证明**：构造即第 1 节形态；CP 项在 DCT/DFT 基下等于逐轴乘符号（P6），输出形状只由输入与 `grid` 决定；
残差、adaLN、`CondMixer` 的 Δcoef 全部在外层 `SGCMMBlock` / `SGCMoT`，不进入新类。∎

### C7 · 时间轴因果边界（必须处理的坑）

**命题**：若 CP-R 的 t 轴因子为**双边**，`SGCWorldModel` 的行波/rollout 语义被破坏：扰动最后一帧会改变过去帧输出；
把 t 轴因子限制为 `lag≥0` 单边即可恢复，且空间轴仍可双向。

**证明**：t 轴 lag 域核 `k_t[τ]` 在 `τ<0` 非零 ⇒ `y[t]` 依赖 `u[t+|τ|]`（未来帧）；置 `τ<0` 为零即因果偏序。∎

**实验**：全双向 CP-R 的过去帧泄漏 `3.0104`；t 轴因果化后 `0.0`。

**静态阅读发现（诚实标注，未在 torch 上实跑）**：`mm/omni.py::SGCWorldModel` docstring 写「转移核是
`SpectralConv3D` 行波（时间轴因果、空间轴双向）」，但 `mm/bidir.py::SpectralConv3D` 的三个 `_AxisSpectralConv`
都用 `fft_full_conv` / 双边核 `ρ^|τ|`，**没有 t 轴因果化**。这意味着未来帧泄漏是既有实现与注释的不一致，
不是 CP-R 引入的；接 CP-R 时必须顺手按 C7 修正（或明确该模型不依赖严格 rollout 因果）。

---

## 4. 实验汇总（seed=20260102，fp64）

| 检验 | 数值 | 判定 |
|---|---:|---|
| 文本 FFT↔IIR 对偶 | `4.15e-16` | ✅ |
| 文本严格因果（未来扰动→过去差） | `2.56e-16` | ✅ |
| 文本状态 `2M`（L / 3L 一致） | 32 / 32 floats | ✅ |
| 视觉→文本 泄漏 | `0.0` | ✅ |
| 文本→视觉 泄漏 | `0.0` | ✅ |
| 视觉段内双向响应 | `0.7033` | ✅ 设计如此 |
| 换 grid `(6,6,6)→(4,8,8)` 文本输出差 | `0.0` | ✅ |
| A3 可 add / T1 / CP2 对斜向目标误差 | `0.985 / 0.5547 / 0.0` | ✅ 解析吻合 |
| 可分离实现 vs 3D 卷积 | `4.68e-16` | ✅ |
| 纯度（含负控） | `pure=true`，负控 `false` | ✅ |
| 全双向 CP-R 过去帧泄漏 / t 因果版 | `3.0104 / 0.0` | ⚠️ 需按 C7 处理 |
| `SpectralConv3D` 调用点 | 7（全在 mm 包） | ✅ 局部替换 |

状态账（fp32）：文本恒 `128 B`；视觉缓冲 W=8/16/32/64 → 584 / 2184 / 8456 / 33288 B，总账 `712 / 2312 / 8584 / 33416 B`，**文本部分恒定**。

---

## 5. 落地路线（按序，全部 opt-in）

1. **`mm/bidir.py`**：给 `SpectralConv3D` 加 `cp_rank=0`（默认 0 逐位不变）+ `cp_t_causal=False`；
   联合项 `Σ_r λ_r ⊗_a f_{a,r}`，因子复用现有振荡基网格，共享投影；参数名避开 purity hints。
2. **`mm/blocks.py`**：`SGCMMBlock(mode="3d")` 透传 `cp_rank`；`mm/cost.py` 参数账同步。
3. **`mm/mot.py`**：`vis_mix` 从 `SegmentBidirectionalConv` 升级为「分段 3D（可加+CP-R）」，
   段描述扩成 `(start,end,grid)`；`text_mix` / 两套 FFN / 残差流**不动**。
4. **`mm/video_vlm.py::TemporalSGCFusion`**：`cp_rank=2` 起步（`decay_max=(32,8,8)` 保持）。
5. **`mm/omni.py::SGCWorldModel`**：`cp_t_causal=True`（C7）；同时修正或澄清既有行波注释。
6. **守护测试补 6 条**：分段零泄漏、换 grid 文本不变、CP-R 可分离等价、纯度+负控、参数账、t 轴因果不泄漏；
   既有 14 条 mm 测试在 `cp_rank=0` 下原样全绿。
7. **不动**：`core/arch/registry.py`、`SGC_FAMILY`、`_build_sgc`、主干 `test_mixer_math` / `test_gates_selective`、
   git 署名（恒 `kino-koki`）。

---

## 6. 诚实边界

- 沙盒**无 torch**，未实例化真实 `nn.Module`；数值台用 NumPy fp64 复刻相同算子口径（1D 因果 IIR/FFT、3D lag 卷积、DCT/lag 域符号、段掩码、纯度 hints）。
  报告中的接线结论来自**静态阅读仓库源码**（第 0 节的调用点、契约、docstring），两路证据互补，但**不等于在真模型上跑通**。
- **无任何质量结论**：无训练、无 val ppl、无生成样片、无 benchmark、无与注意力/Mamba 同算力对标。
  C3 的增益是**表达能力**（对合成斜向目标的逼近误差），不是生成质量。
- P3/C3 的「最佳秩-1」等号依赖**正交 CP 分解**；一般张量最佳秩-1 近似是 NP 难，结论只在构造类内成立。
- 逐样本物化核在 2K 网格上是 `B×(2L-1)×D`，沿用仓库既有边界「明确不做」；CP-R 的 λ/因子是**批共享静态参数**，逐样本语义仍由 adaLN / 门控承担。
- 换分辨率必须**按段长/网格重建核**（`SegmentBidirectionalConv` 既有纪律），实验已照此处理；插值重采样只是数值台口径，真实现应由振荡基参数化按任意轴长物化（`build_kernel(length)` 同款）。
- `mm/omni.py` 行波注释与 `bidir.py` 全双向实现的不一致属静态阅读发现，未在 torch 上实跑确认；落地前需复核。
- 参数账未计 `out_proj/in_proj/FFN/adaLN`，只比 token-mixing 部分（与 `docs/MM_NATIVE_SUPPORT.md` 口径一致）。
- 本轮**未做任何 git 操作、未推送**；产物留在沙盒。

---

## 7. 交付与复现

```bash
python3 scripts/analysis/scripts/analysis/sgc_coexist_experiment.py     # → artifacts/sgc_coexist_results.json
python3 scripts/analysis/scripts/analysis/sgc_2to3_experiment.py        # → artifacts/sgc_2to3_results.json（前置报告）
```

产物：本报告、`scripts/analysis/sgc_coexist_experiment.py`、`artifacts/sgc_coexist_results.json`，
以及前置的 `docs/theory/SGC_2D转3D_形式化证明与实验报告.md`、`scripts/analysis/sgc_2to3_experiment.py`、`artifacts/sgc_2to3_results.json`、`artifacts/sgc_2to3_误差对比.png`。
所有数值由固定 seed 脚本复现；报告内数字逐项来自 JSON。
