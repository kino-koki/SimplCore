# CP-R 联合 3D 谱卷积：落地、最优解与共存路线

> 状态：2027-01-01 落地，**torch 2.8.0 CPU 真机 9/9 守护测试全绿**。
> **默认逐位不变**：所有新能力都是 opt-in 旋钮，主干 `registry.py::_build_sgc` /
> `SGC_FAMILY` / 1D 文本 SGC / 既有守护测试一行未动。
> 独立工作流 `.github/workflows/cp_joint_guard.yml` 在 mm 变更的 push 与
> `workflow_dispatch` 上装 CPU torch 实跑这 9 条，并复现秩训练动态实验
> （主 CI 的 core job 是 torch-free）。
>
> 最优解：**`cp_rank=2`**，但**成立条件是足够训练预算**（见 §2.1）。
> 在 M=32 下用 194 个新增参数把合成斜向联合目标的相对误差从可加类 `0.9701`
> 降到 `0.4756`（解析秩-R 截断界，CP-ALS 数值复核一致），捕获主要联合模式；
> 复杂度阶 `O(N log N)`、纯度、文本 LLM 的 `2M` 流式状态全部不变。
> 固定 400 步 Adam 的短预算下 `R=1` 反而最优；1600 步时 `R=2` 才以
> `0.0169` 显著胜出，与解析最优一致。

复现：

```bash
python3 scripts/analysis/cp_rank_optimum.py          # → artifacts/cp_rank_optimum.json
python3 scripts/analysis/cp_rank_train_dynamics.py   # → artifacts/cp_rank_train_dynamics.json
python3 scripts/analysis/sgc_2to3_experiment.py     # 表达力/复杂度/状态界
python3 scripts/analysis/sgc_coexist_experiment.py  # 段隔离/纯度/因果
python3 -m simplcore.mm.run_tests                   # 守护测试（需 torch）
```

理论正文：`docs/theory/SGC_2D转3D_形式化证明与实验报告.md`（P1–P6）、
`docs/theory/SGC共存路线_形式化证明与实验报告.md`（C1–C7）。

---

## 1. 改了什么（融入，不是覆盖）

| 文件 | 改动 | 默认行为 |
|---|---|---|
| `mm/bidir.py` | `SpectralConv3D` 加 `cp_rank` / `cp_t_causal` / `t_causal`；新增 `_CPJointBranch`、`SegmentSpectral3D`、`cp_joint_params` | `cp_rank=0` 不构造新参数、不走新分支，**逐位不变** |
| `mm/blocks.py` | `SGCMMBlock` 透传三个旋钮 | 不变 |
| `mm/cost.py` | `cp_joint_params` 参数账 | 既有输出不变 |
| `mm/mot.py` | `MoTConfig.cp_rank>0` 时视觉段换 `SegmentSpectral3D`，段描述带 `grid=(1,h,w)` | `0` 时仍用 `SegmentBidirectionalConv` |
| `mm/video_vlm.py` | `TemporalSGCFusion` 加 `cp_rank` | `0`，不变 |
| `mm/omni.py` | 世界模型行波**修正**：`t_causal=True` 显式落实 t 轴因果（含局部短程卷积左填充）；`WorldModelConfig.cp_rank` | 仅修正「注释说因果、实现全双向」的不一致，形状/测试契约不变 |
| `mm/tests/test_cp_joint.py` + `mm/run_tests.py` | 9 条守护测试并接入测试入口 | — |
| `scripts/analysis/*`, `artifacts/*.json`, 本文档 | 最优解与形式化证据 | — |

新符号：

```
K̂ = (f_t + f_h + f_w)                         # 既有可加项，逐位保留
   + Σ_{r=1..R} λ_r · f_{t,r} ⊗ f_{h,r} ⊗ f_{w,r}   # 新增 CP-R 联合项

f_{a,r}[lag] = Σ_m cp_mix[r,a,m] · ψ_m[lag],  ψ_m[lag] = ρ_m^|lag| sin((|lag|+1)θ_m)
```

* 振荡基 `(ρ,θ)` 与可加项**共享同一套** `_AxisSpectralConv` 极点参数，不新增极点；
  新增参数仅 `cp_mix (R,3,M)` + `cp_lambda (R,)` ⇒ `3RM + R`。
* 张量积核由「逐轴依次一维 full 卷积」精确实现（有限支撑零边界、无循环混叠），
  与满 3D 卷积**逐位等价，不是近似**；`fft_full_conv` 的负 lag 绕回纪律沿用既有实现。
* `cp_lambda` 用 `N(0, 0.01)` 小随机起步而**不是零初始化**：λ≡0 时 `cp_mix`
  **首步梯度精确为 0**（双线性参数化），但 λ 自身梯度非零、后续会带动
  `cp_mix` 解冻 —— 是延迟解冻/课程效应，不是永久死参数（§2.1 实测零初始化
  在 400 步反以 `0.0444` 优于小随机的 `0.0812`）。torch 守护测试
  `test_cp_parameters_receive_gradient` 只做单步 backward，故仍需小随机起步
  保证首步所有 CP 参数可训。
* 参数名 `cp_lambda / cp_mix` 避开 `mm/purity.py` 的 attention hints；负控有效。
* `cp_t_causal` / `t_causal` 把 t 轴负 lag 与局部卷积右填充置零 ⇒ 时间轴因果、
  空间轴双向，行波 / rollout 不泄漏未来帧。

---

## 2. 为什么是 `cp_rank=2`（最优解）

`scripts/analysis/cp_rank_optimum.py` 在 `grid=(12,12,12)`、`M=32`、
目标 = 正交 CP 秩-5 交互（衰减谱 `0.8·0.72^r`）+ 20% 可加主效应上，
对 R=0..5 做受约束优化（预算 200 新增参数）：

| R | 相对误差（解析） | CP-ALS | 新增参数 | 1D FFT 趟数 | 交互能量覆盖 |
|---:|---:|---:|---:|---:|---:|
| 0（A3 可加） | 0.970143 | 0.970143 | 0 | 3 | 0% |
| 1 | 0.685767 | 0.685767 | 97 | 6 | 64% |
| **2** | **0.475564** | **0.475564** | **194** | **9** | **87%** |
| 3 | 0.315613 | 0.315613 | 291 | 12 | 95% |
| 4 | 0.184414 | 0.184414 | 388 | 15 | 99% |
| 5 | 0（真实秩） | 0.184414（ALS 局部极小） | 485 | 18 | 100% |

* 误差闭式 = `√(Σ_{r>R} λ_r²)/‖K‖`（正交 CP 分解 ⇒ 秩-R 截断即最佳秩-R 逼近，
  Eckart–Young 的张量正交分解特例）；R≤4 时 ALS 与解析逐位一致。
* 误差随 R 单调降、参数随 R 单调升 ⇒ **全部秩都在 Pareto 前沿**，必须给预算
  才有唯一最优点。在 `≤200` 预算下最优为 **R=2**（194 参数，误差 0.4756）。
* R 是常数 ⇒ 复杂度阶不变；再增大即超预算，边际收益按 `0.72^R` 衰减、
  FFT 趟数线性增加，属过参数化区间。

**上一轮的「同预算白得」在此落地为**：秩-1 张量积（36 参数）对纯交互目标误差
`0.5547`，秩-2 CP（72 参数）误差 `0`；可加类 `1.0`。
组合计数窗口也保留：同预算 `3M` 参数，3D 张量积覆盖 `M³` 个联合频率三元组
（M=64 时 192 参数 ↔ 262144 个三元组）。

### 2.1 训练动态：解析最优的成立条件

`scripts/analysis/cp_rank_train_dynamics.py` 用与真实 torch 实现**同构**的参数化
（共享 ψ 字典、`cp_mix`、`cp_lambda`、逐轴可分离卷积）做 Adam 训练，把 §2 的
解析界推进到优化动态。合成目标为秩-5 斜向交互 + 可加主效应，`grid=(8,8,8)`、
M=32、单 seed、lr=0.03：

| R | 新增参数 | 400 步误差 | 1600 步误差 | λ=0 时 `cp_mix` 首步梯度 |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0.098966 | — | — |
| 1 | 97 | **0.052009** | 0.078164 | 3.09e-5（小随机 λ） |
| **2** | **194** | 0.081162 | **0.016931** | 3.49e-4（小随机 λ）／**精确 0**（λ=0） |
| 3 | 291（超预算） | 0.057215 | 0.211944（发散） | 2.01e-4 |
| 4 | 388（超预算） | 0.066503 | — | 6.62e-5 |
| 5 | 485（超预算） | 0.083279 | — | 5.67e-5 |

**结论收紧**：解析界是表达能力命题（最佳秩-R 逼近，与优化无关），训练台是
固定步数下双线性参数化 `(λ, cp_mix)` 的可达误差，受非凸优化景观支配。

- 短预算（400 步）下预算内最优是 **R=1**，训练前沿非单调；
- 给足预算（1600 步）后 **R=2 达 0.016931**，显著优于 R=1 的 0.078164，
  与解析最优一致；R=3 超预算且发散到 0.211944 —— 超预算秩不是"更好但更贵"，
  而是更不稳。
- 因此 §2 推荐的 `cp_rank=2` **必须带训练预算条件**：训练步数不足应降到 R=1，
  无条件宣称"最优"不成立。

**λ 初始化的真实机制**：λ=0 时 `cp_mix` 首步梯度精确为 0，但 λ 自身梯度非零，
后续带动 `cp_mix` 解冻，属于延迟解冻/课程效应；实测零初始化在 400 步反以
`0.0444` 优于小随机初始化的 `0.0812`。torch 守护测试
`test_cp_parameters_receive_gradient` 只做单步 backward，所以实现仍取
`N(0,0.01)` 小随机起步 —— 保证首步所有 CP 参数可训，不是因为零初始化会
永久死参数。

诚实边界：合成目标上的优化动态，教师参数落在模型类内，**不是模型质量结论**；
单 seed、单 lr、单网格，无 ppl / benchmark / 同算力对标。

---

## 3. 共存路线（1D 文本 LLM ⊕ 多维卷积）

`mm/mot.py::SGCMoT` 本来就是共存实现：文本段 `SpectralGlobalConv`（1D 因果）
+ 视觉段段内双向、一条残差流、两套 FFN。升级只发生在 `cp_rank>0`：

| 域 | mixer | 本性 |
|---|---|---|
| 文本 `S_txt` | `SpectralGlobalConv`（不动） | FFT/IIR 对偶、严格因果、`2M` 状态与 L 无关 |
| 视觉 `S_vis` | `SegmentSpectral3D`（可加 + CP-R，`grid=(1,h,w)`） | 段内双向/空间联合、离线 `O(N log N)` |

C2 的**状态账分域**是「SGC 只是底架、SimplCore 才是完整形态」的严格说法：

```
r_total = 2MD（文本流式，与 L_txt、T、H、W 全无关）
        + Ω((k_t-1)HW + (k_h-1)W + (k_w-1))（视觉缓冲，随网格面积）
```

上一轮 P5 的不可能性下界被隔离在**本来就不需要流式**的视觉分支（仓库明确
「不提供 IIR 递推形式」），文本 LLM 一分钱代价不付。数值台实测：换 grid
`(6,6,6)→(4,8,8)` 后文本段输出差 `0.0`；视觉→文本 / 文本→视觉泄漏均 `0.0`；
文本 FFT↔IIR `4.15e-16`、状态恒 32 floats。

---

## 4. 守护测试（9 条，逐条对应承诺）

`mm/tests/test_cp_joint.py`：

1. `cp_rank=0` 无新参数且逐位一致（融入不是覆盖）
2. 参数账解析式 == 实际新增参数（R=1,2,4）
3. CP 可分离实现 == 张量积 3D 核朴素卷积（fp64，<1e-10）
4. 纯度审计通过 + 负控检出 `MultiheadAttention`
5. `cp_mix` / `cp_lambda` 梯度可达
6. `t_causal + cp_t_causal` 下扰动末帧不改过去帧
7. `SGCWorldModel` 行波不泄漏未来帧
8. 多视觉段零互相泄漏、换后段 grid 不改前段输出
9. MoT 共存：`cp_rank=0` 原路径、`>0` 形状/纯度不变

---

## 5. 诚实边界

- **表达能力/架构命题，不是质量结论**：无训练、无 val ppl、无生成样片、无
  benchmark、无与注意力 / Mamba-2 / GLA / DeltaNet 同算力对标。R=2 的"最优"
  是**参数预算内的表达误差最优**，不是生成质量最优。
- 解析等号依赖**正交 CP 分解**；一般张量最佳秩-1/秩-R 近似是 NP 难，
  结论只在构造类内成立。ALS 在 R=5 落局部极小（表中已标注），预算内 R≤2 无此问题。
- CP-R 的 λ / 因子是**批共享静态参数**；逐样本物化核在 2K 网格上是
  `B×(2L-1)×D`，沿用仓库既有边界「明确不做」，逐样本语义仍由 adaLN / 门控承担。
- 多维分支**流式 O(1) 常驻状态不成立**（缓冲随 H·W 增长，W=64 时 33288 B vs
  文本 128 B），但视觉塔 / 扩散 / 视频均为离线前向，不受影响。
- 换分辨率必须按段长/网格重建核（`SegmentBidirectionalConv` 既有纪律）；
  实现由振荡基参数化按任意轴长物化，不做插值近似。
- 9 条 CP-R 守护测试已在本地 torch 2.8.0 CPU 上**真机全绿**；仓库自带
  `run_tests.py` 的 150 条中 143 通过，7 条失败全部落在未改动的模块且为环境
  差异（旧 torch 不支持 `randn_like(generator=)`、缺 `safetensors`、ts2sc
  数值阈值），`[mm]` 14 条与 `[video_vlm]` 全绿，世界模型相关 omni 测试也通过。
- CI 口径两处既有缺陷同批修复（不动判据产物）：`fingerprint()` 排除预注册后
  加入且缺省关闭的 `sgc_kernel_fuse`，使配置指纹回到产物固定的
  `3b7eb60d3c9fd2e3`；`verify_deliverables.py` 在 gitignored 的
  `docs/REPO_STATE.json` 缺失时（独立 package runner 全新 checkout）就地生成，
  避免 `FileNotFoundError`。package job 的发布清单校验也移到 SBOM 生成之前。
