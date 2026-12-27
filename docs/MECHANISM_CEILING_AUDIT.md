# 机制天花板：按授权放弃 ρ 常数/严格 LTI 后，质量仍未达标

> 用户口径：**"不新增质量宣称，那就让质量真正地能达到宣称。无论以什么
> 方式，只要便宜，并且高效还基于 SGC 数学本质就可以。"**
> 即授权做机制级创新（此前几轮一直标注"需先写清允许放弃哪些性质"）。
> 本轮照此放开，三代轴全部如实登记。
> 证据：`docs/MECHANISM_CEILING_EVIDENCE.json`；
> 复现档案：`scripts/selective_damping_probe.py`（v1）、
> `scripts/selective_damping_v2.py`（v2）、
> `scripts/selective_phase_probe.py`（v3，**无效读数**）。

---

## 0. 结论（先说清楚，不包装）

**按用户授权放弃"ρ 常数 / 严格 LTI / 无输入依赖状态转移"后，本机仍未能
让质量达到"超 Mamba"宣称。主判据 `DENIED` 不变，不新增质量宣称。**

- 便宜侧：**既有轴已达成**——谱核线性融合 + 基组向下把每步成本压到
  ≈1.08× mamba（M=1 已快于 mamba）。三代机制化分别 0.648×（口径不同）、
  1.158×、1.186×，**不比既有轴更便宜**。
- 质量侧：正式 3 seeds 同算力最优仍 **+0.0931 bpc**；
  反超 Transformer **−0.5260 / 108 全赢**成立。
- 三代机制轴在 tiny 同算力 LM 台**全部拿不到质量收益**；
  其中 v3 梯度未通过 gradcheck，读数**无效、不作证据**。

---

## 1. 性质账（产物前固定）

| 放弃 | 保留（SGC 数学本质） |
|---|---|
| ρ 常数 | 阻尼振荡谱核 ρ_m·e^{iθ_m} 基准族 |
| 严格 LTI | O(1) 流式状态（状态维与 L 无关） |
| 无输入依赖状态转移 | 无 QKV / 无 softmax 成对打分 / 无 RoPE / 无位置表 / 无 KV cache |
| 固定极点相位（仅 P″） | Toeplitz 或复数 cumsum 并行训练 + 二阶 IIR 流式推理 |

参数账如实登记：v1 零新增；v2 / P″ 新增 (d,1) 门投影 ×2 层 = 128 参数
（占 36768 的 0.348%）。B2 对称化复核已证明该类 sgc 专属小标量对质量
影响 ≤0.0033 bpc，不构成实质偏袒。

## 2. 共享数学（为什么"便宜"有理论保证）

**v1/v2（输入依赖阻尼）**：令 `C_t = ∏_{k≤t} ρ_k`（全局累积标量，
所有 M 个基共享）。复数一阶递推 `z_m,t = ρ_t e^{iθ_m} z_m,t-1 + u_t`
可展开为

```
z_m,t = C_t · Σ_{τ≤t} (u_τ/C_τ) · e^{i(t-τ)θ_m}
```

⇒ 输入侧标量重加权 + **固定无衰减振荡核** Toeplitz 卷积 + 输出侧反加权。
额外成本仅一次 cumprod + 两次逐元素乘，O(B·L·d)；
无 log L 轮 scan，比 Mamba 的向量门 + Hillis-Steele 便宜。
常数 ρ 时 `C_t/C_τ = ρ^{t-τ}`，逐位回到 LTI 解析核。

**P″（输入依赖相位）**：`λ_m,t = ρ_m e^{i(θ_m+Δ tanh(amp·z_t))}`，
`Λ_m,t = ∏λ` ⇒ `z_m,t = Λ_m,t Σ_{τ≤t} u_τ/Λ_m,τ`，一次复数
cumprod + cumsum，O(M·B·L·d)，**连 O(L²) Toeplitz 都不需要**。

数值：ρ_t 有界在 [0.84,0.96] 或 ρ=0.90 常数，L=128 时 C_min ≥ 2.3e-9、
1/C ≤ 4.3e8，float64 全程安全（线性放大后线性缩回）。

## 3. 三代轴（全列，不挑档）

### 轴 P（v1）输入依赖阻尼 — `P2=False` 判负

5 档 (gate_scale × M) + 3 基线，200 步同步数、seed=3：
最佳 3.2046 vs `sgc_M2` 3.1541（**+0.0505 更差**），mamba 3.0176。
单一卷积核对偶 4.547e-13 成立、成本 0.648×（该轮 mamba 未开
parallel_scan，口径与后续不可直接比）。
**诊断坐实两个实现缺陷**：门取 sigmoid 的通道均值，方差被 1/√d 压没
⇒ ρ_t 动态范围只有 0.0006~0.0047，输入依赖衰减几乎没生效；
常数 ρ 下 mixer 与 LTI 融合实现 rel 差 0.80（ρ 基线 0.9856 vs 0.9002，
增益/coef/实极点分支口径全不一致）。

### 轴 P′（v2）对齐口径 — `V2=False` 判负

修法：ρ 基线改为 `ρ_lti = sigmoid(mean(logit_rho))`（恰为 LTI 学到的
0.9002），门改为可训练投影 `xp@w_rho`，`ρ_t = ρ_lti + 0.06 tanh(amp·z)`；
实极点基组与局部卷积保持 LTI，仅振荡谱核分支做 C 缩放。
**V1 mixer 对偶 8.66e-15**（常数 ρ 逐位回到融合实现），
ρ_t 动态范围 0.12（v1 的 24×）；**V3 便宜达标 1.158× mamba**。
但 5 档最佳 3.1574 vs 3.1541 ⇒ **改善 −0.0033，基本持平**。
机制实现正确、收益未出现。

### 轴 P″（v3）输入依赖相位 — 读数**无效**

5 档最佳 3.1622（−0.0082）、成本 1.186×（R3 也不过）。
R1 finite-diff gradcheck **未通过**：手写 Wirtinger 共轭梯度
rel_err u=0.328 / θ=2.02；改用已验证 tape 算子搭 cumsum 后仍
u≈2.02 / θ≈1.05，tape 梯度与数值梯度 **corr=0.008**（结构性错误）。
⇒ **本代 bpc 读数来自梯度未验证的实现，不作质量证据**。

**顺带定位一处 core 缺陷（未修复，已回退）**：`np_autograd` 的
`__mul__` / `__truediv__` 未对复数梯度做 `_cast_like`（实数 Tensor ×
复数会抛 `UFuncOutputCastingError`），`exp` / `log` 在复数下用实数导数
（`g*y` / `g/x`，Wirtinger 约定应为 `g*conj(y)` / `g/conj(x)`）。
修复尝试让代码能跑但梯度仍错 ⇒ **整体回退**，
`scripts/np_autograd.py` 与干净归档逐位一致
（sha `93fe858d…`），未留未验证的核心改动。
该缺陷单列为**预先条件**，不掩盖、不当作已解决。

## 4. 为什么"质量真正达标"在本机不可达

轴 N 曾给出正面机制证据：LTI 共享常数 ρ 基组对输入依赖衰减目标的
拟合残差 0.5557（M=2），LTV 同核数族 ≈0，M 增到 16 仍 0.1987 ⇒
"剩余差距指向 LTV 表达力"从排除法推断变成可核验结论。

**但那是核函数空间的逼近论诊断，不等于 tiny 字符级 LM 语料需要输入依赖
时间尺度。** V=62 / L=128 / 200~773 步 / `corpus.txt` 下，最优时间尺度
近乎固定；输入依赖门学不到可泛化结构，反成优化负担。v2 的对偶
8.66e-15 与 −0.0033 持平正是这个结论：机制对了，台子不奖励它。

⇒ 继续在 tiny 台加机制/旋钮的期望收益为零；**不能把 DENIED 包装成
PASS，也不能用逼近论诊断冒充 LM 质量证据**。

## 5. 真正需要的条件（按性价比）

1. **core 复数梯度专门预注册**：修 `__mul__` / `__truediv__` 的
   `_cast_like`、`exp` / `log` 的 Wirtinger 导数，以 finite-diff
   gradcheck 为闸门；通过后 P″ 才是可评估实现。
2. **可变时间尺度的结构化长程语料**（仓内 keyed / mqar 类判据）上做
   "机制优势存在性"诊断：明确标为诊断，不进 LM 主表、不冲抵。
3. **200M/10h 真机协议 `--execute`**（需设备）：唯一可能改变 LM 主表
   结论的路径；tiny 台读数不外推。

---

## 6. 交付与状态

新增 `docs/MECHANISM_CEILING_AUDIT.md`、
`docs/MECHANISM_CEILING_EVIDENCE.json`、三个失败配置档案脚本，
并同步 `README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` /
`MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（65/3/4）、`claims_index_check` 8/8、
`fastpath_wiring_check` 8/8、`ci_entrypoint_check` 8/8、
`fresh_checkout_check` 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

**边界**：本轮是**机制天花板诊断，不是质量宣称**；
不训练正式台（仅探路 200 步同步数）、不测吞吐、不产生新质量宣称；
不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计；
core autograd 改动已回退；不进 ICML 200M 主表、不与既有各台冲抵；
**README §9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。
