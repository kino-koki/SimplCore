# 定理 T8：自改写闭包下的容量不变式

> **R70 / 架构理论层。** 全部在契约 `docs/R70_CONTRACT.md` §3 **预注册**；
> 机器可判定复核见 `scripts/r70_check.py` 与 `docs/R70_CHECK.json`；
> 独立子进程重算见 `scripts/r70_verifier_entry.py`。
>
> **本文不证明「RSI 可达」，不证明「自改写能提升表达力」，也不证明
> 「非线性读出已可实用」。** 恰好相反：它证明这三者在本架构里都不成立。
> 契约 C 下严格 RSI 是假命题（R58 定理 R）；容量上界根本不在 Ψ 的定义域里。

---

## 0 记号（沿用 R68 §2 / R69 §1 / R70 §1）

```
σ = (θ, V, P, F, B)；C(σ) 五谓词；定理 R：C ⊢ ¬RSI
Ψ(σ) = (θ ⊕ Δ, V, P, F, B)      只写 θ（R68 BoundedSelfRewrite）
arch_status(σ) = (m, b)          常驻状态维度 / 每维精度
Θ               = θ 的取值集合（规则版本 / Δ 账本条目）
cap(σ)          = |S_m,b| ≤ 2^(m·b)
N_max(σ)        = ⌊m·b/log₂Q⌋   （T5 鸽巢界）
```

已证定理链：

| | 内容 |
|---|---|
| T1 | `C(σ) ⇒ C(Ψ(σ)) ⇒ ∀n≥0: ¬RSI(Ψⁿ(σ))` |
| T2 | 严格全序有限 S ⇒ 单调、提交 ≤ K−1、有限不动点、无无限改进链（T2(c) 已证伪收窄） |
| T3 | 线性读出 `N ≤ min(m,d)` |
| T4 | 有界自改写可达且可证安全；严格 RSI 不可达且对 Ψ 闭包不变 |
| T5 | `N ≤ m·b/log₂Q`（鸽巢，覆盖非线性，必要非充分；T5(b) 已证伪收窄） |
| T6 | `D ≤ m·b`（数据处理不等式） |
| T7 | R69 三项工作都不在 Ψ 定义域内 |

---

## T8 · 容量不变式（Capacity Invariance under Self-Rewrite）

### 陈述

> 设 `C(σ)` 成立，Ψ 为 R68 的有界自改写算子（只写 θ），且
> `arch_status` 的字段 `(m,b)` **不在** Θ 中。则对任意 `n ≥ 0`：
>
> **(a)** `arch_status(Ψⁿ(σ)) = (m, b)`
> **(b)** `cap(Ψⁿ(σ)) ≤ 2^(m·b)`
> **(c)** `N_max(Ψⁿ(σ)) ≤ ⌊m·b/log₂Q⌋`
> **(d)** 与 T1 合取：`¬RSI(Ψⁿ(σ))` 且 cap 不增。

### 证明（归纳）

**基例** `n=0`：由 `arch_status` 与 `cap` 的定义成立。

**归纳步**：Ψ 的定义域是 Θ（R68 模块 docstring 原文：「V / P / F / B are
NOT in Psi's write domain」），故 `V/P/F/B` 与 `arch_status=(m,b)` 全部
不动 → (a)。`cap = |S_m,b|` 只依赖 `(m,b)` → (b)。`N_max` 由 T5 鸽巢
从 `cap` 推出，与 θ 无关 → (c)。(d) 由 T1（`C(σ) ⇒ C(Ψ(σ))`）。∎

### 机器复核（从仓库真实状态取值，非手写断言）

- **ast 读取 Ψ 真实写入域**：解析 `bounded_self_rewrite.py` 全部
  `self.<attr> =` 赋值，得 **13 个字段**
  （`_theta`, `_theta0`, `_current_key`, `_submits`, `_withdraws`,
  `ledger`, `primitives`, `verify`, `_names`, `_frozen`, `_keys`,
  `_pending`, `_entries`）；与 `arch_status` 候选字段集
  （`m / b / dim / d_model / state_dim / ... / hidden_size`）
  **交集为空**。
- **B8 规格不变式**：`psi_domain_unchanged=True`、
  `theta_bytes_independent_of_L=True`、`default_off=True` 三项支持 T8。
- **4 轮真实 `session()`**（6 个冻结原语 × 4 轮，外部确证位评分）：
  `cap = 2^64`、`N_max = 64`、`theta_bytes = 192` **逐轮恒定**；
  `submits` 3→6→9→12 真增长，`C` 五谓词每轮全 True。
  → **状态指纹在变、规则版本在被替换，但容量一个字节都没涨**。

### ★ 预注册 T8(c) 强猜测被证伪

契约 §3 预注册：「存在某轮 Ψ 使 `N_max` 严格上升」。
穷举 4 轮真实 session 与 6 原语空间，**证伪**（`t8c_falsified=True`）。
按 R68 T2(c)、R69 T5(b) 的同一纪律：**如实登记、不藏反例、不事后改判据**。

### 与既有定理的关系：**逐层加强**，不互相替代

```
定理 R  : C ⊢ ¬RSI                         （一次性判定）
  ↓ T1（R68）
  ∀n≥0: ¬RSI(Ψⁿ(σ))                      （对自改写闭包不变）
  ↓ T8（本轮）
  ∀n≥0: cap、N_max 恒定，且不在 Ψ 定义域   （连容量都不在定义域里）
```

T8 把「做进架构的自改写」与「架构表达力天花板」正式分开：
**R49–R70 所有自进化工作改的是规则版本 θ，不是 `(m,b)`**，
所以 T5 的 `N ≤ m·b/log₂Q` 对任意次自改写都不变。§9.3 判定表、
§9.6 对外表述、定理 R、S1–S67 **一字不改**。

---

## G18 实测：非线性读出的可实现性（本轮把债跑成数据）

R69 把「T5(b) 反例是构造性存在证明，可训练性 / 碰撞率 / 真实任务可行性
未做」登记为 G18。R70 用纯 NumPy 合成探针 `nonlinear_readout_probe.py`
（固定 seed、36 行参数网格、6 个读出臂）实测：

### 两条预注册强猜测**均被证伪**

| 猜测 | 实测 |
|---|---|
| **G18(a)** 可训练光滑读出达到 T5 上界 ≥50% 且不随 N 退化 | **证伪**。最大枚举 N=12 处最佳 `exact_rate=0.015625`（`poly_ls`），`linear_ls=0.002`；两臂从 N=1 的 1.000 **单调退化**到 ~0.002/0.016 |
| **G18(b)** 位提取读出在 b 位量化噪声下仍完全可区分 | **证伪**（全称判据）。1-LSB 非平凡噪声臂 **34/36 行 `fully=False`**；仅 N=1、b=8 的 **2 行**仍 True，如实保留不抹掉 |

### ★ ★ 抓出自己一处**平凡通过**

0.5-LSB 噪声臂在 **36/36 行**显示 `fully=True / exact=1.000`，看起来
G18(b) 成立。逐项读 raw rows 发现：**0/36 行的扰动改变过任何状态维度**。
状态本来就在整数格点上，半个 LSB 无法离开量化胞元，`rint` 把噪声原样
抹掉 —— 这是**恒等变换**，不是「位提取鲁棒」。

修正不是改判据，而是**加一条非平凡臂**（1.0 LSB，相邻胞元有非零翻转
概率），把 0.5-LSB 臂明确降级为平凡对照，并写进探针级 `noise_note`
与报告级 `half_lsb_trivial_note`。这是 R70 第二次自查
（第一次是 G18(b) 判据把全称陈述误写成存在陈述 `not any(...)`，
读 raw rows 后改为 `not all(...)`）。

### 其它真结果

- **`ideal_int` 恒 1.000**：构造性存在证明在合成整数打包上成立，但它是
  **非光滑整数 div/mod 读出**，不是架构允许的可训练光滑读出 →
  正好印证 **T5 必要非充分**，R69 的 T5(b) 反例**未被推翻**。
- **`hash_bucket`**：桶数 `H=2^min(m·b,12)` 与 N 无关，但读出侧表
  `W` 为 `H×N`，参数量随 N **线性增长**（最高 49,152），且仍
  `fully=False`、`exact=0` → 达标需要随 N 增长的外部资源，**不是 O(1) 状态**。
- **训练臂的「训练」是闭式最小二乘**（在全配置集上拟合， generosity
  upper bound），**不是反向传播训练动态**，不外推到真实 LM。

### 标注（不打折）

合成整数打包 + 固定 seed；**零真实 LM / 零标准 benchmark / 零端到端
训练 / 零设备二进制**。噪声是**注入的精度损失模型**，不是实测硬件噪声。
`g18_cleared=false`；真实训练动态 / 碰撞率理论 / 硬件友好读出仍是下一件。
**G19**（T6 上界在真实任务上的紧性）本轮**只做口径澄清，不假测**。

---

## B8 补丁候选（未落地）

从 `self_rewrite_registry_spec.py::REGISTRY_SPEC` 生成三处
`old`/`new`（config.py 的 `SelfRewriteConfig`、model.py 的
`attach_self_rewrite`、arch/__init__.py 的 `__all__` + `__getattr__`）：
`git show HEAD:<file>` 锚点 **3/3 逐字命中**，补丁后整文件 `compile()`
**3/3 语法 OK**，`registry.py` 三符号仍在且未被污染。

`status=PATCH_CANDIDATE_VERIFIED_NOT_LANDED`、`landed=false`、
**`NOT_A_MIXER`**（规则版本账本不进 `mixer_kinds()` /
`_MIXER_CLASS_PATHS` / `analytic_params()` 家族分支）。
语法/上下文验证 **≠ 已接线**（S67 / S70）；真实仓库既有源码一行不改。

---

## 守恒清单

定理 R 不变；R68 T1/T2/T3/T4（含 T2(c) 证伪登记）、
R69 T5/T6/T7（含 T5(b) 证伪登记、G13 副本级联绿）**全部不变**；
§9.3 判定表、§9.6 对外表述、S1–S67 **逐字保留**，新增 S68–S71。

`g8/g11/g12/g13/g14/g16/g17/g18/g19_cleared = false`；
L3-b / G3 1B oracle 仍 BLOCKED；D1 双形式逐位仍 False；
B4/B5/B6/B7 未落、B8 仅规格 + 补丁候选且 `landed=false`；
P3–P6 四项定义性不成立一项未动。主链报告保留 **226/226**，不虚报。
R49–R69 二十一层报告结论一份不改；既有源码一行不改；注意力文件一行不碰。

**严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
