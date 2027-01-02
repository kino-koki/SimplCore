# V11：冻结校验门与递推常量（第三处恒等冗余，产物前预注册）

> 承接 V10 `docs/OMNI_FROZEN_LSH_RESEARCH.md` §7 与用户「继续迭代」。
> **显式重开一轮**。在跑实测**之前**写定判据 K1~K6，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T/I/G 各轮、T6/T9 下界、
> V7 信息论下界、V8 10M 同口径结论、V9/V10 恒等杠杆、§9 边界、224 项门禁口径）。

## 1. 第三处恒等式引理（待实测核验，不先当结论）

V9/V10 已证 `tid ≡ token id`、`z = Z[tid]`、`tag = T[tid] = Text[tid]`、
`j = J[tid]`，且状态键 `st['t']` / `st['pt']` 是 uint8 表索引（255 为哨兵，
映射到 `Text[V]`）。于是旧档每步的校验门

```
chk(a, b, gain) = sigmoid(gain * (dot(a,b)/sqrt(TD) - check_bias))
```

其 `a` 与 `b` **都只来自冻结表 `Text`**（`a = Text[key(st['t'][jj])]`，
`b = Text[tid]` 或 `Text[key(st['pt'])]`），`gain` / `check_bias` 冻结。
故整张校验门只依赖两个表索引，可构造期预计算
`C ∈ float32^((V+1),(V+1))`（V=96 ⇒ 97×97 = **37,636 B**），
配 `LUT[256]`（2,048 B）把 255 哨兵映射到 96，
step 内 `chk = C[LUT[key_a], key_b]` 一次查表替代 `(B,TD)` 乘加 +
sigmoid / 或单路 `float(a@b)` + sigmoid。

**第二类冗余**：`step` 内每步重新构造的
`a = 2ρcosθ`、`b = -ρ²`、`rho = POLE_BANK`、`ww = (k+1)^-0.5` 归一、
`wl = local_decay^k` 归一，全部只依赖冻结 codec 与 `POLE_BANK`，
可构造期缓存为 `_a` / `_b` / `_rho` / `_ww` / `_wl`。

构造：不新增常驻状态键，只新增**构造期冻结表** `C` + `LUT` +
若干常量数组（按本仓库口径不计入 `state_bytes`，如实登记字节）；
其余递推、写规则、极点基组、局部卷积、求和顺序逐式不变。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| K1 | 校验门引理：3 seeds × 全 V=96，`C[LUT[i], j]` 与旧路径 `chk(Text[i], Text[j], gain)` 逐位相同，违例 0；批量 gather 与向量化 bchk 对账一致（max\|Δ\|=0） |
| K2 | 12 档对偶（3 seeds × L=64/512/2048/4096）× 2 档：readout 与共有状态 max\|Δ\| ≤ 2e-5（沿用 V3/Z 轮，不放宽），失配 0 |
| K3 | 建模台 bpc 与召回台 4 格 EM 与基线逐位相同（≤1e-4） |
| K4 | 常驻状态实占不变：lever3 2857 B、zero-pole 2729 B，`ndarray.nbytes` 账目 `diff=0`；冻结表 C / LUT / 常量字节如实登记 |
| K5 | 10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout）：新档 `us_per_token` 显著低于各自 V10 基线，且 `state_constant` / `all_finite` / `stream_bpc` 不劣 |
| K6 | 独立可选实现，不改写任何既有算子、证据、判据与缺省行为；各臂全列出不挑档 |

## 3. 台架

- 单路对偶 / 建模台 `O.run_cell` / 召回台 `L.evaluate` / `SA.account`：沿用既有口径；
- step 中位耗时：同进程 ABA 交错，R=5；
- 10M 同口径台：复用 `scripts/omni_10m_bench.py`、
  `scripts/omni_10m_tid_identity.py`、`scripts/omni_10m_frozen_lsh.py`
  的批量臂，新增 `BatchFrozenChk`；七臂同台同批 token、同 readout 拟合口径。

## 4. 不冲抵条款（关键）

- 本轮是 **Omni 族内零代价加速，不是 U5a 达标声明**：
  **不重定义** U5a、不撤销 V7 的 `NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY`
  与 V8 的 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER`。
  相对 mamba3 的状态/时间倍数须按 10M 台实测如实登记，不得隐去。
- 恒等式依赖**固定嵌入表 + 构造期增益 + 冻结 LSH 探针 + 冻结校验门参数**
  这一族前提；换 codec 族 / 连续输入 / 换 tokenizer / 动态增益 /
  动态探针 / 动态校验门不自动外推，须另开一轮。
- 建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径互不冲抵。
- 冻结表字节（含新增 `C` / `LUT` / 常量）属构造期参数，不计常驻状态，
  如实登记；按「总内存足迹」口径它们是真实代价，不与状态节省冲抵。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`，静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
