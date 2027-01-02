# V10：冻结 LSH 桶号表（第二处恒等冗余，产物前预注册）

> 承接 V9 `docs/OMNI_TID_IDENTITY_RESEARCH.md` §6 与用户「可能是未知杠杆，
> 需要自己去找，并且完全不丢失任何现有质量和能力，甚至有显著提升」。
> **显式重开一轮**。在跑实测**之前**写定判据 G1~G6，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T/I 各轮、T6/T9 下界、
> V7 信息论下界、V8 10M 同口径结论、V9 恒等反查杠杆、§9 边界、224 项门禁口径）。

## 1. 第二处恒等式引理（待实测核验，不先当结论）

V9 证明 `tid ≡ token id`、`xf = X[tid]`、`z = Z[tid]`、`tag = T[tid]`，
其中 `X/Z/T` 均为冻结表。于是旧档每步的

```
bits = (stack([p @ z for p in codec.probe]) > 0)      # (P, n_bits)
j    = (bits * 2^arange(n_bits)).sum(-1) % S          # (P,) LSH 桶号
```

**只依赖 `tid` 与冻结 `codec.probe`**，与动态状态无关。故可构造期预计算
一张 `J ∈ uint8^(V, P)` 桶号表，step 内 `j = J[tid]` 一次查表替代
4 次 `(8,16)@(16,)` matmul + bit 打包 + 取模。

构造：不新增常驻状态键，只新增**构造期冻结表** `J`（V=96, P=4 ⇒ 384 B，
按本仓库口径不计入 `state_bytes`）；其余递推、写规则、极点基组、
局部卷积、求和顺序逐式不变。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| G1 | 桶号表引理：3 seeds × 全 V=96，`J[t]` 与旧路径逐步算出的 `j` 逐位相同，违例 0；批量 einsum 路径与单路 stack 路径对账一致 |
| G2 | 12 档对偶（3 seeds × L=64/512/2048/4096）× 2 档：readout 与共有状态 max\|Δ\| ≤ 2e-5（沿用 V3/Z 轮，不放宽），失配 0 |
| G3 | 建模台 bpc 与召回台 4 格 EM 与基线逐位相同（≤1e-4） |
| G4 | 常驻状态实占不变：lever3 2857 B、zero-pole 2729 B，`ndarray.nbytes` 账目 `diff=0`；冻结表 `J` 字节如实登记 |
| G5 | 10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout）：新档 `us_per_token` 显著低于各自 V9 基线，且 `state_constant` / `all_finite` / `stream_bpc` 不劣 |
| G6 | 独立可选实现，不改写任何既有算子、证据、判据与缺省行为；各臂全列出不挑档 |

## 3. 台架

- 单路对偶 / 建模台 `O.run_cell` / 召回台 `L.evaluate` / `SA.account`：沿用既有口径；
- step 中位耗时：同进程 ABA 交错，R=5；
- 10M 同口径台：复用 `scripts/omni_10m_v8_bench.py`、
  `scripts/omni_10m_tid_identity.py` 的批量臂，新增 `BatchFrozenLsh`；
  七臂同台同批 token、同 readout 拟合口径。

## 4. 不冲抵条款（关键）

- 本轮是 **Omni 族内的零代价加速**，不是 U5a 达标声明：
  **不重定义** U5a、不撤销 V7 的 `NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY`
  与 V8 的 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER`。
  相对 mamba3 的状态/时间倍数须按 10M 台实测如实登记，不得隐去。
- 恒等式依赖**固定嵌入表 + 构造期增益 + 冻结 LSH 探针**这一族前提；
  换 codec 族 / 连续输入 / 换 tokenizer / 动态增益 / 动态探针不自动外推，
  须另开一轮。
- 建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径互不冲抵。
- 冻结表字节（含新增 `J`）属构造期参数，不计常驻状态，如实登记。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`，静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
