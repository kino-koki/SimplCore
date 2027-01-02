# V9：恒等反查消除（未知杠杆，产物前预注册）

> 承接用户指令「可能是未知杠杆，需要自己去找，并且完全不丢失任何现有质量和能力，
> 甚至有显著提升」。**显式重开一轮**，本轮不再证否，而是找一个
> 在固定嵌入表族内成立、可逐位核验、零质量/状态代价的**加速杠杆**。
> 在跑实测**之前**写定判据 I1~I6，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T 各轮、T6/T9 下界、
> V7 信息论下界、V8 10M 同口径结论、§9 边界、224 项门禁口径）。

## 1. 恒等式引理（待实测核验，不先当结论）

V3 档构造：`X = E * g`，`g = 1 + u_gain*w`；
`FoldedOmniArm.step` 传入 `x = E[t]`，折叠得 `xf = x * (1 + u_gain*w)`。
故

```
xf = E[t] * g = X[t]        （逐位相同）
tid_exact(X, xf) = t        （距离 0 唯一，argmin 恒等于 token id）
```

即每步对 `V×D` 码本做的距离计算 + argmin 是**结构性冗余**：
答案在调用方已知（token id），且 `xf` 本身可由冻结表 `X[t]` 直接查得。

杠杆构造：新档 `step_id(st, t, codec)` 以 token id 为输入，
`xf = X[t]`、`tid = t`，其余递推、写规则、极点基组、局部卷积、
求和顺序**逐式不变**。不新增状态键、不新增冻结表、不改任何算子。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| I1 | 恒等式引理：3 seeds × 全 V=96 词表，`X[t]` 与 `xf` 逐位相同、`tid_exact ≡ t`，违例数 0 |
| I2 | 12 档对偶（3 seeds × L=64/512/2048/4096）：readout 与共有状态 max\|Δ\| ≤ 2e-5（沿用 V3/Z 轮，不放宽），失配 0 |
| I3 | 建模台 bpc 与召回台 4 格 EM 与基线逐位相同（≤1e-4） |
| I4 | 常驻状态实占不变：lever3 2857 B、zero-pole 2729 B，`ndarray.nbytes` 账目零失配 |
| I5 | 10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout）：新档 `us_per_token` 显著低于各自基线，且 `state_constant` / `all_finite` / `stream_bpc` 不劣 |
| I6 | 独立可选实现，不改写任何既有算子、证据、判据与缺省行为；两档全列出不挑档 |

## 3. 台架

- 单路对偶 / 建模台 `O.run_cell` / 召回台 `L.evaluate` / `SA.account`：沿用既有口径；
- step 中位耗时：同进程 ABA 交错，R=5；
- 10M 同口径台：复用 `scripts/omni_10m_v8_bench.py` 的
  `BatchMamba3` / `BatchOmni` / `BatchLever3`，新增 `BatchTidIdentity`；
  四臂同台同批 token、同 readout 拟合口径。

## 4. 不冲抵条款（关键）

- 本轮是**Omni 族内的零代价加速**，不是 U5a 达标声明：
  **不重定义** U5a、不撤销 V7 的 `NOT_ATTAINABLE_IN_ANY_FINITE_PRECISION_FAMILY`
  与 V8 的 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER`。
  相对 mamba3 的状态/时间倍数须按 10M 台实测如实登记，不得隐去。
- 恒等式依赖**固定嵌入表 + 构造期增益**这一族前提；
  换 codec 族 / 连续输入 / 换 tokenizer / 动态增益不自动外推，须另开一轮。
- 建模台 us/tok、10M 流式台 us/tok、step 中位耗时三种口径互不冲抵。
- 冻结表字节属构造期参数，不计常驻状态。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`，静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
