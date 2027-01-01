# 未知杠杆探索 V2：产物前预注册（假设证伪后的修正）

> 在跑 V2 实测**之前**写定。判据 U1~U5 **逐字沿用 V1，不放宽、不调口径**；
> 只修正被证伪的构造假设。V1 的 FAIL 产物完整保留，不撤销、不覆盖。

## 1. V1 假设被证伪（如实登记）

V1 假设 `t[jj] = normalize(tanh(tag_proj @ v[jj]))` 是 `v` 的确定性函数。
12 档对偶给出 readout max|Δ| **1.50~1.71**、语义失配达数十万，
质量桥接 bpc 6.4146/6.4193（+0.0001/+0.0003）、召回 EM 0.4306→0.3056
（正式档 0.7222→0.6528）⇒ **U1/U2/U4 全部 FAIL，杠杆撤销**。

根因（读源码定位）：写规则 `st["t"][jj] = st["pt"]` 存的是**前驱 tag**
（上一步 token 的 tag），而 `v[jj] = z` 是**当前 token** 的压缩码，
两者错位一步；`chk(表内 tag, 当前 tag)` 与
`chk(表内 tag, 前驱 tag)` 消费的是不同量。所以 `t` 不是 `v` 的函数。
`tag = normalize(tanh(tag_proj@z))` 对**当前** z 成立，但不等于写入表里的值。

⇒ V1 的 L-A「派生状态消除」**证伪**。见 `OMNI_UNKNOWN_LEVER.json`
（`verdict=FAIL`，U1=False/U2=False/U4=False）。

## 2. V2 构造规则（产物前固定）

保留 V1 的 **L-B token-id 码本化**（该部分假设未被证伪：
`x ∈ {E[i]}` ⇒ `z = val_proj@x` 只有 `len(E)=96` 个可能值），
并把证伪的 L-A 换成 **L-A′ tag 码本化**：

- 冻结码本 `Z = E @ val_proj.T`（96×16 float32）、
  `T[i] = normalize(tanh(tag_proj @ Z[i]))`（96×8 float32），
  与 `val_proj`/`probe`/`coef` 同属**冻结参数**，不计状态；
- `v` → `uint8[S]` 存 token id，读时 `z = Z[id]`；
- `t` → `uint8[S]` 存**写入时刻前驱 tag 的 token id**，读时
  `tag = T[id]`（不删除该状态、不假装可派生）；
- `pt` → `uint8` 存上一步 token id（1 B），写规则用 `T[pt]`；
- `lbuf` → `uint8[K]` 存最近 K 步 token id；
- `occ`/`freq` 双位图、`pj`、`sgc`、`pb` 与双位图档同口径不变。

token id 反查用 `argmax(E @ x)`；`unitvec` 生成单位范数随机向量，
自内积 = 1 为 Cauchy–Schwarz 最大值，非共线时严格唯一（另设逐位核对）。

## 3. 台架与判据

台架与 V1 完全相同：12 档对偶（3 seeds × L=64/512/2048/4096）、
建模台 bpc（L=128/512）、召回台 4 格 EM、状态账目、us/tok 登记、
mamba3 对照（1152 B / 1.527 us/tok / 召回 EM 代理 0.0139）。

| 编号 | 判据（与 V1 逐字相同） |
|---|---|
| U1 | 建模台 bpc 与正式档逐位相同（≤1e-4）；召回台 4 格 EM 逐位相同 |
| U2 | 12 档对偶 readout/共有状态键/判定序列 max\|Δ\| ≤ 2e-5 |
| U3 | 新档状态 ≤ 双位图档 15428 B 的 1/4（≤3857 B） |
| U4 | 11 模块账本不变；召回 EM 不劣 |
| U5 | 状态 ≤1152 B 且时间不劣，**或** 能力/字节比 ≥10× mamba3 |

**不放宽** U5 的两分支定义；U5a 不满足就明说未达绝对更便宜，
只用 U5b 的能力密度优势，且如实登记时间与冻结码本代价。

## 4. 不冲抵条款

- V1 FAIL 与 V2 结果并存登记，不互相冲抵、不挑档呈现；
- 冻结码本字节如实列出；换 tokenizer / 连续输入不自动外推；
- T6 是 float32 显式状态族内下界，V2 换族后新下界另见
  `OMNI_ARCH_OPTIMALITY.md` T9；
- 三条负结果、17/18 赢窗瑕疵、`docs/CLAIMS.md`、`README.md` §9 保持原状；
- torch 三形式、规模化真训、GPU 内核、远端 CI 仍为 `NOT_EXECUTED`。
