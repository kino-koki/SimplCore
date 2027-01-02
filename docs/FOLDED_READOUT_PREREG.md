# 常数项折叠：完整 U5a 可达（产物前预注册）

> 承接用户「再突破」。上一轮（换族杠杆）已达成**状态侧** U5a：
> 930 B < 1152 B、O(1)、质量不劣；但 10M 同口径台时间
> 2.917 us/tok = **1.1598× mamba3**，Q5 判 FAIL，
> 登记为「剩余时间开销全在与 N 无关的常数项」。
>
> 本轮**显式针对该常数项**重开一轮：不改 McMillan 度（N=160 不变）、
> 不再次换族、不改能力口径，只把与 N 无关的常数项系统性折叠或消去，
> 目标让 `time_not_worse_than_mamba3 = true`，即**完整 U5a**
> （状态 + 时间 + 质量 + O(1)）首次成立。
>
> 在跑实测**之前**写定判据 R1~R8，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T/I/G/K/M/N/P/Q
> 各轮、T6/T9 下界、V7 信息论下界、V8 10M 同口径结论、
> V9~V12 恒等杠杆、V13 结构性不可达定理、V14 递推族紧下界、
> 换族定理 6/7、§9 边界、224 项门禁口径、`NAMING_POLICY.md` §6）。

## 1. 本轮要回答什么

上一轮的定理 6 已证：覆盖数下界、递推紧下界、误差放大项、
每步递推算术量全部 ∝ N；换族把 N 从 608 降到 160 后，
**与 N 无关的常数项**成为时间的主导剩余项。剖析定位到：

- `val_proj` matmul（(B,CD)@(CD,D)，每步）
- 紧凑对称表 `C.__getitem__`（Python 层索引，每步 2 次）
- `den` 的 hits 列表 / 比较 / stack / sum / maximum / 除法
- `sgc` 的 `np.stack` 分配、`r_sgc` 的 reduce
- `pb_full` 的 concatenate
- 各类 `.astype` 与 `np.where`

本轮给出**六条恒等式**把它们搬到构造期或消去（定理 8），
并证明这些变换在**新族内部**保持 ε-等价（定理 9 的前提），
最后在 10M 同口径台上检验完整 U5a。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| R1 | 六条恒等式逐条给出陈述与证明，不跳步、不以数值实验代替证明；明确每条改变哪些浮点累加顺序，并声明 ε-等价（≤2e−5）而非逐位相同 |
| R2 | 12 档对偶（3 seeds × L=64/512/2048/4096，批量口径）：相对 `reduced-spectrum` 基线 readout max\|Δ\| ≤ 2e−5、共有状态 max\|Δ\| ≤ 2e−5、失配 0 |
| R3 | 常驻状态 ≤1152 B、O(1) 形状与长度无关、账目 declared=real、diff=0；不新增常驻状态键，McMillan 度仍 5 阶/维 |
| R4 | 建模台 bpc（3 seeds、同 ridge 预算）不劣于 `reduced-spectrum` 的 6.41187 与旧族基线 6.41447 |
| R5 | 召回台 4 格 EM 逐位相同或不劣；给出解析理由说明常数项折叠为何不改变召回判定 |
| R6 | 10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout / 同批 token）：新档 `time_not_worse_than_mamba3 = true`、`state_within_u5a = true`、流式 bpc 不劣于 `omni-unified-zp` 与 `reduced-spectrum`、`state_constant` / `all_finite` 为真 |
| R7 | 冻结表与构造期缓存逐项登记（含新增的投影表），按总内存足迹口径如实报告增量，不与 930 B 状态节省冲抵 |
| R8 | 独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为；命名遵守 `NAMING_POLICY.md` §6（语义名、无后缀与轮次标识）；不删文件 |

## 3. 台架

- 10M 同口径台复用 `reduced_spectrum_10m.py` 的 batch/step/readout 逻辑，
  臂集合新增 `folded-readout`，保留 `mamba3` / `sgc-omni` /
  `omni-unified-zp` / `reduced-spectrum` 作同轮对照；
- 12 档对偶、建模台 `O.run_cell`、召回台 `L.evaluate`、
  状态账目 `SA.account`：沿用既有口径，不放宽；
- 单路/批量逐式一致性核验。

## 4. 不冲抵条款（关键）

- 本轮是**新族内的常数项折叠**，不是第三次换族、不是再降 N，
  也不改能力口径（沿用上一轮的任务级口径）。
- 恒等式改变浮点累加顺序 ⇒ 只声称**新族内 ε-等价**
  （相对 `reduced-spectrum`）；相对 V12 旧族的 readout ε-等价
  仍不成立（换族差 1.45839），两者严格区分、不混用。
- 完整 U5a 的成立**仅在换族后的新族内**；V8
  `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13
  `U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 在 19 阶旧族内
  **不撤销**，并列登记、不冲抵。
- 冻结表增量属构造期参数，不计常驻状态；按总内存足迹口径是真实代价，
  不与状态节省冲抵。
- 建模台 bpc / 10M 流式台 bpc / us/tok / step 中位耗时口径不冲抵；
  10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`；
  静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
