# 常数项折叠：完整 U5a 可达

> 产物前预注册 `docs/FOLDED_READOUT_PREREG.md`；R1~R8 不放宽，不冲抵既有台。

结论：**FULL_U5A_ATTAINABLE_IN_NEW_FAMILY**（R1=PASS / R2=PASS / R3=PASS / R4=PASS / R5=PASS / R6=PASS / R7=PASS / R8=PASS）。

## 杠杆定位

上一轮换族把 N 从 608 降到 160 后，时间仍 1.1598× mamba3，剩余开销全在**与 N 无关的常数项**（定理 6 推论 6.1 已说明降 N 无法再压低它们）。本轮杠杆与之正交：不动 N、不再换族，用六条恒等式把常数项搬到构造期或消去（定理 8）。

| 恒等式 | 消去/搬走的常数项 | 逐位性 |
|---|---|---|
| 引理 5 den≡1 (P=1) | hits/比较/stack/sum/maximum/除法 | 逐位 |
| 引理 6 投影折叠 ZV=Zt@val_proj | (B,CD)@(CD,D) matmul | ε-等价 |
| 引理 7 紧凑表内联 | C.__getitem__ Python 封装 | 逐位 |
| 引理 8 K=1 读出退化 | r_sgc 的 reduce | ε-等价 |
| 引理 9 sgc 原地轮换 | 每步 np.stack 分配 | 逐位 |
| 引理 10 pb 增益拆分 | pb_full concatenate | ε-等价 |

定理 8：六条同用不改 N、不改状态键、不改下界链（覆盖 398.63 B / 递推 522.22 B / 含哈希 819.22 B）；推论 8.1：N 线性律与常数项折叠正交可叠加。

## 判据核验

**R2**：12 档对偶 readout max|Δ| = **1.575e-06**、共有状态 max|Δ| = **0.0**（≤ 2e-05），全 PASS。

**R3**：常驻状态 **930 B**（real=930，declared=real），O(1) 形状不变，McMillan 度 5 阶/维、160 标量、键集合不变。

**R4**：建模台 bpc **6.41187** vs 换族档 6.41187（+0.00000）、旧族基线 6.41447（-0.00260）；逐 seed [6.4054, 6.42, 6.4102]。

**R5**：召回 4 格 EM [0.7222, 0.6806, 0.8194, 0.6528] vs 基线 [0.7222, 0.6806, 0.8194, 0.6528] **逐位相同/不劣**；理由：召回档 `sgc_blend=0 / pole_bank_gain=0 / local_kernel=0`，不进入谱与实极点分支，引理 6/7 对 P=2 通用、引理 5 由实现自动恢复 den。

单路/批量一致性 max|Δ| = **0.0**。冻结表 31510 B {'J': 96, 'C': 18830, 'LUT': 256, 'const': 40, 'ZV': 12288}，相对换族档 **+12288 B**（ZV 12,288，构造期参数，不计常驻状态、不与状态节省冲抵）。

## 10M 同口径台（R6）

`{"mamba3_us_per_token": 5.235, "folded_us_per_token": 3.783, "time_ratio_to_mamba3": 0.7226, "time_not_worse_than_mamba3": true, "time_ratio_to_reduced_spectrum": 0.6678, "state_bytes": 930, "state_ratio_to_mamba3": 0.8073, "state_within_u5a": true, "stream_bpc": 6.3963, "stream_bpc_vs_mamba3": -0.1888, "stream_bpc_vs_v12": -0.0068, "stream_bpc_vs_reduced_spectrum": 0.0, "state_constant": true, "all_finite": true}`

**FULL_U5A_ATTAINABLE_IN_NEW_FAMILY**：状态 930 B（0.8073× m3）、时间 3.783 us/tok（0.7226× m3、0.6678× 换族档）、流式 bpc 差 m3 -0.1888 / V12 -0.0068 / 换族档 0.0。

V8 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13 `U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 在 19 阶旧族内**不撤销**；本轮结论在新族内成立，并列登记、不冲抵。

## 诚实边界

- 引理 6/8/10 改变浮点累加顺序 ⇒ 只声称**新族内 ε-等价**；相对 V12 旧族的 readout ε-等价仍不成立（换族差 1.45839）。
- 恒等式依赖 P=1 / K=1 / zero_pole / 固定实极点基组；改旋钮须重证并另开一轮。
- ZV 12,288 B 是真实构造期代价，按总足迹口径登记，不冲抵。
- 10M 台语料是 corpus.txt 确定性循环扩展（非独立语料）；建模台 / 10M 台 / step 中位耗时口径不冲抵。
- 规模化真训 / torch 三形式 / GPU 内核仍 `NOT_EXECUTED`；既有 DENIED / NOT_EXECUTED、§9 边界、224/224 门禁、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
