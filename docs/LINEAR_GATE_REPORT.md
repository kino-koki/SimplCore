# 线性检查门修正轮：真正达标，不改判据

> 产物前预注册 `docs/LINEAR_GATE_PREREG.md`；T1~T8 不放宽，不冲抵既有台。判负档 `docs/GRAM_LINEARIZATION_10M.json`（S6=FAIL）原样保留，不回填、不改写。

结论：**FULL_U5A_ATTAINABLE_WITH_LINEAR_FROZEN_FOOTPRINT**（T1=PASS / T2=PASS / T3=PASS / T4=PASS / T5=PASS / T6=PASS / T7=PASS / T8=PASS）。

## 改正了什么

上一轮 `gram-linearized` 冻结表砍半但 10M 台 1.0903× mamba3、S6 FAIL。剖析定位到三处**实现冗余**，不是判据过严、不是机器负载、不是 Gram 分解的理论代价：

| 新恒等式 | 消去的每步开销 | 数值性质 |
|---|---|---|
| 引理 12 σ 判定化简 | 写路径 (B,P) 次 exp | 精确恒等 |
| 引理 13 Gram 因子常量折叠 | (B,P) 标量缩放乘 | ε-等价 |
| 引理 14 常量包缓存 | 6 次 Python 层重建 | 逐位恒等 |

定理 12：三条同用不改算子、状态键、McMillan 度、下界链、能力口径与冻结表 O(V·TD) 阶；推论 12.1：四条杠杆链条（降 N / 常数项折叠 / Gram 分解 / 实现修正）正交可叠加。

## 判据核验

**T2**：12 档对偶 readout max|Δ| = **9.54e-07**、共有状态 max|Δ| = **0.0**（≤ 2e-05）。

**T3**：常驻状态 **930 B**（real=930，declared=real），O(1) 形状不变，McMillan 度 5 阶/维、160 标量、键集合不变。

**T4**：建模台 bpc **6.41187** vs folded 6.41187（+0.00000）、旧族基线 6.41447（-0.00260）；逐 seed [6.4054, 6.42, 6.4102]。

**T5**：召回 4 格 EM [0.7222, 0.6806, 0.8194, 0.6528] vs 基线 [0.7222, 0.6806, 0.8194, 0.6528] **逐位相同/不劣**；引理 12 是精确判定等价，引理 13/14 只改构造期因子与取用方式。

单路/批量一致性 max|Δ| = **0.0**。冻结表 15808 B {'J': 96, 'G': 3104, 'LUT': 256, 'const': 40, 'ZV': 12288, 'scalars': 24}，与判负档 15808 B **一致**、仍低于 folded 档 31510 B（构造期参数，不计常驻状态、不冲抵）。

## 10M 同口径台（T6，同轮含全部对照臂）

`{"mamba3_us_per_token": 1.654, "linear_gate_us_per_token": 1.637, "time_ratio_to_mamba3": 0.9897, "time_not_worse_than_mamba3": true, "time_ratio_to_folded": 0.9709, "time_ratio_to_failed_gram": 0.9259, "state_bytes": 930, "state_ratio_to_mamba3": 0.8073, "state_within_u5a": true, "stream_bpc": 6.3963, "stream_bpc_vs_mamba3": -0.1888, "stream_bpc_vs_v12": -0.0068, "stream_bpc_vs_folded": 0.0, "stream_bpc_vs_failed_gram": 0.0, "state_constant": true, "all_finite": true}`

**FULL_U5A_ATTAINABLE_WITH_LINEAR_FROZEN_FOOTPRINT**：时间 1.637 us/tok（0.9897× m3、0.9709× folded、0.9259× 判负档）、状态 930 B、流式 bpc 差 m3 -0.1888 / V12 -0.0068 / folded 0.0。

达标来自**真实实现优化**，不是挑机器负载、挑批次、改 batch/tokens、调阈值或改判据；判负档与修正档在同一负载下同轮可比。

V8 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13 `U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 在 19 阶旧族内**不撤销**；本轮结论在新族内成立，并列登记、不冲抵。

## 诚实边界

- 引理 6/8/10/13 改变浮点累加顺序 ⇒ 只声称**新族内 ε-等价**；相对 V12 旧族的 readout ε-等价仍不成立（换族差 1.45839）。
- 冻结表 15,808 B 是真实构造期代价，按总足迹口径登记，不冲抵。
- V=32768 外推是解析账目（公式对照），不是实测；台架只在 V=96 上执行。
- 恒等式依赖 P=1 / K=1 / zero_pole / 固定实极点基组 / 冻结 Text；改旋钮须重证并另开一轮。
- 10M 台语料是 corpus.txt 确定性循环扩展（非独立语料）；建模台 / 10M 台 / step 中位耗时口径不冲抵。
- 规模化真训 / torch 三形式 / GPU 内核仍 `NOT_EXECUTED`；既有 DENIED / NOT_EXECUTED、§9 边界、224/224 门禁、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
