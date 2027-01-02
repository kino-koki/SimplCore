# 换族杠杆：极点谱降维使状态侧 U5a 可达

> 产物前预注册 `docs/REDUCED_SPECTRUM_PREREG.md`；Q1~Q7 不放宽，不冲抵既有台。

结论：**STATE_SIDE_U5A_ATTAINABLE_IN_NEW_FAMILY**；时间侧 **STILL_NOT_ATTAINABLE**（Q1=PASS / Q2=PASS / Q3=PASS / Q4=PASS / Q5=FAIL / Q6=PASS / Q7=PASS）。

## 最大杠杆与换族

前 14 轮杠杆全部没有改动 McMillan 度 $N$；V13 覆盖数下界、V14 递推紧下界、误差放大项与每步递推算术量**全部 ∝ N**（定理 6）⇒ 降 $N$ 是唯一线性压低整条下界链的杠杆。

| 边界 | 旧族 N=608 | 新族 N=160 | 比例 |
|---|---|---|---|
| 覆盖数下界 | 1514.80 B | 398.63 B | 0.2632 |
| 递推族紧下界 | 1881.97 B | 522.22 B | 0.2775 |
| 紧下界 + 哈希 | 2178.97 B | 819.22 B | 0.3759 |
| 每步递推算术量 | 608 次乘加 | 160 次乘加 | 0.2632 |

新族：K=1 振荡块（ρ=0.999）+ 3 实极点 ⇒ 5 阶/维、P=1 探针、局部卷积关、实极点基组开。

## 判据核验

**Q2**：常驻状态 **930 B**（real=930，declared=real），O(1) 形状不变，McMillan 度 5 阶/维，160 个状态标量。

**Q3**：建模台 bpc **6.41187** vs 旧族基线 6.41447（差 **-0.00260**，不劣）；逐 seed [6.4054, 6.42, 6.4102] vs [6.4083, 6.422, 6.4131]。

**Q4**：召回 4 格 EM [0.7222, 0.6806, 0.8194, 0.6528] vs 基线 [0.7222, 0.6806, 0.8194, 0.6528] **逐位相同**；12 档对偶 readout max|Δ|=**0.0**、状态 max|Δ|=**0.0**。解析理由：召回档 `sgc_blend=0 / pole_bank_gain=0 / local_kernel=0`，完全不进入谱状态分支 ⇒ 与谱**解析无关**。

**Q6**：相对 V12 档的 readout max|Δ| = **1.45839**，ε-等价**不成立**，如实登记、不声称逐位质量相同。

单路/批量逐式一致性 max|Δ| = **2.37e-07**（≤ 2e-05）。冻结表 19222 B {'J': 96, 'C': 18830, 'LUT': 256, 'const': 40}（构造期参数，不计常驻状态）。

## 10M 同口径台（Q5）

`{"mamba3_us_per_token": 2.515, "reduced_us_per_token": 2.917, "time_ratio_to_mamba3": 1.1598, "time_not_worse_than_mamba3": false, "state_ratio_to_mamba3": 0.8073, "state_within_u5a": true, "stream_bpc_vs_mamba3": -0.1888, "stream_bpc_vs_v12": -0.0068}`

**状态侧 U5a 可达；时间侧「不劣于 mamba3」未达成**，按预注册 Q5 不放宽判据、如实判 FAIL。V8 `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13 `U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 在旧族内不撤销，本轮换族结论与之并列登记、不冲抵。

## 诚实边界

- 本轮是**换族**（改算子谱 / McMillan 度）后的可达性研究，不是在 V13 的 19 阶 ε-等价族内推翻定理 2。
- 「不丢能力」从 readout ε-等价改为任务级口径是**显式口径变更**；ε-等价不成立、readout 差已登记。
- 冻结表属构造期参数，不计常驻状态；按总内存足迹口径是真实代价，不与 930 B 的状态节省冲抵。
- 建模台 bpc / 10M 流式台 bpc / us/tok 口径不冲抵；10M 台语料是 corpus.txt 确定性循环扩展（非独立语料）。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`；既有 DENIED / NOT_EXECUTED、§9 边界、224/224 门禁、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
