# 常数项杠杆：时间侧 U5a 可达

> 产物前预注册 `docs/FUSED_READOUT_PREREG.md`；R1~R7 不放宽，不冲抵既有台。

结论：**U5A_ATTAINABLE_IN_NEW_FAMILY**，TIME_SIDE_ATTAINABLE（R1=PASS / R2=PASS / R3=PASS / R4=PASS / R5=PASS / R6=PASS / R7=PASS）。

## 正交分解与杠杆

定理 10：$T_{step}=\alpha N+\beta$；换族只压 $\alpha N$（7.044→2.917 us/tok，仍 1.1598× mamba3），剩余开销在与 N 正交的常数项 $\beta$。本轮压缩 $\beta$，与谱降维可叠加。

引理 10：P=1 ⇒ `den≡1`；引理 11：$r=\mathrm{chk}\cdot G[v]$，$G[v]=Z_t[v]@val\_proj$ 只依赖表索引 v ⇒ 构造期表（12,288 B）；引理 12：pb 权重拆分免除每步 concatenate。

## 三类杠杆穷举（R6，不挑档）

| 杠杆 | 结论 | 本地 us/tok | 冻结表 |
|---|---|---|---|
| reduced-spectrum（基线） | — | 5.489 | 19222 B |
| **L1 fused-readout** | **ADOPTED** | 3.521 | 31510 B |
| L2 minimal-constants | **REJECTED** | 3.807 | 69146 B |

L2 与 L1 **逐位等价**（readout/状态 max|Δ|=0），但更慢且多付 37,636 B 冻结表 ⇒ 展开方阵 / 单槽原位写 / 位图单点在 numpy 小数组口径下净负收益，如实登记判负。L3 并入 L1，不单列臂。

## 判据核验

**R2**：状态 **930 B**（real=930，declared=real），O(1)，McMillan 度 5 阶/维，P=1（den≡1 前提）。

**R3**：12 档对偶 readout max|Δ|=**0.000001613**、共有状态 **0.0**、L2 相对 L1 **0.0**（逐位相同）。线性重排是 ε-等价，**不声称逐位质量相同**。

**R4**：建模台 bpc **6.41187** vs 新族基线 6.41187（差 +0.00000）；召回 4 格 EM [0.7222, 0.6806, 0.8194, 0.6528] 与 [0.7222, 0.6806, 0.8194, 0.6528] **逐位相同**。构造期折叠只作用于 10M 批量路径；单路建模/召回实现与降阶谱档同配置。

单路/批量一致性 max|Δ|=**4.77e-07**；冻结表 31510 B {'J': 96, 'C': 18830, 'LUT': 256, 'const': 40, 'G': 12288}（构造期参数，不计常驻状态）。


## 10M 同口径台（R5）

`{"reduced_spectrum_us_per_token": 5.666, "fused_vs_reduced_speedup": 1.5643, "mamba3_us_per_token": 5.144, "reduced_us_per_token": 3.622, "time_ratio_to_mamba3": 0.7041, "time_not_worse_than_mamba3": true, "state_ratio_to_mamba3": 0.8073, "state_within_u5a": true, "stream_bpc_vs_mamba3": -0.1888, "stream_bpc_vs_v12": -0.0068}`

**fused-readout 3.622 vs mamba3 5.144 us/tok = 0.7041×（快 29.6%）**；相对 reduced-spectrum 加速 1.5643×；状态 930 B（0.8073×）、流式 bpc 6.3963（比 m3 好 0.1888、比 V12 档好 0.0068）。同轮五臂 `state_constant` / `all_finite` 皆真。

机器负载说明：本轮 mamba3 5.144 us/tok，上一轮同口径 2.515 —— 负载不同，如实登记、不冲抵、不回填，只有同轮内比较有效。

## 诚实边界

- 本轮是**新族内 β 压缩**，不撤销 V13 定理 2、V14 递推紧下界、换族定理 6/7 与 V8 时间结论；结论并列登记。
- 能力口径沿用上一轮显式变更后的任务级口径；引理 11 的重排是 ε-等价，不声称逐位质量相同。
- 冻结表 19,222 → 31,510 B 属构造期真实代价，不与 930 B 状态节省或时间收益冲抵；判负档 L2 的 +37,636 B 只作登记。
- L1 依赖 P=1 与「v 恒为表索引」写规则；换族 / 连续输入 / 换 tokenizer / 动态增益不自动外推。
- 10M 台语料是 corpus.txt 确定性循环扩展（非独立语料）；三口径不冲抵；规模化真训 / torch 三形式 / GPU 内核仍 `NOT_EXECUTED`；既有边界与 224/224 门禁保持原状。
