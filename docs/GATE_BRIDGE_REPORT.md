# 冻结常量包桥接轮：第五条正交杠杆

> 产物前预注册 `docs/GATE_BRIDGE_PREREG.md`；B1~B9 不放宽，不冲抵既有台。全部历史判负档原样保留、不回填、不改写。

结论：**BRIDGE_LEVER_ATTAINABLE**（B1=PASS / B2=PASS / B3=PASS / B4=PASS / B5=PASS / B6=PASS / B7=PASS / B8=PASS / B9=PASS）。

## 杠杆

把全能型的互补能力轴从**运行时状态表**搬到线性检查门的**构造期冻结常量包**：`u`→`w_sgc`、`probe`→`ZV`、`spectrum`→`wpb`，三处落点都是 `_bundle` 构造期本就新建或按 codec 缓存的数组，确定性原位重参数化 ⇒ 零新增冻结字节、零新增状态键、零新增每步算术；不触碰 `G` / `gb` ⇒ 引理 12/13 逐位保持。

## 判据核验

**B0**：缺省关闭档与 `linear-gate` 单路/批量 max&#124;Δ&#124; = **0.0**、12 档 readout 差 0.0。

**B2**：12 档状态对偶 max&#124;Δ&#124; = **0.0**（≤ 2e-05）；readout max&#124;Δ&#124; = **0.062551975** 属构造期重参数化的能力变化，如实登记。

**B3**：常驻状态 **930 B**（real=930，declared=real），O(1) 形状不变、McMillan 度 5 阶/维；`live_u` 真实轴档 1062 B ≤1152 B。

**B4**：冻结表 15808 B {'J': 96, 'G': 3104, 'LUT': 256, 'const': 40, 'ZV': 12288, 'scalars': 24}，与 `linear-gate` / 判负档**逐项一致**、低于 folded 档 31510 B ⇒ 零新增冻结字节。

**B6**：建模台 bpc **6.41193** vs gate 6.41187（+0.00007）、旧族基线 6.41447（-0.00253）。

**B7**：召回 4 格 EM [0.7222, 0.6806, 0.8194, 0.6528] vs 基线 [0.7222, 0.6806, 0.8194, 0.6528]。逐位相同/不劣。

**B8**：多探针 P=4 档状态 933 B < 原版 omni 16064 B；step 中位 4.018 us/tok vs 单槽 1.399 us/tok（step 中位口径，不与 10M 台冲抵）。

## 10M 同口径台（B5，同轮含全部对照臂）

`{"mamba3_us_per_token": 1.692, "sgc_omni_us_per_token": 6.181, "linear_gate_us_per_token": 1.683, "gate_bridge_us_per_token": 1.678, "time_ratio_to_mamba3": 0.9917, "time_not_worse_than_mamba3": true, "time_vs_omni": 0.2715, "omni_speedup": 3.6836, "time_vs_linear_gate": 0.997, "time_ratio_to_folded": 0.9894, "time_ratio_to_failed_gram": 0.9545, "state_bytes": 930, "state_ratio_to_mamba3": 0.8073, "state_ratio_to_omni": 0.0579, "state_within_u5a": true, "stream_bpc": 6.3963, "stream_bpc_vs_mamba3": -0.1888, "stream_bpc_vs_omni": -0.0068, "stream_bpc_vs_v12": -0.0068, "stream_bpc_vs_gate": 0.0, "state_constant": true, "all_finite": true}`

## 诚实边界

- 三条折叠是**构造期重参数化**，不等于把全能型四轴的运行时动态写表能力原样搬进 930 B 状态；`live_u` 与 `P>1` 是可选真实轴通道，其代价按 B3/B8 如实登记。
- 相对 `linear-gate` 只声称状态/判定逐位等价，不声称 readout 逐位相同。
- 冻结表属构造期参数，不计常驻状态；按总足迹口径是真实代价，不冲抵。
- 10M 台语料为 corpus.txt 确定性循环扩展（非独立语料）；台架只在 V=96 上执行，V=32768 外推仅作解析账目。
- 规模化真训 / torch 三形式 / GPU 内核 / 远端 CI 仍 `NOT_EXECUTED`；既有 DENIED / NOT_EXECUTED、§9 边界、224/224 门禁口径与全部历史判负档保持原状。
