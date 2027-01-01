# 零代价折叠：产物前预注册判据

> 本文件在正式档**之前**写定，判据不按结果修改；跑完在
> `OMNI_SGC_BENCH.md` 与 `OMNI_ZERO_COST_RESULT.md` 如实登记 PASS / FAIL。

## 主张

全新 `sgc-omni` 用**结构重参数化**把全部 SGC 能力在构造期折进同一份算子与
同一份状态：运行时只有一次 `CollisionAwareHashArm.step`，零新增状态键、
零新增递推、零新增 FFT、零新增模块、零新增参数（每步仅多 O(D) 逐元素乘）。

## 折叠档（由 `OMNI_SGC_PROBE.md` 的网格探路选定，产物前固定）

`u_gain=0.1, fold_probe=0.02, fold_spec=0`；对照的"全轴真实共存"档
`sgc-omni-full` 保留在同一张表，其状态/时间代价如实登记，不隐藏。

## 固定判据

| 编号 | 判据 | 口径 |
|---|---|---|
| Z1 | 零状态增量 | `sgc-omni.state_bytes == sgc-h-long.state_bytes`（逐位相等） |
| Z2 | 零时间代价 | `sgc-omni.us_per_token ≤ sgc-h-long.us_per_token × 1.10` |
| Z3 | 质量不劣 | `sgc-omni.bpc ≤ sgc-h-long.bpc + 0.001` |
| Z4 | 超两大对手 | 对 `rope-attn` 与 `mamba3` 各自 CI95 上界 < 0 且赢窗全胜 |
| Z5 | 能力全覆盖 | `arch/` 下 11 个 SGC 相关模块全部进入覆盖账本（门禁对账） |

## 口径与限定

- 台架：`seeds=3、L=128/512、训练窗 8 / 评估窗 6`，真实语料 char 级，
  同一 codec / E / λ / 窗口，冻结混合器 + 闭式 ridge readout 的**机制对照**；
- 不是端到端梯度真训；不与 `equal_budget` 真训表、`docs/CLAIMS.md`、
  `README.md` §9 互相冲抵；
- 若某判据 FAIL，如实登记 FAIL 与实测数字，不改判据、不挑档、不删读数。
