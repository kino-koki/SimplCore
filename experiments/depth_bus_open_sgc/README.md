# `exp/depth-bus-open-sgc` 实验目录索引

> **收口结论：没有验证到"更好"，因此不视为 SGC。**
> 便宜与状态契约守住了；性能/召回只在"放开纯度直接加可寻址层"那一步兑现；
> 后续接口级尝试在冻结特征 + 闭式 ridge 口径下均无叠加收益。
> 完整总账见 [`ITERATION_SUMMARY.md`](ITERATION_SUMMARY.md)。
> 本文件是**导航索引**，不产生新证据、不改写任何既有结论/读数/判据。

## 四轮迭代（每轮：预注册 → 读数 → 复算 → 报告）

| 轮 | 预注册 | 读数 | 复算 | 报告 | 结果 |
|---|---|---|---|---|---|
| 1 深度轴总线 × 纯度预算 | `PREREG.md` | `RESULTS.json` | `check.py` / `CHECK.json` | `REPORT.md` | G1–G7：5 PASS / 2 FAIL |
| 2 P0 布线秩探针 | `WIRING_RANK_PREREG.md` | `WIRING_RANK_RESULTS.json` | `wiring_rank_check.py` / `WIRING_RANK_CHECK.json` | `WIRING_RANK_REPORT.md` | TRIGGER（36/36 r90=1） |
| 3 P1 端口化 | `PORT_PREREG.md` | `PORT_RESULTS.json` | `port_check.py` / `PORT_CHECK.json` | `PORT_REPORT.md` | H1–H6：4 PASS / 2 FAIL |
| 4 两处修复五臂归因 | `FINAL_PREREG.md` | `FINAL_RESULTS.json` | `final_port_check.py` / `FINAL_CHECK.json` | `FINAL_REPORT.md` | I0–I8：6 PASS / 3 FAIL |

台架源码：`depth_bus_bench.py`（轮 1）、`wiring_rank_probe.py`（轮 2）、
`port_probe.py`（轮 3）、`final_port_probe.py`（轮 4）。
每一轮的复算脚本都**只读**读数、按各自预注册原样复算，退出码非 0 表示有闸判负。

## 轮 5：纯度回收阶梯（触发「可视为 SGC」）

| 预注册 | 读数 | 复算 | 报告 | 结果 |
|---|---|---|---|---|
| `PURITY_RECLAIM_PREREG.md` | `PURITY_RECLAIM_RESULTS.json` | `purity_reclaim_check.py` / `PURITY_RECLAIM_CHECK.json` | `PURITY_RECLAIM_REPORT.md` | **J0–J8：9/9 PASS（触发）** |

台架 `purity_reclaim_probe.py` 只读复用 `purity_budget/purity_budget_bench.py`；
候选 `u3-lti` 把可寻址层内部的内容成对打分 **4→0（回收 100%）**，
EM **0.3688**（相对 `p0-sgc` 11.38×、相对 P1 现状 +34.3%），
状态 19552 B 逐位不变、台内成本 **0.914× 现状**。
按预注册 §3 触发条件登记为**「可视为 SGC：自身纯度更大、同时更强、
保持状态与便宜」**，仅限机制对照口径，不等于规模化真训。
`docs/CLAIMS.md` 追加 1 条 `已证·机制对照` 条目。

## 轮 6（最终优化轮，最后推送）：FINAL_OPT

| 预注册 | 读数 | 复算 | 报告 | 结果 |
|---|---|---|---|---|
| `FINAL_OPT_PREREG.md` | `FINAL_OPT_RESULTS.json` | `final_opt_check.py` / `FINAL_OPT_CHECK.json` | `FINAL_OPT_REPORT.md` | **K0–K8：7 PASS / 2 FAIL（不触发）** |

产物前写死候选 `v3-slim-p4`（P=4 用满冻结探针）+ 阶梯
`v1-slim`/`v2-slim-p3`。**优化未通过**：K2 更强（−0.1142）、
K7 不挑档判负；按预注册不触发新登记、不追加正面 CLAIMS 条目。
**但状态瘦身成功**：`v1-slim` 真删 4128 B 无用状态
（19552→15424 B，**−21.1%**），12/12 cells 逐位等价，零副作用。
P 增大会在写入侧复制绑定、稀释精确记忆 ⇒ EM 单调下降
（0.3688 → 0.2901 → 0.2546），已如实登记。
分支最终形态仍为 `u3-lti`；本轮产物做最后一次推送。

## 轮 7（解耦轮）：DECOUPLE

| 预注册 | 读数 | 复算 | 报告 | 结果 |
|---|---|---|---|---|
| `DECOUPLE_PREREG.md` | `DECOUPLE_RESULTS.json` | `decouple_check.py` / `DECOUPLE_CHECK.json` | `DECOUPLE_REPORT.md` | **L0–L8：7 PASS / 2 FAIL（不触发）** |

按上一轮数据给出的下一步，把读出探针数 R 与写入探针数 W 分离；
产物前写死候选 `d2-r4w2`（R=4/W=2）+ 七臂阶梯。
**不触发**：L2 更强（−0.1034）、L7 不挑档判负。

**归因收获**：固定 W=2 下 R 2→3→4，EM **0.3688→0.3441→0.2654**
单调下降（写入复制为零）⇒ 读出侧等权累加本身稀释信号，
上一轮「写入复制主导」被**部分证伪**（原句不回填）。
L0 的 24 项逐位一致含 `d4-r4w4`≡上一轮 `v3-slim-p4`（EM 0.2546）。
两轮优化合起来：在纯度 (0,0) 原语集合里 R=W=2 已是本台甜蜜点，
再进一步需新原语并重新预注册。分支最终形态仍为 `u3-lti`。

## 收口后诊断（纯测量，不是第五轮架构迭代）

| 文件 | 作用 |
|---|---|
| `GAP_DIAGNOSIS_PREREG.md` | 产物前固定的推论 P-a/b/c、六条读数、证伪型判定 |
| `gap_diagnosis.py` / `GAP_DIAGNOSIS_RESULTS.json` | 纯测量 / 3 seeds × 496 对逐 seed 读数 |
| `gap_diagnosis_check.py` / `GAP_DIAGNOSIS_CHECK.json` | 复算判定：**SUPPORTED** |
| `GAP_DIAGNOSIS_REPORT.md` | 把 FINAL_REPORT 的定性出口变成数字 |

## 背景与工程登记

- `BACKGROUND_CORRECTION.md`：Loom 算力倍率口径与开源状态校订
  （3.19–3.25× 是**等价算力**，同尺寸吞吐仅基线 85–95%）。
- `CI_ORDER_AUDIT.md`：云端 CI 编排断裂实证链；三处 ci.yml 缺陷已修复并
  云端复验，core 85/85、package 12/12 全绿；
  full 的 `Full pytest suite` 因本地无 torch、云端日志 403 不可读，
  按 `NOT_EXECUTED` 如实保留。

## 一键复跑（顺序无关，各自独立）

```bash
cd experiments/depth_bus_open_sgc
python3 depth_bus_bench.py --out RESULTS.json && python3 check.py || true
python3 wiring_rank_probe.py --out WIRING_RANK_RESULTS.json && python3 wiring_rank_check.py
python3 port_probe.py --out PORT_RESULTS.json && python3 port_check.py || true
python3 final_port_probe.py --out FINAL_RESULTS.json && python3 final_port_check.py || true
python3 gap_diagnosis.py --out GAP_DIAGNOSIS_RESULTS.json && python3 gap_diagnosis_check.py
python3 purity_reclaim_probe.py --out PURITY_RECLAIM_RESULTS.json && python3 purity_reclaim_check.py
python3 final_opt_probe.py --out FINAL_OPT_RESULTS.json && python3 final_opt_check.py || true
python3 decouple_probe.py --out DECOUPLE_RESULTS.json && python3 decouple_check.py || true
```

`|| true` 处表示"判负是预期结果"，不是脚本出错。

## 边界（必须随任何结论一起读）

- 全部为**冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；
  2 vCPU / 无 torch / 无 GPU；L ≤ 8192；`us_per_token` 是台内相对成本，
  绝对 wall-clock 不外推。
- 各台并列登记、**不得互相冲抵**；README §9 不撤销；
  `docs/CLAIMS.md` 原表行不回填（仅按 P0 触发条件追加 1 行判负）。
- 规模化真训（30–100M / 1B token、官方基线内核、预注册五闸门）是唯一
  未关的判定场，本环境 `NOT_EXECUTED`。
- 署名恒 `kino-koki`；`main` 分支未动。
