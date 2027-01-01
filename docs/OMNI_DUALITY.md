# 单路 ⇄ 批量逐位对偶实测

> 纯 numpy 真实数值；判据产物前固定：全部状态键与读出 max|Δ| ≤ 2e-05（float32 累加顺序噪声界）。

结论：**PASS**（12/12 档），每档 64 步。

| 用例 | max abs Δ | 结论 |
|---|---|---|
| omni seed=0 nb=1 | 0.0000005 | PASS |
| omni seed=0 nb=8 | 0.0000005 | PASS |
| omni seed=0 nb=64 | 0.0000005 | PASS |
| mamba3 seed=0 nb=8 | 0.0000001 | PASS |
| omni seed=1 nb=1 | 0.0000004 | PASS |
| omni seed=1 nb=8 | 0.0000004 | PASS |
| omni seed=1 nb=64 | 0.0000004 | PASS |
| mamba3 seed=1 nb=8 | 0.0000000 | PASS |
| omni seed=2 nb=1 | 0.0000005 | PASS |
| omni seed=2 nb=8 | 0.0000005 | PASS |
| omni seed=2 nb=64 | 0.0000005 | PASS |
| mamba3 seed=2 nb=8 | 0.0000000 | PASS |

## 最大误差分布（全部用例各键上界）

| 键 | max abs Δ |
|---|---|
| freq | 0.0000000 |
| lbuf | 0.0000000 |
| occ | 0.0000000 |
| pb | 0.0000000 |
| pj | 0.0000000 |
| prev | 0.0000000 |
| pt | 0.0000001 |
| readout | 0.0000005 |
| s | 0.0000001 |
| sgc | 0.0000000 |
| t | 0.0000001 |
| v | 0.0000000 |

## 意义与边界

- PASS ⇒ `OMNI_10M_BENCH.md` 的批量向量化臂与 `OMNI_SGC_BENCH.md` 的单路臂是同一套公式，两份读数可互引；
- 状态字节仍按**每路**计（10M 台 64 路并发是吞吐测法，不是把状态乘 64 的架构代价）；
- 本检查是公式级对偶，不是 torch 三形式（forward/chunk/step）逐位对偶：本机无 torch，该项仍为 `NOT_EXECUTED`；
- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 互相冲抵。
