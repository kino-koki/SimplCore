# V8：10M 同口径台重跑最优档（产物前预注册）

> 承接 `docs/OMNI_ABSOLUTE_CHEAPER_RESEARCH.md` §5 路径 3 与
> `docs/OMNI_FINITE_PRECISION_RESEARCH.md` 「10M 同口径台重跑最优档搬
> 时间不劣口径（登记为 NOT_EXECUTED 子项）」。**显式重开一轮**。
> 在跑实测**之前**写定判据 T1~T6，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论。

## 1. 本轮要回答的问题

此前「时间不劣 / 时间变慢」有两个互不可比的口径：
建模台 `us_per_token`（`omni_sgc_bench.run_cell`）与
step 中位耗时（ABA 交错），而 mamba3 的 1.527 us/tok 来自
**10M 流式台**（`docs/OMNI_10M_BENCH.json`）。V7 §5 路径 3 指出
须把最优档搬到 10M 同口径台，才可把「时间不劣」放到可比口径下判定。

本轮在**与 `scripts/omni_10m_bench.py` 完全相同的台架**
（同 tokens / batch / corpus 循环扩展 / codec / ridge readout /
流式 held-out bpc / 每 1M token 记录点）上，重跑：

| 臂 | 每路状态来源 |
|---|---|
| `mamba3` | 既有 `BatchMamba3`（对照） |
| `sgc-omni` | 既有 `BatchOmni`（零代价折叠历史档） |
| `omni-lever3` | 新 `BatchLever3`（V3 未知杠杆档，uint8 id + 冻结表反查） |
| `omni-zero-pole` | 新 `BatchZeroPole`（零极点消去档） |

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| T1 | 4 臂同台同批 token、同 corpus / codec / readout 拟合口径，逐臂登记 `state_bytes_per_lane`、`us_per_token` 首→末、`stream_bpc`、状态恒定、数值有限 |
| T2 | 新批量臂与单路档公式逐式同构：单路 12 档对偶 max\|Δ\| ≤ 2e-5（沿用 V3/Z 轮，不放宽） |
| T3 | 状态实占口径 = 单路 `state_bytes()` × batch，与 `ndarray.nbytes` 一致 |
| T4 | 「U5a 时间不劣」判定：10M 同口径台上 `us_per_token` 不劣于 mamba3（≤1.0×） |
| T5 | 质量不劣：`stream_bpc` 与既有 `sgc-omni` 同台读数不劣（≤ 0.01） |
| T6 | 独立可选实现，不改写任何既有算子、证据、判据与缺省行为；各臂全列出不挑档 |

## 3. 口径与不冲抵条款

- 本轮 `tokens` 默认 **10,000,000**、batch=64，与既有 10M 台逐字同口径；
  若因环境改规模，须在产物 `meta` 中显式登记，且**不得与既有 10M 读数冲抵**。
- `stream_bpc` 是流式路径上冻结 readout 的 held-out 读数，
  与建模台 `us_per_token` / `bpc`、step 中位耗时三种口径**互不冲抵**。
- 本轮**不重定义** U5a；若 T4 为假，只是把「时间不劣」从建模台口径
  升级为 10M 同口径台下的实测结论，不撤销 V7 的信息论下界结论。
- 冻结表字节属构造期参数，不计常驻状态；换 codec 族 / 连续输入 /
  换 tokenizer 不自动外推。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`，静态自证不得代替。
- 既有 `docs/OMNI_10M_BENCH.json` 原文件不改写，本轮另存新证据文件。
