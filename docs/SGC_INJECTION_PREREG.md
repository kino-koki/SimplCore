# SGC 注入归一预注册搜索（v4 口径 mamba 轴攻坚）

**固定时间**：2026-12-20，在任何网格产物生成之前写入；append-only，
事后不得修改判据、网格或预算。

## 背景与动机

`docs/PRODUCTION_TRAIN_REPORT_V4.md` 登记：三臂同等套用 `arch_v4` 后
sgc−mamba = **+0.1828**（0/144 赢、判负），而 V3 口径是 −0.3249（赢）。
本轮攻这一根轴，**不改公平契约、不引入 attention、不新增参数、保持 LTI**。

## 唯一改动自由度

`mix_sgc` 的 IIR 注入归一化基 `sgc_gain_mode`（零参数、常数、时不变）：

- `steady`：`base = 1−a−b = |1−ρe^{iθ}|²`（V3/V4 原口径，逐位不变）
- `l2`：`base = 1/γ0 = (1+b)((1−b)²−a²)/(1−b)`，其中 AR(2) 对白噪声
  注入的输出功率闭式 `γ0 = (1−b)/((1+b)((1−b)²−a²))`（Yule-Walker，
  已用 200k 步数值仿真核对到 0.4% 内）。**把直流稳态归一升级为谐振功率
  归一**，仍是解析常数、不随 t 变 ⇒ 不破坏 LTI。
- `hybrid`：`steady` 与 `l2` 的几何平均。

`gain = base^sgc_gain_power`。`ρ/θ` 仍为常数/固定，`a,b` 不随输入变，
零新增参数，`param_ledger` 必须与 V3/V4 逐位相同。

## 预注册网格（不挑档，全列出）

主档 `lr=3e-3`，`arch_v4=True`，其余配置与
`docs/TRAIN_V4_CONFIG.json` 逐位相同（V=62 / d=64 / 2 层 / seq=128 /
batch=8 / 200 步 / 3 seeds / 48 评估窗 / Adam warmup=20）。

| 维度 | 取值 |
|---|---|
| `sgc_gain_mode` | steady, l2, hybrid |
| `sgc_gain_power` | 0.5, 1.0 |
| 合计 | **6 配置 × 3 seeds = 18 次 sgc 训练** |

其中 `steady/1.0` 是 **V4 基线**，必须逐位复现 V4 存档的 sgc 逐窗读数
（否则整轮判 `INVALID`）。

**稳健档**：对主档胜出候选与 V4 基线，各追加 `lr ∈ {1e-3, 6e-3}`
（其余逐位不变），共 2 候选 × 2 lr × 3 seeds。

## 公平契约

- 对手臂 mamba / transformer 的 144 配对窗**直接复用 V4 存档**
  `docs/PRODUCTION_TRAIN_RESULTS_V4.json`，逐位一致，只训 sgc 臂；
- 参数账 `non_embed=32800`、三臂偏差 0%，与 V3/V4 逐位相同；
- 同语料 sha、同评估窗 seed=12345、同 bootstrap seed。

## 判定（硬判据，不放宽）

对每个主档配置计算 sgc−mamba 与 sgc−transformer 的逐窗配对差、CI95、
胜窗数（144 窗）。候选 `GRANTED` 需同时满足：

1. **M1** `sgc_vs_mamba.mean_diff < 0` 且 `ci95[1] < 0` 且 `wins > 72`
2. **M2** `sgc_vs_transformer` 不回归（仍 `ci95[1] < 0`）
3. **M3** 稳健两档 `sgc_vs_mamba` 均不判负（`ci95[1] < 0` 不强制，
   但 `mean_diff` 不得显著劣于 V4 基线同 lr 档）
4. **M4** `steady/1.0` 逐位复现 V4（公平自检）
5. **M5** 参数账、AST 纯度（无 attention 算子）、gradcheck 通过

任一不过 ⇒ `DENIED`，`sgc_gain_mode` 默认仍为 `steady`，**不改主架构**；
全部 6 档读数、CI、胜窗与失败项如实登记，不得只引用有利档。

## 边界

tiny 规模（36768 参数 / 128 token 窗 / 200 步 × 3 seeds）机制对照，
不是规模化质量实证；不进 ICML 200M 主表；与 V1/V2/V3/V4 真训表、
§1.1 机制对照台、条件计算算力台、学内容诊断台、转正判据台各自成立、
不得冲抵。§9 不撤销。
