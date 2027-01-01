# 谱溯源守卫 · 双条件交集轮（产物前固定）

> 本文件在 `PROVENANCE_INTERSECTION.json` 产出之前写定。
> **不修改 T/S/A/V/N/M/H/K/B/G/F/P 任何既有判据、不覆盖既有产物、
> 原台 DENIED 一律不撤销、不冲抵、不撤销收敛轮正向读数与推送资格，
> 也不撤销 C8=True / C9=True / C10=True 的结论。**

## 0. 被前两轮读数定位的最后一格

固定基线轮 `C9=True`（6 点 Bonferroni 校正后打赢固定基线），
但负控也有 2 赢点 ⇒ F2 已登记「不得宣称架构收益」；
证书净增量轮 `C10=True`（31 点校正后 `AURC_real − AURC_ctrl < 0`），
但净增量最优点绝对 AURC 1.2079 远差于基线 0.7097，
绝对质量最优点净增量 CI 跨 0 ⇒ 已登记「错位，不得冲抵」。

两轮各自成立，但**没有直接检验过两个条件能否同时成立**。
本轮把它写成可证伪判据：在同一 45 点网格、同一样本集、
同一 Bonferroni 口径下，求

```
W_baseline = { p : P99.8889(AURC_guard(p) − AURC_fixed_baseline) < 0 }
W_net      = { p : P99.8889(AURC_real(p) − AURC_ctrl(p)) < 0 }
W_quality  = { p : AURC_guard(p) < 原台基线 0.7096805265900206 }
```

并判定 `W_baseline ∩ W_net`、`W_baseline ∩ W_net ∩ W_quality`。
这是「公平口径下、证书信息可归因、绝对质量领先」能否同时成立的
直接检验；**不新增训练、不新增网格点、不改任何阈值**。

## 1. 不可谈判的约束

四条工程约束、纯度（核仍 LTI / 无跨槽归一化权重 / 无 QKV-softmax
打分）、便宜底线、硬否决 V1/V2 一字未放宽。
**纯诊断、无新训练、不改 mixer**，复用
`docs/PROVENANCE_FIXED_BASELINE.json` 与
`docs/PROVENANCE_NET_GAIN.json` 的 45×2 组读数与同一样本集。

## 2. 设计（产物前固定）

- **主读数**：三个集合及其交集计数，45 点逐点标注
  `win_baseline` / `win_net` / `quality` 三个布尔，全列出不挑档。
- **双复核（防检验力不足）**：
  - 对 `W_baseline` 全部点各做 `n=4000` 的**证书净增量配对复核**
    （`_pair_eval`，与净增量轮同函数同种子），登记 mean_diff / CI95 /
    Bonferroni 上分位；若均不显著 ⇒ 排除「n=2000 检验力不足」。
  - 对 `W_net` 中**绝对质量最优**的点做 `n=4000` 的
    **vs 固定基线配对复核**（`_evaluate` 固定 `BASELINE_HEDGE=0.45`），
    同样登记；若仍不打赢 ⇒ 排除「n=500 检验力不足」。
  - 复核口径与点数产物前固定，不按结果增减。
- **错位量化**：45 点上 `net_diff` 与 `vs_baseline_diff` 的
  **Spearman 等级相关**（产物前固定为该单一统计量），
  如实登记系数与符号；仅作描述，不作判据。
- **口径自证**：本轮读取的两个产物其 `real_grid` / `grid` 的
  45 个 AURC 逐位一致（<1e-12）；复核函数与既有台同源。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 |
|---|---|
| **I0** | 契约：集合定义与复核口径产物前固定 / 45×3 布尔全列 / 口径自证逐位一致 / 复用原台函数 / 硬否决未去 / 纯度与便宜不放宽 / 无新训练 / C8/C9/C10 与既有台不撤销 |
| **I1** | **C11 = `len(W_baseline ∩ W_net) > 0`**（如实登记 True/False）；并登记三重交集 `W_baseline ∩ W_net ∩ W_quality` 计数 |
| **I2** | 双复核全部如实登记；`W_baseline` 各点净增量复核与 `W_net` 最优点 vs 基线复核均不得挑档引用 |
| **I3** | 纪律：不改既有判据/产物、原 `PROVENANCE_GUARD = DENIED` 与 G4 kill criteria 不撤销、收敛轮 `positive_readout=True`/`push_eligible=True` 不撤销、C6/C7/C8/C9/C10 各自成立不冲抵 / R4 / §9 |

通关 = **I0**（I1/I2 如实登记，I3 纪律项全绿）。
**本轮不改变任何既有 verdict / `positive_readout` / `push_eligible`。**

语义边界（产物前固定）：
- C11=False ⇒ 把「阈值收益」与「证书信息」的错位从描述升级为
  **可证伪判据**：在 45 点对称网格、固定基线、Bonferroni 校正下，
  「打赢基线」与「证书净增量显著」无共存点，
  与设计 §5「打不过就说明收益与架构无关」一致，如实收口。
- C11=True ⇒ 只登记「存在双条件合规点」，仍不宣称抗幻觉有效
  （R4：无带引文真实评测集不宣称），不冲抵 F2 负控结论。

## 4. 边界

- 合成台不冒充真实 benchmark；本轮**无新训练**，是交集诊断。
- 无 torch 环境 ⇒ torch 侧接线只经语法编译与 AST 静态核验。
- 门禁 100% ≠ 整体生产可用度 100%；纯度与便宜一字未放宽。
