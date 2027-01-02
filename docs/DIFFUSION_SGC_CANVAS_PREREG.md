# 折叠画布扩散-SGC vs 云端最新 Omni：产物前预注册

> **在跑任何实测之前写定；判据不按结果修改、不放宽、不挑档、不冲抵。**
> 分支 `feat/yuanbao-diffusion-fold-and-gate`（已同步云端 `main` @ `2568681`）。
> 架构：`docs/DIFFUSION_SGC_CANVAS_ARCH.md`；实现：
> `simplcore/core/arch/sgc_diffusion_canvas.py`（torch 侧，`NOT_EXECUTED`）、
> `scripts/diffusion_canvas_readout.py`（numpy 参考 + 单路适配器）。
> 台架：`scripts/diffusion_canvas_10m.py`（10M 同口径台）、
> `scripts/diffusion_canvas_bench.py`（建模台 / 召回台 / 状态账 / 对偶与纯度自检）。

## 0. 问题与基线

问一个可证伪的问题：**本轮「折叠画布扩散-SGC」能否在同一 10M 同口径台上，
相对云端最新 SGC 的 Omni（`linear-gate` 档，即 `main` 最新完成态）
同时做到「更优秀」与「更便宜」？**

基线读数（`docs/LINEAR_GATE_REPORT.md` / `docs/LINEAR_GATE_10M.json`，仅作历史参照；
**正式比较一律取同轮重跑值**）：

| 口径 | 云端最新 Omni (`linear-gate`) |
|---|---|
| 常驻状态 | 930 B（0.8073× mamba3 1152 B） |
| 10M 台 us/tok | 1.637（0.9897× mamba3、0.9709× folded） |
| 10M 台流式 bpc | 6.3963（vs mamba3 −0.1888） |
| 建模台 bpc | 6.41187（3 seeds） |
| 召回 4 格 EM | [0.7222, 0.6806, 0.8194, 0.6528] |
| 冻结表 | 15,808 B（O(V·TD)，V=96） |

`mamba3` 与全部既有臂（`sgc-omni`、`omni-unified-zp`、`reduced-spectrum`、
`folded-readout`、`gram-linearized` 判负档）**同轮保留**，不删、不改写、不回填。

## 1. 台架（产物前固定）

- **10M 同口径台**：`10,000,000` token / `64` 路 / `corpus.txt` 确定性循环扩展
  （非独立语料）/ 同 `codec` / 同 ridge readout 预算 / 同批 token /
  `tok = ids[(arange(64)+k*7) % len(ids)]`；复用 `scripts/linear_gate_10m.py`
  的 `run_step` / `marks`（每 1/10 档）/ `ce_samples`（每 500 步）逐式，
  仅**新增一个臂** `diffusion-canvas` 与配对 CE 采集。
- **建模台**：`O.run_cell` 口径，3 seeds、`L=128/512`、同 `n_train/n_eval`、同 `lam=1e-2`、
  同 `codec.E`；新臂单路适配器接入 `O.features`。
- **召回台**：`L.evaluate` 口径，seeds=3、`L∈{256,1024,4096}`、`pairs∈{4,16}`、
  `n_eval=24`，召回台旋钮口径不变。
- **状态账**：`omni_state_accounting.walk` 口径递归实占，declared=real、diff=0，
  多 L 档形状不变。
- **对偶/纯度自检**：单路 ⇄ 批量一致性 ≤ `2e-05`；闭式折叠与 T 步轨迹 ≤ `4e-05`
  （沿用 `docs/SGC_DIFFUSION_FOLD_GATE_SELFCHECK.json` 的界）；AST 纯度守卫 9 条。
- 两轮独立 seeds `(3,4,5)` / `(6,7,8)` 用于配对 bootstrap CI95；bootstrap
  `n=4000`、固定 `random.Random(20261216)`（沿用 `R.boot_ci`）。

## 2. 前置门（先于任何判定）

| 门 | 判据 |
|---|---|
| P1 单路/批量一致性 | 12 档 readout max\|Δ\| ≤ 2e−05、共有状态 max\|Δ\| ≤ 2e−05 |
| P2 闭式折叠 | 折叠解 vs T 步轨迹终态 ≤ 4e−05；`𝓖(A)` 与 `buf` 作用可由 (C,C) 常数矩阵复算 |
| P3 纯度守卫 | 无 Q/K/V、无 softmax 路由、无跨槽归一化、无 RoPE/KV cache；λ 只走乘性增益；`α`/`𝓖(A)` 构造期常数不含输入 |
| P4 接线 | 画布精修与自条件摘要**真进入**训练/评估同一入口（防死构造），AST 可复算 |
| P5 账目 | `declared=real`、`diff=0`、状态与 L 无关；冻结表逐项登记、不并入常驻状态 |

**任一 Pi=False ⇒ `INVALID`**：既不判 PASS 也不判架构判负，不得用读数翻案、不得按结果改门。

## 3. 判据（产物前写死）

记 `Δbpc = bpc(diffusion-canvas) − bpc(linear-gate)`（同轮、同批 token、逐样本配对），
`ΔEM` 为召回 4 格差，`R_t = us/tok(canvas) / us/tok(linear-gate)`（同轮），
`S = state_bytes_per_lane(canvas)`，`F = 冻结表(canvas)`。

| 编号 | 判据 | 口径 |
|---|---|---|
| **D1 更优秀** | 10M 台 `Δbpc` 配对 CI95 **上界 < 0**；建模台 3 seeds `Δbpc ≤ +0.01` 且配对 CI95 上界 < +0.01；召回 4 格 `ΔEM ≥ −0.02` | 相对**同轮** linear-gate |
| **D2 更便宜（状态）** | `S < 930` 且 `state_constant`、`all_finite`、declared=real、多 L 档形状不变 | 实占口径 |
| **D3 更便宜（时间）** | 同轮 `R_t ≤ 1.00`，且 `throughput_last` ≤ 同轮 `linear-gate` 值；不得靠改 batch/tokens/负载/挑档达成 | 10M 同口径台 |
| **D4 更便宜（总足迹）** | `F ≤ 15808` 且冻结表与 V 无关（无 O(V²)/O(V·TD) 项） | 逐项账目 |
| **D5 不冲抵** | 只新增文件；不改写 `docs/CLAIMS.md` 既有行、README §9、两轮扩散 `DENIED`、Gram 判负档、V8/V13 定理、224/224 门禁口径 | 静态核验 |
| **D6 边界标注** | torch 三形式、规模化真训、`MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED` | 报告必列 |

| 结论 | 条件 |
|---|---|
| **`PASS`（更优秀且更便宜）** | P1~P5 全过 ∧ D1 ∧ D2 ∧ D3 ∧ D4 ∧ D5 ∧ D6 |
| **`PARTIAL`** | D1 成立但 D2/D3/D4 未全达，或成本全达而 D1 只在部分口径成立；登记为「机制有效但不足以同时成立」 |
| **`DENIED`** | `Δbpc` 配对 CI95 **下界 > 0**（更优秀被否），或 `R_t` 下界 > 1.00，或召回低于 −0.02 |
| **`INVALID`** | P1~P5 任一 False |

`PASS` **只成立于**：tiny/冻结混合器 + 闭式 ridge readout 机制对照、10M 同口径台、
本折叠画布实现与固定门限；**不得**升级为 LM 质量宣称、不得外推规模化/真机/GPU、
不得撤销 README §9、不得改写既有判负档。

## 4. 必报项（不挑档）

- 同轮**全部臂**的 `wall_s` / `state_bytes_per_lane` / `throughput_first/last` /
  `stream_bpc` / `marks`；
- 逐样本配对 CE 的 `Δbpc` / CI95 / 赢样本数（相对 `linear-gate` 与 `mamba3` 各一份）；
- 建模台逐 seed bpc、逐窗配对差、CI95、赢窗数；召回 4 格 EM 全档；
- 状态账逐键分解、冻结表逐项分解、纯度/对偶自检逐条结果；
- 失败配置（若有）全档登记，不删不藏、不按结果改判据或门限。

## 5. 公平性条款

- 新臂与 `linear-gate` **同一台、同一批 token、同一 codec、同一 ridge 预算、
  同一 batch/tokens、同一负载、同一轮**；不挑机器负载、不改阈值、不回填基线读数；
- 基线用**同轮重跑值**，不拿历史报告数字顶替正式比较（历史值仅作参照）；
- 建模台 / 10M 流式台 / step 中位耗时 / 召回台口径**不互相冲抵**；
- 冻结表属构造期参数，不计常驻状态；其节省不与状态/时间/质量收益冲抵；
- 画布长 `C=16`、`M=5`、`β=0.1`、`γ=0.1`、
  `θ_gate`=谱能量中位数、`refine_gain=0.1`、`inst_gain=1.0`、
  `bind_gain=0.2`（前驱 tid + 复用 `codec.E` 精确反查）、`λ=0.5`
  **全部产物前固定**，不按结果调；
- 调试冒烟（`--quick`，128k token）只用于**数值稳定性与接口自检**，
  不作结果、不参与判定、不用于挑档；正式判定只取 10M 同口径台一次成稿；
- 命名遵守 `NAMING_POLICY.md`：语义名、无「字母+数字」轮次编号。

## 6. 实现修正登记（判据与旋钮未改）

调试冒烟发现自条件摘要若注入 LTI 递推输入 `u`，会形成 `γ/(1−ρ_max) > 1`
的正反馈使谱态溢出。修正为**自条件走读出侧加性项**、不进递推输入；
`γ=0.1` 等全部旋钮与产物前判据**逐字未改**，属实现层数值稳定修正。
同时按 C3 职责分离补齐 `PrevTokenBinding`（1 字节前驱 tid + 复用冻结嵌入表
精确反查）。调试冒烟显示「随机 LSH 桶表」是有损压缩、损害质量，经 C3
「稀疏精确保留」复核**移除**，改为精确 tid 反查，无独立内容表；
`bind_gain=0.2` 与全部旋钮、判据在本正式实验前写死于 §5，不按结果追加。

## 7. 诚实边界

1. 10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）；机制对照不是
   端到端梯度真训 LM 质量。
2. 画布只含**已消费历史**，双向精修不泄漏未来 token；与 DiffusionGemma 的
   生成期画布（含未来占位符）语义不同，如实登记。
3. 用户提供的 Notion 参考页需 JavaScript，未取得正文；架构参考以
   DiffusionGemma 公开技术资料与本仓既有证据为准。
4. 本环境无 torch/GPU；torch 侧构造与运行时对偶、规模化真训、`MMLU/FLORES/XTREME`
   全部 `NOT_EXECUTED`，静态自证不得代替。
5. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。
