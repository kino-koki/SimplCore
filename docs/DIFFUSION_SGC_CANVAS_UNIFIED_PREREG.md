# 统一读出折叠画布扩散-SGC：相对 Omni 绝对性优于（产物前预注册）

> **在跑任何实测之前写定；判据不按结果修改、不放宽、不挑档、不冲抵。**
> 本轮按仓库纪律**显式重开一轮**：新臂 `diffusion-canvas-unified`、新证据文件、
> 新判据；上一轮 `docs/DIFFUSION_SGC_CANVAS_PREREG.md` 的 D1~D6 及其
> `DENIED_10M` / 综合核验负结果**原样保留、不改写、不回填、不撤销**。
> 分支 `feat/yuanbao-diffusion-fold-and-gate`（已同步云端 `main` @ `2568681`）。

## 0. 上一轮读数与本轮的命题

上一轮 `diffusion-canvas` 在 10M 同口径台：**成本三项全达**（737 B / 1.216 us/tok /
2,368 B 冻结表，对照 `linear-gate` 930 B / 2.491 us/tok / 15,808 B），但
`Δbpc = +0.01114`、CI95 `[+0.01013, +0.01214]` ⇒ `DENIED_10M`；建模台
`+0.01015`、召回最低格 `−0.0278`。**机制诊断**：上一轮把扩散画布做成
**独立主干**，丢掉了 Omni 族已证最优的冻结内容读出（ZV + 严格校验门 +
固定实极点基组），只留单位嵌入 + 谱读出 ⇒ 平滑换掉了精确内容取址。

本轮命题（C3 职责分离的正面用法）：

> **不替换 Omni 的读出骨架，只在它之上叠加「一次闭式双向画布精修」作为
> 非线性残差特征**：基线逐位等于 `linear-gate`，新增项是因果极点组
> 不可能有的**反时间 / 双向**信息面，且熵门提交引入输入依赖的非线性。
> 若该信息面对下一 token 有预测力，同预算 ridge readout 必利用它 ⇒
> held-out bpc 严格下降；否则被压到零权重，读数不劣于基线。

## 1. 新臂构造（产物前固定）

`DiffusionCanvasUnifiedBatch(LinearGateBatch)`：

```
r0, st = LinearGateBatch.step_ids(...)        # 与云端最新 Omni 逐位同一读出
canvas[:, p] = tid (uint8) ; p = (p+1) % C
if p == 0（画布满）:
    H    = X[canvas]                          # (B,C,D) 复用共享嵌入表，无独立内容表
    F    = 𝓖(A) @ H                          # (B,C,D) 一次闭式折叠，无迭代循环
    τ    = Σ_d F² ;  gate = τ > quantile(τ, 0.5)   # 熵门硬提交，σ-free
    ref  = (F ⊙ gate).sum(1)                 # (B,D) 提交摘要
    r    = r0 + refine_gain · ref
else:
    r    = r0
```

- `𝓖(A) = (I−βA)^{-1}(1−β)`，`A` 为固定极点基组给出的对称 Toeplitz 双向谱核
  （`M=5`：`[0.97e^{0.35i}, 0, 0.5, 0.9, 0.99]`），构造期常数，不含 λ、不含输入；
- `β=0.1`、`C=16`、`refine_gain=0.5`、熵门分位 `0.5` **全部产物前固定**；
- 新冻结表仅 `𝓖(A)` (C,C) float32 = 1,024 B；`X` 复用各臂共享的 `codec.E`；
- 新常驻状态仅 `canvas` (C,) uint8 + `cpos` (1,) uint8 = **17 B**；
  合计 **947 B**（`linear-gate` 930 B 的 1.0183×），与 L 无关、形状恒定。

**与 DiffusionGemma 的关系**：canvas / block-AR / self-conditioning /
entropy-bound commit 的**信息面**沿用；但画布只含**已消费历史**（不泄漏未来 token），
T 步迭代折叠为一次算子作用，骨干仍是纯谱卷积、无 Q/K/V、无 KV cache。

## 2. 台架（产物前固定）

- **10M 同口径台**：`10,000,000` token / `64` 路 / `corpus.txt` 确定性循环扩展
  （非独立语料）/ 同 codec / 同 ridge 预算 / 同批 token
  `tok = ids[(arange(64)+k*7) % len(ids)]` / 同 marks（10 档）与 CE 采样（每 500 步）；
  与 `scripts/diffusion_canvas_10m.py` 逐式同口径，臂集合新增
  `diffusion-canvas-unified`，保留 `mamba3` / `sgc-omni` / `omni-unified-zp` /
  `reduced-spectrum` / `folded-readout` / `gram-linearized` 判负档 /
  `linear-gate` / 上一轮 `diffusion-canvas` **全部同轮对照**，不删不改写。
- **建模台**：`O.run_cell`，3 seeds、L=128、n_train=8、n_eval=6、lam=1e-2，
  逐窗配对 bootstrap CI95（`random.Random(20261216)`、n=4000）。
- **召回台**：`L.evaluate`，4 格 L∈{256,4096} × pairs∈{4,16}、3 seeds、n_eval=24。
- **前置门**：P1 单路 ⇄ 批量一致性 12 档 ≤2e−5；P2 折叠 vs T 步轨迹 ≤4e−5；
  P3 纯度 AST 9 条；P4 接线门（r0 复用 / canvas 写 / 𝓖(A) 作用 / 熵门 / 摘要）；
  P5 状态账 declared=real、多 L 形状不变。
- 配对 CE 与 CI 口径沿用上一轮；**基线取同轮重跑值**，历史报告数字仅作参照。

## 3. 主判据（产物前写死）

`Δbpc = bpc(unified) − bpc(linear-gate)`（同轮、同批 token、逐样本配对）。

| 编号 | 判据 | 口径 |
|---|---|---|
| **A1 绝对性优于（主）** | 10M 台 `Δbpc` 配对 CI95 **上界 < 0**；建模台配对 CI95 **上界 < 0**（严格，非 ≤+0.01）；召回 4 格 `ΔEM ≥ −0.02` | 相对**同轮** linear-gate |
| **A2 前置门** | P1~P5 全过 | 任一 False ⇒ `INVALID` |
| **A3 成本如实登记** | 状态 947 B、冻结表 16,832 B（含线性门 15,808 + 𝓖(A) 1,024）、同轮 us/tok 比值，**逐项登记、不冒充更便宜、不与质量收益冲抵** | 并列登记，不参与 PASS 判定 |
| **A4 不冲抵** | 只新增文件；不改写 `docs/CLAIMS.md` 既有行、README §9、两轮扩散 `DENIED`、上一轮 `DENIED_10M` 与综合核验负结果、Gram 判负档、V8/V13 定理、224/224 门禁口径 | 静态核验 |
| **A5 边界标注** | torch 三形式、规模化真训、`MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED` | 报告必列 |

| 结论 | 条件 |
|---|---|
| **`PASS_ABSOLUTE`** | A2 ∧ A1 ∧ A4 ∧ A5（A3 只登记） |
| **`DENIED`** | `Δbpc` 配对 CI95 **下界 > 0**，或召回低于 −0.02 |
| **`PARTIAL`** | A1 未全达但非 DENIED（如 CI 含 0） |
| **`INVALID`** | P1~P5 任一 False |

`PASS_ABSOLUTE` **只成立于**：冻结混合器 + 闭式 ridge readout 机制对照、
10M 同口径台、本统一读出画布实现与固定门限；**不得**升级为 LM 质量宣称、
不得外推规模化/真机/GPU、不得撤销 README §9、不得改写既有判负档。

## 4. 公平性条款

- 新臂与 `linear-gate` **同一台、同一批 token、同一 codec、同一 ridge 预算、
  同一 batch/tokens、同一负载、同一轮**；不挑机器负载、不改阈值、不回填基线；
- 建模台 / 10M 流式台 / 召回台口径**不互相冲抵**；
- 冻结表属构造期参数，不计常驻状态；其增量 1,024 B 如实登记为代价；
- `β=0.1` / `C=16` / `refine_gain=0.5` / 分位 `0.5` / `M=5` **全部产物前固定**，
  不按结果调；调试冒烟（`--quick`）只作数值稳定性与接口自检，不作结果、不挑档；
- 命名遵守 `NAMING_POLICY.md`：语义名、无「字母+数字」轮次编号。

## 5. 诚实边界

1. 新臂状态 **947 B > 930 B**、冻结表 **16,832 B > 15,808 B**；本轮不宣称
   "比 Omni 更便宜"，只宣称（若 A1 成立）"质量绝对优于"，成本增量并列登记。
2. 画布只含已消费历史，双向精修不泄漏未来 token；与 DiffusionGemma 生成期画布
   （含未来占位符）语义不同。
3. 用户提供的 Notion 参考页需 JavaScript，未取得正文；架构参考以
   DiffusionGemma 公开技术资料与本仓既有证据为准。
4. 本环境无 torch/GPU；torch 侧构造与运行时对偶、规模化真训、
   `MMLU/FLORES/XTREME` 全部 `NOT_EXECUTED`，静态自证不得代替。
5. 调试冒烟若发现数值发散，只允许**实现层稳定性修正**（不改旋钮、不改判据），
   并在报告中登记；不允许按结果换构造规则或另挑 seed。
6. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。
