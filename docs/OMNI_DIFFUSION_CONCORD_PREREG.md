# 收敛互补型全新 Omni 的 SGC：产物前预注册（达标后推送）

> **在跑任何实测之前写定；判据不按结果修改、不放宽、不挑档、不冲抵。**
> 按仓库纪律**显式再开一轮**：新臂 `omni-diffusion-concord`、新证据、新判据。
> 既有 `docs/CLAIMS.md`、README §9、两轮扩散 `DENIED`、
> `diffusion-canvas-unified` 的 `PARTIAL`、`omni-diffusion-complement` 的
> `DENIED`、`omni-diffusion-harmony` 的 `DENIED` 与全部历史判负档
> **原样保留、不改写、不回填、不撤销**。
> 分支 `feat/yuanbao-diffusion-fold-and-gate`（已同步云端 `main` @ `2568681`）。
> **按用户指令：达到 `PASS_COMPLEMENT` 后推送；未达则如实登记、不推送结果档。**

## 0. 上一轮诊断与本轮主张

`omni-diffusion-harmony`（Gram 门 + 即时折算 ZV + 统一 z 谱态 + **每步 sc 自条件回灌**
+ 块满画布精修）的三口径读数呈现强分化：

| 口径 | harmony | linear-gate | 差 | 读法 |
|---|---|---|---|---|
| 召回 4 格 EM | `[0.2500,0.3333,0.3333,0.3333]` | `[0.0278,0.0417,0.0139,0.0556]` | **+0.22~+0.32** | 内容绑定显著增强 |
| 建模台 bpc | 6.45323 | 6.41187 | **+0.04135**（CI 下界 >0） | 短窗预测显著变差 |
| 10M 流式 bpc | 6.4199 | 6.3963 | **+0.02357**（CI 下界 >0） | 长流预测显著变差 |
| 状态 / 冻结表 | 387 B / 5,864 B | 930 B / 15,808 B | 便宜两项达成 | 时间 1.064×（未达） |

**诊断**：即时折算 `ZV` 与 Gram 门组合让**内容绑定**（召回台）大幅增强，
但每步注入的 `γ·(Re(sc)@Pout.T)` 自条件加性项在**下一 token 预测**口径上
是噪声（信息面来自已消费历史的双向摘要，不利于自回归 logits）。
`diffusion-canvas-unified` 已证：画布精修**只在块满时**作为一次残差进入，
10M 可严格优 −0.00210、建模台持平、召回逐位相同。

**本轮主张**：保留上一轮已证增强绑定的**骨架**（Gram 门 + 即时折算 ZV +
统一 5 阶复极点 z），**去掉每步自条件回灌**，画布精修只在块满时作一次
非线性残差（unified 式）。即"强绑定骨架 × 块级双向残差"，不再每步加噪声。

## 1. 构造（产物前固定，不按结果调）

```
b = 常量包缓存（引理 14 同款；含共享 Zt / c.val_proj，不派生 ZV 表）
xf = X[tid] ; j = J[tid]                     # P=1 单次化
key = LUT[tt[idx[:,None], j]]
u   = (G[key] * G[tid[:,None]]).sum(-1) - gb   # Gram 因子门（与 linear-gate 逐式）
chk = (1/(1+exp(-u)))[:,0] * occ[idx,jj]
r0  = chk[:,None] * (Zt[v[idx,jj]] @ c.val_proj)  # 即时折算，与预计算 ZV 逐位等价
写：prev=LUT[pt] ; wg=(G[sk]*G[prev[:,None]]).sum(-1)-gb
    same=(occ>0)&(wg[:,0]>0)（σ-free）、empty、hi=(freq>0)；原地更新 v/occ/freq
谱：z = α⊙z + (xf @ Pin.T) ; spec = (Re(z)⊙a) @ Pout.T
读：r = xf + inst·λ_g·spec + r0             # 无 sc 每步回灌项
画布：canvas[:,cpos]=tid ; cpos=(cpos+1)%C
    if cpos==0:
        F   = 𝓖(A) @ X[canvas]              # (B,C,D) 一次闭式双向折叠
        τ   = Σ_d F² ; gate = τ > quantile(τ,0.5)
        ref = (F⊙gate).sum(1)
        r   = r + refine_gain·ref           # 仅块满时一次非线性残差
```

固定参数：`M=5`、`C=16`、`S=128` 槽、`P=1`、`β=0.1`、`g=12`、
`bias=0.1767766953`（沿用 `check_bias`）、`λ=0.5`（`λ_g=2λ=1.0`）、
`inst=1.0`、`refine_gain=0.5`、熵门分位 `0.5`、`seed=20270103`；
**无 γ / 无 sc 状态**（与上一轮唯一构造差异，产物前写死）。

**常驻状态实占（每路，declared=real）**：`v` 128 + `t` 128 + `occ` 16 +
`freq` 16 + `pj` 1 + `pt` 1 + `z` 40 + `canvas` 16 + `cpos` 1
= **347 B**（930 B 的 0.373×），与 L 无关、形状恒定。

**冻结表**：`J` 96 + `G` 3104 + `LUT` 256 + `const` 40 + `Pin` 640 +
`Pout` 640 + `α` 40 + `𝓖(A)` 1024 + `scalars` 24 = **5,864 B**
（15,808 B 的 0.371×）；消去唯一 O(V·D) 派生表 `ZV`，
`Zt`/`val_proj` 为各臂共享 codec 原生表，按 `linear-gate` 账目同口径不计入。

## 2. 台架（产物前固定）

- **10M 同口径台**：`10,000,000` token / `64` 路 / `corpus.txt` 确定性循环扩展
  （非独立语料）/ 同 codec / 同 ridge 预算 / 同批 token
  `tok = ids[(arange(64)+k*7) % len(ids)]` / 同 10 档 marks 与每 500 步 CE 采样；
  与 `scripts/omni_diffusion_harmony_10m.py` 逐式同口径，臂集合新增
  `omni-diffusion-concord`，保留**全部既有臂**（含全部判负档）作同轮对照。
- **建模台**：`O.run_cell`，3 seeds、L=128、n_train=8、n_eval=6、lam=1e-2，
  逐窗配对 bootstrap CI95（`random.Random(20261216)`、n=4000），基线 `linear-gate`。
- **召回台**：`L.evaluate`，4 格 L∈{256,4096} × pairs∈{4,16}、3 seeds、n_eval=24。
- **前置门**：P1 单路 ⇄ 批量一致性 12 档 ≤2e−5；P2 折叠 vs T 步轨迹 ≤4e−5；
  P3 纯度 AST 9 条（G7 用极点数组 α 定义段精确检查）；P4 接线门 9 条；
  P5 状态账 declared=real、多 L 形状不变。
- **基线取同轮重跑值**；历史报告数字仅作参照，不回填、不冲抵。

## 3. 主判据（产物前写死）

`Δbpc = bpc(concord) − bpc(linear-gate)`（同轮、同批 token、逐样本配对）。

| 编号 | 判据 | 口径 |
|---|---|---|
| **K1 此前任一 SGC 全口径更优** | 10M 台配对 `Δbpc` CI95 **上界 < 0**，且流式 bpc ≤ 同轮**每一个** SGC 臂（不含 mamba3）；建模台配对 `Δbpc` CI95 **上界 < 0**（严格）；召回 4 格 `ΔEM ≥ −0.02` 且均值 ≥ 基线 | 三口径全达 |
| **K2 比原版便宜** | 状态 **< 930 B** ∧ 冻结表 **< 15,808 B** ∧ 同轮 `us/tok` ≤ `linear-gate` ∧ `declared=real` ∧ `state_constant` ∧ `all_finite` | 三成本口径全达 |
| **K3 前置门** | P1~P5 全过 | 任一 False ⇒ `INVALID` |
| **K4 不冲抵** | 只新增文件；不改写 `docs/CLAIMS.md` 既有行、README §9、两轮扩散 `DENIED`、历轮 `PARTIAL`/`DENIED`、V8/V13 定理、224/224 门禁口径 | 静态核验 |
| **K5 边界标注** | torch 三形式、规模化真训、`MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED` | 报告必列 |

| 结论 | 条件 |
|---|---|
| **`PASS_COMPLEMENT`** | K3 ∧ K1 ∧ K2 ∧ K4 ∧ K5 |
| **`PARTIAL`** | K1/K2 未全达但非 DENIED |
| **`DENIED`** | 10M 或建模台 `Δbpc` 配对 CI95 **下界 > 0**，或召回低于 −0.02 |
| **`INVALID`** | P1~P5 任一 False |

**推送条款（本轮用户指令）**：仅当综合结论为 `PASS_COMPLEMENT` 时，
把本轮报告与证据（连同未推送的诊断档）提交并推送到
`feat/yuanbao-diffusion-fold-and-gate`；未达则如实登记，**不推送结果档冒充达标**。
`PASS_COMPLEMENT` 只成立于：冻结混合器 + 闭式 ridge readout 机制对照、
10M 同口径台与本收敛互补实现、固定门限；不得升级为 LM 质量宣称、
不得外推规模化/真机/GPU、不得撤销 README §9、不得改写既有判负档。

## 4. 公平性条款

- 新臂与全部对照臂**同一台、同一批 token、同一 codec、同一 ridge 预算、
  同一 batch/tokens、同一负载、同一轮**；不挑机器负载、不改阈值、不回填基线；
- 建模台 / 10M 流式台 / 召回台 / step 中位耗时口径**不互相冲抵**；
- 冻结表属构造期参数，不计常驻状态；`Zt`/`val_proj`/`X` 为各臂共享
  codec 原生表，按 `linear-gate` 账目同口径不计入本臂冻结表；
- 全部旋钮与门限产物前固定；调试冒烟（`--quick`）只作数值稳定性与接口自检，
  **不作结果、不参与判定、不用于挑档**；正式判定只取 10M 台一次成稿；
- 命名遵守 `NAMING_POLICY.md`：语义名、无「字母+数字」轮次编号。

## 5. 诚实边界

1. 冻结混合器 + 闭式 ridge readout 是**机制对照**，不是端到端梯度真训 LM 质量；
   10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）。
2. 「更便宜」按常驻状态 / 冻结表 / 同轮 us/tok **三口径分别**登记，
   不与质量收益冲抵；建模台 us/tok 另列、不冒充 10M 台口径。
3. 画布只含已消费历史，双向精修不泄漏未来 token；与 DiffusionGemma 生成期
   画布（含未来占位符）语义不同；用户提供的 Notion 页需 JavaScript，未取得正文。
4. 校验门沿用旧族 Gram 因子；内容读出由预计算 `ZV` 改为即时折算（逐位等价），
   谱态换统一 `z` ⇒ **仍属换族**，不声称与旧族整体 ε-等价；
   V8/V13 旧族不可达定理不撤销、并列登记、不冲抵。
5. 本环境无 torch/GPU；torch 侧构造与运行时对偶、`validate_imports.py` /
   全量 pytest / `verify_pipeline.py`、350M/1B/3B 规模化、
   `MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED`，静态自证不得代替。
6. 调试冒烟若发现数值发散，只允许**实现层稳定性修正**（不改旋钮、不改判据）
   并在报告中登记；不允许按结果换构造规则或另挑 seed。
7. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。
