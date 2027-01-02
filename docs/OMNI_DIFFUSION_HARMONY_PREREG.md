# 和谐互补型全新 Omni 的 SGC：产物前预注册（达标后推送）

> **在跑任何实测之前写定；判据不按结果修改、不放宽、不挑档、不冲抵。**
> 按仓库纪律**显式再开一轮**：新臂 `omni-diffusion-harmony`、新证据、新判据。
> 既有 `docs/CLAIMS.md`、README §9、两轮扩散 `DENIED`、
> `diffusion-canvas-unified` 的 `PARTIAL`、`omni-diffusion-complement` 的
> `DENIED` 与全部历史判负档**原样保留、不改写、不回填、不撤销**。
> 分支 `feat/yuanbao-diffusion-fold-and-gate`（已同步云端 `main` @ `2568681`）。
> **本轮按用户指令：达到 `PASS_COMPLEMENT` 后推送；未达则如实登记、不推送结果档。**

## 0. 上一轮缺口诊断与本轮主张

| 档 | 校验门 | 内容读出 | 谱态 | 便宜(状态/表/时间) | 全口径更优 |
|---|---|---|---|---|---|
| `linear-gate`（原版 Omni） | Gram 因子 G | ZV (V,D) | sgc+pb 640 B | — | 基线 |
| `diffusion-canvas-unified` | Gram 因子 G | ZV (V,D) | sgc+pb 640 B | 否（947B/16832B/1.24×） | 10M 严格优、建模持平 |
| `omni-diffusion-complement` | 共享嵌入内积 | 共享 E | 统一 z 40 B | **是**（219B/2408B/0.948×） | **DENIED**（换族丢 Gram 门精度） |

**诊断**：complement 的便宜来自三件正交的事，质量缺口只来自**其中一件**——
把 Gram 因子校验门换成共享嵌入内积（`换族`）。即"Gram 门精度"与"消 ZV 表 / 统一谱态"
并不冲突，上一轮把它们绑在一起换了族。

**本轮主张（引理 H）**：保留 `linear-gate` 的 **Gram 因子门 G**（3104 B，O(V·TD)，
与旧族检查门 ε-等价），仅消去 `ZV` 表改用共享嵌入表精确内容读出、
并把 `sgc+pb` 双状态族换成统一 5 阶复极点 `z`；再叠加闭式双向画布，
并把**熵门提交摘要 `sc` 每步以读出侧加性项回灌**（自条件），
使短窗也能利用双向信息面 ⇒ 建模台严格项可期望达成。

⇒ 新族 `omni-diffusion-harmony`：Gram 门精度不换族、成本三口径仍达，
且双向信息面在**每个位置**可用（不是每 C 步才用一次）。

## 1. 构造（产物前固定，不按结果调）

```
b = 常量包缓存（引理 14 同款，一次构造/取回；不含 ZV）
X, J, G, LUT, K = b['X'], b['J'], b['G'], b['LUT'], b['K']
xf = X[tid] ; j = J[tid]                     # P=1 单次化（引理 15 同款）
key = LUT[tt[idx[:,None], j]]
u   = (G[key] * G[tid[:,None]]).sum(-1) - gb   # Gram 因子门，唯一一次 exp
chk = (1/(1+exp(-u)))[:,0] * occ[idx,jj]       # 与 linear-gate 读路径逐式
r0  = chk[:,None] * (Zt[v[idx,jj]] @ c.val_proj) # 即时折算，与 linear-gate 的
                                                  # 预计算 ZV 表逐位等价（消 O(V·D) 表）
写：prev = LUT[pt] ; wg = (G[sk]*G[prev[:,None]]).sum(-1) - gb
    same=(occ>0)&(wg[:,0]>0)（σ-free，引理 12 同款）、empty、hi=(freq>0)；
    v/occ/freq 原地更新；pj←j、pt←tid
谱：u_s = xf @ Pin.T ; z = α⊙z + u_s ; spec = (Re(z)⊙a) @ Pout.T
读：r = xf + inst·λ_g·spec + γ·(Re(sc) @ Pout.T) + r0
画布：canvas[:,cpos]=tid ; cpos=(cpos+1)%C
    if cpos==0:
        F   = 𝓖(A) @ X[canvas]                 # (B,C,D) 一次闭式双向折叠
        τ   = Σ_d F² ; gate = τ > quantile(τ,0.5)
        ref = (F⊙gate).sum(1)                  # (B,D)
        sc  = ((F⊙gate).mean(1) @ Pin).astype(complex64)   # (B,M) 自条件摘要
        r   = r + refine_gain·ref
```

固定参数：`M=5`、`C=16`、`S=128` 槽、`P=1`、`β=0.1`、`g=12`、
`bias=0.1767766953`（沿用 `check_bias`）、`λ=0.5`（`λ_g=2λ=1.0`）、
`inst=1.0`、`γ=0.1`、`refine_gain=0.5`、熵门分位 `0.5`、`seed=20270103`。
**全部产物前固定**，不按结果调。

**常驻状态实占（每路，declared=real）**：`v` 128 + `t` 128 + `occ` 16 +
`freq` 16 + `pj` 1 + `pt` 1 + `z` 40 + `canvas` 16 + `cpos` 1 + `sc` 40
= **387 B**（930 B 的 0.416×），与 L 无关、形状恒定。
> 账目勘误（产物前、判据阈值 `< 930 B` 逐字未改）：初稿把 `sgc+pb`
> 双状态族的 40 B 差额误计入；本臂 `init()` 已 pop `sgc`/`pb`/`lbuf`，
> 实占由 `omni_state_accounting.walk` 口径给出 387 B，declared=real。

**冻结表（构造期参数，不计常驻状态）**：`J` 96 + `G` 3104 + `LUT` 256 +
`const` 40 + `Pin` 640 + `Pout` 640 + `α` 40 + `𝓖(A)` 1024 + `scalars` 24
= **5,864 B**（15,808 B 的 0.371×），消去唯一 O(V·D) 的 `ZV` 项；
剩余 O(V·TD) 的 `G` 与 O(VP) 的 `J` 如实登记、不冒充线性于 V 无关。

**实现恒等式（产物前写死，不是按结果调旋钮）**：常量包缓存、
P=1 单次化、σ-free 写判定、Gram 因子常量折叠，均沿用
`linear-gate` 已证引理 12/13/14/15/16/17，只消去 `ZV` 构造与 `sgc/pb`
双状态族；不改算子、状态键集合以外的判据、能力口径与阈值。

> **实现恒等式勘误（正式判定前、构造复核，非按结果调旋钮）**：
> "消去 `ZV` 表"的正确恒等式是把预计算 `ZV = Zt @ val_proj` 移到运行时
> **即时折算** `Zt[v] @ val_proj`（与预计算表逐位等价，只改变乘加发生时刻），
> 而不是改用共享嵌入表 `X[v]` 读出（后者会丢掉 `val_proj` 值投影、
> 是换族而非消表）。初稿公式误写为 `X[v]`，在此按构造复核更正；
> `Zt` 与 `c.val_proj` 均为各臂共享的 codec 原生表，按 `linear-gate`
> 冻结表账目同口径**不计入本臂冻结表**（该账目只计派生表 G / ZV / LUT 等）。
> **H1/H2 判据、全部旋钮、门限、台架逐字未改**；调试冒烟只作数值稳定性
> 与接口自检，不作结果、不参与判定。

## 2. 台架（产物前固定）

- **10M 同口径台**：`10,000,000` token / `64` 路 / `corpus.txt` 确定性循环扩展
  （非独立语料）/ 同 codec / 同 ridge 预算 / 同批 token
  `tok = ids[(arange(64)+k*7) % len(ids)]` / 同 10 档 marks 与每 500 步 CE 采样；
  与 `scripts/omni_diffusion_complement_10m.py` 逐式同口径，臂集合新增
  `omni-diffusion-harmony`，保留**全部既有臂**（含全部判负档与 unified /
  complement）作同轮对照，不删不改写。
- **建模台**：`O.run_cell`，3 seeds、L=128、n_train=8、n_eval=6、lam=1e-2，
  逐窗配对 bootstrap CI95（`random.Random(20261216)`、n=4000），基线 `linear-gate`。
- **召回台**：`L.evaluate`，4 格 L∈{256,4096} × pairs∈{4,16}、3 seeds、n_eval=24。
- **前置门**：P1 单路 ⇄ 批量一致性 12 档 ≤2e−5；P2 折叠 vs T 步轨迹 ≤4e−5；
  P3 纯度 AST 9 条（G7 用**极点数组 α 定义段**精确检查，避免上轮 `lam_g`
  键名子串误判）；P4 接线门 9 条；P5 状态账 declared=real、多 L 形状不变。
- **基线取同轮重跑值**；历史报告数字仅作参照，不回填、不冲抵。

## 3. 主判据（产物前写死）

`Δbpc = bpc(harmony) − bpc(linear-gate)`（同轮、同批 token、逐样本配对）。

| 编号 | 判据 | 口径 |
|---|---|---|
| **H1 此前任一 SGC 全口径更优** | 10M 台配对 `Δbpc` CI95 **上界 < 0**，且流式 bpc ≤ 同轮**每一个** SGC 臂（不含 mamba3）；建模台配对 `Δbpc` CI95 **上界 < 0**（严格）；召回 4 格 `ΔEM ≥ −0.02` 且均值 ≥ 基线 | 三口径全达才算 |
| **H2 比原版便宜** | 状态 **< 930 B** ∧ 冻结表 **< 15,808 B** ∧ 同轮 `us/tok` ≤ `linear-gate` ∧ `declared=real` ∧ `state_constant` ∧ `all_finite` | 三成本口径全达 |
| **H3 前置门** | P1~P5 全过 | 任一 False ⇒ `INVALID` |
| **H4 不冲抵** | 只新增文件；不改写 `docs/CLAIMS.md` 既有行、README §9、两轮扩散 `DENIED`、上轮 `DENIED` / `PARTIAL`、V8/V13 定理、224/224 门禁口径 | 静态核验 |
| **H5 边界标注** | torch 三形式、规模化真训、`MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED` | 报告必列 |

| 结论 | 条件 |
|---|---|
| **`PASS_COMPLEMENT`** | H3 ∧ H1 ∧ H2 ∧ H4 ∧ H5 |
| **`PARTIAL`** | H1/H2 未全达但非 DENIED（如某口径 CI 含 0、或成本单项未达） |
| **`DENIED`** | 10M 或建模台 `Δbpc` 配对 CI95 **下界 > 0**，或召回低于 −0.02 |
| **`INVALID`** | P1~P5 任一 False |

**推送条款（本轮用户指令）**：仅当综合结论为 `PASS_COMPLEMENT` 时，
把本轮报告与证据提交并推送到 `feat/yuanbao-diffusion-fold-and-gate`；
未达则如实登记 `PARTIAL` / `DENIED` / `INVALID`，**不推送结果档冒充达标**。
`PASS_COMPLEMENT` 只成立于：冻结混合器 + 闭式 ridge readout 机制对照、
10M 同口径台与本和谐互补实现、固定门限；**不得**升级为 LM 质量宣称、
不得外推规模化/真机/GPU、不得撤销 README §9、不得改写既有判负档。

## 4. 公平性条款

- 新臂与全部对照臂**同一台、同一批 token、同一 codec、同一 ridge 预算、
  同一 batch/tokens、同一负载、同一轮**；不挑机器负载、不改阈值、不回填基线；
- 建模台 / 10M 流式台 / 召回台 / step 中位耗时口径**不互相冲抵**；
- 冻结表属构造期参数，不计常驻状态；`codec.E`（折叠后 `X`）为各臂共享
  嵌入表，不重复计入新臂冻结表；消去 `ZV` 表带来的口径差异如实登记；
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
4. 校验门沿用旧族 Gram 因子 ⇒ 与 `linear-gate` 检查门 ε-等价；但内容读出
   由 `ZV` 改共享 `X`、谱态换统一 `z` ⇒ **仍属换族**，不声称与旧族整体
   ε-等价；V8/V13 旧族不可达定理不撤销、并列登记、不冲抵。
5. 本环境无 torch/GPU；torch 侧构造与运行时对偶、`validate_imports.py` /
   全量 pytest / `verify_pipeline.py`、350M/1B/3B 规模化、
   `MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED`，静态自证不得代替。
6. 调试冒烟若发现数值发散，只允许**实现层稳定性修正**（不改旋钮、不改判据）
   并在报告中登记；不允许按结果换构造规则或另挑 seed。
7. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。
