# 互补型全新 Omni 的 SGC：产物前预注册

> **在跑任何实测之前写定；判据不按结果修改、不放宽、不挑档、不冲抵。**
> 按仓库纪律**显式重开一轮**：新臂 `omni-diffusion-complement`、新证据、新判据。
> 既有 `docs/CLAIMS.md`、README §9、两轮扩散 `DENIED`、上一轮 `DENIED_10M`、
> `diffusion-canvas-unified` 的 `PARTIAL` 与全部历史判负档**原样保留、不改写、不回填、不撤销**。
> 分支 `feat/yuanbao-diffusion-fold-and-gate`（已同步云端 `main` @ `2568681`）。

## 0. 命题与「互补」的准确定义

现有三份互补证据，各自只占一角：

| 档 | 便宜 | 质量 | 缺什么 |
|---|---|---|---|
| `linear-gate`（云端最新 Omni） | — | 10M 6.3963 / 建模 6.41187 | 冻结表 15,808 B 含 O(V·TD) Gram 因子与 O(V·D) ZV；状态 930 B |
| `diffusion-canvas`（上轮，独立主干） | 737 B / 1.050 us/tok / 2,368 B | +0.01114 判负 | **丢掉 Omni 精确内容定容表**，只剩 1 字节前驱 tid 弱绑定 |
| `diffusion-canvas-unified`（本轮前） | 947 B / 3.019 us/tok / 16,832 B | 10M −0.00210 严格优 | 把 Omni 重骨架整份背下来 ⇒ 更贵；建模台持平 |

**本轮主张**：不把扩散当主干、也不把 Omni 骨架整份背下来，而是做**族级互补**——
把 Omni 的「精确内容定容表」与扩散的「闭式双向画布 + 统一复极点谱态」熔成
**一份新族**，并用共享嵌入表即时内积消掉全部 O(V) 冻结表：

1. **内容定容表（来自 Omni）**：uint8 tid 槽 + σ-free 严格校验门 + 高频碰撞槽
   选择性淘汰；校验相似度取 `codec.E[a]·codec.E[b]`（各臂共享嵌入表，
   单位向量 ⇒ 内积即相似度），**Gram 因子表 G 与 ZV 表全部消去**，
   无独立内容表、无 O(V²) / O(V·TD) / O(V·D) 项。
2. **统一复极点谱态（来自扩散）**：`[0.97e^{0.35i}, 0, 0.5, 0.9, 0.99]`
   五阶 LTI 递推 `z=α⊙z+u`，一族覆盖 Omni 的 `sgc(2,K,D)` + `pb(3,D)`
   双状态族 ⇒ **省掉 640 B 常驻状态**，且极点常数不含 λ、不含输入。
3. **闭式双向画布（来自扩散）**：uint8 tid 环（16 B）+ `𝓖(A)` 一次闭式作用
   + 谱能量中位熵门硬提交，作为**非线性残差特征**；T 步迭代折叠为一次算子，
   画布只含已消费历史、不泄漏未来 token。
4. **Identity 路径**：`x` 逐位进特征（C3 职责分离），防低通平滑糊掉离散绑定。

⇒ 新臂 `omni-diffusion-complement`：**219 B 常驻 / 2,408 B 冻结表**，
两者均与词表 V 无关、与长度 L 无关。这是"全新 Omni 的 SGC"而非叠加补丁：
`mixer="sgc"` 主名不变，关闭开关时既有键/API/数值/纯度守卫/流式对偶不变。

## 1. 构造（产物前固定，不按结果调）

```
x  = X[tid]                          # 共享嵌入表，各臂同一 codec.E
u  = x @ Pin.T ;  z = α⊙z + u       # (M,) complex64，构造期常数 α
spec = (Re(z)⊙a) @ Pout.T           # LTI 谱读出
j  = ((x @ Pin.T)>0) @ pw           # 复用 Pin 作冻结 LSH 探针，32 桶
s  = Σ_d X[v[:,j]] ⊙ x             # 共享嵌入表即时内积，σ-free 相似度
chk= σ(g·(s−bias)) · occ[:,j]      # g=12，bias=0.1767766953（沿用 check_bias）
r0 = chk[:,None] · X[v[:,j]]       # 精确内容读出
写：前驱桶 pj，same=(s_prev>bias)（σ-free）、empty、hi=(freq>0)，
    按 linear-gate 同款规则原地更新 v/occ/freq；pj←j，pt←tid
canvas[:,cpos] = tid ; cpos=(cpos+1)%C
if cpos==0（块满）:
    F   = 𝓖(A) @ X[canvas]          # (B,C,D) 一次闭式双向折叠
    τ   = Σ_d F² ; gate = τ > quantile(τ,0.5)
    ref = (F⊙gate).sum(1)
    r   = x + inst·λ_g·spec + r0 + refine_gain·ref
else:
    r   = x + inst·λ_g·spec + r0
```

固定参数：`M=5`、`C=16`、`β=0.1`、`g=12`、`bias=0.1767766953`、
`λ=0.5`（`λ_g=2λ=1.0`）、`inst=1.0`、`refine_gain=0.5`、熵门分位 `0.5`、
`S=128` 槽、`seed=20270103`。**全部产物前固定**，不按结果调。

**常驻状态实占（每路，declared=real）**：`v` 128 + `occ` 16 + `freq` 16 +
`pj` 1 + `pt` 1 + `z` 40 + `canvas` 16 + `cpos` 1 = **219 B**（930 B 的 0.235×）。
**冻结表**：`Pin` 640 + `Pout` 640 + `α` 40 + `𝓖(A)` 1024 + `pw` 40 + 标量 24
= **2,408 B**（15,808 B 的 0.152×），与 V 无关。

## 2. 台架（产物前固定）

- **10M 同口径台**：`10,000,000` token / `64` 路 / `corpus.txt` 确定性循环扩展
  （非独立语料）/ 同 codec / 同 ridge 预算 / 同批 token
  `tok = ids[(arange(64)+k*7) % len(ids)]` / 同 10 档 marks 与每 500 步 CE 采样；
  与 `scripts/diffusion_canvas_unified_10m.py` 逐式同口径，臂集合新增
  `omni-diffusion-complement`，保留**全部既有臂**（含两轮判负档与 unified）
  作同轮对照，不删不改写。
- **建模台**：`O.run_cell`，3 seeds、L=128、n_train=8、n_eval=6、lam=1e-2，
  逐窗配对 bootstrap CI95（`random.Random(20261216)`、n=4000），基线 `linear-gate`。
- **召回台**：`L.evaluate`，4 格 L∈{256,4096} × pairs∈{4,16}、3 seeds、n_eval=24。
- **前置门**：P1 单路 ⇄ 批量一致性 12 档 ≤2e−5；P2 折叠 vs T 步轨迹 ≤4e−5；
  P3 纯度 AST 9 条；P4 接线门 8 条；P5 状态账 declared=real、多 L 形状不变。
- **基线取同轮重跑值**；历史报告数字仅作参照，不回填、不冲抵。

## 3. 主判据（产物前写死）

`Δbpc = bpc(complement) − bpc(best_sgc)`，其中 `best_sgc` 为**同轮所有 SGC 臂**
（不含 mamba3）在该口径上的最佳值；10M 台以 `linear-gate` 为主要对照，
建模台以 `linear-gate` 为对照。

| 编号 | 判据 | 口径 |
|---|---|---|
| **C1 此前任一 SGC 全口径更优** | 10M 台配对 `Δbpc`（vs linear-gate）CI95 **上界 < 0**，且流式 bpc ≤ 同轮**每一个** SGC 臂；建模台配对 `Δbpc` CI95 **上界 < 0**（严格，非 ≤+0.01）；召回 4 格 `ΔEM ≥ −0.02` 且均值 ≥ 基线 | 三口径全达才算 |
| **C2 比原版便宜** | 状态 **< 930 B** ∧ 冻结表 **< 15,808 B** ∧ 同轮 `us/tok` ≤ `linear-gate` ∧ `declared=real` ∧ `state_constant` ∧ `all_finite` | 三成本口径全达 |
| **C3 前置门** | P1~P5 全过 | 任一 False ⇒ `INVALID` |
| **C4 不冲抵** | 只新增文件；不改写 `docs/CLAIMS.md` 既有行、README §9、两轮扩散 `DENIED`、上轮 `DENIED_10M` / `PARTIAL`、Gram 判负档、V8/V13 定理、224/224 门禁口径 | 静态核验 |
| **C5 边界标注** | torch 三形式、规模化真训、`MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED` | 报告必列 |

| 结论 | 条件 |
|---|---|
| **`PASS_COMPLEMENT`** | C3 ∧ C1 ∧ C2 ∧ C4 ∧ C5 |
| **`PARTIAL`** | C1/C2 未全达但非 DENIED（如某口径 CI 含 0、或成本单项未达） |
| **`DENIED`** | 10M 或建模台 `Δbpc` 配对 CI95 **下界 > 0**，或召回低于 −0.02 |
| **`INVALID`** | P1~P5 任一 False |

`PASS_COMPLEMENT` **只成立于**：冻结混合器 + 闭式 ridge readout 机制对照、
10M 同口径台与本互补实现、固定门限；**不得**升级为 LM 质量宣称、
不得外推规模化/真机/GPU、不得撤销 README §9、不得改写既有判负档。

## 4. 公平性条款

- 新臂与全部对照臂**同一台、同一批 token、同一 codec、同一 ridge 预算、
  同一 batch/tokens、同一负载、同一轮**；不挑机器负载、不改阈值、不回填基线；
- 建模台 / 10M 流式台 / 召回台 / step 中位耗时口径**不互相冲抵**；
- 冻结表属构造期参数，不计常驻状态；`codec.E` 为各臂共享嵌入表，
  不重复计入新臂冻结表（与 `linear-gate` 的 ZV/Gram 表口径差异如实登记）；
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
4. 校验相似度改用共享嵌入表内积 ⇒ 属**换族**，与 `linear-gate` 的 Gram 因子
   门不是 ε-等价；V8/V13 旧族不可达定理不撤销、并列登记、不冲抵。
5. 本环境无 torch/GPU；torch 侧构造与运行时对偶、`validate_imports.py` /
   全量 pytest / `verify_pipeline.py`、350M/1B/3B 规模化、
   `MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED`，静态自证不得代替。
6. 调试冒烟若发现数值发散，只允许**实现层稳定性修正**（不改旋钮、不改判据）
   并在报告中登记；不允许按结果换构造规则或另挑 seed。
7. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。
