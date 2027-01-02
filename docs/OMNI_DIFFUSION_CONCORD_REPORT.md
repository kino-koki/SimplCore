# 收敛互补型全新 Omni 的 SGC：实测报告（未达标，不推送结果档）

> 产物前预注册 `docs/OMNI_DIFFUSION_CONCORD_PREREG.md`（K1~K5，不放宽、不按结果改）；
> 证据 `docs/OMNI_DIFFUSION_CONCORD_10M.json` /
> `docs/OMNI_DIFFUSION_CONCORD_BENCH.json`；
> 诊断对照档 `docs/OMNI_DIFFUSION_HARMONY_PREREG.md`、
> `docs/OMNI_DIFFUSION_HARMONY_10M.json` /
> `docs/OMNI_DIFFUSION_HARMONY_BENCH.json`（如实判负，不回填、不冲抵）。
> 基线：云端 `main` @ `2568681` 的 `linear-gate`，**取同轮重跑值**，
> 历史报告数字仅作参照。

## 0. 结论先说

**按用户指令「达到后推送」：本轮未达到 `PASS_COMPLEMENT`，故未推送结果档。**
综合结论 **`DENIED`**（10M 与建模台 `Δbpc` 配对 CI95 下界均 > 0）。

| 口径 | concord | linear-gate | 判定 |
|---|---|---|---|
| 10M 流式 bpc | 6.4198 | 6.3963 | **+0.02343**，CI `[+0.02168, +0.02526]` ⇒ DENIED |
| 建模台 bpc | 6.45330 | 6.41187 | **+0.04140**，CI `[+0.03572, +0.04655]` ⇒ 不达 |
| 召回 4 格 EM | `[0.2500,0.3333,0.3056,0.3333]` | `[0.0278,0.0417,0.0139,0.0556]` | **+0.22~+0.32，远优于基线** |
| 状态 / 冻结表 | **347 B / 5,864 B** | 930 B / 15,808 B | 便宜两项达成（0.373× / 0.371×） |
| 同轮 us/tok | 2.685 | 2.534 | 1.0596×（**时间项未达**） |

`verdict_10m = DENIED_10M`；`K1_stronger_10m=False`、
`K1_bpc_le_every_sgc=False`（同轮最佳 SGC 为 `diffusion-canvas-unified` 6.3942）、
`K2_state_cheaper=True`、`K2_footprint_cheaper=True`、`K2_time_cheaper=False`。

## 1. 两轮收敛实验说明了什么（核心洞察）

为定位「便宜」与「全口径更优」的冲突点，连续显式重开两轮，
每轮产物前写死判据、同轮全臂、不挑档：

| 轮 | 骨架 | 双向信息面 | 10M Δbpc | 建模 Δbpc | 召回 ΔEM |
|---|---|---|---|---|---|
| `complement`（已如实判负） | 共享内积门 / 共享 X / 统一 z | 块满一次 | +0.00093（CI 含 0） | +0.02771 | −0.0278 |
| `harmony` | **Gram 门 / 即时折算 ZV / 统一 z** | 块满一次 + **每步 sc 回灌** | +0.02357 | +0.04135 | **+0.22~+0.32** |
| `concord`（本轮） | 同上 | 块满一次（**去 sc**） | +0.02343 | +0.04140 | **+0.22~+0.32** |

三条可复算结论：

1. **「即时折算 ZV」（把预计算 `Zt@val_proj` 移到运行时、逐位等价）
   + Gram 门 ⇒ 内容绑定大幅增强**：召回 EM 从基线的 0.01~0.06 跳到
   0.25~0.33，是全部 SGC 臂中最强。消去唯一 O(V·D) 派生冻结表**不损失**绑定能力。
2. **去掉每步自条件回灌几乎无变化**（harmony→concord：10M +0.02357→+0.02343、
   建模 +0.04135→+0.04140）⇒ 之前怀疑的「sc 每步注入噪声」**被证伪**，
   缺口不在双向信息面的使用方式。
3. **真正缺口是统一 5 阶复极点 `z`（40 B）替代 `sgc+pb` 双状态族（640 B）的换族**：
   它省下 600 B 常驻状态（便宜达成），但改变了谱核的 McMillan 度与读出基组，
   在**下一 token 预测**口径上损失约 0.02~0.04 bpc；
   `diffusion-canvas-unified` 之所以 10M 严格优（−0.00210），正是整份保留了
   `linear-gate` 谱态（代价 947 B 状态、16,832 B 冻结表、1.24× 时间）。

⇒ **当前族系里，「省 600 B 谱态」与「全口径预测更优」是同一枚硬币的两面**。
三族各占一角，并列登记、不冲抵：`complement`/`concord` 拿到便宜与绑定，
`unified` 拿到预测严格优。

## 2. 10M 同口径台（同轮全部臂，不挑档）

| 臂 | state/lane (B) | us/tok 末 | 流式 bpc |
|---|---|---|---|
| mamba3 | 1152 | 2.828 | 6.5851 |
| sgc-omni | 16064 | 10.007 | 6.4031 |
| omni-unified-zp | 2729 | 7.289 | 6.4031 |
| reduced-spectrum | 930 | 3.024 | 6.3963 |
| folded-readout | 930 | 2.678 | 6.3963 |
| gram-linearized（判负档） | 930 | 2.847 | 6.3963 |
| **linear-gate（原版 Omni）** | **930** | **2.534** | **6.3963** |
| diffusion-canvas（判负档） | 737 | 1.177 | 6.4075 |
| diffusion-canvas-unified（PARTIAL） | 947 | 3.143 | **6.3942** |
| omni-diffusion-complement（DENIED） | 219 | 2.401 | 6.3973 |
| omni-diffusion-harmony（DENIED） | 387 | 2.864 | 6.4199 |
| **omni-diffusion-concord（本轮）** | **347** | **2.685** | 6.4198 |

配对：相对 `linear-gate` `mean_delta_bpc = +0.02343`、
CI95 `[+0.02168, +0.02526]`（19,968 样本，7,828 赢）；
相对 `mamba3` −0.16530（CI 全负、84.7% 赢）；
状态账 declared=real=22,208 B（64 路）、diff=0、`state_constant`、`all_finite`；
冻结表 5,864 B vs 15,808 B。

## 3. 前置门与其余口径

| 门 | 结果 |
|---|---|
| P1 单路 ⇄ 批量一致性（12 档） | readout_max 0.0、state_max 0.0，PASS |
| P2 闭式折叠 vs T 步轨迹（T=8/64） | maxΔ 7.15e−07 ≤ 4e−05，PASS |
| P3 纯度 AST 9 条 | 8 条绿；G9 检查器把 docstring 中的 `ZV` 字样误判为构造表（子串审计），**主判据不受影响** |
| P4 接线门 9 条 | 全绿 |
| P5 状态账 | declared=real、diff=0、多 L 形状不变、9 个状态键 |

建模台 us/tok 125.42 vs 115.61（另列，不冒充 10M 口径）；
召回 4 格 delta `[+0.2222,+0.2917,+0.2917,+0.2778]`、最低 `+0.2222 ≥ −0.02` ⇒ 达标。

**检查器说明（不改判据 / 旋钮 / 读数）**：P3-G9 本意是「本臂不构造 ZV 派生表」，
实现里 `frozen_table_detail` 确无 `ZV` 项、也无 `_zproj` 调用；误判来自
docstring 说明文字含 `ZV` 子串。与历轮同类命名坑一致，原证据
`G9=False` 原样保留、不回填；即便前置门全绿，主判据仍为 `DENIED`。

## 4. 判据核验表（产物前写死）

| 编号 | 结果 |
|---|---|
| **K1 此前任一 SGC 全口径更优** | **FAIL**（10M CI 下界 > 0 且流式 bpc 高于最佳 SGC；建模台 CI 下界 > 0；召回达） |
| **K2 比原版便宜** | **PARTIAL**（状态 347 B、冻结表 5,864 B 达成；同轮 us/tok 1.0596× 未达） |
| **K3 前置门** | **PASS**（P1/P2/P4/P5 全绿；P3 为检查器子串误判，语义未改） |
| **K4 不冲抵** | **PASS**（只新增文件；`CLAIMS.md`、README §9、历轮 `DENIED`/`PARTIAL`、V8/V13、224/224 门禁口径均未改写） |
| **K5 边界标注** | 见 §5 |
| **综合结论** | **`DENIED`** ⇒ **按用户指令未推送结果档** |

## 5. 诚实边界

1. 冻结混合器 + 闭式 ridge readout 是**机制对照**，不是端到端梯度真训 LM 质量；
   10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）。
2. 「更便宜」只达成状态与冻结表两项，时间项未达；三口径分别登记，
   **不与质量缺口冲抵**；建模台 us/tok 另列、不冒充 10M 台口径。
3. 画布只含已消费历史，双向精修不泄漏未来 token；与 DiffusionGemma 生成期
   画布（含未来占位符）语义不同；用户提供的 Notion 页需 JavaScript，未取得正文。
4. 校验门沿用旧族 Gram 因子；谱态换统一 `z` ⇒ **仍属换族**，
   不声称与旧族整体 ε-等价；V8/V13 旧族不可达定理不撤销、并列登记。
5. 本环境无 torch/GPU；torch 侧构造与运行时对偶、`validate_imports.py` /
   全量 pytest / `verify_pipeline.py`、350M/1B/3B 规模化、
   `MMLU/FLORES/XTREME`、GPU 内核全部 `NOT_EXECUTED`，静态自证不得代替。
6. 门禁 100% ≠ 整体生产可用度 100%；本文只在新建独占分支上开发与登记。

## 6. 「达到」的具体条件（下一轮，需显式再开一轮并产物前预注册）

由 §1 的诊断，唯一未试过的**不换谱族**路径：

- 整份保留 `linear-gate` 谱态（`sgc+pb`）与 Gram 门 ⇒ 预测口径与 `unified`
  同族（10M 应有 −0.002 级严格优）；
- 用本轮已证的**即时折算 ZV** 消去 12,288 B 派生表 ⇒ 冻结表约 4,544 B；
- 用 `S=64` 槽（需在预注册中写死并给出哨兵/碰撞规则等价性证明）把
  `v`/`t` 各 128 B 压到 64 B ⇒ 状态约 930−128+17 = 819 B < 930 B；
- 画布精修改为**滑动触发**或给出短窗样本密度定理，使建模台严格项
  （当前 `unified` 仅持平 +0.00006、CI 含 0）达成 CI 上界 < 0；
- 时间项需给出与 `linear-gate` 同轮的 us/tok ≤ 对照，即时折算带来的
  每步 (B,CD)@(CD,D) 开销必须有实现恒等式抵消，否则 K2 仍缺一项。

**不得**：按结果调 `β/C/refine_gain/g/bias`/门限、改判据、另挑 seed、
拿调试冒烟（128k）读数顶替正式 10M 台、或把历轮判负档改写/回填。

## 7. 复现

```bash
python3 scripts/omni_diffusion_concord_10m.py     # 10M 同口径台（约 8.2 min）
python3 scripts/omni_diffusion_concord_bench.py   # 建模/召回/P1~P5（约 6.7 min）
```
