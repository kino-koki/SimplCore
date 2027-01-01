# 扩散-SGC 第二轮报告（接线修复后重检）

> 预注册：`docs/SGC_DIFFUSION_V2_PREREG.md`（产物前写死，产出后不改）。
> 接线验收：`runs/diffusion/SGC_DIFFUSION_V2_WIRING.json`。
> 证据：`runs/diffusion/SGC_DIFFUSION_V2_ASSOC.json`、
> `runs/diffusion/SGC_DIFFUSION_V2_BUDGET.json`。
> 复现：`python3 scripts/diffusion_v2_wiring_check.py`、
> `python3 scripts/diffusion_assoc_train_v2.py --part all`。
> 本地迭代分支 `exp/diffusion-sgc`，**未推送云端**，署名 `kino-koki`。

## 0. 结论

**接线验收 G1~G6 全过（WIRING_PASS）**，所以本轮**不是** `INVALID`：
D3 `carry` 与 D4 五项确实接进了真训主判据、掩码位无身份泄漏、
定容表 `HT` 梯度非零、训练/评估共用同一入口。

**判定 `DENIED`**：两轮 `narrow` 为 **−0.6464 / −0.5537**（均为负），
且 `sgc_diff_v2 − mamba` 配对 CI95 **下界 > 0**（+1.6813 / +1.7069），
两轮各 **0/108 赢窗**。按预注册 §3，命中 DENIED。

**与第一轮的关键差别**：第一轮 `DENIED` 因接线断层不能外推；
本轮接线门全过，因此这是**对「过程级内容寻址」动机的一次有效 tiny
端到端梯度真训检验**，结论是「未被支持」——但仍不等同于架构范式的
最终证伪（严格等成本台 C、规模化、`MMLU/FLORES/XTREME` 全部
`NOT_EXECUTED`）。

**反直觉但如实登记**：把 D3/D4 接上之后，缺口**比没接时更大**
（narrow 从第一轮 −0.4026 / −0.2903 变为 −0.6464 / −0.5537）。

## 1. 接线验收（先于判定）

`scripts/diffusion_v2_wiring_check.py` 纯 AST 静态复算：

| 门 | 内容 | 结果 |
|---|---|---|
| G1 | `denoise_eval_v2` 中 `carry` 出现 ≥2 次，调用 `free_response` / `iir_increment` / `iir_state` | True |
| G2 | D4 五项 `check_gain` / `collision_theta` / `POLE_BANK` / `short_depthwise` / `HT` | True |
| G3 | `MASK_SLOT` + 掩码位 one-hot 无槽命中 + 无 token-0 回退写法 + `E.mean` 哨兵 | True |
| G4 | `HT` 由 `make_params_v2` 登记为可学习参数 + 运行时梯度抽验 | True |
| G5 | 训练/评估共用 `forward_diffusion_v2` 与同一 `[M]` 哨兵语义 | True |
| G6 | ρ/θ/`POLE_BANK` 构造期常数、λ 只走逐通道乘性增益 | True |

运行时抽验（单步冒烟）：`HT` 梯度绝对值之和 > 0，
**`HT[MASK_SLOT]` 梯度恒为 0**（掩码位读出恒零，不携带 cue 身份）；
`denoise_eval_v2` 输出 finite。

## 2. 口径一｜等步数主判据（两轮独立 seeds）

`V=62, K=18, GROUP=12, DELAY=6, ASSOC=rng(20261229).permutation(18)`，
`S1.N_EVAL=36` 评估窗、每轮 108 配对窗、配对 bootstrap CI95，
只在 `TRIG+1` 取 logits；`T=8`, `carry=0.9`。
`sgc=564`、`mamba=405` 步读数只读第一轮 cache（同实现/配置/seeds/
评估窗），不重算、不回填、不挑档。

| 轮 | `sgc−mamba` | `sgc_diff_v2−mamba` | `narrow` | CI95 | wins |
|---|---|---|---|---|---|
| R1（3/4/5） | **+1.1736** | **+1.9322** | **−0.6464** | [+1.6813,+2.1987] | **0/108** |
| R2（6/7/8） | **+1.2829** | **+1.9932** | **−0.5537** | [+1.7069,+2.2771] | **0/108** |

`sgc_diff_v2 − sgc` 配对差（必报，不挑档）：
R1 **+0.7586** CI [+0.6748,+0.8459] wins 0/108；
R2 **+0.7104** CI [+0.6239,+0.7973] wins 4/108。
即 D4 五项接进来后，扩散臂**稳定地比 sgc 本身还差 ~0.7 bpc**。

逐 seed bpc 全档（均匀基线 `log2(62)=5.954`）：

| arm | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|
| `sgc_diff_v2` (564) | 4.9459 | 4.4746 | 5.3136 | 4.4037 | 4.9492 | 5.2679 |
| `sgc` (564) | 4.1617 | 4.1380 | 4.1586 | 4.1583 | 4.1611 | 4.1703 |
| `mamba` (405) | 1.2200 | 3.7323 | 3.9851 | 3.9319 | 0.9421 | 3.7670 |

`gap_sgc` 两轮精确复现 v2 历史缺口 `+1.1736 / +1.2829`、
wins 6/108，说明台子仍有分辨力、不是复现漂移。

## 3. 口径二｜算力放大 4×（并列登记，不参与主判据）

`sgc_diff_v2=2256`、`sgc=2256`，仅第一轮 seeds；
`mamba` 在此口径 `NOT_EXECUTED`（预算），如实登记。

| arm | seed 3 | seed 4 | seed 5 |
|---|---|---|---|
| `sgc_diff_v2` (2256) | 4.3390 | 4.2525 | **7.0516** |
| `sgc` (2256) | 4.0697 | **0.0052** | 4.0653 |

`sgc_diff_v2 − sgc` 配对差 **+2.5010** CI95 [+2.1650,+2.8246]、
wins 3/108。放大 4× 预算后扩散臂**仍显著更差**，且 seed 5 崩到
7.0516（超过均匀基线）；`sgc` 的 seed 4 则到 0.0052。
⇒ **「预算不足」不作为本轮判负的主因**（对照第一轮诊断：
未接线的实现 2256 步塌到 5.9343，接线后 2/3 seeds 稳定在 4.25~4.34，
说明接线修复改善了训练稳定性，但**没有改善内容寻址能力**）。

## 4. 判定

| 门槛 | 结果 |
|---|---|
| G1~G6 接线验收 | **WIRING_PASS** ⇒ 非 `INVALID` |
| 两轮 `narrow ≥ 0.50` | False（−0.6464 / −0.5537） |
| 两轮 CI95 上界 < 0 | False（+2.1987 / +2.2771） |
| 任一轮 CI95 下界 > 0 | **True**（+1.6813 / +1.7069） |
| **结论** | **`DENIED`** |

`PARTIAL` 不适用（两轮 narrow 均为负）。
`sgc_diff_v2 − mamba` 两轮都是 0/108 赢窗，没有挑档空间。

## 5. 诚实边界与读法

1. **本轮比第一轮强、但仍有限**：接线门全过 ⇒ 可以读作
   「过程级内容寻址动机在 **tiny 端到端梯度真训 + 等步数口径**下未被支持」；
   **不得**读作「扩散-SGC 架构范式最终被证伪」或任何质量宣称。
2. **等步数 ≠ 等成本**：扩散臂单步算子（双边 Toeplitz + 哈希 +
   极点基组）FLOPs 高于 sgc 的 cumsum；严格逐位等成本台 C
   （轴 Z `wall_ratio≈1.0020`）、`LLaDA`/`Dream` 类 dLLM 范式对照
   仍 `NOT_EXECUTED`（需 torch/GPU）。
3. **训练/评估目标仍不完全同构**：训练为 λ~U(0,1) 单步吸收态掩码
   CE@[M]（每 step 约 538 个监督位），评估为「只挖空 target +
   T=8 步精修」（AR 臂每 step 仅 80 个 TRIG 监督位）。本轮修好了
   哨兵语义与入口统一，但**信号密度与归一化口径仍未对齐**，
   如实登记；这是设计 §3 自身的代价，未在本轮消除。
4. `carry=0.9` 仍是**未验证新假设**，其衰减偏差在第一轮
   `docs/SGC_DIFFUSION_DUALITY.json` 已登记（4.56~23.68），
   不参与 PASS 判定、不写进宣称表。
5. 本环境无 torch/无 GPU；torch 侧构造与运行时对偶、
   `validate_imports.py` / 全量 pytest / `verify_pipeline.py`、
   规模化与 `MMLU/FLORES/XTREME` 全部 `NOT_EXECUTED`。
6. **不冲抵、不改写**：第一轮 `DENIED`、两轮读数、纯度 9/9、
   三形式对偶 DUAL_PASS、`docs/SGC_DIFFUSION_SEARCH.md` 失败全档、
   v2 历史缺口 `+1.1736/+1.2829`，一概各自成立、并列保留。
   `docs/ALL_GATES_UNIFIED.md`、README §9 不撤销。
7. 失败配置（含口径二 seed 5 崩塌）全档登记，不删不藏、
   不按结果改判据、不挑好看的档。

## 6. 复现

```bash
python3 scripts/diffusion_v2_wiring_check.py             # G1~G6 接线验收
python3 scripts/diffusion_assoc_train_v2.py --part all   # 口径一 + 口径二
```
