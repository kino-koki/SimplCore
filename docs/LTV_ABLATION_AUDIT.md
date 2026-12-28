# §30 反事实干预：把 Mamba 的 LTV 消融成 LTI，+0.02 差距归因受控证实

> 证据：`docs/LTV_ABLATION_EVIDENCE.json`、`docs/LTV_ABLATION_CHECK.json`（8/8 PASS）；
> 复现 `scripts/ltv_ablation_probe.py --phase main`、`--phase determinism --tag A/B`、
> `scripts/ltv_ablation_check.py`。
> 判据口径沿用仓库纪律：产物前固定、全档如实登记、不挑档、不冲抵既有台。

---

## 0. 结论

此前 `docs/AXIS_CONVERGENCE_FINAL.md` 与 `docs/STRICT_EQUAL_AUDIT.md` 把
剩余 **+0.02 bpc** 定性为「稳定真实的机制差距，指向 Mamba 的 LTV 输入依赖
状态转移」。但「指向」靠的是轴 N 逼近论、条件②与轴 W 的可学性诊断、以及
排除法——**从未对对手本身做过反事实干预**，SGC 侧的合法轴也已穷尽。

本台不动 SGC 任何旋钮，改为**单点消融 Mamba**：
`production_train_bench._mix_mamba_parallel` 里唯一的 LTV 来源是
`alpha = (xp @ W1).sigmoid()`（随 token 变的输入依赖极点）。把它换成与
输入/时间都无关的常数极点，Mamba 就退化成对角 LTI SSM，与 SGC 的 LTI
极点字典同族。其余（Hillis-Steele 并行 scan、参数集、读出、残差、优化器、
语料、seed、步数、评估窗）**逐位不变** ⇒ 干预是单点、可审计的。

判定 **`LTV_ABLATION_ATTRIBUTION_CONFIRMED`**，五判据全过：

| 判据 | 结果 |
|---|---|
| AA1 归因收窄 | 过：基台 `+0.0236` CI [+0.0036,+0.0435]，LTI 化后 `−0.0732` CI [−0.0905,−0.0560] |
| AA2 LTV 有用 | 过：两档消融 −mamba 的 CI 下界 +0.0784 / +0.0766 |
| AA3 参数/成本 | 过：参数账 36,768 逐位一致，每步 0.03388 / 0.03265 ≤ mamba 0.046568 ×1.05 |
| AA4 确定性 | 过：两独立进程 `dmax=0.0` |
| AA5 全过 | 过 |

**这不是「超越 Mamba」宣称**：原生 Mamba 的 +0.02 优势读数不变，主判据
`DENIED` 不变。它把「差距来自 LTV」从推断升级为**受控干预证据**。

---

## 1. 口径（产物前固定，承接轴 Z）

`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`；
`mamba_parallel_scan=True`；`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；
seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`；严格串行。
步数用轴 Z 入库证据写死：`sgc_damp2_M1_a20=1172`、mamba 系 `=809`，
**不做进程内成本校准**。

四臂：

| 臂 | α（状态转移极点） | 类别 |
|---|---|---|
| `sgc_damp2_M1_a20` | 输入依赖极点族（SGC 机制臂） | 含 LTV 机制成分 |
| `mamba` | `σ(xp@W1)`，随 token 变 | **LTV（原生）** |
| `mamba_lti_ch` | `σ(mean_rows W1)`，逐通道常数 | **LTI（消融）** |
| `mamba_lti_c05` | `≡ 0.5`，标量常数 | **LTI（强消融）** |

`mamba_lti_ch` 保留每通道不同衰减率，W1 无梯度路径故训练中恒定；
`mamba_lti_c05` 连这点自由度也去掉。两档之差用来区分「输入依赖」与
「逐通道常数极点」两种自由度。

---

## 2. 全档读数（3 seeds × 4 臂 = 12 组，全列）

| 臂 | bpc (seed 3/4/5) | wall (seed 3) | 每步 | 参数 |
|---|---|---|---|---|
| `sgc_damp2_M1_a20` (1172) | 2.5401 / 2.5095 / 2.5445 | 75.2s | 0.064205 | 36,896 |
| `mamba` (809) | 2.5164 / 2.5327 / 2.4743 | 37.7s | 0.046568 | 36,768 |
| `mamba_lti_ch` (809) | 2.6323 / 2.5993 / 2.5821 | 27.4s | 0.033880 | 36,768 |
| `mamba_lti_c05` (809) | 2.6292 / 2.5980 / 2.5823 | 26.4s | 0.032646 | 36,768 |

**基台复现是逐位的**：`sgc` 与 `mamba` 的 6 个 bpc 与
`docs/STRICT_EQUAL_EVIDENCE.json` 轴 Z R1 完全一致；配对差
`0.023587850671312357`、CI `[0.003642653062618821, 0.04354468424745282]`、
wins 36/108 也逐位一致 ⇒ 本台不是新随机台，是可对接入库证据的受控延伸。

### 配对（负 = 前者胜）

| 配对 | diff | CI95 | wins |
|---|---|---|---|
| `sgc − mamba`（基台） | **+0.0236** | [+0.0036,+0.0435] | 36/108 |
| **`sgc − mamba_lti_ch`** | **−0.0732** | **[−0.0905,−0.0560]** | **89/108** |
| **`sgc − mamba_lti_c05`** | **−0.0718** | **[−0.0888,−0.0546]** | **87/108** |
| `mamba_lti_ch − mamba` | +0.0968 | [+0.0784,+0.1152] | 17/108 |
| `mamba_lti_c05 − mamba` | +0.0954 | [+0.0766,+0.1143] | 17/108 |
| `mamba_lti_c05 − mamba_lti_ch` | −0.0014 | [−0.0034,+0.0004] | 56/108 |

---

## 3. 三条归因结论

**① 差距塌缩并可反超。** 拿掉输入依赖极点后，SGC 从落后 +0.0236 变成
领先 0.0732 bpc（CI 上界 −0.0560 < 0、89/108 赢），收窄 **0.0968 bpc**。
Mamba 的优势不是"选择性 SSM 这个壳"或并行 scan 带来的，而是 α_t 随输入
变化这一件事。

**② LTV 消融确实让对手变差。** 两档 `−mamba` 都是 +0.096 左右且 CI 下界
远大于 0；如果 SGC 与 Mamba 的差距只是标定/算力/seed 噪声，消融不该把
对手推低近 0.1 bpc。这与轴 W 的「训练上学到输入依赖极点」、
条件②的 `LEARNABLE_EQUAL_KERNELS` 相互印证。

**③ 起作用的是「输入依赖」而非「逐通道不同衰减率」。**
`mamba_lti_c05 − mamba_lti_ch = −0.0014`、CI 跨 0、56/108 ⇒ 两档统计不可分。
逐通道常数极点（S4/D 式对角 LTI）给不了多少，真正的自由度是
**α_t 随 token 变化**。这也解释了为什么 SGC 侧把 ρ/θ 做成可训练常数、
扩极点字典、加相位、改网格，都搬不动这 +0.02：那些都在 LTI 系数空间里，
而对手多出来的是时变转移算子。

---

## 4. 与既有台的关系（并列登记，不冲抵）

- 轴 N 的 LTI/LTV 逼近论给出**下界**，本台给出**受控干预的上手证据**；
- 轴 W 在 SGC 侧证明「可学输入依赖极点」有用，本台在 Mamba 侧证明
  「拿掉输入依赖极点」会让优势消失——两侧对同一机制互为镜像；
- 轴 T~Z 的 `DENIED` 主判据、§28/§29 的 `ALL_PROBLEMS_SOLVED_AT_EQUAL_COST`
  与 `REPLAY_CONSISTENT` 各自成立，**不因本台结论改写**；
- 云端并行线 `docs/SEMANTIC_ASSOC_AUDIT.md` 报的「第三种机制缺口
  （任意内容映射）」是不同轴，口径不同，不互相冲抵。

**这对"差多少"的回答没有改变**：对原生 Mamba 仍是 +0.02 bpc；本台只是
把「为什么差这 0.02」钉死了。要抹掉它，按
`AXIS_CONVERGENCE_FINAL.md` §4 仍只剩两条路——**允许部分 LTV 化并先重写
纯度契约与"还是不是 SGC"的界限**，或**上 200M/10h 真机规模看容量能否补偿**。

---

## 5. 首轮自证失败与如实登记

- 首次 `ltv_ablation_check.py` **Q8 FAIL**：证据 `boundaries` 写的是
  "不互相冲抵"，不含仓库自证要求的字面 "不冲抵"；另缺 "不作质量宣称"
  条目。这是**自证术语契约缺陷，不是实验判负**：AA1..AA4 与全部读数
  从一开始就是 True/不变。统一术语、补边界条目后 **8/8 PASS**；判据、
  阈值、读数、训练缓存全部未改。
- 本机 wall / per_step 受 §24 已量化的共模负载影响：`sgc` 1172 步
  75.2s vs 轴 Z 入库 41.6s。步数配比沿用轴 Z 入库证据、产物前写死，
  不做进程内校准（与轴 Y/Z 同纪律）；配对 bpc 逐位一致，故不干扰归因。
  每步比只在同一批次内的 LTI 臂与 mamba 之间比较（AA3）。

---

## 6. 交付与回归

新增 `scripts/ltv_ablation_probe.py`、`scripts/ltv_ablation_check.py`、
`docs/LTV_ABLATION_EVIDENCE.json`、`docs/LTV_ABLATION_CHECK.json`、
本文件；同步 `CHANGELOG.md` / `MANIFEST.sha256`。
回归：守护测试 50/50、`verify_sgc_expansion` 47/47、
`validate_imports` 8/8、`verify_pipeline --quick` 5 PASS + 2 SKIP、
`ltv_ablation_check` 8/8、全清单 345 条 SHA-256 零失配。

---

## 7. 边界

- tiny 形状 `d=64 / 2 层 / V=62 / corpus.txt / 纯 numpy 2 线程 CPU`；
  **不进 ICML 200M 主表**，不外推到规模化 LM。
- 归因实验**不等于缩小原生 Mamba 差距**，也不改变 `DENIED` 主判据；
  **不作质量宣称**。
- 各台并列登记、**不冲抵**、不互相冲抵；失败配置全登记不删、
  不挑档、不按结果改判据。
- **README §9 不撤销**；门禁 100% ≠ 整体生产可用度 100%。
