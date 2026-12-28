# 轴 W：固定步数确定性复现台——「可稳定复现」与「训练上学到」成立，超越 Mamba 仍 DENIED

> `WALLCLOCK_LM_AUDIT.md` 说「稳定复现有硬约束」，但那**只在
> wall-clock 口径下成立**（共享 CPU 负载让同预算步数漂移 75%）。
> 本台换到固定步数口径，且**不做进程内成本校准**（+0.0259 不可复现
> 的根因），配比产物前写死。证据：`docs/FIXEDSTEP_EVIDENCE.json`、
> `docs/FIXEDSTEP_CHECK.json`（8/8）；复现
> `scripts/fixedstep_repro.py`、`fixedstep_check.py`。

---

## 0. 结论

三条件中 **「可稳定复现」与「训练上学到」首次实证成立**；
**「LM 真的超越 Mamba」仍未达成**：稳定口径下
`sgc_damp2_M1_a20 − mamba` **+0.0485** CI95 [+0.0281,+0.0687]
**28/108** ⇒ `W2=False`、`verdict=DENIED`。

| 门 | 结果 | 含义 |
|---|---|---|
| W1 可稳定复现 | **True** | 两独立并行进程 `dmax=0.0`，逐位一致 |
| W2 质量主判据 | False | CI 下界 +0.0281 > 0 ⇒ **稳定地未超越** |
| W3 便宜 | **True** | 0.738× mamba 每步；参数增量 128（0.348%） |
| W4 训练上学到 | **True** | 可学版 − frozen = −0.0261，70/108 |

## 1. 口径（产物前固定）

端到端梯度训练：`corpus.txt` 真实 token LM、`cross_entropy` + Adam，
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`；
评测 `eval_windows(36,128,12345)` ⇒ 36 窗 bpc128，
seeds 3/4/5 ⇒ 108 配对窗、`B.bootstrap_ci`、严格串行。

**固定步数配比**：`mamba=809`、`sgc_M2=773`（来自入库
`docs/BASES_DOWN_PERSTEP.json` 的同算力标定），机制臂 **1000 步**
（1.236× mamba，依据历史多次实测其每步更便宜）。
该倍率**产物前写死**，本台不重新校准 ⇒ 既避开进程内成本校准波动，
也不依赖 wall-clock 的负载。

五臂：`sgc_damp2_M1_a20` / `sgc_damp2_M2_a5` /
`sgc_damp2_frozen` / `sgc_M2` / `mamba`。

## 2. W1：可稳定复现成立

同一 `(sgc_damp2_M2_a5, seed=3, 1000 步)` 在**两个独立进程并行**
各跑一次（故意制造共享 CPU 负载）：

```
DETERMINISM_A bpc=2.5665540521132399 gate_delta=0.5832443285185709
DETERMINISM_B bpc=2.5665540521132399 gate_delta=0.5832443285185709
```

bpc、36 个 `per_window`、`w_gate_delta_norm` **全部逐位一致**
（`dmax=0.0`）⇒ 固定步数口径下负载波动只影响 wall-clock，
不影响训练结果。这把上一轮的"稳定复现硬约束"精确化为
**口径依赖结论**，而不是能力上限。

## 3. 主台全档（3 seeds 全列）

| 臂 | 步数 | bpc (3/4/5) | 每步 |
|---|---|---|---|
| `sgc_damp2_M1_a20` | 1000 | 2.5697 / 2.5529 / 2.5465 | 0.03731s |
| `sgc_damp2_M2_a5` | 1000 | 2.5666 / 2.5515 / 2.5586 | 0.04297s |
| `sgc_damp2_frozen` | 1000 | 2.5923 / 2.6005 / 2.5621 | 0.03356s |
| `sgc_M2` | 773 | 2.6071 / 2.6099 / 2.5856 | 0.05799s |
| `mamba` | 809 | 2.5164 / 2.5327 / 2.4743 | 0.05053s |

| 配对 | diff | CI95 | wins |
|---|---|---|---|
| `sgc_damp2_M1_a20 − mamba` | **+0.0485** | [+0.0281,+0.0687] | 28/108 |
| `sgc_damp2_M2_a5 − mamba` | +0.0511 | [+0.0312,+0.0702] | 25/108 |
| `sgc_M2 − mamba` | +0.0931 | [+0.0738,+0.1127] | 23/108 |
| `sgc_damp2_frozen − mamba` | +0.0772 | [+0.0579,+0.0965] | 19/108 |
| `sgc_damp2_M2_a5 − frozen` | **−0.0261** | [−0.0410,−0.0108] | **70/108** |

`sgc_M2 − mamba` 复现 **+0.0931** 与 `BEST_CALIB_AUDIT` 逐位一致
⇒ 本台标定口径可信。**+0.0485 是目前最可信的差距读数**：
CI 下界 +0.0281 > 0，不是噪声、不是校准波动，而是**稳定地落后**。
与 +0.0931 口径不同（机制臂 1000 步 vs `sgc_M2` 773 步配比）
⇒ 并列登记、不冲抵、**不宣称显著收窄**。

## 4. W4：训练上学到的对照证据

`sgc_damp2_frozen` 与可学版逐行一致，只把输入依赖项
`z = xp @ w_gate` 乘 0 ⇒ `a_m` 退化为与输入无关的常数极点族；
`w_gate` 梯度恒零、参数账逐位一致（128 参数 / 0.348%）。

- 可学版 `M2_a5` 比 frozen **优 0.0261 bpc**，CI95 全负、70/108；
- `w_gate` 训练前后变化范数 **0.5832**（初值小随机）；
- frozen 的 gate 梯度实测 0.0。

⇒ 收益来自**端到端梯度训练学到的输入依赖极点**，
不是架构先验或额外参数。这是条件②"可学性"在**真实 LM 语料**上
第一次有了对照证据（此前只在结构化合成任务上）。

## 5. 交付与状态

新增 `docs/FIXEDSTEP_REPRO_AUDIT.md`、`docs/FIXEDSTEP_EVIDENCE.json`、
`docs/FIXEDSTEP_CHECK.json`、`scripts/fixedstep_repro.py`、
`scripts/fixedstep_check.py`；`fixedstep_check` 8 门接入 CI core
（69 → **70** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（70/3/4）、`fixedstep_check` 8/8、
`wallclock_check` 8/8、`damp2_lm_check` 8/8、`vardelay_check` 8/8、
`complex_gradcheck` 8/8、四项 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 5b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `dcc7ad35` 变为 `a17ef1c2`（SGC Validation，
`noise-axis robustness, three independent factors, fairness recheck`，
6 文件全在 `research/sgc_validation/`），与本轮 17 文件零重叠；
改用新 tree 作 base，未覆盖、未 force。对方为 frozen mixer + ridge
读出的机制对照，与本轮 **LM 端到端梯度真训**口径不同 ⇒
不冲抵、不作质量宣称。详见 `FIXEDSTEP_EVIDENCE.json` 的
`push_base_drift`。

## 6. 边界

- **不作质量宣称**：tiny 形状 d=64 / 2 层 / V=62 / `corpus.txt` /
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表、不与既有各台冲抵。
- 轴 U / V / W 各台**并列登记、不互相冲抵**；失败配置全登记不删、
  不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
- 未达成：LM 真的超越 Mamba；20M 参数量级端到端 CPU 训练
  （3vCPU / 4.4GB / 无 torch 不可达）。
- 剩余只在设备侧：200M/10h 真机 `--execute`、
  需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用。
