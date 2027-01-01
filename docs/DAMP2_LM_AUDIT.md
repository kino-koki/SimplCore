# 轴 T：条件②机制搬上 LM 语料，正式复核 DENIED（收窄不可复现）

> 条件②（`VARDELAY_LEARNABILITY_AUDIT.md`）证明 `damp2`（M=2 实数
> 输入依赖极点族 + log 域 cumsum）在端到端梯度训练下可学、且等核数
> 0.621× 更便宜。LM 语料上从未评估过这种「无 Toeplitz、无复数、
> 实数极点族 + cumsum」的最便宜形态 ⇒ 本轮补上。
> 证据：`docs/DAMP2_LM_EVIDENCE.json`、`docs/DAMP2_LM_CHECK.json`（8/8）；
> 复现 `scripts/damp2_lm_probe.py`、`damp2_lm_equal_compute.py`、
> `damp2_lm_formal.py`、`damp2_lm_check.py`。

---

## 0. 结论（不挑好看的档）

**正式 3 seeds 复核：`sgc_damp2 − mamba` +0.0776
CI95 [+0.0562,+0.0990] 22/108 ⇒ `DENIED`。**

- `F1=False`（主判据）、**`F2=False`**（显著收窄判据：CI 上界
  +0.0990 未低于既有最优台的 CI 下界 +0.0738）⇒ 相对 +0.0931
  只收窄 **16.6%**，**不能宣称显著收窄**。
- `F3=True`：反超 Transformer **−0.5416** [−0.5761,−0.5066] **108/108**。
- `F4=True`：正式台每步 **0.867×** mamba；参数增量 128（0.348%）如实登记。
- 轴 T 探路 `T1=False` 判负**保留**，不倒改判据。

## 1. 机制与性质账

放弃：ρ 常数 / 严格 LTI / 无输入依赖状态转移。
保留的 SGC 本质：极点谱核族、O(1) 流式状态（M 个一阶状态）、
无 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache、
log 域 cumsum 并行训练 + IIR 流式推理；
`arch_v4` 的 `_v4_pre` / `_ctx_write_inject` / `_v4_post`、
局部卷积与 `gate_skip` 沿用，只替换混合算子本体。
参数账：新增 (d,1) 门投影 ×2 层 = 128（占 36768 的 **0.348%**），
`amp` / `M` / `delta` 是 cfg 旋钮非参数；B2 对称化复核过该类标量
不构成实质偏袒。

## 2. 三代（全列，不挑档）

### 探路（T1/T2）
5 档 (amp × M) + 3 基线，200 步同步数 seed=3：
最佳 **3.1770**（amp=20, M=2）vs `sgc_M2` 3.1541 ⇒
**改善 −0.0230（更差）**，`T1=False`；
成本 **0.704×** mamba，`T2=True`。
按预注册**不上正式仲裁**。⇒ 机制本身在 LM 同步数下更差，
收益只能来自「更便宜 → 更多步」。

### 同算力诊断台（E1~E5，新预注册）
诊断出 `sgc_damp2−mamba` **+0.0259** [+0.0062,+0.0449] 33/108，
`sgc_damp2−sgc_M2` −0.0672 [−0.0830,−0.0510] 91/108，
且同台 `sgc_M2−mamba` 复现 **+0.0931** [+0.0738,+0.1127]
与 `BEST_CALIB_FORMAL` 正式台**逐位一致** ⇒ 口径一致、非混口径。
但 E5 明确它是**诊断台**，不能倒升格为正式仲裁。

### 正式复核（F1~F6，新预注册）
按「单 seed 探路 → 独立正式复核」纪律（同 `best_calib_formal.py`
对轴 K 最优标定的处理）新开台，seeds 3/4/5、两表全列、
108 配对窗、`B.bootstrap_ci`、严格串行，步数用本进程内
mamba/damp2 成本比值锚定既有 `BASES_DOWN_PERSTEP.json` 的
mamba=809 步（BUDGET=26.76s）。

| 配对 | equal_budget | equal_steps |
|---|---|---|
| `sgc_damp2−mamba` | **+0.0776** [+0.0562,+0.0990] 22/108 | +0.1712 2/108 |
| `sgc_damp2−transformer` | **−0.5416** [−0.5761,−0.5066] **108/108** | −0.5153 108/108 |
| `sgc_damp2−sgc_M2` | −0.0155 [−0.0312,+0.0006] 67/108 | +0.0393 31/108 |
| `sgc_M2−mamba` | +0.0931 [+0.0738,+0.1127] 23/108 | +0.1319 7/108 |

## 3. 关键诚实发现：+0.0259 对成本校准波动敏感

| | 诊断台 | 正式台 |
|---|---|---|
| cal mamba / damp2 | 0.05822 / 0.04243 | 0.05311 / 0.04507 |
| damp2 步数 | **1110** | **953** |
| `−mamba` 差距 | +0.0259 | **+0.0776** |

两次**进程内成本比值校准**不同 ⇒ 步数配比差 157 步 ⇒
诊断台那次亮眼收窄**正式复核未复现**。两代读数**并列登记、
不挑好看的档、不互相冲抵、不倒改判据**；诊断台 E5 明确不得升格。

根因：LM 语料最优时间尺度近乎固定，条件②那种可变时间尺度结构
在 LM 上不提供表达力红利；成本校准的步数红利又不稳定。
`MECHANISM_CEILING_AUDIT` 的「机制对了，台子不奖励它」在 LM 上
依然成立。

## 4. 交付与状态

新增 `docs/DAMP2_LM_AUDIT.md`、`docs/DAMP2_LM_EVIDENCE.json`、
`docs/DAMP2_LM_CHECK.json`、三个探路/诊断/复核脚本与
`scripts/damp2_lm_check.py`；`damp2_lm_check` 8 门接入 CI core
（67 → **68** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（68/3/4）、`damp2_lm_check` 8/8、
`vardelay_check` 8/8、`complex_gradcheck` 8/8、
`claims_index_check` 8/8、`fastpath_wiring_check` 8/8、
`ci_entrypoint_check` 8/8、`fresh_checkout_check` 8/8、
`--check` 21/21、`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 4b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `e9380399` 变为 `44bc380d`（SGC Validation，
`stream-view reproduction at 128k+, calibration-law transfer, coeff fix`，
8 文件全在 `research/sgc_validation/`），与本轮 17 文件零重叠；
改用新 tree 作 base，未覆盖、未 force。对方为 frozen mixer + ridge
读出的 128k+ 流式复现与定标律迁移，与本轮 **LM 端到端梯度正式复核**
口径不同 ⇒ 不冲抵、不作质量宣称。详见
`DAMP2_LM_EVIDENCE.json` 的 `push_base_drift`。

## 5. 边界

- **不作质量宣称**：tiny 规模 / `corpus.txt` / 纯 numpy 2 线程 CPU；
  不进 ICML 200M 主表、不与既有各台冲抵；三代读数并列不互相冲抵。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计；
  失败配置全登记不删、不挑档、不按结果改判据。
- 轴 T 的 `T1` 判负保留；条件②的 `LEARNABLE_EQUAL_KERNELS`
  是**结构化任务可学性诊断**，不撤销、不迁移为 LM 质量宣称。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
- 剩余：200M/10h 真机 `--execute`（需设备，唯一能改 LM 主表结论
  的路径）、需 torch/GPU 的 fastpath 预注册臂、
  带 `workflow` scope 的 CI 启用。
