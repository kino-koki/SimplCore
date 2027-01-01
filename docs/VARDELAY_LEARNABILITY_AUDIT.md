# 条件②通关：可变时间尺度任务上，机制优势首次有了端到端梯度可学性证据

> `MECHANISM_CEILING_AUDIT.md` / `COMPLEX_GRAD_FIX_AUDIT.md` 把
> 「可变时间尺度的结构化长程语料上做机制优势**可学性**诊断」列为剩余条件②。
> 本轮第一次构造**最优时间尺度随输入变化**的任务并跑端到端梯度训练。
> 证据：`docs/VARDELAY_LEARNABILITY_EVIDENCE.json`、
> `docs/VARDELAY_CHECK.json`（8/8）；复现
> `scripts/variable_delay_learnability.py`、`..._v2.py`、
> `scripts/vardelay_check.py`（语义名、无轮次编号）。

---

## 0. 结论（先划清边界）

**条件②通关，但这是可学性诊断，不是 LM 主表质量宣称。**

在"按 marker 切换时间尺度"的结构化长程任务上，输入依赖极点谱核
（`damp2`，M=2 实数极点）用**端到端梯度训练**学到 LTI 学不到的结构：

| 口径 | `damp2 − lti` 准确率差 | CI95 | wins |
|---|---|---|---|
| equal_budget | **+0.3648** | [+0.2796,+0.4519] | **63/108** |
| equal_steps | **+0.2352** | [+0.1241,+0.3451] | **82/108** |

且**等核数下更便宜**：`damp2` 每步 0.01204s vs `lti` 0.02227s
（**0.621×**），状态维与 `lti`/`phase` 同为 M=2 个一阶状态。

**SGC vs Mamba 的 LM 主判据仍 `DENIED`（+0.0931 bpc），
不撤销、不冲抵、不进 200M 主表。** 轴 N 此前只给解析逼近论存在性
证据（LTI 残差 0.5557 vs LTV≈0），本轮补上的是**梯度可学性**证据，
两者口径不同、并列登记。

## 1. 任务（产物前固定）

`variable-delay keyed recall`：段首 4 位 marker（3 档）指定本段
delay ∈ {2,4,6}；之后每 8 位一组，组内位置 0 放随机 key∈[0,8)，
位置 delay 放 trigger，位置 delay+1 放 `value=9+key`，其余填充。
模型**只在输入为 trigger 的位置**预测 value ⇒ 必须依据 marker
选择不同时间尺度把 key 传到 trigger。

L1 语料诊断（复跑一致）：
- trigger→value 经验分布跨 marker 近似均匀，`max|p−1/8| = 0.0078`
  ⇒ bigram / 局部统计无法预测；
- trigger 在组内的偏移随 marker 档**严格不同**：`[[2],[4],[6]]`；
- trigger 前一 token 是填充的比例 **1.000** ⇒ 局部上下文不含答案。

## 2. 三/四臂与等核数账本

| 臂 | 极点 | 状态维 |
|---|---|---|
| `lti` | M=2 复数极点 ρ_m e^{iθ_m}（固定，LTI 对照） | 2 |
| `phase` | M=2 复数极点（输入依赖相位，轴 P″） | 2 |
| `damp` | M=1 实数极点（v1 单极点，**核数不等**） | 1 |
| `damp2` | M=2 实数极点（输入依赖阻尼，基准 ±0.5） | 2 |

全部基于**修复后的 tape 算子** log 域 cumsum 并行，O(1) 流式状态、
无 QKV / 无 softmax 成对打分 / 无 RoPE / 无位置表 / 无 KV cache；
三/四臂参数账逐位一致（`lti` 的 `w_gate` 乘 0 进 tape、梯度恒零）。
性质账如实登记：机制臂放弃 ρ 常数 / 严格 LTI / 无输入依赖状态转移，
保留谱核与极点族、O(1) 状态、并行训练 + IIR 流式。

## 3. v1 → v2：两处问题与修复（失败配置全登记不删）

**v1** `L1/L2/L3` 全 True、`damp` 通关（+0.3648，63/108，
0.273× lti），但有两处口径/实现问题：

1. `equal_budget/phase/5` **数值发散**（acc=0.0000，
   `divide by zero in log`）。根因：`masked_loss` 用
   `softmax().log()` 而非 log-softmax，训练后期 `np.exp(z)` 下溢为 0
   ⇒ `log(0)=-inf` ⇒ NaN。属**诊断台实现缺陷**，非 core autograd
   缺陷（core 已在 `COMPLEX_GRAD_FIX_AUDIT` 以 8/8 验证）。
   修复：改为 `z − logsumexp(z)`。W1 在**同一发散配置**
   （phase / seed=5 / 1269 步）复跑 ⇒ acc **1.0000**、全程有限。
2. `damp` 用 M=1 实数极点，`lti`/`phase` 用 M=2 复数极点 ⇒
   "更便宜"里含核数差异。新增 `damp2`（M=2 实数极点）做**等核数对照**，
   v2 是**新预注册**（W1~W5），不是按 v1 结果改判据。

v1 的 `equal_steps` 高方差（damp seed 3/4 未学会 0.14/0.11、
seed 5 学会 1.0）与全部读数一并保留，两代**不互相冲抵**。

## 4. v2 全档（不挑档）

进程内成本校准（30 步 × 4 臂）：lti 0.02227 / phase 0.01912 /
damp 0.00969 / damp2 0.01204 s；按 BUDGET=26.76s 配比
1202 / 1400 / 2762 / 2223 步。

equal_budget（3 seeds 全列）：`lti` 0.6352×3（恒定），
`phase` / `damp` / `damp2` **全部 1.0000×3**。
equal_steps 200 步：`lti` 0.4315/0.5074/0.4685，
`damp2` 1.0000/0.1130/1.0000（**同步数下仍有 seed 方差，如实登记**）。

配对判据：`damp2−lti` 与 `phase−lti` 在 equal_budget 同为 +0.3648
（饱和到 1.0 后并列）；`damp2−phase` 0.0000（同算力并列）、
equal_steps +0.1698 [+0.0358,+0.2988] 59/108。

**W1=True / W2=True / W3=True / W4=True / W5=True**，
`verdict = LEARNABLE_EQUAL_KERNELS`。

## 5. 交付与状态

新增 `docs/VARDELAY_LEARNABILITY_AUDIT.md`、
`docs/VARDELAY_LEARNABILITY_EVIDENCE.json`、`docs/VARDELAY_CHECK.json`、
`scripts/variable_delay_learnability.py`、
`scripts/variable_delay_learnability_v2.py`、
`scripts/vardelay_check.py`；`vardelay_check` 接入 CI core
（66 → **67** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（67/3/4）、`vardelay_check` 8/8、
`complex_gradcheck` 8/8、`claims_index_check` 8/8、
`fastpath_wiring_check` 8/8、`ci_entrypoint_check` 8/8、
`fresh_checkout_check` 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 5b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `90fd51ec` 变为 `7b994433`（SGC Validation，
`analytic calibration + plateau robustness + strongest-opponent retest`，
8 文件全在 `research/sgc_validation/`），与本轮 16 文件零重叠；
改用新 tree 作 base，未覆盖、未 force。对方为 frozen mixer +
ridge readout 的解析定标与最强对手复判，与本轮**端到端梯度可学性**
诊断口径不同 ⇒ 不冲抵、不作质量宣称。详见
`VARDELAY_LEARNABILITY_EVIDENCE.json` 的 `push_base_drift`。

## 6. 边界（不可略过）

- **可学性诊断 ≠ LM 质量宣称**：tiny 合成语料、masked trigger 准确率、
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表。
- 不与 `TOTAL_FAIR` / 融合轴 / 基组向下 / 最优标定正式台 /
  机制天花板各台 / 同算力诊断台**冲抵**；v1 与 v2 两代**并列**、不互相冲抵。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计；
  失败配置全登记不删、不挑档、不按结果改判据。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
- 剩余：200M/10h 真机 `--execute`（需设备，唯一能改 LM 主表结论的路径）、
  需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用；
  把可学性结果迁移到 LM 语料需**新预注册台**，tiny 读数不外推。
