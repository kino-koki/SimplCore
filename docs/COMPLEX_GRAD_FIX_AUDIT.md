# core 复数梯度修复：P″ 从"读数无效"到"首个有效读数"，并量化便宜能否换质量

> 上一轮 `MECHANISM_CEILING_AUDIT.md` 把"core 复数梯度专门预注册、
> 以 finite-diff gradcheck 为闸门"列为**第一个预先条件**，
> 并明确"修复尝试未通过验证已整体回退"。本轮把它做掉。
> 证据：`docs/COMPLEX_GRAD_FIX_EVIDENCE.json`、
> `docs/COMPLEX_GRADCHECK.json`（8/8）、
> `docs/MECH_EQUAL_COMPUTE_EVIDENCE.json`。

---

## 0. 结论

- **core 复数梯度修对**：8 门 finite-diff 自证全 PASS，
  **实数路径逐位不变**（前向/梯度锚与 baseline 版完全一致），
  既有全部实数正式台不受影响；`complex_gradcheck` 接入 CI core（65→66 步）。
- **P″ 首次拿到有效读数**：R1 gradcheck PASS（u 8.80e-10 / θ 3.38e-10），
  **R3 便宜达标 0.955× mamba**，但 **R2 质量改善仅 +0.0065**，
  未过产物前固定的 0.03 闸门 ⇒ 探路未通关，**不上正式仲裁**。
- **同算力诊断台**：机制臂的便宜**换不到质量**——
  `sgc_phase−mamba` **+0.1986**（CI95 [+0.1809,+0.2168]，1/108），
  相对既有便宜轴 `sgc_M2` 也 +0.1430（2/108）。
- **主判据 `DENIED` 不变，不新增质量宣称。**

## 1. 修了什么（约定先写清）

用双边有限差分（分别扰动实部/虚部）测出仓库的实际约定：
`Tensor.grad` 存 **∂L/∂x + i∂L/∂y**，全纯 f 的回传应为
`g · conj(f')`，实数目标接收复数梯度时取实部。
`__mul__` / `__matmul__` 原本就符合该约定（`g*conj(y)`、
`conj(a)^T @ g`），错的是这四处：

| 位置 | 原 | 修 |
|---|---|---|
| `__truediv__` 分子路 | `g / b` | `g / conj(b)` |
| `__truediv__` 分母路 | `-g·a / b²` | `-g·conj(a) / conj(b)²` |
| `exp` | `g·y` | `g·conj(y)` |
| `log` | `g / z` | `g / conj(z)` |

另补 `__mul__`（grad_a/grad_b）、`reshape` / `transpose` / `__getitem__`
的 `_cast_like`，使"实数 Tensor × 复数"不再抛
`UFuncOutputCastingError`。**实数路径下 `conj` 与 `_cast_like` 全是恒等**
⇒ 用一个固定 seed=2026 的实数计算图做锚点验证：
baseline 与修复版**前向 9.5350984141、梯度头 [1.89329534, 1.19666192]
逐位一致**，差 0.0。

`scripts/complex_gradcheck.py` 8 门（exp / log / mul / div 分子路 /
div 分母路 / matmul / 实数路径锚 / P″ 谱核节点）全部
`rel_err < 1e-6`，实测最大 8.8e-9；接入 CI core 后
`check_ci_equiv` 与 `ci_entrypoint_check` 同步到 **66/3/4** 代次。

## 2. P″ 有效读数（与首版无效读数并列登记）

| 项 | 首版（无效） | 本版（有效） |
|---|---|---|
| R1 gradcheck | FAIL（corr=0.008） | **PASS** 8.80e-10 / 3.38e-10 |
| 最佳 bpc | 3.1622（不作证据） | **3.1476**（amp=5, M=2） |
| vs `sgc_M2` 3.1541 | −0.0082 | **+0.0065 改善** |
| 成本 | 1.186× mamba | **0.955× mamba（R3 达标）** |
| R2（≥0.03 闸门） | False | **False** |

5 档全列、不挑档：amp=2/5/10/20 与 M=4 档都在证据文件里。
首版失败配置**不删、不冲抵**；判据原样未动，本版不是按结果改闸门。

## 3. 同算力诊断台（新预注册，不进主表）

预注册 D1~D5 产物前固定，口径与 `best_calib_formal.py` 一致
（LR=1e-2 / warm=0.20 全臂同构、seeds 3/4/5、36 窗 ⇒ 108 配对、
`B.bootstrap_ci`、严格串行），步数按**本进程内**实测每步成本配
BUDGET=26.76s，避免跨机器负载混口径。

| 配对 | equal_budget | equal_steps |
|---|---|---|
| `sgc_phase−mamba` | **+0.1986** [+0.1809,+0.2168] 1/108 | +0.1786 [+0.1605,+0.1972] 2/108 |
| `sgc_phase−sgc_M2` | **+0.1430** [+0.1287,+0.1583] 2/108 | +0.0467 [+0.0340,+0.0594] 31/108 |
| `sgc_M2−mamba` | +0.0556 [+0.0401,+0.0717] 27/108 | +0.1319 [+0.1157,+0.1480] 7/108 |

两个实质读数：
- 探路单 seed 的 +0.0065 改善在 3 seeds 同步数下**反号**为 +0.0467
  ⇒ 不是可复现的质量收益；
- 成本校准显示 `sgc_phase` 0.05966s 比 `mamba` 0.06594s 便宜 9.5%，
  但比既有 `sgc_M2` 0.05605s **更贵** ⇒ 机制臂相对既有便宜轴没有成本优势，
  同算力只多拿到 449 步（mamba 406、sgc_M2 477），补不上差距。

**口径警示（如实登记）**：本进程成本校准的 per_step 普遍约为既有
`BASES_DOWN_PERSTEP` 的 2×（本机负载波动），步数配比整体减半，
故本台 `sgc_M2−mamba +0.0556` 与正式台 **+0.0931 口径不同**，
只并列登记、**绝不冲抵、不挑战正式台结论**。

## 4. 到"质量真正达标"还差什么

1. **条件②可学性诊断**：轴 N 已给 LTI/LTV 优势的**解析逼近论**
   存在性证据（LTI 残差 0.5557 vs LTV≈0），但不是梯度训练证据。
   需在可变时间尺度的结构化长程语料（仓内 keyed/mqar 类判据）上做
   机制优势**可学性**诊断，明确标为诊断、不进 LM 主表。
2. **200M/10h 真机 `--execute`**（需设备）：唯一可能改变 LM 主表结论
   的路径，tiny 读数不外推。
3. 需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用。

---

## 4b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `8f6c9f02` 变为 `60f70145`（作者 SGC Validation，
`research(sgc): 128k+ stable extrapolation over mamba, no side effects`，
10 个文件全在 `research/sgc_validation/`），与本轮 18 个文件**零重叠**。
改用新 HEAD 的 tree 作 `base_tree`，保留对方文件、未覆盖、未 force。
该并行提交是 longchapter 合成任务上 frozen mixer + ridge readout 的
128k 稳定外推超 mamba，作者自述**非端到端训练**、C8 仍 OPEN ⇒
与本轮 LM 主表口径不同，**不冲抵、不作质量宣称**；
方向上接近 §4 条件②（结构化长程任务的机制优势），但属解析读出
机制对照而非梯度可学性证据。详见 `COMPLEX_GRAD_FIX_EVIDENCE.json`
的 `push_base_drift`。

## 5. 交付与状态

改动：`scripts/np_autograd.py`、新增 `scripts/complex_gradcheck.py`
与 `docs/COMPLEX_GRADCHECK.json`、`deploy/ci/ci.yml`（66 步）、
`scripts/check_ci_equiv.py` / `scripts/ci_entrypoint_check.py` 代次同步、
`docs/CI_EQUIV.json` / `docs/CI_ENTRYPOINT_CHECK.json` 刷新、
`scripts/selective_phase_probe.py` 代次说明、
`docs/MECHANISM_CEILING_AUDIT.md` 补记、
`docs/COMPLEX_GRAD_FIX_EVIDENCE.json`、
`docs/MECH_EQUAL_COMPUTE_EVIDENCE.json`，
以及 `README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（66/3/4）、`complex_gradcheck` 8/8、
`claims_index_check` 8/8、`fastpath_wiring_check` 8/8、
`ci_entrypoint_check` 8/8、`fresh_checkout_check` 8/8、
`--check` 21/21、`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

**边界**：梯度正确性 + 诊断证据，**不是质量宣称**；
不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计；
实数路径逐位不变已锚定；诊断台不进 200M 主表、不与既有各台冲抵；
R2 闸门判负保留；**§9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。
