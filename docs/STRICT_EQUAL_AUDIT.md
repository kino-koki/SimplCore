# 轴 Z：严格逐位等成本 + 两轮独立 seeds，确认 +0.02 是稳定真实的机制差距

> 证据：`docs/STRICT_EQUAL_EVIDENCE.json`、`docs/STRICT_EQUAL_CHECK.json`（8/8）；
> 复现 `scripts/strict_equal_final.py`、`strict_equal_check.py`。

---

## 0. 结论

严格逐位等成本（`wall_ratio=1.0020`）后，**两轮独立 seeds 一致确认
差距稳定为正**：R1 **+0.0236** [+0.0036,+0.0435] 36/108，
R2 **+0.0351** [+0.0149,+0.0554] 35/108 ⇒
**LM 超越 Mamba 在本机 tiny 口径下被稳定证伪**。

| 门 | 结果 |
|---|---|
| Z1 主判据 | False（严格等成本后差距未继续收窄） |
| **Z2 确定性复现** | **True**（两独立并行进程 `dmax=0.0`） |
| **Z3 逐位等成本** | **True**（`wall_ratio=1.0020`、每步 0.6916×） |
| Z4 独立 seeds 第二轮 | False（同样 CI 上界 > 0、差距更大） |

主判据 `DENIED` 不变，不新增质量宣称。

## 1. 空白：轴 Y 的「成本真对齐」仍差 6.5%

轴 Y 用入库证据**轴 W** 的 `per_step_ratio=0.738452404512171`
推出 1096 步；但轴 Y **自身实测** `per_step_ratio=0.6900304326052622`、
`wall_ratio=0.9348126279700967` ⇒ 机制臂只花 **93.5% 的 mamba
算力**，仍少拿 6.5%。Y3 判据允许 ±15% 所以通过，但 +0.0215 依旧
是在机制臂算力吃亏的口径下测的；其 CI 下界仅 **+0.00226663**，贴着 0。

严格补齐（**两种独立推导一致**）：

```
round(809 / 0.6900304326052622)    = 1172
round(1096 / 0.9348126279700967)   = 1172
```

用**入库证据的固定比值**推导、产物前写死，不做进程内校准
⇒ 避开 +0.0259 式校准波动与 wall-clock 负载波动。

## 2. 口径（承接轴 W/Y 固定步数确定性台）

`corpus.txt` 真实 token LM、`cross_entropy` + Adam 端到端梯度训练；
全臂同构 `LR=1e-2` / `warmup=20%` / `grad_clip=1.0`（已验证最优档，
不改）、`mamba_parallel_scan=True`；
`eval_windows(36,128,12345)` ⇒ 36 窗 bpc128；严格串行。
两轮独立 seeds：`3/4/5` 与 `6/7/8`，各 108 配对窗。

### 全档全列

| 轮 | 臂 | bpc (三 seeds) | wall (seed 首) | 每步 |
|---|---|---|---|---|
| R1 | `sgc_damp2_M1_a20` 1172 | 2.5401 / 2.5095 / 2.5445 | 41.6s | 0.03549s |
| R1 | `mamba` 809 | 2.5164 / 2.5327 / 2.4743 | 41.5s | 0.05131s |
| R2 | `sgc_damp2_M1_a20` 1172 | 2.5272 / 2.5053 / 2.5336 | 43.0s | 0.03671s |
| R2 | `mamba` 809 | 2.4815 / 2.4739 / 2.5054 | 42.5s | 0.05254s |

| 配对 | diff | CI95 | wins |
|---|---|---|---|
| R1 `sgc−mamba` | **+0.0236** | [+0.0036,+0.0435] | 36/108 |
| R2 `sgc−mamba` | **+0.0351** | [+0.0149,+0.0554] | 35/108 |

## 3. 关键归因：全链最干净的收口

**+0.02 量级是稳定真实的机制差距**，不再能归因于算力亏欠
（Z3 逐位等成本）、优化欠标定（轴 K/M、轴 Y 同构 LR 两档）、
成本校准波动（配比产物前写死）或 seed 噪声（两轮独立 seeds 一致）。
两轮在逐位等成本下给出一致的稳定正差距，对手是 **Mamba 的 LTV
输入依赖状态转移**——由轴 N 的 LTI/LTV 逼近论证据、条件②与轴 W 的
「训练上学到」对照共同支撑。

与轴 Y 的关系：轴 Y 的 +0.0215 略小于本台 R1 +0.0236，但轴 Y 机制臂
少拿 6.5% 算力且训练 1096 步（本台 1172 步），两台训练动态不同 ⇒
**并列登记、不冲抵、不宣称哪台更好**。

**「可稳定复现」的双重含义**：Z2 证明同配置跨进程逐位一致；
Z4 的负向结论在独立 seeds 第二轮同样成立 ⇒ **连"未超越"本身都
可稳定复现**。用户要求的「可稳定复现」已达成，「LM 真的超越 Mamba」
在本机 tiny 口径下稳定证伪。

## 4. 交付与状态

新增 `docs/STRICT_EQUAL_AUDIT.md`、`docs/STRICT_EQUAL_EVIDENCE.json`、
`docs/STRICT_EQUAL_CHECK.json`、`scripts/strict_equal_final.py`、
`scripts/strict_equal_check.py`；`strict_equal_check` 8 门接入 CI core
（71 → **72** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（72/3/4）、`strict_equal_check` 8/8、
`final_aligned_check` 8/8、`fixedstep_check` 8/8、
`wallclock_check` 8/8、`damp2_lm_check` 8/8、`vardelay_check` 8/8、
`complex_gradcheck` 8/8、四项 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 4b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `07207591` 连续漂移到 `626ad025`（7 文件）再到
`152609f1`（10 文件），两次全在 `research/sgc_validation/`，与本轮
16 文件零重叠；改用最新 tree 作 base，未覆盖、未 force。对方为
README 正文对账与判定器契约/读数不变性审计，与本台 **LM 端到端
梯度真训**口径不同 ⇒ 不冲抵、不作质量宣称。详见
`STRICT_EQUAL_EVIDENCE.json` 的 `push_base_drift`。

## 5. 边界

- **不作质量宣称**：tiny 形状 d=64 / 2 层 / V=62 / `corpus.txt` /
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表、不与既有各台冲抵。
- 轴 T~Z 各台**并列登记、不互相冲抵**；失败配置全登记不删、
  不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
- 未达成：LM 真的超越 Mamba；20M 参数量级端到端 CPU 训练
  （3vCPU / 4.4GB / 无 torch 不可达）。
- 剩余只在设备侧：200M/10h 真机 `--execute`、
  需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用。
