# 轴 U/V：固定 wall-clock 端到端 CPU 真训，20 分钟量级仍未超越 Mamba

> 用户要求「可稳定复现、LM 真的超越 Mamba、20m 端到端 CPU 训练上学到」。
> 本链把上一轮 `DAMP2_LM_AUDIT` 的**成本校准反推步数**波动彻底删掉：
> 每臂每 seed 跑满固定 wall-clock，步数由实际速度自然决定。
> 证据：`docs/WALLCLOCK_EVIDENCE.json`、`docs/WALLCLOCK_CHECK.json`（8/8）；
> 复现 `scripts/wallclock_lm_probe.py`、`wallclock_calib_probe.py`、
> `wallclock_long_m2a5.py`、`wallclock_check.py`。

---

## 0. 结论（直说）

**未达成。** 20 分钟量级（每臂 W=600s）端到端 CPU 真训下，最好读数
`sgc_damp2_M2_a5 − mamba` **+0.0066** CI95 [−0.0685,+0.0760]
**15/36** ⇒ CI 跨 0、wins 未过半，**不能宣称超越 Mamba**。

- `U1` 主判据（3 seeds、CI 上界 < 0 且 wins > 54/108）**从未进入正式
  复核**：探路与筛选的方向性读数都没达到上正式台门槛，按预注册不上台、
  不倒升格。
- `V2=False`（七档筛选）、`X2=False`（长训探路）判负保留。
- **主判据 `DENIED` 不变，不新增质量宣称。**

## 1. "20m" 的落地口径（不偷换概念）

本机实测 **3 vCPU / 4.4 GB / 无 torch**。
**20M 参数量级的端到端 CPU 训练在当前设备不可达**（参数 + Adam 状态
+ 激活与单步 matmul 成本远超预算）。故按 **20 分钟量级的端到端 CPU
真训预算**落地：每臂 W=600s，多轮合计约 70 分钟真训，全部是
`cross_entropy` + Adam **端到端梯度训练**（非 frozen mixer、非 ridge
读出）。两种解读与算力边界如实登记。

训练口径：`corpus.txt` 真实 token LM、`CORPUS.batch` 无限窗口流，
`while elapsed < W`；全臂同构 `LR=1e-2` / `warmup=100` /
`steps=100000`（cosine 近似常数 LR）、`grad_clip=1.0`；
评测 `eval_windows(36,128,12345)` ⇒ 36 窗 bpc128。

## 2. 轴 U：差距随训练收窄但渐近饱和

| W | `sgc_damp2_M1 − mamba` | CI95 | wins | 步数 (sgc / mamba) |
|---|---|---|---|---|
| 20s | **+0.1176** | [+0.0771,+0.1600] | 7/36 | 531 / 372 |
| 120s | **+0.0138** | [−0.0360,+0.0627] | 15/36 | 3468 / 2116 |
| 600s | **+0.0080** | [−0.0451,+0.0608] | 13/36 | 17699 / 11347 |

机制臂靠便宜（约 1.56× 步数）把差距从 0.12 压到 0.008，
但充分训练后两臂都贴近语料地板，**收窄渐近饱和**，CI 始终跨 0。

## 3. 轴 V：充分训练下重新标定机制档

此前所有 `amp` / `M` 档都在**欠训 200 步 tiny 台**选的（轴 T 选
`amp=20, M=2`；M=1 从未在 LM 上测过）。固定 W=120s 七档全列：

| 档 | bpc | 每步 | vs mamba |
|---|---|---|---|
| `sgc_damp2_M2_a5` | **2.4903** | 0.04308s | **+0.0553** |
| `sgc_damp2_M2_a20` | 2.5138 | 0.03988s | +0.0788 |
| `sgc_damp2_M1_a20` | 2.5070 | 0.03380s | +0.0720 |
| `sgc_damp2_M1_a10` | 2.5332 | 0.03967s | +0.0982 |
| `sgc_damp2_M1_a5` | 2.5489 | 0.03762s | +0.1139 |
| `sgc_M2` | 2.6026 | 0.05927s | +0.1676 |
| `mamba` | **2.4350** | 0.05185s | — |

最优机制档换成 **`M2_a5`**（M=2 极点族、amp=5，0.831× 成本）：
充分训练下**表达力比步数更关键**，大 amp 让门饱和丢失精细时间尺度。
但 `V2=False`（best 仍落后 mamba +0.0553）⇒ 按预注册不上 3 seeds
正式复核。

### 20 分钟量级长训探路（最优档）
W=600s 每臂：`sgc_damp2_M2_a5` 2.4495（11653 步）vs
`mamba` 2.4429（19908 步）⇒ **+0.0066** [−0.0685,+0.0760] 15/36，
`X2=False`、`verdict=NEGATIVE`。

## 4. 关键诚实发现：「稳定复现」在本机有硬约束

固定 wall-clock 消除了「成本校准反推步数」波动，却**引入共享 CPU
负载波动**：同为 W=600s，mamba 在轴 U 轮拿到 **11347 步 / 0.05288s
每步**，在长训探路轮拿到 **19908 步 / 0.03014s 每步**（差 **75%**）。
⇒ **同等预算下步数不可复现**，这解释了为何 `+0.0259` 那类收窄
不可复现，也说明"稳定复现"在共享 3vCPU 上需要独占设备或
固定步数口径（而后者又回到成本校准波动）。两难如实登记，
不挑好看的轮次。

## 5. 交付与状态

新增 `docs/WALLCLOCK_LM_AUDIT.md`、`docs/WALLCLOCK_EVIDENCE.json`、
`docs/WALLCLOCK_CHECK.json`、三个真训/筛选/长训脚本与
`scripts/wallclock_check.py`；`wallclock_check` 8 门接入 CI core
（68 → **69** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（69/3/4）、`wallclock_check` 8/8、
`damp2_lm_check` 8/8、`vardelay_check` 8/8、`complex_gradcheck` 8/8、
四项 8/8、`--check` 21/21、`make deliverables` PASS、
全清单 345 条 SHA-256 零失配。

---

## 5b. 推送基线漂移（如实登记）

推送时远端 HEAD 由 `5f27f45a` 连续漂移到 `7d068646`
（`section-5 recommended config boundary at 128k+`，8 文件）再到
`667ccaad`（`README machine alignment, train-horizon law`，9 文件），
两次的文件全在 `research/sgc_validation/`，与本轮 19 文件零重叠；
改用最新 tree 作 base，未覆盖、未 force。对方均为 frozen mixer +
ridge 读出的 128k+ 机制对照，与本轮 **LM 端到端梯度真训**口径不同
⇒ 不冲抵、不作质量宣称。详见 `WALLCLOCK_EVIDENCE.json` 的
`push_base_drift`。

## 6. 边界

- **不作质量宣称**：tiny 形状 d=64 / 2 层 / V=62 / `corpus.txt` /
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表、不与既有各台冲抵。
- 轴 U / 轴 V / 长训探路三代读数**并列登记、不互相冲抵**；
  失败配置全登记不删、不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 轴 T 的 `T1` 判负、条件②的可学性诊断结论、主判据 `DENIED` 全部保留；
  **README §9 不撤销**；门禁 100% ≠ 整体生产可用度 100%。
- 剩余只在设备侧：独占 CPU / GPU 环境做固定步数稳定复现、
  200M/10h 真机 `--execute`、需 torch/GPU 的 fastpath 预注册臂、
  带 `workflow` scope 的 CI 启用。
