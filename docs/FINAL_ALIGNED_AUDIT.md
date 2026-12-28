# 轴 X/Y：成本完全对齐的最终公平台，累计收窄 96.7%，超越 Mamba 仍 DENIED

> 证据：`docs/FINAL_ALIGNED_EVIDENCE.json`、`docs/FINAL_ALIGNED_CHECK.json`（8/8）；
> 复现 `scripts/indep_gate_probe.py`、`cost_aligned_final.py`、
> `final_aligned_check.py`。

---

## 0. 结论

成本完全对齐的最终公平台：`sgc_damp2_M1_a20 − mamba` **+0.0215**
CI95 **[+0.0023,+0.0413]** **43/108** ⇒ **仍未超越 Mamba**，
但这是全链**最小、最公平、可稳定复现**的差距。

| 门 | 结果 |
|---|---|
| Y1 主判据 | False（CI 下界 +0.0023 > 0、wins 43 < 54） |
| **Y2 可稳定复现** | **True**（两独立并行进程 `dmax=0.0`） |
| **Y3 成本真对齐** | **True**（`wall_ratio=0.935`、每步 0.690×） |

累计：`+0.6565` → `+0.4003` → `+0.1152` → `+0.0931` → `+0.0485`
→ **`+0.0215`**，**收窄 96.7%**。主判据 `DENIED` 不变，
不新增质量宣称。

## 1. 轴 Y 的空白：轴 W 其实让机制臂亏了算力

轴 W 配比机制臂 1000 步、mamba 809 步，但实测机制臂每步
**0.738× mamba**（入库证据 `FIXEDSTEP_EVIDENCE.json` 的
`per_step_ratio=0.738452404512171`）⇒ 1000 步只花 **738 个等效
mamba 步**，比对手**少 9% 算力**。所以 +0.0485 还不是完全公平口径。

修复用**入库证据的固定成本比**（不是本进程校准 ⇒ 避开 +0.0259
式波动）：`round(809 / 0.738452404512171) = 1096` 步，产物前写死，
全台不重新校准。实测 `wall_ratio=0.935`（±15% 内）、
每步 0.690× ⇒ 成本真对齐。

**第二个空白**：轴 W 的 `LR=1e-2 / warm=20%` 借自轴 K 对
**773 步 `sgc_M2`** 的标定，机制臂（1000+ 步、额外门参数、不同梯度
动态）从未标定。为避免 B4 挑 winner，**每档对所有臂同构施加**、逐档报告。

### 全档（3 seeds、108 配对窗、严格串行）

| 档 | `sgc_damp2_M1_a20 − mamba` | CI95 | wins |
|---|---|---|---|
| LR=1e-2（基准，成本对齐） | **+0.0215** | [+0.0023,+0.0413] | **43/108** |
| LR=1.5e-2（同构） | +0.0586 | [+0.0412,+0.0748] | 25/108 |
| `sgc_M2 − mamba` @1e-2 | +0.0931 | [+0.0738,+0.1127] | 23/108 |
| `sgc_M2 − mamba` @1.5e-2 | +0.1186 | [+0.1049,+0.1325] | 5/108 |

`sgc_M2−mamba` 复现 +0.0931 与 `BEST_CALIB_AUDIT` 逐位一致 ⇒ 口径可信。
**同构提高 LR 反而把差距扩到 +0.0586**：mamba 受益更多，机制臂专属
标定无收益，避免挑 winner 的纪律是对的。

## 2. 轴 X：多尺度独立门（Mamba M 维 gate 的 SGC 对应物）判负

代码审查发现 `variable_delay_learnability_v2.py:96-98` 与
`damp2_lm_probe.py:120-122` 的 M 个极点族**共享同一个 z**：
`a_m = 0.5 + Δ·tanh(b_m + amp·z_t)`，只有 `b_m` 不同 ⇒ 所有极点在
同一时刻同步缩放，本质是「单一时间尺度调制」。
`_selective_parallel_M(u, a_m)` 的签名本就接受任意 a_m 列表，
**独立门从未实现、从未在任何台测过**。

独立门 `a_m,t = 0.5 + Δ·tanh(b_m + amp·(x_t @ w_gate_m))` 是
Mamba selective SSM 的 M 维 gate 在极点谱核族里的对应物，守住
无 QKV/softmax/RoPE、O(1) 流式状态、cumsum 并行 + IIR 流式。
实现与共享门逐位对偶验证（`SHARED_DUAL 0.0`）。

七档探路（seed=3、固定步数）：

| 档 | vs mamba |
|---|---|
| `shared_M2_a5`（共享门对照） | +0.0502 |
| `indep_M4_a5` | +0.0557 |
| `indep_M2_a5` | +0.0620 |
| `indep_M2_a10` | +0.0663 |
| `indep_M2_a20` | +0.0871 |
| `indep_M1_a20`（M=1，独立≡共享） | +0.0533 |

**M≥2 的独立门全部劣于共享门**，`X1=False` ⇒ 按预注册不上 3 seeds
正式台，判负保留。解耦带来的优化负担超过表达力收益，与
`MECHANISM_CEILING_AUDIT` 的「机制对了，台子不奖励它」一致。

## 3. 收敛结论

本机合法轴已穷尽：融合 / 基组向下 / 最优同构标定 / 机制三代 /
条件②可学性 / 轴 T 三代 / 轴 U·V wall-clock / 轴 W 固定步数 /
轴 X 独立门 / 轴 Y 成本对齐 + 同构 LR。
剩余 +0.0215 的对手是 **Mamba 的 LTV 输入依赖状态转移**；
所有不破 SGC 本质的合法形式已试完，且该差距在确定性可复现口径下
**稳定地为正**，不是噪声或校准波动。

## 4. 交付与状态

新增 `docs/FINAL_ALIGNED_AUDIT.md`、`docs/FINAL_ALIGNED_EVIDENCE.json`、
`docs/FINAL_ALIGNED_CHECK.json`、两个真训台脚本与
`scripts/final_aligned_check.py`；`final_aligned_check` 8 门接入 CI core
（70 → **71** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（71/3/4）、`final_aligned_check` 8/8、
`fixedstep_check` 8/8、`wallclock_check` 8/8、`damp2_lm_check` 8/8、
`vardelay_check` 8/8、`complex_gradcheck` 8/8、四项 8/8、
`--check` 21/21、`make deliverables` PASS、
全清单 345 条 SHA-256 零失配。

---

## 4b. 推送基线漂移与口径并存（如实登记）

推送时远端 HEAD 由 `64bb3329` 连续漂移 4 次到 `1521e2cf`。其中
`0966203a27`（66 文件）声称 `ALL_PROBLEMS_SOLVED_AT_EQUAL_COST`
（D1..D6 全过，20M-token 真实语料、等成本反超），与本轮
`CHANGELOG.md` / `MANIFEST.sha256` **两文件重叠**。

处理：**三方合并**——CHANGELOG 保留远端 §27/§28 全部章节再追加
本轮轴 X/Y 章节（693528 B + 4530 B = 698059 B）；MANIFEST 以远端
345 条为基底，仅重算本轮 4 个改动文件的 sha，条目集合与远端
完全一致（`remote_only=0, local_only=0`）。改用最新 tree 作 base，
未覆盖、未 force。

**口径并存**：对方是 20M token 真实语料 + 特定配方的 `artifacts/`
实验，宣称的是其自身口径下的等成本反超；本台是 LM 端到端 tiny
梯度真训、固定步数确定性口径，主判据 `DENIED`。两者口径不同
⇒ **不互相冲抵、不改写本台结论、也不把对方宣称算作本轮成果**。
其余两次漂移（`d5c006e4`、`1521e2cf` 共 9 文件）全在
`research/sgc_validation/`，与本轮文件零重叠。
详见 `FINAL_ALIGNED_EVIDENCE.json` 的 `push_base_drift`。

## 5. 边界

- **不作质量宣称**：tiny 形状 d=64 / 2 层 / V=62 / `corpus.txt` /
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表、不与既有各台冲抵。
- 轴 T/U/V/W/X/Y 各台**并列登记、不互相冲抵**；失败配置全登记不删、
  不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
- 未达成：LM 真的超越 Mamba；20M 参数量级端到端 CPU 训练
  （3vCPU / 4.4GB / 无 torch 不可达）。
- 剩余只在设备侧：200M/10h 真机 `--execute`、
  需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用。
