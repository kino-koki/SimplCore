# 新原语第二轮预注册：新鲜绑定优先与自适应 R=1（`NEWBIND` 轮）

> **产物前固定**。本文件在任何本轮读数产生之前写定；`newbind_check.py`
> 原样复算 N0–N6，任一闸 FAIL 则退出码非 0、不触发登记。
> 不按结果改判据、不按结果挑臂、不删失败 run。

## 1 命题来源（全部来自已登记的上轮读数，不来自本轮）

`CONFIDENCE_CHECK.json`（`CONFIDENCE` 轮，产物前判据 M0–M6 原样复算）
已登记的事实：

- 候选 `c5-selmax`（硬选择 max(freq) 命中槽）**判负**：M2 配对差
  **−0.1127**，CI95 **[−0.1435, −0.0864]**，M6 不挑档判负 ⇒
  「高置信度优先」方向被证伪，`不触发`。
- 阶梯 `c1-sqrt`/`c2-log`/`c3-freq` 平均 EM **0.3472 / 0.3333 / 0.3225**
  均低于基线 `u3-lti` **0.3688** ⇒ 倾斜强度越大越差。
- **反向负对照 `c4-inv`（1/(1+f)，新鲜绑定优先）是唯一优于基线的臂**：
  平均 EM **0.3904**（+0.0216），bpc 5.9567，状态/纯度台账不变
  `(0,0)`，台内成本 121.36 vs 119.8 us/token（1.013×）。
  9 个 recall 档中 8 档 ≥ 基线、1 档持平，证伪「任意置信度都变好」。

结合 `DECOUPLE_REPORT.md` 的 L6 归因（**读出侧等权累加是主要稀释源**，
固定 W=2 时 R 2→3→4 单调下降）与 `c5-selmax` 的判负，得到本轮的
**对称反向推论**：在同一确定性计数原语集合里，「硬选择**最低** freq 的
命中槽」应同时消除等权稀释、并保留上一轮唯一的正向信号（新鲜绑定）。

本轮候选 `n4-fresh` 由上述**已登记读数与归因推论**指定，
按 `DECOUPLE` 轮先例「按上一轮数据给出的下一步、重新产物前预注册」开轮，
**不是按本轮结果挑臂**。

## 2 臂与阶梯（产物前写死，全部列出）

| 臂 | conf(f) / 选择 | 性质 |
|---|---|---|
| `u3-lti` | 等权（w≡1） | 基线，`PurityReclaimLayer('lti')` 逐位复刻 |
| `n1-sqrtinv` | 1/√(1+f) | 弱新鲜倾斜 |
| `n2-inv` | 1/(1+f) | 上轮 `c4-inv` 原语复现锚 |
| `n3-inv2` | 1/(1+f)² | 强新鲜倾斜 |
| **`n4-fresh`（候选）** | 硬选择 min(freq) 命中槽（并列均分） | 自适应 R=1 + 新鲜绑定 |
| `n5-freq` | f | 负对照（上轮已证伪方向），证伪「任意倾斜都变好」 |

只改 readout 的确定性置信度权重；写入侧、状态结构、硬路由、
`alphas` 遗忘、纯度台账一字不改 ⇒ 状态字节、纯度、台内成本口径不变。

档位与 `CONFIDENCE_PREREG.md` 完全一致：recall
`L∈{256,1024,2048} × pairs∈{4,8,16} × 3 seeds`，
quality `L∈{128,256,512} × 3 seeds`；`n_train/n_eval=36/24`，
`qn_train/qn_eval=16/12`。六臂 × (9+3) 档全列。

## 3 判据 N0–N6（产物前固定，与 M0–M6 同构）

| 闸 | 判定 |
|---|---|
| **N0 台架一致性** | 基线 `u3-lti` 的 9+3 档 EM/bpc 与 `vendor/PURITY_RECLAIM_RESULTS.json` 的 U3 12 档逐位相同；`prereg_sha256 == sha256(NEWBIND_PREREG.md)` |
| **N1 纯度守卫** | 候选 `(0,0)`，`paired_score_layers ≤ 1`，源码 AST 守卫 0 命中，无 `(L,L)` 打分；`guard.scan_source_attention_free` 0 命中 |
| **N2 更强（主判据）** | 候选 − 基线逐 item 配对差 CI95 **下界 > 0**（648 对，`PB.boot_ci`） |
| **N3 状态不增** | 12 档候选 `state_bytes == 19552 == 基线`，与 L 无关 |
| **N4 便宜** | 候选台内 `us_per_token ≤ 1.1 ×` 基线（各 recall 档最大值） |
| **N5 质量不劣化** | 候选 − `p0-sgc` 的 bpc 差 CI95 上界 ≤ +0.05（108 窗，p0 参照取 PURITY_RECLAIM 原读数） |
| **N6 不挑档** | recall 9 档 EM 差 ≥ −0.05；quality 3 档 bpc 差 ≤ +0.05；六臂阶梯全列不删档 |

**触发条件**：N0–N6 全 PASS ⇒ 登记
「新原语帕累托改进：不改纯度/状态/写入侧，进一步消除读出侧等权稀释」，
并在 `ITERATION_REPORT.md` 追加一段；**不写 mixer 白名单、不改注册表/主名、
不改 torch 算子、不改 main、不改 §9 / CLAIMS.md 原表行**。
任一闸 FAIL ⇒ 如实登记判负、不追加正面 CLAIMS 条目、不修改任一既有结论。

## 4 复算与纪律

- `newbind_probe.py --out NEWBIND_RESULTS.json` 只产生读数；
  `newbind_check.py` 只读读数、按本文件原样复算，输出
  `NEWBIND_CHECK.json`，退出码非 0 表示有闸判负。
- 与 `CONFIDENCE` 轮的产物**并列登记、不冲抵**；
  `CONFIDENCE_CHECK.json` 的 M2/M6 判负结论一字不改、不回填。
- 署名恒 `kino-kino`；与 `PURITY_RECLAIM` / `FINAL_OPT` / `DECOUPLE` /
  `CONFIDENCE` 及既有各台并列登记、不冲抵；既有判据结论一字不改。

## 5 边界（必须随任何结论一起读）

- **冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；
  2 vCPU / 无 torch / 无 GPU；L ≤ 2048，`us_per_token` 台内相对成本，
  绝对 wall-clock 不外推。
- 即使 N0–N6 全过，也**仅限本台**，不等于规模化真训结论；
  规模化真训（30–100M / 1B token、官方基线内核、预注册五闸门）
  仍是唯一未关的判定场，状态 `NOT_EXECUTED`。
