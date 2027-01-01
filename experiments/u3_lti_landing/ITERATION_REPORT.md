# 新原语迭代总账（CONFIDENCE → REVGATE）

> 接 `REPORT.md`：在 `u3-lti` 已逐位复现、J0–J7 全过之后，
> 按 `DECOUPLE_REPORT.md` 的收口出口「要再进一步需要**新原语**
> （例如不依赖内容打分的槽置信度代理），并重新产物前预注册」继续迭代。
> 两轮各自产物前预注册、各自原样复算、并列登记、不冲抵；
> 不改 `main`、不改注册表/白名单/torch 算子、不改 §9 / CLAIMS 原表行。
> 署名恒 `kino-kino`。

## 共同口径

- 单一真源 `purity_budget_bench.py` / `PurityReclaimLayer('lti')` 只读复用；
  **只改 readout 的确定性置信度权重**（用状态里已有的 `st['freq']` 计数），
  写入侧 / 状态字典结构 / `alphas` 遗忘 / 硬路由 / 纯度台账一字不改
  ⇒ 纯度恒 `(0,0)`、状态恒 19552 B。
- 档位：recall `L∈{256,1024,2048} × pairs∈{4,8,16} × 3 seeds`，
  quality `L∈{128,256,512} × 3 seeds`；六臂 × (9+3) 档全列。
- 主判据都是产物前写死的**逐 item 配对 bootstrap CI 下界 > 0**（648 对）。

## 轮 1：CONFIDENCE（产物前 `CONFIDENCE_PREREG.md`）

| 产物 | 结果 |
|---|---|
| `confidence_probe.py` → `CONFIDENCE_RESULTS.json` | 六臂 × 12 档真实实跑 |
| `confidence_check.py` → `CONFIDENCE_CHECK.json` | **M0–M6：6 PASS / 2 FAIL（不触发）** |

**候选 `c5-selmax` 判负**：M2 配对差 **−0.1127**，
CI95 **[−0.1435, −0.0864]**；M6 不挑档判负。

六臂平均 EM（recall 9 档）：

| 臂 | conf | EM | bpc | us |
|---|---|---|---|---|
| `u3-lti`（基线） | 等权 | **0.3688** | 5.9564 | 119.80 |
| `c1-sqrt` | √f | 0.3472 | 5.9561 | 123.80 |
| `c2-log` | log(1+f) | 0.3333 | 5.9561 | 124.15 |
| `c3-freq` | f | 0.3225 | 5.9559 | 122.60 |
| **`c4-inv`（反向负对照）** | 1/(1+f) | **0.3904** | 5.9567 | 121.36 |
| `c5-selmax`（候选） | 硬选 max(f) | 0.2562 | 5.9559 | 119.09 |

**归因收获（判负轮仍有价值）**：
1. 「高置信度优先」整条方向被证伪——倾斜越强越差，硬选 max 最差；
2. **唯一优于基线的是反向负对照 `c4-inv`（新鲜绑定优先）**，
   +0.0216 平均 EM（+5.9%），9 档中 8 档 ≥ 基线、1 档持平，
   证伪「任意置信度都变好」；
3. 结合 `DECOUPLE` 的 L6 归因（等权累加是主要稀释源），
   给出下一轮的对称反向推论：硬选择**最低** freq 的命中槽
   应同时消除等权稀释并保留新鲜绑定。

## 轮 2：NEWBIND（产物前 `NEWBIND_PREREG.md`）

候选 `n4-fresh` 由轮 1 的**已登记读数与归因推论**指定，
按 `DECOUPLE` 先例「按上一轮数据给出的下一步、重新产物前预注册」开轮，
不是按本轮结果挑臂。阶梯含 `n1-sqrtinv` / `n2-inv`（轮 1 复现锚）/
`n3-inv2` / `n5-freq`（已证伪方向负对照）。

| 产物 | 结果 |
|---|---|
| `newbind_probe.py` → `NEWBIND_RESULTS.json` | 六臂 × 12 档真实实跑 |
| `newbind_check.py` → `NEWBIND_CHECK.json` | **N0–N6：5 PASS / 2 FAIL（不触发）** |

**N2 首次正向**：候选 `n4-fresh` − 基线逐 item 配对差 **+0.0432**，
CI95 **[0.017, 0.0679]**（下界 > 0，648 对）；平均 EM
**0.4120** vs 基线 **0.3688**（+11.7%）。N0/N1/N3/N5 全 PASS：
纯度 `(0,0)`、状态 19552 B 恒定、bpc 差 +0.0161（CI 上界 ≤ 0.05）。

**两处不足如实登记（不掩盖、不放宽）**：
- **N4 FAIL**：候选台内 `us_per_token` 最大档 **1.135×** 基线 > 1.1×；
- **N6 FAIL**：recall 首档 (L=256,pairs=4) EM 差 **−0.0555** < −0.05，
  其余 **8 档全部正向**（最高 +0.0973）。

六臂平均 EM：

| 臂 | EM | bpc | us |
|---|---|---|---|
| `u3-lti`（基线） | 0.3688 | 5.9564 | 127.59 |
| `n1-sqrtinv` | 0.3827 | 5.9565 | 126.22 |
| `n2-inv`（复现锚） | 0.3904 | 5.9567 | **123.86** |
| `n3-inv2` | 0.4012 | 5.9571 | 127.29 |
| **`n4-fresh`（候选）** | **0.4120** | 5.9586 | 128.48 |
| `n5-freq`（负对照） | 0.3225 | 5.9559 | 131.03 |

⇒ 按 `NEWBIND_PREREG.md` §3 触发条件，N4/N6 判负使本轮整体 `不触发`；
但 N2 的正向读数与「唯一劣化档 / 成本尖峰」的归因，
为下一轮 `GATED`（见下）提供了产物前推论依据。
轮 1 的 M2/M6 判负结论一字不改、不回填。

## 轮 3：GATED（产物前 `GATED_PREREG.md`）

针对 N4（成本尖峰）与 N6（短档唯一劣化）的机制性修正：
用命中槽间**确定性计数差异度** δ 在「等权」与「新鲜硬选」之间门控插值，
短档自动退回等权、长档保留消除等权稀释。判据 G0–G7 产物前写死，
**G4/G6 不放宽**，新增 G7「不劣于上轮最佳 `n4-fresh`」（容差 −0.01）。

| 产物 | 结果 |
|---|---|
| `gated_probe.py` → `GATED_RESULTS.json` | 六臂 × 12 档真实实跑 |
| `gated_check.py` → `GATED_CHECK.json` | **G0–G7：6 PASS / 2 FAIL（不触发）** |

**G2 PASS / G6 PASS**：候选 `g1-gate` − 基线配对差 **+0.0293**，
CI95 **[0.0123, 0.0478]**；recall 9 档 EM 差**全 ≥ 0**
⇒ `NEWBIND` 的 N6 短档唯一劣化被门控修正。
**两处不足如实登记**：G4 最大 `us_per_token` **1.212×** 基线 > 1.1×；
G7 候选 − `n4-fresh` 配对差 **−0.0139**（CI 下界 −0.0355 < −0.01 容差）
⇒ 门控未超过上轮最佳，整体 `不触发`。
阶梯中反向门控负对照 **`g3-revgate` 平均 EM 0.4213** 为六臂最高
（us 123.78，平均仅 1.017× 基线），给出轮 4 的产物前推论。

## 轮 4：REVGATE（产物前 `REVGATE_PREREG.md`）

按轮 3 归因把门控方向反转为
`(1−δ)·w_fresh + δ·w_equal`；判据 R0–R7 产物前写死、不放宽，
R7「不劣于本台最佳 `n4-fresh`」。

| 产物 | 结果 |
|---|---|
| `revgate_probe.py` → `REVGATE_RESULTS.json` | 六臂 × 12 档真实实跑 |
| `revgate_check.py` → `REVGATE_CHECK.json` | **R0–R7：7 PASS / 1 FAIL（不触发）** |

**四轮累计最强正向**：R2 候选 `r1-rev` − 基线配对差 **+0.0525**，
CI95 **[0.0293, 0.0756]**（下界 > 0，648 对），平均 EM **0.4213**
vs 基线 0.3688（+14.2%）；R7 PASS（vs `n4-fresh` +0.0093，
CI 下界 −0.0031 ≥ −0.01 容差）；R6 不挑档 PASS（9 档仅首档 −0.0278，
在 −0.05 阈值内，其余 8 档全部正向，最高 +0.1111）；
R0/R1/R3/R5 全 PASS（纯度 `(0,0)`、状态 19552 B、bpc 差上界 ≤ 0.05）。

**唯一剩余不足**：**R4 FAIL**，候选台内最大 `us_per_token`
**1.125×** 基线 > 1.1×（差值很小；各轮计时基线在 112.8～127.6 us 间浮动，
计时量有环境噪声）。按预注册触发条件，本轮整体 `不触发`；
不回填、不放宽、不修改前几轮任何判据结论。
下一轮方向（若继续迭代）：只针对成本轴，例如减少 readout 的
命中槽遍历次数或用查表替代逐槽权重计算，且重新产物前预注册。

## 边界（必须随任何结论一起读）

- **冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；
  2 vCPU / 无 torch / 无 GPU；L ≤ 2048，`us_per_token` 台内相对成本，
  绝对 wall-clock 不外推。
- 与 `PURITY_RECLAIM`（J0–J8）、`FINAL_OPT`（K0–K8）、
  `DECOUPLE`（L0–L8）、`CONFIDENCE`（M0–M6）、`NEWBIND`（N0–N6）、
  `GATED`（G0–G7）、`REVGATE`（R0–R7）
  及既有各台**并列登记、不冲抵**；既有判据结论一字不改，§9 不撤销。
- **规模化真训（30–100M / 1B token、官方基线内核、预注册五闸门）
  仍 `NOT_EXECUTED`**，是判定真实 LM 质量的唯一未关判定场；
  任何一轮的帕累托改进都仅限本机制对照台。

## 一键复跑

```bash
cd experiments/u3_lti_landing
python3 confidence_probe.py --out CONFIDENCE_RESULTS.json && python3 confidence_check.py || true
python3 newbind_probe.py --out NEWBIND_RESULTS.json && python3 newbind_check.py || true
python3 gated_probe.py --out GATED_RESULTS.json && python3 gated_check.py || true
python3 revgate_probe.py --out REVGATE_RESULTS.json && python3 revgate_check.py || true
```
