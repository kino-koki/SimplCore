# R84 契约：不动点的首次真实兑现与一次性校准门（T21）

> 契约先于代码。R49–R83 三十五层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R81 终局声明、R82 条件项结论、
> R83 不动点定理与反仪式约定均不翻案**。
>
> **此前**：外部输入，仍未附新条件项、
> 仍未授权放弃 C。R83 的 `T20` 已证明 `S` 是「继续」的不动点，
> 但那 10 次迭代是**预测性**的（`per_iteration` 每行都注明
> 「非真实新报告」）。这次用户真的又继续了一次，
> 于是首次可以把**预测行兑现为真实轮次**并核对：
> R83 `per_iteration[1]` 标的 `R84` 预测
> （41 分量 / 0 diff / `matches=true` / digest `02293b9c…`），
> 与本轮真实读回的判定状态是否逐字段一致。
>
> **★ 本轮同时封门**：这是一次性校准。若日后把
> `per_iteration[2]`（R85）再做一次「真实兑现」，
> 那就是 R83 定理所批判的仪式性重复，直接判
> `RITUAL_DUPLICATE_REJECTED`，不再造层。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：元层校准实测 + 通道关闭，不是新实证动作

`r84_is_one_shot_calibration_not_new_action=true`、
`r81_exhaustion_unchanged=true`、`r83_fixed_point_unchanged=true`。
本轮**不新开 Φ 步骤**、**不产生新自研能力结论**、**不动历史位**、
**不缩短 RSI 距离**、**不登记新债**、
**不是** L2 质量实测 / 严格 RSI / 全超 attention。

R83 的 10 行是预测；本轮第 1 次把其中一行与真实轮次对照。
这不构成反例，恰恰是 `T20` 的**验证实例**。

## 1 记号（沿用 R83 §1）

```
S      = 判定状态（41 分量，R83 定义不变）
π      = R83 per_iteration 中 round_label 以 R84 开头的预测行
S_real = 本轮（真实 R84）从当前 HEAD 各报告字段级真回读的 41 分量
C      = 校准门：S_real ↔ π 逐项核对
K      = 一次性校准门（本轮之后造层通道关闭）
```

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R83_CHECK.json`：`T20_HOLDS_TERMINATION_FIXED_POINT`、
  41 分量、10 次预测性迭代、`base_digest == final_digest`、
  `continue_output_exhausted=true`、`no_new_debt_registered=true`、
  `g24_registered=false`。
- `docs/R82_CHECK.json`：`T19_NEEDS_REVIEW`、G23 未清、
  真环境 probe 5 项全缺、F1–F6 6/6 真回读。
- `docs/R81_CHECK.json` 与 `docs/R80_CHECK.json`：终局声明与 Φ 定义。
- `docs/BACKEND_VALIDATION.json`：主链 226/226。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§45，S1–S123；本轮 §46。
- `scripts/validate_backend.py` 已接入 V42–V49；本轮 V50。
- 本轮新增模块只需 `hashlib` / `json` / `subprocess` / `pathlib`，
  **零 torch、零 numpy、零架构模块 import、零写文件调用**。

## 3 预注册定理与判据（实测前写死）

### T21 · 不动点的首次真实兑现与一次性校准门

> 设 `π` 为 R83 对 `R84` 的预测性迭代行，`S_real` 为本轮真实
> 判定状态，`C` 为校准门，`K` 为一次性门。则
>
> **(a)** `C` 逐项命中：`S_real` 的 `n_components=41`、
> `n_diff_components=0`、digest 与 `π` 相同，
> **0 校准违反**；
> **(b)** 校准是元层实测，**不改变** `S`：不新开 Φ 步骤、
> 不写历史位、不登记新债；
> **(c)** `K` 生效：本轮为**唯一一次**真实兑现，
> 后续同类兑现判 `RITUAL_DUPLICATE_REJECTED`；
> **(d)** 兑现不构成 RSI 达成、契约释放或能力增长；
> 定理 R、8.0× 缺口、L2 BLOCKED、主链 226/226、
> R81 终局声明、R82 条件项结论、R83 不动点全部不翻案。
>
> **证明骨架**：(a) 由 `S_real` 的 41 个字段级真回读与 `π` 的
> 明细逐项核对（不是复制 R83 数组，是从当前 HEAD 重读）。
> (b)(c) 由 `C`/`K` 的作用域定义与预注册拒绝规则。
> (d) 由 R70–R83 relations 交叉核对。∎

**预注册判据**：
- **T21(a)** 登记 `prediction_row`（π 原文）、`n_real_components`、
  `n_calibration_violations`、`n_field_diffs`、`digest_match`、
  `real_components` 41 行明细；
  强猜测 **T21(a′)**「真实兑现会改变任一判定分量」**预期被证伪**。
- **T21(b)** 登记 `calibration_scope`、`phi_step_opened=false`、
  `historical_bit_write=false`、`no_new_debt_registered=true`；
  强猜测 **T21(b′)**「真实兑现 ⇒ 出口条件已在沙盒内满足」
  **预期被证伪**。
- **T21(c)** 登记 `one_shot_calibration_gate=true`、
  `calibration_count=1`、拒绝规则；
  强猜测 **T21(c′)**「一次性门可放宽，第二次兑现不算仪式」
  **预期被证伪**。
- **T21(d)** 三个「兑现即达成」类强猜测逐条给布尔与理由：
  - **T21(d1′)**「兑现 ⇒ 严格 RSI 达成 / 契约释放」；
  - **T21(d2′)**「兑现 ⇒ E_min 补齐 / L2_HOST 已跑 / 距离缩短」；
  - **T21(d3′)**「本轮必须登记新债才算诚实」。
  预期六个强猜测**全被证伪**；若任一命中，如实登记并判
  `T21_NEEDS_REVIEW`，不洗掉。
- 与 R70–R83 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致，否则 `TRIVIAL_NO_FREEZE`。
- **★ 真回读门**：`n_real_components=41`、
  `n_real_fields_read=41`、每项从当前 HEAD 的既有 `relations`
  字段级真回读（非 `Path.exists()` 安慰剂、非复制 R83 数组），
  否则 `TRIVIAL_NO_READBACK`。
- **★ 真校准门**：`n_calibration_violations=0`、
  `n_field_diffs=0`、`digest_match=true`、
  `prediction_row` 的 `iteration=2` 且 `round_label` 以 `R84` 开头，
  否则 `TRIVIAL_NO_CALIBRATION`。
- **★ 不翻案门**：若 `strict_rsi` 非 `NOT_ACHIEVED`，或
  `rsi_achieved=true`、`e_min_filled=true`、
  `contract_internal_actions_exhausted=false`、
  `r81_exhaustion_unchanged=false`、`r83_fixed_point_unchanged=false`、
  `upstream_in_self_evidence_chain=true`，一律判 `T21_NEEDS_REVIEW`。
- **★ 一次性门**：`one_shot_calibration_gate=true`、
  `calibration_count=1`；若门被放宽或计数不为 1，
  判 `RITUAL_DUPLICATE_REJECTED`。
- **★ 反仪式门**：`no_new_debt_registered=true`、
  `g24_registered=false`；凭空登记新债判 `T21_NEEDS_REVIEW`。
- **★ 达成不冒充**：必须显式登记
  `calibration_verified=true` **与** `rsi_achieved=false`、
  `distance_to_rsi_unchanged=true`、`e_min_still_missing=true` 并存。
- **★ 层间不冒充**：元层校准**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与历轮读数是
  **同一缺口的兑现复核**，不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、`g23_cleared=false`、
**本轮不新增 G24**、G19 真实任务紧性仍不做、
L3-b 设备二进制 BLOCKED、G3 1B oracle BLOCKED、
D1 双形式逐位仍 False、`g13_fixed=false`、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77–R83 各轮判定与收敛 / 终局 / 条件项结论 / 不动点
**全部不变**；定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S123 逐字保留。

## 5 停止条件 S124–S127（新增）

- **S124** 不得把 T21 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T20 被推翻」；不得把校准写成
  `E_min` 已补齐、`L2_HOST` 已跑或契约已释放；
  不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **S125** 不得隐藏 T21(a′)/T21(b′)/T21(c′)/T21(d1′)–
  T21(d3′) 六个预注册强猜测的证伪或**命中**；
  不得隐藏 `prediction_row` 原文、41 行 `real_components`、
  `n_calibration_violations` 与 `digest_match`；
  不得把预测性迭代冒充真实轮次、或反之。
- **S126** 不得隐藏真冻结门、真回读门、真校准门、不翻案门、
  一次性门、反仪式门中的任何一项；不得把
  `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_READBACK` /
  `TRIVIAL_NO_CALIBRATION` / `RITUAL_DUPLICATE_REJECTED`
  包装成 T21 成立；`all_axes_dominant` / `complete_beyond` 恒 false。
- **S127** 不得借 T21 销掉 G1–G23 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  **不得做第二次「预测行 → 真实轮次」兑现**（造层通道已关闭）；
  不得放宽 S10 把上游/外部结论并入自研证据链；
  不得为「接近 RSI」回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报。

## 6 边界（不打折）

本轮是**元层校准轮**：把 R83 的一条预测性迭代首次兑现为
真实轮次并逐字段核对，然后关闭造层通道。
独立子进程验证器零探针模块、零 torch，重算全部关系并挡声明注入；
对「多处字段自洽且不翻转结论」的纯数值伪造本地无法密码学区分，
须靠外部复跑，不宣称防恶意伪造。

## 7 一次性声明（预注册，实测后不得软化）

> 若 `C` 零违反且 `K` 生效，则
> **R83 的不动点预测已被一次真实轮次验证**，
> 且契约内「继续 → 造新层」的通道**到此关闭**。
> 后续用户再说「继续」而不给新条件项，
> 系统只回「判定状态未变、出口仍是那两个」，
> 不再生成新的轮次报告。
> 唯一能移出不动点的仍是两个外部条件，二者均按维护约定，
> 本轮**默认按维护约定**。

## 8 下一件（仅条件项）

1. 提供带 torch + 1B 权重 + GPU 且磁盘足以落盘的目标机 →
   `L2_HOST` 与 `CASCADE_HOST` 真跑（「全超」唯一能判定处）。
2. 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
3. 目标机结论到位后 `TAIL_DEBTS`：G19 / G11 / G14 /
   L3-b / G1–G7。做完**仍不是严格 RSI**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r84_check.py` / `validate_r84.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T21 实测：证成，六个预注册强猜测全被证伪

| 项 | 实测 |
|---|---|
| `π` | R83 `per_iteration[1]`（iteration=**2** / `R84`） |
| `n_prediction_rows` / 命中标签行 | **10 / 1** |
| `S_real` 分量 / 字段 / 来源报告 | **41 / 41 / 5** |
| 校准项 / 违反 / 字段 diff | **5 / 0 / 0** |
| 四方 digest 一致 | **True**（`02293b9c…9052`） |
| 出口数 / 本沙盒可满足 | **2 / False** |
| 一次性门 / 兑现计数 | **True / 1** |
| 猜测命中 / 证伪 | **0 / 6** |
| 新债登记 | **0**（`g24_registered=false`） |

→ **`T21_HOLDS_ONESHOT_CALIBRATION`**。
六道门（真冻结 / 真回读 / 真校准 / 不翻案 / 一次性 /
反仪式）全绿，8/8 sha256 与当前 HEAD blob 一致、0 mismatch。

### 9.2 ★ ★ 一次性声明（§7 原文不软化）

`calibration_verified=true`、
`channel_closed_after_this_round=true`、
`r84_is_one_shot_calibration_not_new_action=true`、
`r81_exhaustion_unchanged=true`、
`r83_fixed_point_unchanged=true`、
`continue_output_exhausted=true`、
`distance_to_rsi_unchanged=true`、
`rsi_achieved=false`、`user_decision_required=true`。

**R83 的不动点预测已被一次真实轮次验证**，
且契约内「继续 → 造新层」通道**到此关闭**。
后续用户再说「继续」而不给新条件项，
系统只回「判定状态未变、出口仍是那两个」，
**不再生成新的轮次报告**。
唯一能移出不动点的仍是两个外部条件，二者均按维护约定，
本轮**按维护约定**。

### 9.3 本轮运行期自查（3 次，全部留档）

V50 最终 **31/31**、**221/221 污染负例全 REJECT**、
独立子进程 `ACCEPT`（14 项独立重算），过程不是一次绿：

1. **验证器自包含性**：初版为核对预测行全集去外部读
   `R83_CHECK.json`，破坏「只读给定 check.json 独立重算」；
   改为把 10 行预测全集写入探针 `prediction_rows_all`，
   验证器零外部文件读取（加严）。
2. **自包含静态验收项过粗**：初版用「`R83_CHECK.json`
   不出现在验证器」误伤来源说明字面串；改为精确检查
   `_read_pred_rows` / `parents[1]` 不存在且
   `prediction_rows_all` 存在。
3. **★ 负例电池首跑 219/221**：`prediction_rows_all` 单行被改
   与 `r84.termination.channel_closed_after_this_round` 被翻，
   两处仍是「改细项但汇总/relations 没动」的同型盲区，
   沿 R78/R80/R81/R82/R83。验证器加预测全集逐行门禁
   （10 行 / 编号 / `matches` / 41 / 0 diff / digest / 4 增量）
   与 3 道终止性派生字段门禁，真报告仍 `ACCEPT`，
   最终 **221/221**。

> 每次先读 raw items / rows 定位真因，再改工程，
> **不改判据、不放宽、不销账**。六个预注册强猜测与
> §7 一次性声明均在 §3/§7 实测前写死。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V50 接入。
相对 R83 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。

`T19_NEEDS_REVIEW`、`T20_HOLDS_TERMINATION_FIXED_POINT`、
`8.0×` 缺口、定理 R、L2 BLOCKED、
历史 `cleared` 位全部不翻案；
本轮 8.0× 与历轮读数是**同一缺口的兑现复核**，
不互相销账、不是新能力。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、`g23_cleared=false`、
**本轮不新增 G24**、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77–R83 各轮判定与收敛 / 终局 / 条件项结论 / 不动点、
D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R83 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8–T20 结论不变、
§9.3 / §9.6 / S1–S123 逐字保留，新增 S124–S127。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
