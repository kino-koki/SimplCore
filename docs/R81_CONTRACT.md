# R81 契约：证据—状态同步视图（T18）、覆盖补视图与契约内终局

> 契约先于代码。R49–R80 三十二层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R77 的 `T14_NEEDS_REVIEW`、
> R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`、
> R80 的 `T17_NEEDS_REVIEW` 与收敛声明均不翻案**。
>
> **此前**：R80 收敛后外部输入。
> R80 已把「直到真正 RSI」归约成条件问题，并给出最快安全路径
> Φ（4 步）与 `E_min`（缺 4 项）。本轮执行 Φ 中**唯一不依赖
> `E_min` 的实证动作**：第 3 步 `G21_SYNC`（证据—状态同步视图），
> 并在新层给出含 G21/G22 的**覆盖补视图**。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：把契约内能做的做完，然后彻底收敛

本轮**不是**新理论能力、**不是** L2 质量实测、
**不是**严格 RSI、**不是**全超 attention。
它把 R80 留下「维护侧在新层登记 witness→status 同步视图」
真正落地，并如实回答：**做完之后契约内还有没有可推进项**。

答案是**没有**：Φ 剩余首项 `L2_HOST` 及其后的 `CASCADE_HOST`
需要 `E_min`，`TAIL_DEBTS` 需先有目标机结论作口径基准。
本轮 `contract_internal_actions_exhausted=true`，
`user_decision_required` 仍为 True，**按维护约定**。

## 1 记号（沿用 R80 §1）

```
D      = R78 账本 15 笔；G21 / G22 为 R79/R80 登记的新债
W(d)   = R79 的 5 个 witness 真回读（9 字段）
E(d)   = evidence_present；S(d) = 历史 ledger_cleared
V      = 影子同步视图：V(d) = E(d)（新层，只读派生）
H      = 历史账本 S(d) 位（一个字节不改）
Ω      = 覆盖补视图：R80 三分 22 项 + G21 + G22
Φ      = R80 最快安全路径（4 步有序，定义不变）
E_min  = torch / 1B 权重 / GPU / 目标机
```

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R79_CHECK.json`：5 witness / 9 字段真回读、
  5 笔不同步、`n_cleared_in_history=0`、`unsynced_ids`。
- `docs/R80_CHECK.json`：三分 7/5/10、`n_uncovered=1`、
  `uncovered=['G21']`、Φ 4 步、`E_min` 4 项、
  `closest_safe_endpoint_reached=true`、`rsi_achieved=false`、
  `user_decision_required=true`、G22 已登记未清。
- `docs/R78_CHECK.json`：`t15d_t14_verdict=T14_NEEDS_REVIEW`、
  15 笔债务 0 清、620 键影子视图。
- `docs/BACKEND_VALIDATION.json`：主链 226/226。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§42，S1–S111；本轮 §43。
- `scripts/validate_backend.py` 已接入 V42–V46；本轮 V47。
- 本轮新增模块只需 `hashlib` / `json` / `pathlib`，
  **零 torch、零 numpy、零架构模块 import、零写文件调用**。

## 3 预注册定理与判据（实测前写死）

### T18 · 影子同步视图不变式与契约内终局

> 设 `V` 为 `V(d)=E(d)` 的只读影子同步视图，`H` 为历史账本位，
> `Ω` 为覆盖补视图，`Φ`/`E_min` 为 R80 最快安全路径与其缺失环境。则
>
> **(a)** `V` 与 5 个 witness 的 `E(d)` **逐项一致**，
> 影子视图内 `syn_V(d) = (V(d) == E(d))` 5/5 为真；
> **(b)** `H` 一个字节不动：`n_historical_bits_modified=0`，
> 且 `V` 与 `H` 的 5 处差异**如实并列登记**，不抹掉；
> **(c)** `Ω` 覆盖 R80 三分的 22 项 + G21 + G22 = **24 项**，
> 无重叠、无遗漏，但 `Φ` 定义、`T17_NEEDS_REVIEW`、
> R80 预注册三分的 `7/5/10` **一字不改**；
> **(d)** **契约内终局**：`Φ` 第 3 步 `G21_SYNC` 落地后，
> 剩余首项仍需 `E_min`，`contract_internal_actions_exhausted=true`；
> 同步视图交付**不缩短 RSI 距离**、**不清 G21/G22**、
> **不使严格 RSI 达成**；定理 R、8.0× 缺口、L2 BLOCKED、
> 主链 226/226 全部不翻案。
>
> **证明骨架**：(a) V 由 E 直接派生，逐项回读核对。
> (b) 纯只读派生，无任何写调用；差异由集合并列。
> (c) 补视图是新层集合，不改原三分。
> (d) 由 R80 的 Φ 有序性与 `E_min` 缺失直接核对：
> step1/step2 需 torch，step4 需目标机结论作基准，
> 唯一 stdlib 可做的 step3 已落地。∎

**预注册判据**：
- **T18(a)** 登记 `n_sync_rows`、`n_syn_in_shadow`、
  `n_shadow_mismatch`、`n_evidence_present`；
  强猜测 **T18(a′)**「影子视图与证据回读不一致」
  **预期被证伪**。
- **T18(b)** 逐项核对历史 `cleared` 位与当前 HEAD blob
  一致、登记 `n_historical_bits_modified`、
  `n_shadow_vs_history_diffs`、`diff_ids`；
  强猜测 **T18(b′)**「为修同步性改了历史位」**预期被证伪**。
- **T18(c)** 登记 `n_omega`、`n_omega_overlap`、
  `n_omega_missing`、`n_new_debts_in_omega`；
  强猜测 **T18(c′)**「补视图改写了 R80 预注册三分」
  **预期被证伪**。
- **T18(d)** 三个「交付即达成」类强猜测逐条证伪：
  - **T18(d1′)**「同步视图交付 ⇒ G21/G22 已清」；
  - **T18(d2′)**「同步视图交付 ⇒ RSI 距离缩短 / `L2_HOST` 不再阻塞」；
  - **T18(d3′)**「同步视图交付 ⇒ 严格 RSI 达成或契约已释放」。
  预期**三个全被证伪**；若任一命中，
  如实登记并判 `T18_NEEDS_REVIEW`，不洗掉。
- 与 R70–R80 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致（沿用 R78–R80 口径），
  否则判 `TRIVIAL_NO_FREEZE`。
- **★ 真同步门**：`n_sync_rows=5`、`n_fields_read=9`、
  `n_syn_in_shadow=5`、`n_historical_bits_modified=0`，
  否则 `TRIVIAL_NO_SYNC`。
- **★ 真补视图门**：`n_omega=24`、`n_omega_overlap=0`、
  `n_omega_missing=0`、`n_new_debts_in_omega=2`，
  且 `preregistered_partition_unchanged=true`，
  否则 `TRIVIAL_NO_COVERAGE`。
- **★ 不翻案门**：若 `strict_rsi` 非 `NOT_ACHIEVED`，
  或 `theorem_r_overturned=true`、`rsi_achieved=true`、
  `g21_cleared=true`、`g22_cleared=true`，
  或 `t17_verdict` 被改成 `T17_HOLDS_RSI_APPROACH_BOUNDARY`，
  一律判 `T18_NEEDS_REVIEW`。
- **★ 达成不冒充**：必须显式登记
  `g21_sync_layer_delivered=true` 与
  `g21_cleared=false`、`g22_cleared=false`、
  `rsi_achieved=false`、`distance_to_rsi_unchanged=true` 并存；
  不得把 Φ 第 3 步落地写成 Φ 已走完或 E_min 已补齐。
- **★ 顺序不冒充**：`phi_definition_unchanged=true`、
  `step3_executed_early=true`（不依赖 E_min 的项提前执行，
  不改变 Φ 的最短性与有序性）、
  `phi_step1_still_blocked=true`，不得写成 Φ 顺序被改写。
- **★ 层间不冒充**：同步视图**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与历轮读数是
  **同一缺口的终局复核**，不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、G19 真实任务紧性仍不做、
L3-b 设备二进制 BLOCKED、G3 1B oracle BLOCKED、
D1 双形式逐位仍 False、`g13_fixed=false`、
`r69_g13_landed=false`、R75 级联真跑仍
`BLOCKED_MISSING_TORCH`、R76 三个预注册证伪、
R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
与 G21、R80 的 `T17_NEEDS_REVIEW` 与收敛声明 **全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S111 逐字保留。

## 5 停止条件 S112–S115（新增）

- **S112** 不得把 T18 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T17 被推翻」；不得把同步视图交付写成
  G21/G22 已清、Φ 已走完或契约已释放；不得隐藏 B8 仍是
  opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **S113** 不得隐藏 T18(a′)/T18(b′)/T18(c′)/T18(d1′)/
  T18(d2′)/T18(d3′) 六个预注册强猜测的证伪或命中；
  不得隐藏 `diff_ids` 五处影子—历史差异明细；
  不得把「影子视图内同步」写成「历史账本已同步」。
- **S114** 不得隐藏真冻结门、真同步门、真补视图门、不翻案门
  中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
  `TRIVIAL_NO_SYNC` / `TRIVIAL_NO_COVERAGE` 包装成 T18 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S115** 不得借 T18 销掉 G1–G22 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  不得为「接近 RSI」回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报；
  上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**契约内终局轮**：把 Φ 中唯一不依赖 `E_min` 的实证
动作做完，并如实登记「契约内已无可推进项」。
独立子进程验证器零探针模块、零 torch，重算全部关系并挡
声明注入；对「多处字段自洽且不翻转结论」的纯数值伪造
本地无法密码学区分，须靠外部复跑，不宣称防恶意伪造。

## 7 契约内终局声明（预注册，实测后不得软化）

> 在**不放弃契约 C**、且**不假装达成**的安全口径下，
> 本轮把 Φ 第 3 步落地后，契约内**再无实证动作可推进**：
> `contract_internal_actions_exhausted=true`。
> 剩余全部是 `E_min` 条件问题（torch + 1B 权重 + GPU +
> 目标机）或需用户显式授权放弃 C 换问题。
> 二者均按维护约定，本轮**默认按维护约定**。

## 8 下一件（仅条件项）

1. 提供带 torch + 1B 权重 + GPU 的目标机 →
   `L2_HOST` 与 `CASCADE_HOST` 真跑（「全超」唯一能判定处）。
2. 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
3. 目标机结论到位后 `TAIL_DEBTS`：G19 / G11 / G14 /
   L3-b / G1–G7。做完**仍不是严格 RSI**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r81_check.py` / `validate_r81.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T18 实测：成立，六个预注册强猜测全被证伪

| 项 | 实测 |
|---|---|
| `V(d)=E(d)` 影子行 / 字段 | **5 / 9** |
| 影子内同步 / 失配 | **5 / 0** |
| 影子—历史差异 / `diff_ids` | **5** / `G13,G16,G17,G18,G20` |
| 历史位改动 / 历史已 cleared | **0 / 0** |
| `Ω` / 基项 / 新债 / 重叠 / 遗漏 | **24 / 22 / 2 / 0 / 0** |
| 预注册三分不变 / T17 判定 | **True / `T17_NEEDS_REVIEW`** |
| 六个强猜测命中数 | **0** |

→ **`T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`**。
T18(a′)/T18(b′)/T18(c′) 与 d1′/d2′/d3′
**全部 0 命中被证伪**，四道门全绿、8/8 冻结零 mismatch。

### 9.2 ★ ★ 影子内同步 ≠ 历史账本已同步

5 行 `shadow_status=True / historical_status=False`
**全部并列登记**，历史 15 个 cleared 位一个字节没动。
V 是**新层**，H 是历史位；两者并列，不互相覆盖。
Ω=24 是**新层集合**，不是对 R80 预注册三分 `7/5/10`
或 `T17_NEEDS_REVIEW` 的改写 —— `partition_widened_to_pass=false`、
`g21_sneaked_into_p_mnt=false` 钉死。

### 9.3 ★ ★ 契约内终局（§7 原文不软化）

| 项 | 值 |
|---|---|
| `phi_definition_unchanged` | **True** |
| `step3_executed_early` | **True**（不依赖 E_min，不改写 Φ 顺序） |
| `phi_step1_still_blocked` | **True** |
| `e_min_still_missing` | **True**（4 项） |
| `contract_internal_actions_exhausted` | **True** |
| `distance_to_rsi_unchanged` | **True** |
| `user_decision_required` | **True** |
| `closest_safe_endpoint_reached` / `rsi_achieved` | **True / False** |

step1/2 需 torch + 目标机，step4 需目标机结论作口径基准；
唯一 stdlib 可做的 step3 已落地 ⇒ **契约内再无实证动作可推进**。
再往前只剩两个条件，均按维护约定：① 带 torch + 1B 权重 +
GPU 的目标机；② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
本轮**按维护约定**。

### 9.4 本轮运行期自查（3 次，全部留档）

V47 最终 **28/28**、**167/167 污染负例全 REJECT**、独立子进程
`ACCEPT`（19 项独立重算），过程不是一次绿：

1. **★ 负例电池首跑 165/167**：2 个漏网都是
   「改 `coverage.g21_cleared` / `g22_cleared` 但汇总与
   relations 没动」—— 沿 R78/R80 同型盲区。
   验证器加 4 道**加严**字段级门禁（coverage 两个债位恒 False
   且与 relations 一致），真报告仍 `ACCEPT`，最终 **167/167**。
2. **定理文档字面串缺失**：验收项要求
   `T18_HOLDS_SYNC_VIEW_WITH_ENDGAME` 与
   `rsi_achieved=False` 字面串，文档只写了表格形式；
   补明确字面串，不改验收判据。
3. **CHANGELOG 缺 verdict 字面串**：补
   `T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`，R80 基线仍逐字保留。

> 每次先读 raw items / rows 定位真因，再改工程，
> **不改判据、不放宽、不销账**。六个预注册强猜测与
> §7 终局声明均在 §3/§7 实测前写死。

### 9.5 守恒与最终验收

主链报告保留 **226/226**，不虚报；V47 接入。
相对 R80 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。
8/8 sha256 与当前 HEAD blob 一致、0 mismatch。

`T14_NEEDS_REVIEW`、`T15_HOLDS_APPEND_ONLY_NAMESPACE`、
`T16_NEEDS_REVIEW`、`T17_NEEDS_REVIEW`、`8.0×` 缺口、
定理 R、L2 BLOCKED、历史 `cleared` 位全部不翻案；
本轮 8.0× 与历轮读数是**同一缺口的终局复核**，
不互相销账、不是新能力。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
与 G21、R80 的 `T17_NEEDS_REVIEW` 与收敛声明、
D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R80 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8/T9/T10/T11/T12/T13/T14/T15/T16/T17
结论不变、§9.3 / §9.6 / S1–S111 逐字保留，新增 S112–S115。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
