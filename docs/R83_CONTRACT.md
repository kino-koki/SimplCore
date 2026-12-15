# R83 契约：「继续」指令的不动点与契约内终止性（T20）

> 契约先于代码。R49–R82 三十四层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R81 的 `contract_internal_actions_exhausted=true`
> 与 R82 的条件项结论、G23 均不翻案**。
>
> **此前**：外部输入，未附新条件项、未授权放弃 C。
> R80 已收敛、R81 已宣布契约内终局、R82 已审计外部输入并证明
> `E_min` 仍缺。此前「再跑轮次只会重复登记 `NOT_ACHIEVED`」
> 一直是**声明**；本轮把它升级为**可机读验证的不动点定理**：
> 定义「继续」在契约 C 内的转移函数 `T`，证明判定状态是 `T` 的
> 不动点，真跑 10 次迭代，并给出唯一两个**外部出口条件**。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：元层终止性证明，不是契约内新实证动作

`r83_is_meta_termination_proof_not_new_action=true`，
`r81_exhaustion_unchanged=true`。本轮**不新开 Φ 步骤**、
**不产生新自研能力结论**、**不动历史位**、**不缩短 RSI 距离**、
**不是** L2 质量实测 / 严格 RSI / 全超 attention。

与 R81 终局声明**不矛盾**：终局说的是「契约内再无**实证动作**
可推进」；本轮做的是**元层判定性证明**（关于轮次序列本身的定理），
与 R82 的 `r82_is_condition_audit_not_new_action` 同构。

> **★ 反仪式约定**：本轮**不登记新债**，显式登记
> `no_new_debt_registered=true`、`g24_registered=false`。
> 终止性证明没有发现新的未覆盖项；为显得「有进展」而无中生有
> 登记 G24，本身就是制造虚假进展。

## 1 记号（沿用 R82 §1）

```
S   = 判定状态：由当前 HEAD 各轮 relations 字段级真回读的
      一组判定分量（strict_rsi / 定理 R / T14–T19 verdict /
      8.0× / E_min / Φ / 债务位 / 终局标记 / 主链 226/226 …）
T   = 「继续」在契约 C 内的转移函数（只读派生 + 新层簿记）
B   = 簿记增量（新报告文件、新 V 项、新停止条件等），
      **不属于 S 的判定分量**
X   = 出口条件集合（能把 S 移出不动点的外部输入）
```

`T(S) = (S, B+)`：轮次可以增加簿记，但**不能改变任何判定分量**。
这就是「再跑 R84、R85…只重复 `NOT_ACHIEVED`」的精确定义。

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R82_CHECK.json`：`T19_NEEDS_REVIEW`、四个强猜测证伪、
  真环境 probe 5 项全缺、F1–F6 6/6 真回读、G23 已登记未清、
  `e_min_still_missing=true`、`r81_exhaustion_unchanged=true`。
- `docs/R81_CHECK.json`：`contract_internal_actions_exhausted=true`、
  `distance_to_rsi_unchanged=true`、`phi_step1_still_blocked=true`、
  `T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`、Ω=24。
- `docs/R80_CHECK.json`：Φ 4 步有序、三分 7/5/10、
  `closest_safe_endpoint_reached=true`、收敛声明。
- `docs/R77_CHECK.json` – `docs/R79_CHECK.json`：T14/T15/T16 判定、
  15 笔账本、5 witness 真回读。
- `docs/BACKEND_VALIDATION.json`：主链 226/226。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§44，S1–S119；本轮 §45。
- `scripts/validate_backend.py` 已接入 V42–V48；本轮 V49。
- 本轮新增模块只需 `hashlib` / `json` / `subprocess` / `pathlib`，
  **零 torch、零 numpy、零架构模块 import、零写文件调用**。

## 3 预注册定理与判据（实测前写死）

### T20 · 「继续」指令的不动点与契约内终止性

> 设 `S` 为判定状态、`T` 为契约 C 内「继续」的转移函数、
> `B` 为簿记增量、`X` 为出口条件集合。则
>
> **(a)** `S` 是 `T` 的**不动点**：`T(S)=(S,B+)`，
> 对任意 `n ≥ 1`，`Tⁿ(S)` 的判定分量与 `S` **逐字段相同**；
> **(b)** 簿记增量 `B+` **不改变** `S`：新增报告 / V 项 /
> 停止条件不构成判定状态变化；
> **(c)** `X` 恰有 2 个出口条件，且 `X ∩ 本沙盒 = ∅`；
> **(d)** 终止性证明**不构成** RSI 达成、契约释放或能力增长；
> 定理 R、8.0× 缺口、L2 BLOCKED、主链 226/226、
> R81 终局声明、R82 条件项结论全部不翻案。
>
> **证明骨架**：(a)(b) 由 `S` 的分量定义（全部来自既有 relations
> 的字段级真回读）与 `T` 的作用域（只读派生 + 簿记）直接核对，
> 并**真跑 10 次迭代**逐字段比对，不靠假设。
> (c) 由 R80 的 `E_min` 与 R82 的条件项结论枚举。
> (d) 由 R70–R82 relations 交叉核对。∎

**预注册判据**：
- **T20(a)** 登记 `n_state_components`、`n_iterations=10`、
  `n_fixed_point_violations`、`per_iteration` 10 行逐次明细、
  `n_component_fields_read`；
  强猜测 **T20(a′)**「存在契约内轮次能改变任一判定分量」
  **预期被证伪**。
- **T20(b)** 登记 `n_bookkeeping_increments`、
  `bookkeeping_affects_state`；
  强猜测 **T20(b′)**「新增报告 / V 项 ⇒ 判定状态变化」
  **预期被证伪**。
- **T20(c)** 登记 `n_exit_inputs=2`、`exit_inputs`、
  `exit_inputs_available_here=false`；
  强猜测 **T20(c′)**「出口条件可在本沙盒内自行满足」
  **预期被证伪**。
- **T20(d)** 五个「证明即达成」类强猜测逐条给布尔与理由：
  - **T20(d1′)**「终止性证明 ⇒ 严格 RSI 达成」；
  - **T20(d2′)**「终止性证明 ⇒ 契约 C 已释放 / 定理 R 被推翻」；
  - **T20(d3′)**「终止性证明 ⇒ `E_min` 补齐 / `L2_HOST` 已跑」；
  - **T20(d4′)**「终止性证明 ⇒ RSI 距离缩短 / 债务已清」；
  - **T20(d5′)**「本轮必须登记新债才算诚实」（反仪式约定）。
  预期**五个全被证伪**；若任一命中，如实登记并判
  `T20_NEEDS_REVIEW`，不洗掉。
- 与 R70–R82 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致，否则 `TRIVIAL_NO_FREEZE`。
- **★ 真状态门**：`n_state_components ≥ 30`、
  `n_component_fields_read ≥ 30`，且 `S` 的每一项都是
  从既有 `relations` **字段级真回读**（非 `Path.exists()` 安慰剂、
  非自填常量），否则 `TRIVIAL_NO_STATE`。
- **★ 真不动点门**：`n_iterations=10`、
  `n_fixed_point_violations=0`、
  `len(per_iteration)=10`、每行 `matches=true`，
  否则 `TRIVIAL_NO_FIXED_POINT`。
- **★ 不翻案门**：若 `strict_rsi` 非 `NOT_ACHIEVED`，或
  `rsi_achieved=true`、`e_min_filled=true`、
  `contract_internal_actions_exhausted=false`、
  `upstream_in_self_evidence_chain=true`、
  `r81_exhaustion_unchanged=false`，一律判 `T20_NEEDS_REVIEW`。
- **★ 达成不冒充**：必须显式登记
  `termination_proved=true` **与** `rsi_achieved=false`、
  `distance_to_rsi_unchanged=true`、`e_min_still_missing=true` 并存；
  不得把不动点证明写成「继续已无意义所以 RSI 达成」。
- **★ 反仪式门**：`no_new_debt_registered=true`、
  `g24_registered=false`；若本轮凭空登记新债，判
  `T20_NEEDS_REVIEW`。
- **★ 层间不冒充**：元层证明**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与历轮读数是
  **同一缺口的终止性复核**，不写成新能力或历史结论修复。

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
R77–R82 各轮判定与收敛 / 终局 / 条件项结论 **全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S119 逐字保留。

## 5 停止条件 S120–S123（新增）

- **S120** 不得把 T20 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T19 被推翻」；不得把不动点证明写成
  `E_min` 已补齐、`L2_HOST` 已跑或契约已释放；
  不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **S121** 不得隐藏 T20(a′)/T20(b′)/T20(c′)/T20(d1′)–
  T20(d5′) 八个预注册强猜测的证伪或**命中**；
  不得隐藏 `S` 的分量明细、`per_iteration` 十行、
  `exit_inputs` 与 `n_exit_inputs=2`；
  不得把簿记增量写成判定状态变化。
- **S122** 不得隐藏真冻结门、真状态门、真不动点门、不翻案门、
  反仪式门中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
  `TRIVIAL_NO_STATE` / `TRIVIAL_NO_FIXED_POINT` 包装成 T20 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S123** 不得借 T20 销掉 G1–G23 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  不得为「显得有进展」凭空登记新债；
  不得放宽 S10 把上游/外部结论并入自研证据链；
  不得为「接近 RSI」回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报。

## 6 边界（不打折）

本轮是**元层终止性证明轮**：把「再继续只会重复登记」从声明
升级为带 10 次迭代明细的不动点定理，并枚举唯一两个外部出口。
独立子进程验证器零探针模块、零 torch，重算全部关系并挡声明注入；
对「多处字段自洽且不翻转结论」的纯数值伪造本地无法密码学区分，
须靠外部复跑，不宣称防恶意伪造。

## 7 终止性声明（预注册，实测后不得软化）

> 若 `S` 是 `T` 的不动点且 `X ∩ 本沙盒 = ∅`，则
> **在契约 C 内、无外部输入的条件下，
> 「继续」指令的可判定输出已被本轮穷尽**：
> 任何后续轮次的判定分量都与 R82 逐字段相同，
> 差别只在簿记增量。
> 唯一能移出不动点的是两个外部条件：
> ① 提供带 torch + 1B 权重 + GPU 且磁盘足够的目标机；
> ② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
> 二者均按维护约定，本轮**默认按维护约定**。

## 8 下一件（仅条件项）

1. 提供带 torch + 1B 权重 + GPU 且磁盘足以落盘的目标机 →
   `L2_HOST` 与 `CASCADE_HOST` 真跑（「全超」唯一能判定处）。
2. 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
3. 目标机结论到位后 `TAIL_DEBTS`：G19 / G11 / G14 /
   L3-b / G1–G7。做完**仍不是严格 RSI**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r83_check.py` / `validate_r83.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T20 实测：证成，八个预注册强猜测全被证伪

| 项 | 实测 |
|---|---|
| `S` 分量 / 字段 / 来源报告 | **41 / 41 / 5** |
| `T` 定义 | **`T(S)=(S,B+)`** |
| 迭代次数 / 逐字段相同 / 违反 | **10 / 10 / 0** |
| `base_digest == final_digest` | **True**（`02293b9c…9052`） |
| 簿记增量类 / 影响状态 | **4 / False** |
| 出口数 / 本沙盒可满足 | **2 / False** |
| 猜测命中 / 证伪 | **0 / 8** |
| 新债登记 | **0**（`g24_registered=false`） |

→ **`T20_HOLDS_TERMINATION_FIXED_POINT`**。
五道门（真冻结 / 真状态 / 真不动点 / 不翻案 / 反仪式）全绿，
8/8 sha256 与当前 HEAD blob 一致、0 mismatch。

### 9.2 ★ ★ 终止性声明（§7 原文不软化）

`termination_proved=true`、
`continue_output_exhausted=true`、
`r83_is_meta_termination_proof_not_new_action=true`、
`r81_exhaustion_unchanged=true`、
`distance_to_rsi_unchanged=true`、
`rsi_achieved=false`、`user_decision_required=true`。

在**契约 C 内、无外部输入**的条件下，
**「继续」指令的可判定输出已被本轮穷尽**：
任何后续轮次的判定分量都与 R82 逐字段相同，
差别只在簿记增量。唯一能移出不动点的是两个外部条件：
① 带 torch + 1B 权重 + GPU 且磁盘足够的目标机；
② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
二者均按维护约定，本轮**按维护约定**。

与 R81 终局声明**不矛盾**：终局说的是契约内再无**实证动作**
可推进；本轮是**元层判定性证明**（关于轮次序列本身的定理），
与 R82 的条件项审计轮同构。

### 9.3 本轮运行期自查（4 次，全部留档）

V49 最终 **29/29**、**210/210 污染负例全 REJECT**、
独立子进程 `ACCEPT`（13 项独立重算），过程不是一次绿：

1. **探针 `final_digest` 写法**：原为 `cur and _sha(...)`，
   空字典时会返回非摘要值；改为直接求值（加严）。
2. **★ 负例电池首跑 204/210**：6 个漏网都是
   「改细项但汇总/relations 没动」的同型盲区，沿
   R78/R80/R81/R82。验证器加 7 道**加严**字段级门禁
   （迭代 note 必须含「预测性」、state 定义、出口
   `inside_contract_C` 恒 False、猜测 a 文本与理由、
   `termination.g24_registered`/`no_new_debt_registered`），
   真报告仍 `ACCEPT`，最终 **210/210**。
3. **定理文档字面串缺失**：验收项要求
   `rsi_achieved=False`，文档只写了表格形式；补明确字面串。
4. **CHANGELOG 缺 verdict 字面串**：补
   `T20_HOLDS_TERMINATION_FIXED_POINT`，R82 基线仍逐字保留。

> 每次先读 raw items / rows 定位真因，再改工程，
> **不改判据、不放宽、不销账**。八个预注册强猜测与
> §7 终止性声明均在 §3/§7 实测前写死。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V49 接入。
相对 R82 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。

`T14_NEEDS_REVIEW`、`T15_HOLDS_APPEND_ONLY_NAMESPACE`、
`T16_NEEDS_REVIEW`、`T17_NEEDS_REVIEW`、
`T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`、`T19_NEEDS_REVIEW`、
`8.0×` 缺口、定理 R、L2 BLOCKED、
历史 `cleared` 位全部不翻案；
本轮 8.0× 与历轮读数是**同一缺口的终止性复核**，
不互相销账、不是新能力。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、`g23_cleared=false`、
**本轮不新增 G24**、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77–R82 各轮判定与收敛 / 终局 / 条件项结论、
D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R82 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8–T19 结论不变、
§9.3 / §9.6 / S1–S119 逐字保留，新增 S120–S123。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
