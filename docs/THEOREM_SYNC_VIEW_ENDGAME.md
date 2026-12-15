# 定理 T18：影子同步视图不变式与契约内终局

> **R81 / 契约内终局轮。** 全部在 `docs/R81_CONTRACT.md` §3
> **预注册**，§7 终局声明预注册；机器复核见 `scripts/r81_check.py`
> 与 `docs/R81_CHECK.json`；独立子进程重算见
> `scripts/r81_verifier_entry.py`；只读派生探针见
> `simplcore/core/arch/sync_view.py`。
>
> **本文不证明 RSI 达成，不证明「全超 attention」，
> 不证明 L2 质量收益，不释放契约 C。**
> 本轮判定 **`T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`**：交付 Φ 第 3 步，
> 并声明**契约内再无可推进项**（`rsi_achieved=False`）。

---

## 0 从 R80 的收敛继续

R80 给出最快安全路径
**Φ = `L2_HOST → CASCADE_HOST → G21_SYNC → TAIL_DEBTS`**
与 `E_min`（torch / 1B 权重 / GPU / 目标机 4 项全缺）。
外部输入。本轮执行 Φ 中**唯一不依赖 `E_min` 的实证动作**
—— 第 3 步 `G21_SYNC`，并给出覆盖补视图。

**记号**

```
W(d)  = R79 的 5 个 witness 真回读（9 字段）
E(d)  = evidence_present；H(d) = 历史 ledger_cleared
V     = 影子同步视图：V(d) = E(d)（新层只读派生）
Ω     = 覆盖补视图 = R80 三分 22 项 + G21 + G22
```

## T18

### 陈述

> **(a)** `V` 与 5 个 witness 的 `E(d)` 逐项一致，
> 影子内 `syn_V(d)` 5/5 为真；
> **(b)** `H` 一个字节不动，5 处 `V` 与 `H` 的差异如实并列登记；
> **(c)** `Ω` 覆盖 24 项、无重叠无遗漏，但 R80 预注册三分
> `7/5/10` 与 `T17_NEEDS_REVIEW` 一字不改；
> **(d)** step3 落地后 `contract_internal_actions_exhausted=true`，
> 同步视图交付**不缩短 RSI 距离**、**不清 G21/G22**、
> **不使严格 RSI 达成**。

证明骨架见契约 §3。

---

## 1 ★ (a) 影子同步视图：5/5 同步

| 债 | 真回读证据 | E | V | H | syn_V | V≠H |
|---|---|---|---|---|---|---|
| G13 | `R66_G13_CHAIN_REPRO` / `n_fail=11` | T | T | F | ✓ | ✓ |
| G16 | `g18_row_count=36` / `G18_BOTH_FALSIFIED…` | T | T | F | ✓ | ✓ |
| G17 | `t12a_bound_is_tight` / `gap=8.0` | T | T | F | ✓ | ✓ |
| G18 | `nonlinear_readout_trainable=False` | T | T | F | ✓ | ✓ |
| G20 | `g20_namespace_layer_delivered` / `..._erased` | T | T | F | ✓ | ✓ |

**5 行 / 9 字段**，影子内 `n_syn_in_shadow=5`、
`n_shadow_mismatch=0`。**T18(a′)** 0 命中被证伪。

## 2 ★ ★ (b) 影子内同步 ≠ 历史账本已同步

`n_shadow_vs_history_diffs=5`，
`diff_ids = G13/G16/G17/G18/G20` **全部并列登记**；
`n_historical_bits_modified=0`、
`historical_ledger_cleared_true=0`。

> **不放宽、不回头改旧账。**
> V 是**新层**，H 是历史位；两者并列，不互相覆盖。
> 这正是 R78「G20 收口 ≠ T14 翻案」与
> R79「不回头改任何历史 cleared 位」的延续。

**T18(b′)** 0 命中被证伪。

## 3 ★ (c) 覆盖补视图 Ω = 24

`Ω = R80 三分 22 项 + G21 + G22`，
**0 重叠、0 遗漏**；`preregistered_partition_unchanged=true`，
`T17_NEEDS_REVIEW` 不变，`partition_widened_to_pass=false`、
`g21_sneaked_into_p_mnt=false`。
**Ω 是新层集合，不是对 R80 预注册三分的改写**。

**T18(c′)** 0 命中被证伪。

## 4 ★ ★ (d) 三个「交付即达成」强猜测全证伪

| 猜测 | 结果 |
|---|---|
| `d1′` 同步视图 ⇒ G21/G22 已清 | **证伪**（两者仍 False） |
| `d2′` ⇒ RSI 距离缩短 / `L2_HOST` 不再阻塞 | **证伪**（E_min 仍缺、L2 BLOCKED） |
| `d3′` ⇒ 严格 RSI 达成 / 契约已释放 | **证伪**（`NOT_ACHIEVED`、C 未释放） |

---

## 5 ★ ★ 契约内终局

| 项 | 值 |
|---|---|
| `phi_definition_unchanged` | **True** |
| `step3_executed_early` | **True**（不依赖 E_min，不改写 Φ 顺序） |
| `phi_step1_still_blocked` | **True** |
| `e_min_still_missing` | **True**（4 项） |
| `contract_internal_actions_exhausted` | **True** |
| `distance_to_rsi_unchanged` | **True** |
| `user_decision_required` | **True** |
| `closest_safe_endpoint_reached` | **True** |
| `rsi_achieved` | **False** |

step1/step2 需 torch + 目标机，step4 需目标机结论作口径基准；
唯一 stdlib 可做的 step3 已落地。
**契约内再无实证动作可推进**。再往前只剩两个条件，
均按维护约定：① 带 torch + 1B 权重 + GPU 的目标机；
② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
本轮**按维护约定**。

---

## 守恒清单

R49–R80 三十二层报告结论一份不改；既有源码一行不改；
注意力文件一行不碰；`registry.py` 一行不碰；
§9.3 判定表、§9.6 对外表述、P3–P6 四项定义性不成立**一项未动**；
S1–S111 逐字保留，新增 S112–S115。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴仍 BLOCKED**、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
与 G21、R80 的 `T17_NEEDS_REVIEW` 与收敛声明**全部不变**；
主链报告保留 **226/226**，不虚报。
8.0× 缺口与历轮读数是**同一缺口的终局复核**，不互相销账。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
