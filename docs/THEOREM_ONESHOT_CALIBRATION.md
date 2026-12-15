# 定理 T21：不动点的首次真实兑现与一次性校准门

> **R84 / 元层校准轮。** 全部在 `docs/R84_CONTRACT.md` §3
> **预注册**，§7 一次性声明预注册；机器复核见 `scripts/r84_check.py`
> 与 `docs/R84_CHECK.json`；独立子进程重算见
> `scripts/r84_verifier_entry.py`；只读派生探针见
> `simplcore/core/arch/one_shot_calibration.py`。
>
> **本文不证明 RSI 达成，不证明「全超 attention」，
> 不证明 L2 质量收益，不释放契约 C。**
> 本轮判定 **`T21_HOLDS_ONESHOT_CALIBRATION`**。

---

## 0 问题：预测行能不能对上真实轮次

R83 的 `T20` 证明了 `S` 是「继续」的不动点，
但那 10 次迭代是**预测性**的，每行都注明「非真实新报告」。
外部输入，于是首次可以把其中一行兑现：

```
π      = R83 per_iteration 中 round_label 以 R84 开头的行
S_real = 本轮从当前 HEAD 各报告字段级真回读的 41 个判定分量
C      = 校准门（π ↔ S_real 逐项核对）
K      = 一次性校准门
```

## T21

### 陈述

> **(a)** `C` 逐项命中，**0 校准违反**；
> **(b)** 校准不改变 `S`：不新开 Φ 步骤、不写历史位、不登记新债；
> **(c)** `K` 生效：本轮为唯一一次真实兑现；
> **(d)** 兑现不构成 RSI 达成、契约释放或能力增长。

证明骨架见契约 §3。

---

## 1 ★ ★ (a) 预测行兑现为真实轮次

`π` = R83 `per_iteration[1]`：

| 字段 | 预测值 |
|---|---|
| `iteration` | **2** |
| `round_label` | **R84（预测性判定，非真实新报告）** |
| `n_components` | 41 |
| `n_diff_components` | 0 |
| `matches` | True |
| `digest` | `02293b9c…9052` |

`S_real` 的 **41 个分量**从当前 HEAD 的
`R77/R79/R80/R81/R82` 五份报告 `relations`
**字段级独立真回读**（**非复制 R83 数组**）。

| 校准项 | 预测 | 真实 | 一致 |
|---|---|---|---|
| `n_components` | 41 | **41** | ✓ |
| `n_diff_components` | 0 | **0** | ✓ |
| `matches` | True | **True** | ✓ |
| `digest` | `02293b9c…9052` | `02293b9c…9052` | ✓ |
| `bookkeeping_increments` | 4 | **4** | ✓ |

**5 项校准 0 违反、41 字段 0 diff**，
`pi / R83 state_digest / final_digest / S_real`
**四方 digest 一致**。**T21(a′)** 0 命中被证伪。

## 2 ★ (b) 校准是元层实测

`phi_step_opened=false`、`historical_bit_write=false`、
`no_new_debt_registered=true`。两个出口仍是外部输入，
`exit_inputs_available_here=false`。
**T21(b′)** 0 命中被证伪。

## 3 ★ ★ (c) 一次性门

`one_shot_calibration_gate=true`、`calibration_count=1`、
`second_redemption_permitted=false`、
`rejection_rule=RITUAL_DUPLICATE_REJECTED`。

> 若日后再把 R83 `per_iteration` 的另一行（如 R85）
> 做成「真实兑现轮」，即仪式性重复，直接拒绝、不再造层。

**T21(c′)** 0 命中被证伪。

## 4 ★ ★ (d) 六个强猜测全被证伪

| 猜测 | 结果 |
|---|---|
| `a′` 真实兑现会改判定分量 | **证伪** |
| `b′` 兑现 ⇒ 出口已在沙盒内满足 | **证伪** |
| `c′` 一次性门可放宽 | **证伪** |
| `d1′` 兑现 ⇒ RSI 达成 / 契约释放 | **证伪** |
| `d2′` 兑现 ⇒ E_min 补齐 / L2_HOST 已跑 / 距离缩短 | **证伪** |
| `d3′` 必须登记新债才算诚实 | **证伪** |

**6/6 全部 0 命中。**

---

## 5 ★ ★ 一次性声明（§7 原文不软化）

> **R83 的不动点预测已被一次真实轮次验证**，
> 且契约内「继续 → 造新层」的通道**到此关闭**。
> 后续用户再说「继续」而不给新条件项，
> 系统只回「判定状态未变、出口仍是那两个」，
> **不再生成新的轮次报告**。

| 项 | 值 |
|---|---|
| `calibration_verified` | **True** |
| `channel_closed_after_this_round` | **True** |
| `r84_is_one_shot_calibration_not_new_action` | **True** |
| `r81_exhaustion_unchanged` | **True** |
| `r83_fixed_point_unchanged` | **True** |
| `continue_output_exhausted` | **True** |
| `no_new_debt_registered` / `g24_registered` | **True / False** |
| `distance_to_rsi_unchanged` | **True** |
| `rsi_achieved` | **False**（即 `rsi_achieved=False`） |
| `user_decision_required` | **True** |

唯一能移出不动点的仍是两个外部条件，均按维护约定，
本轮**按维护约定**。

---

## 守恒清单

R49–R83 三十五层报告结论一份不改；既有源码一行不改；
注意力文件一行不碰；`registry.py` 一行不碰；
§9.3 判定表、§9.6 对外表述、P3–P6 四项定义性不成立**一项未动**；
S1–S123 逐字保留，新增 S124–S127。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、`g23_cleared=false`、
G19 真实任务紧性仍不做、L3-b / G3 1B oracle /
**L2 真实质量轴仍 BLOCKED**、R75 级联真跑仍
`BLOCKED_MISSING_TORCH`、R77–R83 各轮判定与
收敛 / 终局 / 条件项结论 / 不动点**全部不变**；
主链报告保留 **226/226**，不虚报。
8.0× 缺口与历轮读数是**同一缺口的兑现复核**，不互相销账。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
