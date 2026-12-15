# 定理 T15：append-only 命名空间不变式（G20 收口，但 T14 不翻案）

> **R78 / 架构理论层。** 全部在 `docs/R78_CONTRACT.md` §3 **预注册**；
> 机器可判定复核见 `scripts/r78_check.py` 与 `docs/R78_CHECK.json`；
> 独立子进程重算见 `scripts/r78_verifier_entry.py`；
> 只读派生探针见 `simplcore/core/arch/key_namespace.py`。
>
> **本文不证明「自进化已运行」，不证明「L2 质量收益」，
> 不证明「全超 attention」，也不证明 RSI 可达。**
> 而且本轮最关键的结论是一个**否定**：
> **G20 收口 ≠ T14 翻案。**

---

## 0 从 R77 的「下一件」出发

R77 把 T14 判成 `T14_NEEDS_REVIEW`，因为预注册冲突门命中：
`probe_row_count` 在 R72/R73/R74 分别是 `18 / 270 / 189`，
是**同名元数据键复用**，登记为 **G20**（命名卫生债），
并留成「需维护侧 PR，不擅改历史报告」。

R78 问的是：**能否在一字不改历史报告的前提下收口 G20？**
以及一个更危险的诱惑：**收口后 T14 能不能顺势升级成 HOLDS？**

**记号**（沿用 R77 §1）

```
G      = R70–R77 八份 CHECK.json 的 relations 字段并集
κ      = canonical 映射 k → r{round}_{k}（仅作用于影子视图）
Vκ(G)  = G 在 κ 下的只读派生视图
B      = 历史 8 份 CHECK.json 的 sha256 冻结基线
D      = 债务机读账本（15 笔）
```

## T15

### 陈述

> **(a)** 构造 `Vκ(G)` **不改任何历史文件**：`B` 逐份逐字节一致；
> **(b)** `Vκ(G)` 中同名键零冲突，原 `G` 的冲突明细与 R77 登记
> **逐项一致**；
> **(c)** `κ` 单射且可逆，`decode(κ(round,k)) = (round,k)`，
> 影子视图不丢字段、不增字段；
> **(d)** **G20 收口不翻案**：规范层落地后 `T14` 仍
> `NEEDS_REVIEW`，`G77` 冲突仍登记，`D` 中
> `g20_cleared` 语义为「命名规范层已交付」而非「历史冲突被抹掉」。

### 证明骨架

**(a)** κ 只在内存中构造派生 dict，无任何写文件调用（ast 可判定）。
**(b)** 轮次前缀使跨轮同名键变成不同键；原冲突仍按 R77 原始键名回读。
**(c)** 前缀含轮次号且用可逆分隔，字段数守恒。
**(d)** 由 append-only 口径：历史报告的 `relations` 是**当时状态**，
规范层是**新层**，后者不能改写前者，故 T14 的原始判据
仍在原 `G` 上命中。∎

---

## 1 ★ T15(a′) 证伪：8/8 冻结，零 mismatch

逐份计算 `docs/R7x_CHECK.json` 的 sha256，与
**`git show HEAD:docs/<file>` 当前 HEAD blob**（不是自填常量）比对：

| 文件 | match | 文件 | match |
|---|---|---|---|
| R70 | ✓ | R74 | ✓ |
| R71 | ✓ | R75 | ✓ |
| R72 | ✓ | R76 | ✓ |
| R73 | ✓ | R77 | ✓ |

**8/8 一致，0 mismatch**。规范层是纯只读派生，
历史文件**一个字节没动**。

## 2 ★ ★ T15(b′) 证伪：620 键影子视图零冲突

| 项 | 实测 |
|---|---|
| 影子键 / (round,key) pair | **620 / 620** |
| 原始键并集 / 跨轮共享键 | **362 / 75** |
| `Vκ(G)` 同名冲突 | **0** |
| 原 `G` 冲突 | **1**（`probe_row_count` 18/189/270） |
| 与 R77 登记逐项一致 | **True**（一个不少、一个不多） |
| 8 份 relations | 全部只读加载 |

**影子视图零冲突 ≠ 历史冲突已消除**。
κ 给的是**新命名空间**，原 `G` 的那条冲突仍在，
且必须仍在 —— 这正是 S101 要挡的偷换。

## 3 ★ T15(c′) 证伪：620 组往返零失败

`kappa_encode(round, k) → kappa_decode → (round, k)` 全 620 组
**0 失败**；`kappa_injective=True`、`kappa_reversible=True`、
`field_count_conserved=True`（`n_shadow_keys == n_pairs`）。

## 4 ★ ★ (d) 不翻案：G20 收口 ≠ T14 翻案

| 项 | 值 |
|---|---|
| `g20_namespace_layer_delivered` | **True** |
| `t15d_t14_verdict` | **`T14_NEEDS_REVIEW`**（不变） |
| `conflict_still_registered` | **True** |
| `g20_historical_conflict_erased` | **False** |
| `t14_upgraded_to_holds` | **False** |
| `g20_cleared` | **False** |
| `t13_gap_factor` | **8.0** |
| `l2_real_quality_blocked` | **True** |

> **规范层是新层，不能改写历史 relations。**
> 若把 `T14` 顺势写成 `HOLDS`，或把 `probe_row_count` 从
> R72/R73/R74 报告里改名/删掉，就是把一个**真实的命名卫生问题**
> 用「结论仍 NOT_ACHIEVED」的理由洗掉 —— §3 的
> 「★ 不翻案门」明确禁止，验证器也会 `REJECT`。

### 债务机读账本 D

15 笔、**0 笔清**：
`G1 / G3 / G8 / G11 / G12 / G13 / G14 / G16 / G17 / G18 / G19 / G20 / L2 / L3-b / R75-cascade`。
G20 的语义是「命名规范层已交付；历史冲突仍如实登记，
**不是被抹掉**」—— 它仍是一笔**未清**的债，
只是现在有了可执行的规范层与可机读索引。

`8.0×` 缺口与 R69/R74/R76/R77 的读数是
**同一缺口的账本复核**，不互相销账、不是新能力。

---

## 守恒清单

R49–R77 二十九层报告结论一份不改；既有源码一行不改；
注意力文件一行不碰；`registry.py` 一行不碰；
§9.3 判定表、§9.6 对外表述、P3–P6 四项定义性不成立**一项未动**；
S1–S99 逐字保留，新增 S100–S103。

`g8/.../g20_cleared=false`、G19 真实任务紧性仍不做、
L3-b 设备二进制 BLOCKED、G3 1B oracle BLOCKED、
D1 双形式逐位仍 False、`g13_fixed=false`、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20
**全部不变**；主链报告保留 **226/226**，不虚报。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
