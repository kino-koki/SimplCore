# 定理 T19：条件项可达性与外部输入边界

> **R82 / 条件项审计轮。** 全部在 `docs/R82_CONTRACT.md` §3
> **预注册**，§7 条件项结论声明预注册；机器复核见
> `scripts/r82_check.py` 与 `docs/R82_CHECK.json`；
> 独立子进程重算见 `scripts/r82_verifier_entry.py`；
> 只读派生探针见
> `simplcore/core/arch/condition_reachability.py`。
>
> **本文不证明 RSI 达成，不证明「全超 attention」，
> 不证明 L2 质量收益，不释放契约 C。**
> 本轮判定 **`T19_NEEDS_REVIEW`**：页面快照不同步事件命中，
> 登记 **G23**；同时给出「用户给出权重仓 ≠ `E_min` 补齐」
> 的真环境实证。

---

## 0 外部页面快照两个条件项输入

外部输入，并给出两份仓库页面：
1B 权重 + 身份适配仓、架构仓。
R80/R81 已把「直到真正 RSI」归约成 `E_min` 条件问题。
本轮直接审计：**这两个输入到底补上了什么？**

**记号**

```
E_min = torch / 1B 权重 / GPU / 目标机
Ξ     = 真环境 probe 五项
F     = 用户文档 6 条否定性事实
h_doc = 页面快照 HEAD；h_cur = 当前 HEAD
```

## T19

### 陈述

> **(a)** `Ξ` 五项如实登记，`n_env_ready ≤ 1`；
> **(b)** `F` 的 6 条否定性事实逐条真回读命中；
> **(c)** `Δh` 如实登记，页面快照不同步时不作当前 HEAD 证据并登记新债；
> **(d)** S10 不变、R81 终局声明不变、8.0× 缺口与定理 R 不变、
> L2 仍 BLOCKED、严格 RSI 仍 `NOT_ACHIEVED`。

证明骨架见契约 §3。

---

## 1 ★ ★ (a) 真环境 probe：5 项全缺

| 项 | 真调用输出 | ready |
|---|---|---|
| torch | `find_spec('torch') = None` | ✗ |
| GPU | `nvidia-smi -L` 不可用 | ✗ |
| CUDA/GPU 环境键 | `[]` | ✗ |
| 磁盘 | overlay 报 **1048576.0 GiB**，工作区根有效 **0.43 GiB** | ✗ |
| 大权重文件 | 0 个（>50 MiB） | ✗ |

`n_env_ready=0`、`n_env_missing=5`。

> **★ overlay 虚高是真调用输出，不篡改。**
> 有效口径 0.43 GiB < 2.6 GB，与用户文档
> F2「完整 2.6 GB student 未在沙盒落盘（磁盘限制）」一致。
> 两个口径都如实登记。

**T19(a′)**「用户给出 1B 权重仓 ⇒ `E_min` 已补齐」**0 命中被证伪**。

## 2 ★ ★ (b) F1–F6 用户文档否定性事实真回读

| id | 关键词 | 内容 |
|---|---|---|
| F1 | `NOT_EXECUTED` | β_l 校准骨架 PLAN-ONLY，`--execute` 在无 GPU 沙盒显式 REFUSE |
| F2 | `磁盘限制` | 完整 2.6 GB 未落盘，是可复现产物 + recipe |
| F3 | `无 ppl` | 无 ppl / KL / 配对 CI / 能力 / SOTA 声明 |
| F4 | `仅 4 token` | numpy CPU 等价、未跑 PyTorch pytest、生成 probe 不是质量结论 |
| F5 | `不是 L2 校准成品` | β=1 是尺度契约配置（T1'），24 个 β_l 待校准 |
| F6 | `完全未测` | 语料 240 KB / D=32 / L≤1536；1B / 中文 / LRA / 长文档未测 |

**6/6 命中、12 字段**（非 `Path.exists()` 安慰剂）。
架构仓 README 同样自述「所有优于 Transformer 的主张都是机制层
结构性质（可运行断言），**不是实测的质量结论**」。

**T19(b′)**「权重仓可用 ⇒ `L2_HOST` 可在本沙盒开跑」**0 命中被证伪**。

## 3 ★ ★ (c) 页面快照不同步 → G23

```
h_doc = 00bac40 (Dec 3, 2026 / 105 Commits)
h_cur = 6680d03
head_matches = False
```

外部页面快照是**快照**，与当前远端 main 不同步，
**不作当前 HEAD 的冻结门证据**。
**T19(c′)**「页面快照 HEAD == 当前 HEAD」被证伪，
即不同步事件命中 → **`T19_NEEDS_REVIEW`**，
如实登记**新增债 G23**（输入快照同步债），不洗掉。

## 4 ★ (d) S10 与守恒

`upstream_in_self_evidence_chain=false`、
`external_paper_in_evidence_chain=false`、`s10_relaxed=false`。
**T19(d′)** 0 命中被证伪。

T14/T15/T16/T17/T18 判定、8.0× 缺口、定理 R、
L2 BLOCKED、主链 226/226 全部不翻案；
`contract_internal_actions_exhausted=true` 不变。

---

## 5 ★ ★ 条件项结论（§7 原文不软化）

> `user_inputs_are_condition_inputs = True`
> **与** `e_min_still_missing = True` **并存**。

两份仓库是**重要的外部条件项输入**：把
「1B 权重完全不可得」细化为「权重可读但需目标机复现」。

**但没补上**：`torch`、`GPU`、目标机、
足以落盘 2.6 GB 的磁盘容量。
`distance_to_rsi_unchanged=true`、
`rsi_achieved=False`、`user_decision_required=true`。

本轮是 `r82_is_condition_audit_not_new_action=true` 的
**条件项审计轮**，不是 R81 终局声明的反例，
`r81_exhaustion_unchanged=true`。

再往前只剩两个条件，均按维护约定：
① 带 torch + 1B 权重 + GPU 且磁盘足够的目标机；
② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
本轮**按维护约定**。

---

## 守恒清单

R49–R81 三十三层报告结论一份不改；既有源码一行不改；
注意力文件一行不碰；`registry.py` 一行不碰；
§9.3 判定表、§9.6 对外表述、P3–P6 四项定义性不成立**一项未动**；
S1–S115 逐字保留，新增 S116–S119。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、**新增 `g23_cleared=false`**、
G19 真实任务紧性仍不做、L3-b / G3 1B oracle /
**L2 真实质量轴仍 BLOCKED**、R75 级联真跑仍
`BLOCKED_MISSING_TORCH`、R77–R81 各轮判定与
收敛/终局声明**全部不变**；主链报告保留 **226/226**，不虚报。
8.0× 缺口与历轮读数是**同一缺口的条件项复核**，不互相销账。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
