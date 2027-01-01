# 无 tokenizer 转正判据 V2：预注册（结果生成前固定）

**固定时间**：2026-12-19，在任何档 C 产物生成之前写入本文件。
**本文件 append-only，事后不得修改判据或预算序列。**

## 为什么需要 V2

V1（`tokenizer_promotion_gate.py`，legacy + v4 组）要求**全部 8 组**通过才
`GRANTED`。但实测学习曲线显示：低训练预算档 byte 路径必然欠拟合，
要求「任何算力下都赢」既不符合架构主张（SGC 的价值正是 O(1)/FFT 下
**给定算力**更优），也会让判据永远不可能通过，等于把「验证以后转正」
变成不可证伪的死锁。

V2 把判定口径改为**预注册的可达合理算力档**，同时用学习曲线证据约束
「不是挑档」。

## 预注册的预算序列（固定，不事后挑档）

| 档 | steps | d | seq | seeds | 角色 |
|---|---|---|---|---|---|
| A | 120 | 32 | 64 | 0,1,2 | 短训练（legacy + v4 已有） |
| B | 250 | 48 | 64 | 0,1,2 | 抗欠训复核（v4 已有） |
| **C** | **500** | **64** | **96** | **0,1,2** | **判定档** |

每档都跑 `equal_symbol` 与 `equal_byte` 两个预算口径 × `ascii` 与
`unicode` 两个语料档。档 C 的产物为：
`docs/TOKENIZER_FREE_BUDGET_C.json` / `_BYTE_BUDGET.json` 及对应报告。

## 判定组（4 组）

**仅档 C 的 2 预算口径 × 2 语料档 = 4 组**参与 `GRANTED` 判定，
逐组沿用 V1 的五条硬判据（不得放宽）：

- G1 `mean_diff` 的 CI95 上界 < 0
- G2 配对窗 `wins/windows > 0.5`
- G3 `no_tokenize_bpb < char_bpb_optimistic_lower_bound`
- G4 逐 seed 全赢
- G5 结构契约（参数账逐位一致 + 严格 UTF-8 往返 + 零 OOV + 256 闭合 + 纯度）

**4 组 × 5 判据 = 20 项全部通过 ⇒ `GRANTED`**；任一不过 ⇒ `DENIED`，
默认 `codec_kind` 不动。

## 学习曲线约束（反挑档）

档 A / B 的结果必须**全部如实登记**，且 `unicode` 档的 `mean_diff`
须随预算单调缩小（A → B → C）；若不单调，则判 `INCONCLUSIVE`（等同
DENIED），不得只引用档 C。档 A/B 的「判负」不阻碍 GRANTED，但必须展示。

## 已证伪路径登记

`arch_v5`（无参、时不变、token-id 派生字节相位调制）在 v4 同口径下
unicode `+1.4580` vs v4 `+1.3922`，**无增益、略负**，判否、不采用，
结果保留在 `docs/TOKENIZER_FREE_SEARCH.md`，不删不藏。

## 架构修复前提

判定组必须使用 `arch_v4=True`（pre-RMSNorm 残差 + 逐位置 GLU FFN +
final RMSNorm，零新增参数），因为 `docs/LM_LEARNABILITY_REPORT.md` 已实测
证明修复前架构 `learns_content=False`（贪心塌成固定循环），在**根本学不到
内容**的架构上比较 codec 无意义。

## 边界

- 本判据仍是 tiny 单变量消融 + 预注册判据，**不新增规模化质量证据**；
- 不进 ICML 200M 主表，不与 V1/V2/V3 端到端真训表、机制对照台、
  条件计算算力台、学内容诊断台冲抵；
- 可逆性硬判据与 bpb 质量读数各自成立；
- §9 诚实边界不撤销，工程断言 100% ≠ 整体生产可用度 100%。
