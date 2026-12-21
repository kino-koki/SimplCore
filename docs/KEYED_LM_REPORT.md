# 长程信号可判定语料：LM 到底学没学会

> 判据与口径**产物前固定**于 `docs/KEYED_LM_PREREG.md`；机读：`docs/KEYED_LM_DUAL.json` / `_PROBE.json` / `_FORMAL.json` / `docs/KEYED_LM.json`。**不按结果改判据、不挑档、不冲抵旧台。**

## 1. 结论：DENIED

通关条件 `G0 ∧ G1 ∧ G2 ∧ G3 ∧ G4`：**成立 2 项（G0, G4），不成立 3 项（G1, G2, G3）**。

**关键诊断**：确证 O(1) 常驻状态信息通路为架构级瓶颈（非语料/优化借口）。

## 2. 为什么要换语料区制

自然 char 语料上 `excess≈0` 始终判负，但无法排除「语料本就无可学长程依赖」的借口。本台用 ground truth 已知的 key→trigger/value 依赖：前缀 key 唯一决定目标区 trigger 后的 value，跨 key 均匀使 bigram 在 trigger 后无法预测 value；换前缀即换 key，目标区 token 完全不变 ⇒ bigram 解释不了，只有真用到前缀的模型会被测出来。

dual 自证：trigger 后 value 的 bigram 分布极差 `0.0000`、key↔value ground truth True、换前缀的 bigram 变化 `3.66e-04`、三臂参数账 True。**语料不是自然语言，只判定机制。**

## 3. 探路（全列出）

| 档 | 臂 | bpc128 | excess(L256) | CI95 | wall |
|---|---|---|---|---|---|
| native | sgc | 4.6921 | +0.0004 | [-0.0011, +0.0020] | 27.7s |
| ladder | sgc | 4.6383 | +0.0013 | [-0.0028, +0.0049] | 26.1s |
| mamba_prior | mamba | 4.6159 | -0.0015 | [-0.0067, +0.0030] | 7.0s |
| transformer_prior | transformer | 4.5621 | +1.0151 | [+0.8137, +1.1839] | 8.5s |

## 4. 正式档 equal_compute 主表

四臂串联、3 seeds、36 配对窗/格、两表全列出；步数产物前探测固定：{'sgc_native': 200, 'sgc_ladder': 200, 'mamba': 830, 'transformer': 724}。

| 长度 | ladder vs mamba | ladder vs transformer | ladder vs native |
|---|---|---|---|
| L128 | +0.4203 (0/36, CI [+0.4020, +0.4390]) | +0.4717 (0/36, CI [+0.4523, +0.4916]) | -0.0715 (30/36, CI [-0.0933, -0.0495]) |
| L256 | -0.6462 (36/36, CI [-0.6708, -0.6236]) | -1.2645 (36/36, CI [-1.5673, -0.9710]) | -0.0767 (30/36, CI [-0.1011, -0.0525]) |
| L512 | -1.4904 (36/36, CI [-1.5232, -1.4581]) | -1.7223 (36/36, CI [-1.9996, -1.4420]) | -0.0701 (27/36, CI [-0.0973, -0.0432]) |

前缀替换 excess（3 seeds 均值）：sgc_native +0.0010；sgc_ladder +0.0016；mamba +0.0347；transformer +1.3712

## 5. 决定性观察：bpc 平坦 ≠ 学会（不得冲抵 G1）

三 seed 的 `context_sensitivity` 逐 seed CI 下界：`transformer` 与 `mamba` **三档全正**，`sgc_native`/`sgc_ladder` **含 0 或跨 0**。均值上 transformer 1.3712、mamba 0.0347，sgc 两档 0.0010 / 0.0016 ⇒ sgc 的前缀敏感性比 mamba 低约 **22×**、比 transformer 低约 **880×**。

与此同时 `equal_compute` 主表里 sgc_ladder 在 L256/L512 的 bpc **大幅优于**两对手（L512 对 mamba −1.4904、对 tf −1.7223，36/36 赢），且 sgc 的 bpc 三长度几乎平坦（4.6411→4.6652→4.6876），而 mamba 4.2208→5.3115→6.1780、transformer 4.1694→5.9298→6.4099 随长度崩坏。这正是「**看似 loss 降了但根本学不会**」的量化形态：O(1) 状态保证长度不衰减，却几乎不携带前缀内容；**该 bpc 反超不得拿来冲抵 G1 的判负**，两表各自成立、不得冲抵。

L512 的 `context_sensitivity`：`sgc_ladder` excess −0.0022、transformer +0.3914 ⇒ G3 的第二条件不成立（如实登记）。

## 6. 边界

- 步数由产物前 20 步探测固定，不按结果挑档
- 四臂串联 + sgc native 对照，参数账逐位一致
- 对手臂对称给最快实现（mamba_parallel_scan）
- 两表、三长度、各台各自成立、不得冲抵
- 合成语料只判定机制，不进 ICML 主表
- sgc_ladder 专属初始化先验不宣称消除不对称
- tiny 规模，§9 不撤销
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
