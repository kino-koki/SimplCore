# arch_v4 端到端三臂真训复核报告

> 由 `scripts/production_train_bench.py --config docs/TRAIN_V4_CONFIG.json`
> 生成，产物 `docs/PRODUCTION_TRAIN_RESULTS_V4.json`。
> 串联 `sgc → mamba → transformer`，同语料 / 同参数账 / 同优化器 /
> 200 步 × 3 seeds × 144 配对窗。

## 主表（held-out bpc，越低越好）

| 臂 | v3 (arch_v4=False) | **v4 (arch_v4=True)** |
|---|---|---|
| sgc | 3.9959 | **3.3877** |
| mamba | 4.3208 | **3.2049** |
| transformer | 4.8783 | **3.8783** |

配对差（sgc − 对手，负数为赢）：

| 对照 | v3 | **v4** | v4 CI95 | v4 胜窗 |
|---|---|---|---|---|
| vs mamba | −0.3249（赢） | **+0.1828** | [+0.1727,+0.1928] | **0/144 判负** |
| vs transformer | −0.8824（赢） | **−0.4907** | [−0.5131,−0.4680] | **144/144 赢** |

## 结论：attention 轴稳赢，mamba 轴在 v4 口径下判负

`arch_v4` 对**三臂同等地**套用 pre-RMSNorm 残差 + 逐位置 GLU FFN +
final RMSNorm（零新增参数），结果三臂都变强了，但受益幅度不同：
mamba −1.116、transformer −1.000、sgc −0.608。**mamba 受益最大**，
导致 v3 里「跨档全赢」的 mamba 轴在 v4 口径下反转成 0/144 判负。

这是**口径依赖的新发现，必须如实登记**：
- v3 的 −0.3249 与 v4 的 +0.1828 各自成立，**不得冲抵**，
  不得只引用有利档宣称"端到端真训全面超越 Mamba"；
- §1.1 的机制对照台（冻结混合器 + 闭式 ridge 读出头）、
  tiny 真训 V1/V2/V3、条件计算算力台、学内容诊断台、200M 协议
  也都各自成立，不与本表冲抵。

## 公平性（零新增参数契约）

`non_embed=32800`，三臂偏差 0.00%，`param_ledger` 与 v3 **逐位相同**：
arch_v4 只加了无参 RMSNorm 与复用 W1..W3 的 GLU，没有给 sgc 单独加参数。
语料 sha、V=62、d=64、2 层、seq=128、batch=8、Adam lr=3e-3、
warmup=20、200 步、3 seeds 全部与 v3 一致；有限差分 gradcheck 1.646e-07
仍 PASS。

## 这轮修好了什么、没修好什么

- ✅ **修好了「学不到内容」**：`docs/LM_LEARNABILITY_REPORT.md` 实测
  `learns_content` False → True（val bpc 4.0000→3.3938、采样真实 3-gram
  命中 0.1281→0.2739）。这是用户报告的严重问题，已复现并实测修复。
- ✅ **attention 轴**：v4 端到端真训仍 144/144 赢。
- ❌ **mamba 轴**：v4 口径出现新判负，需要在不改公平契约的前提下
  继续找 SGC 原生改进（不引入 attention / 不新增参数 / 保持 LTI）。
- ❌ **无 tokenizer 转正**：预注册判据 V2 判定 `DENIED`（档 C 最好档
  +0.0146、CI 跨零、统计不可分），默认 `codec_kind` 仍是 char。

## 边界

tiny 规模（36768 参数 / 128 token 窗 / 200 步 × 3 seeds），不是
350m/1b/3b 配方；无 FLORES/XTREME/MMLU、无 >64k 真训预算档、
无 GPU/DCU 实机跑分。§9 诚实边界不撤销，工程断言 100%
≠ 整体生产可用度 100%。
