# 覆盖完备性审计：77 份报告里的正向成果有没有被埋没

> 目的：验证 [`OPTIMAL_VERSION.md`](OPTIMAL_VERSION.md) 声称的「全面最优」
> 是否真的全面。方法：穷举 `docs/*_AUDIT.md` + `docs/*_REPORT.md`
> **77 份**报告，按各自**结论口径**机械分类，再逐份精读核心结论段；
> 分类结果落在 [`OPTIMAL_STACK.json`](OPTIMAL_STACK.json) 的
> `evidence_coverage` 字段，可由
> [`verify_integration.py`](verify_integration.py) 复跑。
> 相关：[`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) §9。

## 0. 先给结论：前几轮的结论要补正一句

前几轮说「没有整段突破被覆盖丢失，被埋没的是收口/导航层」——
对**代码与文件字节**成立（git tree 全量比对、核心 py 逐 blob 比对、
345/345 清单零失配）；但对**结论的可见性不成立**：

**确实有一批整体正向成立、且带完整证据链的研究成果，从未进入最优栈，
只在散落的 `docs/*_REPORT.md` 里。** 它们不是被删掉，而是被
167 段 CHANGELOG、77 份报告、几十个判负轴淹没，按主索引读不到。
本轮把它们按仓库自身「各自成立、不冲抵」的纪律**登记进最优栈**，
不改写任何既有报告、不改判负结论、不新增质量宣称。

## 1. 机械口径与分类

取每份报告前 70 行，统计结论性词（`DENIED` / 判负 / 证伪 / FAIL /
PASS / 攻破 / 反超 / 全赢 / 成立 / 通关 / 首次 / GRANTED / 修对 /
收窄 / 赢），再按主结论分四类；边界样本逐份精读结论段裁定。

| 类 | 含义 | 数量 | 处置 |
|---|---|---|---|
| **A 已收口** | 最优栈 `capability_layers` 已引用 | **7** | 不动 |
| **B 正向未纳** | 主结论整体正向成立，未进最优栈 | **见 §2** | **本轮补登记** |
| **B2 局部正向** | 自身突破/局部判据成立，但主判据 `DENIED` 或明确口径隔离 | **见 §3** | 登记正向读数，**不冲抵、不撤销** |
| **C 判负/历史** | 主结论判负、证伪或历史归档 | **47** | 按纪律留在 `docs/AXIS_ARCHIVE_INDEX.md`，不进最优栈 |

> 分类不追求把「正向词多」当成正向结论——大量 `DENIED` 报告里
> 「成立 N 项」只是局部判据；一律以其自述的主判据为准。

## 2. B 类：真正被埋没的正向成果（本轮收口）

| 报告 | 正向读数 | 为什么算「全面」缺的一块 |
|---|---|---|
| [`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`](../docs/REAL_CORPUS_LONGCONTEXT_REPORT.md) | 仓内 `corpus.txt` 真实语料、3 seeds 配对 bootstrap：对 RoPE attention **−0.1061 bpc CI[−0.1070,−0.1052]、648/648 窗赢**；对 mamba **−0.0336、648/648 赢**；L=4096 状态 15968 B vs attention 1048576 B（**65.7×** 且随 L 无关） | **头号遗漏**：这是 README §1.1 最重要的质量正向证据，而最优栈只在 `task_axes` 里写了 bpc 6.4165，没列为能力层 |
| [`docs/SGC_H_LONGCONTEXT_REPORT.md`](../docs/SGC_H_LONGCONTEXT_REPORT.md) | 合成 O(1) 联想召回：EM **0.620** vs sgc-h 0.593；对 mamba **24/24 档赢、+0.590 EM**；对纯 SGC 24/24 赢 | §34 之前的「历史最强」，最优栈只把它当 §34 的对比基线，未登记为召回轴基线能力 |
| [`docs/CI_WORKFLOW_SCOPE_AUDIT.md`](../docs/CI_WORKFLOW_SCOPE_AUDIT.md) | `deploy/ci/ci.yml` 完整三 job（core 59 / package 3 / full 4）、`ci_entrypoint_check` **8/8 PASS**；六组对照实验实证远端启用被 `workflow` scope 拦截且 Git Data API 不能绕过 | 工程交付层的正面就绪状态，最优栈无工程能力层 |
| [`docs/FRESH_CHECKOUT_AUDIT.md`](../docs/FRESH_CHECKOUT_AUDIT.md) | 首次从远端归档快照干净 checkout 复跑：**224/224 PASS**、`deliverables PASS`、`repo_state check PASS`；抓出并修复一处真实 CI 断裂（W2） | 第三方可复现性的正向背书 |
| [`docs/COMPLEX_GRAD_FIX_AUDIT.md`](../docs/COMPLEX_GRAD_FIX_AUDIT.md) | core 复数梯度修对：8 门 finite-diff 自证全 PASS、**实数路径逐位不变**、`complex_gradcheck` 接入 CI core；P″ 首个有效读数（R1 gradcheck 8.80e-10 / 3.38e-10）、R3 便宜 0.955× mamba | 真正修掉的数值缺陷，属「最优版本」的必要组成，但主判据 `DENIED` 不变、不上正式仲裁 |
| [`docs/FIXEDSTEP_REPRO_AUDIT.md`](../docs/FIXEDSTEP_REPRO_AUDIT.md) | 固定步数口径下**「可稳定复现」与「训练上学到」首次实证成立**，两独立进程 `dmax=0.0` | 正向复现能力；主判据 `DENIED`（稳定口径 +0.0485、28/108）如实并列 |
| [`docs/VARDELAY_LEARNABILITY_AUDIT.md`](../docs/VARDELAY_LEARNABILITY_AUDIT.md) | 条件②端到端梯度可学性证据（对应唯一最优变体 `variable_delay_learnability_v2.py`，+0.3648 / 0.621×） | 最优栈列了变体却没列它的证据报告 |
| [`docs/MICRO_JEPA_REPORT.md`](../docs/MICRO_JEPA_REPORT.md) | 四台合成可判定台 7 项机制性质 ✅（静态塌陷、切空间翻转、严格线性、Angle=Task 等） | 旁支正向机制层；按 P5 不与主台冲抵 |
| `docs/TOKENIZER_FREE_*`（11 份） | 「无 tokenizer 字节词表闭合 / 零 OOV / 严格往返」**可逆性硬判据成立**；与 bpb 质量读数各自成立、不冲抵 | 一组完整的能力轴，最优栈此前零引用 |
| `docs/CI_COVERAGE_AUDIT.md` / `COVERAGE_POLISH_REPORT.md` / `EDGE_TRAINING_REPORT.md` / `PRODUCTION_TRAIN_REPORT.md` | CI 覆盖补齐、工程收口、边缘训练与生产训练报告 | 工程层正向登记，按各自报告口径 |

**口径限定（必须随这些读数一起引用）**：真实语料与联想召回两台都是
「冻结混合器 + 闭式 ridge 读出头」的**机制对照**，不是端到端梯度真训
LM 质量；按 P5 不与 §7 真训 / 等预算闸门冲抵，不宣称超越 Mamba
（LM 台 `DENIED` 不变），不作 350m/1b/3b、标准评测集、跨环境 SOTA 宣称。

## 3. B2 类：自身突破成立但主判据判负（登记读数，不冲抵）

| 报告 | 正向读数 | 主判据 |
|---|---|---|
| `docs/BASES_DOWN_AUDIT.md` | 墙 1 攻破（M=2 每步 ≈1.08× mamba）、**108/108 反超 Transformer（−0.4024 bpc）**、对 Mamba 差距 +0.4003→+0.1152（收窄 71.2%） | 正式独立 seeds 仲裁 `DENIED` |
| `docs/BPE_LADDER_SCALE_REPORT.md` | Z1 自身突破 **True**：三档 V 分别 −0.2896 / −0.3033 / −0.3571，**24/24 赢** | Z2 同算力反超双对手 False；原台 DENIED 不撤销 |
| `docs/POLE_SPECTRUM_SCALE_REPORT.md` | P1 自身突破 **−0.0406 CI[−0.0496,−0.0317]、18/18 赢** | P2 反超双对手 False；`GRANTED` 但明确不冲抵 |
| `docs/NATIVE_BREAKTHROUGH_REPORT.md` | N4 长度轴 / X1 跨规模一致成立，`NATIVE_COLD_DUAL.json` `DUAL_PASS` | N1/N2/N3/O1 不成立 |
| `docs/FIXEDSTEP_REPRO_AUDIT.md` | W1 可稳定复现 True | W2 False、`verdict=DENIED` |
| `docs/HASH_ROUTE_SCALE_REPORT.md` | 冻结 LSH 硬路由机制落地、`wall_ratio=1.0000` | R1/R2 False、最优 E=0；更便宜仅描述不作判据 |

这类是仓库「收敛轮正向读数与 push_eligible 不撤销、原台 DENIED 不冲抵」
纪律的核心对象：把正向读数**并列登记**正是防止它们被埋没的正确做法，
但绝不能拿去改写主判据。

## 4. C 类：47 份按纪律留在归档

`*_KEYED_REPORT` / `COLD_STORE_REPORT` / `CONTEXT_*_REPORT` /
`RHO_LADDER_REPORT` / `SGC_CONVERGENCE_REPORT` / `TOTAL_FAIR_REPORT` /
`SELECTIVE_ADDR_REPORT` / `LTV_DOSE_AUDIT` / `SEMANTIC_ASSOC_AUDIT` 等
主结论均为 `DENIED` 或历史归档。它们**不是被埋没的突破**，而是
「失败配置不删不藏」的证据层，入口统一在
[`docs/AXIS_ARCHIVE_INDEX.md`](../docs/AXIS_ARCHIVE_INDEX.md)。

## 5. 处置与复核

- 本轮只做**登记**：`OPTIMAL_STACK.json` 新增 `evidence_coverage`
  （A/B/B2/C 四组清单 + 口径）、`OPTIMAL_VERSION.md` §3 增设
  「基线正向证据（长期散落，本轮收口）」、`INTEGRATION_AUDIT.md` §9、
  本文件；`verify_integration.py` 新增覆盖完备性核验。
- **不改任何既有报告字节**、不动 167 段 CHANGELOG、不动
  `BEST_RECIPE` 配方 10 项、不回填历史快照、不新建带轮次编号的副本
  （`NAMING_POLICY.md` §3）。
- 复核：`python INTEGRATION/verify_integration.py` 与
  `--tree <快照>` 模式；推送后再以远端 git tree 全量比对。
