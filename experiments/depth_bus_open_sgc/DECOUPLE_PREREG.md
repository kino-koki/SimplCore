# 解耦轮预注册：读出/写入探针数分离，验证「多视图收益 ≠ 复制代价」

> 本文件在**任何正式读数产出之前写定**。
> 承接 `FINAL_OPT_REPORT.md` 由数据给出的明确下一步：
> 「若要继续挖 P 的收益，应解耦读出/写入探针数（读出用 4、写入仍用 2），
> 并重新产物前预注册」。本轮只做这一件事，完成后推送。
> 判据由 `decouple_check.py` 原样复算，不按结果改判据、不挑档、
> **不按结果挑臂**、不删失败记录、不冲抵既有台。

## 0. 优化依据（产物前，来自上一轮已登记的读数，不是本轮挑的）

`FINAL_OPT_CHECK.json` 的 K6 给出：P 2→3→4 时 EM 单调下降
**0.3688 → 0.2901 → 0.2546**，状态 15424→15456→15488。
`FINAL_OPT_REPORT.md` 的机制解释：P 在 `SlimLTILayer.step` 里**同时**驱动
读出循环和写入循环；写入侧按 `st['pj'][p]` 把同一 token 的前驱码
登记到全部 P 个桶，P 越大绑定复制越多、`freq` 越早到 θ=2 触发替换
⇒ 精确记忆被稀释。而 `Codec.codes` 返回 **4 个**冻结 LSH 桶号，
`u3-lti`/`v1-slim` 只用了前 2 个。

⇒ **解耦**：`R` = 读出侧使用的冻结视图数（2..4），
`W` = 写入侧使用的冻结视图数（2..4）；`st['pj']` 长度按 **W** 计
（读出侧桶号由当前 x 现算、不进状态），状态账
`(NS*CD + 2*NS + W*8)*4`。这样读满 4 个视图的潜在收益
**不再附带任何写入复制成本**。

### 阶梯（产物前写定，六臂全列，不按结果挑）

| 臂 | R | W | state B | 角色 |
|---|---|---|---|---|
| `p0-sgc` | — | — | 8192 | 纯 SGC 基线 |
| `u3-lti` | 2 | 2 | 19552 | 上一轮触发的最终形态（带 4128 B 无用状态） |
| `v1-slim` | 2 | 2 | **15424** | 无损瘦身基线（**本轮比较基准**） |
| `d1-r3w2` | 3 | 2 | 15424 | 读侧 +1 视图 |
| **`d2-r4w2`（候选，产物前写死）** | **4** | **2** | **15424** | **读满 4 视图、写入不复制** |
| `d3-r4w3` | 4 | 3 | 15456 | 写入侧开始复制（负对照） |
| `d4-r4w4` | 4 | 4 | 15488 | 完全耦合（≡ 上一轮 `v3-slim-p4`） |

**候选产物前指定为 `d2-r4w2`**：它是「解耦」推论的完全形态，
且状态与 `v1-slim` **逐位相同**（15424 B）。`d1`/`d3`/`d4` 只作
归因与负对照，**不参与择优**；`d4` 语义等价于上一轮 `v3-slim-p4`
（R=W=4），用于 L0 台架一致性锚点。

所有新臂保持 `mode='lti'` 语义：`codec.chk` 调用 **0**、
动态内容写入校验槽 **0**、`read_score=False`、
`write_score='deterministic'`、`slot_tag='none'`，
纯度台账仍 **(0,0)**；`paired_score_layers=1`（25% 层数让步不变）。

## 1. 单一真源与档位（产物前写定，与前两轮逐项相同）

只读复用 `purity_budget/purity_budget_bench.py`（PB）的 `SGCLayer` /
`StackArm` / `recall_cell` / `quality_cell` / `boot_ci` / `corpus_ids`，
以及 `purity_reclaim_probe.py`、`final_opt_probe.py` 的层结构
（新层 `DecoupledLTILayer` 继承 `SlimLTILayer`，只把 `self.P`
拆成 `R`/`W`）；**不修改任何既有实现/算子/判据**。

- **recall**：`Ls=[256,1024,2048]`、`pairs=[4,8,16]`、`seeds=3`、
  `n_train=36, n_eval=24` ⇒ 9 cells。
- **quality**：`qLs=[128,256,512]`、`seeds=3`、`n_train=16, n_eval=12` ⇒ 3 cells；
  `ids=PB.corpus_ids()`。
- 七臂同场：`p0-sgc`、`u3-lti`、`v1-slim`(取 `final_opt_probe.arms()`
  原对象)、`d1-r3w2`、`d2-r4w2`、`d3-r4w3`、`d4-r4w4`。

> **产物前可行性检查（未落盘、未用于选臂）**：已确认 R/W 组合
> (2,2)/(3,2)/(4,2)/(4,3)/(4,4) 均可跑通；`R=W=2` 与上一轮
> `v1-slim`、`R=W=4` 与上一轮 `v3-slim-p4` 在同 cell 上 `per_item`
> **逐位相同**。正式读数文件在 PREREG 写定时尚不存在。

## 2. 产物前固定的九条闸门

- **L0 台架一致性**：本轮 `v1-slim` 在 9+3 档的 EM/bpc 与
  `FINAL_OPT_RESULTS.json` 对应臂**逐位相同**（12 项）；
  且 `d4-r4w4` 与 `FINAL_OPT_RESULTS.json` 的 `v3-slim-p4`
  在同 12 档**逐位相同**（解耦式在 R=W 时退化为耦合式）。
  `us_per_token` 是计时量、不参与逐位比对，如实登记。
- **L1 纯度守卫**：候选纯台账 `(0,0)`；`purity.py` 的
  `scan_source_attention_free(simplcore/core)` 0 命中；新层 AST 无
  softmax / QKV / RoPE / `(L,L)` 打分 / 跨槽归一化权重；
  `paired_score_layers ≤1`。
- **L2 更强（优化硬闸）**：候选 − `v1-slim` 的**逐 item 配对
  bootstrap CI95 下界 > 0**（648 对）；汇总差全列。
  达不到就判负、不触发、**不换候选**。
- **L3 状态不增**：候选 `state_bytes` **== `v1-slim` 的 15424 B**
  （严格小于 `u3-lti` 19552 B），12 档恒定、与 L 无关，
  且 ≤ 2.5× `p0-sgc`；登记相对 u3 的下降字节与百分比。
- **L4 便宜**：候选 `us_per_token ≤ 1.1× v1-slim` 且 `≤ 3× p0-sgc`
  （recall 台逐档）；quality 台比值并列登记。
- **L5 质量不劣化**：候选 − `p0-sgc` 的 bpc 配对 CI95 上界 ≤ **+0.05**
  （沿用 C4/J5/K5 口径）；候选 − `v1-slim` 的 bpc 差如实登记。
- **L6 归因与负对照**：七臂汇总 EM/bpc/us/state/纯度台账全列出；
  固定 W=2 下 R 阶梯 2→3→4 的 EM 如实登记（**不要求单调**）；
  固定 R=4 下 W 阶梯 2→3→4 的 EM 与 state 如实登记，
  作为「写入复制代价」的直接证据；`d4` 的 EM 应复现上一轮
  `v3-slim-p4` 的 0.2546（台架一致性的一部分）。
- **L7 不挑档**：候选 − `v1-slim` 在 recall **每档** EM 差 ≥ −0.05、
  quality **每档** bpc 差 ≤ +0.05；逐档差全列。
- **L8 齐全与推送纪律**：① 目录 `README.md`、`ITERATION_SUMMARY.md`
  总账、本报告三处补登，一键复跑清单更新；② **按触发条件**在
  `docs/CLAIMS.md` 追加一条 `已证·机制对照` 条目（未触发则不追加）
  且 `claims_index_check.py` C1–C8 全过；③ 只读 git 核验：
  `main`、`EXPECTED_GATES`、`.gitignore`、`simplcore/` 算子、
  README §9、`CLAIMS.md` 原表行、既有 `FINAL_*`/`PORT_*`/
  `WIRING_RANK_*`/`GAP_DIAGNOSIS_*`/`PURITY_RECLAIM_*` 读数与判据
  **全部未改**；④ 署名恒 `kino-koki`。

### 触发与推送（产物前声明）

> 若 **L0–L8 全过**，登记为**「最终版 SGC：纯度 (0,0)、更强、
> 状态更省、仍然便宜」**，`docs/CLAIMS.md` 追加 1 条
> `已证·机制对照` 条目，并以本轮产物推送到 `exp/depth-bus-open-sgc`；
> 推送后云端核验 HEAD/署名/产物清单、触发一次 CI 并如实登记
> core/package/full 结论。
>
> 若有任一闸判负 ⇒ **不触发新登记**，如实写「解耦优化未通过」，
> 仍完成推送（用户要求继续迭代并推送），但**不追加正面 CLAIMS 条目**、
> 不改任何既有结论。
>
> 无论哪种结果：仅限**冻结混合器 + 闭式 ridge 机制对照**口径
> （2 vCPU 无 torch/GPU、L ≤ 2048）；不写 `SimplCoreConfig` mixer
> 白名单、不改 `registry.mixer_kinds`、不改主名、不落地 torch 算子、
> 不等于规模化真训结论；规模化第 1 步仍 `NOT_EXECUTED`。

## 3. 边界（不可冲抵）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 规模化结论。
- 2 vCPU / 无 torch / 无 GPU；`us_per_token` 台内相对成本，
  绝对 wall-clock 不外推；L 档远小于 32k / 128k / 1M。
- 与 `purity_budget` 台、深度轴七闸（5 PASS / 2 FAIL）、P0 布线秩诊断
  （TRIGGER）、P1 端口化（4 PASS / 2 FAIL）、最终迭代（6 PASS / 3 FAIL）、
  收口后诊断（SUPPORTED）、纯度回收阶梯（J0–J8 全过）、
  最终优化轮（K0–K8 7 PASS / 2 FAIL）、`longctx_sgc_bench` /
  `real_corpus_sgc_bench` 既有各台**并列登记、不冲抵**；
  既有判据结论一字不改，§9 不撤销。
- Loom 3.19–3.25× 是等价算力、同尺寸吞吐只有基线 85–95%；
  本台不宣称任何算力/吞吐倍率。
