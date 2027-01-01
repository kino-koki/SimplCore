# 最终优化轮预注册：在 `u3-lti` 上做状态瘦身 + 确定性容量利用，然后最终推送

> 本文件在**任何正式读数产出之前写定**。承接 `PURITY_RECLAIM_REPORT.md`
> 触发的「可视为 SGC：自身纯度更大、同时更强、保持状态与便宜」版本
> （候选 `u3-lti`，纯度台账 (0,0)、EM 0.3688、state 19552 B、69.37 us/token）。
> 本轮是**最后一次优化迭代**，完成后做最终推送。
> 判据由 `final_opt_check.py` 原样复算，不按结果改判据、不挑档、
> 不按结果挑臂、不删失败记录、不冲抵既有台。

## 0. 优化依据（产物前，不来自本轮读数）

两处**结构性浪费**由上一轮实现直接可读，不需要跑实验就能指出：

1. **无用状态**：`u3-lti` 的读出侧已改成 `occ` 确定性门
   （`read_score=False`），校验槽 `st['T']` 和前驱 tag 寄存器 `st['pt']`
   在 `step` 里**只被写、从不被读**，却仍占状态账
   `NS*TD*4 + TD*4 = 128*8*4 + 8*4 = 4128 B`（占该层 13408 B 的 30.8%）。
   ⇒ 真删掉这两项（不是只改字节计数），能力应**逐位不变**，状态应下降。
2. **未用满的确定性容量**：`Codec.codes` 提供 **4** 个冻结 LSH 投影
   （`self.probe` 是 4 组），而 `HashAddressLayer.P=2` 只取前 2 个。
   由上一轮诊断「桶号本身已编码 key」直接派生：**更多独立冻结哈希视图 =
   更多确定性召回机会**，且不引入任何内容打分、softmax、归一化权重。
   ⇒ 把 P 从 2 提到 4 是纯确定性容量利用，状态只多 `(4−2)*8*4 = 64 B`。

**阶梯（产物前写定，三臂全列，不按结果挑）**：

| 臂 | 状态项 | P | 层状态 B | 栈状态 B |
|---|---|---|---|---|
| `v1-slim` | 删 T/pt | 2 | 9280 | **15424** |
| `v2-slim-p3` | 删 T/pt | 3 | 9312 | **15456** |
| **`v3-slim-p4`（候选，产物前写死）** | **删 T/pt** | **4** | **9344** | **15488** |

候选**产物前指定为阶梯顶端 `v3-slim-p4`**，理由是它是"用满冻结确定性容量"
这一推论的完全形态；`v1`/`v2` 只作归因与无损证明，**不参与择优**。
所有臂保持 `mode='lti'`：`codec.chk` 调用 **0**、动态内容写入校验槽 **0**、
`read_score=False`、`write_score='deterministic'`、`slot_tag='prototype'`，
纯度台账仍是 **(0,0)**；`paired_score_layers=1`（25% 层数让步不变）。

`state_bytes()` 覆盖为 `(NS*CD + 2*NS + P*8)*4` —— 只计实际承载信号的状态：
槽值 `V`、occ/freq、前驱桶号 `pj`。**不把冻结原型 `PROTO` 计入状态**
（由固定种子派生、时不变、不进梯度、不随 token 变化，与 `Codec.probe`
同族），这一点与 `PURITY_RECLAIM_PREREG.md` §1 的记法一致。

## 1. 单一真源与档位（产物前写定，与上一轮逐项相同）

只读复用 `purity_budget/purity_budget_bench.py`（PB）的 `SGCLayer` /
`StackArm` / `recall_cell` / `quality_cell` / `boot_ci` / `corpus_ids` /
`arms()`，以及本目录 `purity_reclaim_probe.py` 的 `PurityReclaimLayer` 结构
（新层 `SlimLTILayer` 继承其参数化语义，不修改任何既有实现）。

- **U3 基线**：`PURITY_RECLAIM_RESULTS.json` 的 `u3-lti`，本轮由
  `purity_reclaim_probe.arms()` 原对象复跑，用于 K0 台架一致性。
- **recall**：`Ls=[256,1024,2048]`、`pairs=[4,8,16]`、`seeds=3`、
  `n_train=36, n_eval=24` ⇒ 9 cells。
- **quality**：`qLs=[128,256,512]`、`seeds=3`、`n_train=16, n_eval=12` ⇒ 3 cells；
  `ids=PB.corpus_ids()`。
- 五臂同场：`p0-sgc`、`u3-lti`(上一轮候选)、`v1-slim`、`v2-slim-p3`、
  `v3-slim-p4`。

> **产物前可行性检查（未落盘、未用于选臂）**：已确认 P=2/3/4 均可跑通、
> 状态账分别为 9280/9312/9344 B；正式读数文件在 PREREG 写定时尚不存在。

## 2. 产物前固定的九条闸门

- **K0 台架一致性**：本轮 `u3-lti` 在 9+3 档的 EM/bpc 与
  `PURITY_RECLAIM_RESULTS.json` 对应臂**逐位相同**（24 项）；
  `us_per_token` 是计时量、不参与逐位比对，如实登记。
- **K1 纯度守卫**：候选纯台账 `(0,0)`；`purity.py` 的
  `scan_source_attention_free(simplcore/core)` 0 命中；新层 AST 无
  softmax / QKV / RoPE / `(L,L)` 打分 / 跨槽归一化权重；
  `paired_score_layers ≤1`。
- **K2 更强（优化硬闸）**：候选 − `u3-lti` 的**逐 item 配对 bootstrap
  CI95 下界 > 0**（648 对）；汇总差全列。这是"优化"的硬条件，
  达不到就判负、不触发、不换候选。
- **K3 状态更省**：候选 `state_bytes` **严格小于** `u3-lti` 的 19552 B，
  12 档恒定、与 L 无关，且 ≤ 2.5× `p0-sgc`；登记下降字节与百分比。
- **K4 便宜**：候选 `us_per_token ≤ 1.1× u3-lti` 且 `≤ 3× p0-sgc`
  （recall 台逐档）；quality 台比值并列登记。
- **K5 质量不劣化**：候选 − `p0-sgc` 的 bpc 配对 CI95 上界 ≤ **+0.05**
  （沿用 C4/J5 口径）；候选 − `u3-lti` 的 bpc 差如实登记。
- **K6 阶梯与无损证明**：`v1-slim` 与 `u3-lti` 在 9+3 档的 EM/bpc
  **逐位相同**（证明删掉 4128 B 无用状态零副作用）；
  三臂阶梯 P 单调 2→3→4、state 单调微增但**全部 < U3**；
  五臂汇总 EM/bpc/us/state/纯度台账全列出。
- **K7 不挑档**：候选 − `u3-lti` 在 recall **每档** EM 差 ≥ −0.05、
  quality **每档** bpc 差 ≤ +0.05；逐档差全列。
- **K8 齐全与最终推送纪律**：① 目录 `README.md`、`ITERATION_SUMMARY.md`
  总账、本报告三处补登，一键复跑清单更新；② 按触发条件在
  `docs/CLAIMS.md` **追加一条** `已证·机制对照` 条目且
  `claims_index_check.py` C1–C8 全过；③ 只读 git 核验：
  `main`、`EXPECTED_GATES`、`.gitignore`、`simplcore/` 算子、
  README §9、`CLAIMS.md` 原表行、既有 `FINAL_*`/`PORT_*`/
  `WIRING_RANK_*`/`GAP_DIAGNOSIS_*`/`PURITY_RECLAIM_*` 读数与判据
  **全部未改**；④ 署名恒 `kino-koki`。

### 触发与「最后推送」（产物前声明）

> 若 **K0–K8 全过**，登记为**「最终版 SGC：纯度 (0,0)、更强、
> 状态更省、仍然便宜」**，并以本轮产物做**最终推送**到
> `exp/depth-bus-open-sgc`（推送后云端核验 HEAD/署名/产物清单、
> 触发一次 CI 并如实登记 core/package/full 结论）。
>
> 若有任一闸判负 ⇒ **不触发新登记**，如实写「优化未通过」，
> 仍完成最终推送（用户要求），但**不追加正面 CLAIMS 条目**、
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
  `longctx_sgc_bench` / `real_corpus_sgc_bench` 既有各台
  **并列登记、不冲抵**；既有判据结论一字不改，§9 不撤销。
- Loom 3.19–3.25× 是等价算力、同尺寸吞吐只有基线 85–95%；
  本台不宣称任何算力/吞吐倍率。
