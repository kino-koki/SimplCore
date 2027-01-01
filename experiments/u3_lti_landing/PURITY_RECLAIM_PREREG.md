# 纯度回收阶梯预注册：齐全 + SGC 自身纯度更大 + 可视为 SGC 同时更强保持状态与便宜

> 本文件在**任何正式读数产出之前写定**。
> 用户本轮命题：**使得齐全**；**同时 SGC 自身纯度更大**；若成立则
> **可视为 SGC、同时更强、保持状态与便宜**。
> 判据由 `purity_reclaim_check.py` 原样复算，不按结果改判据、不挑档、
> 不删失败记录、不冲抵既有台。

## 0. 要做什么（与上一问的直接对应）

上一问的账：P1 用 **4 层里 1 层（25% 层数）** 的让步换回召回
0.0324 → 0.2747（8.5×），代价 2.387× 状态、1.515× 台内耗时。
本轮不动这 25% 层数和状态预算，而是**在同一层内部把内容依赖原语逐步
换成确定性/时不变原语**，把「SGC 自身纯度」往回收；问：
**纯度严格更大时，能否仍更强、状态逐位不变、仍然便宜**。

单一真源 `experiments/purity_budget/purity_budget_bench.py`（PB）的
`SGCLayer` / `StackArm` / `arms()` / `recall_cell` / `quality_cell` /
`boot_ci` / `corpus_ids` / `FROZEN` 全部**只读复用**；新层
`PurityReclaimLayer(PB.HashAddressLayer)` 只参数化三个开关，
不改 PB 任何实现、不改既有算子/判据。

## 1. 纯度偏序（产物前写定，无任意权重）

台账两维（每 token 上限由 PB 的 `P=2` 探针数决定）：

- `paired_score_calls`：调用 `codec.chk` 的次数上限（读出 P=2 + 写入 P=2 = **4**）；
  `codec.chk` 就是 P0 禁令里的「成对内容打分」。
- `dynamic_content_writes`：把**token 流派生内容**写进槽表 `st['T']` 的次数
  上限（写入侧 P = **2**）。

**纯度偏序**：臂 X 比 Y 纯 ⇔ `calls_X ≤ calls_Y` 且 `dyn_X ≤ dyn_Y`
且至少一维严格减。不用人为权重、不用连续百分比打分。
另并列登记 `reclaim_pct = (4 − calls)/4 × 100%`（相对 U0 的内容打分回收率）。

### 四个阶梯 + 两个基线（六臂，产物前写定）

| 臂 | 读出侧 | 写入侧 | 槽表 T | calls | dyn | reclaim |
|---|---|---|---|---|---|---|
| `p0-sgc` | — | — | — | 0 | 0 | — |
| `p1-delta`（U0 基线） | content | content | content | 4 | 2 | 0% |
| `u1-det-write`（U1） | content | **deterministic** | content | **2** | 2 | **50%** |
| `u2-prototype`（U2） | content | deterministic | **prototype** | 2 | **0** | 50% |
| `u3-lti`（U3 负对照） | **none** | deterministic | prototype | **0** | 0 | **100%** |

- **写入侧 deterministic**：去掉 `codec.chk(st['T'][jj], st['pt'], gain)`，
  改为确定性策略（未占用→写；`freq≥θ`→替换；否则 `freq+=1` 且
  `V += β(z−V)` delta 纠错）。**不加新状态**，`state_bytes` 逐位不变。
  理由：LSH 桶号本身就是 key 的确定性码，"同桶 + 频次阈值"是时不变规则，
  不需要再对 tag 做一次内容余弦打分。
- **槽表 prototype**：`st['T'][jj]` 写冻结原型 `PROTO[jj]`（由槽号经固定种子
  `RNG_PROTO` 派生的单位向量，时不变、不进状态账、不参与梯度）。
  槽表不再承载 token 流动态内容 ⇒ `dyn=0`，纯度更大。
- **读出侧 none**：`chk = occ[jj]`（0/1 确定性门），累加槽值 ⇒ 完全 LTI，
  作为「0 内容打分还能不能召回」的**证伪型负对照**。
- U0 严格复刻 PB 的 `HashAddressLayer(False)`（读/写判据、增益、θ、β、
  谱遗忘全一致），用于 J0 台架一致性。

## 2. 产物前写定的档位（与 `purity_budget/RESULTS.json` 正式档逐项相同）

- **recall**：`Ls=[256,1024,2048]`、`pairs=[4,8,16]`、`seeds=3`、
  `n_train=36, n_eval=24` ⇒ 9 cells；`PB.recall_cell`。
- **quality**：`qLs=[128,256,512]`、`seeds=3`、`n_train=16, n_eval=12` ⇒ 3 cells；
  `PB.quality_cell`，`ids=PB.corpus_ids()`。
- 基线 `p0-sgc` 与 `p1-delta` 由 `PB.arms()` 取原对象；四个新臂用同一
  `StackArm` 结构（`NL-1` 个 `SGCLayer` + 1 个新层），`state_bytes` 账同源。

## 3. 产物前固定的九条闸门

- **J0 台架一致性**：本轮 `p0-sgc`、`p1-delta` 在 9+3 个档位上的
  EM / bpc 与 `experiments/purity_budget/RESULTS.json` 的对应臂
  **逐位相同**（`us_per_token` 是计时量、不参与逐位比对，如实登记）。
- **J1 纯度严格更大 + 守卫**：最佳候选按 §1 偏序**严格纯于 U0**；
  `purity.py` 的 `scan_source_attention_free(simplcore/core)` 0 命中；
  新层 AST 无 softmax / QKV / RoPE / `(L,L)` 打分 / 跨槽归一化权重；
  `paired_score_layers` 仍 ≤1（25% 层数让步不扩大）。
- **J2 更强（召回）**：候选 − `p0-sgc` 的**逐 item 配对 bootstrap CI95
  下界 > 0**（沿用 PB 台 `C1` 口径）。
- **J3 保持状态**：候选 `state_bytes` 与 `p1-delta` **逐位相同**且与 L 无关
  （沿用 `C2` 的 O(1) 口径，且 ≤2.5× `p0-sgc`）。
- **J4 便宜（更严）**：候选 `us_per_token ≤ 3× p0-sgc`（`C3`）
  **且 ≤ 1.1× p1-delta**（"保持便宜"：不许比现状更贵）。
- **J5 质量不劣化**：候选 − `p0-sgc` 的 bpc 配对 CI95 上界 ≤ **+0.05**
  （沿用 `C4`）。
- **J6 前沿与负对照**：六臂在 9+3 档全列出；U0→U1→U2→U3 的
  `(calls, dyn)` 按 §1 偏序单调不增且 U3 为 (0,0)；
  如实登记每臂汇总 EM / bpc / us / state 与 `reclaim_pct`；
  U3 作为「0 内容打分是否仍可行」的证伪证据（EM 若掉回 `p0-sgc`
  水平，则登记**纯度上界的结构性代价**，不包装成成功）。
- **J7 不挑档**：候选在 recall **每一档** EM 差 ≥ −0.05（对 U0）、
  quality **每一档** bpc 差 ≤ +0.05（对 U0）；六臂逐档读数全列。
- **J8 齐全与纪律**：① `README.md` 目录索引、`ITERATION_SUMMARY.md`
  总账补登本轮；② 按触发条件在 `docs/CLAIMS.md` **追加一条**
  `已证·机制对照` 条目并满足 `claims_index_check.py` C1–C8；
  ③ 只读 git 核验：`main`、`EXPECTED_GATES`、`.gitignore`、
  `simplcore/` 算子、README §9、`CLAIMS.md` 原表行、`FINAL_*` /
  `PORT_*` / `WIRING_RANK_*` / `GAP_DIAGNOSIS_*` 既有读数与判据
  **全部未改**；④ 署名恒 `kino-koki`。

### 「可视为 SGC」的触发与口径（产物前声明）

> 若 **J0–J8 全过**，则按用户本轮授权，把最佳候选登记为
> **「可视为 SGC：自身纯度更大、同时更强、保持状态与便宜」**，
> 依据是它把内容成对打分回收了 ≥50% 而召回/状态/成本/质量四轴全部守住。
>
> 该判定**仅限本机制对照口径**（冻结混合器 + 闭式 ridge、tiny 规模、
> 2 vCPU 无 torch/GPU、L ≤ 2048）：**不写入 `SimplCoreConfig` mixer
> 白名单、不改 `registry.mixer_kinds`、不改主名、不落地 torch 算子、
> 不等于规模化真训结论**；规模化第 1 步仍 `NOT_EXECUTED`。
>
> 若有任一闸判负 ⇒ **不触发**，如实登记「纯度更大但未满足全部条件」，
> 不按结果改判据、不追加正面 CLAIMS 条目。

## 4. 边界（不可冲抵）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 规模化结论。
- 2 vCPU / 无 torch / 无 GPU；`us_per_token` 台内相对成本，
  绝对 wall-clock 不外推；L 档远小于 32k / 128k / 1M。
- 与 `purity_budget` 台、深度轴七闸（G1–G7 5 PASS / 2 FAIL）、
  P0 布线秩诊断（TRIGGER）、P1 端口化（H1–H6 4 PASS / 2 FAIL）、
  最终迭代（I0–I8 6 PASS / 3 FAIL）、收口后诊断（SUPPORTED）、
  `longctx_sgc_bench` / `real_corpus_sgc_bench` 既有各台
  **并列登记、不冲抵**；既有判据结论不变，§9 不撤销。
- Loom 3.19–3.25× 是等价算力、同尺寸吞吐只有基线 85–95%；
  本台不宣称任何算力/吞吐倍率。
