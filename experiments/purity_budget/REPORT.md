# 纯度预算合同：放弃一定纯度，能否兼顾能力与便宜？

> 依据 `simplcore.md` 在本地新做的四臂对照；判据产物前固定在 `PREREG.md`，
> 由 `check.py` 原样复算（`CHECK.json`：C1–C5 全 PASS，PREREG sha 未变）。
> 全部读数来自本轮真实实跑 `RESULTS.json`，不复用、不冲抵仓库既有各台。

## 结论：是，但要按预算合同标价

在**冻结混合器 + 闭式 ridge 读出头的机制对照口径**下，把纯度从 P0（时不变核）
放宽到 P1（1/k 层允许无 softmax 的线性成对打分 / 定容哈希槽 / delta 纠错），
**五条闸门全过**：召回能力涨了约 8 倍，而状态仍是 O(1)、台内每 token 成本只涨
1.5 倍、语言建模质量几乎不动。纯度确实从「禁令」变成了「可测的标价」。

| 臂 | 档 | 召回 EM | bpc | 状态 B | us/token |
|---|---|---|---|---|---|
| A `p0-sgc` | P0 | **0.0324** | 5.9425 | 8192 (O(1)) | 50.55 |
| B `p1-delta` | P1 | 0.2747 | 5.9515 | 19552 (O(1)) | ~76 |
| C `p1-spectral-delta` | P1 | **0.2731** | 5.9511 | 19552 (O(1)) | **76.60** |
| D `p3-softmax` | P3 | 0.19–0.57 | 5.943–5.946 | 随 L 增长 | 见 RESULTS |

**C1 能力**：C−A 召回配对差 **+0.2407**（648 条配对，bootstrap CI95 下界 > 0），
B−A 同向 +0.2423；P0 的 EM 在所有 9 个 (L, pairs) 档都只有 0–0.069，
**实证了文档「SGC 结构上没有成对打分、召回缺陷不是调参问题」**。
**C2 便宜（状态）**：P1 状态 19552 B = **2.387×** A，但在 L=256/1024/2048
全部恒定（O(1)），不随上下文增长；D 臂 KV cache 从 39104 B 涨到随 L 线性。
**C3 便宜（吞吐）**：C 台内 76.60 vs A 50.55 us/token = **1.515×**（阈值 3×）。
**C4 质量**：bpc C−A = **+0.0086**（108 窗配对，CI95 上界 ≤ +0.05），
即放弃纯度没有换掉语言建模质量。
**C5 纯度守卫**：AST 确认 P1 层无 softmax、无 (L×L) 打分矩阵；
成对打分只在 **1/4 层**（层占比 25%），softmax 只在 D 臂。

## 三条并列登记、不冲抵的观察

1. **P3 不是更好的答案**：D 臂短 L 召回最强（L=256,pairs=4 达 0.569），
   但状态随 L 增长（破 O(1)），长 L 高负载衰退到 0.153（L=2048,pairs=16），
   低于 P1 同档的 0.222。文档「纯度的全部代价」得到实测：**买 softmax 换来
   短窗优势，却丢掉结构优势和长程稳定**。
2. **文档的「唯一新赌注」在本台判负**：谱衰减 delta（C，槽值按 (ρ,θ) 快/慢
   两档遗忘）与常数遗忘（B）几乎持平，EM 0.2731 vs 0.2747、bpc 相同。
   按纪律如实登记，不按结果改判据、不挑档。
3. **能力不是免费的**：P1 状态是 P0 的 2.387×，台内成本 1.515×。
   这正是文档「把纯度写成预算合同」的意义——代价被量出来并标价，
   而不是藏在"纯度"信念里。1/k 层付槽表的钱，主干仍便宜。

## 边界（必须随结论一起读）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 的规模化结论（文档「下一关」仍空白）。
- 本环境 2 vCPU / 无 torch / 无 GPU；`us_per_token` 是台内相对成本，
  绝对 wall-clock 不外推；L 档 256–2048，远小于 32k / 128k / 1M。
- 可寻址层沿用仓内 P1 允许项的定容槽 + 严格校验门机制（单一真源口径），
  **不冒充新算子**；本轮新做的是分档合同、四臂堆栈、门控路由、谱遗忘臂、
  五闸门与配对 CI。
- 不改 `EXPECTED_GATES`、不改 `.gitignore`、不改既有算子；历史 `DENIED` /
  `NOT_EXECUTED` / README §9 全部保留不撤销、不回填；与本仓
  `longctx_sgc_bench` / `real_corpus_sgc_bench` 各台并列登记、不冲抵。

## 复跑

```bash
cd experiments/purity_budget
python3 purity_budget_bench.py --out RESULTS.json   # 正式档，约 7 分钟
python3 check.py                                    # 产物前固定判据，5 闸
```

## 云端附带复核（如实登记，不挑档）

新分支 `maint/purity-budget-contract` 用 `workflow_dispatch` 触发了仓库标准 CI
（run `52970870764`，head `7b55f4c`）：core 在第 7 步
`Production readiness gate (torch-free)` 退出 1 ⇒ run `failure`，
`package` / `full` 按 `needs: core` skipped。本地以 `git clean -Xdf`
模拟干净 checkout 后同命令复跑为 **224/224 PASS**，干净 GitHub runner 与
本地环境差异尚未定位，**不冒充全绿、不删失败记录**。

该 CI 断裂属工程落地问题，与本实验结论分开：五闸判据由 `check.py`
独立复算（本地 PASS），不依赖该 workflow 是否通过；`RESULTS.json` 的读数
全部来自本地真实实跑，不因云端 step 失败而改写。

**后续定位（原失败记录保留不删）**：根因是
`production_readiness_gate.py` 的 c52 硬断言 `"main" in local_branches`，
而 `actions/checkout@v4` 在非默认分支 `maint/*` 上只创建该 ref 的本地分支，
干净 runner 无本地 `main`。已按口径纠正为「登记与 git 实态逐项一致」
（比原判据更严格），同步 `MANIFEST.sha256`；本地正常态与无 main 态均
224/224、负对照能抓出不一致。完整实证链见
[`CLOUD_CI_ROOT_CAUSE.md`](CLOUD_CI_ROOT_CAUSE.md)。
