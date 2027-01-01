# P0 诊断报告：布线秩探针把「路由塌缩」变成了数字

> 测量口径产物前固定在 `WIRING_RANK_PREREG.md`，由 `wiring_rank_check.py`
> 原样复算（`WIRING_RANK_CHECK.json`：TRIGGER）。全部读数来自本轮真实实跑
> `WIRING_RANK_RESULTS.json`，不改算子、不产生质量宣称、不冲抵既有台。

## 结论：触发

36/36 个调制矩阵的 **r90 = 1**（主判据均值 **1.0 < 2**），触发预注册判据：
**「再加标量旋钮」这条路线被理论关闭**，已按用户文档指示在 `docs/CLAIMS.md`
追加一条状态为 `判负` 的条目（原表任何行不改写、不回填、§9 不撤销，
`claims_index_check.py` C1–C8 全 PASS）。

## 三条测量（36 主样本 + 36 对照样本，全列出）

| 指标 | 主口径均值 | 对照列（codec.Wgate） | 读法 |
|---|---|---|---|
| r90（90% 能量秩） | **1.0** | 1.0 | 门向量张成空间退化到 1 维 |
| 熵秩 exp(H) | 1.0498 | — | 与 r90 一致 |
| thr_rank（σ_i/σ_1>0.01） | 8.0 | — | 见下方诚实说明 |
| 跨 token port 余弦距离 | **0.006293** | 0.006634 | ≈0，所有 token 几乎同一个 port |
| 非平凡门控占比 \|g−0.5\|>0.1 | **0.01865**（1.9%） | 0.016737 | 98% 门值贴在均匀点 |
| 伯努利熵 / ln2 | **0.994498** | — | 几乎完全在均匀点 |

**thr_rank=8 的诚实说明**：σ_i/σ_1 > 0.01 的个数是 8（M=8），说明存在小幅
扰动方向，并非严格数学秩 1；但 90% 以上能量集中在第一个奇异值，r90=1，
熵秩 1.05，三条秩口径一致。这个"小幅扰动"如实登记，不掩盖、不改写主判据。
`WIRING_RANK_RESULTS.json` 里每个样本都存了完整奇异值列表与归一化能量，
可逐样本复核。

## 这意味着什么

Loom 诊断的是「pre-LN 下节点门控 C=gg'^T，布线秩 ≤1，只能整行整列开关」；
本仓的逐基 sigmoid 门对整个核施加标量、层间只有固定残差相加（文档称
"比 rank-1 节点门控还弱"）。探针把它坐实成数字：

- 每个 token 的门向量几乎同向（余弦距离 0.0063）、几乎全在 0.5 均匀点
  （熵 0.9945·ln2、非平凡 1.9%）⇒ 门向量张成空间 1 维；
- 与历史台账的「λ→0.982、路由熵→ln4、自由度退回均匀解」
  （`docs/CAPACITY_UTILIZATION.md`）**数字化交叉印证**，属并列登记、不回填；
- 因此再给优化器更多**标量**旋钮，仍是在同一个 1 维方向上调幅度，
  无法画出非矩形连线（Loom 定理 2.4 的 Θ(w) 头/reader 代价）。
  ⇒ 按预注册判据，该路线关闭。这与上一轮深度轴七闸的
  **5 PASS / 2 FAIL** 并不矛盾：诊断解释了为什么"加旋钮"没用，
  也解释了上一轮 P1 端口化/深度轴总线在冻结特征口径下没拿到增益。

**下一步方向（不属本轮验证）**：文档给的出口是「原语必须是按槽的向量端口
而非标量门」，以及规模化真训（30–100M / 1B token、官方基线内核）——
本环境 2 vCPU 无 torch/GPU，标 `NOT_EXECUTED`。

## 边界（必须随结论一起读）

- **不是对 Loom 定理的证明或否证**：`G_l ∈ R^{T×M}` 是 token×basis 的
  门调制矩阵，其有效秩是「门向量张成空间维数」的可测代理；Loom 的
  `C=g g'^T` 是 reader×writer 布线矩阵，两者并列登记、不冒充等价刻画。
- 无 torch ⇒ `capacity.py:GateCache` 类未实例化，按
  `sgc.py:801-810` 的 `gate = sigmoid(gate_proj(h))` 公式用冻结正交行组
  逐位同构复刻；纯测量、非梯度真训。
- 不改 `registry.mixer_kinds` / `SimplCoreConfig` / `EXPECTED_GATES` /
  `.gitignore` / 任何算子/判据/主干 `main`；§9 不撤销。
- 与 `purity_budget` 台、本轮深度轴七闸、`longctx_sgc_bench` /
  `real_corpus_sgc_bench` 各台并列登记、不冲抵；G1–G7 结论不变。
- Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，本台不宣称算力倍率。

## 复跑

```bash
cd experiments/depth_bus_open_sgc
python3 wiring_rank_probe.py --out WIRING_RANK_RESULTS.json
python3 wiring_rank_check.py
python3 scripts/claims_index_check.py      # 仓库根，验证 CLAIMS 条目
```
