# P0 诊断预注册：Loom 式布线秩探针（纯测量、零风险）

> 本文件在**任何读数产出之前写定**。承接上一轮 `REPORT.md` 的"下一步 1"，
> 依据用户文档的 **P0 诊断（零风险）** 档：复用已有 `gate_cache` 做 Loom 式
> 「布线秩探针」，把"路由塌缩"从感受变成数字。不改算子、不改判负轴、
> 不改主干、不产生质量宣称。判据由 `wiring_rank_check.py` 原样复算。

## 1. 复用什么、如何复刻（无 torch 的诚实边界）

`simplcore/core/arch/sgc.py:801-810` 中 `gate_cache.push(gate)` 的 `gate` 是

```python
gate = torch.sigmoid(self.gate_proj(h))      # (..., M)，逐基 sigmoid 门
```

`capacity.py` 的 `GateCache` / `attach_gate_cache` / `collect_gates` 是训练期
收集各层门值的容器，语义是「每层一个 (T, M) 门值矩阵」。
本环境 **无 torch**（`import torch` 失败），因此不实例化 `GateCache`，而在
纯 numpy 对照台按**逐位同构的公式**复刻收集：

- 冻结 `W_gate_l = B.ortho(rng, M, D)`（与 `codec.Wgate` 同族正交行组），
  每层 l=0..3 一组，替代 `gate_proj` 的权重；`x_t = codec.E[w[t]]`；
- `g_t^l = σ(W_gate_l @ x_t) ∈ R^M`，**逐 token 收集、堆叠成调制矩阵**
  `G_l ∈ R^{T×M}`（T = 窗口长度、M=8 阻尼振荡基）。
- 语料 `corpus.txt` 的 char 级 ids 与上一轮 `purity_budget` 台同源；
  `Codec(1000+seed)`、`Wgate` 与 `longctx_sgc_bench` 同源。

**并列登记、不冒充理论等价**：Loom 的 `C = g g'^T` 是 reader×writer 的
布线矩阵、秩 ≤ 1（定理 2.4 要求 Θ(w) 头/reader）。我们的 `G_l` 是
token×basis 的**门调制矩阵**，其有效秩是「门向量张成空间维数」的可测代理，
不是定理的等价刻画；本文档只做诊断测量，不声称证明或否证 Loom 定理。

## 2. 三条测量（口径产物前固定）

1. **布线秩（主）**：对 `G_l` 做 SVD，记 `p_i = σ_i²/∑σ²`。
   - `r90` = 最小 k 使 ∑_{i≤k} p_i ≥ 0.9（**主判据**）
   - `entropy_rank` = exp(−∑ p_i log p_i)（并列登记）
   - `thr_rank` = #{i : σ_i/σ_1 > 0.01}（并列登记）
2. **跨 token port 余弦距离**：同窗口内不同 token 门向量两两
   `1 − cos(g_i,g_j)` 的上三角均值；≈0 ⇒ 所有 token 用同一个 port。
3. **非平凡门控占比**：`|G−0.5| > 0.1` 的元素占比；并列登记
   平均伯努利熵 / ln2（1 = 完全均匀点，0 = 完全选择）。

样本：L ∈ {128, 256, 512} × seeds {1,2,3} × 层 {0,1,2,3} = **36** 个 `G_l`。
稳健性对照列：用 `codec.Wgate` 直接生成（`MambaArm` / `CollisionAwareHashArm`
selective 用的正是它），**不进主判据**，只并列登记。
全部样本全列出，不挑档、不按结果改阈值。

## 3. 触发判据（产物前固定）

> **若 `r90` 在 36 个样本上的均值 < 2**，则判定「再加标量旋钮」这条路线
> 被理论关闭（门向量张成空间退化到 ≤1 维，与 Loom 的 rank-1 节点门控同病），
> 按用户文档指示在 `docs/CLAIMS.md` **追加一条**状态为 `判负` 的条目：
> 不改写原表任何行、不回填历史表述、不撤销 §9；证据文件指向本轮
> `WIRING_RANK_RESULTS.json`，关键读数用其中精确子串（满足
> `scripts/claims_index_check.py` 的 C1–C8）。
>
> 若均值 ≥ 2，则**只登记读数、不写 CLAIMS.md**，如实给出结论口径不变。

附带如实登记：跨 token port 余弦距离、非平凡门控占比的均值与逐样本值，
用于交叉验证主判据（不参与触发条件）。

## 4. 边界（不可冲抵）

- 纯测量：不改 `registry.mixer_kinds`、不改 `SimplCoreConfig`、不改
  `EXPECTED_GATES`、不改 `.gitignore`、不改任何算子/判据/主干 `main`。
- 2 vCPU / 无 torch / 无 GPU；冻结投影 + 闭式测量，**不是梯度真训**，
  不等于 30–100M / 1B token 或 350M / 5B 的规模化结论。
- 与上一轮 `purity_budget` 台、本轮深度轴七闸、`longctx_sgc_bench` /
  `real_corpus_sgc_bench` 各台**并列登记、不冲抵**；`§9` 不撤销。
- Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%；本台不宣称算力/吞吐倍率。
- 本探针不产生任何质量宣称、不改变上一轮 G1–G7 的 5 PASS / 2 FAIL 结论。
