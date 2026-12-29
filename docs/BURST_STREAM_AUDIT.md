# 补丁：融合 IIR 流式解码器 —— 便宜 + 强 + 稳定爆流能力

> 证据：`docs/BURST_STREAM.json`、`docs/BURST_STREAM_CHECK.json`（8/8）；
> 复现 `scripts/sgc_burst_stream.py`、`scripts/burst_stream_check.py`。
> **本补丁不含任何判负轴、不新增负面证据、不作 LM 质量宣称。**

---

## 0. 结论（7 门 PASS）

把训练侧已成立的**谱核线性融合**接到推理侧 **O(1) 流式路径**，
得到同时「便宜 + 强 + 稳定爆流」的正面能力：

| 指标 | 读数 |
|---|---|
| 流式状态 | **36 → 20** 个 d 维状态（**−44%**），18432 B → **10240 B** |
| 并行↔流式对偶 | **1.554e-14**（<1e-10） |
| hk2 零额外状态复用 | **1.510e-14** |
| 长流式 L=65536 | `ms/token` 0.0175~0.0196（波动 <1.12×）、状态恒 10240 B、`finite=True` |
| 状态幅值 | 全程 ≤21.6，ρ<1 保证不发散 |
| 跨实例迁移 | 10240 B blob → 新实例重放 2048 token **maxdiff=0.0** |
| KV cache 对照 | L=128 时 262144 B、L=65536 时 **134217728 B**（13107× SGC） |

## 1. 数学（SGC 本质全守住）

```
h[n] = ρⁿ·sin((n+1)θ)/sinθ,  a = 2ρcosθ, b = −ρ²
y_t  = a·y_{t−1} + b·y_{t−2} + u_t          （M=8 个二阶复极点核）
hk2_t = y_{t−1}                              （**零额外状态**，复用 y_{t−1}）
p_t  = ρ_p·p_{t−1} + u_t                     （K=4 个实极点核，一阶）
hs_t = Σ_m coef_m·g_m·y_m,t,  hp_t = Σ_p w_p·p_p,t
                                              （gain / 极点权重吸收进读出）
```

常数 ρ/θ ⇒ **LTI**；无 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache；
状态与 L 无关；对数域并行训练（Toeplitz/FFT 融合核）与二阶 IIR 流式
推理严格对偶；**零新增参数**（gain、coef、w_bank 全由 ρ 与常数解析派生）。

朴素「每个核独立递推」需要为 hk 与 hk2 各跑一遍二阶递推
（4M+K = 36 个状态），而 `hk2_t = y_{t−1}` 让它零成本复用 ⇒
**状态数与每 token 乘加同时降 44%**。这是融合轴在**推理侧**的对应物：
训练侧把两次 conv 合一次，流式侧把两遍递推合一遍。

## 2. 七门判据（产物前固定，产出后不改）

- **S1 强（精度）**：流式输出 == 并行 Toeplitz 融合核卷积，`1.554e-14`。
- **S2 便宜**：朴素/融合状态 36/20，`hk2 ≡ y1[t−1]` 对偶 `1.510e-14`。
- **S3 稳定爆流**：六个长度（128…65536）状态字节全 10240，
  `ms/token` 最大/最小 < 1.35×（实测 1.12×）。
- **S4 长流式稳定**：L=65536 无 NaN/Inf、`max|state|` ≤21.6 有界。
- **S5 状态迁移**：序列化 10240 B → 新实例 → 后续 2048 token 逐位一致。
- **S6 便宜对照**：Transformer KV cache `2·L·d·n_layers·8` 线性增长，
  SGC 常数；128→65536 比值 512 精确成立。
- **S7 纪律**：全档全列、不挑档、不按结果改判据、不冲抵、§9 不撤销。

## 3. 与既有各台的关系（**不冲抵**）

本补丁是**纯前向能力自证**：不训练、不测 GPU 吞吐、不改任何质量读数。
它不挑战也不改写「主判据 `DENIED`」「+0.02 稳定真实 LTV 机制差距」
「稳定翻盘需 ≥0.0484 bpc」等既有结论；反超 Transformer
（−0.5260 / 108 全赢）与最优标定收窄 85.8% 属既有正面读数，
本补丁不把它们算作新宣称。

## 4. 信息架构补丁（按「打补丁搞下来」的要求）

`README.md` 首屏 ⑥~⑯ 十一轮判负轴条目**降级归档**到
`docs/AXIS_ARCHIVE_INDEX.md`：**原文完整保留、不删除、不改写、不冲抵**，
`docs/CLAIMS.md` 状态表与 CHANGELOG 各章节继续有效。
首屏只留口径边界、已成立的正面结论与本能力入口。

## 5. 交付与状态

`scripts/sgc_burst_stream.py`（正面能力实现 + 压测）、
`scripts/burst_stream_check.py`（8 门）、`docs/BURST_STREAM.json`、
`docs/BURST_STREAM_CHECK.json`、`docs/BURST_STREAM_AUDIT.md`、
`docs/AXIS_ARCHIVE_INDEX.md`，以及 README / CLAIMS / CHANGELOG /
MANIFEST / CI 接入（75 → **76** 步）。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（76/3/4）、`burst_stream_check` 8/8、
`claims_index_check` 8/8、其余自证全 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 6. 边界

- **不作 LM 质量宣称**：纯前向能力自证，不训练、不测 GPU 吞吐。
- tiny 形状 d=64；不进 ICML 200M 主表、不与既有各台冲抵；轴 T~AF
  各台并列；失败配置全登记不删、不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
