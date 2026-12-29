# 并发流式服务回路：向量化爆流 + 任意时刻热迁移

> 证据：`docs/CONCURRENT_SERVING.json`、`docs/CONCURRENT_SERVING_CHECK.json`（8/8）；
> 复现 `scripts/sgc_concurrent_serving.py`、`scripts/concurrent_serving_check.py`。
> **本轮全部是正面能力，无判负轴、无新负面证据、不作 LM 质量宣称。**

---

## 0. 结论（7 门 PASS）

前两轮把流式核做到算子级（融合 IIR 20 状态、统一权重导出、LTI/LTV
双模式）。本轮抬到**部署级**：B 路会话共享一次 `(M,B,D)` 向量化状态
推进，任意时刻可序列化/恢复单路状态，输出 logits 与全量并行核重算
逐位一致。

| 维度 | 读数 |
|---|---|
| R1 通路等价 | LTI **3.109e-15**、LTV **9.655e-15** |
| R2 无交叉污染 | 8 路并发 ↔ 单跑，状态+logits LTI 3.553e-15 / LTV 1.110e-15 |
| **R3 向量化爆流** | B=1→64 每会话每 token **0.024404→0.002619 ms（9.3×）**；LTV **0.013426→0.001219 ms（11.0×）** |
| R4 长爆流 | 64 路 × 4096 token，LTI 0.16375 ms/步、LTV 0.07981 ms/步，状态恒定、finite |
| R5 热迁移 | 10240/4096 B blob → 新实例 512 token，3.553e-15 / 1.554e-15 |
| R6 便宜 | 64 路状态 655360 B 常数；KV cache 在 L=65536 时 8589934592 B（**13107×**） |

## 1. 为什么这叫「稳定爆流」

- 状态按会话线性但**每路 O(1)**，与上下文长度无关；
- 状态推进是 `(M,B,D)` 一次向量化逐元素乘，**没有 Python 逐会话循环**；
- B 从 1 涨到 64 时「每会话每 token 成本」**不升反降**（向量化摊薄
  9.3×/11.0×），整批每步仅从 0.024 ms 增至 0.16 ms；
- 64 路 × 4096 token 连续推进（共 262144 token），吞吐稳定、状态字节
  起止一致、数值有界；
- 任意会话**热迁移**（序列化 → 新实例 → 继续）逐位一致，
  可直接用于负载均衡 / 故障转移 / 跨可用区会话搬迁。

## 2. 守住 SGC 本质

常数 ρ/θ（LTI）或输入依赖极点 `a_t`（LTV）均落在谱核族内；
无 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache；
读出是共享线性头 `(D,62)`，零新增算子；权重由训练侧同名函数导出
（沿用 `sgc_stream_core.export_from_cfg`）。

```
LTI: new = A·y1 + B·y2 + u_t,  p = ρ_p·p + (1−ρ_p)·u_t
LTV: h_t = a_t·h_{t−1} + u_t          （a_t 由每路自己的 z_t 派生）
logits_t = mix_t @ head,  mix_t: (B,D) → (B,62)
```

## 3. 方法与纪律

**两轮并列登记、不挑好看的档**：首轮无预热读数完整保留在
`throughput_first_pass_no_warmup`；加 512-token 预热段消除冷启动效应
后正式测量，**判据原样未改**。与「共享 CPU 微基准不可靠」
的方法学发现同构。

R1 用**全量并行核重算**（`parallel_kernel` + `conv_parallel`，
或 `ltv_parallel_cumsum` 显式 cumsum）做白盒对偶，
不是"两边都跑同一个流式递推"的循环论证。

## 4. 交付与状态

`scripts/sgc_concurrent_serving.py`（服务回路 + 爆流压测）、
`scripts/concurrent_serving_check.py`（8 门）、
`docs/CONCURRENT_SERVING.json`、`docs/CONCURRENT_SERVING_CHECK.json`、
本审计，以及 README / CLAIMS / CHANGELOG / MANIFEST /
CI 接入（77 → **78** 步）。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（78/3/4）、`concurrent_serving_check` 8/8、
`stream_core_check` 8/8、`burst_stream_check` 8/8、其余自证全 8/8、
`--check` 21/21、`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 5. 边界

- **不作 LM 质量宣称**：纯前向服务回路能力自证，不训练、不测 GPU 吞吐；
  共享线性读出头只用于通路等价验证，不代表生成质量。
- tiny 形状 d=64 / V=62；不进 ICML 200M 主表、不与既有各台冲抵；
  轴 T~AF 各台并列；失败配置全登记不删、不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 不挑战也不改写主判据 `DENIED`、+0.02 稳定真实 LTV 机制差距、
  稳定翻盘需 ≥0.0484 bpc 等结论；前两轮正面补丁继续有效。
- **README §9 不撤销**；门禁 100% ≠ 整体生产可用度 100%。
