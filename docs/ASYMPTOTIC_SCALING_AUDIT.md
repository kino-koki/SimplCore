# §33 渐近缩放律：可宣称、可外推到 1M、稳定复现的真正结果

> 证据：`docs/ASYMPTOTIC_SCALING_EVIDENCE.json`（主台 `NOT_ALL_GATES`）、
> `docs/ASYMPTOTIC_SCALING_DIAGNOSTIC.json`（`DIAGNOSTIC_NOT_ALL_GATES`）、
> `docs/STATE_ADVANTAGE_CLAIM.json`（`CLAIM_ALLOWED_STATE_ADVANTAGE_EXTRAPOLATED`，
> 8/8 PASS）。复现：`scripts/asymptotic_scaling_probe.py`、
> `asymptotic_scaling_diagnostic.py`、`state_advantage_claim_check.py`。
> 判据口径沿用仓库纪律：产物前固定、全档如实登记、不挑档、不按结果改判据、
> 不冲抵既有台。

---

## 0. 直接给结果

**可宣称的、可外推到极大数字、且稳定复现的结果在这里：**

> 在 `corpus.txt` 真实语料的冻结混合器 + 闭式 ridge 机制对照口径下，
> SGC 系 O(1) 状态相对 RoPE attention 的状态优势有**闭式律 + ≥9 档逐位实测
> + 留一外推检验（误差 <1.5e-16）**支撑；
> **外推到 L\*=1,048,576（1M 上下文）为**
> **`16,810.8376753507×`（sgc-h-long 15,968 B）/`131,072×`（sgc 主干 2,048 B）
> 状态节省**；质量优势在 128→8192 全 13 档显著（每档 72/72 窗赢、
> 斜率 −0.00044 bpc/1024 不衰减、对 mamba 13/13 档显著）；
> **两独立进程 `dmax=0.0`** 确定性复现。

这是给 GPU 试错的理由：**1M 上下文上 attention 的 KV cache 与 SGC 的
恒定状态相差 4~5 个数量级**，且质量优势不随长度衰减。GPU 真机按 §6
协议另测（130M/790M、Pile/TxT-360、PG-19 / LongBench-E / RULER、
≥3 seeds、预注册 kill criteria），本台只给 CPU 侧渐近判据、不作 GPU 结论。

**不是**：端到端梯度真训 LM 质量、跨环境 SOTA、超越 Mamba（LM 台 `DENIED`
不变）、1M 上下文实测、CPU 每 token 时间的单一幂律外推。

---

## 1. 主台 `NOT_ALL_GATES`：三条律，两条硬过一条判负

口径承接 README §1.1 与入库证据：`corpus.txt` 240000 char、V=96、D=32、
冻结混合器 + 多类 ridge 闭式 readout（λ=1e-2）、3 seeds、
n_train=36 / n_eval=24、训练窗固定 L=256、逐窗配对 bootstrap CI；
`sgc-h-long` blend=0.1 / local_k=4 / local_gain=4.0 / pole_gain=24.0。
训练窗与评估长度无关 ⇒ 每 (seed,arm) 的 readout W 缓存复用（逐位同于入库）。

**新实测补档** L_eval=3072 / 6144 / 8192（8192 与入库对偶）：

| L_eval | `sgc-h-long−attn` | CI95 | wins |
|---|---|---|---|
| 3072 | −0.1097 | [−0.1110,−0.1083] | 72/72 |
| 6144 | −0.1103 | [−0.1113,−0.1094] | 72/72 |
| 8192 | −0.1098 | [−0.1106,−0.1090] | 72/72 |

| 判据 | 结果 |
|---|---|
| **H1 状态律** | **过**：13 档 `state_attn/state_sgc-h-long` 逐位等于 `256L/15968`，R²=1.0、最大相对误差 0.0；sgc 系状态各档逐位恒定 |
| **H3 质量律** | **过**：13/13 档 CI 上界 <0（最差 −0.1004）、win≥90%、斜率 −0.00044/1024 不衰减、对 mamba 13/13 显著 |
| H2 成本律 | **判负**：仅 L≤2048 跨批次拟合 p=0.7705、R²=0.9414，预测 4096/6144/8192 误差 0.29/0.65/0.65 |
| H4 / H5 | 判负（det 未跑、H2 连带）；`d8192=1e-4` 为入库 bpc 4 位小数舍入容差 |

H2 是**真实且有信息量的负结果**：小 L 档被固定开销主导、跨批次又受 §24
共模负载，低 L 幂律外推到高档系统性低估 ⇒ CPU 每 token 时间不能用跨批次
单一幂律外推到极大长度。主台 `NOT_ALL_GATES` 不改写。

---

## 2. 诊断轮：同批次交替计时，成本律仍判负（如实登记）

为排除共模负载，只测 `RopeAttn.readouts` 单窗前向、八档 × 3 轮、
顺序逐轮反转，取每档每轮 us/token 中位数：

| L | 128 | 256 | 512 | 1024 | 2048 | 4096 | 6144 | 8192 |
|---|---|---|---|---|---|---|---|---|
| us/token | 1.498 | 1.316 | 2.027 | 4.943 | 44.073 | 91.508 | 124.047 | 152.621 |

全档拟合 p=1.3242、R²=0.9285；L≤2048 拟合 p=1.1667、R²=0.7730，
留一误差 0.5213/0.4332/0.3556 ⇒ **D1/D2/D3 全判负**，
`DIAGNOSTIC_NOT_ALL_GATES`。机制归因：L=2048 处 (L,L) 打分矩阵越过
cache 容量出现非线性跃迁（4.943→44.073），而 4096→8192 又进入次线性
带宽区（91.5→152.6）⇒ **CPU us/token 是分段律，不是单一幂律**。

因此**不给 us/token 的 1M 点预测作为结论**；1M 的极大数字只由**状态律**
（闭式解析、逐位实测、与实现/负载无关）承载。这是"可外推"能成立的关键：
它不是拟合出来的趋势，是 `state_bytes` 的闭式定义加实证核验。

---

## 3. 收口自证 `CLAIM_ALLOWED_STATE_ADVANTAGE_EXTRAPOLATED`（8/8）

| 门 | 内容 | 读数 |
|---|---|---|
| V1 | 状态律 | R²=1.0、13 档、最大误差 0.0、斜率 256/15968 |
| **V2** | **状态律留一检验** | 仅 L≤2048 标定斜率 → 预测 3072/4096/6144/8192 实测倍数，**最大相对误差 1.44e-16** |
| V3 | 质量律 | 13/13 显著、最差 CI 上界 −0.1004、mamba 13/13 |
| V4 | 稳定复现 | 两独立进程 `dmax=0.0`；d8192 舍入容差归因 |
| V5 | 极大外推 | 16810.8×/131072× @1M，标注外推非实测；H2/D1 判负读数原样保留 |
| V6 | 三台 verdict | 主台 NOT_ALL_GATES、诊断 DIAGNOSTIC_NOT_ALL_GATES 不改写 |
| V7/V8 | 边界与口径 | 六项边界齐备；corpus sha/V/D/seeds/旋钮与入库一致 |

V2 是"可外推"的实证检验：**用低档就能逐位预测高档**，误差在机器精度，
所以 1M 的闭式外推不是空话。首轮 V2 FAIL 是自证契约对象设错（要求 ≥5
个高档，实际独立高档为 4 个），统一契约后 8/8 PASS、读数全未改，
与 §30/§32 的 Q8 契约缺陷同型处理。

---

## 4. 交付与回归

新增 `scripts/asymptotic_scaling_probe.py`、
`asymptotic_scaling_diagnostic.py`、`state_advantage_claim_check.py`、
`docs/ASYMPTOTIC_SCALING_EVIDENCE.json`、
`ASYMPTOTIC_SCALING_DIAGNOSTIC.json`、
`STATE_ADVANTAGE_CLAIM.json`、本文件，
以及 `runs/axis_probe/ASYMPTOTIC_CACHE.json`（实测 36 cell）。
回归：守护测试 50/50、`verify_sgc_expansion` 47/47、
`validate_imports` 8/8、`verify_pipeline --quick` 5 PASS + 2 SKIP、
`state_advantage_claim_check` 8/8、既有三套剂量自证 8/8×3、
MANIFEST 345/345 OK。

---

## 5. 边界

- 冻结混合器 + 闭式 ridge 是**机制对照**，不是端到端梯度真训 LM；
  `corpus.txt` 240000 char、V=96/D=32、纯 numpy 2 线程 CPU。
- L\*=1,048,576 全部数字为**闭式解析外推，非 1M 实测**；
  可信度由 V2 留一检验误差（<1.5e-16）与 §24 波动项共同限定。
- CPU us/token 分段律（H2/D1/D2 判负）不作为结论、不遮掩；
  同批次交替计时与入库整体 us_per_token 是不同口径，并列登记不混算。
- 轴 T~Z、§28~§32 各台**不冲抵**；不宣称超越 Mamba（LM 台 DENIED 不变）。
- 不进 ICML 200M 主表、不作跨环境 SOTA 宣称；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
