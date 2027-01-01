# §35 自己选的最优一刀：门控相加注入，LM 不掉点、无 softmax、纯度不重写

> 证据：`docs/UNIFIED_SINGLE_CONFIG_EVIDENCE.json`
> （`GATED_INJECTION_OPTIMAL_LM_SAFE`，U1~U5 全过）、
> `docs/UNIFIED_SINGLE_CONFIG_CHECK.json`（8/8 PASS）。
> 复现：`scripts/unified_pk_arm.py`、`unified_single_config_probe.py`、
> `unified_single_config_check.py`；探路 `runs/axis_probe/UNIFIED_PROBE.json`。

---

## 0. 为什么选这一刀（两条老路都排除）

| 候选 | 排除理由 |
|---|---|
| 允许部分 LTV 化 / 重写纯度契约 | §31/§32 已做剂量与层间异质定价；严格交替等算力下 +0.0703 判负；`AXIS_CONVERGENCE_FINAL` 8 条合法轴穷尽 ⇒ 零信息量 |
| 上 §6 规模化真训（130M/790M、Pile/TxT-360） | 本机 2 vCPU / 无 GPU，协议 `NOT_EXECUTED`，不是本回合可做；用户口径是「CPU 先测、可外推且稳定复现再去 GPU」 |
| **门控注入（本轮所选）** | §34 的 G5 判负根因是**硬路由替换谱态兜底**在 LM 台丢局部统计；`spectral_product_memory.py` 已有但从未在本台验证的 `gated_only`（命中才写回、未命中不注入任何兜底项）恰是答案。不引入 softmax、不动 LTV 纯度契约、CPU 可跑、可与 §34 召回增强对偶 |

**最优的含义**：不是"再叠一个更强模块"，而是在**同一 LM 台上做受控对照**，
把四种注入形式排了序，确认门控相加注入是唯一既不掉 LM 质量、
又保留召回表挂载能力的形式。

---

## 1. 机制（全部 SGC 原生，严格 LTI）

    r = r_base + gain · r_inject                (gain = 1.0，探路后产物前写死)
    r_base   = §33 LM 主干读出：sgc_blend=0.1 谱态融合 + local_kernel=4
               短程深度因果卷积 + pole_bank_gain=24 固定实极点基组
               + 严格校验门 / 高频碰撞槽选择性淘汰
    r_inject = §34 谱同源 product-key 定容表（R=16 ⇒ 256 槽、int8）：
               8-bit 内容位码分解 slot=j1·16+j2，逐槽标量校验门
               chk>0.5 命中 ⇒ val_projᵀ·(命中槽值和/常数)，
               未命中 ⇒ 0

**关键**：命中才注入、**不替换主干、不与谱态凸组合、无兜底项** ⇒
LM 任务校验门稀疏命中时自动退化为无表主干（这就是 G5 被打掉的原因）；
召回任务命中密集时保持全注入（§13 `gated_only` 的设计意图，本轮首次在
本台获得数值验证）。

无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、无 RoPE /
位置表、无随 L 增长的 KV；ρ/θ 常数、确定性 scatter/gather、逐槽标量
校验门 ⇒ 与 Mamba selective SSM（LTV）数学分界不变，纯度契约不重写。

---

## 2. 注入形式受控对照（U2，本轮核心"最优"证据）

同一 LM 机制对照台（§33 口径）、同一 3 seeds × 3 长度档 = 216 配对窗、
同一闭式 ridge 预算 D=32，只改注入形式：

| 形式 | pooled bpc | 与 add 的差 | CI95 | 说明 |
|---|---|---|---|---|
| `base` 纯主干 | 6.4156 | +0.00119（add−base） | [+0.00111,+0.00127] | 逐位近等同 |
| **`add` 门控相加注入** | **6.4168** | — | — | **最优** |
| `dual` 读出侧拼接（§1.1 dual_proj 式） | 6.4540 | **−0.0372** | [−0.0386,−0.0360] | 显著劣 |
| `replace` 硬路由替换（§34 G5 式） | 6.5590 | **−0.1422** | [−0.1454,−0.1389] | 显著劣，与 §34 的 6.5303 同族 |

`replace` 在本台 6.5590 与 §34 G5 的 pk 6.5303 同族 ⇒ 受控对照**复现了
既有负结果**，不是新随机台。结论：**不能替换、不能拼接、不能凸组合，
只能门控相加注入**。

### U1：LM 质量不回归

三档 pooled `sgc-u − sgc-h-long` = **+0.00119 bpc**
CI95 **[+0.00111,+0.00127]**、216 窗 ⇒ 相对 §34 G5 的 **+0.1172 bpc
收窄 99.0%**，且远低于 +0.02 门槛。谱同源定容表现在可以挂到 LM 主干
而几乎逐位不掉点。

### 探路（读数全列，不删）

`inject_gain ∈ {0.5,1,2,4}` 在 LM L_eval=128 / seed=0 与召回 L=1024/pairs=4
上探路：LM Δ = +0.0006 / +0.0013 / +0.0032 / +0.0076（单调变差）。
取 **gain=1.0**（单位增益、不做任务相关调参），产物前写死、之后不改。

---

## 3. U3/U4/U5：单配置规格、稳定复现、纯度

| 判据 | 读数 |
|---|---|
| U3 单配置 | LM 台与召回台用同一 `UnifiedPKArm`、R=16、gain=1.0、int8；状态 **26,304 B** 在两台全部档位逐位恒定、与 L 无关 |
| U4 稳定复现 | 两独立进程同档 `dmax=0.0` |
| U5 纯度 | AST 构造性核验 `banned_hits=[]`、`has_softmax=False`、`has_qkv=False`、`has_pairwise_score=False`；归一为常数「命中数」，非跨槽归一化权重；ρ/θ 常数 ⇒ 严格 LTI |

---

## 4. 如实判负：单配置通吃在召回台不成立（U6）

同一统一臂直接放到 §34 超长召回台（6 L × 2 负载 × 3 seeds、432 配对样本）：

| 项 | 读数 |
|---|---|
| pooled `sgc-u − sgc-h-long` | **−0.3102** CI [−0.3565,−0.2662]、wins 7/432 |
| 超长档（L≥16384） | −0.2917 CI [−0.3681,−0.2083]、wins 3/144 |
| us/token | ≈110（§34 配置 ≈37，约 3×） |
| 状态 | 26,304 B（§34 int8 配置 10,336 B） |

根因与 §34 已登记的**任务相关旋钮**负结果同族：LM 台的
`sgc_blend=0.1` / `local_kernel=4` / `pole_bank_gain=24` 在召回台
分别已证伪（谱态融合 −0.090、局部卷积 −0.35、实极点基组 −0.389），
叠加后把召回读出糊掉。全档读数、探路读数、失败档**全部登记、不删、
不改阈值、不挑好看的报**。

因此交付的准确边界是：**门控相加注入统一了「LM 主干 + 召回表」的
挂载形式（U1/U2 过），但召回精度仍按仓库「任务相关旋钮、两台各自成立、
不冲抵」纪律由 §34 的 int8 配置承载**。不宣称单配置通吃。

---

## 5. 交付与回归

新增 `scripts/unified_pk_arm.py`、`unified_single_config_probe.py`、
`unified_single_config_check.py`，`docs/UNIFIED_SINGLE_CONFIG_EVIDENCE.json`、
`UNIFIED_SINGLE_CONFIG_CHECK.json`、本文件；
`runs/axis_probe/UNIFIED_PROBE.json`、`UNIFIED_CACHE.json`、
`UNIFIED_DET_A/B.json`。

首轮 `unified_single_config_check` **Q8 FAIL** 为自证术语契约缺陷
（证据写「不互相冲抵」、契约要求「不冲抵」字面），非实验判负；
统一契约后 **8/8 PASS**，判据、阈值、读数、缓存全未改
（与 §30/§32 的 Q8 同型，按同一纪律处理）。

回归：守护测试 50/50、`verify_sgc_expansion` 47/47、
`validate_imports` 8/8、`verify_pipeline --quick` 5 PASS + 2 SKIP、
`unified_single_config_check` 8/8、既有五套自证 8/8×5、
`check_ci_equiv --check` PASS、MANIFEST 345/345 OK。

---

## 6. 边界

- 真实语料冻结混合器 / 闭式 ridge 机制对照 + 合成 O(1) 状态联想召回
  机制探针；**不作端到端梯度真训 LM 质量宣称**。
- 16384/32768 为实测超长档，不外推更长召回精度；状态与 L 无关是闭式性质。
- 轴 T~Z、§28~§34 各台**不冲抵**；**不宣称超越 Mamba**
  （LM 台 `DENIED` 不变）；不进 ICML 200M 主表；不作跨环境 SOTA 宣称。
- us/token 受 §24 共模负载影响，作为波动项单独登记；
  **README §9 不撤销**。
