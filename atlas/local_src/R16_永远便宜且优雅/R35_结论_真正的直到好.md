## R35 独立复现：真正的直到好（append-only）

> 承接 R34 交付后仍挂着的三条限定：等步数赢 attention 依赖 W 初始化尺度、
> n=3 无显著性检验、「CHM 按需激活」只是叙述没有可证伪的触发契约。
> `python R35_多轮验证.py` 一键复跑。

### 一、L1：尺度敏感 → SIR 定理 K（结构性消除，不是挑尺度）

R34 把初始化尺度 `s` 写进函数 `W0 = s·Z` ⇒ 实测 0.35 时 seed1 转输 +0.0182。
R35 的 **SIR（Scale-Invariant Readout）**：

```
Y   = spec_apply(E[x], basis)            唯一序列混合算子（静态 Toeplitz，未动）
z   = (Y * exp(v)) @ W_h.T * exp(u)      u 标量 / v 为 M 维 / W_h 自由可学
logits = z + b_out
```

**定理 K（平移等变）**：`T_c: (u, v) ↦ (u+c, v−c·1)` 使 `exp(u+c)·exp(v_j−c)=exp(u+v_j)` ⇒ `z`、loss、全部梯度逐位不变 ⇒ Adam 轨迹等变。初始化族 `Init(s)=(log(s/c_ref), log(c_ref)−u_0)` 使 `u+v=log c_ref` 与 s 无关，起点逐位等于 R34 主口径 `s=1/√20`，且 `Init(s₂)=T_{log(s₁/s₂)}Init(s₁)`。**表达力不变**（任意 W 取 `W_h=W, u=v=0` 即得）。

**21 次真训练**（7 档尺度 × 3 seeds × 400 步）：`max|Δ val bpc| = 2.2e-15`；`u+v` 与 `effective_W` 逐位相同。同口径 R34 在 0.35 转输 ⇒ 对照成立。起点 `dev 3.3e-16`、T_c 梯度 `dev 2.4e-17`、FD `8.9e-10 / 3.7e-10`、静态系数 `0.0`、FFT↔IIR `1.4e-15`、严格因果 `0.0`、纯度 `PURE` + 2 项负向变异全抓。

### 二、L2：n=3 → 12 seeds 配对显著性，**并修正 R34**

12 个配对 seeds、同语料 / 同 windows / 同 held-out / 400 步：

| 臂 | val bpc |
|---|---|
| **SIR** | **3.7093** |
| R34 minimal | 3.7345 |
| control（exact causal attention） | 3.7463 |

`SIR − attention = −0.0370`、**11/12 赢**、精确单侧二项 **p = 0.00317**、配对 bootstrap 95% CI **[−0.0570, −0.0161]**（上界 < 0）⇒ `SIGNIFICANT_AT_0_05 = True`。SIR 还比 R34 minimal 好 **−0.0252**（11/12）。

⚠️ **自我修正（本轮最重要的一条）**：R34 报告里的 `EQUAL_STEPS_3OF3_BEATS_ATTENTION=True` 是**小样本效应**。同一 R34 minimal 臂扩到 12 seeds 只剩 **9/12 赢**，精确二项 **p ≈ 0.073 > 0.05**，不显著。该字段必须降级为「3 seeds 方向一致」，不能写成显著超越。R35 的 SIR 才第一次在 12 seeds 上达到 p<0.05。

判据预先声明：12/12 配对赢 + p<0.05 + CI 上界<0；不事后挑 seed / 挑阈值。**显著性只在这份 240KB 字符级协议内成立**，不外推到 1B+、真实 LM、完整 Transformer。

### 三、L3：「按需激活」→ 严格因果显式契约 + 可证伪预筛

```
LM 路径：CHM 完全不进前向      → 0 MAC / 0 参数 / 0 常驻状态
开关 False → retrieve 返回 -1 弃答（不猜）
开关 True  → 严格因果 register + O(1) 位查询，常量 MAC
```

守卫：改末位不影响此前边界 `dev 0.0`；改标签 `y_t=w[t+1]` 不影响此前特征 `dev 0.0`；纯度 `PURE`；状态仍 O(1)。

**自动预筛可证伪实验**：重复率在「构造内容寻址窗口」vs「真实语料窗口」上 `AUC=1.0`、`min(ret) > max(lm)` 严格可分（lm 0.7656 / ret 0.9417）。⚠️ **但这不等于模型学会了何时检索**——生产仍以显式 query 为准，未验证真实检索请求的分布。

### 四、三处作废留档（两次自我推翻）

1. `DEPRECATED_DU_MISSING_EXP_U`：`∂L/∂u` 漏乘 `exp(u)` → FD 0.0443、T_c 梯度 dev 0.0287；补回后归零。
2. `DEPRECATED_INIT_SCALE_WRITTEN_INTO_FUNCTION`：首版把 `s` 放进 `u+v` ⇒ 起点随 s 变（2.0 时 dev 8.87），**概念错误**，不是数值误差；改到 T_c 冗余后逐位一致。
3. `DEPRECATED_UNIT_COLUMN_PROJECTION`：把 `W_h` 约束成单位列范数并每步投影 ⇒ 12/12 比 R34 minimal 差 +0.09~+0.28 bpc（Adam 更新被削、动量还在）。去掉约束后反而赢 −0.0252。

### 五、守恒与成本（未变）

1 算子 / 1 readout / 5 可学参数（R29 是 13）、状态 **512 B** 与 L/R 无关、`159,744 MAC/步` ⇒ 比 R29 **便宜 1.595×**、`control/main = 4.83×`、`SGC_DOMINANCE = 1.0`、LM 路径 CHM 占比 `0.0`。等算力 CTT F200/F400/F800 **三档全 3/3 赢，F800 解决**。R22–R34 回归全绿。

### 六、严格判定

`THREE_LIMITATIONS_CLOSED=True`｜`THEOREM_K=True`｜`PAIRED_12_SEEDS_SIGNIFICANT=True`｜`ON_DEMAND_CONTRACT=True`｜`EQUAL_COMPUTE_ALL_WON=True`｜`R34_3OF3_DOWNGRADED_TO_9OF12=True`
`QUALITY_SUPERIORITY_PROVEN=False`｜`ALL_AXES_STRICT_DOMINATION=ILL_POSED`｜`SUPER_GENERAL_LLM_CLAIM=False`｜`WORLD_FIRST_CLAIM=False`

**剩下不能靠本地代码补完的**：1B+ 真实语料、完整 Transformer / Mamba 同预算对照、PPL / LRA / MMLU / RULER、HIP/CUDA 后端与硬件 cycle、第三方执行复现、真实检索请求分布、n≥30 的更强显著性。O(1) HBM + O(N) host 冷存口径未变。R14 全轴否证、R26 口径审计不翻案。

**这不是 SOTA，也不是「全面超越 attention」；它是把上一版留下的三个不诚实缺口，用定理、12 个种子和一个可证伪接口真正补上。**
