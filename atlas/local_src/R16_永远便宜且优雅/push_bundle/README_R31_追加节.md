## R31 独立复现：F=800 归因诊断、标签泄露抓捕与证伪检验（append-only）

承接 R30 给的路线：「F=800 的瓶颈不是 Θ 漂移，也不是步数——多给算力也赢不了。下一层不该继续在融合通道上叠东西，而应该 **① 拆开 F=800 的逐位置 loss，查 control 长跑到底靠长程依赖还是容量赢**」。本轮就做 ①，并顺带做一个**几乎零浮点算力**的最小干预做证伪检验。

与仓内 SimplCore README 的既有判断呼应：「逐字精确指向是 O(1) 状态的结构性劣势…信息论上限，不是调参问题；精确引用走 memory/sidecar.py 三层旁路」。R31 是在**本地小语料上独立检验这条断言**：control 的优势是否集中在「目标 token 在因果历史里出现过」的 subset 上。（不同口径：README 是 2 层探针合成任务，本轮是 40000 字符 LM，结论不外推。）

### 一、诊断：逐桶归因，判据只看逐 seed 符号

F=800 档两臂（control 800 步 / cbm_afi 2421 步，同 seed 同 held-out 24 窗）逐位置拆 bpc，按**只看输入 w、与模型输出无关**的四个维度分桶：位置四分位 / 是否可复制 / 上次出现距离 / 训练集词频。

预先声明：`Δ_bucket = bpc(cbm_afi) − bpc(control)`，正 = control 赢；`H_COPY := ∀s Δ_repeat[s] > Δ_novel[s]`、`H_POS := ∀s Δ_Q4[s] > Δ_Q1[s]`，**只用逐 seed 符号一致性，不拍幅度阈值**（R28/R29 教训）。

| | pooled Δ | 逐 seed |
|---|---|---|
| repeat | −0.0035 | −0.013 / −0.0325 / +0.035 |
| novel | +0.0563 | −0.1143 / +0.151 / +0.1323 |
| Q4 | −0.0204 | −0.0509 / −0.0591 / +0.0488 |
| Q1 | +0.0328 | +0.0199 / +0.0146 / +0.0639 |

**H_COPY=False、H_POS=False ⇒ H_CAP_or_optimization**。
⚠️ **pooled 均值是伪精度**：novel 桶逐 seed 是 `−0.1143 / +0.151 / +0.1323`（符号翻转），却被平均成 `+0.0563` 这个**不对应任何单一 seed** 的确定值；repeat 平均 `−0.0035`。H_COPY 被逐 seed 符号判据否掉（s1/s2 反号）。这是本轮第一次「均值差点骗人」，第二次在 CTT F=800。

### 二、⚠️ 抓到并作废一次标签泄露（本轮最值钱）

首跑 sidecar 报出 `val bpc 3.6039`：赢 cbm_afi **0.2161**、赢 attention **0.1910**，与诊断预测完全相反且幅度异常。没有直接交，先查因果 —— 发现 `occ[t]` 查的是**预测目标 `y_t = w[t+1]`** 是否在历史里，等于把 label 的一部分喂给模型。

复现探针：把 `w[4]` 从历史里出现的 `2` 改成未出现的 `57`，`occ[3]` 从 `[1,1,0,0,0]` 变全 0；`w_occ_norm ≈ 6.5` 证明模型全靠这个 oracle。**`DEPRECATED_LABEL_LEAK` 作废留档，不计入任何结果。**

修为严格因果：`occ[t]` 只查**当前输入 `a_t = w[t]`** 是否在 `w[:t]` 里，不含 `y_t` 或任何未来 token。命题 I 新增守卫 `label_leak_dev = 0.0`、`negative_leak_variant_caught = True`（旧实现必须被抓到）。

### 三、修后的严格因果 sidecar（换信号，不叠算力）

`qf_eff[t] = qf[t] + w_occ·occ[t]`，`w_occ ∈ R^5` **零初始化** ⇒ 起点 `qf_eff≡qf`，**logits 逐位等于 R29 cbm_afi**（`init_dev=0.0`）。fusion 输入维度 `d=K+2` 不变、AFI ridge 原样复用；额外浮点 MAC 恰 `L·5=640/步`，last-occurrence 是 O(L) 整数 host 查表（零浮点 MAC，落在既有 `O(1) HBM + O(N) host` 冷存口径）。`r31_total = 255,360` vs R29 `254,720`，`control/R31 = 3.02×`（R30 曾掉到 1.90×）。

命题 I 全绿：逐位等价 `0.0`、ZIRF 起点 `0.0`、因果 `0.0`、标签泄露 `0.0`、硬 `∂1∂2=0` 1000 面守恒、`w_occ` 梯度 FD `3.4e-10`、β=0 时融合梯度恒 0（ZIRF 预期）；R29+R30 全套回归 6/6、纯度 PURE + 2 项负向变异。

### 四、修后实测：诊断预测被证实

**八臂等步数**（主臂预先声明且唯一 `r31`，R29 五臂逐 seed 值复用）：

| 臂 | val bpc |
|---|---|
| spectral | 3.9211 |
| chm | 3.8422 |
| drf | 3.8480 |
| **cbm_afi (R29)** | **3.8200** |
| **r31** | **3.8114** |
| control (attention) | 3.7950 |

`r31 − cbm_afi = −0.0086`（3/3，但只是作废假胜利 0.2161 的 **1/25**）；赢 chm −0.0309；**等步数 attention 仍赢 +0.0164**（3/3 中 1 seed 已翻）。

**三档等算力 CTT**（步数按 `F // 255360` 重算，control 逐 seed 复用 R29）：

| F | r31 步数 | r31 | control | Δ | 3/3 |
|---|---|---|---|---|---|
| 200 | 603 | 3.7816 | 3.8351 | −0.0535 | ✅ |
| 400 | 1207 | 3.7179 | 3.7950 | −0.0770 | ✅ |
| 800 | 2415 | 3.7065 | 3.7117 | −0.0053 | ❌ |

**F=200/400 的 3/3 赢面保住；F=800 仍未解决。**
⚠️ 第二次「均值骗人」：F=800 pooled Δ 是 **−0.0053（看似赢）**，但逐 seed 是 `−0.0263 / −0.0429 / **+0.0533**` ⇒ 按逐 seed 一致判据**不算赢**，如实保留。

**逐桶证伪检验**：诊断预测「copy 轴不是瓶颈 ⇒ repeat 桶 gap 不该稳定收窄」。实测 3/3 中仅 2 个收窄（第 3 个反而扩大），`COPY_GAP_NARROWED_3OF3=False` ⇒ **预测被独立证实**。

### 五、结论

四轮排除法收口：R30 排除「Θ 漂移」与「步数不够」，R31 排除「可复制性 / 长程位置」这两个可定位结构轴，剩下是**容量 / 优化方差**（逐 seed 符号翻转、无稳定结构）。
⇒ 按 R30 路线②，下一步该**动主干**（SGC 的 `M` / `D` / 层数）或承认结构边界，**停止继续叠旁路**；当前最优本地配置仍是 R29 `cbm_afi` + 这个 640-MAC 的微弱 sidecar（等步数 −0.0086）。

**严格判定**：`DIAGNOSIS_VERDICT=H_CAP_or_optimization`、`LABEL_LEAK_CAUGHT_AND_VOIDED=True`、`DIAGNOSIS_PREDICTION_CONFIRMED=True`、`F200_F400_KEPT=True`、`F800_SOLVED=False`、`QUALITY_SUPERIORITY_PROVEN=False`、`ALL_AXES_STRICT_DOMINATION=ILL_POSED`、`SUPER_GENERAL_LLM_CLAIM=False`、`WORLD_FIRST_CLAIM=False`。不换口径、不挑任务、不把均值微赢包装成 3/3 胜利、不把 oracle 特征当架构增益。
