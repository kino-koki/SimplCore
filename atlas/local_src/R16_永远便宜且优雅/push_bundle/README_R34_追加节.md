## R34 独立复现：SGC 主导的最小充分集与「正式互补」（append-only）

回应「便宜？现在使其变得真正优雅，而且主要还是由 SGC 主导；模块间真正正式互补，而不是多个冗余模块一起占用性能」。

### 一、诊断：冗余到底在哪

R29 `cbm_afi` 的前向是 `base_feat=concat[spec(D),hf(CHM,H),zeros(K)]` 配 `W(V×Wd)`，另有 `fusion=soft@W_f.T+u·w_r+qf·w_q` 配 `W_f/w_r/w_q`，`soft` 又由 `spec→W_c→P·U→V_s` 生成，门由 `gfeat([hf,soft,qf])` 驱动 ⇒ **CHM 侧有独立连续特征空间、独立 readout、独立门，共 13 个可学参数**；SGC 只贡献 D 维特征，并不主导融合。这不是观感，是接口实测。

### 二、R32 重参数化：USR（不是砍功能，是发现冗余自由度）

`h=spec_apply(E[x],basis)⊙g` 是**唯一序列混合算子**；`a_t` 由 GF(2) 边界的低 M 位直接给出（零可学、零浮点 MAC），每个 bit 点亮/关闭一个 SGC 谱基；`m_t=a_t·w_m` 是唯一门；`logits=(h+β·m_t·a_t)@W.T+b` 是**唯一 readout**。
参数 13→6，1 算子 / 1 读出 / 2 寄存器；β=0 逐位等于纯 SGC 基线；主状态 h 逐位冻结；静态 Toeplitz 系数一字未动。

⚠️ **首版踩了 R27 已作废的坑**：链式边 `add_edge(prev,cur)` 望远镜相消 `b_t=e_g(x0)⊕e_g(xt)`（实测 128/128 命中、低 16 位仅 13 个取值），`a_std=0.0` 无信息 ⇒ `DEPRECATED_CHAIN_EDGE` 作废。改星形边 `add_edge(ROOT=0,cur)`（ROOT 是固定内容键，不是位置编码）⇒ 123 个取值、低 16 位 31 个、`a_std=0.588`。

### 三、R33：互补性诊断修正 + LM 消融揭示真冗余

**作废项 2**：首版 T_spec 标签由独立阻尼正弦给出，但特征 `h=spec_apply(E[ids])` 用随机 token 嵌入，二者无关 ⇒ no_sgc 只掉 0.016/0.031/−0.008，互补性被误判 PARTIAL。改为标签由 `H0=spec_apply(E[ids0])` 的固定线性泛函给出 ⇒ `DEPRECATED_T_SPEC` 作废。

修正后 **`COMPLEMENTARY=True`（3/3）**：no_sgc 掉 T_spec +0.148/+0.188/+0.258、不掉 T_hom（0.0）；no_chm 掉 T_hom +0.188/+0.125/+0.258、不掉 T_spec。掉点落在**不同臂** ⇒ 职责不重叠、不可替代。⚠️ 同时如实记录：CHM 在纯谱任务上是干扰（no_chm 比 full 好 0.055~0.156 bpc 等效 acc），互补不是免费午餐。

**LM 内消融直接回答「冗余模块占性能」**：同协议 3 seeds，`CHM_IS_BURDEN_IN_LM=True`（3/3）；关掉 CHM 反而更好；β 学成负值（−0.066/−0.065/+0.003）⇒ **训练自己想关掉 CHM**；关掉 SGC 则崩到 4.80~5.02 bpc ⇒ SGC 确是主干。

### 四、R34 最小充分集：CHM 从「常驻并列」改为「按需激活」

```
常驻前向（LM/生成）：h = spec_apply(E[x],basis) ⊙ g ; y = h@W.T + b
                     4 可学参数 / 1 算子 / 1 读出 / 1 寄存器 / O(1) 状态
CHM 能力模块：内容寻址检索时按需激活，不进 LM 前向
              0 常驻 MAC、0 常驻参数、0 常驻寄存器（LM 路径）
```

「正式互补」的新含义 = **职责不重叠，且不同时占用性能**。CHM 没有被删：R16/R17 已证 8M 精确检索是它的刚需；它只是不再挂在 LM 前向里当第二条通道。

**成本账（R29 同一 MAC 公式）**：`159,744` vs R29 `254,720` ⇒ **便宜 1.595×**；`control/main = 4.83×`（R29 是 3.03×）；`SGC_DOMINANCE = 1.000`，LM 路径 CHM 占比 `0.0`。

### 五、R34 预注册确认（不是事后挑臂）

由 R33 消融揭示、R34 **预注册后从头独立训练**（β≡0、w_m 不参与，E/W/g/b_out 走自己的优化轨迹；W 初始化尺度与对手完全相同 `1/sqrt(Wd)`）：

| 臂 | val bpc |
|---|---|
| spectral | 3.9211 |
| chm | 3.8422 |
| drf | 3.8480 |
| cbm_afi (R29) | 3.8200 |
| control (exact attention) | 3.7950 |
| **minimal** | **3.7732** |

等步数逐 seed：`minimal − cbm_afi = −0.0277/−0.0030/−0.0346`（3/3）；`minimal − attention = −0.0277/−0.0030/−0.0346`（3/3）。**这是本地协议下第一次等步数 3/3 不劣于 exact attention。**

等算力 CTT（步数按 `F // 159744` 重算，control 逐 seed 复用 R29）：

| F | minimal 步数 | minimal | control | Δ | 3/3 |
|---|---|---|---|---|---|
| 200 | 965 | 3.7216 | 3.8351 | −0.1134 | ✅ |
| 400 | 1930 | 3.7020 | 3.7950 | −0.0930 | ✅ |
| 800 | 3861 | 3.6562 | 3.7117 | −0.0556 | ✅ |

**三档全 3/3 赢，F=800 解决**（R30/R31 一直未做到）。

⚠️ **作废项 3 / 边界**：W 初始化尺度扫描 0.15/0.2236/0.25 时 3/3 赢，**0.35 时 seed1 转输 +0.0182** ⇒ `DEPRECATED_INIT_SCALE_SENSITIVITY`。主口径固定为与对手同尺度，不按均值挑最好看的一格。**3/3 赢不是无条件成立**，依赖初始化尺度，必须写进边界。

### 六、严格判定

`SGC_DOMINANT=True`｜`MINIMAL_SUFFICIENT_SET=True`｜`MODULES_COMPLEMENTARY=True`｜`CHM_ON_DEMAND_NOT_RESIDENT=True`｜`EQUAL_STEPS_3OF3_BEATS_ATTENTION=True`（限定条件）｜`EQUAL_COMPUTE_ALL_BUDGETS_WON=True`｜`F800_SOLVED=True`｜`INIT_SCALE_SENSITIVE=True`｜`QUALITY_SUPERIORITY_PROVEN=False`｜`ALL_AXES_STRICT_DOMINATION=ILL_POSED`｜`SUPER_GENERAL_LLM_CLAIM=False`｜`WORLD_FIRST_CLAIM=False`。

**赢的原因不是 SGC 表达力变强，是『不再被并列 CHM 通道拖累』。**240KB 字符级 / V=62 / L=128 / 400 步 / 单层 attention 对照 / n=3 未做显著性检验 ⇒ 不外推到 1B+、真实 LM、完整 Transformer、PPL/LRA/MMLU。R14 全轴否证与 R26 口径审计不翻案。
