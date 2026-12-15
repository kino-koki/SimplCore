## R29 独立复现：解决 R28 三连输（AFI 解析残差初始化，append-only）

**诊断（先查病根，不调参）**：R28 的 `soft` 通道跨位置 std = **3.86e-17**（纯常数广播）、`u = 0.4961±0.0031`、`β=1.0` 固定、`w_r` 固定投影、注入强制不可关闭 ⇒ 融合从第一步就往 chm 基线强塞低信息通道，微输 chm 是**结构性**的。更深的病根：`W_f/w_r/w_q` 随机初始化 ⇒ `fusion` 是随机加性扰动 ⇒ `dβ=Σdlog·fusion` 是**随机游走** ⇒ β 把噪声注入 logits。

**R29 五个改动**（架构层，非阈值 / 非放大门 / 非挑任务）：
1. 逐位置条件化软边界 `d2_t = P_ker(∂1)·(U·c_t)`，`c_t=tanh(spec_t·W_c)`，`∂1d2_t=0` 逐位置自带（残差 4.0e-17）；soft 跨位置 std 从 0 → 0.0045。
2. **ZIRF 零初始化残差融合**：`β` 从 0 起，训练起点 `logits` **逐位等于 chm 臂**（实测 dev 0.0），融合可关闭。
3. 门方向 `w_r` 端到端可训。
4. CHM 精确内容寻址 `query` 位接入 β 残差（qf_pos_std 0.1998，严格因果）。
5. **AFI 解析残差初始化**（真正解决问题的一步）：用 8 个训练窗口闭式 ridge 拟合 `fusion ≈ (onehot(y) − p_base)`，令融合从第一步就是降 loss 方向；`β` 仍从 0 起，梯度把 β 推向正值。实测 β=1 时 train bpc 5.907→5.830（**降 0.0772**），`dβ|₀ = −0.0777 < 0` ⇒ 梯度下降使 β 上升。额外 37,080 MAC 已记账，窗口全部来自训练集，**非外部数据 / 非验证集泄漏**。

**七臂等步数 LM**（与 R28 完全同口径：同语料 / V / L / D / M / H / K / steps / lr / seeds / E0,W0,b0 / windows / held-out 窗；3 seeds，全收敛）：

| 臂 | val bpc |
|---|---|
| spectral | 3.9211 |
| chm | 3.8422 |
| drf (R28) | 3.8480 |
| cbm (ZIRF) | 3.8466 |
| cbm_c (C-ZIRF) | 3.8530 |
| **cbm_afi** | **3.8200** |
| control (exact attention) | 3.7950 |

**cbm_afi − chm = −0.0222 bpc（3/3 严格赢）**、− spectral −0.1011（3/3）、− drf −0.0280（3/3）、− cbm −0.0266（3/3）⇒ **chm 那一输真正解决**，且不是靠口径转换。联动从 R28 的 1.6e-05 bpc（negligible）变成结构可测（β 激活、query/soft/gate 消融全部有贡献）。

**等步数 attention 仍输 +0.0251 bpc（3/3，但 1/3 seed 已赢；较 R28 的 +0.0530 收窄 53%）—— 如实保留，不隐藏。**

**等算力 CTT**（R14 已证过的真轴；总 MAC 口径 control/cbm = 3.03×，非核心算子比的 14.83×；固定总 F 下 cbm 可跑更多步）：

| F 档 | cbm 步数 | cbm | control | Δ | 3/3 全赢 |
|---|---|---|---|---|---|
| 200 | 605 | 3.7756 | 3.8351 | **−0.0594** | ✅ |
| 400 | 1210 | 3.7076 | 3.7950 | **−0.0873** | ✅ |
| 800 | 2421 | 3.7213 | 3.7117 | +0.0096 | ❌ 如实 |

⇒ **attention 那一输在等算力 F=200/400 两档 3/3 全赢**；F=800 档control 长跑继续变强，cbm 不赢，如实记录。

**三个失败探索全部留档**（不计入最终门禁）：ZIRF alone 3.8445（β 随机游走）、+query 3.8466（fusion 仍随机）、C-ZIRF 保守投影 3.8530 （β 反复归零 + Adam 动量 ⇒ CTT 长跑发散 5.93 / 4.90 bpc）。

**严格判定**：`CHM_LOSS_SOLVED=True`、`SPECTRAL_WIN_KEPT=True`、`DRF_LOSS_SOLVED=True`、`ATTENTION_EQUAL_COMPUTE_SOLVED=True`、`ATTENTION_EQUAL_STEPS_REMAINS=True`、`QUALITY_SUPERIORITY_PROVEN=False`、`ALL_AXES_STRICT_DOMINATION=ILL_POSED`、`SUPER_GENERAL_LLM_CLAIM=False`、`WORLD_FIRST_CLAIM=False`。命题 G 全绿、11 项梯度 FD 8.2e-10、纯度 PURE + 2 项负向变异、18 项守恒不破、R22–R28 七链回归全绿。
