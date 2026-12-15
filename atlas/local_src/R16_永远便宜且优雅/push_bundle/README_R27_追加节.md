## R27 独立复现：因果同调机 CHM（自研新原语，append-only）

换原语，不是改 mixer：状态是 GF(2) 滤过链复形的 1-链边界 `b`，事件只做 XOR 边界累加；闭合 2-面由 `∂1∂2=0` **在代数上不改变 b**。给出可学习边界算子的充要参数化 `𝒟={P_ker(∂1)·U} = {∂2: ∂1∂2=0}`，硬约束自带、无需软正则（双向构造 + 梯度有限差分 2.8e-08 + 训练后残差 0）。与所列 7 类已知体系的原语算子集不交（**不宣称全球首创**，未做文献检索）。

⚠️ **七次作废留档**：T2 初版同调特征读了 `ids[t+1]` 造成标签泄露，val 2.693 是假胜；修为严格因果后 3.8353。T1 初版 truth/pred 同义反复、链式边望远镜相消、`parity()` 在 `∂1=e_u⊕e_v` 下恒偶（300/300 全 0）、标签偏斜 0.27 时线性头全预测常数得 0.73、要求随干扰衰减属挑任务、事后拍 acc 阈值——全部作废，改用 15 对配对符号检验。

**真结果**：T2 三臂全部收敛到 unigram 以下（阈值 4.535；chm 3.835 / spectral 3.914 / control 3.801，3 seeds）。CHM 相对谱基线 **−0.079 bpc**（3/3 一致），但相对 exact causal attention **+0.035 bpc（略输，3/3）**。T1 代数守恒轴：CHM 构造性 1.000（与 0→512 个闭合面干扰无关，独立 oracle 验），有限宽线性位置基线 0.547–0.587，配对符号检验 3/15 ⇒ 与打乱标签不可区分。

**严格判定**：`NOVEL_PRIMITIVE_DEFINED=True`、`ZERO_BOUNDARY_LAW_PROVEN=True`、`ALL_AXES_STRICT_DOMINATION=ILL_POSED`、`QUALITY_SUPERIORITY_PROVEN=False`、`SUPER_GENERAL_LLM_CLAIM=False`、`WORLD_FIRST_CLAIM=False`。不宣称全轴超 attention、不宣称 SOTA。详见 repro/runtime_r27/。
