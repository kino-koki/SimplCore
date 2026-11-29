## R22 独立复现：可学编译增益 δ-LCG（可训练且一分不贵，append-only）

在 R21 统一增益上引入乘性可学偏差 `g = g_R ⊙ exp(δ)`，δ 初始化 0 ⇒ **逐位退回 R20**；推理仍是一次逐元素乘法，FLOPs / HBM / 状态 / 纯度/ 静态 Toeplitz 系数全部不变，只多 M 个可学标量。

240KB 真实语料上做 E/W/δ **全参解析反传训练**（谱算子伴随已数值验证 rel_err 0；有限差分校验梯度 max_rel 0）。等预算 3 seeds：learned_delta val 3.9908 bpc vs fixed_g 4.0303（逐 seed 方向一致，效应 0.039 bpc，**未做显著性检验、不称统计显著**），random_g 4.1158 更差。

三条负结果留档：bpc 梯度漏除 ln2、MSE 闭式岭回归目标错配、全批量 CE 凸优化反而比早停 SGD 泛化差。算子细账证明 δ 额外 FLOPs=0、状态=0、HBM 读取=0。对抗性篡改自检：4 类改动全部改变指纹。

**口径**：字符级 / V=62 / D=8 / 线性 readout / CPU numpy，**不是 1B/3B、不是 LM PPL、不是 SOTA、不宣称超 attention**。`COMPLETE_IN_ABSOLUTE_SENSE=False` 不翻案。详见 repro/depth_recurrent_r22/。
