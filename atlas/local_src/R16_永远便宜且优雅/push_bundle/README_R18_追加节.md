## R18 独立复现：深度循环 SimplCore（append-only）

借鉴 Universal / looped Transformer 的 depth recurrence，适配到静态谱卷积：**同一份 (a,b,c) 算子在深度轴迭代 R 次**，序列轴仍走原 IIR。无限深度有解析闭式 `z* = c·u/(1−a−b)`（R=∞ 零迭代），残差 ∝ ρ^R，早停轮数有闭式；**零额外参数、零额外常驻状态**，状态字节与 R、L 均无关。与 R16/R17 同一实例、同一份 S 共用：8M 检索→自进化→再检索，R∈{1,4,16,32,∞} 全部精确，总存储恒 68,424 B。实测负结果留档：深度循环**不**带来抗噪增益（SNR 随 R 下降）。逐字复述仍不可达（香农）。详见 repro/depth_recurrent_r18/。
