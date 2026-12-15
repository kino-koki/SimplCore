## R19 独立复现：深度循环 1B×64 上限与 OpenMythos 三轴对标（append-only）

借鉴 OpenMythos 的 Prelude–Core–Coda 循环深度架构，把 R18 的线性前缀和升级为**同一份 LTI 算子的 Richardson 迭代精化**（谱半径 ρ(A)<1，与 OpenMythos 稳定判据同源），64 轮为上界、自适应停机、逐轮残差缩放、零额外参数。

**诚实判定 `CAPABILITY_3B_NOT_VERIFIED`**：有效深度轴构造性成立（1B 存储层×64 = 1280 次层传递 ≥ 3B ~60 层）；但固定 64 轮 FLOPs 是 3B 单次前向的 **21.3×**（不便宜），只有自适应 r̄≈3 才与 3B 同量级；知识容量 ∝ 参数、不随 R 增长；OpenMythos 3B 未发布权重与 benchmark，本地无 GPU/1B 训练/30B token，故不宣称「达到 3B 级别能力」。三条自适应停机负结果如实留档。

同时按指令删除 6 个现行 RTX 4090D 优化产物，CHANGELOG/归档历史保留。逐字复述仍不可达。详见 repro/depth_recurrent_r19/。
