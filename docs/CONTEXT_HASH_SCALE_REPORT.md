# 样本量坐实台：局部上下文哈希旁路 6-seed 真训复验

## 结论：DENIED（通关 `V1 ∧ V2 ∧ V3`）

判据：{'V1': False, 'V2': False, 'V3': False, 'V4': True, 'V5': True}。机械诊断：扩样本量后自身建模/生成效应仍未同时坐实，原台 DENIED 与架构级瓶颈诊断继续成立。

只做一件事：把原台主口径按 EasyCore 样本量纪律从 3 seeds 扩到 6 seeds（新增独立 6,7,8），**不改机制/系数/步数/判据口径**。原台 `CONTEXT_HASH = DENIED` 不撤销、不冲抵。

| 判据 | 读数 |
|---|---|
| V1 6-seed 配对 bpc | -0.0035, CI [-0.0094, +0.0023], 42/72 赢 |
| V2 生成五判据 | 4/6 seeds 全过；3-gram 命中差 -0.0134, CI [-0.0570, +0.0331] |
| V3 ctxhash_minus_mamba | +0.5474, CI [+0.5170, +0.5784], 0/72 赢 |
| V3 ctxhash_minus_transformer | -0.2005, CI [-0.2200, -0.1800], 72/72 赢 |
| V4 便宜复核 | 状态 2048 B、wall 比 0.9102、原台 DENIED |

## 同算力 6-seed bpc128

- mamba: 3.0097
- sgc/ctxhash: 3.5571
- sgc/native: 3.5956
- transformer: 3.7576

## 边界

- 只扩样本量，不改机制/系数/步数/判据口径
- EasyCore 读数只作方法论背景，不转移
- 原台 CONTEXT_HASH DENIED 不撤销、不冲抵
- tiny 规模，§9 不撤销
- **§9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
