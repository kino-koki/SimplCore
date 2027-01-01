# 共同 lr 网格（公平性加强，2026-12-17）

> **全部档位如实列出，不得挑档报。** 三臂在每一档共用同一个 lr、同一 seed 初始化、同一语料划分、同一 Adam/warmup/cosine、同串联顺序（sgc → mamba → transformer）。网格只改变共同 lr 这一个变量。

| 共同 lr | sgc bpc | mamba bpc | transformer bpc | sgc−mamba (95% CI) | sgc−transformer (95% CI) |
|---|---|---|---|---|---|
| 1e-03 | 4.6949 | 4.7401 | 4.9255 | -0.0452 [-0.0581, -0.0328] | -0.2305 [-0.2604, -0.2013] |
| 3e-03 | 4.3571 | 4.3208 | 4.8783 | +0.0363 [+0.0143, +0.0571] | -0.5212 [-0.5584, -0.4838] |
| 6e-03 | 4.0996 | 3.8093 | 4.8104 | +0.2902 [+0.2664, +0.3131] | -0.7108 [-0.7452, -0.6774] |

## 判读

- vs transformer：sgc_better, sgc_better, sgc_better（跨档一致：True）
- vs mamba：sgc_better, mamba_or_ref_better, mamba_or_ref_better（跨档一致：False）

**mamba 轴的结论随共同 lr 变化 ⇒ 属 lr 依赖，不得宣称「端到端真训下全面超越 mamba」；也不得只引用有利档位。**

## 边界

- 每档 200 步 × 3 seeds、non-embed 32800 参数，仍是 tiny 规模，不是 350m/1b/3b 真训。
- 网格是**共同 lr**（不是给任何单臂单独调参）；lr 之外的所有变量与`docs/PRODUCTION_TRAIN_REPORT.md` 主表逐位相同。
- 与冻结混合器机制对照台、联想召回台各自成立，不得互相冲抵；§9 不撤销。
