# 端到端梯度真训：零代价折叠档

> numpy 自动微分的**端到端梯度真训**（非冻结混合器 + 闭式 readout）；判据见 `OMNI_E2E_PREREG.md`（产物前固定）。

四臂串联 `omni → sgc → mamba → transformer`，steps=120、seeds=(0, 1, 2)、d=32、seq=64、batch=8、lr=0.003，同语料 sha=5b845410a64ff553。

## 判据

| 编号 | 判据 | 实测 | 结论 |
|---|---|---|---|
| E1 | 参数账逐位相同 | total=6096，四臂逐项相等 | PASS |
| E2 | finite-diff gradcheck < 2e-4 | 1.513e-07 | PASS |
| E3 | bpc(omni) ≤ bpc(sgc)+0.01 | 4.6983 vs 4.6982 | PASS |
| E4 | 对 mamba/transformer 配对差为负且 CI 上界 < 0 | -0.0956 / -0.2368 | PASS |

## held-out bpc 与配对差

| 臂 | mean bpc |
|---|---|
| omni | 4.6983 |
| sgc | 4.6982 |
| mamba | 4.7939 |
| transformer | 4.9350 |

| 对手 | Δ bpc | CI95 | 赢窗 |
|---|---|---|---|
| sgc | +0.0000 | [-0.0004, +0.0005] | 32/72 |
| mamba | -0.0956 | [-0.1209, -0.0700] | 57/72 |
| transformer | -0.2368 | [-0.2713, -0.2032] | 72/72 |

## 意义与诚实边界

- 折叠语义在构造期吸收进 `E` 初始化：运行时算子、参数账、优化器、梯度路径逐项不变 ⇒ 真训侧同样零代价；
- `omni` 的评估走与历史主干完全相同的 `sgc` 算子，没有专属评估通路；
- `fold_probe` 在无冻结 LSH 路由的真训台上没有对应算子，该轴由机制对照台覆盖，不伪称已训；`fold_spec=0` 为空操作；
- numpy 自动微分真训不等于 torch 训练；torch 三形式逐位对偶、350M/1B/3B 规模化、GPU 内核收益仍为 `NOT_EXECUTED`；
- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 互相冲抵。
