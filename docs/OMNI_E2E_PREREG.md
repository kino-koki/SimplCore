# 端到端梯度真训：产物前预注册判据

> 本文件在真训**之前**写定，判据不按结果修改；结果登记在
> `OMNI_E2E_TRAIN.md`，FAIL 也如实登记。

## 主张

零代价折叠档的「构造期重参数化」在**端到端梯度真训**里同样零代价：
把折叠语义在 `make_params` 阶段吸收进嵌入 `E` 的初始化（逐列缩放
`1 + u_gain·w`，`w` 由固定 seed 派生），运行时算子、参数账、优化器、
梯度路径**逐项不变**。

## 台架

复用既有 `production_train_bench.py` 的 numpy 自动微分真训台：
同一 `Corpus` / 同一 batch 序列 / 同一 Adam(lr,b1,b2,eps,warmup,cosine) /
同 steps / 同 seeds / 同 shape / 同 seed 初始化；四臂串联
`omni → sgc → mamba → transformer`，`omni` 的评估也走 `sgc` 算子
（折叠在构造期，运行时无专属算子）。

## 固定判据

| 编号 | 判据 | 口径 |
|---|---|---|
| E1 | 参数账逐位相同 | `omni` 与 `sgc` 的 `param_ledger` 逐项相等 |
| E2 | 梯度正确 | finite-diff gradcheck 最差相对误差 < 2e-4 |
| E3 | 质量不劣于历史主干 | `omni` heldout bpc ≤ `sgc` + 0.01 |
| E4 | 超两对手 | 对 `mamba` / `transformer` 配对差为负、CI95 上界 < 0 |

## 限定

- numpy 自动微分的**端到端梯度真训**（非冻结混合器 + 闭式 readout），
  但仍不是 torch 训练，也不是 350M/1B/3B 规模化；
- 折叠探针（`fold_probe`）只在含冻结 LSH 路由的台架上才有对应算子，
  本台默认无哈希路由 ⇒ 该轴由机制对照台覆盖，此处不伪称已训；
- `fold_spec=0`（正式档取值），谱系数折叠项为空操作；
- 不与 `equal_budget` 真训表、`docs/CLAIMS.md`、`README.md` §9 互相冲抵。
