# 全轴公平总仲裁：原生并行实现下的同参 / 同算力 / 可复现总表

> 判据产物前固定于 `docs/TOTAL_FAIR_PREREG.md`；**不按结果改判据、不挑档、不冲抵旧台。**

## 1. 结论：DENIED

通关条件 `T1 ∧ T2 ∧ T3`：**成立 4 项（T2, T4, T5, T6），不成立 2 项（T1, T3）**。

**关键诊断**：原生并行实现带来真实加速，但同算力同预算的全臂真训下 SGC 未对两臂与长度轴全部配对显著胜出；不换胜利轴、不挑档。

## 2. 区制：对齐 README §1「训练走 FFT」

历次公平仲裁的 `base_cfg` 把 `sgc_fft_train` / `mamba_parallel_scan` 留在缺省 `False` ⇒ SGC 实际跑逐步 IIR 循环、Mamba 跑串行 scan，**两者都没用自己的原生并行实现**。本台三臂**对称**启用各自原生实现（不偏袒）：sgc `sgc_fft_train=True, sgc_kernel_path=toeplitz`、mamba `mamba_parallel_scan=True`、transformer 不变。**零新增参数 / 零新增算子 / 零新增架构改动**。

dual 自证：并行 vs 逐步/串行前向与梯度逐位对偶 `sgc` 1.1e-15/2.8e-15、`mamba` 1.3e-15/8.6e-16、`transformer` 0.0e+00/0.0e+00；参数账非嵌入 `32800`；AST 纯度 `True`；sgc 专属可训标量 `32` **如实登记、不宣称消除（B2）**。

**T6 真实加速**：缺省实现每步 `0.18747`s → 原生实现 `0.11401`s （**1.6443×**）。三臂 200 步实测 wall `sgc` 26.17s `mamba` 6.34s `transformer` 7.91s ⇒ 同算力步数 `sgc` 200 `mamba` 826 `transformer` 662。

## 3. 两表（全列出，同步数表不冲抵同算力表）

| 表 | 臂 | winner lr | steps | bpc128 |
|---|---|---|---|---|
| equal_steps | sgc | 0.003 | 200 | 3.3051 |
| equal_steps | mamba | 0.003 | 200 | 3.2084 |
| equal_steps | transformer | 0.003 | 200 | 3.8712 |
| equal_budget | sgc | 0.003 | 200 | 3.3112 |
| equal_budget | mamba | 0.003 | 826 | 2.6547 |
| equal_budget | transformer | 0.003 | 662 | 3.3755 |

## 4. 主判据配对（逐窗 bootstrap CI）

| 配对 | 差 | CI95 | 胜窗 | 判定 |
|---|---|---|---|---|
| equal_steps/sgc_minus_mamba | +0.0967 | [+0.0863, +0.1076] | 5/108 | FAIL |
| equal_steps/sgc_minus_transformer | -0.5662 | [-0.5903, -0.5422] | 108/108 | PASS |
| equal_budget/sgc_minus_mamba | +0.6565 | [+0.6153, +0.6979] | 0/108 | FAIL |
| equal_budget/sgc_minus_transformer | -0.0643 | [-0.0842, -0.0438] | 78/108 | PASS |
| L512/sgc_minus_mamba | +0.6629 | [+0.6432, +0.6821] | 0/108 | FAIL |
| L512/sgc_minus_transformer | -0.5660 | [-0.5908, -0.5415] | 108/108 | PASS |

## 5. 便宜硬证据

| L | sgc | mamba | transformer |
|---|---|---|---|
| 128 | 0.44564 | 0.09781 | 0.06968 |
| 256 | 0.8936 | 0.26931 | 0.17242 |
| 512 | 2.15205 | 0.53391 | 0.46844 |

固定状态字节：IIR `15968` B、哈希旁路 `16512` B，均与 L 无关，不是随 L 增长的 KV cache。配置指纹 `3b7eb60d3c9fd2e3`；语料 sha 由 fingerprint_payload 固定。

## 6. 边界

- 同参 / 同算力 / 同搜索预算 / 独立 seeds / 全臂真训
- 两表全列，同步数表不得冲抵同算力表
- 零新增参数/算子/架构改动，只对称启用原生并行实现
- B2 的 32 个 sgc 专属标量如实登记、不宣称消除
- tiny 规模，不进 ICML 200M 主表，各台不得冲抵
- §9 不撤销，门禁 100% ≠ 整体生产可用度 100%
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
