# 谱核线性融合：SGC 原生并行实现的等价加速轴

> 判据口径沿用仓库纪律：产物前固定、全档如实登记、不挑档、不冲抵旧台。
> `sgc_kernel_fuse` 为 opt-in 开关，**缺省 False、缺省行为逐位不变**。
> 自证：`python3 scripts/spectral_kernel_fuse_dual.py`。

## 1. 数学依据（严格在 SGC 数学内）

时不变 LTI 的因果卷积对**核**是线性的。`_mix_sgc_fft` 里 `gain` 由 ρ 解析派生、
与 t 无关，`w_bank` 是归一化常数，于是

```
conv(u·g_m, hk_m)      = conv(u, g_m·hk_m)
conv(u·g_m, hk2_m)     = conv(u, g_m·hk2_m)
Σ_j w_j·conv(u, gp_j)  = conv(u, Σ_j w_j·gp_j)
```

把 gain 与极点权重吸收进核后：

- M=8 份重复的 `U` 塌成单份 `U = u.transpose(0,2,1).reshape(1, B*d, L)`；
- 三组核 `concat([gain·hk, gain·hk2, Σ w·gp])` 成 `(2M+1, L) = (17, L)`；
- **两次 conv 合并为一次**。

守住的契约：核仍与 t 无关 ⇒ LTI 不变；状态仍 O(1) 与 L 无关；无 QKV /
softmax 成对打分 / 跨槽归一化 / RoPE / 随 L 增长的 KV；**零新增参数**
（参数账逐位一致）、零新增算子、零新增架构改动。ρ 的梯度改由核侧解析回传
（`_iir_kernel_analytic` / `_pole_kernel`），前向与梯度双重对偶。

不支持逐位置调制注入幅度的旋钮（`sgc_cold_inject` / `sgc_cold_store` /
`sgc_hash_route` / `sgc_ffn_route` / `ffn_ratio` / `arch_v5` / `*_rms`）：
按既有纪律**明确拒绝**，不静默忽略。

## 2. 双路径对偶与纯度自证

`docs/SPECTRAL_KERNEL_FUSION_DUAL.json`：对 `toeplitz` / `fft` 两种核路径，
比较 `sgc_kernel_fuse=False` 与 `True` 的前向最大差、梯度相对最大差；参数账、
AST 纯度标识符、缺省开关、入口分流一并锁死。判据 `< 1e-9`。

## 3. 壁钟（本机 2 vCPU / 纯 numpy，端到端真训口径）

| 口径 | 未融合 | 融合 | 加速 |
|---|---|---|---|
| fw+bw 微基准 L=128 | 0.13652 s | 0.05172 s | 2.64× |
| fw+bw 微基准 L=256 | 0.26755 s | 0.18247 s | 1.47× |
| fw+bw 微基准 L=512 | 0.77942 s | 0.55356 s | 1.41× |
| **端到端真训 200 步** | **18.76 s** | **13.82 s** | **1.357×** |

微基准与端到端加速比不同：真训里数据 batch、Adam、loss 等固定开销摊薄收益。
**同算力换算必须用端到端口径**，不得拿 2.64× 申报同算力收益。

200 步 `toeplitz` / `toeplitz_fused` / `fft_fused` 的 `bpc128` 逐位一致
（3.307553918612772），证明是纯实现级等价重写，不产生任何新的质量宣称。

## 4. 正式独立 seeds 同算力仲裁

区制：预算取 mamba 826 步本机 wall ≈ 26.76 s；步数 `sgc 387 / mamba 826 /
transformer 1203`；seeds 3/4/5 全臂真训、不复用存档；`n_eval=36` × 3 seeds
= 108 配对窗；`bootstrap_ci` 与仓库同实现。两表全列（同算力主表 + 同步数表），
不冲抵。

判据产物前固定：`F1` sgc−mamba CI95 上界 < 0 且胜窗 > 54；`F2` sgc−transformer
同理；`F3` 新 CI95 上界 < `+0.6153`（`TOTAL_FAIR` 旧 CI 下界，即显著收窄）。
通关 = `F1 ∧ F2 ∧ F3`。

**判定 `DENIED`**：`F1=False / F2=True / F3=True`。原始读数、18 次完整真训
记录在 `docs/SPECTRAL_KERNEL_FUSION_ARBITRATION.json`。

| 表 | sgc | mamba | transformer |
|---|---|---|---|
| equal_budget（387/826/1203 步） | 3.0550 | 2.6547 | 3.0842 |
| equal_steps（各 200 步） | 3.3112 | 3.2137 | 3.8539 |

| 配对 | 差 | CI95 | 胜窗 | 判定 |
|---|---|---|---|---|
| equal_budget/sgc−mamba | **+0.4003** | [+0.3681,+0.4327] | 0/108 | FAIL（F1） |
| equal_budget/sgc−transformer | **−0.0291** | [−0.0557,−0.0027] | 67/108 | PASS（F2） |
| equal_steps/sgc−mamba | +0.0974 | [+0.0860,+0.1085] | 5/108 | 不冲抵主表 |
| equal_steps/sgc−transformer | −0.5427 | [−0.5670,−0.5178] | 108/108 | 不冲抵主表 |

相对 `TOTAL_FAIR` 的 `+0.6565`（CI [+0.6153,+0.6979]），新 CI 上界
`+0.4327 < +0.6153` ⇒ **差距显著收窄 39%**（F3 成立）。同算力下对
transformer 显著反超（CI 全负、67/108 赢），对 Mamba 仍 0/108 全负。
**不拿同步数表冲抵同算力表，不放宽判据、不挑档。**

## 5. 边界

- 全部结论成立于 tiny 规模（d=64、2 层、L=128、V=62）、纯 numpy / 2 线程 CPU
  参考实现；**不进 ICML 200M 主表**，不与 `TOTAL_FAIR` / `FASTPATH` / §1.1
  机制对照台互相冲抵。
- 融合只削掉「每步成本」这堵墙的一部分：本机融合后 sgc 每步 0.0691 s 仍
  贵于 mamba 0.0324 s（2.13×）。同步数 826 步下 sgc 2.7723 vs mamba 2.6715，
  **+0.1008 bpc**，即成本压平后仍有表达力差距。两堵墙必须同时攻破。
- README §9 诚实边界不撤销；门禁 100% ≠ 整体生产可用度 100%。
