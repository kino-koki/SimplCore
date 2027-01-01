# 轴 AF：复极点联合调制被排除——最合法的机制级创新也不便宜、不更强

> 证据：`docs/COMPLEX_POLE_EVIDENCE.json`、`docs/COMPLEX_POLE_CHECK.json`（8/8）；
> 复现 `scripts/complex_pole_bench.py`、`complex_impl_compare.py`、
> `complex_pole_lm_probe.py`、`complex_pole_check.py`。

---

## 0. 结论

上一轮给出的唯一本机内路径是「机制级创新并**先写清允许放弃哪些 SGC
本质属性**」。本轮取**最保守**的一条：只放弃「θ 固定」。
阻尼振荡基本来就是复极点 `ρ·e^{iθ}`，让 ρ 与 θ **同时逐通道输入依赖**，
不引入 QKV / softmax 成对打分 / RoPE / 位置表 / KV cache，
O(1) 状态、对数域 cumsum 并行 + IIR 流式推理全部守住。

**结果：既不便宜也不更强。**

| 档 | 配置 | bpc | `−mamba` | CI95 | wins | wall_ratio |
|---|---|---|---|---|---|---|
| AF1 | (20.0, 0.0, 0.0) 对偶基线 | **2.2948** | −0.0162 | [−0.0538,+0.0206] | 16/36 | 1.823 |
| AF2 | (20.0, 0.6, 1.0) | 2.3312 | +0.0202 | [−0.0130,+0.0537] | 15/36 | 2.606 |
| AF3 | (20.0, 1.2, 1.0) | 2.3533 | +0.0423 | [+0.0109,+0.0741] | 11/36 | 2.600 |
| AF4 | (5.0, 1.2, 1.0) 相位主导 | 2.3597 | +0.0487 | [+0.0042,+0.0956] | 11/36 | 2.464 |

`G1=False`（无 36 窗 CI 上界<0 且 wins>18/36 的档）、**不上正式台**；
`G2=True`（AF1 与轴 AD `pc_M2_a20/3` bpc 差 7.701e-13、
per_window 6.773e-12 ⇒ 实现正确、逐位回退）；
**严格等成本档为空**（wall_ratio 全部远超 [0.97,1.03]），
按 G3 全部只作方向性探路、不进正式判定、不宣称等成本。

主判据 `DENIED` 不变，不新增质量宣称。

## 1. 真空白（代码审查）

全链输入依赖极点轴：P/P′ = 实数阻尼（θ 固定）、P″ = 相位（模长固定）、
轴 AA = 实数阻尼逐通道、damp2/lti/phase = 单标量门且 θ/ρ 二选一。
**模长与相位同时、逐通道输入依赖的复极点从未实现**。

```
s_{m,t,c} = tanh(b_m + amp_r·z_{t,c}),  z_{t,c} = x_{t,c}·g_c
r_{m,t,c} = 0.5 + Δr·s
θ_{m,t,c} = θ_scale·θ0_m + amp_th·Δθ·s
a_{m,t,c} = r·exp(iθ)                 （复极点，M×d 一阶复状态）
Λ = exp(cumsum(log a)),  h = Λ·cumsum(u/Λ) → 取实部
```

**零新增参数**：与轴 AA 共用 `(d,)` 门 `g`，
`amp_r/amp_th/θ_scale` 为标量超参不进参数账。

## 2. 前置微基准：两次并列登记、不挑档

**首轮** `COMPLEX_POLE_BENCH.json`：θ 幅度=0 时固定相位偏置 th0≠0
导致 M1 对偶失败（**设计缺陷**）；复数 cumsum 相对实数 tri@ 慢
3.005×（该轮实数 20.40ms 异常快）。

**修设计后** `complex_impl_compare.py`：
`θ = θ_scale·th0 + amp_th·Δθ·tanh(b_r + amp_r·z)`，
对偶 fwd 2.176e-14 / grad 2.984e-13、tri vs cumsum fwd 0.0；
`finite_diff_gradcheck` 最大相对误差 1.153e-09 / 1.813e-09；
速度 real 46.10ms / complex_tri(zgemm) 57.00ms (1.236×) /
complex_cumsum 40.95ms (**0.888×**)。

**方法学发现（本轮实质成果之一）**：共享 CPU 微基准不可靠——
首轮 3.005× 慢、次轮 0.888× 快，而端到端真训实测 **1.823~2.606× 慢**。
两次并列登记、不挑好看的档；**每步成本必须以端到端真训实测为准**，
与轴 Y 成本校准波动的故事同构。采用对偶/gradcheck 通过的 cumsum 路径。

## 3. 口径（完全继承轴 AD 严格等成本，产物前固定）

`4991 / 4854` 步（轴 AD `wall_ratio=1.0102`）、`lr=1e-2`、
warmup=20% steps、cosine 到 steps、两臂同构、
`mamba_parallel_scan=True`、`corpus.txt` 端到端梯度真训、
`eval_windows(36,128,12345)`、严格串行、seed=3；
mamba 读数复用入库 `LONGRUN_FORMAL_CACHE.json` 的 `mamba/3`。

四档产物前固定，不按结果加档；每档登记实际 wall_ratio。

## 4. 归因

**机制侧**：相位调制从 0 增到 1.2 使 bpc **单调变差**
2.2948→2.3312→2.3533→2.3597。LM 语料最优时间尺度近乎固定，
输入依赖相位调制不提供表达力红利，反成优化负担；
与条件②/轴 W 的「训练上学到」只在可变时间尺度结构化任务成立、
轴 T 搬上 LM 未复现同构。

**成本侧**：numpy 下 BLAS 实数 GEMM 是最优路径，复数逐元素
cumsum / 除法 / exp / log 在完整 tape 里开销 1.8~2.6×。
与 README §1「训练走 FFT」、轴 E 的 LTI 关联扫描、cumsum 兑现、
分组融合同构——**理论性质成立但常数/吞吐优势需 GPU 内核**。

**与上一轮结构界限的关系**：「稳定翻盘需 ≥0.0484 bpc、
超已观测上限 0.0205 的 2.36 倍」不被挑战；本轴不仅没缩小效应量差距，
还额外排除了最合法的一条机制级创新路径。
轴 AD `E1/E2=False`、轴 AE `F1=False` 保留不撤销。

## 5. 交付与状态

复现脚本 3 个 + `complex_pole_check.py` 8 门接入 CI core
（74 → **75** 步）；同步 `README.md` / `docs/CLAIMS.md` /
`CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（75/3/4）、`complex_pole_check` 8/8、
`turnaround_check` 8/8、其余自证全 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 5b. 推送基线漂移与三方合并（如实登记）

推送时远端 HEAD 由 `9be738ae` 连续漂移 **5 个提交**到 `b382d8a0`
（29 个改动文件），其中 **2 个**与本轮文件重叠
（`MANIFEST.sha256`、`CHANGELOG.md`）。对方新增
`EQUAL_COMPUTE_FINAL_EVIDENCE`、`SGC_DOSE_AUDIT/CHECK/EVIDENCE`、
`SGC_LAYER_DOSE_EVIDENCE` 与第三十九/四十阶段（§32 对账、C 层 ABI、
编译矩阵、真并发、引用完整性、热点剖析）。

处理：**以远端为基底三方合并**——CHANGELOG 保留远端全部章节再追加本轮
轴 AF 章节；MANIFEST 以远端 345 条为基底仅重算本轮改动文件 sha。
改用最新 tree 作 base，未覆盖、未 force。

**口径并存**：对方剂量/ABI/并发等口径与本台 LM 端到端梯度真训、
固定步数确定性口径不同 ⇒ 不互相冲抵、不改写本台 `DENIED`、
也不把对方宣称算作本轮成果。详见 `COMPLEX_POLE_EVIDENCE.json`
的 `push_base_drift`。

## 6. 仅剩路径（都在本机之外）

1. 设备侧 200M/10h 真机 `--execute`（规模化可能改变区制，tiny 不外推）
2. 需 torch/GPU 的 fastpath 预注册臂与**复极点 GPU 内核兑现**
3. 机制级创新需先写清允许放弃哪些 SGC 本质属性、纯度三层与
   Mamba 界限如何重画
4. 带 `workflow` scope 的 CI 启用

## 7. 边界

- **不作质量宣称**：tiny 形状 d=64 / 2 层 / V=62 / `corpus.txt` /
  纯 numpy 2 线程 CPU；不进 ICML 200M 主表、不与既有各台冲抵。
- 轴 T~AF 各台**并列登记、不互相冲抵**；失败配置全登记不删、
  不挑档、不按结果改判据；微基准两次并列登记不挑档。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 主判据 `DENIED` 不变；**README §9 不撤销**；
  门禁 100% ≠ 整体生产可用度 100%。
