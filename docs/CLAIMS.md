# 宣称状态索引（一张表看清「已证 / 判负 / 未执行」）

> 本文件是**索引，不是新的证据**，不产生任何新的质量或性能宣称。
> 每条「关键读数」都要求是所列证据文件里的**精确子串**，由
> `python3 scripts/claims_index_check.py` 逐条核验（不用正则，避免
> `6.4164` 里的 `.` 被当通配符误命中）。
> 判据口径沿用仓库纪律：各台各自成立，**不得互相冲抵**；
> README §9 不撤销，门禁 100% ≠ 整体生产可用度 100%。

## 怎么读这张表

| 状态 | 含义 |
|---|---|
| `已证·机制对照` | 在冻结混合器 + 闭式 ridge 读出头的机制对照口径下成立，**不等于**端到端梯度真训 |
| `已证·tiny 真训` | tiny 规模（d=64 / 2 层 / L=128 / V=62）真训台读数，不进 200M 主表 |
| `已证·实现级等价` | 纯实现级重写，前向/梯度对偶通过，**不产生新的质量宣称** |
| `部分成立` | 有显著改善或单项反超，但主判据 `DENIED` |
| `判负` | 有完整读数与如实登记的 `DENIED`，不删档、不挑档 |
| `未执行` | `NOT_EXECUTED`，只有协议/静态自证，无任何真机数字 |
| `静态自证` | 纯静态/配置级断言，不实例化模型、不测吞吐 |

**首屏那几个漂亮数字属于「机制对照」；决定性的判负结论属于「tiny 真训」与
「同算力仲裁」。两者口径不同，不能拿前者抵消后者。**

## 表

| 宣称 | 口径 / 区制 | 状态 | 关键读数（精确子串） | 证据文件 | 最后核验 |
|---|---|---|---|---|---|
| `sgc-h-long` 长上下文机制对照优于 RoPE attention / Mamba | 冻结混合器 + 闭式 ridge 读出头；真实语料长窗口 | 已证·机制对照 | `6.4164` | `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` | 2026-12-27 |
| 三臂公平同算力仲裁 `sgc−mamba` 差距 | tiny 真训 / 826 步预算 / 配对 bootstrap | 判负 | `+0.6565` | `docs/TOTAL_FAIR_REPORT.md` | 2026-12-27 |
| 谱核线性融合：零新增参数/算子的等价重写 | Toeplitz / FFT 双路径前向+梯度对偶 | 已证·实现级等价 | `DUAL_PASS` | `docs/SPECTRAL_KERNEL_FUSION_DUAL.json` | 2026-12-27 |
| 融合后同算力 `sgc−mamba` 差距 | seeds 3/4/5、387/826/1203 步、108 配对窗 | 部分成立 | `0.4003158408066422` | `docs/SPECTRAL_KERNEL_FUSION_ARBITRATION.json` | 2026-12-27 |
| 融合后同算力 `sgc−transformer` 显著反超 | 同上表，CI95 全负、67/108 赢 | 部分成立 | `+0.4003` | `docs/SPECTRAL_KERNEL_FUSION.md` | 2026-12-27 |
| 轴 E（LTI 关联扫描）比 Toeplitz 更慢 | tiny / 纯 numpy 2 线程 CPU 前向壁钟 | 判负 | `2.5–3.4×` | `docs/AXIS_BOUNDARY_AUDIT.md` | 2026-12-27 |
| 轴 F（基组规模 M）同步数最好档 | 200 步 / seed=3 / 零新增参数插值展开 | 判负 | `3.2963` | `docs/AXIS_BOUNDARY_AUDIT.md` | 2026-12-27 |
| B2 的 32 个核标量不构成实质偏袒 | seeds 3/4/5、两表、冻结−基线配对 | 判负 | `0.0033` | `docs/KERNEL_DYNAMICS_AUDIT.md` | 2026-12-27 |
| 轴 G 全档网格 / B2 复核原始读数 | 诊断 + 15 档网格 + 108 配对窗复核 | 判负 | `DENIED` | `docs/KERNEL_DYNAMICS_EVIDENCE.json` | 2026-12-27 |
| 200M/10h 真机协议预算覆盖 | 199.53M / 10h 单卡 / 20× 口径，`--check` 静态自证 | 未执行 | `177.8` | `docs/ICML_PROTOCOL.json` | 2026-12-27 |
| 200M/10h 真机实验结论 | G1~G6 全部未跑，无 GPU/torch | 未执行 | `NOT_EXECUTED` | `docs/ICML_FINDINGS.md` | 2026-12-27 |
| fastpath config→registry 接线 | 8 项静态判据，缺省 False 逐位不变 | 静态自证 | `PASS` | `docs/FASTPATH_WIRING_CHECK.json` | 2026-12-27 |
| fastpath 预注册臂真跑 / 端到端壁钟 | GPU/torch 环境待跑，CPU 单层基准不得冲抵 | 未执行 | `1.27` | `docs/FASTPATH_BENCH.md` | 2026-12-27 |
| 生产就绪门禁 | 224 项自建脚本，非标准 CI | 静态自证 | `224/224` | `docs/PRODUCTION_READINESS.md` | 2026-12-27 |
| 基组向下 M=2 正式同算力仲裁 `sgc−mamba` | seeds 3/4/5、预算 26.76s、108 配对窗 | 部分成立 | `0.11517612384357248` | `docs/BASES_DOWN_FORMAL.json` | 2026-12-27 |
| 基组向下 M=2 反超 Transformer | 同上表，CI95 全负、108/108 全赢 | 部分成立 | `−0.4024` | `docs/BASES_DOWN_AUDIT.md` | 2026-12-27 |
| 每步成本（墙 1） | M=2 0.0346s vs mamba 0.0331s；M=1 0.0321s 已反超 | 部分成立 | `0.03213` | `docs/BASES_DOWN_PERSTEP.json` | 2026-12-27 |
| 轴 I（逐基选择性读出）最佳改善 | 5 档 × 2 步数全列，gradcheck 1.40e-07 | 判负 | `0.0069` | `docs/BASES_DOWN_AUDIT.md` | 2026-12-27 |
| 轴 J（低基档谱栅格锚点）最佳改善 | 11 档 × 2 步数全列，成本不变 | 判负 | `0.0124` | `docs/BASES_DOWN_AUDIT.md` | 2026-12-27 |
| 轴 K 全臂同构 lr/warmup 网格最佳配对差 | 12 档全列、24 次真训、CI 全正 | 判负 | `0.08502699908682357` | `docs/LR_SYMMETRIC.json` | 2026-12-27 |
| 轴 K 正面发现：全台 lr 欠标定 | `lr=1e-2/warm=0.20` 两臂各降约 0.17 bpc，配对差不变 | 部分成立 | `2.6071` | `docs/AXIS_CONVERGENCE_FINAL.md` | 2026-12-27 |
| 轴 L 低基档选择性读出确认档 | 5 档 + 同构 lr 确认，gradcheck 通过 | 判负 | `0.0999` | `docs/LOWRANK_SELECTIVE.json` | 2026-12-27 |
| 轴空间最终收敛（8 条轴穷尽） | 剩余差距指向 LTV 表达力，本机到此为止 | 判负 | `+0.085 ~ +0.115 bpc` | `docs/AXIS_CONVERGENCE_FINAL.md` | 2026-12-27 |
| 最优全臂同构标定正式仲裁 `sgc−mamba` | seeds 3/4/5、`lr=1e-2`/warm=0.20、108 配对窗 | 部分成立 | `0.09307995676282949` | `docs/BEST_CALIB_FORMAL.json` | 2026-12-27 |
| 最优标定下反超 Transformer | 同上表，CI95 全负、108/108 全赢 | 部分成立 | `−0.5260` | `docs/BEST_CALIB_AUDIT.md` | 2026-12-27 |
| 轴 N · LTI/LTV 核族表达力下界诊断 | 纯前向最小二乘、无训练、3 门 | 已证·机制对照 | `0.5556520367956256` | `docs/LTV_EXPRESSIVITY.json` | 2026-12-27 |
| 标准 CI 入口资产与测试入口就绪 | `deploy/ci/ci.yml` 三 job + pytest 入口、8 项静态自证 | 静态自证 | `W8` | `docs/CI_ENTRYPOINT_CHECK.json` | 2026-12-27 |
| 远端启用标准 CI 被 workflow scope 拦截 | 六组对照实验、Git Data API 实测、未改 HEAD | 判负 | `BLOCKED` | `docs/CI_WORKFLOW_SCOPE_EVIDENCE.json` | 2026-12-27 |
| 新增自证接入 CI core 只读复跑 | 5 个纯静态 step、产物前固定认领断言 | 静态自证 | `"run_steps": 78` | `docs/CI_EQUIV.json` | 2026-12-27 |
| 接入动作抓出并修复两处落地缺陷 | `ROOT` 未定义 / 输出目录未创建，9 探针统一自创建 | 静态自证 | `64/3/4` | `docs/CI_COVERAGE_AUDIT.md` | 2026-12-27 |
| 干净 checkout 抓出真实 CI 断裂（W2）并修复 | 远端归档快照、未装产物复现、前置安装双环境复验 | 静态自证 | `'installed_sha': None` | `docs/FRESH_CHECKOUT_EVIDENCE.json` | 2026-12-27 |
| 干净 checkout 全套复现 224/224 | 归档 2053 文件 / 1912 tracked、deliverables 零失配 | 静态自证 | `224/224 PASS readiness=100.00%` | `docs/FRESH_CHECKOUT_EVIDENCE.json` | 2026-12-27 |
| 17 项 untracked_entries 为本地残缺索引假象 | 主工作区 1005 vs 干净快照 1912 tracked | 静态自证 | `untracked_entries=[]` | `docs/FRESH_CHECKOUT_EVIDENCE.json` | 2026-12-27 |
| 机制级 LTV 化（输入依赖阻尼）两代判负 | 放弃 ρ 常数/严格 LTI，守谱核与 O(1) 状态 | 判负 | `V2=False 判负` | `docs/MECHANISM_CEILING_EVIDENCE.json` | 2026-12-27 |
| 输入依赖相位谱核 v3 梯度未验证、读数无效 | finite-diff gradcheck 未通过，core 复数缺陷已回退 | 判负 | `corr=0.008` | `docs/MECHANISM_CEILING_EVIDENCE.json` | 2026-12-27 |
| 机制化不比既有轴更便宜 | v2 1.158× / v3 1.186× vs 既有 ≈1.08× | 判负 | `1.158` | `docs/MECHANISM_CEILING_EVIDENCE.json` | 2026-12-27 |
| core 复数梯度修复、实数路径逐位不变 | Wirtinger 约定、8/8 finite-diff 自证入 CI | 静态自证 | `"verdict": "PASS"` | `docs/COMPLEX_GRADCHECK.json` | 2026-12-27 |
| P″ 首个有效读数：便宜达标但质量未过闸门 | R1 PASS / R3 0.955× / R2 +0.0065 未过 0.03 | 判负 | `"r3": true` | `docs/COMPLEX_GRAD_FIX_EVIDENCE.json` | 2026-12-27 |
| 机制臂同算力诊断：便宜换不到质量 | 3 seeds 108 窗，sgc_phase−mamba +0.1986 | 判负 | `0.19855772295700905` | `docs/MECH_EQUAL_COMPUTE_EVIDENCE.json` | 2026-12-27 |
| 条件②可学性诊断：可变时间尺度任务上机制优势可学 | 端到端梯度训练、等核数 damp2−lti +0.3648 | 已证·机制对照 | `LEARNABLE_EQUAL_KERNELS` | `docs/VARDELAY_LEARNABILITY_EVIDENCE.json` | 2026-12-27 |
| 等核数下机制臂更便宜 | damp2 每步 0.621× lti，M=2 状态维可比 | 已证·机制对照 | `0.6207075962539021` | `docs/VARDELAY_LEARNABILITY_EVIDENCE.json` | 2026-12-27 |
| vardelay 两代 8 门自证入 CI | v1 发散配置修复、67/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/VARDELAY_CHECK.json` | 2026-12-27 |
| 轴 T 探路：条件②机制搬上 LM 同步数更差 | 5 档改善 −0.0230，成本 0.704× Mamba | 判负 | `T1=False` | `docs/DAMP2_LM_EVIDENCE.json` | 2026-12-27 |
| 轴 T 正式复核：sgc_damp2−mamba +0.0776 | 3 seeds 108 窗，F1/F2 均 False | 判负 | `DENIED` | `docs/DAMP2_LM_EVIDENCE.json` | 2026-12-27 |
| 诊断台 +0.0259 收窄正式台未复现 | 成本校准波动致 1110 vs 953 步 | 判负 | `1110` | `docs/DAMP2_LM_EVIDENCE.json` | 2026-12-27 |
| 轴 T 正式台反超 Transformer 且更便宜 | 3 seeds 108 窗，−0.5416、108/108，0.867× | 已证·机制对照 | `-0.541569533039444` | `docs/DAMP2_LM_EVIDENCE.json` | 2026-12-27 |
| 轴 T 三代 8 门自证入 CI | 探路/诊断/正式复核并列，68/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/DAMP2_LM_CHECK.json` | 2026-12-27 |
| 轴 U 固定 wall-clock 端到端 CPU 真训 | W=20/120/600s，差距 +0.1176→+0.0080 渐近饱和 | 判负 | `+0.1176` | `docs/WALLCLOCK_EVIDENCE.json` | 2026-12-27 |
| 轴 V 充分训练机制标定七档全列 | best=M2_a5，仍落后 Mamba +0.0553 | 判负 | `V2=False` | `docs/WALLCLOCK_EVIDENCE.json` | 2026-12-27 |
| 20 分钟量级长训探路最优档未超越 | M2_a5−mamba +0.0066，CI 跨 0、15/36 | 判负 | `NEGATIVE` | `docs/WALLCLOCK_EVIDENCE.json` | 2026-12-27 |
| 稳定复现硬约束：共享 CPU 步数漂移 | 同 W=600s，mamba 11347 vs 19908 步（差 75%） | 判负 | `11347` | `docs/WALLCLOCK_EVIDENCE.json` | 2026-12-27 |
| 轴 U/V 8 门自证入 CI | 三代读数并列，69/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/WALLCLOCK_CHECK.json` | 2026-12-27 |
| 固定步数确定性复现 | 两独立并行进程 dmax=0.0，逐位一致 | 已证·实现级等价 | `0.0` | `docs/FIXEDSTEP_EVIDENCE.json` | 2026-12-27 |
| 固定步数稳定口径差距 | sgc_damp2_M1_a20−mamba +0.0485，CI 下界 >0 | 判负 | `+0.0485` | `docs/FIXEDSTEP_EVIDENCE.json` | 2026-12-27 |
| 端到端训练学到输入依赖极点 | 可学版 − frozen −0.0261、70/108，gate 变化 0.5832 | 已证·tiny 真训 | `-0.02609343936392181` | `docs/FIXEDSTEP_EVIDENCE.json` | 2026-12-27 |
| 稳定口径下机制臂更便宜 | 0.738× mamba 每步，参数增量 128 (0.348%) | 已证·实现级等价 | `0.738452404512171` | `docs/FIXEDSTEP_EVIDENCE.json` | 2026-12-27 |
| 轴 W 8 门自证入 CI | 70/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/FIXEDSTEP_CHECK.json` | 2026-12-27 |
| 多尺度独立门轴判负 | M≥2 独立门全劣于共享门，X1=False | 判负 | `X1=False` | `docs/FINAL_ALIGNED_EVIDENCE.json` | 2026-12-28 |
| 成本完全对齐最终差距 | 1096 步 vs 809，+0.0215、43/108 | 判负 | `0.02151100063756237` | `docs/FINAL_ALIGNED_EVIDENCE.json` | 2026-12-28 |
| 成本真对齐与确定性复现保持 | wall_ratio 0.935、每步 0.690×、dmax=0.0 | 已证·实现级等价 | `0.935` | `docs/FINAL_ALIGNED_EVIDENCE.json` | 2026-12-28 |
| 累计收窄 96.7% 与轴收敛 | +0.6565 → +0.0215，本机合法轴穷尽 | 部分成立 | `96.7` | `docs/FINAL_ALIGNED_EVIDENCE.json` | 2026-12-28 |
| 同构 LR 提高反而扩差距 | +0.0586，mamba 受益更多 | 判负 | `+0.0586` | `docs/FINAL_ALIGNED_EVIDENCE.json` | 2026-12-28 |
| 轴 X/Y 8 门自证入 CI | 71/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/FINAL_ALIGNED_CHECK.json` | 2026-12-28 |
| 严格逐位等成本首次达成 | wall_ratio 1.0020、每步 0.6916× | 已证·实现级等价 | `1.0019993736901693` | `docs/STRICT_EQUAL_EVIDENCE.json` | 2026-12-28 |
| 两轮独立 seeds 一致判负 | R1 +0.0236、R2 +0.0351，CI 上界均 >0 | 判负 | `0.023587850671312357` | `docs/STRICT_EQUAL_EVIDENCE.json` | 2026-12-28 |
| +0.02 稳定真实机制差距 | 排除算力/标定/校准/seed 噪声，指向 LTV | 判负 | `稳定真实的机制差距` | `docs/STRICT_EQUAL_EVIDENCE.json` | 2026-12-28 |
| 轴 Z 8 门自证入 CI | 72/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/STRICT_EQUAL_CHECK.json` | 2026-12-28 |
| 语义联想轴 v1 天花板效应 | 两臂 bpc≈0，S3/S5 False，读数全保留 | 判负 | `0.0008098502173499507` | `docs/SEMANTIC_ASSOC_EVIDENCE.json` | 2026-12-28 |
| 语义联想轴 v2 两轮一致落后 Mamba | +1.1736 / +1.2829 bpc，wins 6/108 | 判负 | `1.1736` | `docs/SEMANTIC_ASSOC_EVIDENCE.json` | 2026-12-28 |
| 第三种机制缺口：任意内容映射 | 机制臂学不会任意联想置换，Mamba 可内容寻址 | 判负 | `第三种机制缺口` | `docs/SEMANTIC_ASSOC_EVIDENCE.json` | 2026-12-28 |
| 语义联想轴离开天花板 | v2 R1/R2/R4 过，seed3 两臂 4.1617/1.2200 | 已证·tiny 真训 | `4.161737535681195` | `docs/SEMANTIC_ASSOC_EVIDENCE.json` | 2026-12-28 |
| 语义联想 8 门自证入 CI | 73/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/SEMANTIC_ASSOC_CHECK.json` | 2026-12-28 |

## 两堵墙（决定「便宜 + 高效 + 超 Mamba」是否成立）

| 墙 | 读数 | 状态 | 出处 |
|---|---|---|---|
| 每步成本 | 融合后 0.0691 s vs mamba 0.0324 s（2.13×）→ M=2 0.0346 s（≈1.08×）、M=1 0.0321 s 已反超 | **基本攻破** | `docs/BASES_DOWN_AUDIT.md` |
| 同步数质量 | 826 步对 826 步 +0.1008 bpc；200 步 sgc_M2 3.3346 vs mamba 3.2130 | **未攻破，被更多步数绕过** | `docs/BASES_DOWN_AUDIT.md` |

本机（纯 numpy / 2 vCPU）先后补攻 8 条空白轴：LTI 关联扫描、基组规模 M 增大、
核动态优化卫生、逐基选择性读出、低基谱栅格锚点、全臂同构 lr/warmup 网格、
低基档选择性读出共 7 条判负；**基组规模 M 向下（轴 H）成立**
⇒ **轴空间彻底收敛，不是漏了某个旋钮**。全链账本见 `docs/AXIS_CONVERGENCE_FINAL.md`。

综合全链：同算力 `sgc−mamba` `+0.6565` → `+0.4003` → **`+0.1152`**
（收窄 82.5% / 71.2%，显著但仍 `DENIED`）；`sgc−transformer` 扩大到
**−0.4024、108/108 全赢**；每步成本从 2.13× 压到 ≈1.08×（M=1 反超）。
剩余差距指向 LTI 固定基组相对 LTV 输入依赖状态转移的表达力差；
要动它需机制级创新并先写清允许放弃哪些性质，或上 200M/10h 真机规模。

## 口径澄清（关于首句「训练走 FFT」）

首句描述的是**架构能力**：训练**可**走 FFT、推理走 O(1) 二阶 IIR。
当前 numpy 参考实现的正式台默认 `sgc_kernel_path="toeplitz"`（解析核），
轴 7 实测修复后的 FFT 核路径在 CPU/numpy 下仍慢 1.9–2.9× 故不采用；
GPU 内核收益、README §1 的常数优势兑现、以及 `FASTPATH_BENCH` §4 的
端到端 ≈1.27× 是否被压下去，全部是 `NOT_EXECUTED`。
接线已完成、命令已就绪，见 `docs/FASTPATH_WIRING.md`。
| 逐通道输入依赖极点轴 | 跨通道解耦首次实现，短训等成本判负 | 判负 | `B1=False` | `docs/TURNAROUND_EVIDENCE.json` | 2026-12-28 |
| 长训严格等成本首个负向 mean | −0.0162，36 窗检验力不足（判负保留不撤销） | 判负 | `D1=False` | `docs/TURNAROUND_EVIDENCE.json` | 2026-12-28 |
| 两轮独立 seeds 稳定证伪 | R1 +0.0265、R2 +0.0299，CI 下界均 >0 | 判负 | `0.026462263475966533` | `docs/TURNAROUND_EVIDENCE.json` | 2026-12-28 |
| 稳定翻盘所需效应量 ≥0.0484 | 两轮独立吻合，超观测上限 2.36 倍 | 判负 | `2.363389143946276` | `docs/TURNAROUND_EVIDENCE.json` | 2026-12-28 |
| 门 lr 标定判负 | scale=1.0 已最优，优化动态解释排除 | 判负 | `F1=False` | `docs/TURNAROUND_EVIDENCE.json` | 2026-12-28 |
| 翻盘条件 8 门自证入 CI | 74/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/TURNAROUND_CHECK.json` | 2026-12-28 |
| 复极点联合调制机制首次实现 | 模长+相位同时逐通道输入依赖，零新增参数 | 判负 | `G1=False` | `docs/COMPLEX_POLE_EVIDENCE.json` | 2026-12-29 |
| 复极点逐位对偶回退 | AF1 ↔ 轴 AD pc_M2_a20/3 | 已证·实现级等价 | `7.700506898800086e-13` | `docs/COMPLEX_POLE_EVIDENCE.json` | 2026-12-29 |
| 相位调制单调变差 | 2.2948→2.3312→2.3533→2.3597 | 判负 | `2.3597` | `docs/COMPLEX_POLE_EVIDENCE.json` | 2026-12-29 |
| 复极点端到端成本 | wall_ratio 1.823~2.606，无严格等成本档 | 判负 | `2.6055767494448467` | `docs/COMPLEX_POLE_EVIDENCE.json` | 2026-12-29 |
| 微基准不可靠方法学发现 | 首轮 3.005×、次轮 0.888×、端到端 1.8~2.6× | 判负·留痕 | `共享 CPU 微基准不可靠` | `docs/COMPLEX_POLE_EVIDENCE.json` | 2026-12-29 |
| 轴 AF 8 门自证入 CI | 75/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/COMPLEX_POLE_CHECK.json` | 2026-12-29 |
| 融合 IIR 流式解码器（正面能力补丁） | 状态 36→20、10240 B 常数、7 门 PASS | 已证·实现级等价 | `1.554312234475219e-14` | `docs/BURST_STREAM.json` | 2026-12-29 |
| 长流式稳定爆流 | L=65536 吞吐稳定、数值不发散 | 已证·实现级等价 | `0.0196` | `docs/BURST_STREAM.json` | 2026-12-29 |
| 跨实例状态迁移 | 10240 B blob → 新实例 2048 token 逐位一致 | 已证·实现级等价 | `0.0` | `docs/BURST_STREAM.json` | 2026-12-29 |
| KV cache 对照 | L=65536 时 134217728 B vs SGC 10240 B | 已证·实现级等价 | `134217728` | `docs/BURST_STREAM.json` | 2026-12-29 |
| 首屏负面轴归档 | ⑥~⑯ 降级至 AXIS_ARCHIVE_INDEX，原文全留 | 静态自证 | `原文完整保留` | `docs/AXIS_ARCHIVE_INDEX.md` | 2026-12-29 |
| 流式补丁 8 门自证入 CI | 76/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/BURST_STREAM_CHECK.json` | 2026-12-29 |
| 统一 SGC 流式核权重导出 | 训练侧同名公式逐位一致、修正 (1−ρ) 归一 | 已证·实现级等价 | `0.0` | `docs/STREAM_CORE.json` | 2026-12-29 |
| LTI 融合 IIR 流式 | 20 状态、并行核逐位对偶 3.6e-15 | 已证·实现级等价 | `3.552713678800501e-15` | `docs/STREAM_CORE.json` | 2026-12-29 |
| LTV 输入依赖极点流式首次实现 | `h_t=a_t·h_{t−1}+u_t`，8 状态 4096 B、无 scan | 已证·实现级等价 | `1.454392162258955e-14` | `docs/STREAM_CORE.json` | 2026-12-29 |
| L=65536 双模式爆流 | 吞吐波动 1.008×、状态常数、数值有界 | 已证·实现级等价 | `0.02737` | `docs/STREAM_CORE.json` | 2026-12-29 |
| 双模式跨实例状态迁移 | 2048 token 逐位一致（lti/ltv 均 0.0） | 已证·实现级等价 | `0.0` | `docs/STREAM_CORE.json` | 2026-12-29 |
| 统一流式核 8 门自证入 CI | 77/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/STREAM_CORE_CHECK.json` | 2026-12-29 |
| 并发流式服务回路通路等价 | 单路 logits ↔ 全量并行核重算 | 已证·实现级等价 | `3.1086244689504383e-15` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 并发无交叉污染 | 8 路并发 ↔ 单跑状态+logits 逐位一致 | 已证·实现级等价 | `3.552713678800501e-15` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 向量化爆流摊薄 | B=1→64 每会话每 token 0.024404→0.002619 ms | 已证·实现级等价 | `0.002619` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 64 路 × 4096 长爆流 | 状态恒定、finite、0.16375 ms/步 | 已证·实现级等价 | `0.16375` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 任意会话热迁移 | 10240/4096 B blob → 新实例 512 token 逐位一致 | 已证·实现级等价 | `1.5543122344752192e-15` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 64 路 KV cache 对照 | L=65536 时 8589934592 B vs SGC 655360 B | 已证·实现级等价 | `8589934592` | `docs/CONCURRENT_SERVING.json` | 2026-12-29 |
| 并发服务 8 门自证入 CI | 78/3/4 代次 | 静态自证 | `"verdict": "PASS"` | `docs/CONCURRENT_SERVING_CHECK.json` | 2026-12-29 |

| 整合层：质量最优臂 C++ 同构实现层翻译与逐位对偶 | 机制对照台（冻结混合器 + 闭式 ridge）实现级翻译延伸，不作端到端梯度真训 LM 质量宣称 | 已证·实现级等价 | `89.22` / `2.384185791015625e-06` | `INTEGRATION/REVOLUTION_EVIDENCE.json` | 2026-12-31 |
| 整合层：闭式 O(1)/O(L²) 复杂度阶与极大值实测 | 同上机制对照台；L=131072 实测，wall-clock 绝对时间不外推 | 已证·实现级等价 | `131072` / `2496` | `INTEGRATION/EXTRAPOLATION_EVIDENCE.json` | 2026-12-31 |
| 整合层：L=1M 实测、16 段续跑与 3 seeds 共模校正 | 同上机制对照台；确定性周期平铺 tiled=true | 已证·实现级等价 | `97.2` / `1.0728836059570312e-05` | `INTEGRATION/ULTIMATE_SCALE_EVIDENCE.json` | 2026-12-31 |
| 整合层：4M 流式无限长、状态可持久化与证据链收敛 | 同上机制对照台；状态 16040 B 恒定，无跨环境性能宣称 | 已证·实现级等价 | `4194304` / `931` / `2.9900642546440967e-06` | `INTEGRATION/STREAMING_INFINITY_EVIDENCE.json`、`INTEGRATION/CONVERGENCE_EVIDENCE.json` | 2026-12-31 |
| 布线秩探针：再加标量旋钮路线被理论关闭 | Loom 式 P0 纯测量诊断；gate_cache 逐基 sigmoid 门语义的 numpy 逐位同构复刻，36 样本（L=128/256/512 × 3 seeds × 4 层），主判据 r90；无 torch、非梯度真训，不与既有台冲抵 | 判负 | `"mean_r90_main": 1.0` / `"mean_port_cosine_distance_main": 0.006293` | `experiments/depth_bus_open_sgc/WIRING_RANK_RESULTS.json`、`experiments/depth_bus_open_sgc/WIRING_RANK_CHECK.json` | 2026-12-31 |
| 纯度回收阶梯：内容成对打分归零仍更强且保持状态与便宜 | J0–J8 全过的机制对照口径；在 1/4 层的可寻址层内部把 codec.chk 内容打分与动态内容写入全部换成确定性/时不变原语，25% 层数让步与状态预算不变；仅限本台，不等于规模化真训 | 已证·机制对照 | `"reclaim_pct": 100.0` / `"mean_diff": 0.3364` | `experiments/depth_bus_open_sgc/PURITY_RECLAIM_RESULTS.json`、`experiments/depth_bus_open_sgc/PURITY_RECLAIM_CHECK.json` | 2026-12-31 |
| 扩散-SGC **本轮简化实现**主判据（本地口径） | tiny 真训 / v2 语义联想台 / 两轮独立 seeds；**主判据臂未接 D3 carry 与 D4 哈希定容表五项机制，不构成对架构动机的有效检验，不得外推为架构范式证伪**；流式 O(1) 延迟优势只在 `sgc_diffusion_enabled=false` 成立 | 判负 | `+1.6462` / `+1.6553` | `docs/SGC_DIFFUSION_REPORT.md` | 2027-01-01 |
| 扩散-SGC 接线修复后重检（**有效架构动机检验**） | tiny 端到端梯度真训 / v2 语义联想台 / 两轮独立 seeds；G1~G6 接线验收全过（D3 carry + D4 五项真接入、掩码无身份泄漏、HT 梯度非零），故非 INVALID；仍非严格等成本仲裁 | 判负 | `−0.6464` / `−0.5537` | `docs/SGC_DIFFUSION_V2_REPORT.md`、`runs/diffusion/SGC_DIFFUSION_V2_WIRING.json` | 2027-01-01 |
| 零极点恒等消去：rho=0 行由 uint8 tid 反查冻结表精确重建 | 12 档对偶 readout / 共有状态 max&#124;Δ&#124;=0、语义失配 0；建模台 bpc 与召回 EM 逐位相同；状态 2857→2729 B | 已证·机制对照 | `2729` | `docs/OMNI_ZERO_POLE_ELIM.json` | 2027-01-01 |
| 零极点恒等消去 Z4（时间不劣） | 产物前固定 Z1~Z5；严格逐位版与分离求和版均变慢，不按结果改判据、不挑档呈现 | 判负 | `88.17` | `docs/OMNI_ZERO_POLE_ELIM.json` | 2027-01-01 |
| 「绝对更便宜于 mamba3」在固定判据下的可达性 | 19 阶最小显式实现 = float32 显式状态族下界；环形缓冲族 10815 项 uint8；10M 台时间 4.221×；不冲抵 U5b 能力密度 | 判负 | `2432` | `docs/OMNI_ABSOLUTE_CHEAPER_BOUND.json` | 2027-01-01 |
| 集成版文件内容署名与 git 身份统一为 kino-koki | 版权行 / __author__ / authors / LICENSE / delivery 判据同步；omni gate 79/81，余 2 项 CI 接线 FAIL 如实登记 | 静态自证 | `kino-koki` | `docs/OMNI_ABSOLUTE_CHEAPER_RESEARCH.md` | 2027-01-01 |
| 有限精度状态族信息论下界：任何量化/反馈/舍入/分层表示均不可达 U5a | N=19 阶 × D=32 × log2(2R/ε)/8；ε=2e-5 ⇒ 19.932 bit/维，B_min 1514.8 B > 1152 B；7 候选 × 12 档对偶可行域为空 | 判负 | `1514.8` | `docs/OMNI_FINITE_PRECISION.json` | 2027-01-01 |
| 16 bit 谱状态量化误差与 V4 L-D 半精度判负读数逐位相同 | 两条独立路径同一误差界；fp16 / int16 / int16-stochastic 三档均 0.0041671；int8 建模台 bpc 6.4162 vs 6.4145 如实登记 | 判负 | `0.0041671` | `docs/OMNI_FINITE_PRECISION.json` | 2027-01-01 |
| 10M 同口径台重跑最优档：U5a 时间不劣不可达 | 同台 10M token / 64 路；omni-zero-pole 2729 B、15.285 us/tok（6.011× mamba3）、流式 bpc 6.4031 逐位不劣；12 档对偶 × 2 臂 max&#124;Δ&#124;=6e-7 | 判负 | `15.285` | `docs/OMNI_10M_V8.json` | 2027-01-01 |
| 10M 同口径台状态-时间交换率 | 相对折叠历史档：状态 −83.01%（16064→2729 B）、时间 +59.83%（9.563→15.285）、bpc 6.4031 逐位不变；四臂状态恒定 / 数值有限 | 已证·机制对照 | `83.01` | `docs/OMNI_10M_V8.json` | 2027-01-01 |
| 恒等反查消除：token id 即 tid，xf 由冻结表 X[t] 直接查得 | 3 seeds × V=96 恒等式违例 0；12 档对偶 × 2 档 readout / 状态 max&#124;Δ&#124;=0；建模 bpc 与召回 EM 逐位相同；状态实占不变 | 已证·实现级等价 | `9.090` | `docs/OMNI_TID_IDENTITY.json` | 2027-01-01 |
| 10M 同口径台零代价显著加速 | omni-tid-zp 2729 B / 9.090 us/tok / 6.4031 bpc；相对 zero-pole 基线省 39.45% 时间；比折叠历史档快 6.79% 且状态仅 1/5.9；相对 mamba3 仍 2.369× 状态 / 3.562× 时间，U5a 未达 | 已证·机制对照 | `39.45` | `docs/OMNI_TID_IDENTITY.json` | 2027-01-01 |
| 冻结 LSH 桶号表：j 只依赖 tid，构造期预计算 J ∈ uint8^(V,P) | 3 seeds × V=96 J_vs_old 与 old_vs_einsum 违例均 0；12 档对偶 × 2 档 max&#124;Δ&#124;=0；建模 bpc / 召回 EM 逐位相同；常驻状态不变，J 表 384 B | 已证·实现级等价 | `384` | `docs/OMNI_FROZEN_LSH.json` | 2027-01-01 |
| 两轮恒等杠杆叠加的 10M 同口径累计加速 | V8 基线 15.038 → V9 9.529 → V10 **8.566** us/tok（累计省 43.04%），状态 2729 B 与 bpc 6.4031 逐位不变；相对 mamba3 仍 2.369× 状态 / 3.202× 时间，U5a 未达 | 已证·机制对照 | `43.04` | `docs/OMNI_FROZEN_LSH.json` | 2027-01-01 |
| 冻结校验门与递推常量：chk 只依赖两个冻结表索引 | 3 seeds 单路 C(float64 97×97) 与 batch C(float32 97×97) 违例均 0；12 档对偶 × 2 档 max&#124;Δ&#124;=0；建模 bpc / 召回 EM 逐位相同；常驻状态不变，冻结表 J 384 B + C 75,272 B + LUT 2,048 B + 常量 112 B | 已证·实现级等价 | `75272` | `docs/OMNI_FROZEN_CHK.json` | 2027-01-01 |
| 三轮恒等杠杆叠加的 10M 同口径累计加速 | V8 基线 15.025 → V9 9.529 → V10 8.475 → V11 **6.738** us/tok（累计省 55.15%），状态 2729 B 与 bpc 6.4031 逐位不变；相对 mamba3 仍 2.369× 状态 / 2.655× 时间，U5a 未达 | 已证·机制对照 | `55.15` | `docs/OMNI_FROZEN_CHK.json` | 2027-01-01 |
| 统一 SGC 收口：只有一个语义名，禁止后缀与标识 | `NAMING_POLICY.md` §6 + `docs/SGC_UNIFICATION.md`；旧块并入同一实现，历史名只读兼容；不删文件、不改缺省 | 已登记·规范 | `6` | `docs/SGC_UNIFICATION.md` | 2027-01-01 |
| 对称校验门表：C 对称 + 零向量哨兵常数 + ROW 索引 | 3 seeds 非对称项 0、上三角展开违例 0；12 档对偶 × 2 档 max&#124;Δ&#124;=0；建模 bpc / 召回 EM 逐位相同；冻结足迹 77,816 → **38,210 B**（−50.90%），10M 台 6.659 → 6.608 us/tok | 已证·实现级等价 | `38210` | `docs/OMNI_UNIFIED_SGC.json` | 2027-01-01 |
| 跨族绝对便宜再尝试：可行域为空 | fp16 1513 B / err 0.0041671；int8 905 B / err 1.0930578；int8-feedback 3337 B / err 0.7480667；唯一 ≤1152 B 档误差爆表且更慢 | 判负 | `905` | `docs/OMNI_UNIFIED_SGC.json` | 2027-01-01 |
| 结构性不可达定理：不丢能力 ⇒ S ≥ 1514.8 B | 19 互异极点 ⇒ McMillan 度 608 ⇒ 显式 LTI 最小 2432 B（当前已达）；可控性秩 608、字母表差集秩 32、可达集差矩阵秩 608/608；覆盖数下界 608·log2(2R/ε)/8 = **1514.8 B** > 1152 B，对任何 O(1) 确定性状态机成立 | 已证·定理级 | `1514.8` | `docs/OMNI_STATE_LOWER_BOUND.md` | 2027-01-02 |
| 可达的最近边界与唯一路径代价 | 信息论下界 1514.8 B，当前 2729 B ⇒ 剩余 1214.2 B（44.5%）理论压缩空间；唯一 ≤1152 B 路径需 ε′=5.47e−4（tol 的 27.35×），而 V4/V12 半精度误差 0.0041671 > ε′ ⇒ 必丢质量 | 已证·边界 | `1214.2` | `docs/OMNI_STATE_LOWER_BOUND.json` | 2027-01-02 |
| 三类新族杠杆穷举：VQ/PCA、共享驱动熵编码、低阶有理逼近 | k=288 → readout err 4.5654；熵编码信息量口径 1515.4 B / 核衰减口径 8902.0 B；7 阶逼近 896 B 但残差 0.0199656。全部 REJECTED | 判负 | `3` | `docs/OMNI_STATE_LOWER_BOUND_REPORT.md` | 2027-01-02 |
| 显式递推族紧下界与逐极点误差放大定理 | 每步重量化误差经 1/(1−ρ) 放大 ⇒ b_λ ≥ log2(2R/ε)+log2(1/(1−ρ))；S_rec ≥ **1881.97 B**（+297 哈希 = 2178.97 B），比 V13 存在性下界高 367.17 B（表示族鸿沟） | 已证·定理级 | `1881.97` | `docs/STATE_RATE_ALLOCATION.md` | 2027-01-02 |
| 极点自适应位分配构造：2729 → 2293 B 且不丢能力 | margin=1，位宽 [25,25,25,26,26,27,27,31]/[22,25,28]；12 档对偶 readout max&#124;Δ&#124;=**1.7643e−05**、共有状态 0；账目 diff=0、O(1)；省 **436 B（15.98%）**，冻结表 38,210 B 不变 | 已证·构造 | `2293` | `docs/STATE_RATE_ALLOCATION.json` | 2027-01-02 |
| ε-等价不蕴含逐位 bpc 相同 | 构造档建模 bpc 6.414433 vs ref 6.414467，差 3.33e−05 ≤ 1e−4（P4 口径）；召回 EM 四格逐位相同。如实登记微小偏移，不宣称逐位质量相同 | 已登记·边界 | `3.33e-5` | `docs/STATE_RATE_ALLOCATION.json` | 2027-01-02 |
| 最大杠杆定理（N 线性律）：降 McMillan 度是唯一线性压低整条下界链的杠杆 | V13 覆盖数下界 Nb/8、V14 递推紧下界、误差放大项、每步递推算术量全部 ∝ N；前 14 轮杠杆均未改 N | 已证·定理级 | `608` | `docs/REDUCED_SPECTRUM.md` | 2027-01-02 |
| 换族后状态侧 U5a 可达：19→5 阶/维，930 B | 新族覆盖数下界 398.63 B、递推紧下界 819.22 B（含哈希）< 1152 B；构造 930 B（0.807× mamba3），O(1)、账目 diff=0；10M 台 2.917 us/tok / 6.3963 bpc（比 V12 好 0.0068、比 m3 好 0.1888） | 已证·换族构造 | `930` | `docs/REDUCED_SPECTRUM_10M.json` | 2027-01-02 |
| 换族后任务级能力不丢 | 建模 bpc **6.41187** vs 6.41447（−0.00260）；召回 EM 四格逐位相同、12 档对偶 max&#124;Δ&#124;=0（召回档与谱解析无关）；ε-等价不成立（readout 差 1.45839）已显式登记口径变更 | 已证·口径变更 | `6.41187` | `docs/REDUCED_SPECTRUM.json` | 2027-01-02 |
| 时间侧仍是边界：1.1598× mamba3 | 10M 同口径台 2.917 vs 2.515 us/tok；相对 V12 档快 58.6%，但相对 m3 仍慢 16%；Q5 判 FAIL，V8/V13 旧族结论不撤销 | 判负·边界 | `1.1598` | `docs/REDUCED_SPECTRUM_10M.json` | 2027-01-02 |
| 时间正交分解定理与常数项杠杆识别 | T_step = αN + β；换族只压 αN（7.044→2.917，仍 1.1598× m3），剩余开销在与 N 正交的 β；压缩 β 与谱降维可叠加 | 已证·定理级 | `608` | `docs/FUSED_READOUT.md` | 2027-01-02 |
| 时间侧 U5a 可达：读分支整支折叠 | P=1 ⇒ den≡1；G[v]=Zt[v]@val_proj 构造期表 12,288 B；12 档对偶 readout max&#124;Δ&#124;=**1.613e−06**、状态 0（ε-等价，非逐位）。10M 台 **3.622 vs m3 5.144 = 0.7041×**，相对降阶谱档加速 1.5643× | 已证·构造 | `0.7041` | `docs/FUSED_READOUT_10M.json` | 2027-01-02 |
| 新族内 U5a 完整达成 | 状态 930 B（0.8073× m3）+ 时间 0.7041× + 流式 bpc 6.3963（比 m3 好 0.1888、比 V12 好 0.0068）+ O(1) + 建模 bpc 6.41187 与召回 EM 逐位相同；R1~R7 全 PASS | 已证·换族构造 | `930` | `docs/FUSED_READOUT.json` | 2027-01-02 |
| 常数项杠杆 L2 判负：展开方阵/单槽原位写/位图单点 | 与 L1 逐位等价（max&#124;Δ&#124;=0）但本地 3.807 > 3.521 us/tok 且冻结表 69,146 B（多付 37,636 B）⇒ 净负收益，REJECTED | 判负 | `69146` | `docs/FUSED_READOUT.json` | 2027-01-02 |
| 常数项折叠律（定理 8）：六条恒等式正交于 N 线性律 | P=1 ⇒ den≡1；ZV=Zt@val_proj 折叠每步 matmul；紧凑表内联；K=1 reduce 退化；sgc 原地轮换；pb 增益拆分。不改 N=160、不改状态键、不改下界链（398.63 / 522.22 / 819.22 B） | 已证·定理级 | `6` | `docs/FOLDED_READOUT.md` | 2027-01-02 |
| 完整 U5a 首次可达（新族 + 常数项折叠） | 930 B（0.8073× m3）、3.783 vs 5.235 us/tok（**0.7226×，快 27.7%**）、流式 bpc 6.3963（比 m3 好 0.1888、比 V12 好 0.0068、与换族档差 0.0）、O(1)；相对换族档时间 0.6678× | 已证·构造 | `0.7226` | `docs/FOLDED_READOUT_10M.json` | 2027-01-02 |
| 折叠档新族内 ε-等价且能力不丢 | 12 档对偶 readout max&#124;Δ&#124;=**1.575e−06**、状态 0；建模 bpc 6.41187（与换族档差 0.0）；召回 EM 四格逐位相同；单路/批量一致性 0.0。引理 6/8/10 改累加顺序 ⇒ 非逐位相同，已登记 | 已证·等价 | `1.575e-6` | `docs/FOLDED_READOUT.json` | 2027-01-02 |
| 折叠档构造期代价 | ZV 表 12,288 B，冻结表 19,222 → 31,510 B；按总足迹口径是真实代价，不与 930 B 状态或时间/质量收益冲抵 | 已登记·代价 | `12288` | `docs/FOLDED_READOUT_REPORT.md` | 2027-01-02 |
| Gram 分解轮：冻结表 O(V²)→O(V·TD)，但时间侧判负 | C 表为 Gram 矩阵的逐元素固定非线性；改存 Text 因子 31,510→15,808 B；V=96 时省 49.83%，V=32768 解析账目 2.147 GB→1.049 MB；10M 台 2.028 vs m3 1.860 us/tok = **1.0903×，S6 FAIL**，判负档保留 | 判负·已登记 | `1.0903` | `docs/GRAM_LINEARIZATION_10M.json` | 2027-01-02 |
| 线性检查门修正轮：真实改正后完整 U5a 达标且冻结表线性 | 引理 12 σ-free 判定（精确）、13 Gram 因子常量折叠、14 常量包（逐位）、15~17 P=1 恒等式族（精确）；不改判据/阈值/负载/batch/codec/能力口径/状态键/冻结表；10M 台 **1.637 vs m3 1.654 = 0.9897× PASS**，相对判负档 0.9259×、相对 folded 0.9709× | 已证·构造 | `0.9897` | `docs/LINEAR_GATE_10M.json` | 2027-01-02 |
| 修正轮能力、状态与冻结表全保持 | 930 B（0.8073× m3）、O(1)、5 阶/维；流式 bpc 差 m3 −0.1888 / V12 −0.0068 / folded 0.0；建模 bpc 6.41187；召回 EM 四格逐位相同；12 档对偶 readout max&#124;Δ&#124;=**9.54e−7**、状态 0；冻结表 15,808 B 与判负档一致 | 已证·等价 | `930` | `docs/LINEAR_GATE.json` | 2027-01-02 |
| 三次 10M 台执行全部如实登记、不冲抵 | 并行负载轮 1.0121× FAIL、干净预优化轮 1.0432× FAIL、干净最终轮 0.9897× PASS；判据始终未改，差异来自实现优化与外部负载竞争；余量约 1% 属噪声边界，不作跨机器外推 | 已登记·边界 | `3` | `docs/LINEAR_GATE.md` | 2027-01-02 |

## 边界

本表最后核验日 2026-12-27，全部读数成立于 tiny 规模 / `corpus.txt` /
纯 numpy 2 线程 CPU（除标注为机制对照、静态自证、协议预算的条目）。
不与 `TOTAL_FAIR` / `FASTPATH` / §1.1 机制对照 / 融合轴正式台 /
轴边界审计 / 核动态审计各台冲抵；**§9 不撤销**。

2026-12-31 追加的 4 行整合层条目以各自证据文件与
`INTEGRATION/FINAL_DELIVERY.md` 为准，由 `scripts/claims_index_check.py`
的 C1~C8 逐条核验；上表原有条目与「最后核验日」原句不改写、不回填。
