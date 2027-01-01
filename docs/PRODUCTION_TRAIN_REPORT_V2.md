# 端到端梯度训练公平对照报告（2026-12-17）

> 本轮**真正执行了训练**：三臂各自跑完端到端梯度反向 + Adam 更新，
> 与之前「冻结混合器 + 闭式 ridge 读出头」的机制对照**不是同一类证据**，
> 两张表不得互相冲抵或挑一张报。

## 1. 协议与公平契约

| 项 | 值 |
|---|---|
| 协议 | 端到端梯度真训（非冻结混合器+闭式 readout） |
| 串联顺序 | `sgc → mamba → transformer`（先训完 sgc 再训另两者） |
| 语料 sha / 字符 | `5b845410a64ff553` / train 216000 + val 24000，V=62 |
| 参数量 | non-embed **32800**（三臂偏差 **0.00%**）、embed 3968、total 36768 |
| 规模 | d=64, layers=2, seq=128, batch=8, steps=200, seeds=[0, 1, 2] |
| 优化器 | Adam(lr=0.003, β1=0.9, β2=0.999, eps=1e-08) + warmup 20 + cosine，grad_clip=1.0 |
| 评估 | 同 48 个 held-out 窗（len 128）、逐窗配对 bootstrap 95% CI |
| 环境 | numpy 2.5.5，纯 mini-autograd，**无 torch / 无 GPU** |

三臂唯一差别是**序列混合机制**：`sgc` 时不变阻尼振荡基二阶 IIR + 内容门 +
固定实极点基组 + 短程局部卷积（ρ/θ 为常数 ⇒ LTI）；`mamba` 输入依赖选择性
对角 SSM（LTV）；`transformer` RoPE + causal softmax attention（唯一允许成对打分）。
同一 seed 初始化同一套张量形状、同一数据流、同一优化器与同一评估窗。

## 2. 结果

| 臂 | mean held-out bpc（3 seeds） | 训练 loss 首 → 末 |
|---|---|---|
| `sgc` | 4.1000 | 4.1183 → 2.7911 |
| `mamba` | 4.3208 | 4.1269 → 2.9976 |
| `transformer` | 4.8783 | 4.1259 → 3.2759 |

| 配对 | mean diff bpc (sgc − 对手) | 95% CI | sgc 胜窗 | 判读 |
|---|---|---|---|---|
| sgc vs mamba | -0.2208 | [-0.2454, -0.1967] | 134/144 | sgc 显著更优（CI 全负） |
| sgc vs transformer | -0.7783 | [-0.8147, -0.7412] | 144/144 | sgc 显著更优（CI 全负） |

逐 seed held-out bpc：

| seed | sgc | mamba | transformer |
|---|---|---|---|
| 0 | 4.1217 | 4.3861 | 4.8851 |
| 1 | 4.0873 | 4.3132 | 4.8779 |
| 2 | 4.0910 | 4.2632 | 4.8720 |

## 3. 产物完整性

## 4. 边界（不因真训放宽）

1. **规模是 tiny**：36768 参数、128 token 窗口、216000 字符语料、200 步 × 3 seeds。这是本环境（2 vCPU / 无 GPU / 纯 numpy 逐 token 循环）能真正跑完的规模，不是 350m/1b/3b 配方真训。
2. **主表为单一共同 lr=0.003**：lr 是已知敏感变量；lr 网格已另做（见第 4 条与 `docs/PRODUCTION_TRAIN_LRGRID_V2.md`），主表单独不得据此宣称「全面超越 mamba/transformer」。
3. 与 `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`（冻结混合器 + ridge）和`docs/MQAR_REPORT.md`（联想召回台）**各自成立、不得冲抵**；本表只回答「同参数/同数据/同优化器下端到端梯度训练能不能收敛、相对谁更优」。
4. **共同 lr 网格（v2）**（`docs/PRODUCTION_TRAIN_LRGRID_V2.md`）三档全部如实列出、**不改 lr**：对 transformer 跨档一致显著更优；对 mamba 仅 6e-3 一档判负（lr 依赖收窄但未消除），不得挑档报、不得宣称全面超越 mamba。
5. §9 诚实边界**不撤销**：仍无 FLORES/XTREME/MMLU、无 >64k 真训预算档、无 GPU/DCU 实机跑分；固定状态饱和与 1M token SNR<1 的结构性结论不变。


## v2 升级口径（2026-12-17）

本套为**升级后主表/网格**：只给 `sgc` 臂的时不变阻尼振荡基加了
**解析稳态增益归一化**（`sgc_analytic_norm`，即仓库既有的 `analytic_l2` 概念），
把注入幅度按 `|1−ρe^{iθ}|` 归一，消除 ρ→1 时 IIR 稳态幅度爆炸；
ρ/θ 仍是可训练**常数**（LTI），**不新增参数、不改共同骨架、不改 lr**、
不引入输入依赖极点 / 成对打分 / softmax。三臂 non-embed 仍 32800（偏差 0%），
mamba 与 transformer 两臂升级前后**逐位一致**，唯一改动在 sgc 臂内部。

v2 梯度闸门（finite-diff vs 解析梯度）最差相对误差 3.26e-5 < 2e-4。
v1 主表与 v1 网格按**升级前口径**读（对 mamba 属 lr 依赖、部分档判负），
与 v2 **各自成立、不得冲抵**；也不得只引用 v2 有利档位之外的表。
本套仍是 tiny 规模（36768 参数 / 200 步 × 3 seeds / 128 token 窗），
不是 350m/1b/3b 配方真训，**§9 不撤销**：诚实边界不因本套结果放宽。

