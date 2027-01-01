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
| `sgc` | 4.3571 | 5.8522 → 2.9790 |
| `mamba` | 4.3208 | 4.1269 → 2.9976 |
| `transformer` | 4.8783 | 4.1259 → 3.2759 |

| 配对 | mean diff bpc (sgc − 对手) | 95% CI | sgc 胜窗 | 判读 |
|---|---|---|---|---|
| sgc vs mamba | +0.0363 | [+0.0143, +0.0571] | 52/144 | sgc 显著更差（CI 全正） |
| sgc vs transformer | -0.5212 | [-0.5584, -0.4838] | 144/144 | sgc 显著更优（CI 全负） |

逐 seed held-out bpc：

| seed | sgc | mamba | transformer |
|---|---|---|---|
| 0 | 4.3809 | 4.3861 | 4.8851 |
| 1 | 4.3699 | 4.3132 | 4.8779 |
| 2 | 4.3206 | 4.2632 | 4.8720 |

## 3. 产物完整性

| 权重文件 | SHA-256（前 16） |
|---|---|
| `runs/production_train/mamba_final.npz` | `68e66d9ed18f1d7f` |
| `runs/production_train/sgc_final.npz` | `cb4536ea1fc3b5e2` |
| `runs/production_train/transformer_final.npz` | `8349697900d09d4d` |

训练曲线 JSONL：`runs/production_train/train_log.jsonl`；中间 ckpt 同目录（`runs/` 不入库）。

## 4. 边界（不因真训放宽）

1. **规模是 tiny**：36768 参数、128 token 窗口、216000 字符语料、200 步 × 3 seeds。这是本环境（2 vCPU / 无 GPU / 纯 numpy 逐 token 循环）能真正跑完的规模，不是 350m/1b/3b 配方真训。
2. **主表为单一共同 lr=0.003**：lr 是已知敏感变量；lr 网格已另做（见第 4 条与 `docs/PRODUCTION_TRAIN_LRGRID.md`），主表单独不得据此宣称「全面超越 mamba/transformer」。
3. 与 `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`（冻结混合器 + ridge）和`docs/MQAR_REPORT.md`（联想召回台）**各自成立、不得冲抵**；本表只回答「同参数/同数据/同优化器下端到端梯度训练能不能收敛、相对谁更优」。
4. **共同 lr 网格**（`docs/PRODUCTION_TRAIN_LRGRID.md`）三档全部如实列出：对 transformer 跨档一致显著更优；对 mamba 结论随共同 lr 翻转（lr 依赖），不得挑档报、不得宣称全面超越 mamba。
5. §9 诚实边界**不撤销**：仍无 FLORES/XTREME/MMLU、无 >64k 真训预算档、无 GPU/DCU 实机跑分；固定状态饱和与 1M token SNR<1 的结构性结论不变。

