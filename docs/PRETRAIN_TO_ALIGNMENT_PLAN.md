# 1B / 15h 预训练 → 对齐：预注册可执行计划（2026-12-18）

> **本轮没有执行训练。** 本地 2 vCPU / 无 GPU / 无 torch，交付的是
> 「让真机上 15h 训练可执行」的预算复算器、两阶段命令与验收盘。
> 预算实数见 `docs/TRAIN_BUDGET_PLAN.md`（`scripts/plan_train_budget.py` 生成）。

## 1. 目标与一句话结论

目标：真正的 1B 模型，15h 内**不欠训**跑完，且不再「答非所问」。

**算力上单片 BW1000 / 15h 做不到不欠训**：825.7M 参数、20× Chinchilla
需 16.51B token，单片 15h 只能喂 **2.254B**（13.7%，欠训 **7.32×**）。
达成路径只有两条（同硬件、MFU=0.4 假设）：

| 路径 | 数值 | 判定 |
|---|---|---|
| 8 卡 × 15h | 18.04B token（109%） | ✅ 达标 |
| 单片 × 110h | 16.53B token（100%） | ✅ 但超出 15h |

**所以「1B / 15h」在 8 卡并行下可能且真实可行；单片下不成立。**
MFU 是假设值，真机必须先用 `--dry-run` 实测吞吐回填复算器的 `--mfu`，
再按实测卡数/时长定 steps——这一步不能省。

## 2. 为什么「答非所问」不靠改架构修

上一轮的推测（sgc 不如 attention 导致答非所问）与证据方向相反：
联想召回 X-mqar 0.980 vs RoPE attention 0.246，v3 tiny 真训三档共同 lr
跨档全赢 mamba 与 transformer。答非所问的真实原因是**服务层挂的权重是
`NOT trained` 的确定性初始化、tiny 真训是字符级 next-char 预测、
全仓没有「问→答」这个映射的训练阶段**。

仓库里**已经有**对齐链路，不需要新写：
`ChatTemplate` / `SpecialTokenCodec` / `SFTDataset` / `collate_sft`、
`simplcore/core/training/sft.py::train_sft`（A/B 唯一实现、梯度累积按
token 加权）、`dialogue_eval.py` 的 `BASIC_DIALOGUE_SUITE` /
`CHAT_DIALOGUE_SUITE` / `MEMORY_DIALOGUE_SUITE`（规则可判），
以及 `scripts/train_30m_dialogue.py` 的 `--smoke` 链路自证。
缺的不是代码，是「把 1B 权重接进 SFT + 真实指令数据 + 真机算力」。

`dialogue_data.py` 生成的结构化语料只是**管线验证**用，明确写了
「不是能力评测集、不能用来对外宣称模型水平」；真实指令数据是阶段 B
的必备输入，不能用合成模板冒充。

## 3. 阶段 A：预训练（真机命令骨架）

先验栈（不耗数据，必须有）：

```bash
python -m simplcore.core.train --config configs/pretrain/general-1b.yaml \
  --dry-run --time-budget-min 5 --out-dir runs/oneb_stackcheck
```

正式 15h / 8 卡（软停写 ckpt、可续训）：

```bash
python -m simplcore.core.train --config configs/pretrain/general-1b.yaml \
  --data-dir data/processed/zh --seq-len 4096 \
  --global-batch-tokens 1048576 --micro-batch 2 \
  --lr 3e-4 --warmup 1000 --max-steps 30000 \
  --time-budget-min 900 --save-every 2000 --eval-every 500 \
  --resume runs/oneb/last.pt --out-dir runs/oneb
```

口径说明（不许含混）：三份 `general-*.yaml` 仍写 `mixer: sgc-h`，那是云端
已跑过的**历史配方**；唯一主名已收口为 `sgc` + `sgc_h_long_enabled`
（README §1.1）。真机若要训收口后的主架构，用
`--override mixer=sgc sgc_h_long_enabled=true` 显式切换，并在报告里登记
「本次真训用的是哪个口径」，**不得把历史配方读数冒充新主架构真训**。
`--time-budget-min` 是软停（到点写 checkpoint），配合 `--resume` 才能把
15h 切成可恢复的段；`--dry-run` 只验栈，不算训练证据。

## 4. 阶段 B：SFT 对齐（修「答非所问」的那一阶段）

```bash
# 链路自证（CPU、合成语料、缩小模型）：只证明「链路通、格式学得会」
python scripts/train_30m_dialogue.py --smoke

# 真实阶段 B：用 train_sft 接 1B ckpt + 真实指令 jsonl + 对话评测套件
#   （SFTConfig / train_sft 在 simplcore/core/training/sft.py；
#    数据集与模板在 simplcore/core/dialogue/chat.py
#    （simplcore.core.chat 为兼容别名，见 _compat_aliases.py）；
#    评测在 simplcore/core/dialogue/dialogue_eval.py）
```

阶段 B 的硬约束：
- A/B 若做 `sgc` vs `attn` 同预算对照，**两侧必须调同一个 `train_sft`**
  （sft.py 的 A/B 唯一实现约定），同数据、同 seed、同 token 预算；
- 梯度累积按 token 加权，不做静默等权（对话样本长短差 10 倍是常态）；
- 评测用规则可判套件，不用评审模型；`--smoke` 结果不得写进能力结论。

## 5. 预注册验收闸门（跑完才判，不预先写「通过」）

| # | 闸门 | 判据 |
|---|---|---|
| 1 | 参数账 | `analytic_params()` 与 `model.num_params()` 逐位一致；与配方登记 825.7M/760.1M 核对 |
| 2 | 真收敛 | train/val loss 曲线真降、无炸训；写 ckpt 可 `--resume` 续训 |
| 3 | token 预算 | 实测吞吐回填 `--mfu` 后，复算器给出 coverage ≥ 100%（20× 口径）才算不欠训 |
| 4 | 指令遵循 | 对话评测套件逐题通过率、停止符/不抢话/长度约束；与阶段 A 前后对照 |
| 5 | 公平对照 | 同预算 `sgc` vs `attn` 用同一 `train_sft`，不得挑档、不得冲抵别的台 |
| 6 | 诚实边界 | §9 不撤销；tiny 真训、机制对照台、等预算对照各自成立、不得互相冲抵 |

任一闸门未过就如实登记 FAIL/未执行，**不挑档报、不把「链路通」写成「会对话」**。

## 6. 边界与责任

- 预算里的 480 TFLOPS（BW1000 fp16）与 MFU=0.4 是**假设**，不是实测；
  多卡效率、通信开销、hipFFT 适配、激活重计算都会改变卡数结论。
- 上一轮「20h 单片 0.5B 绰绰有余」已按同一口径纠正：280M/20h 达标
  （164%），0.5B/20h 欠训约 1.99×，1B/15h 欠训 7.32×（详见预算报告 §4）。
- 本仓**没有** 350m/1b/3b 真训读数，FLORES/XTREME/MMLU 空白，
  GPU/DCU 实机跑分空白；本计划不产出上述任何一项，只把它们变成
  真机上可执行的命令与判据。
- 命名遵循 `NAMING_POLICY.md`：不新增迭代编号产物，改进原地改这一份。
