# 200M / 10h 单卡预注册实验协议（可一键执行）

> 由 `scripts/run_icml_experiment.py --plan` 生成。**本轮没有执行训练**：本地 2 vCPU / 无 GPU / 无 torch。480 TFLOPS 与 MFU=0.4 是**假设值**，真机须先 `--dry-run` 实测吞吐回填 `--mfu`，再定最终步数。

## 1. 预算实数（同源公式复算）

| 项 | 值 |
|---|---|
| 配方 | `configs/pretrain/general-200m.yaml`（mixer `sgc`，唯一主名 sgc） |
| 总参数 / 非嵌入 | 199.53M / 160.62M |
| 形状 | d=1216, 层=9, M=77, V=32000, seq=4096 |
| 每 token 训练 FLOPs | 9.7394e+08 |
| 10h 单卡可喂 token | **7.097B** |
| 20× 需求 | **3.991B** |
| 覆盖率 / 判定 | 177.8% / **不欠训 ✅** |
| 预算步数 | 6768（global_batch_tokens=1048576） |

## 2. 严格串联的三阶段命令

顺序 **sgc → transformer → mamba2**，任一非 0 立即停止并登记。同语料、同 token 预算、同 seeds、同 warmup/weight_decay/lr_floor、`--param-align` 对齐非嵌入参数预算。

### 阶段 A · sgc —— 主预训练（ckpt / 收敛证据）

```bash
python -m simplcore.core.train --config configs/pretrain/general-200m.yaml --data-dir data/processed/zh --seq-len 4096 --global-batch-tokens 1048576 --micro-batch 2 --lr 0.0004 --warmup 500 --max-steps 6768 --time-budget-min 600 --save-every 500 --eval-every 250 --out-dir runs/icml/sgc
```

### 阶段 B · transformer —— 等预算配对对照（内部同时跑 sc 臂）

```bash
python -m simplcore.core.eval.equal_budget --preset small --baseline transformer --mode equal_token --tokens 7096916445 --corpus data/processed/zh --param-align --seeds 1234 1235 1236 --out runs/icml/transformer.json
```

### 阶段 C · mamba2 —— 等预算配对对照（内部同时跑 sc 臂）

```bash
python -m simplcore.core.eval.equal_budget --preset small --baseline mamba2 --mode equal_token --tokens 7096916445 --corpus data/processed/zh --param-align --seeds 1234 1235 1236 --out runs/icml/mamba2.json
```

`equal_budget` 每次调用内部同时跑 sc 臂与一个 baseline 臂（配对对照）；主 sgc 预训练产出 ckpt 与收敛证据。**两种证据口径不同，不得冲抵**：三臂配对结论取 harness 报告，收敛/ckpt 结论取训练日志。

## 3. 预注册验收闸门（跑完才判）

| # | 判据 | 状态 |
|---|---|---|
| G1 | 参数账与 model.num_params() 逐位一致；与 200M 配方登记值核对 | NOT_EXECUTED |
| G2 | 三臂 train/val loss 真降、无炸训；写 ckpt 可 --resume 续训 | NOT_EXECUTED |
| G3 | 实测吞吐回填 --mfu 后，复算器 coverage ≥ 100%（20× 口径） | NOT_EXECUTED |
| G4 | 等预算配对 CI 与 Parity Gate 全 Arms 如实列出，不挑档/不冲抵 | NOT_EXECUTED |
| G5 | 标准 benchmark 结果标注权重来源、训练预算、tokenizer、解码参数、seed | NOT_EXECUTED |
| G6 | §9 不撤销；tiny 真训、机制对照、条件计算算力台各自成立 | NOT_EXECUTED |

## 4. 标准 benchmark 接入顺序

真训完成后：`--config` 指定权重 → held-out/标准集 → `benchmarks/results/<date>.json`（必标权重来源、训练预算、tokenizer、解码参数、seed）→ 与机制对照/条件计算算力台分开报。清单：WikiText-103 ppl、LAMBADA、MMLU、HumanEval、MT-Bench、FLORES、XTREME。

## 5. 独特能力线（算力侧可证，能力侧不夸大）

- O(1) 常驻状态（与 L 无关）；会话状态可跨实例无损迁移（simplcore/production/migrate.py）
- 训练走 FFT（O(L log L)）、推理走二阶 IIR（O(1)/token）
- 冻结 LSH 确定性硬路由（sgc_hash_route=E），无 softmax / 无成对打分
- 解析稳态增益归一与 6·N 硬边界可复算（docs/TRAIN_EFFICIENCY_PLAN.md）

## 6. 边界

- **本轮不训练**；`--execute` 只在具备 torch/GPU/DCU 的真机有效，本地 `--check` 只做静态自证。
- MFU=0.4 / 480 TFLOPS 是假设；多卡效率、hipFFT 适配、激活重计算都会改变覆盖结论，真机必须回填实测吞吐。
- 350m/1b/3b 真训读数、标准 benchmark、GPU 实跑分仍空白；§9 不撤销；tiny 真训、机制对照、条件计算算力台各自成立、不得互相冲抵。
- **JEPA 理念轴不进主表**：`docs/JEPA_IDEA_INTEGRATION.md` §5 的「潜空间预测未来表征作为自监督预训练目标」是可选后续轴，目前只有机制性质自证（台 A–D / 四条可证命题），**要真训才算数**；不写进任何主表结论、不替代质量证据、不与本表冲抵。
- 工程断言（门禁）完成度 ≠ 整体生产可用度 100%。
