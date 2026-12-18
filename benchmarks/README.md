# 标准评估基准（骨架，不产出分数）

本目录提供**评估协议骨架**而非评测分数：仓库尚无端到端真训权重，
因此不会也不应给出 MMLU / HumanEval / MT-Bench / FLORES / XTREME 数字。

约定：
1. 任何标准 benchmark 结果必须标注权重来源、训练预算、tokenizer、解码参数与 seed；
2. 公平对照走 `scripts/production_train_bench.py` 的三臂同参数/同数据/同优化器协议；
3. 只引用 `docs/PRODUCTION_READINESS.json` 中状态为 PASS 的门禁项；
4. 未训练权重（`runs/production/final.npz`，manifest 标 `NOT trained`）
   **只允许**用于服务链路验证，禁止用于任何质量宣称。

真训完成后的接入顺序：`--config` 指定权重 → 跑 held-out/标准集 →
写入 `benchmarks/results/<date>.json` → 与 `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`
的机制对照分开报，不得互相冲抵。

## 与 200M / 10h 协议的对接（`docs/ICML_PROTOCOL.md`）

真训完成后按 `scripts/run_icml_experiment.py --execute` 的串联顺序取权重，
再按 `--report` 回填闸门；本目录只收**结果 JSON**，不收权重。

`benchmarks/results/<date>.json` 的必填字段（缺一不得写入报告）：

| 字段 | 含义 |
|---|---|
| `weights` | ckpt 路径 + SHA-256 + 训练阶段（pretrain / sft） |
| `budget` | token 数、步数、卡数、时长、实测 MFU（非假设值） |
| `tokenizer` | 词表、特殊 token、seq_len |
| `decode` | temperature / top_k / 停止符 / seed |
| `arms` | 三臂同预算配对读数与 CI，全部档位如实列出 |

接入顺序：held-out → WikiText-103 ppl / LAMBADA → MMLU / HumanEval /
MT-Bench / FLORES / XTREME。标准集分数与
`docs/PRODUCTION_TRAIN_REPORT_V3.md`（tiny 真训）、
`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`（机制对照）、
`docs/TRAIN_EFFICIENCY_PLAN.md`（条件计算算力台）**各自成立、不得冲抵**；
§9 不撤销。

## 独有能力的可复算证据入口

- O(1) 常驻状态跨实例迁移：`simplcore/production/migrate.py`（导出 blob 大小
  与轮数无关、SHA-256 自校验、不用 pickle）；
- FFT 训练 / IIR 推理对偶：`docs/PRODUCTION_READINESS.json` 门禁项；
- 冻结 LSH 确定性硬路由与 6·N 硬边界：`docs/TRAIN_EFFICIENCY_PLAN.md`。

以上均为**机制/算力**证据，不是 benchmark 分数，禁止当作质量结论引用。
