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
