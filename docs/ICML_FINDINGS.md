# 200M / 10h 实验结论（回填后才成立）

**状态：NOT_EXECUTED。** `docs/ICML_EXECUTION.json` 不存在；本环境无 GPU/torch，未执行任何训练，不产出任何质量数字。

真机执行：`python scripts/run_icml_experiment.py --execute`，完成后再跑 `--report` 生成本文件。
- G1: NOT_EXECUTED —— 参数账与 model.num_params() 逐位一致；与 200M 配方登记值核对
- G2: NOT_EXECUTED —— 三臂 train/val loss 真降、无炸训；写 ckpt 可 --resume 续训
- G3: NOT_EXECUTED —— 实测吞吐回填 --mfu 后，复算器 coverage ≥ 100%（20× 口径）
- G4: NOT_EXECUTED —— 等预算配对 CI 与 Parity Gate 全 Arms 如实列出，不挑档/不冲抵
- G5: NOT_EXECUTED —— 标准 benchmark 结果标注权重来源、训练预算、tokenizer、解码参数、seed
- G6: NOT_EXECUTED —— §9 不撤销；tiny 真训、机制对照、条件计算算力台各自成立

§9 不撤销；机制对照台、tiny 真训台、条件计算算力台各自成立、不得互相冲抵。
