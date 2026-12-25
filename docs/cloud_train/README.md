# 云端最新主干版本真训记录（2026-12-26）

拉取 `origin/main` HEAD `6f30157` 后，在本环境补齐 CPU torch 2.9.1，
按仓库自己的命令真跑：

- `CLOUD_TRAIN_PREREG.md` —— 跑前写死的版本/口径/判据/不做清单
- `CLOUD_TRAIN_REPORT.md` —— 完整报告
- `cloud_train_results.json` —— 7 次真训读数 + 3-seed 配对 bootstrap CI
- `cloud_train_collect.py` —— 汇总与 CI 复现脚本

**口径**：`configs/ci/tiny.yaml` 测试夹具，README §4 明令任何质量数字都不能
用它声称；无 GPU、char 词表 64、102,400 token 预算、200 步。
本目录只登记证据，**不回写 README / CLAIM_STATUS / NAMING_POLICY / 任何配置**。

核心读数：8 项架构自检全 PASS；`sgc_h_long_enabled=true` 开关在主干确实生效
（参数 505,794→510,406，ckpt 出现 10 个 `mixer.mem.*` 键）；
3-seed 配对 `main−base` val_loss +0.5418、CI [0.5339, 0.5464]，
训练侧慢 12.29×。**tiny 夹具口径，不构成质量结论。**
