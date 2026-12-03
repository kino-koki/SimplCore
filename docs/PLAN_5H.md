# 5 小时迁移+恢复预算（2026-12-03 修订，算力口径已更正）

## 1. 算力口径：之前算错了，现在按真卡

| 口径 | 数值 | 来源 |
|---|---|---|
| 卡 | 海光 DCU 深算三号 **BW1000**（gfx936，80 CU，64 GB HBM2e） | `hy-smi` / `rocminfo` |
| FP16/BF16 **标称** | **480 TFLOPS** | 厂商标称（BW 卡） |
| 库级 GEMM 实测 | **≈230 TFLOPS** | SCNet《BW 卡 FP16 标称算力复现指南》实测 |
| 训练有效（MFU 45%） | **≈100 TFLOPS** | `plan/plan_5h.py` 默认值 |

旧版按 **10 TFLOPS** 算，是把「200 TOPS 级」的 INT8/整型峰值、或 CUDA 单精度口径，当成了 bf16 训练算力——
离线式悲观了 10 倍以上。按 480 标称 / 230 GEMM 反推，训练落在 **100 TFLOPS** 是保守可辩护的取值。

## 2. 磁盘：实测取代假设

真跑一次分片迁移（`ts2sc.shard_migrate --limit 1`，1.9 GiB 分片）：

- 耗时 **59 s**，读+写约 3.8 GiB → **≈66 MB/s**，取 **64 MB/s** 作常量（原假设 224 MB/s 偏乐观）。

## 3. 四段账（关键路径 **89.2 GB**：Loop9B 18.8 + SigLIP 0.4 + DaisyRose 54 + Overall 16）

> 视觉不再单列专家，Qwen3-VL-8B 的 16 GB 已从关键路径删除——视觉塔是仓里的代码，只要 SigLIP 0.4 GB 做对齐初始化。

| 段 | 分钟 | 说明 |
|---|---|---|
| 下载（60 Mbps 起步） | 29.9 | `HF_*` 入口，缺则记 missing |
| 迁移（64 MB/s，×1.85 读写放大） | 44.0 | 逐分片、可断点 |
| I/O 流水线（max×1.15） | **50.6** | 下载与迁移重叠 |
| 训练（1 权威 + 1 知识 + 1 人设 = 2.62 M token） | **22.2** | 1974 tok/s @100 TFLOPS |
| 验收 | 4.4 | 10% 训练量 |
| 缓冲 | 20 | 装环境、编译、重试 |

**合计 1.58 h**（`--tflops 100`，实测磁盘 64 MB/s，I/O 重叠）。

## 4. 不同算力/轮次的账（同一份语料 1.86 M token/轮）

| 配置 | 总时长 | 训练 | 结论 |
|---|---|---|---|
| 60 TFLOPS，1+1 | **1.85 h** | 37 min | 最坏情况也进 5 h |
| **100 TFLOPS，1+1** | **1.58 h** | 22 min | 默认 |
| 100 TFLOPS，2+2 | 1.95 h | 42 min | 建议实际用这档 |
| 100 TFLOPS，3+3 | **2.32 h** | 62 min | 5 h 内还有 2.7 h 余量 |
| 230 TFLOPS（GEMM 全速），1+1 | 1.35 h | 9.6 min | 理论上限侧 |

**结论：5 小时是上限，不是卡线。** 100 TFLOPS 下 3+3 轮 + 全部迁移 + 验收 = **2.32 h**，
剩下 2.7 h 留给「第一轮不满意就重跑一轮」和生图/视频权重的后拉（U1.6 31.8 GB + Wan2.2-A14B 28 GB，
共 59.8 GB ÷ 64 MB/s ≈ 15.9 min 迁移，不占关键路径）。

## 5. Gate（开机自检自动选档）

| 实测 tok/s | 选档 |
|---|---|
| ≥ 3950（100 TF 以上） | 3+3 |
| ≥ 1970 | 2+2 |
| ≥ 1000 | 1+1 |
| < 1000 | 只跑权威+知识 1 轮，人设 0 轮，并报「算力不达预期」 |

`scripts/cloud_5h.sh` 已按此 gate 实现，`DEADLINE_MIN=285` 是**硬闸**：超时就停训练、落 SUMMARY，不硬撑。

## 6. 复算

```bash
PYTHONPATH=. python3 plan/plan_5h.py                      # 默认 100 TFLOPS
PYTHONPATH=. python3 plan/plan_5h.py --sweep              # 全表
PYTHONPATH=. python3 plan/plan_5h.py --tflops 230 --epochs-knowledge 3 --epochs-persona 3
PYTHONPATH=. python3 plan/plan_5h.py --disk-mbps 40       # 换机器先量盘
```
