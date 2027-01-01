# 训练栈：从配置到 checkpoint

这一页写的是"怎么真的训一个通用模型"，不是"怎么跑一个 smoke test"。

## 1. 一条命令

```bash
python -m simplcore.core.data --src corpus.txt --out data/processed/zh --seq-len 4096
python -m simplcore.core.train --config configs/pretrain/general-350m.yaml \
  --data-dir data/processed/zh --out-dir runs/350m
```

`--config` 必填。`train:` 段里的每个键都是命令行的**默认值**（两遍解析实现：
第一遍只认 `--config`，把配方写成 parser 默认值，第二遍正常解析），所以

- `--config ...` 就能按配方训练，不必复述 15 个超参；
- 命令行显式给出的任何一个键覆盖配方（`--lr 1e-3` 比 `train.lr` 优先）；
- `--override sgc_delta_shift=2` 改模型字段（走 `config.py` 的类型检查）。

优先级：命令行 > 配置文件 > 代码默认。配置字段与训练超参的完整清单见
`docs/CONFIGS.md`。

## 2. 训练循环里已经具备的东西

| 能力 | 入口 | 备注 |
|---|---|---|
| 梯度累积 + global batch | `--global-batch-tokens` / `--grad-accum` | 与 `train.global_batch_tokens` 对齐 |
| 混合精度 | `--dtype bf16\|fp16\|fp32\|auto` | CPU 上自动退回 fp32 |
| 优化器 | `--optimizer adamw\|adafactor` | 1B/3B 配方用 adafactor |
| 调度 | `cosine_with_warmup` | warmup + 余弦到 `lr_min` |
| 断点续训 | `--resume runs/.../ckpt.pt` | 含优化器状态与 step |
| 分块 BPTT | `--train-chunk 4096` | 训练窗口 O(chunk)（截断 BPTT） |
| 序列长度课程 | `--seq-len-curriculum` / `train.seq_len_curriculum` | 显式配置，不是代码常量 |
| 训练窗口预算闸门 | `--max-kernel-gib` | 整段 FFT 核 `L·D·4` 字节超预算即拒绝启动 |
| 评测/保存节流 | `--eval-every` / `--save-every` | 指标落 JSONL |
| compile / cuda-graph | `--compile` / `--cuda-graph` | 与 chunk/增强互斥（显式拒绝，不静默降级） |

**训练窗口闸门**值得单独说：SGC 的核对任意长度有定义、流式状态是 O(1)，但
主训练路径仍是整段并行 FFT，`(L,D)` 的核是 O(L) 的物化。所以"架构支持 4M 上下文"
与"这条路径能训 4M"是两件事，后者由 `--max-kernel-gib` 与 `--train-chunk` 决定。
静默 OOM 是最糟的失败方式，这里选择启动即拒绝并给出三条可行动作。

## 3. 参数预算（当前主干：`sgc-h`）

主干召回通路由 ``mixer="sgc-h"`` 承担。它不用 Q/K/V 三投影，因此内容通路
的参数增量是 ``d·c + c·t + c·d + 4``（``c``=code_dim、``t``=tag_dim，默认均 16），
远小于归档 ``sgc-d`` 时代的 ``3D² + DH + 3``（k/v/q 投影 + β 投影 + 三个标量）。
这也是切到 sgc-h 后三份配方参数量比旧表低 18–20% 的原因。

| 配方 | total | non-embed | 定位 |
|---|---|---|---|
| `general-350m.yaml` | 280.2M | 247.4M | 单卡 24 GB / bf16 / seq 4096 |
| `general-1b.yaml` | 825.7M | 760.1M | 单卡 80 GB 或多卡；Adafactor |
| `general-3b.yaml` | 2863.9M | 2781.9M | 多卡；`train_chunk: 4096` |

上表为 `analytic_params` 实算值，与 `docs/CONFIGS.md` §2 一致；
`analytic_params()` 与 `model.num_params()` 逐位一致（`test_mixer_math.py` 锁死）。
归档 `sgc-d` 时代的 FFN 让位推导（2.9–3.4 与 3D² 账）见
`atlas/legacy_mixers/README.md`，**不再是当前配方口径**。

## 4. 这一步没做什么（诚实边界）

- **没有真的训过** 350M/1B/3B：本机 2 vCPU / 3 GB / 无 GPU。配方是"可执行的数据"，
  不是"已完成的实验结果"。任何引用必须写"配方"而不是"读数"。
- **没有做学习率/数据混合的规模化消融**。配方里的 lr 是按参数规模外推的常规值，
  不是这台上调出来的最优。
- 分块 BPTT 与序列长度课程在这台机器上只做过 msg 级冒烟（小时级语料、几万步内），
  长跑稳定性需要真机验证。
- 训练栈的"通用能力"证据目前只有 MQAR（`docs/MQAR_PROTOCOL.md`）与仓内 smoke，
  两者都不能替代真实语料上的 loss/ppl 对比。
