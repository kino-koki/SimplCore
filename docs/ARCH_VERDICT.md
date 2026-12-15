# 这套架构训练到底有没有意义：当前证据与结论（2026-12-06）

> 口径：只写**跑过并留下数字**的东西。所有数字都能用本文给出的命令复跑。
> 没有任何一处把"机制正确"当成"质量可用"。

## 1. 机制层：成立（可执行断言，不是论证）

`python scripts/validate_imports.py` → 8/8 PASS：

| 检查 | 结果 |
|---|---|
| 核心包 / 子包导入 | PASS |
| 全部预设 `validate()` | PASS |
| 前向 + 反向 + 梯度可达 | PASS |
| 严格因果（扰动未来不改过去） | PASS |
| 纯度三层（配置/实例/源码） | PASS |
| FFT 并行 ↔ IIR 流式对偶 | PASS（fp32 max\|Δ\| < 1e-4 @L=64） |
| 5 步训练 loss | 6.9779 → 3.9285 |

流式常驻状态与 L 无关（M=64, D=1024 时每层 ≈ 524 KiB，24 层 ≈ 12.9 MiB），
这条是结构事实，不是调参结果。

## 2. 训练层：小规模真的能训

`corpus.txt`（240,000 字符英文戏剧文本，62 个唯一字符，中文字符 0；
字符词表经 EOS 哨兵补齐为 64）→ `--preset debug`（497,602 参数，
seq_len 128，batch 4），CPU 上 200 步：

| step | train loss | val_ppl |
|---:|---:|---:|
| 10 | 4.20 | — |
| 50 | — | 33.36 |
| 100 | 3.05 | 21.10 |
| 150 | — | 16.47 |
| 200 | 2.87 | **14.32** |

结论：**优化路径、数据管线、打包/词表、评测窗口都是通的**，loss 单调下降，
不是"只能过 smoke 的假训练"。但这只证明"能学"，不证明"学得好"——
497K 参数、64 词表（含哨兵）、200 步 × 4 × 128 ≈ 10 万训练 token 的规模，
离语言建模还有几个数量级。

复跑：

```bash
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
python -m simplcore.core.train --preset debug --data-dir data/processed/demo \
  --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 50 --out-dir runs/demo
```

## 3. 与注意力的对照：两个数字，都不是结论

### 3.1 smoke（dim=32，2 层，12k token，synthetic）

- ppl：SGC 54.06 vs Transformer 57.69 → 比 0.937；32/32 窗 SGC 更优；
- 配对差 −0.065，CI 上界 < 0；
- 训练吞吐另测（见 §4.2 的解码对照）；smoke 本身不报吞吐，别拿它替代。

### 3.2 small（dim=256，8 层，118,552 token，synthetic）

- ppl：SGC 2396.7 vs Transformer 3885.7 → 比 **0.617**；32/32 窗；CI [−0.493, −0.473]；
- 但：参数偏差 **5.69%**（非嵌入 7.94M vs 8.40M）→ `X-param-budget` **FAIL**；
- FLOPs 比 1.29×（Transformer 更贵）；
- 合成语料 → `claim_eligible_real_corpus = false`，
  `unqualified_claim_permitted = false`。

**所以 0.617 不能引用。** 它同时踩了两条红线：参数没对齐、语料是合成的。
0.937 那个数字同理（虽然参数对齐了，但 dim=32 + 12k token 只够当集成测试）。

## 4. 三个结构性风险（不是调参能解决的）

1. **读出结构限制精确检索**。单层状态（2·M·D = 524K floats）对 L=1M 的
   SNR < 1，全 15 层状态 SNR ≈ 2.8。容量够（比特数约 6× 需求），
   瓶颈是"固定维线性读出没法按 key 定位槽位"。这条决定了 1M 上下文里
   做 needle 检索的天花板，见 `docs/RETRIEVAL_BOUND.md`。
2. **FFT 常数开销 / 交叉点在短上下文之前**。CPU、`--preset small`（8 层）、
   解码 32 步：

   | 前缀 L | SGC ms/token | Transformer ms/token | 比 | TS KV |
   |---:|---:|---:|---:|---:|
   | 512 | 2.33 | 1.31 | 0.56× | 1 MiB |
   | 2048 | 1.97 | 2.34 | **1.19×** | 4 MiB |

   SGC 的每 token 时间随 L 基本不动（状态恒定），Transformer 随 KV 线性涨。
   交叉点在 512–2048 之间——**这套架构的价值在长上下文解码，不在短序列训练**。
   GPU 上常数项比例会变，必须重测，CPU 数字不能外推。
3. **logfreq 字典的条件数**。`--preset small`（M=32）建模型时就会告警：
   rank 25/32、cond ≈ 1.2e16（`throughput` 的 M=16 档则报 15/16、cond 4.8e10）。也就是说这次对照里 SGC 用的是一套数值上
   近乎共线的基，`coef` 在近零奇异方向上没有约束。**要么换 `hybrid` 网格，
   要么在文档里把这条当成已知缺陷**——现在的默认是前者没做、后者也没写清。

## 5. 结论

**机制层：值得。** 纯 SGC 是一个自洽、可训练、有真 O(1) 流式的算子，
代码层面已经干净到"导入→打包→训练→评测→自检"全部可跑，且没有一处靠
注意力回退。

**质量层：现在还不能说有意义的结论，但值得花一次决定性的实验去问。**
判据只有一条：**在冻结的真实语料上，等参数（±5%）、等 token（≥1B）、
多 seed，ppl 不劣于 Transformer 且吞吐过闸门。** 在这之前：

- 不要再加机制（SGC-R / SNN / binding / 路由）。机制越多，出问题时越无法归因；
- 不要用 toy 档位的 ppl 比值对外说话（包括 0.617 这个好看的数）；
- 不要承诺"追平 attention"——现在的证据只到"小 dim 上不输，但更慢"。

## 6. 下一步（按性价比排序）

1. **GPU 吞吐 + 显存基线**（1 天）：L ∈ {2k, 8k, 32k}，dim ∈ {512, 1024}，
   记录 tokens/s 与峰值显存，和同参数 Transformer 对照。这一步决定"有没有
   工程价值"，比任何质量实验都便宜。
2. **真实语料等预算对照**（1–2 周，单卡可跑 30M–100M 参数、1B token）：
   这是唯一能回答"训练有没有意义"的实验；用 `equal_budget --corpus` 的
   冻结语料口径，多 seed，报配对 CI。
3. **needle 检索 @128k/1M**：验证第 4.1 条 SNR 预测。如果实测显著高于预测，
   说明模型学到了非线性寻址，那才是真正的新东西。
