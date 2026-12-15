# SimplCore

纯谱卷积（SGC, SpectralGlobalConv）序列架构的研究实现。**没有注意力算子**：
序列混合由「阻尼振荡基的因果卷积」承担，训练走 FFT、推理走 O(1) 二阶 IIR 递推。

本仓库只保留主架构与它自己的验证工具；第三方模型的微调/迁移脚本、营销与投稿
文档、历史产物已移出（可从 git 历史取回）。

> **必读**：[`NAMING_POLICY.md`](NAMING_POLICY.md) —— 禁止「字母+数字」迭代命名，
> 每次推送只推已有的最好的那个版本，过程产物只留本地。

---

## 1. 架构一句话

每层序列混合 = 内容门控输入 ⊙ M 个阻尼振荡基的全局核（FFT 并行 / IIR 流式）
+ 短程深度因果卷积 + 逐通道瞬时项，残差输出。

- 无 Q/K/V、无 softmax、无 RoPE、无位置嵌入表；
- 流式常驻状态与序列长度无关（M=64, D=1024 时每层 ≈ 524 KiB）；
- 数值上整段前向与流式递推是同一算子（fp32 下 `L ≤ 512` 误差 < 4e-5）。

细节见 `docs/SGC_CORE.md`（公式与代码逐条对应）、`docs/NUMERICAL_STABILITY.md`、
`docs/MIXER_STREAM.md`。

## 2. 安装与自检

```bash
python -m pip install -e .
python scripts/validate_imports.py          # 8 项独立架构自检，全 PASS 才算可用
python scripts/validate_imports.py --quick  # 跳过训练与流式两项
```

自检内容：核心包导入 → 子包导入 → `configs/**/*.yaml` 全部 `validate()` →
前向/反向+梯度 → 严格因果 → 纯度三层 → FFT/IIR 双形式对偶 → 5 步训练 loss 下降。

全流程自检（`scripts/verify_pipeline.py`）是 13 项，其中 6 项需要本机备料
（`data/ts.txt` → `data/processed/ts` 语料、`runs/ts/ms/best.pt` 教师），
这两样都不入库。**缺料记 SKIP、不记 FAIL**：SKIP 说明"本机没备料"，
FAIL 才说明"代码回归"。只想验代码本体用 `--quick`（5 项，4 秒）。

云端与本地两条线的合并取舍、修掉的缺陷、以及哪些话仍然不能宣称：
`docs/MERGE_2026-12-11.md`。

## 3. 从文本到能训的目录

```bash
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo --seq-len 128
```

支持 `.txt`（空行分段，无空行则按行）、`.jsonl`、`.json` 或目录；产出
`*.bin + index.json + vocab.json`。字符词表用私用区哨兵做 EOS，避免与正文冲突。

## 4. 训练

```bash
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --data-dir data/processed/demo --seq-len 512 \
  --max-steps 200 --micro-batch 4 --eval-every 20 --out-dir runs/demo
```

模型规模**只由配置文件决定**：`configs/**/*.yaml` 是唯一真源，代码里没有规模表。
历史档位（`tuan-1b` / `tuan-2b` / `tuan-30m` …）保留为**只读别名**，一一对应
`configs/legacy/<name>.yaml`（数值从旧表机械导出，逐位相同），所以 archive 里的
`--preset tuan-2b` 与 `get_preset("tuan-1b")` 仍然可用，但改规模只能改 YAML：

| 文件 | total | non-embed | 定位 |
|---|---|---|---|
| `configs/ci/tiny.yaml` | 0.2M | 0.2M | 测试夹具（任何质量数字都不能用它） |
| `configs/pretrain/general-350m.yaml` | 342.6M | 309.9M | 单卡 24 GB / bf16 / seq 4096 |
| `configs/pretrain/general-1b.yaml` | 1013.9M | 948.4M | 单卡 80 GB 或多卡 |
| `configs/pretrain/general-3b.yaml` | 3491.7M | 3409.8M | 多卡 / 分块 BPTT |

`train:` 段里的键是命令行默认值（命令行显式给出即覆盖）。参数账：
`python -m simplcore.core.model.config configs/pretrain/general-1b.yaml`。
配方与预算推导见 `docs/CONFIGS.md`、`docs/TRAINING.md`。
**这三份配方在本机（2 vCPU / 3 GB / 无 GPU）没有真的训过**，它们是可执行的数据，
不是已完成的实验。

## 5. 多尺度分层记忆（`sgc_multi_scale`，可选）

把 M 个极点按时间尺度分成 G 段（段 0 短记忆、段 G-1 长记忆），段间用
**逐 token 的读出门**混合，写入门仍是内容门（读写分离）。默认关，关闭时与
历史路径逐位等价；开启时流式状态字节与单尺度**完全相同**（分组只切 M 维）。

```bash
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --data-dir data/processed/demo --seq-len 512 --max-steps 400 --micro-batch 8 \
  --out-dir runs/ab/ms --override sgc_multi_scale=true sgc_scale_groups=2 \
             sgc_init_mode=linear sgc_kernel_norm=analytic_l2
```

* 新训练建议同时开 `sgc_init_mode=linear`（cond≈1.04、秩满）与
  `sgc_kernel_norm=analytic_l2`（消除注入幅度随长度漂移）。
* 训练侧每层 G 条核 ⇒ G 次 FFT（G=2 时吞吐约 −15%）；**解码侧零额外成本**。
* 设计与判据：`docs/MULTISCALE_MEMORY.md`；读数：`docs/EVIDENCE_MULTISCALE.json`；
  守护测试：`simplcore/core/tests/test_sgc_multiscale.py`（23 条）。
* 实测（两组语料、四个长度、含等参数对照）：多尺度相对单尺度**净负约 1%**
  （tiny-shakespeare val −1.2%；books M=16 −1.2% / M=32 −0.9%，L=256…2048 顺序不变）。
  读门确实被用上了（α 0.91/0.09、强制均匀会让 val loss +0.27～0.36），但最优解是
  "把慢段关掉"，关掉后只剩半套基 ⇒ 收益来自基的数量而非分段。
  **所以多尺度不进推荐迁移路径**：推荐 `single`（`sgc_init_mode=linear` +
  `sgc_kernel_norm=analytic_l2` + `num_bases=32`）。该特性保留为 opt-in 实验项，
  文档与读数见 `docs/MULTISCALE_MEMORY.md` §6。
* 会说话闸门（`scripts/speech_gate.py`，两级判定）：books 语料上 0.517M 参数 /
  24.6M token 拿到 test ppl **4.02**、整词有效率 **0.991**；1.705M 参数拿到 3.93；
  1.705M→0.517M 蒸馏（3.3× 压缩）拿到 4.38、教师 top-1 一致率 84%、判定 **phraseful**。
  分级定义、7 个臂的全部读数、指标互相打架时的口径：`docs/SPEECH_EVIDENCE.md`。
* 全流程自检：`python scripts/verify_pipeline.py` → 13/13（约 75 s，见
  `docs/PIPELINE_VERIFICATION.md`）。

## 6. 内容寻址召回：X-mqar 协议

SGC 的三条通路是时不变卷积，结构上**没有成对打分**，所以"按内容取址"（给定 q
取出历史上对应 k 的 v）必须另加一条通路。`mixer="sgc-d"` 用 delta 规则矩阵状态
补上这一条：

```bash
python -m simplcore.core.eval.mqar --arms sgc-d,ref --pairs 4 \
  --steps 1200 --batch 96 --dim 64 --layers 2 --lr 2e-3 --delta-shift 1 --out /tmp/mqar.json
```

读数（CPU，dim 64 / 2 层 / batch 96 / 1200 步，非嵌入参数对齐、参考臂带 RoPE、
新数据流 512 条）：

| pairs | sgc-d | RoPE attention 参考臂 | 随机 |
|---|---|---|---|
| 4 | **1.000**（300 步内 loss 0.000） | 0.242（loss 停在 1.41 ≈ ln 4） | 0.0625 |

协议的三条闸门（`X-above-chance` / `X-param-budget` / 参考臂必须有位置编码）与
已证伪路径见 `docs/MQAR_PROTOCOL.md`。**这个读数只说明"联想召回达到了 attention
级，且在同预算下更快"，不说明语言建模质量**。

## 7. 与注意力的等预算对照

```bash
python -m simplcore.core.eval.equal_budget --config configs/ci/tiny.yaml \
  --tokens 12000 --out runs/eq.json
```

对照口径：同参数量（非嵌入权重，±5%）、同 token 预算、配对验证窗；
synthetic 报告带 `claim_eligible_real_corpus=false`，不能用于质量结论。

## 8. 目录

| 路径 | 内容 |
|---|---|
| `simplcore/core/arch/` | SGC / SGC-R / SNN / SRF 等 mixer 与纯度守卫 |
| `simplcore/core/model/` | 模型、配置加载（`configs/*.yaml`）、流式状态、导出 |
| `simplcore/core/training/` | 训练循环、数据管线、优化器、课程 |
| `simplcore/core/eval/` | 等预算对照、长上下文、吞吐、数学证明脚本 |
| `simplcore/core/deploy/`、`backend/` | 显存/吞吐账本、后端契约与一致性检查 |
| `simplcore/mm/`、`unity/`、`identity/` | 原生多模态、SGC 专家黏合、身份 SFT（均基于 SGC） |
| `simplcore/ops/`、`lab/`、`safety/` | 运维、实验场、安全护栏（与产品线物理隔离） |
| `docs/` | 机制说明与可证伪边界 |
| `scripts/` | 自检、语料打包、架构探针 |

## 9. 诚实边界

- **只验证了机制正确性，没有验证规模化的质量**。仓库里的训练证据最大到
  几万 token 级 smoke；「能降 loss」不等于「能训出可用模型」。
- 与注意力的对照目前只在 synthetic 上跑过：smoke（dim=32）ppl 比 0.937、32/32 窗；
  small（dim=256，8 层）ppl 比 0.617，但参数偏差 5.69% 且语料是合成的 → 不可引用。
- **解码吞吐有交叉点**（CPU，dim 256 / 8 层，历史读数见 `docs/`）：L=512 时 SGC 0.56×，
  L=2048 时 1.19×；SGC 每 token 时间随 L 恒定，Transformer 随 KV 增长。
  这是这套架构真正的价值主张：长上下文解码，而不是短序列训练。
- O(1) 流式是真的（状态字节数与 L 无关），但整段训练前向仍会随 L 物化激活；
  需要梯度窗口就用 `--train-chunk`（块间 detach）。
- 单层状态对 1M token 的精确检索 SNR < 1（见 `docs/RETRIEVAL_BOUND.md`）：
  容量够、读出结构是瓶颈，这是结构性的，不靠调参解决。
- 任何"追平/超过 attention"的说法都必须过 `simplcore.core.eval.equal_budget`
  的配对区间与吞吐闸门；synthetic 数据上的数字只能当集成测试。
- **召回可以局部证、全局不可证**。在低秩聚合任务上，delta 记忆的矩阵状态
  （`d×d`、与 L 无关）结构上优于"读不出成对打分"的时不变卷积；在需要按任意
  负载精确索引的任务上，任何固定状态（`d×d` 或 S 个槽）都必然在负载超过
  `O(d)` 后饱和——这两条是定理级的。但"通用模型能力超过 transformer 及其变体"
  不是可以证明的命题：它取决于数据、规模、优化器与预算，只能靠**预注册实验**
  证伪/证实，不能靠论证。

## 10. 许可

见 `LICENSE`。

---

## 附：完整架构手册与本地源码（2026-12-07 合并）

`atlas/` 收录五版架构 PDF、生成源码、ICML 重构稿、本地全部源码与结论，
以及《完整 SimplCore 架构口径说明》，说明 12-06 仓库收敛后架构本体仍然完整。
全部为 append-only 增量，SHA-256 清单见 `atlas/MANIFEST.sha256`。

---

## 附：误删资产恢复（2026-12-07）

`docs/RESTORE_REPORT.md` 说明 12-06 收敛中被一并扫掉、但仍有引用或承载
证据链的 313 个文件如何按原路径归位；主架构与纯度守卫未改。

---

## 附：设备后端可移植性（2026-12-07）

架构层不再绑定任何具体加速卡。同一份 16-op 算子契约由 **CPU 参考 / CUDA /
HIP（海光 DTK，含 BW1000 DCU）** 三类实现共享；设备源码
`simplcore/csrc/*_device.cu` 由 nvcc 或 hipcc 编译，归约按运行时 `warpSize`
自适应（32 宽 warp 与 64 宽 wavefront 均正确）。后端由
`simplcore.core.backend.device_portability.probe_backend()` 在部署期探测，
构建入口 `BACKEND=cpu|cuda|hip bash scripts/build_backend.sh`。

说明与验收清单见 `docs/BACKEND_PORTABILITY.md`；单卡专项脚本已删除。
