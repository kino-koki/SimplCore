# SimplCore

> **口径与证据索引（先读这个）**：宣称 / 口径 / 状态 / 证据文件的一张表见
> [`docs/CLAIMS.md`](docs/CLAIMS.md)；**§9 诚实边界**与首屏的机制对照数字
> 不能互相冲抵。三件最该先知道的事：
> ① 同算力仲裁对 Mamba 仍 `DENIED`：+0.6565 → +0.4003 → +0.1152 →
>    **+0.0931**（最优全臂同构标定正式 3 seeds 台，见 `docs/BEST_CALIB_AUDIT.md`；
>    累计收窄 85.8%）；但已 **108/108 全赢反超 Transformer（−0.5260 bpc）**，
>    每步成本从 2.13× 压到 ≈1.08×（M=1 已快于 Mamba，墙 1 基本攻破）。
>    8 条轴已穷尽，剩余差距有 LTV 表达力正面机制证据
>    （`docs/LTV_EXPRESSIVITY.json`），非旋钮可动。
> ② 200M/10h 真机实验与 GPU 内核收益是 `NOT_EXECUTED`，只有 `--check` 静态自证；
> ③ 首句「训练走 FFT」是架构能力描述，numpy 参考实现正式台默认 Toeplitz 解析核，
> CPU 下 FFT 更慢未采用、GPU 收益待真机，见 `docs/FASTPATH_WIRING.md`。
> ④ 标准 CI 资产与 pytest 入口本机已就绪（8/8 静态自证），新增自证脚本
> 已接入 core 只读复跑（65/3/4，见 `docs/CI_COVERAGE_AUDIT.md`）；
> 远端启用需带 `workflow` scope 的 token，六组对照实验实证
> Git Data API 也不能绕过，见 `docs/CI_WORKFLOW_SCOPE_AUDIT.md`。
> ⑤ 干净 checkout 复现全套 224/224，抓出并修复一处真实 CI 断裂（W2 在干净环境 FAIL），见 `docs/FRESH_CHECKOUT_AUDIT.md`。
> ⑥~⑯ 十一轮判负轴条目已归档至 [`docs/AXIS_ARCHIVE_INDEX.md`](docs/AXIS_ARCHIVE_INDEX.md)（原文全留、不冲抵、不撤销）；主判据 `DENIED` 与 §9 边界不变。
> **正面能力补丁：融合 IIR 流式解码器** —— 状态 36→20（−44%）、10240 B 对 L 常数、并行↔流式逐位对偶 1.6e-14、L=65536 长流式吞吐稳定（0.018 ms/token）与数值不发散、跨实例状态迁移 2048 token 逐位一致、KV cache 对照 128→65536 达 13107×；7 门自证 `PASS`，见 `docs/BURST_STREAM_AUDIT.md`。
> **统一 SGC 流式核（正面能力续作）**：从训练侧真实派生函数导出 ρ/θ/gain/pole/w（修正 (1−ρ) 归一与 w/w.sum() 不一致）；LTI 融合 IIR（20 状态）与并行核逐位对偶 3.6e-15；**LTV 输入依赖极点流式首次实现** `h_t=a_t·h_{t−1}+u_t`，8 状态 4096 B、无 scan 无下溢、显式 cumsum 对偶 1.5e-14；L=65536 双模式爆流吞吐波动 1.008×、状态常数、双模式跨实例迁移逐位一致。7 门 `PASS`，见 `docs/STREAM_CORE_AUDIT.md`。
> **并发流式服务回路（正面能力续作）**：B 路会话共享一次 `(M,B,D)` 向量化状态推进，无逐会话循环；单路 logits 与全量并行核重算逐位对偶 3.1e-15，8 路并发无交叉污染。**B=1→64 每会话每 token 成本 0.024404→0.002619 ms（9.3× 摊薄）**，LTV 11.0×；64 路 × 4096 token 长爆流状态恒定、吞吐稳定；任意会话热迁移 512 token 逐位一致（负载均衡/故障转移可用）。7 门 `PASS`，见 `docs/CONCURRENT_SERVING_AUDIT.md`。
> 本索引块只做导航，不改动下方任何口径、读数与门禁关键词。

纯谱卷积（SGC, SpectralGlobalConv）序列架构的研究实现。**没有注意力算子**：
序列混合由「阻尼振荡基的因果卷积」承担，训练走 FFT、推理走 O(1) 二阶 IIR 递推。
**主架构就叫 `sgc`**：长上下文哈希定容表已作为旋钮**融入这一个名字**下的
同一份实现（`mixer="sgc"` + `sgc_h_long_enabled=true`，见 §1.1），不再分后缀名；
不是 attention 变体，也不是 Mamba 变体。

本仓库只保留主架构与它自己的验证工具；第三方模型的微调/迁移脚本、营销与投稿
文档、历史产物已移出（可从 git 历史取回）。

> **必读**：[`NAMING_POLICY.md`](NAMING_POLICY.md) —— 禁止「字母+数字」迭代命名，
> 每次推送只推已有的最好的那个版本，过程产物只留本地。
>
> **口径**：追平到哪一步、还差什么、为什么主干仍是 SGC，见
> 「追平、差距，以及为什么仍是 SGC」一节。

---

## 1. 架构一句话

每层序列混合 = 内容门控输入 ⊙ M 个阻尼振荡基的全局核（FFT 并行 / IIR 流式）
+ 短程深度因果卷积 + 逐通道瞬时项，残差输出。

- 无 Q/K/V、无内容寻址 softmax、无兼容性打分矩阵、无 RoPE、无位置嵌入表
  （输出采样层的 softmax 与架构无关，见 §9）；
- 流式常驻状态与序列长度无关（M=64, D=1024 时每层 ≈ 524 KiB）；
``sgc-h`` 另有 (S+1)(code_dim+tag_dim)·4 B 的哈希定容表旁路（S=128、c=t=16 时
每层 16,512 B），同样与 L 无关，不是随 L 增长的 KV cache；
- 数值上整段前向与流式递推是同一算子（fp32 下 `L ≤ 512` 误差 < 4e-5）。

细节见 `docs/SGC_CORE.md`（公式与代码逐条对应）、`docs/NUMERICAL_STABILITY.md`、
`docs/MIXER_STREAM.md`。

## 1.1 唯一主名 `sgc`：长上下文本干融入（2026-12-16）

三分支（`main` / `maint/sgc-h-capdepth` / `maint/sgc-h-only`）已归一为单一主干。
**名字收口**：`mixer` 只保留 `sgc` 一个主名，哈希定容表长上下文机制不再单独
占一个后缀名，而是作为 `sgc_h_long_enabled` 开关**原地融入 `_build_sgc`**；
开启时复用 `simplcore/core/arch/sgc_h_long.py` 的同一份 `LongContextHashSGC`
实现，关闭时逐位回到原 `SpectralGlobalConv` / `sgc_u_*` 统一档。

```bash
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=0.1 \
  sgc_h_long_local_read_k=4 sgc_h_long_local_read_gain=4
```

`sgc-h` / `sgc-h-long` 降级为**兼容别名**（`SGC_FAMILY` status=`alias`），
只为历史配置与证据链保留、指向同一实现，不再扩散、不再新增后缀名；
三份 `configs/pretrain/general-*.yaml` 写 `mixer: sgc-h` 是云端已跑过的配方，
不冒充新主架构的真训证据。这符合 `NAMING_POLICY.md` 第 3/4 节：
改进是**原地改这一份**、缺省行为逐位不变、既有键与公共 API 一律保留。

**机制（五项，全部 SGC 原生）**

1. **严格逐槽校验门**：tag 单位化后 `sigmoid(gain·(dot/√t − 0.5/√t))`，
   gain=12，压住云端默认 bias=0 时碰撞槽约 0.64 的半幅放行。
2. **高频碰撞槽选择性淘汰**：每槽一个 `freq` 标量（与 L 无关），仅在校验门
   判定为不同 key 碰撞、且 `freq ≥ θ` 时替换（高频 ⇒ 疑似 filler 绑定）；
   同 key 复现只加固、稀有精确绑定 `freq=1` 永不淘汰，表永远可写，
   破除 insert-if-absent 的表满饱和。与云端预注册证伪的
   「last-occurrence 无差别覆写」是不同机制。
3. **SGC 原生短程深度因果卷积读出**（`local_read_*`，优雅化改编）：固定小窗口、
   确定性加权，状态 `K·D` 与 L 无关，把局部统计补进读出，不引入任何打分。
4. **谱态融合**（`sgc_blend`）：SGC 阻尼振荡基二阶 IIR 的读出与哈希读出相加，
   未命中时平滑退回谱态；沿用 `_content_residual` 注入通路，不是新算子。
5. **固定实极点基组读出**（`pole_bank_gain`）：`POLE_BANK=(0, 0.5, 0.9, 0.99)`，
   `ρ=0` 是逐通道瞬时项、其余是阻尼振荡基 `θ=0` 的实极点退化；
   `pb_i = ρ_i·pb_i + (1−ρ_i)·x`，**ρ 全部常数 ⇒ LTI**，与 mamba 的输入依赖
   状态转移（LTV）有本质区别。状态只多 512 B，O(1) 每步、与 L 无关。

**纯度：保持 SGC 自身，不是 attention 变体。** 无 Q/K/V 三投影、无 softmax
成对打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、无随 L 增长的 KV。
哈希读出始终是**一个固定维向量直接注入**，不是「对历史 token 动态生成权重
再加权求和」；核仍时不变，状态仍是确定性 IIR / LTI，无输入依赖状态转移
（这是与 Mamba selective SSM 的数学分界，可严格判别）。

> **源码链核验补记**：`docs/WIRING_PROBE.json` 用 AST 复算确认五项机制
> 经 `_content_branch → self.mem` 接进整段训练前向（构造性对偶），
> 并定位出 `ste_hash` / `write_gate` 的死构造与 `capacity.py` 未挂 trainer；
> 三处均已修，口径差异见 §6 修正注。无 torch 未实跑三形式对偶。

**两条可复现实证线**（纯 numpy、无 torch 依赖、同预算、3 seeds、配对 bootstrap CI）：

| 对照 | 脚本 | 报告 |
|---|---|---|
| 真实语料建模 + 长度外推（vs RoPE attention / mamba） | `scripts/real_corpus_sgc_bench.py` | `docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` |
| 合成 O(1) 状态联想召回（vs sgc / mamba / sgc-h） | `scripts/longctx_sgc_bench.py` | `docs/SGC_H_LONGCONTEXT_REPORT.md` |

* **质量上超过 attention 与 mamba**：平均 held-out bpc **6.4164** vs
  `mamba` 6.4499 / RoPE attention 6.5225；对 attention 逐窗配对差 **−0.1061**、
  CI95 **[−0.1070, −0.1052]**、**648/648 窗赢**；对 mamba **−0.0336**、
  CI95 [−0.0343, −0.0329]、**648/648 窗赢**（此前为 +0.0314、0/648 赢）。
  训练 L=256 外推到 4096 对 mamba 仍 −0.0366、72/72 窗赢；独立补测 8192 档
  6.4129、对 mamba −0.0364、72/72 赢（`docs/LONGCONTEXT_EXTRAP_PROBE.json`）。
  L=4096 状态 15,968 B vs attention 1,048,576 B（**65.7×**，8192 档 131×），
  前者与 L 无关、后者随 L 线性增长。
* **联想召回超过历史 `sgc-h` 别名**：平均 EM 0.620 vs 0.593，配对差 **+0.0272**、
  CI95 [+0.0081, +0.0486]，对 `sgc` 与 `mamba` 各 **24/24 档赢**。
* **任务相关旋钮，两台各自成立、不得互相冲抵或挑一张报**：

  | 旋钮 | 真实语料建模台 | 联想召回台 |
  |---|---|---|
  | `sgc_blend` | 0.1 | 0 |
  | `local_read_k` / `local_read_gain` | 4 / 4 | 0 / 0 |
  | `pole_bank_gain` | 24 | 0 |

  谱态融合在召回台取 0.1 会使相对 sgc-h 的差从 +0.056 掉到 −0.090（已证伪）；
  局部卷积在召回台启用会掉到 −0.35、实极点基组启用掉到 −0.389（均已证伪）：
  稀疏精确保留的绑定被低通平滑糊掉，与 char 级局部统计需求正好相反。
  失败配置全部登记在 `docs/SGC_H_LONGCONTEXT_SEARCH.md`，不删不藏。

**没有做到的（如实登记）**：上述质量结论只成立于「冻结混合器 + 闭式 ridge
读出头」的**机制对照**，不是端到端梯度真训。
350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白，规模化实证轴仍空白；
本环境 CPU 纯 numpy 逐步循环下 `us/token` 常数大于 mamba（120.9 vs 25.4），
但 `us/token` 与状态随 L 恒定（108.7@128 → 109.9@2048、15,968 B 五档恒定），
attention 则从 2.4@128 涨到 21.4@2048、8192 档到 85.3 ⇒ **O(1) 渐近性质不变**，
常数上涨来自小数组开销而非复杂度。
固定状态负载超 O(d) 饱和与 1M token 单层精确检索 SNR<1 仍是定理级边界。
云端 `docs/REAL_CORPUS_PREREG.md` 的 `sgc-h` 判输、`ALL_GATES_UNIFIED.md`
96k/128k 反例、`FIX_GAIN.md` 的 lr 翻盘口径**全部不变、各自成立**；
`mixer="sgc"` 在 `ALL_GATES_UNIFIED.md` 里承载的是 `sgc_u_*` 统一档真训读数，
与本节的机制对照是不同口径，不得互相冲抵。
本环境无 torch / 无 GPU，`validate_imports.py`、全量 pytest、
`verify_pipeline.py` 未运行，torch 侧改动只经语法编译、AST 纯度标识符
与注册表一致性静态核对。三份 `configs/pretrain/general-*.yaml` 仍写
`mixer: sgc-h`：那是云端已跑过的训练配方，新主架构的端到端梯度真训尚未执行，
不冒充默认配方；`sgc_h_long_*` 旋钮已并入 `sgc` 主名，真训后再原地改这一份。

## 2. 安装与自检

```bash
python -m pip install -e .
python scripts/validate_imports.py          # 8 项独立架构自检，全 PASS 才算可用
python scripts/validate_imports.py --quick  # 跳过训练与流式两项
```

自检内容：核心包导入 → 子包导入 → `configs/**/*.yaml` 全部 `validate()` →
前向/反向+梯度 → 严格因果 → 纯度三层 → FFT/IIR 双形式对偶 → 5 步训练 loss 下降。

全流程自检（`scripts/verify_pipeline.py`）共 **14 项**：算子层 5 项（分块 /
流式 / 因果 / 状态恒定 / ckpt 往返）无需备料；教师侧 5 项需要
`runs/ts/ms/best.pt`，语料侧 4 项需要 `data/ts.txt` → `data/processed/ts`，
这两样都不入库。**缺料记 SKIP、不记 FAIL**：SKIP 说明"本机没备料"，
FAIL 才说明"代码回归"。只想验代码本体用 `--quick`（5 项通过 + 2 项跳过，
约 6 秒）；`--override` 检查里同时守住"合法 override 生效"与
"退役旋钮明确拒绝而非静默忽略"两条。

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
| `configs/ci/tiny.yaml` | 0.63M | 0.50M | 测试夹具（任何质量数字都不能用它） |
| `configs/pretrain/general-350m.yaml` | 280.2M | 247.4M | 单卡 24 GB / bf16 / seq 4096 |
| `configs/pretrain/general-1b.yaml` | 825.7M | 760.1M | 单卡 80 GB 或多卡 |
| `configs/pretrain/general-3b.yaml` | 2863.9M | 2781.9M | 多卡 / 分块 BPTT |

上表为 `analytic_params()` 在当前主干的实算值（`mixer=sgc-h`）；归档 `sgc-d`
时代的旧表（342.6M / 1013.9M / 3491.7M）见 `atlas/legacy_mixers/`。
`train:` 段里的键是命令行默认值（命令行显式给出即覆盖）。参数账：
`python -m simplcore.core.model.config configs/pretrain/general-1b.yaml`。
配方与预算推导见 `docs/CONFIGS.md`、`docs/TRAINING.md`。
**这三份配方在本机（2 vCPU / 3 GB / 无 GPU）没有真的训过**，它们是可执行的数据，
不是已完成的实验。

## 5. 已退役的 opt-in 轴

归一化路由类 opt-in 特性（多尺度分层记忆 `sgc_multi_scale`、MoK
`num_kernels`、`path_gate`、以及 `sgc-r` / `sgc-bind` / `sgc-d` / `snn-sgc` /
`srf` 五个 mixer）已全部从主干注册表移出。理由：路由自由度退回均匀解
（熵 1.31≈ln4、λ 锁死 0.982）、A 类零增益，且引入 softmax 归一化权重；
多尺度在两组语料四个长度上净负约 1%，最优解是"把慢段关掉"。

**开启这些旋钮会明确报错，不做静默忽略。** 冻结数值、守护测试、协议与源码
快照见 `atlas/legacy_mixers/`；取回方式见该目录 README。

新训练推荐配方：`sgc_init_mode=linear`（cond≈1.04、秩满）+
`sgc_kernel_norm=analytic_l2`（消除注入幅度随长度漂移）+ `num_bases=32`。

## 5.1 「删除 tokenize」是否更强：单变量消融（2026-12-19）

问的是：把拟合字符词表 + OOV 折叠这层 codec 摘掉，让模型直接读 UTF-8 字节，
会不会更强？`scripts/tokenizer_free_bench.py` 做了**严格单变量**判定：两臂
`V=256`、`make_params` 逐位一致（嵌入/非嵌入/输出头形状与初值全同），同文本、
同 90/10 切分、同 seeds/steps/优化器，唯一差别是 token id 序列（拟合词表折叠
vs 字节值恒等）；评估统一 **bits per byte**，配对窗按 val 相对位置分位数取。

| 档 | char bpb | 无 tokenize bpb | 差 (no−char) | CI95 | 判定 |
|---|---|---|---|---|---|
| 闭合 ASCII | 4.6538 | 4.6377 | −0.0161 | [−0.0291,−0.0038] | 弱胜（31/72 窗） |
| Unicode 压力 | 3.4380 | 4.8766 | +1.4386 | [+1.3342,+1.5506] | 判负（0/72 窗） |

**口径陷阱**：char 臂评估的是「OOV 折叠后」文本，熵更低，bpb 虚低；加回区分
22 个不同 OOV 码点的乐观信息损失下界（3.5778）后，无 tokenizer 臂仍高 1.30 bpb
⇒ 压力档判负不是口径错觉，是小模型/短训练下字节流更难学（L 长 1.363×、
固定状态饱和更早）。两档各自成立、不得冲抵或只引用有利档。

**硬判据上删除 tokenize 严格更优**：256 闭合词表、零拟合、零 OOV、任意 Unicode
严格 UTF-8 往返；拟合字符词表在压力档不可逆、丢失码点区分度。而且 SGC 的
O(1) 状态与 FFT 训练使它比 attention（O(L²)、必须靠 tokenizer 压缩 L）更能承受
字节流变长——这是「有可能更强」的结构性理由，**但本台规模下尚未兑现为质量胜利**，
需等算力 200M 真机同预算对照与 SGC 原生活跃字节掩码等后续优化。
详见 `docs/TOKENIZER_FREE_REPORT.md`；本台不进 ICML 200M 主表、不与 V1/V2/V3 冲抵。

**转正验证（2026-12-19）**：`scripts/tokenizer_promotion_gate.py` 把「真的优于」
预注册为五条硬判据（CI 上界<0 / 多数配对窗赢 / 口径修正后仍赢 / 逐 seed 全赢 /
结构契约），在 **2 预算口径 × 2 训练预算 × 2 语料档 = 8 组**逐条判定。
结论 **`DENIED`**：G5 8/8（256 闭合、零 OOV、UTF-8 严格往返、参数账逐位一致、
纯度）全过；但 G4 0/8、G1/G2/G3 各 2/8。闭合档短训练的"弱胜"只由 1/3 seed
驱动，抗欠训后变成 +0.0027（CI 跨零、统计不可分）⇒ 是欠拟合假象；
Unicode 压力档四份全判负（+1.4386/+1.4378/+0.7279/+0.5628 bpb），差距随
训练缩小但方向不变。**故默认 `codec_kind` 仍是 `char`，不转正**；
`ByteTokenizer`（`make_codec("byte")`）作为一等可选 codec 保留，等 200M 真机
同预算对照后重跑本判据自动判定。详见 `docs/TOKENIZER_PROMOTION.md`。

**转正判据 V2 判定（预注册档 C）**：`docs/TOKENIZER_PROMOTION_PREREG_V2.md`
把「任何算力都赢」的不可证伪死锁改为预注册预算序列 A(120/d32) →
B(250/d48) → C(500/d64/seq96，判定档)，仅档 C 的 4 组参与判定、五条硬判据
不放宽，加学习曲线单调约束反挑档。结果 **`DENIED`**：G5 4/4 全过，
G1/G2/G4 均 0/4、G3 2/4；unicode 差单调缩小 **1.3573 → 0.4233 → 0.0385**。
档 C 最好档（equal_byte unicode）**+0.0146、CI [−0.0011,+0.0297]、37/96 赢**，
已是**统计不可分、几乎追平**，但按预注册不能把「不可分」当「优于」。
故默认 `codec_kind` 仍是 `char`、不转正；`ByteTokenizer` 保留为一等可选轴。
详见 `docs/TOKENIZER_PROMOTION_V2.md` 与 `docs/TOKENIZER_FREE_SEARCH.md`。

**严重问题修复与实测（2026-12-20）**：你指出的「架构实测语言模型根本学不到
任何内容」——**复现且修好了**。`scripts/lm_learnability_bench.py` 用同语料、
同参数账、同优化器把「学到内容」拆成可实测硬判据：修复前 `learns_content=False`
（贪心塌成 `'ha teh at hea nto urte…'`、最长重复 351/400；采样看着像英文但
落到语料真实 3-gram 的命中率仅 0.1281、判据 FAIL）。根因是 `h = out` 让 mixer
输出完全替换输入、token identity 丢失，且整条路径近似线性（logits std≈0.019）。

`arch_v4=True` 修复：pre-RMSNorm（无参）→ mixer → 残差 → 逐位置 GLU FFN
（**复用 W1..W3，零新增参数**）→ final RMSNorm；三臂同等地套用，参数账
逐位不变、`arch_v4=False` 时逐位回到原行为。实测 `learns_content=True`：
val bpc 4.0000→**3.3938**，教师强制 top-1 0.2539→**0.3394**，采样 3-gram
命中 0.1281→**0.2739**，unigram TV 0.1319，logits std 0.279。采样样本已出现
戏剧人名前缀、换行、标点、词边界与空格分布。详见 `docs/LM_LEARNABILITY_REPORT.md`。

**贪心重复如实登记**：修复后贪心仍锁死在高频模式（最长重复 385/400），这是
**解码策略**问题不是模型能力；生产服务默认 `temperature=1.0` 采样，本来不用贪心。

6. 内容寻址召回：X-mqar 协议（sgc-h）

SGC 的三条通路是时不变卷积，结构上没有成对打分，所以"按内容取址"（给定 q
取出历史上对应 k 的 v）必须另加一条通路。``mixer="sgc-h"`` 用**哈希寻址定容表**
补上这一条：冻结 LSH 随机投影把压缩码打成位码 → 确定性桶号 → 单槽
``gather`` 读出；冲突用多探针与逐槽校验门消解；写入取
insert-if-absent（最早一次写入），避免干扰 token 覆写真绑定。

> **名字收口注**：`sgc-h` 现为兼容别名；上述哈希定容表能力已由
> `sgc_h_long_enabled` 融入唯一主名 `sgc`（见 §1.1），本节按历史协议口径保留。

这条通路不是注意力谱系：无 softmax、无 Q/K/V 三投影、无跨槽归一化权重、
无 ``Σ kᵀv`` 关联矩阵、无随 L 增长的表。借鉴来源是经典数据结构
（SimHash / LSH 位码、开放寻址定容表、多探针冲突消解），算子为
``scatter_`` + ``cummin`` + ``gather``，整段训练与流式递推逐位一致
（fp32 实测 < 6e-7），且长序列训练无 Python 逐步循环。

> **口径修正（源码链核验 `docs/WIRING_PROBE.json`）**：上段是**基类**
> `HashAddressedMemory`（`mixer="sgc-h"` 历史协议）的事件展平路径断言。
> `sgc_h_long_enabled=true` / `sgc-h-long` 走的是 `self.mem` 覆盖后的
> `LongContextHashMemory.forward`，即「反复 `step`」的**构造性对偶**
> （三形式逐位一致、无 <6e-7 近似），长序列训练是 L 次 Python step。
> 五项机制（freq/θ 淘汰、校验门基线、实极点基组、局部卷积读出、
> 谱态融合）确实经 `SpectralGlobalConv.forward → _content_branch →
> self.mem.forward` 接进整段训练前向，不是没接；断的是**并行通路**。
> 另：`ste_hash` / `write_gate` 此前被中间层消费后构造出的 mem 被覆盖
> （死构造、静默失效），现已原生接通；位码 STE 受整数桶号截断属名义，
> 写入门用连续乘子 STE 才有真梯度。本环境无 torch，`validate_imports.py`
> 的 FFT/IIR 双形式对偶与 `verify_pipeline.py --quick` 未实跑，只做 AST
> 与源码链静态核验。

```
python -m simplcore.core.eval.mqar --arms sgc,sgc-h,ref --pairs 4 \
 --steps 120 --batch 32 --dim 64 --layers 2 --seeds 1 --out /tmp/mqar.json
```

读数（本支线，CPU，dim 64 / 2 层 / batch 32 / 120 步 / 1 seed，
非嵌入参数对齐、参考臂带 RoPE）：

| 臂 | acc |
|---|---|
| sgc | 0.055 |
| sgc-h | **0.980** |
| RoPE attention 参考臂 | 0.246 |
| 随机 | 0.0625 |

真源码实验室对照（300 步 / 3 seeds / dim 64 / 2 层）：mqar v64
``sgc-h`` 0.9974 对归档 ``sgc-d`` 0.6198；mqar_hard v128 0.9805 对 0.2396；
precise_pointer 1.000 对 1.000。S=128 档为 0.963 / 0.954，
同时 L=4096 单步训练壁钟 0.665s 对 2.238s（3.36×）。

协议的三条闸门（X-above-chance / X-param-budget / 参考臂必须有位置编码）与
已证伪路径见 docs/MQAR_PROTOCOL.md。这个读数只说明"联想召回达到了 attention
级，且在同预算下更快"，不说明语言建模质量。

**淘汰规则对照（预注册证伪，2026-12-16）**：受 Ledger（*Sublinear KV-Cache
Attention via Token Last Occurrences*）启发，对定容表做过「最早写入 vs
最近一次出现覆写」的 3-seed 预注册对照，唯一差异是 `sgc_h_first_write`。
高负载档（pairs=8 / filler=128 / vocab=128）覆写档三 seed 全崩到 0.0189
（first 0.9655），触发预注册 kill criteria ⇒ **默认仍是 insert-if-absent**。
原因很直接：Ledger 靠跨层中继让被删条目绕道存活，定容表没有中继，同桶
filler 覆写会直接冲掉真绑定。判据、逐 seed 读数、顺带修掉的两个状态结算
bug 见 `experiments/last_occurrence/`；`--hash-last-write` 默认关，历史读数
逐位可复现。此对照只涉及淘汰规则，**没有引入任何 attention 算子或 KV cache**，
状态仍是 `(S+1)(code_dim+tag_dim)` 定容表。

已归档的 ``sgc-d``（delta 规则矩阵状态，属线性 attention 谱系）与
``sgc-bind``（字面 softmax + 定容 KV 槽）不再进主干注册表；
实现与守护测试见 ``atlas/legacy_mixers/``，历史读数保留在 git 记录与 atlas 中。

## 7. 与注意力的等预算对照

```bash
# 只算账不训练（合成语料，集成测试用）
python -m simplcore.core.eval.equal_budget --preset smoke --tokens 12000 \
  --dry-run --out runs/eq_dry.json

# 真实语料、3 seeds、参数对齐、统一档（完整复现命令见 docs/ALL_GATES_UNIFIED.md）
python -m simplcore.core.eval.equal_budget \
  --preset small --baseline transformer --mode equal_token \
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \
  --sc-override mixer=sgc --sc-override vocab_size=64 \
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 --param-align \
  --seeds 1234 1235 1236 --out runs/eq_real_unified_3seeds.json
```

`equal_budget` 的 CLI **没有** `--config`（早期文档里的
`--config configs/ci/tiny.yaml` 会报 unrecognized arguments），规模由
`--preset` 与 `--sc-override` 决定，`--corpus` 指向打包好的语料目录。

对照口径：同参数量（非嵌入权重，±5%）、同 token 预算、配对验证窗、
多 seed 配对 bootstrap CI；synthetic 报告带 `claim_eligible_real_corpus=false`，
不能用于质量结论。真实语料全闸门结果与稳健性扫描见
`docs/ALL_GATES_UNIFIED.md`。

## 追平、差距，以及为什么仍是 SGC

一句话：**在合格的小规模口径下优于同预算 RoPE Transformer（当前主干
`sgc` + `sgc_u_*` 统一档），但优势有明确边界：128k 预算档显著劣于、
独立 paper 语料档方向偏输且统计不可分（见 `docs/ALL_GATES_UNIFIED.md` §1.5）；
`sgc-h` 单召回通路未追平；规模化质量与定理级能力仍有明确差距；主干仍然叫
SGC，是因为 `sgc-h` 只是 SGC 的一个子类，不是另一套架构。**

### 追平到哪一步

首张过全部闸门的真实语料等预算表见 `docs/FIRST_FULL_GATE_TABLE.md`：

| 项 | 值 |
|---|---|
| 口径 | 6 语种 UD 树库 char 词表、3 seeds、64k tokens、等预算配对、参数对齐 ±5% |
| mean logloss diff（SC − TS） | **−0.36522** |
| CI95 | [−0.49737, −0.21991]（全在 0 左侧） |
| 平均 ppl 比 | 0.69856 |
| 五闸门 | multi-seed / equal-budget / param-budget / heldout-ppl / real-corpus 全 PASS |
| `unqualified_claim_permitted` | **true**（首次） |

翻盘不是靠新算子，而是把 §9 里两个「不可引用」原因修掉：语料换成真实的，
参数偏差 5.6935% → 0.0291%（`match_ts_ffn_hidden` 把基线 ffn 1024→950，
默认关）。且 off 档基线大 5.69% 时 SC 仍赢 −0.40362，说明不是靠削弱对手。
决定性变量是 preset 规模：smoke 档落后、small 档领先；
`docs/ALL_BEAT_TRANSFORMER.md` 的 +0.06225 / `X-heldout-ppl` FAIL 是 smoke 档
读数，两档各自成立，不互相推翻。

**五条必须同时带上的限定**：

1. 该表是 `exp/sgc-unified` 支线在「统一档」（`sgc_u_*` 三理念旋钮 + R=4
   MIMO）上跑出的**实测读数**，不是当前主干在这套口径下重跑的结果。三个
   `sgc_u_*` 旋钮仍挂在当前 `mixer="sgc"` 下（见 `_build_sgc`），但「退役旋钮」
   指的是 §5 的归一化路由轴，两者不要混为一谈；当前宣称口径以本文件与
   `CLAIM_STATUS.md` 为唯一权威。
2. CI 夹具规模：dim 256 / 8 层 / 64000 tokens / CPU-only；ppl 绝对值 74~119
   说明「模型远未训好」，不是质量可比数字。
3. 按规模化「全部打败 Transformer」判定**仍是「还没」**：350m/1b/3b 配方
   未真训，FLORES-200 / XTREME / MMLU 多语言版未跑。
4. **当前主干在同一份语料上另跑了两组**：`docs/REAL_CORPUS_PREREG.md`
   的 `sgc-h` 单通路档给出 mean diff `+0.0390`、CI `[0.0316, 0.0520]` 全正、
   `X-heldout-ppl` FAIL；`docs/ALL_GATES_UNIFIED.md` 的统一档（`mixer=sgc` +
   `sgc_u_*` 三旋钮 + `--param-align`）给出 **−0.0488**、CI
   `[−0.0874, −0.0163]` 全负、五闸门全 PASS、`unqualified=true`、逐窗也赢。
   两档**同一语料 fingerprint**、同一预算、同一 seeds，差别只在主干旋钮与
   参数对齐口径；结论是「统一档优于、单召回通路未优于」，不得挑一张报。
5. **稳健性扫描主动找到了反例**（`docs/ALL_GATES_UNIFIED.md` §1.5）：
   优势稳健于 seed 数（5 seeds）、seq_len（256）、32k/64k 预算、多语种档；
   但 **96k 预算档 +0.0281（CI 全正、逐窗 6:26 三 seed）**、
   **128k 预算档 +0.0849（CI 全正、逐窗 0:32/1:31/0:32）**，
   **独立 paper 语料档 +0.0227、CI 跨 0、方向偏输**。转折在 64k 与 96k
   之间（94 步，远早于语料重复），是训练更充分时基线反超，不是语料耗尽。
   所以「优于」只在 **≤64k token 预算 + 上述语料** 口径内成立（**lr=0.001 口径**）；
   `unqualified_claim_permitted` 判的是「不劣于 1.05 倍」而非「显著赢」。
   **后续攻坚（`docs/FIX_GAIN.md`）**：在单一共同 lr=0.0001 +
   `sgc_h_unified` 合并模块下，96k / 128k / 独立 paper 语料三个反例档，
   连同 64k 回归档，全部 3-seed 五闸门 PASS、CI 上界 < 0
   （−0.0068 / −0.0286 / −0.0189 / −0.0140，见 `runs/unified_*.json`）。
   两张表**口径不同、各自成立，不得互相冲抵或挑一张报**：翻盘变量是
   协议共同 lr 与一个已存在的开关，不是新算子；该 lr 下两臂都更欠拟合，
   「训练充分后仍优于 attention」仍未成立。

### 还差什么

| 层 | 差距 | 性质 |
|---|---|---|
| 质量证据 | 训练证据最大到几万 token 级 smoke；三份配方未真训 | 可补，靠算力与数据配比 |
| 召回证据 | X-mqar 0.980 vs 参考臂 0.246 带 `claim_eligible_real_corpus=false` | 只证联想召回，不证 LM 质量 |
| 结构性 | 无成对打分；固定状态（`d×d` 或 S 槽）负载超 `O(d)` 必然饱和；1M token 单层精确检索 SNR < 1 | 定理级，`sgc-h` 哈希定容表同样受约束 |
| 性能 | L=512 解码 0.56×（L=2048 才 1.19×）；整段训练前向随 L 物化激活；FFT/IIR 对偶只在 fp32 `L≤512` 验到 < 4e-5 | 已让出短序列训练，赢面只在长上下文解码 |
| 容量利用 | 路由熵 1.31≈ln4、λ=0.982、退役轴 A 类零增益 | 「自由度不被使用」，不是缺组件 |
| 命题本身 | 「通用模型能力超过 transformer 及其变体」取决于数据/规模/优化器/预算 | 不可证，只能靠预注册实验证伪/证实 |

完整边界见 §9 与 `docs/RETRIEVAL_BOUND.md`。

### 为什么仍是 SGC

**代码层面**：`HashAddressedSGC(SpectralGlobalConv)`（`simplcore/core/arch/hsgc.py`），只覆盖
`_content_branch` / `_content_chunk` / `_content_step` 三个钩子；registry 里
`sgc` / `sgc-h` / `sgc-nogate` / `sgc-nolocal` 四个 mixer 全部 `family="sgc"`。
主干序列混合始终由「阻尼振荡基的因果卷积 + 短程深度因果卷积 + 逐通道瞬时项」
承担，**没有第二个主干**。

**契约层面**：三条硬性质全由 SGC 主干提供并原样保留——① 流式常驻状态与 L
无关（M=64、D=1024 每层约 524 KiB；`sgc-h` 旁路 16,512 B 同样与 L 无关，
不是 KV cache）；② FFT 并行 / IIR 流式是同一算子；③ 纯度三层守卫（无 Q/K/V、
无 softmax 打分、无 RoPE、无位置表）。`sgc-h` 借鉴的是经典数据结构
（SimHash/LSH 位码、开放寻址定容表、多探针冲突消解），算子 `scatter_` +
`cummin`/`cummax` + `gather`，确定性桶号 + 单槽读出，没有 `Σ kᵀv` 关联矩阵、
没有跨槽归一化权重。归档的 `sgc-d`（线性 attention 谱系）与 `sgc-bind`
（字面 softmax）正是因与「无注意力算子」冲突而下线。

**取舍层面**：O(1) 是这份仓库唯一可测量的性能契约，不是叙事口径。几轮证伪
说明换身份解决不了「容量学不动」——给了自由度，优化器会把它退回均匀/一阶解；
用渐近阶代价换一个明确补不完的上限（§5、§9）不划算。所以改的不是身份，
是在身份内补最缺的那块按内容取址：**身份不动，契约才不动。**

## 8. 目录

| 路径 | 内容 |
|---|---|
| `simplcore/core/arch/` | SGC 与 SGC-H mixer、纯度守卫（归档 mixer 见 `atlas/legacy_mixers/`） |
| `simplcore/core/model/` | 模型、配置加载（`configs/*.yaml`）、流式状态、导出 |
| `simplcore/core/training/` | 训练循环、数据管线、优化器、课程 |
| `simplcore/core/eval/` | 等预算对照、长上下文、吞吐、数学证明脚本 |
| `simplcore/core/deploy/`、`backend/` | 显存/吞吐账本、后端契约与一致性检查 |
| `simplcore/mm/`、`unity/`、`identity/` | 原生多模态、SGC 专家黏合、身份 SFT（均基于 SGC） |
| `simplcore/production/` | **生产化层**：配置/版本化 ckpt/INT8 量化/流式引擎/安全/监控/调度/HTTP API（纯 numpy） |
| `deploy/k8s/`、`.github/workflows/` | k8s 清单（Deployment/Service/HPA/PDB/ServiceMonitor）、CI |
| `simplcore/ops/`、`lab/`、`safety/` | 运维、实验场、安全护栏（历史注记"与产品线物理隔离"按当时状态读；`production/guard.py` 复用其纯 stdlib 组件） |
| `docs/` | 机制说明与可证伪边界 |
| `scripts/` | 自检、语料打包、架构探针 |

> 两台决定性实验口径（2026-12-22）：`docs/TOTAL_FAIR_REPORT.md`
> 三臂原生并行实现下 T2 首次成立（同算力显著胜 transformer），
> 但 T1/T3 仍不成立 ⇒ 总判定 DENIED；`docs/SELECTIVE_ADDR_REPORT.md`
> 借 EasyCore 理念的选择性寻址器 bpc 最佳但长程信号未坐实 ⇒ DENIED。
> 两台与既有各台各自成立、不得冲抵。详见 CHANGELOG 最新追加。

## 9. 诚实边界

- **只做到小预算真实语料对照，没有验证规模化的质量**。首份合格对照
  （64k token、dim 256/8 层、字符词表 64、3 seeds、真实语料、参数偏差 4.80%）
  见 `docs/REAL_CORPUS_PREREG.md`：单独用 `sgc-h` 时 held-out 对数损失显著劣于
  同预算 RoPE Transformer（mean diff +0.0390，CI [0.0316, 0.0520]，
  X-heldout-ppl FAIL）。**在逐位同一份语料、同一预算、同一 seed 集合下**，
  打开主干 `sgc_u_*` 统一档旋钮并把参数对齐的离散粒度假失败修掉后翻盘：
  mean diff **−0.0488**、CI **[−0.0874, −0.0163]**、逐窗 32:0 / 30:2 / 22:10、
  五闸门全 PASS、`unqualified_claim_permitted=true`
  （`docs/ALL_GATES_UNIFIED.md`）。两张表各自成立，不得互相冲抵。
  规模化质量仍未验证，「能降 loss」不等于「能训出可用模型」。
  另：统一档**训练壁钟实测约为基线 1.27×**（公式 FLOPs/token 仅少约 4.3%），
  便宜的是推理侧常驻状态（与 L 无关），不是训练；见 `docs/ALL_GATES_UNIFIED.md` §4。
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
- **召回可以局部证、全局不可证**。在低秩聚合任务上，归档通路 `sgc-d` 的
  delta 记忆矩阵状态（`d×d`、与 L 无关）结构上优于"读不出成对打分"的时不变
  卷积；在需要按任意负载精确索引的任务上，任何固定状态（`d×d` 或 S 个槽）
  都必然在负载超过 `O(d)` 后饱和——这两条是定理级的，且**不随实现下线作废**：
  `sgc-h` 的哈希定容表同样受固定状态容量上界约束（见 `docs/RETRIEVAL_BOUND.md`）。
  但"通用模型能力超过 transformer 及其变体"不是可证明的命题：它取决于数据、
  规模、优化器与预算，只能靠**预注册实验**证伪/证实，不能靠论证。

**主架构注记（2026-12-17 更新）**：`mixer="sgc"` 融入长上下文本干后的两条机制对照
已在「质量超过 RoPE attention 与 mamba、联想召回超过历史 sgc-h 别名」上给出配对
区间证据（见 §1.1），但它们仍是冻结混合器 + 闭式读出头的机制对照，不是端到端
梯度真训；上面「只验证了机制正确性，没有验证规模化的质量」这一条**不因此撤销**。
真实语料 bpc 台上已翻过 mamba（−0.0336、648/648 窗赢），这**不等于**规模化真训
质量超过门控 SSM，口径不互相冲抵。

**两轴攻坚注记（2026-12-20）**：按《SimplCore 超越工程档案》混合了解析读出
融合、复现预算慢极点、冷存查询元数据三类理念，新增可证伪的**前缀替换检验**
（`docs/LONGCTX_LM_PREREG.md`）。正式三臂对照（`docs/LONGCTX_LM_FORMAL.json`）
四判据 B1/B2/A3/O1 全 `False`：同算力 sgc−mamba +0.687~+0.718（0/36 赢），
sgc 前缀敏感度 excess 近 0 且 CI 跨 0 ⇒ 「loss 降了但学不会」被定位为
**O(1) 状态缺少按内容取址的元数据可见性**，不是优化假象。但**渐近轴兑现**：
对 transformer 同算力从 L128 +0.0196（平）到 L512 −0.3763（36/36 赢），
sgc 自身 bpc 随长度平坦 ⇒ O(1) 的净价值在「长度不衰减 vs attention」，
不在「内容寻址赢 mamba」。tiny 台停止搜配置（9 档探路全列出，见报告）。
本轮修掉 tape 反向闭包引用环导致的长训内存阶梯上涨（200 步 OOM →
23.6 s / 900 MB）。以上不撤销本页任何既有边界。

**「直到完全的好」注记（2026-12-20）**：按档案 §8.4 把真正的哈希定容表
**冷存查询元数据 f2** 接进 SGC（读出侧与注入侧两族），并做 **isoFLOP 两档
规模**（sgc 200/400 步，对手臂按产物前探测对称补齐）三臂仲裁，判据产物前
预注册于 `docs/COLD_STORE_PREREG.md`。12 档两族杠杆探路全列出：
**A3（前缀敏感度 excess CI 下界>0）全 False**，且所有冷存档 bpc 都不优于
baseline ⇒ 按预注册规则 winner=baseline，**冷存元数据架构级内化判负**，
与档案 §8.3「架构内生总线严格劣于系统层 5 参数门」互相印证。正式档五判据
C1~C5 如实登记于 `docs/COLD_STORE_FORMAL.json`（见报告）。按档案 §7.4
tiny 台**停止搜配置**，后续需两档以上 isoFLOP 与真机算力。
以上不撤销本页任何既有边界。

**长程信号可判定语料注记（2026-12-21）**：为了排除「UD 树库 char 语料
本就无可学长程依赖」的借口，本轮换语料区制而不改架构/参数/lr：
`KeyedCorpus` 用 key→trigger/value 构造 ground truth 已知的依赖，
key 严格均衡使 bigram 在 trigger 后逐位均匀，换前缀即换 key ⇒
局部统计解释不了前缀敏感性。探路同为 200 步：`transformer`
excess **+1.0151**（CI 全正），`sgc native` +0.0004、`sgc ladder`
+0.0013、`mamba` −0.0015（CI 全跨 0）⇒ **判据本身测得到强信号**，
不是口径错觉。正式档四臂对称、3 seeds、两表、三长度，
判据 G0~G4 产物前固定于 `docs/KEYED_LM_PREREG.md`，结果如实登记于
`docs/KEYED_LM.json`（详见 `docs/KEYED_LM_REPORT.md`）。
合成语料**只判定机制**，不进 ICML 主表、不构成自然语言质量证据，
与 §1.1 冻结+ridge 机制对照及其他各台不得冲抵。§9 不撤销。

**ρ 梯度缺陷修复与内部杠杆注记（2026-12-21）**：本轮抓到并修掉两个
真实梯度缺陷——`np_autograd.Tensor.__truediv__` 丢弃 Tensor 分母梯度；
`sgc_read_balance` 的读出权重 `coef` 由 `rho.data` 绕过 tape，使 ρ 的
解析梯度与数值梯度**反号**（默认档 −7.31e-05 vs +5.16e-05）。
修复后默认档 `finite_diff_gradcheck` worst **1.0 → 7.57e-08**，
前向逐位差 5.55e-17 ⇒ 既有证据链不破。这直接解释了长期观察到的
「loss 降了却学不到长程内容」：优化器拿到的 ρ 梯度方向是错的。

随后按档案 §7.4 换区制：把已有 8 个时不变极点的 `logit_rho` 用
**解析常数 logit 偏置**预置成 τ 几何阶梯（`sgc_rho_ladder`），
零新增参数、LTI / O(1) / 双形式对偶 / 参数账逐位一致、缺省逐位不变。
`scripts/rho_ladder_bench.py` 做六档预注册探路 + 四臂对称正式档，
判据 R1~R5 / F 产物前固定于 `docs/RHO_LADDER_PREREG.md`，
结果如实登记于 `docs/RHO_LADDER.json`，详见 `docs/RHO_LADDER_REPORT.md`。
**梯度修好后 ρ 仍被优化器拉回 0.89~0.91、前缀替换 excess 仍跨 0**，
独立复现档案 §7.4「tiny 优化区制」，tiny 台停止搜配置。
本页 §9 所有诚实边界不撤销。

**原生突破注记（2026-12-21）**：按档案 §7.4 停止条件，tiny 台不再搜旋钮，
改**换区制**——把 §8.4 最小充分形态「冷存查询元数据 f2」真正接进原生 SGC：
冻结 LSH 定容表（写键=前驱桶、写值=当前码、insert-if-absent）、
`np.minimum.at` scatter-min 向量化与逐步流式表维护逐位一致，读出侧
`sgc_cold_store` 与注入侧 `sgc_cold_inject` 两个零参数通道，全部守住
LTI / O(1) 状态 / 严格因果 / 无 QKV-softmax 打分 / 参数账三臂一致。
再做 **isoFLOP 两档规模**（d64 / d128，2 层 / seq128）三臂对称仲裁：
产物前 20 步探测固定补步数、`equal_steps` 与 `equal_compute` 两表、
三长度逐窗配对、sgc 自身 baseline 逐窗配对，3 seeds 全列出。
判据 N1（自身突破）/N2（前缀替换 excess，LM 真学会）/N3（反超 mamba）/
N4（长度轴）/O1（O(1) 兑现）/X1（跨规模一致）**产物前预注册**于
`docs/NATIVE_BREAKTHROUGH_PREREG.md`，结果如实登记于
`docs/NATIVE_BREAKTHROUGH.json`，不按结果改判据、不挑档、不合并旧档。
详见 `docs/NATIVE_BREAKTHROUGH_REPORT.md`。**本页 §9 所有诚实边界不撤销**。

## 10. 生产部署与验收（2026-12-17）

```bash
make gate                              # 224 项生产就绪门禁（不训练、无 torch；实测耗时见 docs/PRODUCTION_READINESS.json 的 elapsed_s）
python3 scripts/serve.py               # 源码树；等价于 simplcore-serve（pip 安装产物）
python3 scripts/serve.py --quantized --quant-profile lossless   # 或 balanced（误差 <1%）
docker compose up -d --build          # 镜像跑 wheel 安装产物，权重由卷挂载
kubectl apply -f deploy/k8s/          # Deployment/Service/HPA/PDB/探针
curl -s localhost:8080/healthz
pip install . && simplcore-serve --ckpt /path/to/weights.npz
```

`simplcore/production/` 是**与 arch 同算子的纯 numpy 部署实现**（wheel 发布包内）：
版本化 checkpoint（SHA-256 清单 + 原子写 + 篡改检测 + 自带 itos 词表）、
INT8 双档量化、O(1) 常驻状态流式引擎、**多轮会话状态仓库**（状态与轮数无关、
按租户隔离、LRU + TTL 淘汰）、连续批处理、限流/超时/优雅排空、
结构化 JSON 日志（可选轮转文件）、Prometheus 指标、输入输出安全、
stdlib HTTP/SSE API。配置由 `simplcore/production/defaults.json` 单一真源
+ `SIMPLCORE_*` 环境变量覆盖；缺权重时**拒绝以随机权重启动**（开发需显式
`SIMPLCORE_ALLOW_BOOTSTRAP=1`）。量化产物由 checkpoint 确定性派生，
误差超档位阈值自动回退，日志如实标注 `active`；计算前反量化，
**不宣称 INT8 算子加速**。

**验收口径**：`docs/PRODUCTION_READINESS.json` 的 **224/224 PASS** 全为可执行断言：
部署引擎 ↔ autograd 训练臂对偶 < 1e-10；近无损/均衡量化 logits 漂移
0.005% / 0.967%；三臂公平闸门参数偏差 0%；wheel 构建→安装→起服务→
解码与源码树逐位一致；16 路并发无串扰、突发 429；SIGTERM 优雅排空在途
8 请求全完成、退出码 0；篡改 ckpt / INT8 产物拒绝启动；日志轮转全 JSON 行；
`MANIFEST.sha256` 逐文件校验；边界错误码矩阵（413/400/404）；
`-O` 下配置校验、慢速连接超时/线程背压、trace 净化/5xx 遮罩、
SSE 治理、CORS 白名单、部署硬化/SBOM/告警、CI core job 本地等价核验，
以及共同 lr 网格「不挑档」留痕、v2 负例不藏、v3 跨档全赢、
1B/15h 算力预算复算、哈希硬路由梯度/纯度/参数账、
效率计划 6·N 硬边界、200M/10h 协议自洽、
O(1) 会话状态跨实例迁移、
JEPA 理念融入的性质自证、四条可证命题、
消融矩阵、报告幂等、自描述矩阵/口径一致性，以及错误响应连接治理与
原 flaky 路径稳定性回归，仓库实态自证与交付物一键核验、CI 交付链路覆盖、冲突扫描单一真源，
以及 CI 命令全认领与 install_ci 幂等实跑、无 tokenizer 单变量消融与转正预注册判据、语言模型学内容诊断台、转正判据 V2 等校验。
详见 `docs/PRODUCTION_READINESS.md`、`docs/API.md`、`docs/RUNBOOK.md`、
`docs/REPO_STATE.md`（`python3 scripts/repo_state.py` 运行时生成的机器实态，
含关键产物 SHA-256；旧 GitHub 页面快照按当时状态读，运行时产物不入库）。

另有 tiny 级端到端梯度真训实证（三臂串联 sgc→mamba→transformer、同参数
32800 non-embed / 偏差 0%、同语料/同优化器，200 步 × 3 seeds、36768 参数、
144 配对窗）。**当前实现 v3**（`docs/PRODUCTION_TRAIN_REPORT_V3.md`）：
主表 sgc 3.9959 / mamba 4.3208 / transformer 4.8783 bpc，对 mamba −0.3249、
对 transformer −0.8824；**共同 lr 网格**（`docs/PRODUCTION_TRAIN_LRGRID_V3.md`，
三臂每档共用同一 lr、全部档位如实列出、不改 lr）在 1e-3 / 3e-3 / 6e-3 下
对 mamba −0.4663 / −0.3249 / −0.0511、对 transformer −0.6517 / −0.8824 /
−1.0521，**跨档一致显著更优、CI 全负**。

这不是挑 lr 挑出来的：v3 由一条**预注册改进**得到——时不变 IIR 的完整稳态
增益归一（`sgc_norm_power=1.0`，v2 为 sqrt 折中），不改 lr、不新增参数、
不改共同骨架、ρ/θ 仍是常数（LTI）。v1（`PRODUCTION_TRAIN_REPORT.md` /
`LRGRID.md`）与 v2（`*_V2.*`）按各自升级前口径读：v1 对 mamba 属 lr 依赖、
v2 收窄到只剩 6e-3 一档判负；三套的 mamba/transformer 两臂读数逐位一致，
证明只动了 sgc 臂。**四套表各自成立、不得冲抵**，也不得只引用 v3 有利档位之外的表；
结论只在 tiny 规模成立，不改变 §9 的规模化质量边界。

**这 224 项只覆盖"工业可用工程断言 + tiny 真训留痕 + 理念性质自证"，不代表整体生产可用度 100%**：
端到端真训质量实证、GPU/DCU 实机跑分、多实例状态同步、跨可用区容灾、
真实负载压测、依赖漏洞扫描、金丝雀发布、审计归档仍在范围外
（`docs/RUNBOOK.md` §明确未覆盖）。

**两条 SGC 原生独特能力（算力侧可证，能力侧如实登记未验证）**：
`sgc_hash_route=E` 用冻结 LSH 位码 → 确定性桶号 → 每 token 只用 1/E 输入
通道组，无 softmax / 无成对打分 / 无可微路由权重 / 参数张量形状与总数不变，
ρ/θ 仍为常数（LTI）；门禁第 38 项以 finite-diff 梯度、纯度标识符与
`param_ledger` 逐位不变锁死。`docs/TRAIN_EFFICIENCY_PLAN.md` 复算 0.5B/10h
的 `6·N` 算术下界：即使 MFU=100% 仍缺 1.55×，长程 FFT/IIR 项只占 0.93%，
稠密路线物理不可能；硬路由 E=4 可达 100% 覆盖。**硬路由的 LM 能力保持/超越
尚未验证**——tiny 三臂真训台是稠密口径，两张表不得冲抵、不得据此宣称能力。

**200M / 10h 单卡「真跑出数字」一键协议**：`scripts/run_icml_experiment.py`
（`--plan` / `--check` / `--execute` / `--report`），配方
`configs/pretrain/general-200m.yaml`（唯一主名 `sgc`）。
同源公式复算：**199.53M 参数**、10h 单卡可喂 **7.097B token**、20× 需求
**3.991B**（覆盖 **177.8%**，不欠训）、预算步数 6768。三阶段严格串联
`sgc → transformer → mamba2`（`--execute` 任一阶段非 0 即停、不跳阶段），
同语料/同 token 预算/同 seeds/`--param-align`；六项预注册闸门与七项标准
benchmark 清单在 `docs/ICML_PROTOCOL.md`，`docs/ICML_FINDINGS.md` 目前如实写
`NOT_EXECUTED`。**本轮没有执行训练**：本地无 GPU/torch，真机先 `--dry-run`
实测吞吐回填 `--mfu`；结论只在回填后成立，§9 不撤销。

**O(1) 会话状态跨实例迁移**（`simplcore/production/migrate.py`）：导出 blob
8,178 B 且与对话轮数无关，SHA-256 自校验、不用 pickle、dtype 白名单，
导出→导入→继续解码与跨实例新引擎**逐位一致**，篡改/截断/坏 magic 全拒绝。
Attention 的 KV cache 随 L 增长，这是 SGC 独有的固定状态迁移能力。

**JEPA 理念的 SGC 化融入（不是代码合入，见 `docs/JEPA_IDEA_INTEGRATION.md`）**：
只取 `Roll-JEPA` 的时间分解 / 终点约束 / 训练期 predictor·部署期剥离，
与 `open_solved_jepa` 的 Δz 切空间对齐 / 语料中心化 / 失败审计四条**公开理念**，
用 SGC 自己的时不变 IIR 与 O(1) 常驻状态重新表述为 opt-in 性质：
`simplcore/production/rollout.py`（部署剥离是精确对偶）、
`simplcore/production/tangent_align.py`（固定状态严格线性、无成对打分）。
`scripts/micro_jepa_bench.py` 四台合成可判定对照（3 seeds，含预注册消融矩阵）验证
严格线性误差 <1e-16、反义翻转 cos ≈ −0.995、终点约束与部署逐位一致、
O(1) 状态消歧且迁移后不变；台 D 登记关中心化 / 关分解 / 关历史三条负例
（关中心化 cos +0.587~+0.845 塌陷，开中心化 −0.993~−0.996 翻转）。
`docs/JEPA_SGC_PROPOSITIONS.md` 把四条理念抽成 P1–P4 可证命题
（LTI 对偶 / 严格线性 / 固定维状态 / 部署解耦零渐近成本），
**证明的是架构性质、不是质量结论**；未被证明项逐条登记。**没复制第三方代码/权重/数据**，没动主名、
registry 三表、配置默认值与缺省服务路径；不引入 ResNet/SigLIP/LIBERO/
MuJoCo/PyTorch 依赖，不用 attention 当 predictor。来源项目自报的
LIBERO 成功率与延迟仅作背景，与本仓各台**不得冲抵**，§9 不撤销。

**1B / 15h 真训的可行性（预注册计划）**：`scripts/plan_train_budget.py` 纯
stdlib 复算 `analytic_params` / `train_flops_per_token`，结论写进
`docs/TRAIN_BUDGET_PLAN.md` 与 `docs/PRETRAIN_TO_ALIGNMENT_PLAN.md`：
825.7M 参数按 20× 口径需 **16.51B token**，单片 BW1000 / 15h 只能喂
**2.254B（13.7%，欠训 7.32×）**；**8 卡 × 15h** 可达 18.04B（109%）
或单片 110 卡时。上一轮「20h 单片 0.5B 绰绰有余」按同口径纠正：
280M 达标（164%），0.5B 欠训约 1.99×。真机计划分两阶段——预训练
（`--time-budget-min 900` + `--resume` 软停续训、口径用 `--override` 显式切
`sgc` 主名）与 SFT 对齐（仓库已有 `train_sft` / `ChatTemplate` / 对话评测
套件，用来修「答非所问」，不是改架构）。**本轮没有执行训练**：本地无
GPU/torch，预算里的 480 TFLOPS 与 MFU=0.4 是假设值，真机需先 `--dry-run`
实测吞吐回填；§9 不撤销。

CI 工作流已作为可安装资产交付在 `deploy/ci/ci.yml`：`make install-ci` 后推送即启用
（向 `.github/workflows/` 推送需 token 带 `workflow` scope，当前 token 仅 `repo` scope）。

**边界**：本层补齐的是**工业可用的工程缺口**，不含端到端真训质量实证，
也不含 GPU/DCU 内核实机跑分（本环境无设备）。`runs/production/final.npz`
为确定性未训练权重（manifest 标 `NOT trained`），只用于服务链路验证，
禁止用于任何质量宣称；§9 诚实边界**不因此撤销**。

## 11. 许可


第 2 节的排除条款须随所有副本与衍生作品流转；第三方组件与上游权重各自保留原许可（见仓库内 `LICENSE` / 上游声明）。
本仓库采用 **MITNC-1.0** (MIT + NO CLAUDE License, `LicenseRef-MITNC-1.0`), 见 `LICENSE`; 源码可用、非 OSI 开源。

---

## 附：C99 索引核心与真实语料预注册（当前主干）

`docs/HASH_CORE_C.md`：零依赖编译核心（`bash scripts/build_hash_core.sh`），
LSH 位码 + 开放寻址定容表 + 单槽 gather，与 PyTorch 路径逐位对偶，
索引算子 2.6–14.4× 加速，状态仍与 L 无关。

`docs/REAL_CORPUS_PREREG.md`：真实语料等预算预注册、复现命令、判据与已跑读数。

## 附：三分支归一、名字收口与机制搜索（2026-12-16）

三分支归一为单一主干、`sgc-h-long` 已作为旋钮并入唯一主名 `sgc`；
2026-12-17 全轴攻坚（固定实极点基组）把真实语料 bpc 翻过 mamba，
主架构能力与证据统一写在 **§1.1**；失败候选逐条登记在
`docs/SGC_H_LONGCONTEXT_SEARCH.md`，两张对照台的完整矩阵分别在
`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` 与 `docs/SGC_H_LONGCONTEXT_REPORT.md`。
口径边界不在本节重复，随结论一起读 §1.1 与 §9。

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

**arch_v4 端到端三臂真训复核（2026-12-20）**：把修复后的结构**同等地**套到
三臂再跑 200 步 × 3 seeds × 144 配对窗（参数账与 V3 逐位相同、零新增参数），
结果 sgc 3.3877 / mamba 3.2049 / transformer 3.8783：
**对 transformer −0.4907（144/144 赢）**，但**对 mamba +0.1828（0/144，判负）**。
三臂都变强而 mamba 受益最大，使 V3 口径下 −0.3249 的 mamba 轴在 V4 口径反转。
**两张表各自成立、不得互相冲抵或只引用有利档**；不因此撤销 V1/V2/V3 与
§1.1 机制对照台读数。详见 `docs/PRODUCTION_TRAIN_REPORT_V4.md`。

**v4 mamba 轴零参数攻坚（2026-12-20，两张预注册网格）**：针对
`sgc−mamba +0.1828（0/144 赢）`，在产物生成前固定判据、不放宽、不挑档，
全部只训 sgc 臂、对手臂 144 窗逐位复用 V4 存档、参数账与 V3/V4 逐位相同。

- 轴 1 `docs/SGC_INJECTION_PREREG.md`：注入归一从直流稳态扩到 AR(2) 白噪声
  功率闭式（Yule-Walker，200k 步数值核对到 0.4% 内），3 模式 × 2 幂 ×
  3 seeds + 稳健档。最优 `l2/1.0` 把差距收窄到 **+0.1358**
  （CI [+0.1267,+0.1446]、1/144 赢），`steady/1.0` 逐位复现 V4。
  判定 `DENIED`，默认 `sgc_gain_mode=steady` 不变。
- 轴 2 `docs/SGC_V6_PREREG.md`：叠加三个零参数结构开关（注入 RMS /
  读出 RMS / 按 γ0 解析均衡读出系数，仍是常数 ⇒ LTI），2×2×2 = 8 配置
  × 3 seeds + 稳健档，全档如实登记：最优 `read_balance=1` **+0.1283**
  （CI [+0.1195,+0.1367]、2/144 赢），`inject_rms=1` 全档恶化到
  +0.2765~+0.7545，判定 `DENIED`；三开关默认全关、缺省逐位回到轴 1 基线。

两张网格都是**零参数、无 attention、保持 LTI** 的 SGC 原生改编；
差距方向仍未反超，不宣称端到端真训全面超越 Mamba；tiny 机制对照、
不进 ICML 200M 主表，各台不得冲抵，§9 不撤销。

**轴 3 读出侧信息通路（2026-12-20）**：`docs/SGC_READOUT_PREREG.md`
在产物生成前固定判据，起点固定为前两轴最优（`gain=l2/1.0` +
`read_balance=True`），改信息通路而非归一系数。三个零参数开关
（`sgc_local_gate` / `sgc_gate_skip` / `sgc_out_rms`），8 配置 × 3 seeds
+ 稳健档。全量最优 `gate_skip=1` **+0.1003**（CI [+0.0909,+0.1098]、
6/144 赢），比轴 2 再收窄约 22%，三轴以来最大单步改善；探针 1-seed 的
+0.0801 是乐观值、3-seed 回归 +0.1003，如实按全量登记。判定 `DENIED`，
三开关默认全关、缺省逐位回到轴 2 最优基线。

**三轴单调收窄**：V4 +0.1828 → 轴 1 +0.1358 → 轴 2 +0.1283 →
轴 3 **+0.1003**，由第 70 项门禁锁死"差距单调、默认全不改、口径不冲抵"。
CI 仍全正、胜窗个位数，**方向未反超**；零参数、无 attention、保持 LTI，
tiny 机制对照、不进 ICML 200M 主表，§9 不撤销。

**轴 4：完整三臂真训 + 生成质量（2026-12-20）**：`docs/FULL_ARM_GRID_PREREG.md`
预注册判据，三臂**全部真训、不复用旧对手臂读数**，共同 lr 三档 × 3 臂 ×
3 seeds = 27 次完整 200 步训练。三档 sgc−mamba 为 **+0.0922 / +0.1003 /
+0.1072**（CI 全正、胜窗 3~6/144），判定 `DENIED`——端到端真训反超 Mamba
仍未成立；sgc−transformer 全档 144/144 赢。公平自检 R4：lr=3e-3 档
mamba/transformer 逐位复现 V4。

**证伪一条乐观读数**：轴 3 稳健档 lr=6e-3 的 +0.0120「近乎追平」是口径错觉
（对手臂复用 lr=3e-3 的 mamba），公平同 lr 重训后 mamba 3.0930、差距 +0.1072，
该值不得再用于反超宣称。

**生成质量硬判据成立**（lr=1e-3，三臂同条件）：sgc val bpc 3.6224 < unigram
熵 4.7627、distinct-3 0.9070、语料 3-gram 命中 **0.2286**（mamba 0.2261 /
transformer 0.1332）、贪心 top-1 0.3193 > unigram 命中率 0.1492；
三臂 distinct-3 均 > 0.9，生成不塌成循环。即「LM 建模真正的会」在**学习层面**
实测成立，但**不等于反超 mamba，也不等于规模化通用语言能力已证实**。
详见 `docs/FULL_ARM_GRID_REPORT.md`。

**公平仲裁（2026-12-20，轴 6）**：用户要求「同参 规模等、真正的公平，
不是偏袒 sgc」。核对后如实登记了五条对 sgc 有利的不对称，不辩解：
**B1** 搜索预算不对等（只给 sgc 6~8 档调优机会、对手臂固定并复用旧存档 ⇒
赢家诅咒 / 多重比较偏袒）；**B2** 活跃参数不对等（`logit_rho`/`theta` 是
sgc 专属 32 个可训练标量，名义 non_embed=32800 三臂逐位相同但对手臂不使用）；
**B3** 算力预算不对等（同 200 步下 sgc 每步约 71 s、mamba 22 s、
transformer 8 s，等于给 sgc 数倍 wall-clock）；**B4** 数据依赖挑 winner 后
再判定；**B5** 命名泄漏（`sgc_out_rms` 曾被 `mix_mamba` 读取）。

对称化契约：**三臂各得完全对称的 8 档零参数旋钮网格**（幅度 4 档 × 状态/残差
开关 2 档：`sgc_skip_gain`/`sgc_two_state`、`mamba_read_gain`/
`mamba_state_diff`、`tf_out_gain`/`tf_residual_gain`），都是架构常数、不改各自
架构类别；各自最优按**同一规则**（自身 held-out bpc 最小、不参照对手）选出；
最终在**独立 seeds 3/4/5** 上全部真训、不复用任何存档读数；
**同算力**步数由产物前探测固定（sgc 200 / mamba 634 / transformer 1757，
同 wall-clock），且**同步数与同算力两张表全列出、不挑表**；
B5 的旋钮读取已限定到对应臂，三臂缺省逐位回到轴 4 基线。

判定与全部读数见 `docs/FAIR_ARBITRATION_REPORT.md`；即便最终判负也按
预注册如实登记、不放宽判据。B2 的 32 个活跃标量差如实登记，**不宣称已消除**。
tiny 规模，§9 不撤销，各台不得冲抵。

**公平仲裁实测结果（`DENIED`，如实登记不藏）**：三臂各自最优档
（sgc `g=2.0/toggle=0` 3.6049、mamba `g=0.5/toggle=0` 3.5185、
transformer `g=0.5/toggle=1` 3.9043），独立 seeds 3/4/5 全臂真训：

| 预算口径 | sgc | mamba | tf | sgc−mamba | sgc−tf |
|---|---|---|---|---|---|
| 同步数 200/200/200 | 3.5926 | 3.5333 | 3.9381 | **+0.0593**（15/144） | −0.3454（144/144） |
| **同算力** 200/634/1757 | 3.5926 | 3.0387 | 3.0069 | **+0.5539**（0/144） | **+0.5857**（0/144） |

判定 **`DENIED`**（F1/F2 FAIL、F3/F4/F5 PASS）。**这是真正公平口径下的判负**：
此前各轴「sgc 赢」的读数主要来自 B3 算力不对等——同 200 步等于给 sgc
约 3.2×（对 mamba）/8.8×（对 transformer）的 wall-clock。按同算力把对手臂
步数补齐后，mamba 与 transformer 都大幅反超，sgc 在 tiny 口径下明显落后。
**不引用同步数表来冲抵同算力表**，两表按预注册全列出。

生成质量 F5 仍成立但同算力下不再是领先项：sgc `val 3.6002 / distinct-3
0.8668 / 3-gram 命中 0.2236 / top-1 0.3147`，而 mamba 同算力 `3.0260 /
0.8417 / 0.3417 / 0.4019`、transformer `3.0030 / 0.8342 / 0.3794 / 0.4019`。
即"LM 学到内容"成立，但**同算力质量不占优**。

公平账：名义 non_embed 32800 三臂逐位相同；活跃账 sgc 32800 /
mamba 32768 / transformer 32768（B2 的 32 个专属标量差如实登记、
不宣称已消除）；探测 wall_s 71.14 / 22.44 / 8.10；R6 逐位同源、AST 纯度、
gradcheck 全过。主架构与默认旋钮一律不改。

**轴 5 收口（偏袒口径，已被公平仲裁取代）**：本轮补齐此前被中断的
`sgc_convergence_search.py` 确认与**预算轴**阶段，
`docs/SGC_CONVERGENCE.json` 由 `INCOMPLETE` 收口为 **`DENIED`**：
筛选 8 档最优 `g=2.0/ts=0` +0.0860（5/144 赢），确认两档 +0.0860 /
+0.1242，预算轴 steps=400 三臂全训 +0.0974（6/144 赢）；Q1 FAIL、
Q2~Q5 PASS。该轴只给 sgc 调优机会、属**偏袒口径**，结果不用于任何反超宣称，
以轴 6 公平仲裁为准。

**轴 7：并行实现补齐与同算力再仲裁（2026-12-20）**：补上仓库一直宣称、
但 bench 里缺失的 **FFT 训练路径**——`sgc_fft_train=True` 把时不变 IIR 的
因果卷积分装成 2L 点真 FFT 频域乘（单 autograd 节点、Wirtinger 解析反向、
核 h 由 ρ 可微递推 ⇒ 梯度完整），并**对称地**给 mamba 补
`mamba_parallel_scan=True`（Hillis-Steele 对数深度 associative scan，
α_t 仍输入依赖 ⇒ LTV 不变）。两条路径与各自逐步实现**前向与梯度双重对偶**
（< 1e-12、官方 gradcheck PASS）。

**B6 实现机会对称、收益不对称，如实登记**：20 步探测下 SGC 的 **FFT**
路径因 Q=B·d=512 的大复数张量沿非连续轴变换而**更慢**（9.02 s vs 逐步
5.48 s），故不采用；mamba 的**并行 scan 更快**（1.47 s vs 2.21 s，
200 步档 8.38 s vs 22.44 s），故采用；transformer 已矩阵化。
即 SGC 的 FFT 训练优势需要 GPU/优化内核才能兑现，纯 numpy 下不成立。
**不采用**慢路径、也不把"补了 FFT 代码"当成加速证据。

据此重新探测（产物前固定）同算力步数 **sgc 200 / mamba 1799 /
transformer 1978**，重跑三臂各 8 档筛选、独立 seeds 3/4/5 全臂真训、
同步数与同算力两表全列出。R7 口径如实修正：mamba 并行 scan 改变浮点
结合律，逐窗读数 ~1e-15 级**非逐位**（bpc 逐位一致），故判据为容差对偶
max|Δ| < 1e-12 覆盖三臂 72 条，不宣称逐位同源。
判定与全部读数见 `docs/FASTPATH_ARBITRATION_REPORT.md`。

本轮**未改变主架构、未改默认旋钮**；`sgc_fft_train` 与
`mamba_parallel_scan` 默认 False，缺省逐位回到轴 6 基线。

**轴 7 实测判定：`DENIED`（如实登记）**：三臂各自最优档沿用轴 6（同一规则），
独立 seeds 3/4/5 全臂真训、两表全列出：

| 预算口径 | sgc | mamba | tf | sgc−mamba | sgc−tf |
|---|---|---|---|---|---|
| 同步数 200/200/200 | 3.5926 | 3.5333 | 3.9381 | +0.0593（15/144） | −0.3454 |
| **同算力** 200/1799/1978 | 3.5926 | 2.6857 | 2.9637 | **+0.9069**（0/144） | **+0.6289**（0/144） |

H1/H2 FAIL、H3/H4/H5 PASS。给 mamba 对称地补上并行 scan 后，它在同算力下
能跑 1799 步（此前 634 步），差距从 +0.5539 扩大到 **+0.9069**——
**实现机会对称、收益不对称**，不是偏袒修正能抹平的。
生成质量 H5 成立但同算力不占优：sgc hit3 0.2236 / top1 0.3147，
mamba 0.4347 / 0.4612、transformer 0.3367 / 0.4109。

**独立双重对偶实测**（`docs/FASTPATH_DUAL.json`，`DUAL_PASS`）：三臂各 2 配置
同 cfg/同 seed/200 步真训与轴 6 缓存逐项比较，bpc 差全为 0，
逐窗最大差 **8.88e-16**（mamba 并行 scan 改变浮点结合律、非逐位），
另含 sgc FFT 与 mamba scan 的前向/梯度双重对偶数值全 < 1e-12。
R7 主判据用这份独立实测，不用缓存副本自证。主架构与默认旋钮未改。

## 附：当前交付收口（整合层导航，2026-12-31）

> 本节是**追加导航**，不改写上方 §9 诚实边界、首屏机制对照数字与
> `DENIED` 主判据，也不与任何历史读数冲抵。

- **唯一活入口**：[`INTEGRATION/FINAL_DELIVERY.md`](INTEGRATION/FINAL_DELIVERY.md)
  —— 一套全面最优版本的核心读数、12 轮证据链表、复现命令与精确边界。
  总纲 [`INTEGRATION/OPTIMAL_VERSION.md`](INTEGRATION/OPTIMAL_VERSION.md)，
  机读版 [`INTEGRATION/OPTIMAL_STACK.json`](INTEGRATION/OPTIMAL_STACK.json)，
  最短路径 [`INTEGRATION/QUICK_START.md`](INTEGRATION/QUICK_START.md)。
- **验证目录单一入口**：[`research/sgc_validation/INDEX.md`](research/sgc_validation/INDEX.md)
  的「最终收口」段（当前 head 指向、证据入口表、清单背书方式）。
- **一条命令验收**：`python INTEGRATION/run_optimal_checks.py`
  （32 项：30 PASS / 2 SKIP / 0 FAIL）；只读自检
  `python INTEGRATION/verify_integration.py`；**云端实时复核**
  `GH_TOKEN=<带 repo 读权限的 token> python INTEGRATION/verify_integration.py --remote`
  （以远端 `main` 的 git tree 为信任根，全量逐位比对；
  也可用 `--tree <tree 快照.json>` 离线复核）。token 只从环境变量读取，不落盘。
- **CI 远端启用**：本机 CI 资产与 pytest 入口已就绪（8/8 静态自证），
  但当前 token 的 scopes 只有 `repo`、无 `workflow`；六组对照实验实证
  **Git Data API 也不能绕过**，见
  [`docs/CI_WORKFLOW_SCOPE_AUDIT.md`](docs/CI_WORKFLOW_SCOPE_AUDIT.md)。
  唯一剩余动作需用户使用带 `workflow` scope 的 token 完成；
  **不是本仓库内的未完成工程缺口**，验收台提示已按此如实表述。

判负结论 `DENIED`、`NOT_ALL_GATES`、`DIAGNOSTIC_NOT_ALL_GATES`、§35 U6、
`BEST_RECIPE` 10 项配方、200M/10h 真机 `NOT_EXECUTED` 全部原样保留；
机制对照台不作端到端梯度真训 LM 质量宣称；状态轴与单配置通吃均不宣称；
历史快照字段不回填，当前 head 一律由 `--remote` / `--tree` 机械复核。
