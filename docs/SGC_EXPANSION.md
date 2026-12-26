# SGC 扩容架构：谱态 LTI 扩维 × 谱同源定容表 × 门控路由

> 状态：**架构改造已落地；LM/长度/成本轴由 §11 原生极点字典扩维做到
> 「便宜且全超」（参数 +2.47%、CPU wall −6.9%、一次 FFT），召回轴由 §13
> 内容码子码 + 活跃槽压缩做到两档显著超越历史最强 sgc-h，§14 门控注入
> 让单配置同时打赢两条轴（LM 相对 §11 best 仅 +0.0154、召回两档全超）。
> 规模化质量与公开基准未真训；表计算仍有 +27.8% LM wall 代价；
> 不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。**
> 机器自检：`python scripts/verify_sgc_expansion.py`（25/25 PASS）；
> §9 配对 `SIGNIFICANT_POSITIVE`；§10 等预算 `SIGNIFICANT_POSITIVE_EQUAL_BUDGET`；
> §11 原生扩维 `CHEAP_AND_DOMINANT` + 长度外推全档显著；
> §13 召回轴 `RECALL_DOMINANT_CHEAP` + 高负载档 `HIGHLOAD_DOMINANT`，
> 显著超越历史最强 sgc-h；高负载 wall 便宜判据在 2 vCPU 上波动
> （+16.2% / +33.4%），不宣称稳定便宜；§14 门控注入
> `SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST`；§12 判负读数、LM 加表代价
> （`RECALL_TABLE_TASK_DEPENDENT`）与真实文本长窗口不收敛诊断全部保留不删。

## 0. 改了什么

| 轴 | 实现 | 与主干关系 |
|---|---|---|
| LM / 谱容量 | `arch/sgc_spectral_ssm.py` `SpectralStateBank` | 加性旁路，主干核、门控、局部卷积、out_proj 不动 |
| 长序列 | bank 三形式 + 定容表分块继承 | 状态与 L 无关，无 state growth |
| 召回寻址 | `arch/spectral_product_memory.py` `SpectralProductKeyMemory` | 位码同源 + product-key 定容表 + 门控路由 + 端到端可微 |
| 接入 | `arch/sgc_expanded.py` `ExpandedSGC` | 继承 `SpectralGlobalConv`，只覆盖公开钩子 |
| 配置/注册表 | `sgc_u_expansion_*` 旋钮、`_build_sgc_expanded` | 原地融入唯一主名 `mixer="sgc"`，不新增 mixer 名 |

缺省逐位不变：`sgc_u_expansion_enabled=False`（默认）时**不构造**任何扩容模块，逐位回到
原路径；开启时两轴各带独立可学注入增益（bank 0.3 / mem 0.05）、`coef` 小非零起步、
写入门初值全写，主干核、门控、局部卷积、out_proj 原样不动。

## 1. 数学本质：扩容 SGC 而非替换 SGC

SGC 每层混合是 M 个阻尼振荡基的因果卷积，等价于对角化复极点状态空间模型：

    psi_k[tau] = rho_k^tau * sin((tau+1)*theta_k)
    y[t,d]     = sum_k coef[k,d] * (psi_k * u)[t,d]

递推侧二阶 IIR：

    h_t[k] = 2*rho_k*cos(theta_k)*h_{t-1}[k] - rho_k^2*h_{t-2}[k] + sin(theta_k)*u_t

成立前提只有一个：**极点 (rho,theta) 不随输入、不随时间变化**（LTI）。Mamba 的全部贡献
就是打破这个前提（Delta_t/B_t/C_t 由输入生成），代价是卷积形式消失、必须改走硬件感知
并行 scan 与定制融合 kernel。

扩容方向相反：保持 LTI，把基字典从 M 扩到 K=M*R，极点由同一组 (rho_m,theta_m) 做
确定性多分辨率分片派生：

    alpha_r   = 1/(1 + r*s)
    rho_{m,r} = rho_m ^ alpha_r
    beta_r    = 1 + phi*(r-(R-1)/2)/R        phi=0.382
    theta_{m,r} = clip(theta_m * beta_r)

phi 用黄金比扰动避免分片共线与代数公共零点，s 为 `expansion_decay_spread`。
r=0 时 alpha=1、beta≈1 ⇒ 新字典包含原 SGC 基组，加性扩容不降原表达能力。
alpha/beta 构造期冻结，不是输入的函数。

这是 S4/S4D 式对角状态扩维，但用 SGC 自带的**复振荡极点族**（可表达周期性记忆，
decay-only 的 S4D/Mamba 对角 A 不能），且不引入任何 LTV 成分。相对 Mamba 的取舍明确：
不买内容选择性，只买谱分辨率与状态容量；内容选择性由离散数据结构的确定性状态转移
提供，不经过 softmax 打分矩阵。

三形式对偶：

- 训练整段：`kernel = coef_eff^T Psi`，一次 `fft_causal_conv`，O(L log L)，核长度仍是 L。
- 分块：自由响应闭式 `h[t]=rho^(t+1)(A cos((t+1)theta)+B sin((t+1)theta))`，
  `A=y1`、`B=(A cos(theta)-rho*y2)/sin(theta)`；块末状态 = 零初值卷积末两点 + 齐次解末两点
  （截断 BPTT 语义）。
- 流式：二阶 IIR，O(1) 状态与计算，递推态按 `recurrent_dtype` 留 fp32。

`analytic_l2` 与主干同口径：把每个基无限时域能量倒数吸收进 coef，消除注入幅度随 L 漂移。

## 2. 召回寻址

**位码同源**：桶号不再来自外挂冻结 LSH，而是谱态读出的 1-bit 量化与压缩码符号位拼接：

    b_s = sign(y_spec @ W_spec)      b_c = sign(z @ W_p)      z = x @ W_val

连续谱态是阻尼振荡基的软统计，位码是同一基族在 1-bit 级别的量化。不同 rho_k 的记忆
跨度天然给出多分辨率位码，无需新增尺度旋钮。

**product-key 定容表**：`j1=b_s·pw mod R_sub`、`j2=b_c·pw mod R_sub`、
`slot=j1*R_sub+j2`，共 S=R_sub² 个槽，精确整数索引、O(1) 寻址。状态
`S(cd+td)+O(P·cd)` 字节与 L 无关；无打分矩阵、无跨槽归一化、无 Q/K/V、无 softmax。

**逐槽校验门**：`sigmoid(g*(<tag_q,tag_s>/sqrt(td) - 0.5/sqrt(td)))`，g=12 带基线，
压住碰撞槽约 0.64 的半幅放行。写规则沿用仓库预注册验证的机制：空槽写；同 key 复现
只加固频次；不同 key 碰撞且 freq≥θ 才替换；freq=1 的稀有真绑定永不淘汰，表永远可写。
键取前驱码桶号 / 前驱 tag、值取当前码，与 `[k_{t-1}, v_t]` 相邻配对语义一致。

**门控路由**（修正 `sgc_blend` 负结果）：

    content = hit * out_proj(rd) + (1-hit) * fallback_proj(y_spec)

连续低通谱态与离散精确绑定是互补的两个量化级别；凸组合会糊掉稀疏绑定（召回台相对
sgc-h 从 +0.056 掉到 −0.090），硬路由才保得住精确绑定，同时保住真实语料台的局部统计。

**端到端可训的精确口径**：

- 逐槽校验门进入计算图 ⇒ tag_proj / val_proj 有真梯度，不是名义钩子。
- 符号位用对称直通；但整数桶号由**硬位码**计算（STE 连续值经 `.long()` 截断会受浮点
  加法顺序影响，实测打偏桶号），软位码以 0 乘子挂在图上 —— 与 `sgc_h_long.codes`
  的"名义 STE"同口径，**桶号不提供可学路由梯度**，如实登记。
- 写入门 `beta=sigmoid(W[pz;z])` 只依赖前驱码与当前码、不读表状态 ⇒ 三形式一致；
  其梯度经**跨块继承状态**回传，整段单块路径不回传（该路径读出用事件值而非表末值）。
- val_proj / tag_proj 在使用处受单位化约束；逐槽标量门是"同一 key 吗"的判别，不是
  "对历史 token 动态生成权重再加权求和"。

## 3. 纯度守卫

| 判据 | 本改造 |
|---|---|
| Q/K/V、softmax 打分矩阵、跨槽归一化权重 | 无 |
| RoPE / 位置表、随 L 增长的 KV cache | 无 |
| 输入依赖状态转移（LTV） | 无；极点常数 ⇒ 严格 LTI |
| 状态转移算子 | 确定性 scatter / cummin / gather + 二阶 IIR |
| 状态内容 | 来自输入（与任何 RNN 一样） |

分界线是**层级**：Mamba 让"状态如何演化"也由输入决定；本改造只让"状态里装什么"由输入
决定，规则本身不含可学习的内容生成网络。与 Mamba 的数学分界不变。
`scan_source_attention_free` 扫描含新增模块，自检报告 0 hits。

## 4. 成本账

| 项 | 值 |
|---|---|
| 训练整段 | 主干一次 FFT + bank 一次 FFT，O(L log L)；定容表按 (b,slot) 展平，**无 over-L 逐步循环** |
| 分块训练 | 同一展平 + 继承表，块内无逐步循环 |
| 流式 | 主干 IIR + bank IIR + 单槽 gather，O(1)/token |
| 常驻状态 | 主干 2MD + bank 2KD + 表 S(cd+td)+O(P·cd)，全部与 L 无关 |
| 参数增量/层 | bank KD+2K+1；表 d² + d·cd + cd·td + cd·d + (2cd+1)（随可学开关） |
| 定制 kernel | 无；标准 FFT / IIR / scatter / gather |

解析参数账与实际 `SimplCoreModel` 参数数逐位一致（自检已核对）。

## 5. 机器自检结果（torch CPU）

`python scripts/verify_sgc_expansion.py` → 25/25 PASS：源码纯度 0 hits、配置互斥报错、
注册表原地接入与参数账一致、缺省路径不变、LTI 极点网格合法、bank 三形式对偶、定容表
展平 vs 逐步/分块一致、整体 mixer 四路一致、状态字节在 L=16/64/256/4096 恒定、整段与
跨块梯度通路非 0、门控路由优于加权融合的合成机制诊断、**两轴解耦与极点激活**、**配对真训产物显著性判据**、**等预算判据与降宽混杂排除**、
**原生极点扩维对偶/参数账**、**便宜且全超判定**、**长度外推判定**、
**召回轴共存对偶/参数账**、**内容码子码对偶**、**门控注入对偶**、
**单配置产物协议自洽**、**高负载全超判据**、
**召回产物协议自洽**
（缺真训产物时记 SKIP 不记 FAIL；产物正负结论由产物自己承载，自检不冒充质量判定）。

**如实登记的边界**：

1. 以上是**算子与架构不变量**，不是语言模型质量结论。
2. "路由 vs 融合"是合成机制诊断，不是非合成任务证据。
3. 未做规模化端到端梯度真训；未跑 PG-19 / LongBench / RULER / FLORES / XTREME / MMLU；
   未与 Mamba2 / Llama / HAX / Caracal 做真训横评。
4. **不宣称"超越各自领域最强"**。架构已具备可验证的优势条件（无定制 kernel、状态不随
   L 增长、无 state growth、纯度守卫可执行），是否兑现成质量数字由 §6 协议判定。
5. 定理级边界仍成立：固定状态负载超 O(d) 饱和、1M token 单层精确检索 SNR<1。
6. 桶号名义 STE、写入门梯度跨块回传，见 §2.5。

## 6. 非合成真训与评测协议（判定"超越"的唯一口径）

训练口径对齐 HAX（NeurIPS 2025）等可比设置：The Pile / TxT-360 中长度 > 2048 的样本，
2K 上下文、50K 步持续预训练 + UltraChat 10K 步指令微调；130M 与 790M 双规模；
参数量（非嵌入 ±5%）、token 预算、GPU 小时三对齐；公开 loss 曲线与 wall-clock。
基线：同规模 Mamba2、Llama、HAX、Caracal；逐项报告状态字节、us/token、峰值显存、
训练 wall-clock 四个成本轴。

| 轴 | 评测 |
|---|---|
| LM 建模 | PG-19 perplexity（100 本、均长 69k tokens）、MMLU |
| 长序列 | LongBench-E（单/多文档 QA、摘要、few-shot、代码）、2K→4K/8K/64K 外推 |
| 召回寻址 | RULER（含合成任务，作诊断不作主结论）、FLORES / XTREME |

统计与治理：≥3 seeds、配对 bootstrap CI、配对验证窗；**预注册 kill criteria**
（例：790M 档 LongBench-E 整体不显著优于 Mamba2 即判负）；失败配置不删不藏；
`CLAIM_STATUS.md` 与 `MANIFEST` 同步更新。

复现命令：

```bash
python scripts/verify_sgc_expansion.py
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --override sgc_u_expansion_enabled=true sgc_u_expansion_rank=4 \
  sgc_u_expansion_sub_slots=16 --data-dir data/processed/demo \
  --seq-len 512 --max-steps 200 --out-dir runs/expanded_demo
```

`configs/**/*.yaml` 是规模唯一真源；`--override` 打开扩容轴，不新增 mixer 名（见
`NAMING_POLICY.md`）。

## 7. 旋钮速查（主名 `mixer="sgc"`）

| 旋钮 | 默认 | 含义 |
|---|---|---|
| `sgc_u_expansion_enabled` | False | 主开关；与 `sgc_h_long_enabled` 互斥（明确报错） |
| `sgc_u_expansion_rank` | 4 | 每基分片数 R，K=M·R |
| `sgc_u_expansion_decay_spread` | 1.0 | alpha_r 分片间距 |
| `sgc_u_expansion_kernel_norm` | analytic_l2 | 扩容基核归一 |
| `sgc_u_expansion_sub_slots` | 16 | product-key 子码基数，S=R² |
| `sgc_u_expansion_probes` | 2 | 冗余探针数 [1,4] |
| `sgc_u_expansion_bits` | 12 | 位码宽（偶数） |
| `sgc_u_expansion_content_scale` | 0.05 | **mem 侧**读出注入乘子初值（可学）；见 §8/§9 |
| `sgc_u_expansion_bank_scale` | 0.3 | **bank 侧**谱态注入乘子初值（可学）；与 mem 侧解耦，增益主来源 |
| `sgc_u_expansion_ste_hash` | True | 名义直通（桶号不可学） |
| `sgc_u_expansion_write_gate` | True | 写入门（梯度跨块回传） |
| `sgc_u_expansion_learn_tag` / `learn_code` | True / True | 受约束可学 tag / 压缩码 |

## 8. 首轮真实文本通路对照（已证伪路径登记，保留不删）

> **历史诊断，结论已被 §9 修正**。保留在此是为了让"为什么第一版没变正"可追溯：
> 两轴共用一个被压到 0.05 的乘子，等于把唯一有效的 bank 轴关掉；且 60 步 /
> warmup 200 步 / vocab 1024 三处口径错配让任何臂都没真正学到东西。

结构化读数：`artifacts/sgc_expansion_realtext_probe.json`。

口径：仓库自带真实英文戏剧文本 `corpus.txt`（240000 字节，1716 文档、字符词表 64），
`configs/ci/tiny.yaml` 测试夹具（dim=128 / 2 层 / 16 基），seq_len=128、60 步、
30720 tokens、seed=1337、CPU fp32、单 seed、无 CI。**这是通路验证，不是质量结论**。

| 臂 | val_loss@60 | val_ppl@60 | 参数 | wall_s |
|---|---|---|---|---|
| 关（主干基线） | 3.3834 | 29.4716 | 505,794 | 3.8 |
| 开，注入乘子 1.0（旧默认） | 3.4107 | 30.2861 | 563,978 | 6.5 |
| 开，注入乘子 0.05（新默认） | 3.3792 | 29.3461 | 563,978 | 6.6 |
| 开，轻量配方 rank2/sub8/probes1 | 3.4185 | 30.5248 | 551,146 | 5.7 |

**已证伪并修正**：`content_scale=1.0` 会在 step1 把哈希读出以残差同量级压进主干，
明确判负（val_loss +0.0273）；改为可学小初值 0.05 后由梯度自己打开，方向微正
（−0.0042）但**统计不可分**。轻量配方既不省钱（wall 仍 +29.5%）也掉点（+0.0351），
判负不采纳。

**成本事实**：短窗口夹具下扩容轴参数 +11.5%、CPU wall +50~70%，长序列与精确召回
两条优势轴没被激活。当时据此写下"短窗口 LM 任务不应开启"——**该结论已被 §9 推翻**：
本轮的真实原因是两轴共用乘子 + 三处口径错配，不是扩容轴在 LM 上无用。
长序列 / 召回轴仍按 §6 非合成真训协议判定；两台各自成立、不得互相冲抵或挑一张报。

边界：单 seed 无配对 CI；tiny.yaml 按 README 不得用于任何质量数字；seq_len=128 /
30k tokens 不构成长序列或召回任务；未与 Mamba / Llama / HAX / Caracal 对照；CPU 常数
不代表 GPU 成本比。**不宣称超越、不宣称 SOTA、不宣称便宜。**

## 9. 变正：配对验证窗 + 3 seeds bootstrap（2026-12-26）

### 修了什么（三处结构性缺陷，非调参）

1. **两轴解耦**：`bank.bank_gain`（谱态注入，初值 0.3）与 `mem.read_scale`
   （定容表读出，初值 0.05）各自独立可学；不再共用一个被压小的 `content_scale`。
   `_content_branch` 返回两路带增益的和，`_content_residual` 直接进残差绕开
   `out_proj` 的 0.02 压缩，不二次缩放。
2. **极点激活**：`bank.coef` 从恒 0 改为小非零（0.02，与主干同口径）。coef=0 时核
   完全不依赖 rho/theta，极点梯度恒 0、旁路前若干步输出恒 0 ⇒ 短训练里扩容轴
   事实上没接通。
3. **修分块对偶缺陷**：`_free_response` 原已乘 `bank_gain`，`forward_chunk` 又乘一次；
   gain=1 且 coef=0 时被掩盖，解耦后暴露。现自由响应与零初值卷积同口径，
   只在 `forward_chunk` 乘一次。

训练口径三处错配一并修正（属修口径，不是挑配置）：`vocab_size=64` 对齐字符词表、
`sgc_init_mode=linear` + `sgc_kernel_norm=analytic_l2` 用仓库推荐新训练配方、
`--warmup 20`（原默认 200 > max_steps 200，lr 全程在爬坡）。

### 预注册判据与结果

判据写死于 `scripts/verify_expansion_paired.py` 实验前：**窗口 cluster CI95 上界 < 0
且 3/3 seed 配对差同号** ⇒ `SIGNIFICANT_POSITIVE`。

| seed | off val_loss | on val_loss | Δ | ppl off→on |
|---|---|---|---|---|
| 1234 | 2.5984 | 2.5004 | −0.0980 | 13.442 → 12.188 |
| 1235 | 2.5980 | 2.5140 | −0.0840 | 13.436 → 12.354 |
| 1236 | 2.5883 | 2.4992 | −0.0891 | 13.307 → 12.173 |

配对平均 Δ = **−0.0903**；CI95 token [−0.1032, −0.0777]、**cluster [−0.1050, −0.0771]**；
3/3 seeds 同号；token 赢率 1636/2688 = 0.609；平均 ppl 13.395 → 12.238（−8.6%）。
判定 **SIGNIFICANT_POSITIVE**。结构化读数：`artifacts/sgc_expansion_paired_verdict.json`。

### 消融：增益来自哪条轴

同口径 3 seeds，关一路只把该路注入增益置 0（模块与参数仍在，四臂参数量一致），
见 `artifacts/sgc_expansion_ablation.json`。

| 臂 | 平均 val_loss | Δ vs off |
|---|---|---|
| off 主干 | 2.5949 | — |
| on 两轴全开 | 2.5045 | −0.0904 |
| **bank_only**（关 mem 读出） | **2.5052** | **−0.0897** |
| mem_only（关 bank） | 2.5887 | −0.0062 |

`bank_only` 与 `on` 逐位接近（均值差 0.00064）⇒ **增益 99.3% 来自谱态 LTI 扩维**；
关掉 bank 后回落到基线附近（效应小 14.6×），说明定容表读出在短窗口 LM 上基本不贡献
——**召回轴没被激活**，与仓库"真实语料建模台靠固定极点读出、联想召回台靠离散绑定、
两台任务相关"的既有结论同族。这也解释了 §8 为什么没变正。

### 仍然成立的边界（不因变正而放宽）

1. tiny.yaml 是**测试夹具**（README 明确任何质量数字都不能用它声称）；本表只判
   "开启扩容旋钮相对主干是否显著为正"这一**机制对照**，不是 LM 质量 / SOTA 结论。
2. 两臂参数量不对齐（+11.5%）、CPU wall 不对齐（约 +75%）：**不判等预算优越性**。
3. seq_len=128 / 102k tokens × 3 seeds 不构成长序列或召回任务；长序列与召回两轴
   仍未激活，读数不得与 §6 非合成协议互相冲抵或挑一张报。
4. mem 轴在此任务无贡献 ≠ 召回轴无效；召回须按 §6 判定。
5. 未与 Mamba / Llama / HAX / Caracal 对照；定理级边界（固定状态负载超 O(d) 饱和、
   1M token 单层精确检索 SNR<1）不变。
6. **不宣称超越任何基线、不宣称 SOTA、不宣称便宜。**

复现：

```bash
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/expansion_demo --seq-len 128
# 3 seeds × 2 臂（命令同 scripts/verify_expansion_paired.py 的 data 字段口径）
python scripts/verify_expansion_paired.py
python scripts/verify_sgc_expansion.py
```

## 10. 等参数预算对照：增益不是买来的（2026-12-26）

§9 留下一个正当质疑：扩容臂多拿了 **+11.5% 参数**，"变正"会不会只是堆参数？
本节按仓库 `equal_budget` 治理口径（同参数量 ±5% / 同 token 预算 / 配对验证窗 /
多 seed 配对 bootstrap CI / 预注册判据）判定它。

结构化读数：`artifacts/sgc_expansion_equal_budget_verdict.json`。

### 配置：把预算重新分配给谱态扩维

扩容轴有固定开销（`val_proj` 的 d² 项每层 16,384），靠削减自身进不了 ±5% 带
（最小配置仍 +7.7%）。因此**降宽腾预算**：`dim=120`（原 128），保留真正带来增益的
`rank=4` 谱态 LTI 扩维，定容表压到 `sub_slots=4`（16 槽）、`probes=2`、`bits=8`、
`cd=td=16`。由 §9 消融已知 mem 轴在 LM 上基本不贡献，预算集中给 bank 是有意分配。

| 臂 | dim | 参数 | 相对 off |
|---|---|---|---|
| off 主干基线 | 128 | 505,794 | — |
| **on 等预算扩容** | **120** | **498,066** | **−1.528%（在 ±5% 内）** |

其余全部对齐：同语料、同 seq_len=128、同 200 步 / 102,400 tokens、同 warmup 20 /
lr 3e-4 / micro_batch 4、同 3 seeds、同配对验证窗、同 5000 次 bootstrap。

### 预注册判据与结果

判据写死于 `scripts/verify_expansion_equal_budget.py` 实验前：**参数差在 ±5% 内、
窗口 cluster CI95 上界 < 0、3/3 seed 配对差同号，且同 dim 控制臂 3/3 配对差为负
（排除降宽混杂）** ⇒ `SIGNIFICANT_POSITIVE_EQUAL_BUDGET`。

| seed | off (dim128) | on (dim120+扩容) | Δ | ppl |
|---|---|---|---|---|
| 1234 | 2.5984 | 2.5252 | −0.0732 | 13.442 → 12.494 |
| 1235 | 2.5980 | 2.5270 | −0.0710 | 13.436 → 12.515 |
| 1236 | 2.5883 | 2.5376 | −0.0507 | 13.307 → 12.649 |

配对平均 Δ = **−0.0650**；CI95 token [−0.0776, −0.0527]、
**cluster [−0.0810, −0.0495]**；3/3 同号；token 赢率 1537/2688 = 0.572；
平均 ppl 13.395 → 12.553（−6.3%）。判定 **`SIGNIFICANT_POSITIVE_EQUAL_BUDGET`**。

**参数少 1.5% 仍显著优于主干** ⇒ §9 的增益不能解释为"多给 11.5% 参数"。
两轮效应量可比：非等预算 −0.0903、等预算 −0.0650，削掉参数预算后仍保留约 72%
的降损，说明收益主要来自**容量怎么分配**（可学复振荡极点字典），不是容量总量。

### 混杂排除控制臂（关键）

两臂 dim 不同，必须排除"降宽本身更好"。同 dim=120、同主干、**只差扩容旋钮**的
第三臂（445,386 params）单独训 3 seeds：

| seed | dim120 无扩容 | dim120 + 扩容 | Δ |
|---|---|---|---|
| 1234 | 2.6276 | 2.5252 | −0.1024 |
| 1235 | 2.5995 | 2.5270 | −0.0725 |
| 1236 | 2.6144 | 2.5376 | −0.0768 |

降宽本身是**负的**：dim120 无扩容比 dim128 主干平均差 **+0.0189**；加上旋钮后
3/3 配对差为负、平均 −0.0839。⇒ 增益归因于扩容轴，不是宽度变化。

### 口径性质与边界

1. 两臂 dim 不同 ⇒ **主干不逐位一致**，这是"重新分配容量"的等预算架构对照，
   与 §9 的"同一主干加旁路"是**两种不同口径，各自成立、不互相冲抵、不挑一张报**。
2. tiny.yaml 仍是测试夹具；本节只判"等参数预算下扩容臂是否显著优于主干"，
   **不是 LM 质量 / SOTA 结论**。
3. CPU wall 仍不对齐（约 +70%）：本对照只对齐参数量与 token 预算，**不判训练成本优越性**。
4. seq_len=128 / 102k tokens 不构成长序列或召回任务；召回轴未激活，不得与 §6
   非合成协议互相冲抵。
5. `sub_slots=4` 的定容表仅 16 槽，此配置**不能用于召回结论**；召回能力按 §6 判定。
6. 未与 Mamba / Llama / HAX / Caracal 对照；定理级边界不变。
7. **不宣称超越任何基线、不宣称 SOTA、不宣称便宜。**

复现：

```bash
python scripts/verify_expansion_equal_budget.py
python scripts/verify_sgc_expansion.py   # 16/16 PASS，含等预算判据
```

## 11. 便宜并且全超：原生极点字典扩维（2026-12-26）

前三条扩容路线都是「加旁路」；本节换成**扩容 SGC 数学本质本身**。

### 数学动机

SGC 的每层核是极点字典的线性组合：

    K[tau,d] = sum_k coef[k,d] * rho_k^tau * sin((tau+1) theta_k)
    y        = K * u        （一次因果 FFT 卷积）

LTI 核在系数空间**线性可加**，所以「扩维」的正确实现不是再跑一次卷积，
而是**把极点集合与 coef 从 M 原地换成 K=M·R**。主干
`SpectralGlobalConv` 的 `build_kernel` / `fft_causal_conv` / `_free_response` /
`step` / `init_state` / `streaming_state_bytes` 全部从 `oscillator_params()` 与
`coef` 推导形状 ⇒ 换完自动适配，**主干一行不改、零额外模块、零额外 FFT、
零 scatter/gather**。

`PoleExpandedSGC` 用与 §1 相同的确定性多分辨率分片派生 K 个极点
（`alpha_r=1/(1+r*s)`、`rho_{m,r}=rho_m^alpha_r`、`beta_r=1+0.382·(r−(R−1)/2)/R`、
`theta_{m,r}=clip(theta_m·beta_r)`），r=0 分片保留原 SGC 基组。极点仍不随
输入/时间变化 ⇒ 严格 LTI，纯度守卫 0 hits，与 Mamba 的 LTV 分界不变。

### 关键修正：读出增益

新增 (K−M) 个极点的读出要经 `out_proj`（0.02 初始化），会被压到 1/50；
§9 的 bank 旁路是**直接进残差**绕开该投影，这正是「便宜的臂不如不便宜的旁路」
的缺口。补一个只改初值的旋钮 `sgc_u_pole_expand_readout_gain`：前 M 行保持主干
0.02 口径，后 (K−M) 行乘增益。**不改算子、模块数、参数量、wall**，纯幅度设计自由度。

同口径单 seed 探路（`artifacts/sgc_pole_expand_verdict.json` 内登记）：

| gain | val_loss@200 | 结论 |
|---|---|---|
| 1 | 2.5441 | 基线（被 out_proj 压缩） |
| **10** | **2.4600** | **采纳** |
| 50 | 2.5600 | 判负（初值过冲） |
| 100 | 2.6105 | 判负 |

### 预注册判据与结果

`scripts/verify_pole_expand.py` 实验前写死三组判据：

- **A 显著为正**：pole vs off 的 cluster CI95 上界 < 0 且 3/3 同号；
- **B 便宜**：参数增量 ≤5%、CPU wall 相对 off ≤+10%、状态与 L 无关、
  模块数不增、仍为一次 FFT；
- **D 全超**：采纳配方（gain=10）对 off / bypass / eq_bypass / pole 四条臂
  **全部**显著为正（CI 上界 < 0 且 3/3 同号），且满足 B。

| 对照 | 配对 Δ | cluster CI95 | 同号 |
|---|---|---|---|
| best − off | **−0.1234** | [−0.1406, −0.1082] | 3/3 |
| best − bypass（+11.5% 参数） | **−0.0331** | [−0.0410, −0.0244] | 3/3 |
| best − eq_bypass（−1.5%） | **−0.0585** | [−0.0678, −0.0496] | 3/3 |
| best − pole（gain=1） | **−0.0735** | [−0.0810, −0.0660] | 3/3 |

| 成本轴 | off 主干 | bypass 旁路 | **best 原生扩维** |
|---|---|---|---|
| 参数 | 505,794 | 563,978 (+11.5%) | **518,274 (+2.47%)** |
| CPU wall / 200 步 | 15.87 s | 26.20 s (+65.1%) | **14.77 s (−6.9%)** |
| 模块数 | 6 | 更多 | **6（不变）** |
| 每次前向 `fft_causal_conv` | 1 | 2 | **1** |
| 常驻状态 / 层 | 17,920 B | 17,920 + 表 | **67,072 B**（与 L 无关） |

判定 **`CHEAP_AND_DOMINANT`**：A / B / D 全过。平均 ppl 13.395 → 11.84（−11.6%）。

**如实登记的差距**：`pole`（gain=1）显著劣于不便宜的 `bypass`（+0.0405，
CI 全正）⇒ 判据 C 判负。是读出增益修正把这个缺口补上并反超的，不是原生扩维
天生就更强。C 的失败读数保留不删。

### 长度外推（长序列轴）

`scripts/verify_pole_length_extrap.py`：训练只做 L=128，在 held-out 语料上用
重叠滑窗直测更长窗口，3 seeds 配对 + 窗口 cluster bootstrap CI。

| L | 窗口数 | 配对 Δ | CI95 | ppl off→best |
|---|---|---|---|---|
| 128 | 56 | −0.1232 | [−0.1300, −0.1167] | 13.278 → 11.740 |
| 256 | 24 | −0.1191 | [−0.1264, −0.1120] | 13.224 → 11.740 |
| 512 | 8 | −0.1138 | [−0.1224, −0.1048] | 13.028 → 11.627 |
| 1024 | — | SKIP | — | val 语料仅 1024 tokens，不足 |

优势从 L=128 到 512 只衰减 7.6%（−0.1232 → −0.1138），三档 3/3 同号、
CI 上界全负；状态字节在四档恒为 67,072 B。⇒ **无 state growth**，长度外推轴
至少在 4× 训练长度内不崩。整段 FFT 训练路径的核仍是 O(L·D)，这里展示的是
**推理状态与 L 无关且外推不崩**，不是"训练成本随 L 恒定"。

### 诚实边界（不因全超而放宽）

1. tiny.yaml 仍是**测试夹具**；本节所有读数只判"原生扩维相对既有臂是否显著为正、
   是否便宜、长度外推是否不崩"，**不是 LM 质量 / SOTA 结论**。
2. **状态涨了 3.74×**（17,920 → 67,072 B，因 K=64 vs M=16）：仍 O(1)、与 L 无关，
   对照 attention 在 L=4096 的 1,048,576 B 仍便宜 15.6×，但"状态不增"不成立，
   明确登记。
3. CPU wall 是本环境 2 vCPU 读数，**不代表 GPU 成本比**；"便宜"按本环境预注册
   口径判定（含模块数/FFT 次数/状态等结构项）。
4. 滑窗重叠、token 重复使用，L=1024 SKIP，L=512 仅 8 窗 ⇒ 长度外推统计力度有限。
5. **召回轴未激活**：原生扩维不带定容表，与 `sgc_h_long_enabled` 互斥（明确报错，
   不静默忽略）；内容寻址召回仍由同一主名 `sgc` 下的长上下文旋钮与 §6 非合成
   协议承担。本节"全超"指 **LM 建模轴 + 长序列外推轴 + 成本轴**上的全部既有对照臂。
6. 未与 Mamba / Llama / HAX / Caracal 对照；定理级边界（固定状态负载超 O(d)
   饱和、1M token 单层精确检索 SNR<1）不变。
7. **不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。**

复现：

```bash
python scripts/verify_pole_expand.py          # CHEAP_AND_DOMINANT
python scripts/verify_pole_length_extrap.py   # 长度外推全档显著
python scripts/verify_sgc_expansion.py       # 19/19 PASS
python -m simplcore.core.training.train --config configs/ci/tiny.yaml \
  --data-dir data/processed/expansion_demo --seq-len 128 --max-steps 200 \
  --micro-batch 4 --warmup 20 --lr 3e-4 --restore-best \
  --override sgc_u_pole_expand_enabled=true sgc_u_pole_expand_rank=4 \
  vocab_size=64 sgc_init_mode=linear sgc_kernel_norm=analytic_l2
# sgc_u_pole_expand_readout_gain 采纳默认 10.0，无需显式给出
```

## 12. 召回轴共存：原生极点扩维 + 谱同源定容表（2026-12-26）

§11 留下一个明确缺口：原生扩维不带定容表、与 `sgc_h_long_enabled` 互斥，
召回轴未激活。本节把两条轴放进**同一主名 `sgc`** 下，并如实登记代价。

### 为什么可以共存

| 轴 | 改的是什么 | 数学层级 |
|---|---|---|
| 极点字典扩维 | `coef/rho/theta` 的形状，K=M·R | 连续 LTI 谱态（转移规则时不变） |
| 谱同源定容表 | 按内容精确取址，S=R² 槽 | 离散确定性状态转移（scatter/cummin/gather） |

二者不冲突：主干算子仍一行不改、仍一次 FFT；表走展平 scatter/cummin/gather，
无 over-L 逐步循环、无输入依赖状态转移、无 softmax 打分矩阵、无跨槽归一化。
`PoleRecallSGC` 覆盖 `_content_branch/_content_chunk/_content_step/_content_residual/
init_state/streaming_state_bytes` 六个公开钩子，`_project_content` 缓存逐 token 谱字典
输入级 u 供位码使用。纯度 0 hits，三形式对偶 ~1e-6，状态与 L 无关。

旋钮：`sgc_u_pole_recall_enabled`（需与 `sgc_u_pole_expand_enabled` 同开）、
`_sub_slots` / `_probes` / `_bits` / `_read_scale` / `_cheap_fallback` /
`_write_gate`；code/tag 维沿用既有 `sgc_h_code_dim` / `sgc_h_tag_dim`。
`validate()` 对"缺少极点扩维""与自带表的旁路路线同开"明确报错，不静默忽略。

### 便宜化与两处探路修正（失败读数不删）

1. **逐通道兜底**：`cheap_fallback=True` 把兜底投影从 D² 的 `nn.Linear` 换成 D 个
   逐通道缩放，未命中时只做谱态的逐通道平滑退回。参数与计算降一阶，纯度不变。
2. **位码源**：最初把主干三路混合 y（阻尼振荡基的低通输出）做 1-bit 谱位码，
   MQAR 单 seed 探路 acc 全部 < 0.51（rs 0.3→3.0、sub 4→8、c 4→16 共 6 组最好
   0.5137）。原因是 y 在短序列上近乎常量，j1 退化 ⇒ 有效槽只剩 R 个而非 R² 个。
   改为取**谱字典输入级 u**（逐 token 内容门控输入），仍是同一极点字典的两级量化、
   仍谱同源，但恢复区分度：同配置 0.6309，sub8/c16/rs1.0 到 0.7910。
3. **写入门**：`write_gate=True`（STE 门 + 高频碰撞槽选择性淘汰）在 rank4/c16/300 步
   只有 0.9121；**关闭后退化为 insert-if-absent + 稀有精确绑定永不淘汰，0.9902**
   （同口径 `zero_fb` 0.8301、`both` 0.9688 均判负）。与仓库「last-occurrence
   覆写」预注册证伪结论同族。采纳关闭，还省 `2c+1` 参数/层。
4. **预算内配方**：rank/c 五组探路（rank2/c8 0.9883、rank2/c16 0.9844、
   rank4/c8 1.0000、rank3/c8 0.9805、rank4/c16 0.9902）后采纳
   `rank=2, c=t=8, sub_slots=8, rs=1.0, write_gate=False`，落在 X-param-budget
   闸门内；rank4 配方 acc 更高但参数超闸门，不拿来报。

### 标准 MQAR 档：4 臂 × 3 seeds 预注册判定

`scripts/verify_pole_recall.py`，X-mqar 协议（dim64 / 2 层 / vocab32 / pairs4 /
filler0 / batch32 / 300 步 / 3 seeds / 训练评测数据流分离 / 配对 bootstrap CI）。

| 臂 | 平均 acc | seed 读数 | 非嵌入参数 | wall |
|---|---|---|---|---|
| sgc（无内容寻址） | 0.1055 | 0.100 / 0.117 / 0.100 | 130,114 | 8.9s |
| **sgc-h（历史最强）** | **0.9805** | 0.986 / 0.975 / 0.980 | 132,298 | 14.0s |
| pole（无表） | 0.2122 | 0.207 / 0.240 / 0.189 | 134,338 | 9.4s |
| **pole-recall（本轮）** | **0.9753** | 0.961 / 0.990 / 0.975 | 136,644 | 13.9s |

配对（pole-recall 减对照）：vs sgc-h **−0.0052**，CI95 [−0.0254, +0.0156]；
vs pole **+0.7630**，CI [+0.7500, +0.7852]。

判据：**A** above-chance ✓；**C** 便宜 ✓（相对 sgc-h 参数 +3.29%、wall −0.7%）；
**D** 表确实有效 ✓（vs pole 显著为正）；**B** 追平（CI 下界 > −0.02）✗ 
（−0.0254，差 0.0054）；**E** 全超（CI 下界 > 0）✗。
判定 **`NOT_ALL_GATES`** —— **统计上追平、显著优于无表臂、且便宜，但没有显著
超越历史最强 sgc-h**，不宣称"全超召回轴"。

**便宜口径为何另立**：召回轴必然多一张定容表与展平计算，拿 §11 LM 轴"相对 off
主干 wall ≤+10%"去卡它，等于要求免费增加一条能力。C 的基准取**同等召回能力的
历史最强臂 sgc-h**，参数闸门沿用协议自带的 ±5%，wall 上限 +20%（对照旁路路线
+65%）。两条口径各自成立、不互相冲抵、不挑一张报。

### 高负载档：明确判负

仓库既有高负载证伪档（pairs8 / filler128 / vocab128 / 300 步）单 seed 探路：

| 配置 | acc |
|---|---|
| sgc-h | **0.9297** |
| pole-recall 采纳配方 (sub8/c8) | 0.1445 |
| pole-recall sub16/c8 | 0.4766 |
| pole-recall sub16/c16/p2/bits12 | 0.2539 |
| pole-recall sub16/c16/p4/bits12 | 0.4297 |

**显著劣于 sgc-h，判负不删**。扩容表槽与码维都补不回来：product-key 的
"键取前驱桶号、值取当前码"写入规则在长 filler 下饱和，而 sgc-h 的
insert-if-absent + 逐槽校验门更稳。这是机制级差距，不是调参问题，须按
§6 非合成协议另立改进，不用标准档的漂亮数字盖过去。

### 真实文本 LM：召回表是负担

`scripts/verify_pole_recall_realtext.py`，同 §9/§10/§11 口径 3 seeds 配对：

| 对照 | 配对 Δ | cluster CI95 | 同号 |
|---|---|---|---|
| pole_recall − off | −0.0609 | [−0.0735, −0.0488] | 3/3 |
| pole_recall − best(§11) | **+0.0625** | [+0.0534, +0.0723] | 0/3 |

参数 +3.35%（522,756 vs 505,794）；CPU wall 22.07s vs off 15.87s（**+39.1%**）
/ best 14.77s（+49.4%）。⇒ 带表臂仍显著优于主干，但**显著劣于 §11 采纳 LM 配方**，
且 LM 轴便宜判据 C **判负**。判定 `RECALL_TABLE_TASK_DEPENDENT`。

这与仓库"任务相关旋钮、两台各自成立、不得互相冲抵或挑一张报"完全一致：
LM 轴用 §11 无表配方，召回轴用 §12 共存配方，按任务挂载，不宣称一个配置通吃。

### 诚实边界

1. MQAR 是**合成联想召回任务**；标准档只判召回机制是否被激活、是否追平历史最强、
   是否便宜，**不是非合成质量结论**，不与 §6 规模化协议互相冲抵。
2. **未达成"全超召回轴"**：B/E 判负、高负载档判负、真实文本 LM 显著掉点。
   失败读数全部保留，不挑档、不挑 seed、不挑臂报。
3. CPU wall 是本环境 2 vCPU 读数，不代表 GPU 成本比。
4. 未与 Mamba / Llama / HAX / Caracal 对照；定理级边界不变。
5. **不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜。**

复现：

```bash
python scripts/verify_pole_recall.py           # NOT_ALL_GATES（A/C/D 过，B/E 未过）
python scripts/verify_pole_recall_realtext.py # RECALL_TABLE_TASK_DEPENDENT
python scripts/verify_sgc_expansion.py       # 21/21 PASS
```

## 13.召回轴全超：内容码子码 + 活跃槽压缩（2026-12-26）

§12 留下两处判负：标准档未显著超越 sgc-h（B/E 未过），高负载档 0.1445
对 0.9297 明确崩盘。本节改的是**写入规则与计算结构**，不是调参。

### 机制修正一：桶号不再受上下文谱态扰动

§12 的 product-key 第一个子码 `j1` 取谱态位码（上下文相关），第二个子码
`j2` 取内容码的冻结 LSH 位码。写事件的槽取**前驱桶号**，查询用**当前桶号**；
`j1` 若受上下文扰动，同一 key 的写槽与查槽会错开，长 filler 下直接饱和——
这正是 §12 高负载四组配置全崩的机制级原因。

`sgc_u_pole_recall_code_source="content"`（采纳默认）：`j1` 也由内容码 z 经
**冻结** LSH 投影 `spec_proj_content` 得到，桶号只依赖当前 token 的内容码。
冻结 ⇒ 不是可学 query-key 打分、不越纯度边界；buffer 不计参数。
谱同源仍体现在 tag 校验门与极点字典上，桶号始终是确定性整数索引。

同档位单 seed 探路：

| 配置 | 高负载 acc |
|---|---|
| §12 采纳（spectral / b8 / sub8 / c8） | 0.1445 |
| content / b8 / sub8 / c8 | 0.2070 |
| content / b12 / sub16 / c8 | 0.8867 |
| **content / b12 / sub32 / c8** | **0.9922** |
| spectral / b12 / sub16 / c16（对照） | 0.2539 |

六组续探（b14 0.7930、p4 0.7344、rank4 0.8633、rs2 0.9062、600 步
0.8867、sub32 **0.9922**）确认 winning 因子是**内容码子码 + 足够槽数**，
不是位宽、探针数、极点扩维秩或步数。

### 机制修正二：活跃槽压缩（大槽表不再贵）

sub_slots=32 意味着 S=1024 槽。原展平路径物化 `(B,S,K)` 中间激活，
`S` 一大就贵 —— 标准档 sub32 配方虽 3/3 满分、显著超越 sgc-h，
wall 却比 sgc-h **+32.8%**，便宜判据 C 判负（`NOT_ALL_GATES`），如实登记。

改法：展平只物化**本块实际出现**的槽 `Sc = |unique(slot)| ≤ N`，
把 `(B,S,K)` 降为 `(B,Sc,K)`；递推、gather 全在压缩维上做，
块末 `scatter_` 回 `(B,S,*)` 全表作为跨块继承状态。**常驻状态仍是全表**，
压缩只作用于训练中间激活 ⇒ 跨块语义、三形式对偶、状态字节账全部不变，
纯度 0 hits，梯度通路仍活。采纳后同配方标准档 wall 从 +32.8% 降到
**+1.8%**，便宜判据转过。

### 正式判定（全部 3 seeds、配对 bootstrap CI）

`scripts/verify_pole_recall.py` 标准档 4 臂：

| 臂 | acc | seed 读数 | 非嵌入参数 | wall |
|---|---|---|---|---|
| sgc | 0.1055 | 0.100/0.117/0.100 | 130,114 | 9.9s |
| sgc-h（历史最强） | 0.9805 | 0.986/0.975/0.980 | 132,298 | 14.4s |
| pole（无表） | 0.2122 | 0.207/0.240/0.189 | 134,338 | 10.1s |
| **pole-recall** | **1.0000** | 1.000/1.000/1.000 | 136,644 | 14.6s |

vs sgc-h 配对 Δ **+0.0195**，CI95 **[+0.0137, +0.0254]**（下界 > 0）；
vs pole +0.7878；相对 sgc-h 参数 +3.29%、wall +1.8%。
⇒ **`RECALL_DOMINANT_CHEAP`**，A/B/C/D/E **全过**。

`scripts/verify_pole_recall_highload.py` 高负载档（pairs8 / filler128 /
vocab128 / 300 步 / 3 seeds）正式复核：

| 臂 | acc | seed 读数 | wall |
|---|---|---|---|
| sgc-h | 0.9284 | 0.9297/0.9453/0.9102 | 70.4s |
| **pole-recall** | **0.9883** | 0.9922/0.9961/0.9766 | 81.8s |

配对 Δ **+0.0599**，CI95 **[+0.0508, +0.0664]**，3/3 同号；
非嵌入参数在 ±5% 内 ⇒ **`HIGHLOAD_DOMINANT`**（A/B/C_param 全过）。
§12 同档位 0.1445 / 0.4766 / 0.2539 / 0.4297 四组判负读数保留不删。

**便宜判据不稳健，如实登记**：两次完整 3-seed 运行的 acc 结论完全一致
（Δ 均 +0.0599、CI 下界 >0、3/3 同号），但 2 vCPU 上 mean wall 相对差
从 **+16.2%** 漂到 **+33.4%**，跨过 +20% 阈值。故主 verdict 只认稳定项
（A+B+C_param），wall 项单独登记，**不挑跑得快的那次当结论**，
也不宣称高负载档稳定便宜。

### 真实文本 LM：任务相关结论不变

`runs/pole_recall_v2_{seed}` 同口径 3 seeds 配对
（`RECALL_TABLE_TASK_DEPENDENT`）：

| 对照 | 配对 Δ | cluster CI95 | 同号 |
|---|---|---|---|
| pole_recall_v2 − off | −0.0618 | [−0.0751, −0.0493] | 3/3 |
| pole_recall_v2 − best(§11) | **+0.0616** | [+0.0525, +0.0712] | 0/3 |

参数 +3.35%；CPU wall 23.50s vs off 15.87s（**+48.1%**）/ best 14.77s。
⇒ 带表臂仍显著优于主干，但**显著劣于 §11 采纳 LM 配方**，LM 轴便宜判据
**仍判负**。任务相关旋钮结论保持：LM 轴用 §11 无表配方，召回轴用 §13
共存配方，按任务挂载，不宣称一个配置通吃、不互相冲抵、不挑一张报。

### 总账与边界

- **LM 建模轴 / 长度外推轴 / 成本轴**：§11 `CHEAP_AND_DOMINANT`；
- **召回轴（标准档 + 高负载档）**：§13 `RECALL_DOMINANT_CHEAP` +
  `HIGHLOAD_DOMINANT`，显著超越历史最强 sgc-h；标准档便宜，高负载档
  wall 判据波动不宣称便宜；
- **LM 轴加表有代价**：掉点 +0.0616、wall +48.1%，判负如实登记。

1. MQAR 是**合成联想召回任务**；§13 只判召回机制是否被激活、是否显著超越
   历史最强、是否便宜，**不是非合成质量结论**，不与 §6 规模化协议互相冲抵。
2. sub_slots=32 ⇒ S=1024 槽，常驻表状态字节比 §12 采纳配方大 16 倍
   （§12 的 64 槽 → 本档 1024 槽）；仍 O(1) 与 L 无关，活跃槽压缩只省
   训练中间激活、不改常驻状态。
3. CPU wall 是本环境 2 vCPU 读数，不代表 GPU 成本比；两条便宜口径
   （§11 LM 轴 / §12 召回轴）各自成立、分立登记。
4. tiny.yaml 是测试夹具；未做规模化真训与公开基准横评；
   未与 Mamba / Llama / HAX / Caracal 对照；定理级边界不变。
5. **不宣称超越任何基线、不宣称 SOTA、不宣称跨环境便宜、不宣称单配置通吃。**

复现：

```bash
python scripts/verify_pole_recall.py           # RECALL_DOMINANT_CHEAP
python scripts/verify_pole_recall_highload.py # HIGHLOAD_DOMINANT（wall 项单独登记）
python scripts/verify_pole_recall_realtext.py # RECALL_TABLE_TASK_DEPENDENT
python scripts/verify_sgc_expansion.py       # 23/23 PASS
```

## 14. 单配置通吃：门控注入（2026-12-26）

§13 的结论停在「任务相关旋钮、按任务挂载」：LM 轴用 §11 无表配方，召回轴用
§13 共存配方；真实文本 LM 上加表要掉 +0.0616 NLL、贵 +48% wall
（`RECALL_TABLE_TASK_DEPENDENT`）。本节尝试让**同一份配置**同时打赢两条轴。

### 机制：只在命中时注入

`sgc_u_pole_recall_gated_only=True` 把内容读出从

```
content = read_scale * (hit * o + (1 - hit) * fb)
```

改成

```
content = read_scale * hit * o
```

未命中不再注入任何兜底项。`hit` 是既有逐槽校验门（gather 后逐槽标量，
无 softmax / 无跨槽归一化），整条规则**时不变、确定性、无新参数、无新算子**：
不是输入依赖状态转移（不越 Mamba 的 LTV 分界），纯度 0 hits，
整段/分块/流式三形式对偶 ~1e-6，状态与 L 无关，参数账逐位一致。

直觉：LM 真实文本上校验门很少高置信命中 ⇒ 表自动退化为近乎无表行为；
MQAR 上 key 复现使 hit 高 ⇒ 表保持全注入。这是**用已有的门做任务自适应**，
不是新加一个可学路由网络。

### 探路（失败/退化读数不删）

| 探路 | gated_only=False | True |
|---|---|---|
| MQAR 标准档单 seed acc | 1.0000 | 1.0000（不退化） |
| 真实文本 LM seed1234 val_loss | 2.5219 | **2.4808** |

§12 曾在旧配方（spectral 码源 + 写门开）试过 `zero_fb` 归零兜底，
0.9121 → 0.8301 判负；本次在 §13 机制修正后的配方上才成立，
说明门控注入依赖"桶号不再受上下文扰动"这一前置条件，不是孤立旋钮。

### 正式判定（3 seeds、配对 bootstrap CI）

`scripts/verify_gated_single_config.py`，预注册 7 条判据。

**LM 轴**（corpus.txt 真实文本 / tiny.yaml / seq128 / 配对验证窗）：

| 对照 | 配对 Δ | cluster CI95 | 同号 |
|---|---|---|---|
| gated − off | **−0.1080** | [−0.1234, −0.0930] | 3/3 |
| gated − rec_v2（§13 非门控共存臂） | **−0.0461** | [−0.0541, −0.0388] | 3/3 |
| gated − best（§11 无表配方） | +0.0154 | [+0.0062, +0.0240] | 0/3 |

⇒ 门控注入把 §13 加表的掉点从 +0.0616 压到 **+0.0154**（相对 §11 best），
并显著优于非门控共存臂；但 **CI 全正、仍显著劣于 §11 best**，只判"掉点在
代价上限内"，不判"追平/超越 §11 best"。

**召回轴**（MQAR 两档，3 seeds）：

| 档 | sgc-h | gated | 配对 Δ | CI95 |
|---|---|---|---|---|
| 标准（pairs4/vocab32） | 0.9844 | **1.0000** | 见产物 | 下界 > 0 |
| 高负载（pairs8/filler128/vocab128） | 0.9284 | **0.9661** | 见产物 | 下界 > 0 |

两档非嵌入参数相对 sgc-h 在 ±5% 内。

**成本**：参数 505,794 → 522,756（**+3.35%**）；**同环境重测** wall
10.80s（§11 best）→ 13.80s（gated），**+27.8%** ⇒ LM 轴便宜判据 LM-D
**判负**（表计算本身仍要付）。

判定 **`SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST`**：LM-A/B/C 与
R-A/B/C 全过，LM-D 单独判负、如实登记，不挑跑得快的轮次报。

### 真实文本长窗口：召回轴仍未被激活（负结果）

用同一批真实文本 token、滑窗 cluster bootstrap、L=128 训练的 ckpt 直接外推
测 L=128/256/512（单 seed 探路，如实登记为诊断）：

| L | off | best(§11) | rec_v2(§13) | rec_v2 − best |
|---|---|---|---|---|
| 128 | 2.5907 | 2.4453 | 2.5153 | +0.0700 |
| 256 | 2.5865 | 2.4464 | 2.5098 | +0.0634 |
| 512 | 2.5700 | 2.4366 | 2.4995 | +0.0629 |

长度拉到 4×，差距只收窄 10%（0.0700→0.0629），**不收敛**。
⇒ 真实文本长序列 LM 没有激活召回轴，加表仍是负担；长序列轴的优势由 §11
无表原生极点扩维承载（§11 长度外推全档显著），不由定容表承载。
两条轴各自成立、不互相冲抵、不挑一张报。

### 总账

| 轴 | 最强对照 | 结果 |
|---|---|---|
| LM 建模 / 长度外推 / 成本 | §11 `CHEAP_AND_DOMINANT` | 原生极点扩维，便宜且全超 |
| 召回（标准档） | §13 `RECALL_DOMINANT_CHEAP` | 显著超越 sgc-h 且便宜 |
| 召回（高负载档） | §13 `HIGHLOAD_DOMINANT` | 显著超越 sgc-h；wall 判据波动 |
| **单配置通吃** | §14 `SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST` | 门控注入，LM 掉点仅 +0.0154、召回两档全超，但表计算 +27.8% wall |

**边界**：门控注入不宣称"LM 追平 §11 best"（CI 全正、显著劣）、
不宣称"表计算免费"、不宣称"长序列激活了召回轴"；MQAR 是合成联想召回协议
（结构探针），不等于 PG-19 / LongBench-E 这类公开真实任务；corpus.txt
真实文本但 tiny.yaml 是测试夹具；CPU wall 为 2 vCPU 读数且跨轮次波动，
本轮 wall 全部同环境重测；未做规模化真训与公开基准横评，未与
Mamba / Llama / HAX / Caracal 对照；不宣称超越任何基线、不宣称 SOTA、
不宣称跨环境便宜。

复现：

```bash
python scripts/verify_gated_single_config.py  # SINGLE_CONFIG_DOMINANT_BUT_LM_TABLE_COST
python scripts/verify_sgc_expansion.py       # 25/25 PASS
```
