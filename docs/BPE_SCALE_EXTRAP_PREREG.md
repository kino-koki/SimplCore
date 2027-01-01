# BPE 大词表外推 × 极点谱尺度对齐轮 · 预注册（产物前固定）

> 本文件在 `docs/BPE_SCALE_EXTRAP.json` 产出之前写定。
> **不修改 T/S/A/V/N/M/H/K/B/G/F/P/I/C6~C11/Z0~Z4 任何既有判据、
> 不覆盖既有产物、原台 DENIED 一律不撤销、不冲抵、不撤销收敛轮正向读数
> 与推送资格；`e2e_bpe_train` 的 UNUSED_DIRECTION 状态不撤销。**

## 0. 被上一轮读数定位的下一格

`docs/BPE_LADDER_SCALE.json`（Z1=True / Z2=False）给出：同算力差距随
V∈{256,1024,1536} **单调缩小**（sgc−mamba 1.2013→0.8657→0.6407；
sgc−tf 0.4623→0.3906→0.2076），但预注册把该趋势**仅登记为描述**。
同时三档最优 ladder 全为 `geometric`，τ 上界常数 ⇒ Spearman 无定义，
「最优极点谱随词表尺度迁移」**未被观测到**。

用户亲指的轴是「让 decay_max / num_bases 与 token 语义尺度对齐，
是一条没被系统扫过的轴」，`general-350m.yaml` 是 vocab 32000 /
decay_max 8192 / num_bases 64，与 BPE 探针比例完全不同。
本轮把 V 轴外推到 **{2048, 4096, 8192}**（向 32000 比例靠近），
并在每档 V 上**重扫 sgc 4 档 ladder**（不是沿用 winner），
直接检验两件事：差距是否继续单调缩小甚至反超；最优 τ 上界是否随 V 偏长。

## 1. 不可谈判的约束

- **纯度**：`sgc_rho_ladder` 是 8 个 `logit_rho` 上的常数 logit 偏置，
  ρ 与 t/输入无关 ⇒ LTI / FFT 对偶 / O(1) 状态不破；无 QKV、无 softmax
  打分、无跨槽归一化权重、无随 L 增长 KV；AST 禁用标识符全过。
- **便宜**：零新增参数/算子、零新增前向、每 token +O(M) 以内；
  参数账三臂逐位一致（sgc 的 16 个专属标量差**如实登记不消除**）。
  产物前固定预算：steps=80、batch=4、seq=64、d=32、n_eval=6、
  eval_len=64、warmup=8、seeds 选档=(0,1)、复核/两表=(0,1,2)、
  log_every=40；**不按结果扩网格、不加步数、不换语料**。
- **公平（用户硬要求「真正的公平，不是偏袒 sgc」）**：
  三臂各得**等同 4 档对称网格**（sgc 4 档 ladder / mamba、transformer
  各 4 档 lr ∈ {1e-3, 3e-3, 6e-3, 1e-2}）、各自按同一规则选自己最优
  （不参照对手）；BPE 词表/语料/步数/seeds/评估窗三臂共用；
  **同算力补步数产物前 20 步探测固定**，两表全列出，同算力表为主判据。
  sgc 专属结构先验的不对称如实登记，不消除、不隐藏。

## 2. 设计（产物前固定）

- **语料**：`corpus.txt` → `bpe_corpus.BPECorpus`，
  V ∈ {2048, 4096, 8192}（产物前固定）。
- **网格**：每档 V 上三臂各 4 档，选档 seeds=(0,1)，各自最小平均 bpc 选优。
- **真训**：`production_train_bench.train_arm` / `eval_bpc`，
  numpy autograd 端到端梯度真训（不冒充规模化）。
- **同算力补步**：产物前 20 步探测三臂每步 wall，
  `steps_arm = round(80 × wall_sgc / wall_arm)` 固定补步数（sgc=80）；
  补步后重训三臂最优档，配对 bootstrap `n=4000`、`CI_SEED=20261217`。
- **多重比较**：3 档 V ⇒ Bonferroni α=0.05/3，
  反超要求配对差 `P98.3333 < 0`；未校正 CI 不算赢。
- **自证**：默认 `sgc_rho_ladder=none` 与不设该键逐位一致；
  `_rho_logit_bias` 常数性；参数账三臂一致；AST 纯度；状态与 L 无关。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 |
|---|---|
| **E0** | 契约：本预注册产物前固定 / 零新增参数算子 / 纯度与便宜 / 默认关闭逐位一致 / 三臂对称 4 档 / 同算力补步产物前探测固定 / 两表全列 / 无按结果挑选 |
| **E1** | **主判据（同算力）**：3 档 V 各给 `sgc−mamba`、`sgc−transformer` 配对差、CI、Bonferroni 上分位、胜窗；`E1 = 是否任一档任一对手校正后显著反超`（如实登记 True/False）；并登记 6 个差距随 V 的**线性斜率**（单一统计量，产物前固定），仅作描述不作判据 |
| **E2** | **尺度对齐**：3 档 V 各 4 个 sgc ladder 档全列出，登记最优 ladder 的 τ 上界；若 τ 上界不全同则登记 Spearman(V, 最优 τ)（单一统计量），全同则登记「无定义 / 未观测到迁移」，**仅作描述不作判据** |
| **E3** | **自身突破外推**：每档 V 上 sgc 最优 ladder 相对 `none` 的 3-seed 配对差与 CI，登记是否 3/3 CI 全负（如实登记，不冲抵 E1） |
| **E4** | 纪律：不改既有判据/产物、原台 DENIED 不撤销、收敛轮 `positive_readout=True`/`push_eligible=True` 不撤销、C6~C11 与 Z0~Z4 各自成立不冲抵 / R4 / §9 |

通关只判 **E0**（E1~E3 如实登记，E4 纪律项全绿）。
**本轮不改变任何既有 verdict / `positive_readout` / `push_eligible`。**
E1=False 时按既有口径如实收口，不换胜利轴、不拿同步数表或 Z1 冲抵同算力表。

## 4. 边界

- 合成/小语料 BPE 台不冒充真实 benchmark，80 步不冒充规模化真训；
  无 torch/GPU，`validate_imports.py` / `verify_pipeline.py` 未实跑。
- ρ 推高有数值代价（长基误差累积），本轮 ladder 为解析预置常数、
  数值守护沿用既有台，不新开训练正则。
- R4 无评测不宣称抗幻觉、§9 不撤销、
  门禁 100% ≠ 整体生产可用度 100%；纯度与便宜一字未放宽。
