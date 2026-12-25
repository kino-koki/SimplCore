# 极点谱扩展 × ladder 联合轮 · 预注册（产物前固定）

> 本文件在 `docs/POLE_SPECTRUM_SCALE.json` 产出之前写定。
> **不修改 T/S/A/V/N/M/H/K/B/G/F/P/I/C6~C11/Z0~Z4/E0~E4 任何既有判据、
> 不覆盖既有产物、原台 DENIED 一律不撤销、不冲抵、不撤销收敛轮正向读数
> 与推送资格；`e2e_bpe_train` 的 UNUSED_DIRECTION 状态不撤销。**

## 0. 被上一轮读数定位的下一格

`docs/BPE_SCALE_EXTRAP.json`（E3=True / E1=False）在 V8192 给出
**sgc−transformer = +0.0377、CI [−0.1630,+0.2255]、9/18 赢** ⇒
统计不可分、几乎追平；同算力补步探测显示该档 sgc 80 步 /
mamba 54 步 / transformer 35 步，即大词表下对手每步更贵。
用户亲指的轴是「让 decay_max / num_bases 与 token 语义尺度对齐，
是一条没被系统扫过的轴，且零新算子」，`general-350m.yaml` 是
vocab 32000 / decay_max 8192 / num_bases 64。

本仓**已有但未与 BPE 尺度交叉**的原生杠杆是 `sgc_pole_expand=K`：
`_pole_bank` 把 `POLE_BANK=(0,0.5,0.9,0.99)` 解析外推到 K 个实极点
（`extra = 1 − (1−ρ_last)·0.5^j`），`sgc_pole_weight="slow"` 把读出能量
偏向慢极点。**三条性质实测可证**：ρ 是与 t/输入无关的常数 ⇒ LTI；
状态 O(K·d) 与 L 无关；不开 `sgc_pole_train` 时零新增参数
（权重是常数数组，不进参数账）。与 `sgc_rho_ladder`（8 个阻尼振荡基的
常数 logit 偏置）是**同一 mixer 内两条互补的时间常数谱**，从未在
大词表 BPE 台上联合扫过。

本轮在 **V=8192 单点**（上一轮几乎追平点，产物前固定、不换语料）
做 2×2 联合网格，直接检验：把实极点谱撑到更长 τ 后，
能否把 +0.0377 压成显著反超 transformer，以及是否缩小对 mamba 的差距。

## 1. 不可谈判的约束

- **纯度**：ladder 与 pole_expand 都是**常数谱预置**，ρ 与 t/输入无关 ⇒
  LTI / FFT 对偶 / O(1) 状态不破；无 QKV、无 softmax 打分、
  无跨槽归一化权重、无随 L 增长 KV；AST 禁用标识符全过。
- **便宜**：零新增参数/算子、零新增前向、每 token +O(M+K) 以内；
  参数账三臂逐位一致（sgc 的 16 个专属标量差**如实登记不消除**）。
  K=4→8 状态 3072→3584 B（+512 B，与 L 无关），如实登记。
  产物前固定预算：steps=80、batch=4、seq=64、d=32、n_eval=6、
  eval_len=64、warmup=8、seeds 选档=(0,1)、复核/两表=(0,1,2)、
  log_every=40；**不按结果扩网格、不加步数、不换语料**。
- **公平（用户硬要求「真正的公平，不是偏袒 sgc」）**：
  三臂各得**等同 4 档对称网格**、各自按同一规则选自己最优（不参照对手）；
  BPE 词表/语料/步数/seeds/评估窗三臂共用；
  **同算力补步数产物前 20 步探测固定**，两表全列出，同算力表为主判据。
  sgc 专属结构先验的不对称如实登记，不消除、不隐藏。

## 2. 设计（产物前固定）

- **语料**：`corpus.txt` → `bpe_corpus.BPECorpus`，V=8192（单点）。
- **sgc 4 档（2×2 联合，产物前固定）**：
  `ladder ∈ {geometric, logtime}` × `pole ∈ {base, expand8_slow}`，
  其中 `base` = 不开任何 `sgc_pole_*`，`expand8_slow` =
  `sgc_pole_expand=8` + `sgc_pole_weight="slow"`。
  `logtime × base` 与上一轮 V8192 复核档**同配置**，用作**逐位复现自检**。
- **mamba / transformer 各 4 档 lr** ∈ {1e-3, 3e-3, 6e-3, 1e-2}。
- **真训**：`production_train_bench.train_arm` / `eval_bpc`，
  numpy autograd 端到端梯度真训（不冒充规模化）。
- **同算力补步**：产物前 20 步探测三臂每步 wall，
  `steps_arm = round(80 × wall_sgc / wall_arm)` 固定补步数（sgc=80）；
  补步后重训三臂最优档，配对 bootstrap `n=4000`、`CI_SEED=20261217`。
- **多重比较**：2 个对手 ⇒ Bonferroni α=0.05/2，
  反超要求配对差 `P97.5 < 0`（等价于校正后 CI 上界 < 0）；
  未校正 CI 不算赢。
- **自证**：默认全关与不设键逐位一致；`_rho_logit_bias` / `_pole_bank`
  常数性（ρ 不随 t/输入变）；参数账三臂一致；AST 纯度；状态与 L 无关；
  `logtime × base` 复现位与 `docs/BPE_SCALE_EXTRAP.json` 的 V8192 复核逐位一致。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 |
|---|---|
| **P0** | 契约：本预注册产物前固定 / 零新增参数算子 / 纯度与便宜 / 默认关闭逐位一致 / 三臂对称 4 档 / 同算力补步产物前探测固定 / 两表全列 / 复现位逐位一致 / 无按结果挑选 |
| **P1** | **自身突破**：sgc 最优档相对 `logtime × base` 基线的 3-seed 配对差与 CI，登记是否 CI 上界 < 0（如实登记 True/False，不冲抵 P2） |
| **P2** | **主判据（同算力）**：`sgc−transformer` 与 `sgc−mamba` 各给配对差、CI、Bonferroni 上分位、胜窗；`P2 = 是否两对手都校正后显著反超`（如实登记 True/False）。同步数表全列、不冲抵 |
| **P3** | **谱对齐描述**：4 档各自 τ 上界（ladder）与实极点 τ 上界（K=8 时 ρ=0.99921875 ⇒ τ=128）全列出；登记 pole 扩展是否带来增益方向（单一统计量，产物前固定），**仅作描述不作判据** |
| **P4** | 纪律：不改既有判据/产物、原台 DENIED 不撤销、收敛轮 `positive_readout=True`/`push_eligible=True` 不撤销、C6~C11 / Z0~Z4 / E0~E4 各自成立不冲抵 / R4 / §9 |

通关只判 **P0**（P1~P3 如实登记，P4 纪律项全绿）。
**本轮不改变任何既有 verdict / `positive_readout` / `push_eligible`。**
P2=False 时按既有口径如实收口，不换胜利轴、不拿同步数表或 P1 / E3 / Z1 冲抵同算力表。

## 4. 边界

- 合成/小语料 BPE 台不冒充真实 benchmark，80 步不冒充规模化真训；
  无 torch/GPU，`validate_imports.py` / `verify_pipeline.py` 未实跑。
- ρ 推高有数值代价（长基误差累积），本轮 ladder 与 pole 均为解析预置常数、
  数值守护沿用既有台，不新开训练正则。
- R4 无评测不宣称抗幻觉、§9 不撤销、
  门禁 100% ≠ 整体生产可用度 100%；纯度与便宜一字未放宽。
