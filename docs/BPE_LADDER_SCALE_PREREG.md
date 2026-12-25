# BPE 尺度 × ρ 阶梯对齐轮 · 预注册（产物前固定）

> 本文件在 `docs/BPE_LADDER_SCALE.json` 产出之前写定。
> **不修改 T/S/A/V/N/M/H/K/B/G/F/P/I/C6~C11 任何既有判据、不覆盖既有产物、
> 原台 DENIED 一律不撤销、不冲抵、不撤销收敛轮正向读数与推送资格。**

## 0. 为什么是这一格（用户亲指的未扫轴）

用户口径：「char 口径下训练越充分、序列越长 mamba 反超越多被证明是
词表口径特性，换 BPE 后消失，V=1024/1536 档开始出现词形和句式」；
且「general-350m.yaml 是 vocab 32000 / decay_max 8192 / num_bases 64，
与 BPE 探针比例完全不同，让 decay_max / num_bases 与 token 语义尺度
对齐是一条没被系统扫过的轴，且零新算子」。

`scripts/rho_ladder_bench.py` 已在 **char V=62** 台扫过 4 档解析 ρ 阶梯；
`scripts/e2e_bpe_train.py` 已把 BPE 词表接进仓库原生三臂端到端梯度真训，
但**两者从未交叉**：BPE 词表尺度 × 时不变极点时间常数谱的联合轴是空白格。
本轮把它补完，仍守「不改主干、不加算子、零新增参数、便宜、LTI/O(1)」。

> **口径边界（产物前固定，防止误读）**：`scripts/e2e_bpe_train.py`
> 自身标注 `status=UNUSED_DIRECTION`（用户曾判定该端到端 BPE 方向
> 「是错误的，仍然不会」）。本轮**不撤销、不覆盖**这一状态，
> 只把 BPE 词表当作**口径对照轴**（用户亲列的 ③「tokenization / 核尺度
> 对齐 —— 证据最强，但属口径路径」），读数**不进主表、不用于任何
> 超越宣称**；主攻仍是 SGC 内部杠杆（常数 ρ 阶梯）与公平仲裁纪律。
> 因此 Z2 是「如实登记的反超检验」，不是把 BPE 方向转正。

## 1. 不可谈判的约束

- **纯度**：`sgc_rho_ladder` 是 8 个 `logit_rho` 上的**常数 logit 偏置**，
  ρ 与 t 无关 ⇒ LTI / FFT 对偶 / O(1) 状态不破；无 QKV、无 softmax 打分、
  无跨槽归一化权重、无随 L 增长 KV；AST 禁用标识符全过。
- **便宜**：零新增参数/算子、零新增前向、每 token +O(M) 以内；
  参数账三臂逐位一致（sgc 的 16 个专属标量差**如实登记不宣称消除**）。
- **公平（用户硬要求「真正的公平，不是偏袒 sgc」）**：
  三臂各得**等同 4 档对称网格**、各自按同一规则选自己最优（不参照对手）；
  BPE 词表/语料/步数/seeds/评估窗三臂共用；**同算力补步数产物前
  20 步探测固定**，两表（同步数 / 同算力）全列出，同算力表为主判据。
  sgc 专属结构先验的不对称如实登记，不消除、不隐藏。

## 2. 设计（产物前固定）

- **语料**：`corpus.txt` → `bpe_corpus.BPECorpus`，
  V ∈ {256, 1024, 1536}（产物前固定，不按结果换语料）。
- **网格**：
  - sgc 4 档 `sgc_rho_ladder` ∈ {none, geometric, logtime, wide}
    （`half` 在 char 台已被扫过且短程，档数固定为 4 与对手一致）
  - mamba 4 档 lr ∈ {1e-3, 3e-3, 6e-3, 1e-2}
  - transformer 同上 4 档 lr
  - 每臂**只用自己的**最小平均 bpc 选最优档，不参照对手读数。
- **真训**：`e2e_bpe_train.run` / `production_train_bench.train_arm`，
  steps=120、选档 seeds=(0,1)、复核与两表 seeds=(0,1,2)、
  d=32、seq=64、batch=8、n_eval=8、eval_len=64、warmup=10。
  numpy autograd 端到端梯度真训（不冒充规模化）。
- **同算力补步**：产物前用 20 步探测三臂每步 wall，按
  `steps_arm = round(120 × wall_sgc / wall_arm)` 固定补步数（sgc=120），
  写入产物；补步后重训三臂最优档，配对 bootstrap `n=4000`、
  `CI_SEED=20261217`。
- **多重比较**：3 档 V ⇒ Bonferroni α=0.05/3，
  反超要求配对差 `P98.3333 < 0`（比 97.5 更严）；未校正 CI 不算赢。
- **自证**：默认 `sgc_rho_ladder=none` 与 e2e_bpe_train 基线逐位一致；
  `_rho_logit_bias` 常数性（ρ 不随 t/输入变）；参数账三臂一致；
  AST 纯度；状态字节与 L 无关。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 |
|---|---|
| **Z0** | 契约：本预注册产物前固定 / 零新增参数算子 / 纯度与便宜 / 默认关闭逐位一致 / 三臂对称 4 档 / 同算力补步产物前探测固定 / 两表全列 / 无按结果挑选 |
| **Z1** | **自身突破**：sgc 最优 ladder 相对同 V 的 `none` 档，3 档 V 各给配对 bpc 差与 CI；`Z1 = 是否 3/3 CI 全负`（如实登记 True/False） |
| **Z2** | **主判据（同算力）**：`sgc−mamba` 与 `sgc−transformer` 在 3 档 V 各给配对差、CI、Bonferroni 上分位、胜窗；`Z2 = 是否两对手 3/3 档校正后显著反超`（如实登记 True/False） |
| **Z3** | 尺度对齐描述：3×4 sgc 档全列出，登记「V 越大最优 ladder 是否偏长 τ」的单调方向与 Spearman ρ（单一统计量，产物前固定），**仅作描述不作判据** |
| **Z4** | 纪律：不改既有判据/产物、原台 DENIED 不撤销、收敛轮 `positive_readout=True`/`push_eligible=True` 不撤销、C6~C11 各自成立不冲抵 / R4 / §9 |

通关只判 **Z0**（Z1~Z3 如实登记，Z4 纪律项全绿）。
**本轮不改变任何既有 verdict / `positive_readout` / `push_eligible`。**
Z2=False 时按既有口径如实收口，不换胜利轴、不拿同步数表冲抵同算力表。

## 4. 边界

- 合成/小语料 BPE 台不冒充真实 benchmark，120 步不冒充规模化真训；
  无 torch/GPU，`validate_imports.py` / `verify_pipeline.py` 未实跑。
- ρ 推高有数值代价（长基误差累积），本轮 ladder 为解析预置常数、
  数值守护沿用既有台，不新开训练正则。
- R4 无评测不宣称抗幻觉、§9 不撤销、
  门禁 100% ≠ 整体生产可用度 100%；纯度与便宜一字未放宽。


## 5. 统计口径修正记录（产物前固定判据一字未改）

实现核查发现一个**统计缺陷**：若三档 V 选出的最优 ladder 完全相同，
τ 上界是常数，对常数数组做等级变换会得到伪单调的 Spearman ρ=1.0。
修正为**该情形登记 `spearman_defined=false` / ρ=None / 说明文字**，
不冒充「尺度对齐成立」。这是修 bug 且把结论推向更保守，
**不新增判据、不更换胜利轴、不按结果调阈值**；Z3 仍仅作描述。
产物由修正后的同一脚本重跑生成，与代码同源。
