# 冻结 LSH 硬路由 × 锁定等算力轮 · 预注册（产物前固定）

> 本文件在 `docs/HASH_ROUTE_SCALE.json` 产出之前写定。
> **不修改 T/S/A/V/N/M/H/K/B/G/F/P/I/C6~C11/Z0~Z4/E0~E4/P0~P4/Q0~Q4
> 任何既有判据、不覆盖既有产物、原台 DENIED 一律不撤销、不冲抵、
> 不撤销收敛轮正向读数与推送资格；`e2e_bpe_train` 的 UNUSED_DIRECTION
> 状态不撤销。**

## 0. 被上一轮读数定位的下一格

`docs/ISO_COMPUTE_ANCHOR.json`（Q1=True / Q2=False）把**等算力尺子收敛**
了：补步产物前锁定 `sgc/mamba/tf = 80/94/62`，同配置复跑得
`Δ_mamba = −2.22e-16`、`Δ_transformer = 0.0` ⇒ 读数严格可复现，
且 `anchor_ratio = 0.8001`（机器快 20%）而读数仍逐位复现 ⇒
等算力读数**对机器绝对负载不敏感、只对补步口径敏感**。
主判据仍判负（sgc−mamba +1.4524、sgc−tf +0.9379，0/18 赢）。

尺子固定后，下一格该攻的是用户一直要求的
「**像当时 sgc-h 一样另辟蹊径，不破纯度与便宜底线，
把 LM 建模表达能力攻下来**」。本仓**已存在、原生、零参数、
且与 BPE 尺度从未交叉**的杠杆是 `sgc_hash_route=E`：

`_hash_buckets` 用**冻结 LSH 随机投影**（`rng=20261218` 的 `(d,16)`
buffer，不计参数、不训练、不打分）把当前 token 打成确定性桶号
`code % E`，`_grouped_matmul` 让每 token 只用 `W1..W4` 的 `1/E`
输入通道组。源码注释明确：「无 softmax / 无成对打分 /
无可微路由权重；路由是硬选择（经典数据结构），不是 attention
或 MoE 门控；参数张量形状与总数不变，只是每 token 的激活 FLOPs
降为 1/E」。

它对准的正是表达力缺口的一半：**不同 token 走不同通道组**，
把「内容条件计算」接进 sgc 的注入与读出两侧，而核的 ρ/θ 仍是
与 t/输入无关的常数（状态转移矩阵 a,b 不动）⇒ **LTI 不破**；
无跨槽归一化、无 QKV、无随 L 增长状态 ⇒ **纯度不破**；
参数账逐位不变、每步 FLOPs 反而下降 ⇒ **便宜轴正向**。
与 Mamba 的 selective SSM（α_t 进入状态转移）有本质区别。
与 `sgc_rho_ladder` / `sgc_pole_expand` 无互斥（互斥只在
`_mix_sgc_fft` 路径，本轮不走）。

**名义 STE 不适用**：桶号来自冻结整数位码，梯度不过路由决策，
本轮只判「固定路由下已给通道自由度能否被训练用起来」，
如实登记为「硬路由不可微」，不宣称学会「路由到哪」。

## 1. 不可谈判的约束

- **纯度**：ladder / pole_expand / hash_route 三条都是**常数或冻结
  确定性预置**，ρ 与 t/输入无关 ⇒ LTI / FFT 对偶 / O(1) 状态不破；
  无 QKV、无 softmax 打分、无跨槽归一化权重、无随 L 增长 KV；
  AST 禁用标识符全过。E 必须整除 d=32 ⇒ E ∈ {0(off),2,4,8}。
- **便宜**：零新增参数/算子（冻结 LSH 投影是 buffer）、
  参数账三臂逐位一致（sgc 的 16 个专属标量差**如实登记不消除**）；
  K=8 状态 3584 B 与 L 无关；E>0 时每 token 激活 FLOPs 降为 1/E。
  产物前固定预算：steps 由锁定补步给定、batch=4、seq=64、d=32、
  n_eval=6、eval_len=64、warmup=8、seeds 选档=(0,1)、复核/两表=(0,1,2)、
  log_every=40；**不按结果扩网格、不加步数、不换语料**。
- **公平（用户硬要求「真正的公平，不是偏袒 sgc」）**：
  三臂各得**等同 4 档对称网格**、各自按同一规则选自己最优（不参照对手）；
  BPE 词表/语料/seeds/评估窗三臂共用；
  **同算力补步数产物前锁定为 80/94/62，本轮不重新探测、
  不因 sgc 变快而给它加步数**（那才是偏袒 sgc）；
  同步数表与同算力表全列出，同算力表为主判据。
  sgc 专属结构先验的不对称如实登记，不消除、不隐藏。

## 2. 设计（产物前固定）

- **参考轮**：`docs/ISO_COMPUTE_ANCHOR.json` 与
  `docs/POLE_SPECTRUM_SCALE.json`（产物前固定，不按结果换）。
- **语料**：`corpus.txt` → `bpe_corpus.BPECorpus`，V=8192（单点）。
- **sgc 4 档**：`sgc_hash_route ∈ {0, 2, 4, 8}`，全部叠加在
  **固定** `logtime/expand8_slow`（`sgc_rho_ladder=logtime`、
  `sgc_pole_expand=8`、`sgc_pole_weight="slow"`）之上。
  E=0 档与参考轮 sgc 最优档同配置 ⇒ **逐位复现自检位**。
- **mamba / transformer 各 4 档 lr** ∈ {1e-3, 3e-3, 6e-3, 1e-2}。
- **真训**：`production_train_bench.train_arm` / `eval_bpc`，
  numpy autograd 端到端梯度真训（不冒充规模化）。
- **两表**：同步数表三臂均 80 步；同算力表（主判据）锁定 80/94/62。
  配对 bootstrap `n=4000`、`CI_SEED=20261217`；
  Bonferroni α=0.05/2 ⇒ 反超要求配对差 `P97.5 < 0`；
  未校正 CI 不算赢。
- **便宜轴壁钟（仅描述）**：产物前固定 20 步探测，对 4 档 sgc
  各记 `wall_per_step(E)`；登记单一统计量
  `wall_ratio = wall(E_best) / wall(E=0)`（产物前固定）。
  **壁钟不参与补步计算、不参与任何胜负判据**。
- **自证**：E=0 与不设键逐位一致；`_rho_logit_bias` / `_pole_bank`
  常数性；`_hash_buckets` 确定性（同输入同桶）；
  参数账三臂一致；AST 纯度；状态与 L 无关；
  E=0 / 80 步 / seed=0 与参考轮 iso 表 sgc 逐位一致
  （fp64 ULP 口径 ≤1e-12，同 `ISO_COMPUTE_ANCHOR` §5）。

## 3. 判据（硬比较，产物前固定）

| 判据 | 定义 |
|---|---|
| **R0** | 契约：本预注册产物前固定 / 零新增参数算子 / 纯度与便宜 / 默认关闭逐位一致 / 三臂对称 4 档 / 补步数产物前锁定不重探测 / 两表全列 / 复现位逐位一致 / 无按结果挑选 |
| **R1** | **自身突破**：sgc 最优 hash_route 档相对 E=0 基线的 3-seed 配对差与 CI，登记是否 CI 上界 < 0（如实登记 True/False，不冲抵 R2） |
| **R2** | **主判据（同算力）**：本轮 `sgc−transformer`、`sgc−mamba` 各给配对差、CI、Bonferroni 上分位、胜窗；`R2 = 是否两对手都校正后显著反超`（如实登记 True/False）。同步数表全列、不冲抵 |
| **R3** | **便宜轴描述**：4 档 `wall_per_step` 全列、`wall_ratio` 单一统计量、状态字节与参数账；`wall_ratio < 1` 仅登记为「更便宜」，**不作判据、不冲抵质量主表** |
| **R4** | 纪律：不改既有判据/产物、原台 DENIED 不撤销、收敛轮 `positive_readout=True`/`push_eligible=True` 不撤销、C6~C11 / Z0~Z4 / E0~E4 / P0~P4 / Q0~Q4 各自成立不冲抵 / R4 / §9 |

通关只判 **R0**（R1~R3 如实登记，R4 纪律项全绿）。
**本轮不改变任何既有 verdict / `positive_readout` / `push_eligible`。**
R2=False 时按既有口径如实收口，不换胜利轴、不拿同步数表、
R1 / R3 / Q1 / P1 / E3 / Z1 冲抵同算力表；
**上一轮 EXTRAP 的 +0.0377 与锚定轮 Q1 不被本轮撤销，也不被拿来冲抵**。

## 4. 边界

- 合成/小语料 BPE 台不冒充真实 benchmark，80/94/62 步不冒充规模化真训；
  无 torch/GPU，`validate_imports.py` / `verify_pipeline.py` 未实跑。
- 锁定补步来自参考轮单次 20 步探测，本身仍带机器噪声；
  **锁定尺子 ≠ 真实 FLOPs**；本轮壁钟仅作便宜轴描述，
  不重新定义等算力口径。
- 硬路由不可微（名义 STE 不适用）：不宣称梯度学会「路由到哪」，
  只判固定路由下通道自由度能否被训练用起来。
- ρ 推高有数值代价（长基误差累积），本轮 ladder 与 pole 均为解析预置常数、
  数值守护沿用既有台，不新开训练正则。
- R4 无评测不宣称抗幻觉、§9 不撤销、
  门禁 100% ≠ 整体生产可用度 100%；纯度与便宜一字未放宽。
