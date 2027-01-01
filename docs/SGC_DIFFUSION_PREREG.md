# 扩散-SGC 实验预注册（产物前写死，产出后不改）

> 基于 `feat/omni-sgc-strongest` 整合分支的本地迭代分支 `exp/diffusion-sgc`。
> **只在本地开发，不推送云端**；git 署名恒为 `kino-koki`。
> 设计来源：`扩散文本-SGC_设计方案.md`（预注册设计，不是宣称）。
> 口径遵循 `docs/CLAIMS.md`：多台各自成立、不互相冲抵、不挑好看的档；
> 失败配置全登记 `docs/SGC_DIFFUSION_SEARCH.md`。

## 0. 边界（先说清不能做什么）

- 本环境**无 torch / 无 GPU**；`validate_imports.py`、全量 pytest、
  `verify_pipeline.py` 未运行；torch 侧 `sgc_diffusion.py` 的构造与运行时
  三形式对偶 `NOT_EXECUTED`。
- 因此本轮只做**冻结混合器 + 闭式 ridge 读出头的机制对照**（纯 numpy），
  **不是端到端梯度真训**；扩散引入 T 步迭代会抬训练算力，与 CPU 纯 numpy
  验证能力冲突（设计 §7.1）。
- 台 C 端到端真训等预算仲裁、规模化、`MMLU / FLORES / XTREME`
  **全部 `NOT_EXECUTED`**，永远独立标注，不因本轮结果改变。
- 流式 O(1) 延迟优势只在 `sgc_diffusion_enabled=false` 成立；
  扩散路径为定长整段迭代精修，读出 `O(T·L)`，状态与 L 无关、与 T 线性。
- **不冲抵**：`docs/SEMANTIC_ASSOC_AUDIT.md` v2 的
  `+1.1736 / +1.2829 bpc、wins 6/108` 属**端到端 tiny 梯度真训**口径，
  本台是**冻结混合器机制对照**口径，两者各自成立、并列保留，
  **不拿历史读数参与本台算术、不用本台读数改写 v2 判负**。
- 不撤销 README §9；不修改 `EXPECTED_GATES`；不新增「字母+数字」迭代名
  （`NAMING_POLICY.md`），主名 `sgc` 不变，扩散为 `sgc_diffusion_*` 旋钮。

## 1. 三台（各自成立、不得互相冲抵）

**台 A｜真实语料建模 + 长度外推**（复用 `scripts/real_corpus_sgc_bench.py` 口径）
冻结混合器 + 闭式 readout 的机制对照。臂：`sgc`、`mamba`、`rope-attn`、
`sgc-diffusion`、同规模掩码扩散基线 `mdm-base`。
读 held-out bpc、L 档、`L=256 → 512/1024/2048/4096` 外推、状态字节数、
us/token 随 L 的斜率。8192 档按 CPU 预算如实登记 `NOT_EXECUTED` 或实际执行结果。

**台 B｜语义联想召回（主判据）**（复用 v2 语料与配对 bootstrap 口径）
`V=62, K=18, GROUP=12, DELAY=6, ASSOC=rng(20261229).permutation(18)`，
任意联想映射 + 抗干扰探针。臂：`sgc_diff`、`sgc`、`mamba`、`mdm-base`。
只在 TRIG 位置取特征预测关联 target（与 v2「只在 TRIG 位置预测」对齐）；
扩散臂把 target 位置替换为 `[M]`，用 T 步迭代精修的双向特征恢复，
避免双向核偷看答案。3 seeds、各 108 配对窗、配对 bootstrap CI95。
任务相关旋钮（carry / T / remask / hash_gain / pole_gain / local_gain）
在联想召回台上**单变量扫**并全档登记，不直接抄真实语料台的旋钮。

**台 C｜端到端真训等预算仲裁**：`NOT_EXECUTED`（需 torch/GPU）。
沿用轴 Z 严格逐位等成本口径（`wall_ratio ≈ 1.0020`）、两轮独立 seeds、
确定性复现 `dmax=0.0`；三臂 `sgc_diff / sgc / mamba` + `LLaDA`/`Dream`
类 dLLM 范式对照，待真机。

## 2. 主判据的精确口径（本台内部，不冲抵历史）

记 `bpc_a` 为某臂逐窗 held-out bpc；全部逐窗配对差在同一批评估窗上算：

- `gap_sgc   = mean(bpc_sgc − bpc_mamba)`（本台同口径的联想缺口）
- `gap_diff  = mean(bpc_sgc_diff − bpc_mamba)`
- 收窄 `narrow = (gap_sgc − gap_diff) / |gap_sgc|`（`gap_sgc ≤ 0` 时本台
  无缺口 ⇒ 登记「台子无分辨力」，读数全保留，不按结果改判据）
- `CI 上界 < 0` 指 `sgc_diff − mamba` 的配对 bootstrap CI95 上界 < 0
- 另必报 `sgc_diff − sgc` 的配对差、CI95、赢窗数
- 两轮独立 seeds 各自全档列出，不挑好看的档

**这是唯一能证伪本方案动机的台**：若缺口不收窄，则「过程级内容寻址」
同样被证伪，主判据 `DENIED`；不得用台 A 的任何反超或 `−0.5260 bpc`
之类历史读数冲抵。

## 3. 判定门槛（预注册，先写死再跑）

| 结论 | 条件 |
|---|---|
| `PASS`（机制级） | 台 B 收窄 ≥ 50% 且 `sgc_diff − mamba` CI 上界 < 0；台 A 长度外推不劣于 `sgc`；纯度 9 条 AST 全绿；三形式对偶成立 |
| `PARTIAL` | 台 B 收窄但 < 50%，或台 A 有代价；登记为「过程级内容寻址有效但不足」 |
| `DENIED` | 台 B 无收窄，或纯度任一条破，或三形式对偶不成立 |
| 永远独立标注 | 台 C 端到端真训、规模化、`MMLU/FLORES/XTREME` 全部 `NOT_EXECUTED` |

「台 A 长度外推不劣于 `sgc`」写死为：外推各档
`bpc(sgc-diffusion) − bpc(sgc)` 的配对差 CI95 上界 < `+0.02` bpc
（0.02 取轴 Z 严格逐位等成本口径下稳定真实 LTV 机制差距的量级作为容差，
产物前固定，不按结果调）。

「纯度 9 条」由 `scripts/diffusion_purity_probe.py` AST 复算：
既有 6 条接线/构造性对偶判据 + 新增 3 条（ρ/θ/a/φ 不含 λ 与 x、
反时间 IIR 与前向同固定系数、时间步嵌入只走乘性增益/加性偏置）。

「三形式对偶成立」由 `scripts/diffusion_duality_check.py` 复算：
`FFT 双边整段 ≡ 前向 IIR + 反时间 IIR ≡ T 步 carry 递推`，
给 fp32 误差界与 L 上限；**不沿用**因果单边核的 `<4e-5 / L≤512` 读数。
`carry=0.9` 为谱态跨步复用新假设（未验证），只登记衰减偏差、
不参与 PASS 判定、不写进宣称表。

## 4. 记录纪律

- 失败配置全登记 `docs/SGC_DIFFUSION_SEARCH.md`，不删不藏
  （对照 `docs/SGC_H_LONGCONTEXT_SEARCH.md`）。
- 联想召回台上 `sgc_blend`、`local_read_*`、`pole_bank_gain` 历史上均已被
  证伪（低通平滑会糊掉稀疏精确保留的绑定）；扩散臂重新单变量扫，
  不得直接抄真实语料台的旋钮。
- 主判据未过即 `DENIED`，不得用「108/108 全赢反超 Transformer」或
  `−0.5260 bpc` 冲抵。
- FFT 训练路径是架构能力描述；numpy 参考实现正式台默认解析 IIR 形式，
  CPU 下 FFT 更慢未采用、GPU 收益待真机，不得自动升级宣称。
