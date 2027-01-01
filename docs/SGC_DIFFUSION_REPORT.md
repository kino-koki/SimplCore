# 扩散-SGC 实验报告（主判据 DENIED）

> 基于整合分支 `feat/omni-sgc-strongest` 的本地迭代 `exp/diffusion-sgc`，
> **只在本地开发，未推送云端**；git 署名恒为 `kino-koki`。
> 设计：`扩散文本-SGC_设计方案.md`（预注册设计，不是宣称）；
> 预注册：`docs/SGC_DIFFUSION_PREREG.md`（产物前写死，产出后不改）。
> 证据：`runs/diffusion/` 下各 JSON；复现脚本见文末。

---

## 0. 结论

**`DENIED`（机制级主判据）**：扩散过程**没有收窄**语义联想缺口，
两轮独立 seeds 的缺口反而扩大 29%~40%，扩散臂 **0/108 赢窗**；
台 A 长度外推有代价。纯度 9 条与三形式对偶成立，但不足以翻盘。

按预注册 §3：「台 B 无收窄 ⇒ DENIED」，且不得用台 A 反超或
`−0.5260 bpc` 之类历史读数冲抵。

## 1. 台 B｜语义联想召回（主判据，端到端梯度真训 v2 口径）

`mamba=405`、`sgc_diff=sgc=564` 步，`lr=1e-2`/warmup=0.20，
seeds 3/4/5 与 6/7/8 两轮独立，各 108 配对窗、配对 bootstrap CI95。
扩散臂训练走**单步吸收态掩码前向 + CE@[M]**（不抬训练算力），
评估走 T=8 步定长整段迭代精修（`carry=0.9`）。

| 轮 | `sgc−mamba` | `sgc_diff−mamba` | 收窄 | CI95 上界 | wins |
|---|---|---|---|---|---|
| R1（3/4/5） | **+1.1736** | **+1.6462** | **−0.4026** | +1.8692 | **0/108** |
| R2（6/7/8） | **+1.2829** | **+1.6553** | **−0.2903** | +1.9368 | **0/108** |

- 两轮 `sgc−mamba` 精确复现 `docs/SEMANTIC_ASSOC_AUDIT.md` v2 的
  `+1.1736 / +1.2829 bpc、wins 6/108` 缺口（同语料同配比同口径），
  说明台子有分辨力、不是复现漂移。
- 扩散臂 6 个 seeds 卡在 **4.3600~5.0679**（v2 机制臂 4.1380~4.1703），
  Mamba 仍有 **2/6 seeds 突破到 0.9421~1.2200**（v2 历史档为 3/6，
  本轮扩散臂并行负载下另 4 个 seeds 落在 3.7323~3.9851）， ⇒ 任意 `cue→assoc`
  置换的「内容寻址」缺口**没有被过程级反复改写补上**。
- `sgc_diff−sgc` 两轮配对差同步登记在证据文件，未挑好看的档。
- **过程级内容寻址同样被证伪**：按设计 §5，这是唯一能证伪动机的台，
  台 B 未过即 `DENIED`。

**并列的另一口径（不冲抵）**：`SGC_DIFFUSION_ASSOC.json` 是
冻结混合器 + 闭式 ridge 读出头的机制对照台，两轮 `gap_sgc` 为
−0.1052 / −0.1238（本台无缺口、台子无分辨力），扩散臂与 mamba
基本持平（+0.0118 / +0.0002），但比 `sgc` 差 +0.1170 / +0.1240。
按预注册「`gap_sgc ≤ 0` 时登记台子无分辨力，读数全保留」如实登记，
不拿它改写台 B 真训的判负。

## 2. 台 A｜真实语料建模 + 长度外推

`corpus.txt` char 级 V=96，冻结混合器 + 闭式 ridge 读出头，
3 seeds、n_train=12 / n_eval=8、`L=256 → 512/1024/2048/4096`。
最终实现读数（`sgc-diffusion − sgc`，容差写死为 CI95 上界 < +0.02）：

| 训练→评估 | 配对差 | CI95 | wins | 不劣于 sgc |
|---|---|---|---|---|
| 256→512 | +0.0318 | [+0.0169,+0.0490] | 1/24 | False |
| 256→1024 | +0.0259 | [+0.0157,+0.0402] | 2/24 | False |
| 256→2048 | +0.0440 | [+0.0268,+0.0648] | 1/24 | False |
| 256→4096 | **+0.1138** | [+0.0304,+0.2468] | 3/24 | False |

外推 4 档全部判负；随 L 增大代价单调放大（4096 档 +0.1138 bpc）。
`8192` 档按 CPU 预算 `NOT_EXECUTED`。

状态字节如实登记（L=4096 档）：`sgc-diffusion` **8192 B 恒定**、
`sgc` 2048、`mamba` 1024、`mdm-base` 384、
`rope-attn` **1048576 B**（KV cache 随 L 线性增长）。
扩散路径状态与 L 无关成立，但与 T 线性：单变量扫里
`steps 4→16` 的 us/tok 从 576.5→3228.0（`docs/SGC_DIFFUSION_SEARCH.md`）。

修正前实现（`SGC_DIFFUSION_REAL_PRE_D3.json`）的 4096 档为
**+0.2117** bpc（CI95 [+0.0552,+0.4858]），两代读数并列保留、不删不藏。

## 3. 纯度与三形式对偶

- `docs/SGC_DIFFUSION_PURITY.json`：**9/9 PURITY_PASS**。
  含新增 3 条：ρ/θ/a/φ 不含 λ 与 x；反时间 IIR 与前向同为固定系数
  二阶递推、无 softmax / 跨槽归一化；时间步嵌入只走乘性增益 / 加性偏置。
  λ 通路经 `_content_branch → self.mem` 接进整段训练前向，
  防 `ste_hash / write_gate` 式死构造。纯 AST 静态复算，无 torch。
- `docs/SGC_DIFFUSION_DUALITY.json`：**DUAL_PASS**，`L_max=1024`。
  `FFT 双边整段 ≡ 前向 IIR + 反时间 IIR` fp32 误差 0；
  `carry=1.0` 终态 ≡ 整段从零递推（0）；
  `carry` 线性可加性（带初态递推 ≡ 整段递推 + 衰减态自由响应）
  最大 6.164e-13。`carry=0.9` 终态衰减偏差 4.56~23.68 如实登记，
  属未验证新假设，不参与 PASS 判定、不写进宣称表。
  不沿用因果单边核的 `<4e-5 / L≤512` 读数。

## 4. 与仓库原推理路径的关系（写进 CLAIMS）

- `sgc_diffusion_enabled=false`：原「O(1) 二阶 IIR 流式」逐 token
  生成，状态与 L 无关，延迟优势成立；既有键、公共 API、数值、
  纯度守卫、流式对偶一律不变。
- `sgc_diffusion_enabled=true`：定长整段迭代精修，状态仍与 L 无关、
  与 T 线性，读出 `O(T·L)`，**流式 O(1) 延迟优势在此路径不成立**。
- 双向核放弃严格因果，原流式对偶读数作废，已按 §3 重做。
- `ρ_m / θ_m` 仍旧固定，`λ` 只走增益/门控，纯度守卫不破；
  与 Mamba selective SSM 的数学分界未跨越。

## 5. 判定

| 门槛 | 结果 |
|---|---|
| 台 B 收窄 ≥50% 且 CI 上界 <0 | **False**（−0.4026 / −0.2903，上界 +1.8692 / +1.9368） |
| 台 A 长度外推不劣于 `sgc` | **False**（4/4 档判负） |
| 纯度 9 条 AST 全绿 | True |
| 三形式对偶成立 | True |
| **结论** | **`DENIED`**（台 B 无收窄 + 台 A 有代价） |

`PARTIAL` 不适用：其前提是「台 B 收窄但 <50%」，本轮收窄为负。

## 6. 诚实边界

1. 本环境**无 torch / 无 GPU**；torch 侧 `simplcore/core/arch/sgc_diffusion.py`
   的构造与运行时对偶 `NOT_EXECUTED`；可跑读数全部来自 numpy 参考实现
   `scripts/diffusion_sgc_numpy.py` / `scripts/diffusion_assoc_train.py`。
2. 台 C 端到端真训等预算仲裁（轴 Z `wall_ratio≈1.0020` 口径）、
   规模化、`MMLU / FLORES / XTREME`、**全部 `NOT_EXECUTED`**，
   永远独立标注，不因本轮结果改变。
3. 训练侧「FFT 双边 Toeplitz」是架构能力描述；numpy 正式台默认
   解析 / IIR 形式，CPU 下 FFT 更慢未采用，**GPU 收益不得自动升级宣称**。
4. 训练中出现过 `np_autograd.py` 的 `divide by zero` /
   `invalid value` RuntimeWarning（见训练日志），最终读数均为有限值；
   如实登记，不隐藏。
   `scripts/claims_index_check.py` 在本分支的干净 checkout 上亦报
   `FileNotFoundError: docs/CI_EQUIV.json`：该文件在 HEAD 中本就不存在
   （`git ls-tree HEAD` 为空），属**既有基线缺口**，非本轮引入；
   不伪造缺失证据来骗过门禁。
5. 不与既有口径互相冲抵：v2 语义联想 `+1.1736 / +1.2829 bpc`、
   `ALL_GATES_UNIFIED.md` 96k/128k 反例、`REAL_CORPUS_PREREG.md` 的
   sgc-h 判输、`FIX_GAIN.md` 的 lr 翻盘口径、`mixer="sgc"` 承载的
   `sgc_u_*` 统一档真训读数，全部各自成立。三份
   `configs/pretrain/general-*.yaml` 仍写 `mixer: sgc-h`，
   是云端已跑过的配方，不冒充新架构的真训证据。
6. 主名 `sgc` 不变，扩散为 `sgc_diffusion_*` 旋钮（`NAMING_POLICY.md`）；
   未新增「字母+数字」迭代名；与 `sgc_omni_enabled` 由
   `config.validate()` 明确互斥，不静默忽略。
7. 失败配置全登记 `docs/SGC_DIFFUSION_SEARCH.md`，两代实现
   （`PRE_D3` / `FINAL`）20 档单变量扫并列保留、不删不挑档。
8. 不撤销 README §9；门禁 100% ≠ 整体生产可用度 100%；
   本次为本地预注册实验，未修改 `EXPECTED_GATES`，未推送云端。

## 8. 实现自查与结论限定（本轮追加，**不改已作出的判定**）

自查动机：外部质疑「判负是否由实现/口径造成，而非扩散-SGC 架构本身」。
以下逐项复算，**预注册门槛与 `DENIED` 判定不改写**，只限定其外推范围。
复算：`python3 scripts/diffusion_budget_diagnostic.py`（诊断，不是新预注册判据）。

### 8.1 主判据扩散臂是简化实现（决定性问题）

台 B 真训主判据用的是 `scripts/diffusion_assoc_train.py` 的
`mix_sgc_diffusion`，**不是** arch 侧 `sgc_diffusion.py`，也**不是**
机制对照台的全量 `diffusion_sgc_numpy.py`：

| 设计机制 | arch 侧 | 机制对照台 | **真训主判据** |
|---|---|---|---|
| D3 谱态跨步复用 `carry` | 有 | 有（`free_response` + 稀疏增量） | **无**：`denoise_eval` 的 `carry` 参数在函数体里从未出现 |
| D4 严格逐槽校验门 `check_gain` | 有 | 有 | **无** |
| D4 高频碰撞槽选择性淘汰 | 有 | 有 | **无**（`frozen_lsh_slots` 只是 LSH 桶号） |
| D4 固定实极点基组 `POLE_BANK` | 常量 | 有 | **无** |
| D4 SGC 原生短程深度因果卷积读出 | 局部卷积 | 有 | 仅 `shift_loc` 局部读出 |
| D4 定容表写入/读出 | `HashBoundedTable` | 有 | **无**：`read = P["E"][:S_SLOTS][slots]` 只是嵌入表前 32 行切片 |

也就是说，**主判据恰恰用了唯一没接上「内容寻址旁路」的那个实现**，
而设计 §5 说台 B「唯一能证伪本方案动机」的前提是
「任意内容映射由反复改写序列 + 哈希定容表精确绑定间接实现」。
⇒ 本轮 `DENIED` **不构成对「过程级内容寻址」动机的有效检验**。
这正是 `docs/WIRING_PROBE.json` 批评过的接线断层类型，被我自己复刻了。

### 8.2 其余实现/口径瑕疵（如实登记）

- **评估泄漏**：`denoise_eval.fwd` 里 `safe = np.where(w >= 0, w, 0)`，
  把 `[M]` 位置替换成 token id 0 后才喂给 `frozen_lsh_slots`，
  于是掩码位置的哈希读出携带 cue 0 身份。方向是引入虚假固定身份，
  不解释为何判负，但属实现瑕疵。
- **训练/评估目标错位**：训练走随机 λ 吸收态掩码、CE 只在 `[M]`
  位置（每 step 约 538 个监督位置，λ=0.5）；评估只挖空 target 位置
  做 T 步精修、取 `TRIG+1` 位置 logits。AR 臂每 step 只有 80 个 TRIG
  监督位置。信号密度与归一化口径均不同，未做口径对齐。
- **同步数 ≠ 等算力**：`sgc_diff` 与 `sgc` 同为 564 步，
  但单步算子（双向 Toeplitz 矩阵乘 vs cumsum）FLOPs 不同；
  严格 `wall_ratio≈1.0020` 等成本仲裁属台 C，`NOT_EXECUTED`。
- **纯度约束的方向性差异**：扩散臂 ρ/θ 固定（设计 D2 纯度要求，
  不是 bug），而对照 sgc 臂 `damp2` 是输入依赖可学极点族；
  这是设计自身的代价，不能靠改实现消除（改了就破纯度守卫）。
- `np_autograd` 的 `divide by zero` RuntimeWarning（§6.4）在放大步数
  的诊断里同样出现，未定位根因，如实登记。

### 8.3 「预算不足」嫌疑：排除，但方向相反

设计 §7.1 自认掩码扩散单 epoch 需最多 16× 算力才匹配 AR 验证 NLL，
所以「用 AR 预算跑扩散臂再判负」是最像"我的口径问题"的一条。
同一份实现、单 seed=3、只拉长步数（warmup / Adam schedule 随 steps
自洽拉长），其余逐字一致：

| 臂 | 步数 | bpc |
|---|---|---|
| `sgc_diff` | 564 | 4.3600 |
| `sgc_diff` | **2256（4×）** | **5.9343** |
| `sgc` | **2256（4×）** | **4.0697** |

均匀基线 `log2(62)=5.954`。扩散臂放大预算后**塌向均匀输出**，
而 sgc 同预算从 4.1617 改善到 4.0697。⇒ 不是亏待预算，
而是这份实现在更长训练下发散/塌缩，指向实现缺陷，不是架构命题。
（`runs/diffusion/SGC_DIFFUSION_BUDGET_DIAGNOSTIC.json`）

### 8.4 结论的正确读法

- **保持**：本轮 `DENIED` 判定、两轮读数、纯度 9/9、对偶 DUAL_PASS、
  失败配置全档，一概不改写、不删档、不按本自查改判据。
- **限定**：`DENIED` 读作「**本轮这份简化实现 + 这份 AR 预算口径**的判负」，
  **不得外推为「扩散-SGC 架构范式 / 过程级内容寻址被证伪」**。
- **仍成立的部分**：纯度与三形式对偶是算子/静态层验证，与真训台的
  实现断层无关，各自成立，但不能替代架构级检验。
- **要真正检验设计动机，需要另开一轮新预注册**：把 D3 `carry` 与
  D4 五项机制接进真训主判据、修掉掩码位置泄漏、对齐训练/评估口径、
  按扩散范式配算力（台 C 等成本），**产物前写死判据再跑**；
  不得用本轮读数按结果挑档或翻案。

## 7. 复现

```bash
python3 scripts/diffusion_purity_probe.py       # 9 条 AST 复算
python3 scripts/diffusion_duality_check.py      # 三形式对偶 + carry 可加性
python3 scripts/diffusion_assoc_train.py        # 台 B 主判据（两轮独立 seeds）
python3 scripts/diffusion_sgc_bench.py --bench assoc   # 冻结机制对照（并列口径）
python3 scripts/diffusion_sgc_bench.py --bench real    # 台 A 长度外推
python3 scripts/diffusion_sgc_bench.py --bench search  # 失败配置单变量扫
python3 scripts/diffusion_budget_diagnostic.py          # 自查诊断（非判据）
```
