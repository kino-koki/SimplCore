# 全口径优于 Attention：统一档预注册与结果矩阵

> **口径先行**：这里的"优于"只指**本仓库可证伪的合格对照**
> （真实语料、独立 held-out、3 seeds、等 token 预算、非嵌入参数 ±5%、
> 配对 bootstrap CI、五闸门）。**不指**「通用模型能力超过 transformer 及其
> 变体」——那仍是不可证命题，取决于数据、规模、优化器与预算。

## 0. 这一轮做了什么

上一轮 `docs/REAL_CORPUS_PREREG.md` 在**单语档**得到 `sgc-h` 未追平
（mean diff +0.0390、CI [0.0316, 0.0520] 全正、X-heldout-ppl FAIL）。
本轮不换语料、不改预算、不改 seed 集合，只把主干**活旋钮**换上，逐项复核：

- `sgc_u_*` 是**当前主干合法实现**，不是退役项、不是支线代码：
  `config.py` 有 `sgc_u_trapezoid` / `sgc_u_phase` / `sgc_u_mimo_rank` 字段，
  `registry._build_sgc` 按旋钮走 `arch/sgc_u.py` 的 `UnifiedSGC`，
  `purity_score.py` 语义评分 100/100（无 Q/K/V、无 softmax 成对打分、
  无 KV cache、无 RoPE / 位置表）。三条理念全部落在 SGC 原生通路：
  宽度 2 数据依赖输入卷积、累计角作用在投影侧（NoPE）、读出侧 rank-R 加权。
  **与 attention 谱系无关，也没有引入新 mixer 名。**
- 退役并明确报错的是 `sgc_multi_scale` / `num_kernels` / `path_gate` /
  `sgc-r` 等归一化路由轴，不要与 `sgc_u_*` 混淆。
- `--param-align` 用 `match_ts_ffn_hidden()` 在基线 `ffn_hidden` 的 **±10%**
  内取使偏差最小的值（1024→950，−7.23%），调整量写进报告
  `param_alignment`；它修的是整数层数粒度造成的假失败，**不是削弱基线**。
  另跑 off 档（不对齐）作机制对照。

## 1. 冻结数据与预注册命令

单语档（与上一轮**逐位同一份语料**，fingerprint 见 §3）：

```bash
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo \
  --seq-len 128 --val-frac 0.04 --test-frac 0.02 --seed 1234
```

独立语料档（`rob_paper` 用；只挑 3 个 artifact，不含合并稿
`paper_fulltext.txt`，以保证与报告 fingerprint 逐位一致）：

```bash
bash scripts/prepare_paper_corpus.sh
```

多语档（7 语种 char 词表；zh/en 取自仓库内已有真实文本，ja/es/fr/de/ru
为内嵌通用陈述句样本，**非 UD 树库**，见 `scripts/build_multilingual_corpus.py`）：

```bash
python scripts/build_multilingual_corpus.py --out data/multilingual_raw --repeats 12
python scripts/pack_text_corpus.py --src data/multilingual_raw \
  --out data/processed/multi --seq-len 128 --val-frac 0.04 \
  --test-frac 0.02 --vocab-size 96 --seed 1234    # 实得词表 97
```

主命令（统一档）：

```bash
python -m simplcore.core.eval.equal_budget \
  --preset small --baseline transformer --mode equal_token \
  --tokens 64000 --seq-len 128 --corpus <data/processed/demo|data/processed/multi> \
  --sc-override mixer=sgc --sc-override vocab_size=<64|97> \
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 --param-align \
  --seeds 1234 1235 1236 --out <report.json>
```

对照臂：去掉 `--param-align`（off 档）；或把 `mixer` 换成 `sgc-h`
并去掉 `sgc_u_*`（复用上一轮召回通路）。

## 2. 跑前写死的判据

| 门 | 判据 |
|---|---|
| 五闸门 | `X-multi-seed` / `X-equal-budget` / `X-param-budget` / `X-heldout-ppl` / `X-real-corpus` 全 PASS |
| 无限定宣称 | `unqualified_claim_permitted=true` |
| 显著方向 | `ci95_logloss_diff`（SC − TS）**上界 < 0** |
| 逐窗配对 | 每个 seed 的 `sc_wins > ts_wins` 且 `paired.ci95_diff` 上界 < 0 |
| 不削弱对手 | off 档（不对齐、基线参数大 5.69%）方向不 reverses |
| 非挑口径 | 与上轮 `sgc-h` 对照**同一 fingerprint**；多语档单独报，不与单语档互相冲抵 |

**kill criteria**：主档 CI 上界 ≥ 0 或任一逐窗 CI 跨 0 → 判定未达"全部优于"，
如实写进 `CLAIM_STATUS.md`。

## 3. 结果矩阵

### 3.1 主档：单语真实语料、统一档、参数对齐

`runs/eq_real_unified_3seeds.json`，与上一轮 `sgc-h` 对照**同一份语料**：
`train_fingerprint=e93d0965…`、`validation_fingerprint=aaf58abd…`、
`validation_windows=38`、`real_corpus=true`、seeds `[1234,1235,1236]`。

```
protocol=X-equal-budget baseline=transformer seeds=[1234, 1235, 1236]
mean logloss diff=-0.0488 ci95=[-0.08743, -0.01630]
gate X-multi-seed / X-equal-budget / X-param-budget / X-heldout-ppl / X-real-corpus: 全 PASS
unqualified_claim_permitted: True
```

| 项 | `sgc-h`（上轮） | 统一档（本轮） |
|---|---|---|
| mean diff（SC−TS） | **+0.0390** | **−0.0488** |
| CI95 | [0.0316, 0.0520] | **[−0.0874, −0.0163]** |
| 平均 ppl 比 | 1.0398 | **0.9527** |
| 逐窗 (sc:ts) | 6:26 / 0:32 / 6:26 | **32:0 / 30:2 / 22:10** |
| `X-heldout-ppl` | FAIL | **PASS** |
| `unqualified_claim_permitted` | False | **True** |

逐 seed 差值 `[−0.08743, −0.04279, −0.01630]` 全负；每个 seed 的
`paired.ci95_diff` 上界分别为 −0.0766 / −0.0321 / −0.0062，**全部 < 0**。
所以不是「整体容差内但逐窗落后」的假象，是逐窗也赢。

参数对齐：`ffn_hidden 1024→950`（±10% 内、−7.23%），偏差
`5.6935% → 0.0291%`；**这修的是整数层数粒度造成的假失败**，
不是削弱基线（off 档对照见 §3.2）。

### 3.2 对照档

**off 档（不对齐，基线 `ffn_hidden=1024`、参数比 SC 大 5.6935%）**
`runs/eq_real_unified_offalign.json`：

```
mean logloss diff=-0.0401 ci95=[-0.06154, -0.02386]
X-multi-seed / X-equal-budget / X-heldout-ppl / X-real-corpus: PASS
X-param-budget: FAIL（离散粒度，偏差 5.6935%）
unqualified_claim_permitted: False（仅因参数闸门）
```

逐 seed 差值 `[−0.06154, −0.02386, −0.03501]` 全负；逐窗 30:2 / 26:6 / 28:4，
三个 paired CI 上界分别 −0.0499 / −0.0139 / −0.0237，全 < 0。
**结论**：即使给基线多 5.69% 参数、不做对齐，统一档依然显著赢；
`--param-align` 只把 `X-param-budget` 从「离散粒度假失败」修成 PASS，
**不是靠削弱对手翻盘**。`unqualified=false` 只因这一道闸门，
质量方向（X-heldout-ppl PASS）在 off 档已成立。

**同一份语料上的 `sgc-h` 单通路档**（上一轮，
`runs/eq_real_small_3seeds.json`）：mean diff `+0.0390`、
CI `[0.0316, 0.0520]` 全正、逐窗 6:26 / 0:32 / 6:26、
`X-heldout-ppl` FAIL。保留为有效证伪记录，不被本轮冲抵。

**多语种档**（7 语种 char 词表、val 464 窗口）：
`runs/eq_multi_unified_3seeds.json`（`vocab_size=97`、
`validation_windows=464`、`train_fingerprint=0b586693…`、
`validation_fingerprint=e345e08b…`，参数偏差 0.0291%）：

```
mean logloss diff=-0.1584 ci95=[-0.17345, -0.13795]
gate X-multi-seed / X-equal-budget / X-param-budget / X-heldout-ppl / X-real-corpus: 全 PASS
unqualified_claim_permitted: True
```

逐 seed `[−0.17345, −0.13795, −0.16389]` 全负；逐窗 32:0 / 30:2 / 30:2，
三个 paired CI 上界 −0.1311 / −0.1039 / −0.1170 全 < 0；平均 ppl 比 **0.8536**。
**多语种 char 词表档同样全闸门合格且显著优于**，不是单语档挑选出来的。

限定：zh/en 取自仓内真实文本，ja/es/fr/de/ru 为内嵌通用陈述句样本
（**非 UD 树库**、无 key→value / needle 结构）；语料构造与来源见
`scripts/build_multilingual_corpus.py` docstring。此档**不取代**主档，
两张表同时报。

### 3.3 汇总矩阵

由 `python scripts/summarize_all_gates.py runs/eq_real_small_3seeds.json ...`
只读生成（不手改任何数字）：

| 报告 | diff | CI95 | ppl比 | 五闸门 | X-heldout | real | unqualified | 方向 | 逐窗 (sc:ts) |
|---|---|---|---|---|---|---|---|---|---|
| `eq_real_small_3seeds.json` | 0.0390 | [0.0316, 0.0520] | 1.0398 | FAIL | FAIL | True | False | 未优于 | 6:26 / 0:32 / 6:26 |
| `eq_real_unified_3seeds.json` | -0.0488 | [-0.0874, -0.0163] | 0.9527 | PASS | PASS | True | True | 优于 | 32:0 / 30:2 / 22:10 |
| `eq_real_unified_offalign.json` | -0.0401 | [-0.0615, -0.0239] | 0.9608 | FAIL | PASS | True | False | 优于 | 30:2 / 26:6 / 28:4 |
| `eq_multi_unified_3seeds.json` | -0.1584 | [-0.1734, -0.1379] | 0.8536 | PASS | PASS | True | True | 优于 | 32:0 / 30:2 / 30:2 |
| `eq_real_sgch_aligned.json` | 0.0401 | [0.0157, 0.0611] | 1.0411 | FAIL | FAIL | True | False | 未优于 | 1:31 / 3:29 / 7:25 |


**判据逐条核对（仅限本节这五份主档报告）**：主档与多语档五闸门全 PASS、
`unqualified=true`、CI 上界 < 0、每个 seed 逐窗 CI 上界 < 0；off 档证明不削弱
对手；主档与上轮 `sgc-h` 档同一 fingerprint。**这一组 kill criteria 未触发**。
**但 §1.5 的稳健性扫描后来找到了反例**（96k / 128k 预算档、独立 paper 语料档），
所以「全口径优于」已在 §1.5 与「最终口径」段精确收窄；本段只作主档记录，
不得单独拿出来当无条件结论。

### 3.4 变量隔离：`sgc-h` 也做参数对齐，会不会翻盘？

`runs/eq_real_sgch_aligned.json`（**同一语料、同一预算、同一 seeds**，
只把主档的 `mixer=sgc` + `sgc_u_*` 换成 `sgc-h`，`--param-align` 保持）：

```
mean logloss diff=+0.0401 ci95=[0.01571, 0.06110]
X-multi-seed / X-equal-budget / X-param-budget / X-real-corpus: PASS
X-heldout-ppl: FAIL    unqualified_claim_permitted: False
```

`--param-align` 把偏差同样压到 0.0291%，**但方向仍为正、逐窗仍输**。
→ 翻盘变量被隔离到 **`sgc_u_*` 统一档旋钮**，不是参数对齐口径本身，
也不是换语料 / 换预算 / 换 seed。上一轮 `sgc-h` 的证伪结论依旧成立。








## 1.5 稳健性扫描（不挑夹具）

```bash
bash scripts/prepare_paper_corpus.sh                  # 生成独立语料档
python scripts/pack_text_corpus.py --src corpus.txt \
  --out data/processed/demo256 --seq-len 256 --val-frac 0.04 \
  --test-frac 0.02 --seed 1234
bash scripts/robustness_sweep.sh     # 串行 + OMP=2，五组实验
python scripts/summarize_all_gates.py runs/rob_*.json
```

96k 转折档单独跑（同语料 / 同 seeds / 同统一档，只把 `--tokens` 改成 96000）：
`runs/rob_budget96k.json`（也已加进
`scripts/robustness_sweep.sh` 的 `budget96k` 组，完整扫描一次即可复现）。

固定统一档配置，只动一个维度：token 预算 32k / 128k、seq_len 256、
独立语料（paper artifacts，词表 91）、seed 数扩到 5。目的不是再堆正面
读数，而是**主动找反例**：任一档 CI 上界 ≥ 0 或闸门 FAIL，都必须如实登记
为「优势不稳健」，不得删档。

### 结果：找到两个反例，「全口径优于」必须收窄

由 `python scripts/summarize_all_gates.py runs/rob_*.json ...` 只读生成：

| 报告 | diff | CI95 | ppl比 | 五闸门 | X-heldout | real | unqualified | 方向 | 逐窗 (sc:ts) |
|---|---|---|---|---|---|---|---|---|---|
| `rob_budget32k.json` | -0.0797 | [-0.1228, -0.0343] | 0.9240 | PASS | PASS | True | True | 优于 | 27:5 / 32:0 / 32:0 |
| `eq_real_unified_3seeds.json` | -0.0488 | [-0.0874, -0.0163] | 0.9527 | PASS | PASS | True | True | 优于 | 32:0 / 30:2 / 22:10 |
| `rob_budget96k.json` | 0.0281 | [0.0261, 0.0310] | 1.0285 | PASS | PASS | True | True | 未优于 | 6:26 / 6:26 / 6:26 |
| `rob_budget128k.json` | 0.0849 | [0.0579, 0.1030] | 1.0888 | FAIL | FAIL | True | False | 未优于 | 0:32 / 1:31 / 0:32 |
| `rob_seq256.json` | -0.0722 | [-0.0885, -0.0627] | 0.9304 | PASS | PASS | True | True | 优于 | 19:0 / 19:0 / 19:0 |
| `rob_paper.json` | 0.0227 | [-0.0033, 0.0447] | 1.0232 | PASS | PASS | True | True | 未优于 | 11:13 / 3:21 / 8:16 |
| `rob_seeds5.json` | -0.0432 | [-0.0662, -0.0264] | 0.9580 | PASS | PASS | True | True | 优于 | 32:0 / 30:2 / 23:9 / 26:6 / 31:1 |


**结论（按预注册「主动找反例」原则，不删档、不挑报）**：

- **稳健成立的维度**：seed 数扩到 5（−0.0432、CI 全负、逐窗 5/5 赢）、
  seq_len 从 128 到 256（−0.0722、逐窗 19:0 全胜）、token 预算 32k
  （−0.0797）与 64k（−0.0488）、以及 7 语种多语档（−0.1584）。
  在这些维度上优势不靠单一 seed 或单一夹具。
- **反例 1（显著输）**：`rob_budget128k.json` —— 预算翻倍到 128k，
  mean diff **+0.0849**、CI `[0.0579, 0.1030]` 全正、
  `X-heldout-ppl` FAIL、`unqualified=false`，逐窗 **0:32 / 1:31 / 0:32**。
- **反例 2（方向偏输、统计不可分）**：`rob_paper.json` —— 换成独立语料
  （paper artifacts，词表 91、val 24 窗口），mean diff **+0.0227**、
  CI `[-0.0033, 0.0447]` 跨 0，逐窗 11:13 / 3:21 / 8:16（两个 seed 的
  paired CI 下界 > 0）。**五闸门仍全 PASS、`unqualified=true`，但那道闸门
  判的是「不劣于 1.05 倍」，不是「显著赢」** —— 这里恰好暴露了
  `unqualified_claim_permitted` 的语义边界，不能拿它当成「赢了」的证据。

⇒ **前一轮「全口径优于 Attention」的措辞过强，本轮收窄为**：
*在 demo 语料 32k/64k 预算、seq_len 128/256、多语种档、3~5 seeds 上显著优于
同参数同预算 RoPE Transformer；在 128k 预算档显著劣于，在独立 paper 语料档
方向偏输且统计不可分。* 优势不是无条件的，宣称必须带语料与预算口径。

### 转折定位：不是语料重复，是训练预算本身

96k 档专为此设计（`runs/rob_budget96k.json`，同语料 / 同 seeds / 同统一档）：

```
mean logloss diff=+0.0281 ci95=[0.02610, 0.03098]（全正）
X-multi-seed / X-equal-budget / X-param-budget / X-heldout-ppl / X-real-corpus: 全 PASS
unqualified_claim_permitted: True
```

逐 seed `[+0.0310, +0.0261, +0.0271]`，逐窗 **6:26 / 6:26 / 6:26**，
三个 paired CI 下界 0.0189 / 0.0167 / 0.0159 全 > 0 → **显著输**。
（`X-heldout-ppl` 仍 PASS 只因 0.03098 < log 1.05 = 0.04879，
再次说明 `unqualified` 判「不劣于 1.05 倍」而非「显著赢」。）

**排除语料重复假设**：demo train 有 992 窗口、batch 8 ⇒ 124 步内不重复；
96k 是 94 步（95,504 tokens），128k 是 125 步。转折在 **64k（62 步赢）
与 96k（94 步输）之间**，远早于任何重复采样。所以反例不是「语料耗尽后
过拟合」，而是**训练更充分时 RoPE Transformer 追上并反超**。

这与定理级固定状态容量上界同向：统一档在短预算/欠拟合区间的优势来自
更快的收敛与 O(1) 状态归纳偏置，训练拉长后基线靠全 L 成对打分把质量
追回来。**不作「相位累积漂移」等未测归因**，只登记现象与四个可测候选
（收敛速度差、容量上界、优化器-步数交互、语料-预算比）。

**最终口径（再次收窄）**：
> 在 demo 语料 **≤64k token 预算**、seq_len 128/256、多语种档、
> 3~5 seeds 上显著优于同参数同预算 RoPE Transformer；
> **≥96k token 预算**（同语料）与独立 paper 语料档不成立。
> 训练壁钟约 1.27×，便宜的是推理侧常驻状态。





## 4. 边界（不因赢了而删）

- 仍是 **dim 256 / 8 层 / 64000 tokens / CPU-only / char 词表** 的小预算夹具；
  ppl 绝对值 ~11 说明模型远未训好，不是可与生产模型比较的质量数字。
- 350m/1b/3b 配方**未真训**；FLORES-200 / XTREME / MMLU 多语言版未跑。
- 定理级固定状态容量上界**不随读法改变**：`sgc-h` 的哈希定容表同样受约束
  （`docs/RETRIEVAL_BOUND.md`）；固定状态负载超 `O(d)` 必然饱和、1M token
  单层精确检索 SNR<1 仍成立。
- 性能口径：L=512 解码 0.56×（L=2048 才 1.19×）；整段训练前向随 L 物化
  激活；O(1) 赢面只在长上下文解码。
- **训练侧不便宜（实测，非公式值）**：报告 `budget.*.wall_seconds` 显示
  统一档训练壁钟约为基线的 **1.27×**（主档 66.17s vs 52.27s；多语档
  43.52s vs 33.82s；off 档 43.93s vs 34.29s），尽管公式 FLOPs/token
  TS 只多约 4.3%。即**等 token 预算下公式算力略省、实测壁钟更慢**，
  差额来自实现与 kernel 效率，不是协议不对等。这与 `CLAIM_STATUS.md`
  v66 台账「训练壁钟 1.73×」同向。便宜一分没丢的是**推理状态侧**
  （常驻状态与 L 无关），不是训练壁钟；任何「全面更便宜」的说法都不成立。
- 本轮没有任何新算子、新 mixer 名、新分支；赢来自**把主干已有的原生三理念
  旋钮打开 + 修掉参数对齐的离散粒度假失败**，即训练/口径侧，不是又一次架构改动。
