# 真实语料等预算预注册：sgc-h 对 RoPE Transformer

> **本文件是预注册 + 可复现命令，不是"已超越 attention"的宣称。**
> 它回答的是前几轮反复悬着的那一句：通用 LM 质量这一栏，架构改动给不了，
> 只能靠真训。这里给出第一份 `claim_eligible_real_corpus=true` 的合格对照。

## 0. 为什么这一步是唯一诚实的入口

`synthetic` 上的 X-mqar 读数只证明「联想召回机制成立」。要谈"代替 attention
的通用建模能力"，必须在**真实语料、独立 held-out split、非嵌入参数 ±5% 对齐、
同 token 预算、配对验证窗、多 seed** 的口径下报困惑度。`equal_budget.py` 的
`claim_eligible_real_corpus` 开关就是这个闸门；本实验首次把它翻成 true。

## 1. 冻结数据与配方

```bash
python scripts/pack_text_corpus.py --src corpus.txt --out data/processed/demo \
  --seq-len 128 --val-frac 0.04 --test-frac 0.02 --seed 1234
```

- 语料：仓库内 `corpus.txt`（240 KB，Shakespeare 戏剧文本，字符级）
- 词表 64（恰好与 `smoke`/`small` preset 的建模口径兼容），`eos_id=63`
- split 按文档划分：train 306 篇 / 992 窗口，val 13 篇 / **38 窗口**，test 6 篇 / 28 窗口
- val 窗口 ≥ 16，满足 `X-heldout-ppl` 的 `minimum_heldout_windows`

## 2. 预注册命令（三 seed）

```bash
python -m simplcore.core.eval.equal_budget \
  --preset small --baseline transformer --mode equal_token \
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \
  --sc-override mixer=sgc-h --sc-override vocab_size=64 \
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
  --seeds 1234 1235 1236 --out runs/eq_real_small_3seeds.json
```

**为什么是 `small` 而不是 `smoke`**：`smoke`（dim=32 / 2 层）下 sgc-h 的
内容通路参数（1284）相对总量占比过大，非嵌入参数偏差 15.3%，过不了
`X-param-budget` 的 ±5% 闸门。`small`（dim=256 / 8 层，vocab 覆盖为 64）下
偏差 **4.80%**，闸门 PASS。这是口径选择，不是挑对己方有利的规模。

`--param-align` **不开**：它会把 baseline 的 `ffn_hidden` 在 ±10% 内微调，
实测把偏差从 4.80% 推到 9.58%，反而破坏对齐。

## 3. 预注册判据（跑之前写死）

| 门 | 判据 | 不通过怎么写 |
|---|---|---|
| X-equal-budget | 两臂消费同一窗口流、同 token 预算 | 报告如实列 FLOPs 差额 |
| X-param-budget | 非嵌入参数偏差 ≤ 5% | 不得引用 ppl 数字 |
| X-heldout-ppl | `ppl_sc / ppl_baseline ≤ 1.05` 且 val 窗口 ≥ 16 | 记"未达标" |
| 配对逐窗 | `ci95_diff`（sc − baseline）**不跨 0** 且方向为负 | 记"整体在容差内但逐窗落后" |
| 多 seed | ≥ 3 seeds、报 aggregate 与 CI | `unqualified_claim_permitted` 保持 False |

**kill criteria**：三 seed aggregate 的 `mean_logloss_diff_sc_minus_baseline`
CI 下界 > 0 → 判定「在真实语料等预算下 sgc-h 的 held-out 对数损失显著劣于
同预算 RoPE Transformer」，如实写进 `CLAIM_STATUS.md`，不得用 synthetic 召回
读数冲抵。

## 4. 已跑读数

### 单 seed 前哨（seed=1234，同命令、`--seeds` 换成 `--seed`）

```
tokens: sc=62992 ts=62992  flops ratio baseline/sc=1.0895
ppl: sc=11.8019 transformer=11.4146  ratio=1.0339
paired: sc_wins=6 ts_wins=26  ci95_diff=[0.0217, 0.0452]
gate X-equal-budget: PASS / X-param-budget: PASS / X-heldout-ppl: PASS
unqualified_claim_permitted: False
```

**解读（三条都不能省）**：
1. 三道闸门全 PASS，整体困惑度比 1.0339 落在 1.05 容差内 → 按仓库自己的
   口径属于"不劣于"；
2. 但**配对逐窗是 6:26、CI [0.0217, 0.0452] 全为正** → 逐窗对数损失上
   Transformer 显著更好，"整体容差内"是窗级平均与 ppl 非线性变换造成的，
   不等于逐窗打平；
3. `X-equal-budget` 里 FLOPs 比 1.0895 是 baseline/SC，即**等 token 下
   sgc-h 少用约 8% FLOPs**，这是效率侧读数，不是质量侧读数。

### 三 seed aggregate（已跑完，`runs/eq_real_small_3seeds.json`）

```
protocol=X-equal-budget baseline=transformer seeds=[1234, 1235, 1236]
mean logloss diff=0.0390 ci95=[0.0316, 0.0520]
gate X-multi-seed: PASS / X-equal-budget: PASS / X-param-budget: PASS
gate X-heldout-ppl: FAIL / X-real-corpus: PASS
unqualified_claim_permitted: False
```

逐 seed 差值 `[0.0334, 0.0520, 0.0316]`（sc − baseline，正即 sc 更差），
`mean_ppl_ratio_sc_over_baseline = 1.0398`。

**判定（§3 kill criteria 已触发）**：
- `ci95_logloss_diff` 下界 **0.0316 > 0** → 在真实语料、等参数、等 token 预算、
  独立 held-out、3 seeds 口径下，`sgc-h` 的 held-out 对数损失**显著劣于**同预算
  RoPE Transformer；**"真正代替 attention"在这一档未成立**，如实写进
  `CLAIM_STATUS.md`，不用 synthetic 召回读数冲抵。
- 均值 0.0390 小于 `maximum_permitted_logloss_diff=0.04879`（= log 1.05），
  但 `X-heldout-ppl` 在 multi-seed 口径下要求 **CI 上界也不越界**，上界 0.0520
  越界 → FAIL。这个更严的判据是仓库原有实现，不是事后改的。
- `X-real-corpus: PASS` 说明这份报告**有资格**谈真实语料质量；结论是**输了**，
  不是"没数据"。`unqualified_claim_permitted` 保持 False。

**没输掉的部分**：X-multi-seed / X-equal-budget / X-param-budget 全 PASS，
即实验本身合格、口径干净、参数对齐 4.80%；效率侧另见
`docs/HASH_CORE_C.md`（C99 索引核心 2.6–14.4× 加速）。

> **后续翻盘（不改本表任何数字）**：在**逐位同一份语料、同一预算、同一 seeds**
> 下打开主干 `sgc_u_*` 统一档旋钮并修掉参数对齐离散粒度假失败后，
> mean diff 从 +0.0390 翻到 **−0.0488**、CI 全负、五闸门全 PASS。
> 见 `docs/ALL_GATES_UNIFIED.md`。本表仍是「`sgc-h` 单召回通路」的有效证伪记录，
> 不被冲抵、不删除。

## 5. 边界

- 这是 **64k token 预算、dim=256/8 层、字符级 64 词表** 的小规模真训，
  与 350M/1B/3B 配方、真实 BPE 词表、多语言语料无关，不外推。
- 参考臂是仓库内评测专用 causal Transformer（带 RoPE、GQA 无关项已对齐），
  **不是** Qwen/Llama 等生产模型；"代替 attention"在这里只指这个同预算基线。
- 本实验不证明也不否证「规模化后能否打平」；那需要真跑配方 + 数据配方 +
  蒸馏初始化，属于下一步。
- 所有数字来自 CPU 实跑，报告含 `train_content_fingerprint` /
  `validation_content_fingerprint`，可独立复算。
