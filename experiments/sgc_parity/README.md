# exp/sgc-purity-parity —— 完全 SGC 纯度下追平 attention

这个分支只回答一个问题：

> 在**一个 attention 模块都不许有**的前提下，纯 SGC 能不能在等预算下追平
> 参数对齐的 Transformer？

注意它问的不是"能不能加一点注意力补精度"。凡是需要 attention 才能拿到的提升，
都不属于这个分支，属于另一个显式 hybrid 分支。本分支的产出必须是一个**推理时
连一个注意力算子都没有**的 checkpoint。

## 四条不变量

1. **纯度**：学生永远是 `SimplCoreModel`。每一档都过
   `assert_pure_config(cfg)` + `assert_attention_free(model)` 实例级复核；
   `tests/test_purity_isolation.py` 把"产品线不得导出 attention""教师只能待在
   `simplcore.core.eval.equal_budget`"钉成 CI 断言。
2. **单变量**：阶梯每一档相对上一档只改一个开关，其余冻结。事后归因才成立。
3. **预算口径**：等 token / 等 FLOPs 由 `equal_budget` 账本满足，参数对齐 ≤ 5%。
   没有口径的数字不进账本、不引用。
4. **成本同框**：追平必须在吞吐上站得住。靠多花墙钟时间换来的同等困惑度，
   是"用时间买精度"，不算架构收益。

## 追平判据（`protocol.judge`）

三条同时成立才判 `parity`：

| 检查 | 阈值 | 含义 |
| --- | --- | --- |
| `ppl_within_tolerance` | `ppl_sc / ppl_ts ≤ 1.02` | held-out 困惑度不劣于基线 2% |
| `paired_ci_not_worse` | `ci95(sc−ts) 上界 ≤ 0` | 逐窗配对 bootstrap 统计上不劣 |
| `throughput_floor` | `sc/ts ≥ 0.90` | 等 token 下吞吐不掉队 |

任一预算/纯度检查不过直接判 `invalid`（数字不可引用）；口径过但质量/成本不过判
`not_yet`。裁决里带 `claim_scope`，明确"这句话只在哪个 preset/seed/口径下成立"。

## 阶梯（`ladder.RUNGS`）

| 档 | 唯一改动 | 假设 |
| --- | --- | --- |
| `L0-native` | 无（原生 SGC） | 全部对照的零点 |
| `L1-kernel-norm` | `sgc_kernel_norm=analytic_l2` | 读出处能量归一回读，注入幅度不随长度漂移；零新增参数 |
| `L2-path-gate` | `sgc_path_gate=True` | 三路（长程/局部/瞬时）softmax 路径门，逐位置因果 |
| `L3-inst-nonlin` | `sgc_inst_nonlin=True` | 瞬时项 `feed·SiLU(u)`，补内容寻址的非线性入口 |
| `L4-logspace` | `sgc_rho_param=logspace` | 极点可到 1−ρ~1e−8，为长记忆做准备（本档不拉长 `decay_max`） |
| `L5-route` | `mixer=sgc-r` + `groups/topk` | 谱专家 MoE 路由，无 token↔token 打分，O(1) 状态不变 |
| `L6-bind` | `mixer=sgc-bind` | 定容 O(S·D) 硬 FIFO 绑定记忆（注意见下） |

`L6` 与 `L5` 之间是两处改动（`sgc-bind` 不支持 `logspace`，`validate()` 会直接拒绝，
只能退回 `sigmoid`）。所以 `L6` 只与 `L0` 做独立对照，不与 `L5` 逐位归因——这一点
写在 `Rung.hypothesis` 里，不是事后解释。

## 蒸馏（`distill.py`）

attention 只以教师身份出现的唯一合法路径：

```
T-teacher  参数对齐的 TS，正常训练到预算（上限 + 教师）
S-ce       纯 SGC，只用硬标签 CE（= 现状）
S-kd       纯 SGC，CE + T²·KL(teacher‖student)
```

三臂同 token、同超参、同 seed 序列；教师 `eval()` + `requires_grad_(False)`，
永不进学生。跑完看 `delta.kd_minus_ce_ppl_ratio`：如果 KD 把差距搬过来了，
说明差距是"可迁移的知识"；如果搬不动，说明差距是架构性的，得回头看阶梯哪一档
的假设错了。

## 跑法

```bash
# 单档（默认 smoke，CPU 可跑）
python -m experiments.sgc_parity rung --name L0-native --tokens 12000

# 阶梯：跑到第一个不达标就停
python -m experiments.sgc_parity ladder --preset small --tokens 20000000 \
    --corpus data/processed/tuan_zh

# 蒸馏
python -m experiments.sgc_parity distill --preset small --tokens 20000000 \
    --corpus data/processed/tuan_zh --temperature 2.0
```

产物：

- `runs/sgc_parity/<rung>.json` —— 完整报告 + 裁决 + 纯度取证
- `runs/sgc_parity/ledger.jsonl` —— 一档一行，含 config hash / git commit / 判决
- `runs/sgc_parity/distill.json` —— 三臂报告 + 配对 CI

`runs/` 在 `.gitignore` 里；账本要入库就把 JSONL 拷到 `experiments/sgc_parity/ledger/`。

## 本地 smoke 的实测读数（**不是结论**）

CPU / `preset=smoke`（dim=32、2 层、合成语料、12k token）实测：

| 档 | ppl ratio | 配对差 sc−ts | 吞吐 sc/ts | 判决 |
| --- | --- | --- | --- | --- |
| `L0-native` | 0.9370 | −0.0651 | 0.504 | `not_yet`（成本） |
| `L1-kernel-norm` | 0.9368 | −0.0653 | 0.452 | `not_yet`（成本） |

质量上 SGC 更好、32/32 窗全胜；但吞吐只有基线的一半——**在 dim=32 的 CPU 上
FFT 常数开销和 Python 调度完全盖过渐近优势**。这不是"SGC 慢"的证据，也不能
反过来当"追平"的证据：小 dim + 合成语料两者都不可外推。

蒸馏 smoke（9k token）：`S-kd` ppl ratio 0.9387 vs `S-ce` 0.9413，Δ≈0.002，
同量级噪声。三条结论都欠采样，只证明流水线通了。

**要出结论必须换**：真实语料（`--corpus`）、`preset=small` 以上（dim≥256）、
DCU/GPU 实测吞吐、≥3 seeds（`equal_budget.run_multi_seed_comparison`）。
本分支的判据在 CPU 小模型上只会给出 `not_yet`，这是设计如此——它不让人拿
玩具档位去宣称追平。

## 与主线的关系

- 本分支**不改** `simplcore/` 任何产品线代码；只加 `experiments/sgc_parity/`，
  外加 `pytest.ini` 一行 testpaths。
- 本分支的结论若要回灌主线，只允许以"配置默认值 + 文档数字"的形式回去，
  且必须附真实语料 + 多 seed + 等预算账本；不允许把教师或 attention 带回去。
