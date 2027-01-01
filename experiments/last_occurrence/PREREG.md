# 预注册：定容表「最早写入」vs「最近一次出现」覆写

> 本文件在跑实验**之前**写死，判据不因结果调整。
> 只对照已有哈希定容表的**淘汰规则**，不引入任何 attention / softmax /
> Q-K-V 投影 / KV cache；状态仍是 `(S+1)(code_dim+tag_dim)` 的定容表，
> 与 L 无关，O(1) 契约与纯度口径均不动。

## 0. 来源与边界

外部工作 Ledger（*Sublinear KV-Cache Attention via Token Last Occurrences*，
DOI 10.5281/zenodo.25079615）用「保留每种 token 最近一次出现 + 永久删除旧条目」
把 KV cache 压成亚线性，并靠跨层中继保住信息。它的算子是 softmax attention
+ RoPE + 随 L 增长的稀疏 KV，**整套不能融入本仓库**（会破 O(1) 与纯度）。

唯一可对照的是它的**淘汰规则语义**：本仓库 `sgc-h` 的 LSH 位码桶号相当于
「token 类型」，现默认 `sgc_h_first_write=True` 用 insert-if-absent（最早一次
写入胜出）；`False` 走 cummax（同桶最近一次写入覆写）。后者正是
last-occurrence 在定容表上的对应物，且**代码路径本就存在**，无需新算子。

## 1. 冻结配置

两臂唯一差异 = `sgc_h_first_write`（`True` / `False`）。其余逐字相同：

- `mixer="sgc-h"`, `dim=64`, `num_layers=2`, `num_bases=32`,
  `sgc_init_mode=linear`, `sgc_kernel_norm=analytic_l2`
- `sgc_h_slots=128`, `sgc_h_code_dim=16`, `sgc_h_tag_dim=16`,
  `sgc_h_probes=2`, `sgc_h_ste_hash=False`, `sgc_h_seed=0`
- 官方 harness `simplcore.core.eval.mqar`，`--hash-last-write` 只翻这一个旋钮
- 3 seeds：`0, 1, 2`；`lr=1e-3`, `batch=32`, `device=cpu`

任务档（全部为 X-mqar 协议下的显式参数，不冒用历史别名）：

| 档 | pairs | filler | vocab | steps |
|---|---|---|---|---|
| T1 标准 | 4 | 0 | 32 | 120 |
| T2 长训 | 4 | 0 | 32 | 300 |
| T3 高负载 | 8 | 128 | 128 | 300 |

复现命令见 `prereg.py` 顶部 `CMD` 常量；每档每臂一份原始 JSON。

## 2. 预注册判据（跑前写死）

**G1 结构性前置**（不过则整个对照不作数）：
- 两档 `streaming_state_bytes(1)` 相同，且 L=1/64/512/4096 取值不变；
- `last` 档整段 / 分块 / 流式三形式输出与终态逐位一致（max|Δ| < 1e-5）；
- `first` 档整段 ↔ 流式逐位一致（既有分块跨块差异是已知边界，单列不掩盖）；
- `assert_registry_pure()` / `assert_attention_free()` 全绿；
- 源码 AST 扫描：`hsgc.py` 无 `softmax` / `scaled_dot_product_attention` /
  `MultiheadAttention` / `kv_cache` / `RoPE`。

**G2 kill criteria**：`last` 在任一档的 3-seed 均值低于 `first` 超过 0.05
⇒ 判定 last-occurrence 覆写不利，维持既有默认，不进推荐路径。

**G3 采纳门槛**（须全满足才允许改默认值）：
- 至少 2/3 档 `last` 均值 ≥ `first` + 0.02；
- 无任一单 seed 出现 `last` 低于 `first` 超过 0.20 的崩盘；
- 三形式逐位对偶对所有 seed 成立。

否则结论写「对照完成、默认不变」，只登记读数，不包装成能力提升。

## 3. 报告口径

逐 seed 报 acc、均值、std、逐 seed 差 `last−first`、壁钟；不报总平均掩盖
单档差异。synthetic 读数带 `claim_eligible_real_corpus=false` 性质，
**只作机制/召回证据，不说明语言建模质量**；与真实语料等预算表互不冲抵。
