# 定容表淘汰规则对照：结论「默认不变」（预注册 G2 kill）

> 判据在 `PREREG.md` 跑前写死；原始 JSON 每档每臂一份 + `aggregate.json`。
> 本轮只对照已有哈希定容表的**淘汰规则**，未引入任何 attention / softmax /
> Q-K-V 投影 / RoPE / KV cache；状态仍是 `(S+1)(code_dim+tag_dim)` 定容表，
> 与 L 无关，O(1) 与纯度口径未动。

## 0. 结论

**last-occurrence 覆写在本架构上被证伪，既有 `sgc_h_first_write=True`
（insert-if-absent）维持默认。**

外部工作 Ledger 用「保留每种 token 最近一次出现 + 永久删除旧条目」把 KV
cache 压成亚线性，靠**跨层中继 B→D→Q** 让被删的信息绕道存活。本仓库的定容
表没有跨层中继、也没有随 L 增长的稀疏 KV：同桶的高频 filler 一旦允许覆写，
会直接把先前建立的真绑定冲掉。T3 高负载档正是这个失效模式的实证。

## 1. 三档 3-seed 读数（官方 X-mqar harness）

| 档 | first 均值 | last 均值 | Δ(last−first) | 逐 seed Δ | first std / last std |
|---|---|---|---|---|---|
| T1 标准 (120 步) | 0.9876 | 0.9648 | **−0.0228** | +0.0117 / −0.0156 / −0.0645 | 0.0064 / 0.0251 |
| T2 长训 (300 步) | 0.9818 | 0.9837 | +0.0020 | +0.0098 / +0.0078 / −0.0117 | 0.0093 / 0.0103 |
| T3 高负载 (pairs=8, filler=128, vocab=128) | 0.9655 | **0.0189** | **−0.9466** | −0.9492 / −0.9316 / −0.9590 | 0.0106 / 0.0009 |

T3 的 `last` 三 seed 全停在 loss ≈ 4.20（≈ ln 64，chance 1/64 = 0.0156），
即**从未学会绑定**；不是方差大，是稳定崩盘。T1 的 `last` std 是 `first` 的
近 4 倍，也符合「覆写规则让结果依赖 filler 出现顺序」。

## 2. 判据逐条

| 门 | 结果 |
|---|---|
| G1 结构性前置 | **PASS**：两档 `streaming_state_bytes(1)` 同为 33664 且跨 L 恒定；`last` 档三形式输出与终态逐位一致（3 seeds，< 1e-5）；`first` 档整段↔流式逐位一致；`assert_registry_pure` / `assert_attention_free` 全绿；`hsgc.py` 无 softmax / SDPA / MultiheadAttention / kv_cache / RoPE |
| G2 kill criteria | **FAIL（触发 kill）**：T3 均值低 0.9466，远超 −0.05 阈值 |
| G3 采纳门槛 | **FAIL**：仅 1/3 档 Δ ≥ +0.02（实际 0 档），且 T3 单 seed 差值 −0.93~−0.96 远超 −0.20 崩盘线 |

`verdict: default unchanged (comparison registered)`。

## 3. 顺带修掉的两个真 bug（对照逼出来的）

1. **cummax 档终态结算凭空填满整张表**：`forward` / `chunk_forward` 原用
   `torch.isfinite(finf)` 判有效槽，但 cummax 空槽标记是 `0`（有限值），
   于是被当成位置 0，前向返回表的非零行 258 vs 流式的 157。统一为
   `isfinite & (finf > 0)` 后，`last` 档终态与流式逐位一致（< 1e-6）。
2. **分块读出被 `have` 乘掉**：`chunk_forward` 在块内无写入时读继承表，
   随后却乘 `have=False` 把读出置 0，跨块续跑整段丢掉前一块绑定。改为
   `valid = have | 继承槽非空` 后，`last` 档三块输出与整段**逐位相等（0.0）**。
3. 分块 first-write 语义新增 `occupied` 掩码（继承表已占用槽禁止块内覆写）。

**诚实边界**：`first` 档的分块跨块差异是**既有缺陷**（改动前 fwd/chunk 差
1.88、终态差 5.33；改后 0.96 / 3.90，减半但未清零）。本轮未消除，
`test_hsgc.py` 只锁住它已成立的整段↔流式逐位一致，不掩盖分块残留。

## 4. 不改的东西

- 默认 `sgc_h_first_write=True`、注册表四个 mixer、`_MIXER_CLASS_PATHS`、
  C99 索引核心 `htc.py`（仍是 first-write insert-if-absent）。
- `mqar.py` 新增 `--hash-last-write` **默认关**，历史读数逐位可复现。

## 5. 口径边界

- 全部为 synthetic X-mqar 读数（`claim_eligible_real_corpus=false` 性质），
  **只作召回机制证据，不说明语言建模质量**；与 `docs/REAL_CORPUS_PREREG.md`
  的真实语料等预算表、与 `docs/FIRST_FULL_GATE_TABLE.md` 互不冲抵。
- 壁钟（3 seeds 合计，CPU）：T1 21.9 / 20.1 s，T2 48.0 / 48.5 s，
  T3 169.7 / 161.0 s；两臂参数量逐档完全相同（T1/T2 134,730，T3 140,874）。
- 这不是「Ledger 不行」的结论：Ledger 的 1/1125 KV 削减、RULER 90.3%、
  PG19 16.91 是它自己口径下的成果。这里只说明**它的淘汰规则语义移植到
  无跨层中继的定容表上不成立**。
