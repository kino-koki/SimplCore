# 收口后诊断预注册：把「出口」的定性解释变成可证伪的数字

> 本文件在**任何读数产出之前写定**。**不是第五轮架构迭代**：不开新臂、
> 不改判据、不改算子、不改 `FINAL_PREREG.md` 的 I0–I8、不写 `docs/CLAIMS.md`、
> 不按结果挑档。它只做一件收口该做的事：把 `FINAL_REPORT.md` 里
> 「判别输入必须与 LSH tag 同族，或上规模化真训」这个**定性出口**
> 用纯测量检验——支持就给数字，不支持就如实登记解释被证伪。

## 1. 待检验的定性断言（逐字摘自 FINAL_REPORT）

> 修法 C 把校验门改写成 `σ(κ·(cos−0.5))`、κ=1.5√TD，数值上完全复现原门
> 的解析边界……但余弦的**输入分布**换了……冻结的 GELU 低秩特征与 LSH
> tag 投影不是同族方向分布，静态项还带来恒定偏置，类内/类间余弦间隔
> 小于原 tag ⇒ 召回掉 0.17。

可证伪的三条推论（产物前写定，**全部测、全部列**）：
- **P-a** 端口方向的类间误放行率高于原 tag 方向；
- **P-b** 端口方向的类间判别间隙更小；
- **P-c** GELU 低秩方向与 tag 方向不同族（余弦近 0），且静态项占比不小。

## 2. 口径（与召回台单一真源，产物前写定）

复用 `longctx_sgc_bench`（B）的 `Codec` / `make_task` 与
`final_port_probe`（FP）的 `FinalPortArm`，**不改任何实现**：

- `seeds = {1,2,3}`；每 seed `codec = B.Codec(1000+sd)`（与召回台同源），
  `rng = np.random.default_rng(9000+sd)`；
- token 池：`3` 条 `B.make_task(rng, 256, 4)` 的序列，取**不同 token id**
  排序后前 `N=32` 个，`x = codec.E[id]`；
- 对每个 x 计算：
  - `tag = codec.codes(x)[1]`（单位化 `tanh(tag_proj@z)`，槽里存的就是它）
  - `direction = unit(GELU(x·W1)·W2)`（端口归一化方向）
  - `raw_port = (direction + q̄) ⊙ gv`，`gv = σ((x·Wg1)·Wg2)`
  - `port = unit(raw_port)`（cosine 模式真正用于判别的向量）
- 判别边界**两者都是 cos > 0.5**：原门
  `σ(12·(dot/√TD − 0.5/√TD))>0.5` ⇔ `cos(tag_i,tag_j)>0.5`；
  端口门 `σ(κ·(cos−0.5))>0.5` ⇔ 同边界。所以**可以直接比误放行率**，
  不需要重新标定阈值（κ 的解析等价已在 FINAL_PREREG §0 写定）。
- 类内对：同一 token id 的 tag / port 是确定性函数 ⇒ cos 恒 1，两类门都
  完美类内，无需测量（如实说明，不拿来凑数）。
- 类间对：`N(N−1)/2 = 496` 对 × 3 seeds = **1488** 对，全部计入，不抽样、
  不挑档。

> **代次说明（产物前修订，发生在任何正式读数产出之前）**：初稿取
> `N=48`，但合成召回任务的词表只 `V=64`、filler 池为 `32..63`（32 个）、
> `pairs=4` 只引入 4 个 key，3 条序列的可达不同 token 数实测仅 **42**
> （三个 seed 一致），故 `N=48` 不可达、脚本在写结果文件前即报错退出。
> 正式读数尚未产出，遂把 `N` 改为 **32**（≤ 42 的可达上限），并同步
> 类间对数；**推论 P-a/P-b/P-c、六条读数、§4 判定式一字未动**，
> 不按可达性挑 seed、不扩词表、不改台架。

## 3. 六条描述性读数（产物前写定）

| 记号 | 定义 |
|---|---|
| `fa_tag` | 类间 `cos(tag_i,tag_j) > 0.5` 占比（原门误放行率） |
| `fa_port` | 类间 `cos(port_i,port_j) > 0.5` 占比（端口门误放行率） |
| `gap_tag` | `1 − q90(类间 cos tag)` |
| `gap_port` | `1 − q90(类间 cos port)` |
| `cos_dir_tag` | `mean cos(direction, tag)`（同族性） |
| `static_share` | `mean ‖q̄⊙gv‖ / ‖raw_port‖`（静态项贡献） |
| `cos_port_tag` | `mean cos(port, tag)`（并列登记） |

逐 seed 全列出 + 汇总均值；`q90` 用 `np.quantile(..., 0.9)`。

## 4. 判定（证伪型，无 PASS/FAIL 硬闸）

> 若 `fa_port > fa_tag` **且** `gap_port < gap_tag` **且**
> `|cos_dir_tag| < 0.3` ⇒ 记 **SUPPORTED**：定性解释获实测支持，
> 出口"判别输入需与 LSH tag 同族"有了数字依据。
>
> 否则记 **NOT_SUPPORTED**：如实登记定性解释未获实测支持，
> **不改写 `FINAL_REPORT.md` 的原句、不新增架构结论、不重跑架构臂**。
>
> 无论哪种结果：`FINAL_CHECK.json` 的 6 PASS / 3 FAIL、`PORT_CHECK.json`、
> `WIRING_RANK_CHECK.json`、`CHECK.json` 以及 `docs/CLAIMS.md` 原表行
> **全部不动**；判定本身不构成质量宣称，也不改变"不视为 SGC"的收口结论。

## 5. 边界

- 纯测量、只读既有实现；无 torch ⇒ 不改 `sgc_h_long.py`、
  不实例化 `GateCache`、97 个 torch 测试仍 `NOT_EXECUTED`。
- 冻结混合器 + 闭式 ridge 机制对照口径；2 vCPU 无 GPU；
  token 池来自合成召回任务（V=64、L=256），不外推到真实语料/规模化真训。
- 与四轮迭代、`longctx_sgc_bench` / `real_corpus_sgc_bench` 既有各台
  **并列登记、不冲抵**；§9 不撤销；署名恒 `kino-koki`；`main` 不动。
