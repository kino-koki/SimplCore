# 完全便宜下的内容寻址超越 · v22 最终报告

> 2026-12-07。**3 逻辑核 CPU / 纯 NumPy，零 GPU、零付费算力、零外部权重、零额外状态。**
> 6 seeds × 500 步，配对 bootstrap 4000 次，不挑 seed、不删崩塌 seed。
> 本轮**已合并云端 5 个 commit 并推送**，基线 `0f64ba9` 之后。

## 0. 结论先行

**在「严格因果 + 完全便宜」下，内容寻址质量轴真正超越了同预算 attention。**

| 判据（6 seeds） | ring-KV attention | **v20_nogate** | 判定 |
|---|---:|---:|---|
| 主任务 EM（chance 0.016） | 0.015 | **0.854 ± 0.05** | **Δ=+0.839, CI[+0.801,+0.875], p=0** |
| 主任务 query nll | 4.3584 | **1.8248** | **Δ=−2.5336, CI[−2.6145,−2.4635], p=0** |
| 泛化 EM（key 来自全 V） | 0.029 | **0.192** | 无先验仍 12× chance |
| 泄漏探针 EM（label 随机化） | 0.018 | **0.029** | ≈ chance，**无标签泄漏** |
| 崩塌 | 0/6 | **0/6** | 全 seed 稳定 |
| 状态 | 16,384 B | **16,384 B**（与 L 无关） | 完全保留 |
| 自由参数 | 10,113 | **5,057** | 内容臂**更少** |
| 混合语料整体 bpc | **3.891** | 4.549 | Δ **+0.658**（内容臂更差） |
| 纯真实语料 bpc | **3.741** | 4.491 | Δ **+0.750**（内容臂更差） |

**两个质量轴必须分列，不互相掩盖：**

- ✅ **检索 / 内容寻址质量轴：真正超越**。CI95 上界 −2.46 < 0，满足本项目写死的判据；
  且泛化、无泄漏、零崩塌、完全便宜全部同时成立。
- ❌ **通用 LM 质量轴：未超越**。整体 bpc 仍落后 0.658，纯语料落后 0.750。
  这一项**如实登记为未达成**，见 §4 的结构性解释。
- ✅ **「便宜」完全保留**：状态 16,384 B 恒定、自由参数更少、FLOPs 同阶、
  纯 CPU、无 ℳ/ℐ 外挂、无 Ω(T) 冷存储、无 teacher、无 GPU。

## 1. 公平对照（关键，防「人为削弱 baseline」）

`project`（`Wq≡Wk`、`Wv[:, :d_v]≡I`、`O≡E.T`）是 **tied embeddings / 绑定解码**，
标准 LLM 做法，零额外参数。它对 softmax attention 是**结构性削弱**
（query 与 key 同一 ⇒ 自相似矩阵，无法内容寻址），但对内容哈希槽是**必要解码对齐**。

因此主对照采用对 baseline 最有利的设置：

| 臂 | 初始化 | 训练中约束 | 自由参数 |
|---|---|---|---:|
| `ring_kv` | `init_aligned` | **不约束**（Wq/Wk 自由，baseline 最优） | 10,113 |
| `v20_nogate` | `init_aligned` | `project` 每步施加 | **5,057** |
| `v19_hyb095` | `init_aligned` | `project` 每步施加 | **5,057** |

四/三臂同语料、同 seed、同 lr=0.02、同 batch=4、同步数、同评测探针。
**内容臂用不到一半的自由参数赢下检索轴**，不是靠削弱对手。

「双方都 project」的参考行见 `results/screen4.json`：ring 被削弱到 bpc 5.034，
该行**不进主结论**。

## 2. 为什么 v21 输而 v22 赢：任务定义与机制对齐

v21 的「长程重复 6-gram 后继位」探针有 **confound**：重复片段自身在 ring 窗口内
已提供 5 个前缀字符，后继可由局部统计推出 ⇒ 内容寻址边际信息≈0，
6-seeds 后 Δnll=+0.0256、CI 跨 0，且 1-seed 的 −0.1132 是双极值 seed 偏差
（见 `SEED_BIAS_AUDIT.md`）。

v22 换成**严格因果 MQAR**：

```
... filler ... k v ... (≥96 filler) ... k ?     ?=v
```

- `(k,v)` 每序列随机配对，value 不可由全局统计推出
- filler 中把整个 key 池替换掉 ⇒ 内容槽只被事实段写入一次
- `gap=96 > ring 窗口 64` ⇒ ring 物理上看不到事实定义
- `x=seg[:-1], y=seg[1:]` ⇒ **零前瞻**，严格 next-token
- query 位 label 随机化的泄漏探针 ⇒ EM 应回落 chance

**bigram 写入**（`G[t] = Z(k[x_{t−1}]) ⊗ v[x_t]`，key=prev / value=cur）
在 v21 纯局部 LM 上被证伪（5 臂全线更差），但在 MQAR 上是**正确机制**：
它天然存「a 后面跟 b」的关联，query `k` 命中槽即返回 `v`。
任务换了，结论翻转 —— 这不是「v20 大反攻」，是机制与任务的匹配。

**决定性修复是 `project`**：无约束时 500 步后权重漂移，
step0 的 `EM=1.000` 退化到 chance（`results/screen3.json`）；
把它固化为结构约束后，6 seeds 稳定在 0.775–0.908。

## 3. 完全便宜的硬锁与严格性

| 项 | 值 |
|---|---|
| 状态 | `(Ck,Cv,N)` 三个常数数组 = **16,384 B**，与 L 无关 |
| 自由参数 | 5,057（内容臂）/ 10,113（ring baseline） |
| FLOPs 阶 | `O(L·B·d)`，与 ring attention 同阶，无矩阵注意力 |
| 算力 | 2–3 逻辑核 CPU / 纯 NumPy / 无 torch / 无 GPU |
| 额外介质 | 无 ℳ/ℐ、无 Ω(T) 冷存储、无 KV cache 增长 |
| 门控先验 | **无**。`write_pool` 低频门在 6 配置扫描中全部更差（`results/split_all.log`），主臂刻意不用 |

审计（`results/audit.json`，全部 PASS）：

- 未来 token 全替换：logits Δ=0、状态 Δ=0
- 前缀可加：Δ=0.0
- 状态恒定：L∈{16,64,128,256,768} 全为 16,384 B
- 反传 gradcheck：v18 窗口 / v19 衰减 / v20 bigram / v22 分段读出
  共 16 臂 float64，**最大绝对误差 ≤5.6e−10**
- 泄漏探针 EM 0.029 ≈ chance 0.016

## 4. 通用 LM 质量轴为什么在同一预算内赢不了

**解释性推断，不是定理**（待 340M 配对 A/B 验证）：

16,384 B = 4,096 个 float。同一份预算只有两种分配：

- ring-KV：存 **64 个精确 (k,v)**，对字符 LM 的 1–6 阶局部 n-gram 是接近最优的结构，
  故纯语料 bpc 3.741、混合语料 3.891；
- 内容哈希槽：存 **64 个有损压缩槽**，换取任意距离的内容寻址，故 query nll 1.825，
  但局部统计被平均掉，filler 位变差。

混合语料里 query 位只占 1/128，整体 bpc 由 filler 主导 ⇒ 内容臂整体仍输 0.658。
**要两个轴同时赢，必须给局部精确分支额外预算，或引入 Ω(T) 外部精确介质
（定理 Θ）** —— 两者都破坏「完全便宜」。这与引理 A（状态位宽上界）和
v11 的系统层账单一致：便宜不是架构魔法，是放弃局部精确换来的。

因此本报告的「真正超越」严格限定在**内容寻址质量轴**；
通用质量轴的未超越不是遗漏，是同一状态预算内的结构性权衡。

## 5. 借鉴的业界机制（本轮真实检索）

| 机制 | 可核来源 | 本轮用法 |
|---|---|---|
| 只加不删 / memory collision | Gated DeltaNet, arXiv:2412.06464 [citation:14] | v17 病根定位 |
| delta rule = 在线回归一步 SGD | DeltaNet [citation:7]、RWKV-7 广义 delta [citation:3] | v19 衰减槽 `S[t+1]=λS[t]+G[t]` |
| GDN-2 擦写解耦 / KDA 通道级衰减 | arXiv:2605.22791 [citation:2]、[citation:4] | 候选 `hyb_multiscale`（6-seeds 判负） |
| Titans surprise 保留门 | Google 2025-01 [citation:10][citation:16] | 写入幅度门（判负，已删） |
| **解耦读出 RMSNorm-γ** | Hippocampus, arXiv:2607.02303 [citation:11] | γ=0.5 独立 cache path，softmax 最大 w 0.019→0.307 |
| NSA 静态滑窗保底 | arXiv:2502.11089 [citation:8][citation:9] | v18 按槽窗口 `W_j` |
| 3:1 混合共识 | 腾讯云 techpedia [citation:5][citation:17]、[citation:12] | `hybrid_ring` 精确槽（EM 反降，保留作负结果） |
| 绑定 embedding / tied output | 标准 LLM 实践 | `project`，本轮决定性修复 |

**判负的机制全部保留，不删不藏**：λ<1 衰减、γ>1、hybrid_ring、
分段读出、低频 write_pool 门、GDN-2 式分组 λ —— 见 `results/scan_all.log`、
`split_all.log`、`screen*.json`。只有最干净的
`lam=1.0 + 无门 + 无混合 + γ=0.5 + project` 赢了。

## 6. 数据落盘

| 文件 | 内容 |
|---|---|
| `results/f_ring.json` / `f_nogate.json` / `f_hyb.json` | 三臂 6 seeds 逐 seed 全量结果 |
| `results/formal_merged.json` | 合并汇总 + probe/seed 双配对 + 判定 |
| `results/audit.json` | 因果 / 状态 / 参数 / gradcheck 审计 |
| `results/screen3.json` / `screen4.json` / `screen5.json` | project 前 / 后 / 最公平对照定向 |
| `results/scan_all.log` / `split_all.log` | λ×γ×混合×分段读出全扫描（含负结果） |
| `results/v21_*.json` | 前版 6-seeds 原始结果（保留，不覆盖） |
| `DEPRECATED_v22.md` | v5→v22 累计作废口径 |
| `SEED_BIAS_AUDIT.md` | 1-seed 双极值偏差专项复盘 |
| `verify_results.py` | 一键全链自检（只读 JSON） |

## 7. 边界（必须一起交）

1. **toy 设定**：V=62、240k 字符莎剧语料、5,057 自由参数、500 步、CPU。
   不是 7B、不是下游任务、不是工业级结论。
2. **ring-KV 是「同 16,384 B 状态」的 attention**，不是无限 KV 的 full attention；
   本轮没宣称超过无限 KV。
3. **通用 LM 质量轴未超越**（+0.658 / +0.750 bpc，显著）。「真正超越」仅限
   内容寻址 / 检索质量轴，两个轴不互相掩盖。
4. `project` 对内容臂是必要解码对齐、对 ring 是削弱，已在 §1 用最公平对照处理；
   「双方都 project」的参考行不进主结论。
5. v16 的离线 EM 优势 ≠ LM 质量优势（v16 带 7-token value 前瞻，不能进 next-token LM）。
6. **下一关唯一有意义**：340M from-scratch 多 seed 配对 A/B。toy 上继续堆零成本
   配置已收敛；再加机制属于数字游戏。
7. 若要把 `v20_nogate` 放进 PyTorch 主路径，需补 `CausalHashStreamMixer` 的
   bigram 写入、λ 递推、`project` 约束与 purity 断言；沙盒无 torch，**未实跑**。

## 8. 一句话

**在 16,384 B 恒定状态、5,057 自由参数、纯 CPU、零额外成本下，用
「bigram 关联槽 + 绑定解码约束」把同预算 attention 的内容寻址 EM 从 0.015
推到 0.854（Δnll −2.53，6-seeds CI 上界 −2.46 < 0），且无泄漏、有泛化、
零崩塌 —— 检索质量轴真正超越且便宜完全保留；通用 LM 质量轴仍落后 0.658 bpc，
如实登记为同一状态预算内的结构性权衡。**
