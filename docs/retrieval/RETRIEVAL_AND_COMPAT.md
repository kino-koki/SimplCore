# 让检索精度追平/超越 attention，同时保留迁移兼容

> **【主干收敛注记 · 2026-12-15】本文为历史交付 / 设计 / 审计台账，正文数字与结论
> 逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` / ``sgc-h``
> （另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` / ``sgc-bind`` /
> ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK / ``path_gate``
> 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``（兼容层按要求直接删除）。
> 唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``；本文"已落地 / 建议 /
> 本轮"等表述一律按**当时状态**读。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 按「**静态固定状态（O(1) 线性状态）那类设定**」理解。
> 复算：`python3 sidecar_budget.py`（纯标准库）→ `sidecar_budget_results.json`。
> **本文件是设计方案与判据，不是已达成结果。现在不能宣称「已超越」。**

---

## 0. 先把不可能说清（否则方案会立在沙上）

「纯静态 O(1) 状态 + 逐字精确检索超越 softmax attention」**在严格意义上不可同时成立**，三条独立证据：

1. **仓库自述**：2 层探针 SGC **0.398** vs attention **1.000** vs chance 0.125，甚至低于局部卷积 0.427；README 定性「信息论上限，不是调参问题」。
2. **v5 引理 A**：`I(X;θ) ≤ N·b`。对任意 L 长序列做无损 1-of-L 指向需 `Ω(L)` 状态（仓库 `SNR≈√(S/L)` 同向）。
3. **表达力层级**（Ye et al., arXiv 2602.01763）：0 层 full attention 的混合网络**严格弱于**有 full 的，有 full 的又**严格弱于**纯 full attention [citation:6]。

所以「超越」不能理解为表达力层级上的超越——那是被证伪的。**唯一合法的目标**是：

> 在**同等算力/显存预算**下，检索精度 ≥ 同参 full attention 的 `−1σ`，并在**长度外推**（训练 2K–8K、测 32K/128K）上超过它。

这个目标是可达的：full attention 在固定预算下上下文受限、外推掉点；而有界精确记忆旁路在 128K 上不掉点。2026 年三条独立路线都指向同一处：HOLA 的「海马体」旁路 [citation:2][citation:11]、3:1–6:1 混合栈 [citation:3][citation:5]、Log-Linear Attention 把 O(1) 扩到 O(log T) [citation:13]。

---

## 1. 推论 Ω-2：用率失真绕开 Ω(L)，且不违反引理 A【条件推论，非定理】

引理 A 禁止的是 `H(X|θ)=0`（**无损记忆整段序列**）。但 needle / MQAR 类任务的失真函数只对 **K 个关键关联**计损，`K≪L`，其余 token 允许有损：

```
R(ε) ≈ K·log₂(L) + K·v        v = 2·d·16 bit（key+value, bf16）
```

| L | K=1 的 R(ε) | 其中索引信息 |
|---:|---:|---:|
| 8K | 4109 bit (0.50 KiB) | 13.0 bit |
| 32K | 4111 bit | 15.0 bit |
| **128K** | **4113 bit (0.50 KiB)** | **17.0 bit** |

**L 翻 16 倍，所需记忆只多 4 bit**。⇒ `B ≥ K` 即可，不必 `Ω(L)`，不违反引理 A。这就是「静态状态也能做精确检索」的数学依据：不是记住全部历史，是**按任务失真保留少数关键关联**。

⚠️ Ω-2 是**条件推论**：依赖「任务失真只计 K 个关联」这个假设。跨任务（如逐字长串复制，K 很大）会退化，必须实测，不能当定理写。

---

## 2. 三层架构（沿用仓库已有 memory/sidecar.py 方向）

| 层 | 职责 | 状态 |
|---|---|---|
| **L0 SGC 谱全局卷积** | 可压缩的长程结构 / 趋势 | **36,868 B 恒定**，O(L log L) |
| **L1 sidecar 精确记忆** | 存「不该压进状态」的关键关联 | 有界 `B` 槽 × 512 B |
| **L2 锐化读取** | 让缓存做 argmax 而非软平均 | 无状态 |
| **门控 g_t** | 简单 token 走 SGC，关键 token 走 sidecar | 标量/层 |

**L1 写入**：用 **surprise**（SGC 预测残差 / 谱系数更新幅度）做淘汰分数，保留「最改变状态的 token」而非最近 token。这是 HOLA 已验证的关键点：importance eviction 在 340M 上同时改善 PPL 与长上下文检索，recency 不行 [citation:2]。

**L2 是最大杠杆**：缓存路径必须**解耦 RMSNorm-γ**，不能复用 SGC/线性状态的 L2 归一化 q/k——否则 cache logits 太小、softmax 近均匀，精确记忆退化成「又一次有损平均」。HOLA 消融：46M 上仅这一改动 PPL 70.10→59.5（−15.3%），多键容量约 2× [citation:7]。

### 状态账（必须改口径）

| B | sidecar | 合计 | 仍是 1M-KV 的 |
|---:|---:|---:|---:|
| 256 | 128 KiB | 164 KiB | 1/767,232 |
| **512（推荐）** | **256 KiB** | **292 KiB** | **1/430,916** |
| 2048 | 1 MiB | 1060 KiB | 1/118,706 |

`B` 固定 ⇒ **常驻状态仍与 L 无关（对 L 是 O(1)）**，但不再是 36,868 B。申请表必须改成：

> 「核心状态 36,868 B 恒定 + 有界旁路 B×512 B；合计 292 KiB，为 1M KV（~120 GiB）的 1/430,916」

**禁止再写绝对「无 KV 缓存 / 无外部记忆」**——这正是前面几轮提醒过会被评审一问就卡的口径。

---

## 3. attention 兼容层（为 Qwen3-1.7B 迁移）

目标：**只换 mixer，不动 embedding / FFN / norm / LMHead**，输出形状与 `Qwen3Attention` 逐维一致，可直接替换。

### 3.1 形状契约（踩过的坑要避开）

| 项 | Qwen3-1.7B 口径 | 注意 |
|---|---|---|
| 张量布局 | `[B, Hq, S, D]`（head 在 seq 前） | 不能按 `[B,S,H,D]` 灌 [citation:16] |
| GQA | `Hq=16`, `Hkv=8`, `g=4` | KV head 用 `repeat_interleave(g)`，不是 `repeat` [citation:16] |
| `head_dim` | **128，显式读 config** | 不能 `hidden_size // num_attention_heads`：Qwen3-14B/32B 有显式 head_dim 陷阱 [citation:12][citation:14] |
| QK-Norm | q_norm / k_norm 在投影后 | Qwen3 `attention_bias=false` 走 QK-Norm 分支 [citation:10] |
| RoPE | 在 QK-Norm **之后** | 归一化与旋转顺序不能反 [citation:14][citation:16] |
| packed 权重 | `qkv_proj → q/k/v`、`gate_up_proj → gate/up` | 按 shard_id 拆，别整块塞 [citation:10] |
| 词表 | `tie_word_embeddings` 小模型共用 | 别重复分配 lm_head [citation:10] |

### 3.2 适配器

```
AttentionCompatibleMixer(q, k, v, causal=True) → [B, Hq, S, D]
  ├─ q/k → SGC 谱基投影（保持 L2 归一化，供状态更新）
  ├─ q/k → 解耦 RMSNorm-γ 的【缓存查询路径】（只用于 sidecar 读取）
  ├─ SGC 前向 → h_sgc                      (L0)
  ├─ sidecar.read(q_cache) → h_exact       (L1+L2)
  └─ out = g_t·h_exact + (1−g_t)·h_sgc     (门控)
```

**两套 q/k 必须分开**：状态更新要单位范数才稳定；缓存读取要锐化 logits 才能 argmax。混用是 HOLA 明确点出的失败模式 [citation:2][citation:7]。

### 3.3 反假迁移（硬判据）

仓库 `verify_arch.py` 的 `delta_sgc` 判据专门堵「310/310 逐字节相同、`sgc_mixer.coef` 被忽略」。扩展到旁路：

- `delta_sgc > 0`：谱系数真的参与前向
- **`delta_sidecar > 0`**：开/关旁路输出有显著差异（防「旁路存在但门控恒 0」）
- `delta_sidecar` 在 needle 任务上显著大于在非检索任务上（防「只是加了个常数偏置」）
- 数值等价回归：因果掩码、GQA 分组、prefill/decode 两种 `Sq<Skv` 形态、`scale=1/√D` [citation:16]

---

## 4. 迁移支线不能作精度证据（这条必须守住）

Qwen3-1.7B → SimplCore 的能力主要来自 teacher。**任何下游表现无法归因给 SGC/sidecar**；`MODEL_CARD` 已写「验证的是架构兼容性与可训练性，不声称更强」，这句是边界，别越过。

所以规模阶梯要**两条路分开**：

| 阶段 | 规模 | 目的 | 允许的主张 |
|---|---|---|---|
| S0（已有） | 202,036 参数 / 2 核 CPU | 机制可实现 + gradcheck | 可训练性 |
| **S1【推荐先做】** | **340M from-scratch / 15B tok** | 冻结语料跑 §5 全套判据 | **检索精度比较（归因干净）** |
| S2 | Qwen3-1.7B 迁移 | 接口兼容 + 数值等价 + 防假迁移 | 兼容性/可训练性，**不作精度证据** |
| S3 | 1B×24h 对照 Mamba2 / 单张 4090D | 不占申请额度 | 同预算对照 |
| S4 主预算 | 7B from-scratch / 141.4B tok / 8×H800 ≈38 天 | 规模泛化 + 外推 + 多卡 | 需多 seed 配对 CI |

S1 选 340M 是因为 HOLA 的 340M/15B tok 是现成外部锚点（Wikitext PPL 22.92 vs Transformer++ 26.88、FDA +72%、RULER 32K 长度鲁棒）[citation:2][citation:7]——**那是别人的结果，只能当可行性参照，禁止写进申请表当成我们已达成的指标**。

---

## 5. 可证伪协议（把「超越」写死）

**设计**：冻结语料 / 参数偏差 ≤5% / 同 token 预算 / ≥5 seeds / 配对 bootstrap CI（复用 `core/eval/equal_budget.py`）。

**三基线**：同参 full softmax attention、Mamba2、Gated DeltaNet（或 KDA）。

**任务**：MQAR；Needle @ 8K / 32K / **128K**（训练 2K–8K，测 16× 外推）；FDA / SWDE / SQuAD 精确提取；逐字长串复制；Wikitext PPL。

**接受判据（全部满足才写「超越」）**
1. 32K needle ≥ full-attention 均值 `−1σ`（配对 CI 下界）
2. 128K 外推衰减**小于** full attention
3. PPL 不劣于 full attention `+2%`
4. `delta_sidecar` 显著 > 0
5. `B=512` 时合计 ≤ 300 KiB 且对 L 恒定

**拒绝判据**：只在短序列赢、128K 掉点；`delta_sidecar≈0`；去掉 RMSNorm-γ 后收益消失（说明只是平均不是检索）；改 recency 淘汰后无差异（写入策略没贡献）。

**四组消融**：纯 SGC（去 sidecar）／recency 替代 surprise／去 RMSNorm-γ 锐化／门控固定 0.5。三张图：长度–精度、长度–PPL、B–精度。

**样本量量级**（独立两比例近似，配对设计实际更小）：`p0=0.90, δ=+0.05` 约 **436/臂**；`p0=0.80, δ=+0.05` 约 **907/臂**。别用 50 条 needle 就下结论。

---

## 6. 与既有理论材料的衔接（避免自相矛盾）

- `THEORY_CONSOLIDATED.md` 的引理 A / 定理 Ω **不变**：Ω-2 是「放宽任务失真定义」的**条件推论**，不是新定理，也不是推翻。
- `APPLICATION.md` 需改三处：① 定位补「有界精确记忆旁路，O(1) 状态为选择性寻址器」；② 删绝对「无 KV 缓存」，换成 292 KiB 口径；③ 主预算里 S1（340M from-scratch 检索 A/B）与 S2（1.7B 迁移 demo）分列，后者标「不作架构有效性证据」。
- `claim_registry.md` / `number_freeze.md`：新增 `B=512 / 292 KiB / delta_sidecar / 0.398→待复测`，探针旧值保留但标「旁路前基线」。
- **不要**把 HOLA / Kimi Linear / Jamba 的数字写成我们的结果；纯引用为外部可行性锚点 [citation:2][citation:3][citation:5]。

---

## 7. 期望与风险（如实）

- **最可能的结果**：追平 full attention 的短序列检索，在 32K/128K 外推上**超过**它（因为 full 在固定预算下掉点），同时常驻状态只占 1/430,916。这是「同等预算下超越」，不是「表达力超越」。
- **主要风险**：SGC 是跨序列 FFT 全局算子，旁路写入分数（谱残差）与 token 级 surprise 未必对齐，可能选错关键 token；`g_t` 若学成恒 0/1 会退化成单边；128K 上 `B=512` 可能不够（K 变大时 Ω-2 的 `B≥K` 失效），要扫 B∈{256,512,2048}。
- **别先上 7B**：S1 的 340M from-scratch 是归因最干净、成本最低的一关。它不过，后面全不用跑。

---

## 8. 一句话

**纯静态 O(1) 状态逐字精确指向 attention 是被信息论和表达力层级双重禁止的；合法路径是把 O(1) 状态降级为「选择性寻址器」、挂一个 292 KiB 的有界精确记忆旁路（surprise 写入 + 解耦 RMSNorm-γ 锐化读取），并用率失真把「无损记忆全序列」放松成「按任务保留 K 个关键关联」——这不违反引理 A。兼容层保留 Q/K/V/GQA/QK-Norm/RoPE 全套形状契约让 Qwen3-1.7B 能灌进去，但迁移只验接口，检索超越的判决必须交给 340M from-scratch 的多 seed 配对 A/B。**
