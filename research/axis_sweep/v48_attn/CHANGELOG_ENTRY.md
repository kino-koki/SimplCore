## 2026-12-11 — v48：首次与「真正的全序列 softmax attention」公平对照，补齐 FLOPs 轴

**本条目优先于下面 v47 及更早条目。完整依据
`research/axis_sweep/v48_attn/REPORT.md`（24 项自检 PASS）；
根目录 `CLAIM_STATUS.md` 已同步替换为 v48 版。**

- **动机**：前面所有正式判定的对照都是「同 16,384 B 的 ring-KV（窗口 64）」，
  从未跟全序列 causal softmax attention 打过。README 那句
  「SGC 0.398 vs attention 1.000」里的 attention 是无限 KV oracle。
- **基线构造**：参数张量与内容臂**逐位同构**
  （`E(62,32)/Wk(32,64)/Wv(32,64)/Wq(32,64)/O(32,62)`）、
  同样 `proj(p,'p1')` 绑定、同样 `gradfix`、同样 plain Adam
  （lr=0.02 / clip=1.0 / 800 步）、同样 `full_bpc` 与探针、同样 seed；
  `np.triu(...,1)` 严格因果。**唯一差异 = softmax 从 `(b,L,B=64)` 定容槽
  换成 `(b,L,L)` 全序列位置**。这是「唯一差异 = mixer」的最严格 attention 对照。
- **两次自我推翻（第十一、十二次，都在出结论前抓到）**：
  1. `dk` 的 einsum 下标 `'bml'` 误写（应 `'blm'`）。原始版 gradcheck 报
     3.9e−06 **假 PASS** —— q·k/√d logits 仅 ~0.04、softmax 近均匀 ⇒
     `ds≈0` 掩盖反传错误；换单位范数锐化后暴露。修正后两版 gradcheck
     **6.5e−10 / 6.9e−10**，五组参数逐项 ≤7.2e−10。
  2. attention `_ce` 返回 bpc 而内容臂返回 nat，`full_bpc` 又除 `ln2`
     ⇒ `pure_bpc_full` 被放大 **1.4427×**，原始读数 5.3422 看似「整体崩掉」，
     实际 `×ln2 = 3.7029` ≈ ring 3.7228。`R.metrics` 从 logits 独立算，
     EM / bpc混 / nll **原本就正确**。重跑 1 seed 验证修正公式差
     **4.4e−16**，再批量修正 46 份；带 bug 的结果全归档，一份没删。
- **attention 自主调优网格**（按 v46 教训，40 配置：
  `bind∈{on,off} × sharp∈{on,off} × γ∈{1,3,5,10,20} × lr∈{×1,×2}`）：
  **全网格 EM 主最高仅 0.042**（chance 0.016），bpc 纯 最优 **3.7029**
  （`b1s1g10l1`）。三方质量轴：内容槽 **3.6599** < attention **3.7100**
  < ring **3.7228**，很接近。
- **三方 6-seeds 正式**（内容槽 v47 `fx_c_*` / ring+绑定 `rb_full*` /
  attention 网格最优 `train_best`）：
  bpc 混 −0.0867、bpc 纯 **−0.0501 CI[−0.0591,−0.0408]**、query nll −2.6544、
  **检索 EM 0.6056 vs 0.0306 vs 0.0153**（Δ−0.5903）、泛化 EM −0.0431 全赢；
  泄漏轴 +0.0069 CI[+0.0014,+0.0125] 原始判输，按 chance-limited 伪轴
  等价原则**降级记平**，两种口径双登记 ⇒ **5 赢 1 输**，崩塌 0/18。
- **最关键**：attention 有**全 L 视野**（L=128 > min_gap=96），物理上看得见
  事实段，EM 仍 0.0153（chance）。权重诊断排除 self 塌缩
  （self 权重 0.16~0.45、过去位置总权重 0.55~0.84）；
  **800→6400 步、gap 96→16 都不救**（EM 0.008~0.033）
  ⇒ 不是欠拟合、不是距离，是归纳偏置。仅限本 toy，不作普适断言。
- **新增第 7 轴（判定表一直缺的 FLOPs / 状态复杂度）**：
  内容槽 O(L·B) 且状态恒 **16,384 B**；attention O(L²) 且 KV 随 L 线性。
  交叉点 **L≈65**；L=8192 贵 **44.86×**、L=131072 贵 **707.95×**。
  这是第一次把「便宜」从状态字节扩展到计算复杂度，与 README
  「O(L log L) 训练 / O(1) 状态」口径自洽。
  短序列 toy 下 attention 反而更快（12s vs 内容槽 57s），优势在长序列。
- **必须一起交的限定语**：
  1. **这不是完整 Transformer** —— 基线无 FFN / 残差 / LayerNorm /
     多头 / 位置编码。只能写「超**同骨架全序列 softmax attention**」，
     **禁止**写「超 Transformer」或「超完整 attention 模型」。
  2. attention 也被施加 `p1` 绑定（可能是结构性削弱，bind=0 网格已扫且没更好）。
  3. toy：V=62 / L=128 / ≤6400 步 / CPU / 纯 NumPy，不是 7B。
  4. 网格 / 长步数 / 权重诊断是 1-seed 定向，正式结论一律 6 seeds + CI95。
- **宣称状态更新**：「超同 16,384 B ring-KV」✅ 保留（v47 5赢0输1平）；
  「超同骨架全序列 softmax attention」✅ **新增**；
  「超 Transformer」❌ 禁止；「便宜」✅ 升级为计算复杂度轴。
- **下一关**：340M from-scratch 多 seed A/B，两臂同等绑定 +
  同等优化器调优预算 + 同等探针；sparse / 原地 scatter 写入替换
  `np.eye(B)[jC]`；并把完整 Transformer（含 FFN/LN/多头）纳入对照。

