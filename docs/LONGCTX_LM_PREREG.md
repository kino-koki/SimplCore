# 两轴攻坚预注册判据（产物生成前固定）

> 依据《SimplCore 超越工程档案》混合开发：把档案里**换了六次杠杆/区制**得到的
> 三条最有效机制（解析读出融合、复现预算/慢极点、冷存查询元数据 `f2`），
> 与 SGC 原生内部杠杆（解析核 Toeplitz 并行、极点库扩谱、θ 解冻）混合，
> 攻两个最差的轴：**LM 建模「看似 loss 降了但根本学不会」**、**长上下文仍打不过 mamba**。
> 判据在 `scripts/longctx_lm_bench.py` 中固定，产出 JSON 后**不得修改判据**。

## 1. 为什么这两个轴最差

- 档案 §6.3：`native` 端到端真训 **loss 降 1.7829 而 EM 归零**；§7.2 密集监督
  loss 降 3.698 而 EM 仍 0.028；§7.3 阳性对照证明连可表达内容寻址的矩阵态在
  同预算也学不动 ⇒ **loss 曲线不构成"学会了"的证据**。
- 档案 §1.3 / 仓库 §9：96k/128k 预算档显著劣于、独立 paper 语料方向偏输；
  `dominance_scorecard` 鸽巢结论未被推翻。若长上下文确实打不过 mamba，
  则「O(1) 常驻状态」这条价值主张需要直接检验，不能只报短窗 bpc。

## 2. 轴 A：LM 是否真的学到内容（可证伪，不看 loss）

**局部统计基线**：只从 `train` 取语料 bigram 条件分布（Laplace α=0.1），
不泄漏 `val`。逐位置比较 `-log₂ P_model(tgt)` 与 `-log₂ P_bigram(tgt|prev)`。

- `A1` `long_range_gain > 0`：长程区（`t ≥ L/2`）且局部不可预测
  （`P_bigram < 0.1`）位置上，模型相对 bigram 的改善为正。
- `A2` `long_range_advantage > 0`：该改善减去近距离局部可预测位置的改善为正。

**`A3`（核心硬判据，直击"loss 降 ≠ 学会"）**：**前缀替换检验**。
保持目标区、长度与局部 bigram 统计完全不变，把 `t < L/2` 的前缀用另一个
窗口的前缀替换（`np.roll(..., 1, axis=0)`），比较目标区 NLL：

- `model_context_delta = NLL(换前缀) − NLL(原前缀)`，正 ⇒ 读出依赖前缀；
- `bigram_context_delta` 同法对照（bigram 只看前一个 token，故仅
  `t = L/2` 一个边界位置受影响，量级很小且被 excess 精确扣除）；
- `excess = model_delta − bigram_delta`，逐窗配对 `bootstrap_ci(n=4000, seed=20261217)`；
- **A3 成立 ⇔ excess 的 CI95 下界 > 0**，即前缀依赖无法被局部统计解释。

这是档案 §1.2「严格因果：扰动未来不改过去」契约的**反面用法**；也直接检验
O(1) 常驻状态在长上下文里是否仍承载信息。A1/A2 只作定位辅助，**不得**单独用来
宣称"学会了"。

## 3. 轴 B：长上下文与 O(1) 是否兑现

- 三臂**串联** `sgc → mamba → transformer`，同参数账（32800 非嵌入，逐位一致）、
  同语料、同优化器、同 seeds `(0,1,2)`、同评估窗口。
- `eval_len ∈ {128, 256, 512}`，逐 seed 逐窗对齐配对 bootstrap。
- **两张表全列出、不得冲抵**：
  - `equal_steps`：三臂各 200 步；
  - `equal_compute`：sgc 200 步的 wall-clock 预算给 mamba/transformer 补步数，
    步数由**产物生成前 20 步探测**固定，不按结果挑档。
- 对手臂对称给各自最快实现（`mamba_parallel_scan=True`）；sgc 用 Toeplitz
  解析核批量并行（轴 7 已登记 FFT 更慢未采用）。
- `B1` 同算力三长度 `sgc_vs_mamba` CI95 **上界 < 0**；
  `B2` 同算力三长度 `sgc_vs_transformer` CI95 上界 < 0。
- `O1` sgc 的 `excess` > mamba：O(1) 状态在长上下文上真的兑现了优势；
  若长度增大会让 sgc−mamba 变差或 excess 衰减，则如实判负。

**判据解释**：CI 上界 < 0 才算赢，下界 > 0 算输，跨 0 记"平"；单个新档不得
与旧档合并后择优报；`bootstrap_ci` seed 固定 20261217。

## 4. 混合杠杆（全部保持契约）

| 档案来源 | SGC 内实现 | 契约 |
|---|---|---|
| §5.2 L2 解析读出融合（唯一主贡献） | `sgc_gate_skip`（基线已开）+ `sgc_state_query` 读出通道 | 零新增参数、无打分 |
| §4 复现预算 / 相变律 | `sgc_pole_expand=8`、`sgc_pole_weight=slow` | ρ 常数 ⇒ LTI，状态 O(K·d) 与 L 无关 |
| §8.4 最小充分形态 `f2`（冷存查询元数据） | `sgc_state_query`：常驻状态 vs 当前 query 的余弦相似度调制读出 | 不缓存历史 token、无跨槽归一化 |
| §6 统一可训练架构 | `sgc_pole_train`（复用 W3 切片）、`sgc_theta_train` | 参数账逐位不变 |
| 仓库 §13.3 状态账 / FFT↔IIR 对偶 | `_iir_kernel_analytic` + `_toeplitz_conv` | 双路径前向/梯度逐位对偶 |

**硬契约不变**：无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、
无 RoPE / 位置嵌入表、无随 L 增长的 KV cache；状态转移 LTI；严格因果。

## 5. 暂停条件（继承档案 §7.4）

tiny 台**停止搜配置**：9 档混合杠杆探路全列出后，不再靠加旋钮找"赢"；
正式档只做**三臂对称对照 + 可证伪判据**。要重开配置搜索，需至少两档规模
与强基线对称调参。

## 6. 诚实边界

- tiny 规模（62 字符词表 / d64 / 2 层 / 200 步 / 128 窗）；350m/1b/3b 未真训、
  FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- 两表、三长度、各台**各自成立、不得冲抵**；与轴 6/7 公平仲裁、§1.1 冻结+ridge
  机制对照、档案 13 档矩阵互不冒充。
- 判据 `gates` 如实登记 `true/false`，**不按结果修改判据、不挑档报**。
- README §9 诚实边界不撤销；门禁 100% ≠ 整体生产可用度 100%。
