# 原生突破：isoFLOP 两档规模预注册判据（产物生成前固定）

> 用户要求：**一直给它做好，让它在原生模式下真正超越、突破自己，让 LM 建模真实学到东西**。
> 依据《SimplCore 超越工程档案》§7.4 停止条件——tiny 台不再搜旋钮，
> **换区制**：接上 §8.4 最小充分形态 `f2`（冷存查询元数据），并做
> **至少两档规模 + 强基线对称对照**后再判。
> 判据在 `scripts/native_breakthrough_bench.py` 与本文档中固定，
> **产出 JSON 后不得修改判据、不挑档、两表全列出**。

## 1. 上一轮留下的精确缺口

`docs/LONGCTX_LM_FORMAL.json` 四判据全 False，报告 §5 定位：
> O(1) 常驻状态几乎不携带前缀信息；缺的是「按内容取址」的元数据可见性；
> §8.4 的 f2 只实现了「状态-查询余弦」这一弱代理，不是真正读
> `store.table` 的元数据 ⇒ 下一轮明确的可执行缺口。

本轮实现该缺口，且**不越原生契约**：

- 冻结 LSH 位码（12 bit，S=512 槽，CD=16 压缩码）→ 确定性硬路由 `j=base%S`
- 写入规则 = 仓库 §5.1 原生五项之一：**写键取前驱 token 桶号、值为当前 token 压缩码**，
  `insert-if-absent`（最早一次写入）
- `f2` = 当前 query 桶号**单槽 gather** 的槽内容与 query 的最优相似度，
  配 `cold_vec` 作**固定维直接注入**（谱态融合 / `_content_residual` 同形）
- 两个零参数原生通道：`sgc_cold_store`（读出侧 f2 门 + 槽内容注入）、
  `sgc_cold_inject`（f2 调制注入幅度，让命中位置在 LTI 谱核里留可衰减痕迹）
- 整段用 **prefix-min + gather 向量化**（仓库 §6 的 `scatter_ + cummin + gather` 同族），
  与逐步流式表维护逐位一致；严格因果、状态 `O(S·CD)` 与 L 无关

**契约不变**：无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、
无 RoPE / 位置表、无随 L 增长 KV cache；`a=2ρcosθ`、`b=−ρ²` 常数 ⇒ LTI；
f2 是冻结确定性元数据（不进参数账、不进 tape、不改变状态转移），
梯度只经被调制的 `u` / `W4` 回传；参数账三臂逐位一致、零新增参数。

## 2. 规模与公平（档案 §7.4 的换区制）

两档规模，**三臂串联 `sgc → mamba → transformer`**、同参数账、同语料、
同 Adam、同 seeds `(0,1,2)`、同评估窗：

| 档 | d | n_layers | seq | batch | 非嵌入参数（三臂同） |
|---|---|---|---|---|---|
| `s64` | 64 | 2 | 128 | 8 | 32800 |
| `s128` | 128 | 2 | 128 | 8 | 131200 |

**强基线对称**：每档**产物生成前**用 20 步探测各臂 wall-clock，固定两表步数：
- `equal_steps`：三臂各 200 步；
- `equal_compute`：`sgc_cold` 200 步的 wall-clock 预算给**所有更快臂**
  （`sgc_baseline` / `mamba` / `transformer`）按同一探测比例补步数；
  这样 `cold − baseline` 也是同算力比较，冷存通道的额外开销不被隐藏。
对手臂对称给各自最快实现（`mamba_parallel_scan=True`）；sgc 用 Toeplitz 解析核
批量并行（轴 7 已登记 FFT 更慢未采用）。各臂沿用轴 6/7 对称 8 档网格的
**同一 winner 规则**，不参照对手挑档。

**自身突破对照**：同档、同 seeds、同步数下，sgc 另训一个
`baseline`（关冷存两开关）臂，与 `cold` 逐窗配对，检验是否真的突破自己。
该臂与三臂对照共用同一优化器/数据流/参数账，**不额外给预算**。

## 3. 预注册判据（硬比较，CI 判读规则固定）

CI95 上界 < 0 = 赢，下界 > 0 = 输，跨 0 = 平；`bootstrap_ci(n=4000, seed=20261217)`。

- **`N1` 自身突破**：两档 `equal_compute` 下 `cold − baseline`（sgc 自身）
  配对差 CI95 **上界 < 0**（冷存通道确实让 sgc 变强，不是噪声）。
- **`N2` LM 真学会**：两档下 `cold` 的前缀替换检验
  `excess` CI95 **下界 > 0**（A3 口径，直击「loss 降 ≠ 学会」），
  且 `excess > baseline.excess`（同档配对方向一致）。
- **`N3` 真正反超**：两档 `equal_compute`、三长度
  `cold_vs_mamba` CI95 **上界 < 0**。
- **`N4` 渐近/长度轴**：两档 `equal_compute` 下 L=512 `cold_vs_transformer`
  CI95 上界 < 0，且 `cold` 自身 bpc 随长度不恶化（L512−L128 ≤ 0.05）。
- **`O1` O(1) 兑现**：`cold` 的 `excess` > 同算力 `mamba` 的 `excess`（两档）。
- **`X1` 跨规模一致**：N1/N2/N3 在 `s64` 与 `s128` 同号成立（不靠单档运气）。

`gates` 逐条如实登记 `true/false`，**不按结果修改判据、不合并旧档、不择优报**。
`equal_steps` 与 `equal_compute` 两表、三长度、各台各自成立、不得冲抵。

## 4. 自证（跑正式档前必须先过）

`docs/NATIVE_COLD_DUAL.json`：
- 向量化 prefix-min 实现 vs 逐步流式表维护：`cold_vec` / `f2` 逐位一致
- FFT/Toeplitz 并行路径 vs 逐步 IIR：`cold` 档前向 maxdiff < 1e-12、
  梯度相对差 < 1e-12
- 参数账不变（同 `make_params` 键集与标量数）、AST 纯度（只扫 sgc 函数体）、
  状态字节与 L 无关、严格因果（扰动未来不改 `f2[:t]`）

## 5. 暂停条件与诚实边界

- 若 N1/N2 仍 False ⇒ 冷存元数据仍不足以让原生 LTI 状态携带内容，
  需如实登记并换下一区制（不继续加旋钮）。
- tiny 规模（62 字符词表 / d64、d128 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- 与轴 6/7 公平仲裁、§1.1 冻结+ridge 机制对照、档案 13 档矩阵、
  两轴攻坚 `LONGCTX_LM_FORMAL` 各自成立、不得冲抵。
- README §9 诚实边界不撤销；门禁 100% ≠ 整体生产可用度 100%。
