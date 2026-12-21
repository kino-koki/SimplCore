# 原生突破报告：冷存查询元数据 f2 × isoFLOP 两档规模

> 判据与口径**产物前固定**于 `docs/NATIVE_BREAKTHROUGH_PREREG.md`；机器可读：`docs/NATIVE_COLD_DUAL.json`（自证）、`docs/NATIVE_BREAKTHROUGH_s64.json` / `_s128.json`（两档正式档）、`docs/NATIVE_BREAKTHROUGH.json`（六判据合并）。**不按结果修改判据、不挑档、不合并旧档。**

## 1. 结论先行

六判据如实登记：**成立 2 项（N4, X1），不成立 4 项（N1, N2, N3, O1）**。CI 上界<0 算赢、下界>0 算输、跨 0 记平；`bootstrap_ci(n=4000, seed=20261217)`。

- **s64**：cold−baseline 同算力均差 +0.0626 bpc；cold excess -0.0026 vs baseline -0.0018 / mamba +0.0222；N1=False N2=False N3=False N4=True O1=False。
- **s128**：cold−baseline 同算力均差 +0.0322 bpc；cold excess +0.0003 vs baseline +0.0018 / mamba +0.0292；N1=False N2=False N3=False N4=True O1=False。
  
判据含义：N1 自身突破（冷存让 sgc 变强）/ N2 LM 真学会（前缀替换 excess CI 下界>0）/ N3 真正反超 mamba / N4 长度轴 / O1 O(1) 兑现 / X1 跨规模一致。

## 2. 原生契约与自证

档案 §7.4 停止条件要求「换区制」：tiny 台不再搜旋钮，接上 §8.4 最小充分形态「冷存查询元数据」并做两档规模 + 强基线对称对照。本轮实现：

- 冻结 LSH 位码（12 bit / S=512 / CD=16）→ 确定性硬路由 `j=base%S`；写键=前驱 token 桶号、写值=当前码、`insert-if-absent`；单槽 gather 得 `f2` 与 `cold_vec`。
- 两个零参数原生通道：`sgc_cold_store`（读出侧 f2 门 + 槽内容固定维注入）、`sgc_cold_inject`（f2 调制注入幅度，让命中位置在 LTI 谱核里留可衰减痕迹）。
- `np.minimum.at` scatter-min 向量化，与逐步流式表维护逐位一致；严格因果、状态 O(S·CD) 与 L 无关；`a=2ρcosθ`、`b=−ρ²` 常数 ⇒ LTI。
- 纯度不破：无 Q/K/V 三投影、无 softmax 成对打分、无跨槽归一化、无 RoPE / 位置表、无随 L 增长 KV；f2 是冻结确定性元数据，不进参数账、不进 tape、不改变状态转移，梯度只经被调制的 `u` / `W4` 回传。

`docs/NATIVE_COLD_DUAL.json` 自证 **DUAL_PASS**，2 档：

| 档 | 向量化/流式 vec | f2 | 双路径前向 | 梯度相对差 | 因果偏差 |
|---|---|---|---|---|---|
| s64 | 6.7e-16 | 1.1e-16 | 2.2e-15 | 2.3e-15 | 0 |
| s128 | 3.3e-16 | 2.2e-16 | 2.4e-15 | 1.9e-15 | 0 |

评估分批 `eval_chunk=4/1` 与评估期 `eval_no_grad`（只关 `req` 建图标志）均逐位同值，属内存治理，不改数值、不改判据、不改训练路径。

## 3. isoFLOP 两档规模（三臂对称）

三臂串联 `sgc_cold → sgc_baseline → mamba → transformer`，3 seeds、三长度逐窗配对（每格 36 窗）、`equal_steps` 与 `equal_compute` 两表全列出；步数由**产物前 20 步探测**固定，冷存通道额外开销不被隐藏；对手臂对称给最快实现（`mamba_parallel_scan`）。

| 档 | d | 非嵌入参数 | equal_compute 步数（cold/base/mamba/transformer） |
|---|---|---|---|
| s64 | 64 | 32800 | 200/226/748/570 |
| s128 | 128 | 131104 | 200/217/537/609 |

### s64 同算力主表（配对均差 bpc / 36 窗中 cold 赢窗数）

| 长度 | cold−baseline | cold vs mamba | cold vs transformer |
|---|---|---|---|
| L128 | +0.0626 (0/36,  | +0.6463 (0/36,  | -0.1148 (31/36,  |
| L256 | +0.0612 (0/36,  | +0.6725 (0/36,  | -0.1789 (36/36,  |
| L512 | +0.0608 (0/36,  | +0.6477 (0/36,  | -0.4298 (36/36,  |

前缀替换 excess（3 seeds 均值）：sgc_cold -0.0026；sgc_baseline -0.0018；mamba +0.0222；transformer +0.0145

### s128 同算力主表（配对均差 bpc / 36 窗中 cold 赢窗数）

| 长度 | cold−baseline | cold vs mamba | cold vs transformer |
|---|---|---|---|
| L128 | +0.0322 (2/36,  | +0.5958 (0/36,  | -0.0844 (31/36,  |
| L256 | +0.0347 (0/36,  | +0.6078 (0/36,  | -0.1740 (36/36,  |
| L512 | +0.0334 (0/36,  | +0.5883 (0/36,  | -0.4573 (36/36,  |

前缀替换 excess（3 seeds 均值）：sgc_cold +0.0003；sgc_baseline +0.0018；mamba +0.0292；transformer +0.0172

## 4. 与存档的关系

上一轮 `docs/COLD_STORE_FORMAL.json` 的 isoFLOP 两档正式档 C1~C5 全 False、12 档冷存杠杆全淘汰；本轮换区制后**仍以同一族原生通道做两档规模 + 自身baseline 逐窗配对**，把「是否突破自己」变成可证伪判据。与两轴攻坚、轴 6/7 公平仲裁、§1.1 冻结+ridge 机制对照、档案 13 档矩阵各自成立、**不得冲抵**。

## 5. 诚实边界

- 若 N1/N2 仍不成立，则冷存元数据不足以让原生 LTI 状态携带内容，需如实登记并换下一区制，不继续加旋钮。
- tiny 规模（62 字符词表 / d64、d128 / 2 层 / 200 步 / 128 训练窗）；350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**；工程断言就绪不等于 LM 建模质量达标。
- 判据在产物前固定，产出后不修改；`gates` 逐条 true/false 如实登记，两表、三长度、各台各自成立、不得冲抵。
