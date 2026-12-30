# 革命性迭代：单一配置同时「最优秀 + 最便宜」

> 用户授权「折中，或者直接革命性迭代（你自己做），保留最优秀同时最便宜」。
> **本轮选择直接革命性迭代**，不做折中。理由见 §1 的实测诊断：折中在本仓
> 数据上注定被支配；革命的方向是**改变成本结构本身**，而不是在质量与成本
> 之间取中间点。
>
> 实现：[`sgc_quality_fast.cpp`](sgc_quality_fast.cpp) +
> [`adaptive_optimal.py`](adaptive_optimal.py)；
> 机读证据：[`REVOLUTION_EVIDENCE.json`](REVOLUTION_EVIDENCE.json)。

## 0. 结论先说

把**质量最优臂** `sgc-h-long` 的逐 token Python 循环逐行翻译为 C++ 同构实现
（`sgc_quality_sequence` / `sgc_quality_batch`），**不新增算子、状态、参数、
门控、路由**，能力经逐位对偶验证不变，成本却下降近两个数量级：

| 臂 | bpc ↓ | us/token ↓ | state B |
|---|---:|---:|---:|
| `rope-attn` | 6.5177 | 4.94 | 131072 |
| `sgc`（原时间最优） | 6.5101 | 29.78 | 2048 |
| `mamba` | 6.4516 | 30.49 | 1024 |
| `sgc-h-long`（原质量最优） | 6.4200 | 174.88 | 15968 |
| **`quality-cpp`（本轮）** | **6.4200** | **1.96** | **15968** |

`quality-cpp` 的 **(bpc, us/token) = (6.4200, 1.96)** **支配全部 4 个对照臂**：
质量与最优臂逐位相同，时间成本却只有原便宜臂 `sgc` 的 **1/15**、
原质量臂的 **1/89**。帕累托前沿从 3 点塌缩为**一个点**——
这就是"保留最优秀同时最便宜"的机械含义，不是折中出来的中间点。

## 1. 为什么否掉折中（实测，不是拍脑袋）

先做了两条折中/条件计算探路，都如实登记失败：

1. **难度可分性诊断**（`diag_gate.py` 口径，L=512、3 seeds、24 个 held-out 窗）：
   质量臂在 **24/24 窗口**都有 0.073~0.113 bpc 增益，增益分布均匀，
   与无标签因果门控信号（前缀 1-gram 熵）的相关仅 **0.443**；
   按 90 分位只挑 3 个窗，仅覆盖总增益的 **14.02%**。
   ⇒ 质量优势**不集中在少数可识别的难窗口**，条件计算无法以小代价拿到大收益。
2. **确定性自适应条件计算原型**（中位数门控 + 分组 ridge 头）：
   得到 (6.4617, 99.88 us/token, hard_frac 0.5)，
   **被 mamba (6.4516, 30.97) 完全支配**——比它更贵且更差。

所以"在质量臂与便宜臂之间做加权/路由折中"在本仓证据上不可能同时取到两个最优。
唯一出路是让**质量最优的那个实现本身变便宜**。

## 2. 革命怎么做：沿用仓库已有的实现层翻译纪律

仓库早有 `research/sgc_validation/sgc_fast.cpp` 的范式：
「同一算子的实现层翻译，不新增算子/状态/参数/门控/路由」，
8 个导出、实测 ≥2× 加速、逐位/近逐位一致（`no_new_mechanism: true`）。
本轮把它推广到**质量臂**：

- 把 `longctx_sgc_bench.py::CollisionAwareHashArm.step` 的每步约 30 次
  numpy 小调用，逐行翻成 C++ 的 float32 同构运算（含 LSH 冻结码、
  tanh+L2 归一化校验 tag、命中读出、二阶 IIR 谱态 readout、
  选择性槽写回、固定实极点基组、短程深度因果卷积——§33 全部旋钮原样保留）；
- 导出 `sgc_quality_batch`：一次 ctypes 调用处理全部窗口，
  消除逐窗口 Python→C 边界开销，使端到端计时口径与基线 `run_cell` 逐项对齐；
- 单窗口 `sgc_quality_sequence` 保留作逐位对偶核验入口；
- `.so` 编译到仓库外，属平台产物不入库（与 `build_fast.sh` 一致）。

**能力不减的机械证据**：
- 特征矩阵 `max|F_cpp − F_py| = 2.38e-06`，
  远小于仓库已登记的 FFT≡IIR 对偶阈值 **4e-5**；
- 逐窗 bpc 最大偏差 **9.5e-07**，汇总 bpc **6.4200 与 Python 质量臂完全相同**；
- 状态字节 **15968 B 不变**，与 L 无关（§33 状态律照旧成立）。

## 3. 稳健性：4 次运行全部打破前沿

| 运行 | L | 顺序 | (bpc, us) | 逐位对偶 max | 加速 | 支配 |
|---|---:|---|---|---:|---:|---|
| 主档 | 512 | baseline-first | (6.4200, 1.96) | 2.38e-06 | 89.2× | 全 4 臂 |
| 交错 ABBA | 512 | cpp-first | (6.4200, 2.77) | 2.38e-06 | 52.8× | 全 4 臂 |
| 长度档 A | 256 | baseline-first | (6.4164, 1.63) | 9.5e-07 | 79.9× | 全 4 臂 |
| 长度档 B | 1024 | baseline-first | (6.4159, 2.11) | 3.81e-06 | 69.4× | 全 4 臂 |

顺序反转用于检出前序负载/缓存污染（`results37.json` P65 的交错 ABBA 纪律）；
长度档用于排除单档偶然。四次全部 `breaks_full_frontier = true`、
`SINGLE_CONFIG_BOTH_BEST_AND_CHEAPEST`，bpc 逐位一致、对偶误差均在 1e-6 量级。

## 4. 精确边界（必须随结论一起引用）

1. **支配的是 (bpc, us/token) 平面**。状态轴仍为 **15968 B**，
   大于 `sgc` 2048 B / `mamba` 1024 B；本轮**不宣称状态轴最优**。
   §34 int8 量化路径可到 10336 B，但与本轮的实现层翻译是不同改进，不混算。
2. `us/token` 是**同口径台内的相对成本**，受 §24 已量化的共模负载影响，
   属本机 CPU 量级参考；不作跨环境 / 跨硬件绝对性能宣称，
   也不把 `cost_law` 的 holdout 判负（`good=0`）改写为"可外推"。
3. 台子是**冻结混合器 + 多类 ridge 闭式读出头**的机制对照，
   **非端到端梯度真训 LM 质量**；不作超越 Mamba 的 LM 真训质量宣称，
   `DENIED` 主判据、`NOT_ALL_GATES`、`DIAGNOSTIC_NOT_ALL_GATES`、
   §35 U6、README §9 诚实边界**全部不撤销、不冲抵**。
4. 这是 `sgc_fast.cpp` 已确立的**实现层翻译**范式推广，
   `no_new_mechanism`：无新算子 / 状态 / 参数 / 门控 / 路由；
   不新增质量宣称，只把既有的质量最优能力**以便宜的方式交付**。
5. 折中探路的两组负读数如实登记（§1），不删不藏。

## 5. 复现与固化

```bash
# 单独复跑（约 10s；自动编译 .so 到仓库外）
python INTEGRATION/adaptive_optimal.py --out /path/evidence.json
python INTEGRATION/adaptive_optimal.py --order cpp-first   # 交错 ABBA
python INTEGRATION/adaptive_optimal.py --L 1024           # 长度档

# 一条命令验收已把本台架纳入默认 27 项
python INTEGRATION/run_optimal_checks.py
```

`verify_integration.py` 新增「革命性迭代证据」核验：
证据文件齐备、逐位对偶 <4e-5、四次运行全部打破前沿、
`SINGLE_CONFIG_BOTH_BEST_AND_CHEAPEST`、状态轴边界如实登记。
推送后照例由 `--tree <远端 tree 快照>` 全量比对背书。
