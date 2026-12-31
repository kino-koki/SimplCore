# SimplCore 验证目录索引（单一入口）

> 本目录是**合成任务 + 冻结混合器 + 闭式 ridge 读出头**的机制对照研究线，按 P5 不与 §7 真训 / 等预算闸门口径冲抵。云端并行研究线（轴 X/Y/Z/T/U/V/W、§28/§29、语义联想轴）属外部证据层，本目录不核验正文、不与之冲抵。

## 从哪开始

1. [`BEST_RECIPE.md`](BEST_RECIPE.md) —— 已验证、无副作用的最优配方（10 项），含第三十阶段**全局最优性审计**与同噪声档支配检验背书；
2. [`PREREG_REALTRAIN.md`](PREREG_REALTRAIN.md) —— 真机真训的预注册 P1–P5 判据；
3. [`judge_realtrain.py`](judge_realtrain.py) —— 判定器（F1–F7 硬化，契约 13/13、CLI 六档、总判定 hard-FAIL 门）；
4. [`DELIVERY_CHECK.json`](DELIVERY_CHECK.json) —— 远程/本地逐位一致性背书。

## 阶段报告（32 份）

| 报告 | 一句话 |
|---|---|
| [`SimplCore_内核保持型改进验证报告.md`](SimplCore_内核保持型改进验证报告.md) | SimplCore：差什么，以及六个「内核不动、代价几乎为零」的补法 |
| [`SimplCore_第七阶段_README原文对账与口径更正.md`](SimplCore_第七阶段_README原文对账与口径更正.md) | 第七阶段：以 README 原文为基准的全量对账（含一处重大口径更正） |
| [`SimplCore_第三十一阶段_逐项必要性_交付一致性_单一索引.md`](SimplCore_第三十一阶段_逐项必要性_交付一致性_单一索引.md) | 第三十一阶段：逐项必要性、交付一致性与单一索引 |
| [`SimplCore_第三十阶段_全局最优性审计与已知最好定谳.md`](SimplCore_第三十阶段_全局最优性审计与已知最好定谳.md) | 第三十阶段：全局最优性审计 —— 确认 BEST_RECIPE 是「已知全部」里最好的那一个 |
| [`SimplCore_第三阶段_KV归属与纯度判定.md`](SimplCore_第三阶段_KV归属与纯度判定.md) | 第三阶段：「不是不要 KV 缓存吗？这个还是不是 SGC」 |
| [`SimplCore_第九阶段_流式完整性与结构张力.md`](SimplCore_第九阶段_流式完整性与结构张力.md) | 第九阶段：流式视图完整性、结构性张力与仓库元数据对账 |
| [`SimplCore_第二十七阶段_判定器契约修复与读数不变性审计.md`](SimplCore_第二十七阶段_判定器契约修复与读数不变性审计.md) | 第二十七阶段：判定器字段契约修复与「改判据不改读数」元审计 |
| [`SimplCore_第二十九阶段_分支整理_零冲突_最佳配方单一收口.md`](SimplCore_第二十九阶段_分支整理_零冲突_最佳配方单一收口.md) | 第二十九阶段：云端分支整理、零冲突核验、四轮完善与最佳配方单一收口 |
| [`SimplCore_第二十二阶段_噪声轴与三因子独立.md`](SimplCore_第二十二阶段_噪声轴与三因子独立.md) | 第二十二阶段：噪声轴稳健性、三因子独立与公平性复核 |
| [`SimplCore_第二十五阶段_1M档CI升级与组合配方流式对偶.md`](SimplCore_第二十五阶段_1M档CI升级与组合配方流式对偶.md) | 第二十五阶段：1M 档升级为 3 seeds 配对 CI、组合配方流式对偶 |
| [`SimplCore_第二十八阶段_完整数值审计_判定器CLI联通_待推送包.md`](SimplCore_第二十八阶段_完整数值审计_判定器CLI联通_待推送包.md) | 第二十八阶段：完整页面数值审计 v2、判定器 CLI 端到端、待推送包 |
| [`SimplCore_第二十六阶段_完整正文对账与freq张力定量解决.md`](SimplCore_第二十六阶段_完整正文对账与freq张力定量解决.md) | 第二十六阶段：完整 README 正文对账、θ 全扫与 freq 张力定量解决 |
| [`SimplCore_第二十四阶段_完整页对账_三因子组合_1M外推.md`](SimplCore_第二十四阶段_完整页对账_三因子组合_1M外推.md) | 第二十四阶段：完整仓库页对账 v2、三因子组合与 1M 档方向性外推 |
| [`SimplCore_第二阶段验证报告.md`](SimplCore_第二阶段验证报告.md) | SimplCore 第二阶段验证：把「没解决的」补到沙盒能到的顶 |
| [`SimplCore_第五阶段_数值界与真训交接.md`](SimplCore_第五阶段_数值界与真训交接.md) | 第五阶段：数值解析界、偏差归因更正，以及真训交接包 |
| [`SimplCore_第八阶段_最后一公里与契约收口.md`](SimplCore_第八阶段_最后一公里与契约收口.md) | 第八阶段：把「换环境」前的最后一公里补实，并做契约一致性收口 |
| [`SimplCore_第六阶段_交接包对拍与证据收口.md`](SimplCore_第六阶段_交接包对拍与证据收口.md) | 第六阶段：交接包数学对拍、统一档、闸门化与证据图谱 |
| [`SimplCore_第十一阶段_128k稳定外推超mamba.md`](SimplCore_第十一阶段_128k稳定外推超mamba.md) | 第十一阶段：128k+ 稳定可外推、超 mamba、不带任何副作用 |
| [`SimplCore_第十七阶段_推荐配方边界与分层重标定.md`](SimplCore_第十七阶段_推荐配方边界与分层重标定.md) | 第十七阶段：§5 推荐配方的 128k+ 边界、判据修正与分层重标定 |
| [`SimplCore_第十三阶段_解析定标与最强对手复判.md`](SimplCore_第十三阶段_解析定标与最强对手复判.md) | 第十三阶段：把「选对配置」升级为「解析定标 + 平台稳健 + 最强对手复判」 |
| [`SimplCore_第十九阶段_原文对账与训练视野定律.md`](SimplCore_第十九阶段_原文对账与训练视野定律.md) | 第十九阶段：README 原文机器对账、训练视野定律与一次假设证伪 |
| [`SimplCore_第十五阶段_流式复现与定标律迁移.md`](SimplCore_第十五阶段_流式复现与定标律迁移.md) | 第十五阶段：长档流式端到端复现、解析律迁移与系数修正 |
| [`SimplCore_第十阶段_数值审计与判定收口.md`](SimplCore_第十阶段_数值审计与判定收口.md) | 第十阶段：数值审计、判定表可执行化与最终收口 |
| [`SimplCore_第四阶段_容量结论的大样本证伪.md`](SimplCore_第四阶段_容量结论的大样本证伪.md) | 第四阶段：把 README 的「破除表满饱和」拿来证伪自己的结论 |

| [`SimplCore_第三十二阶段_信任根_契约覆盖_反向引用_真机待验项.md`](SimplCore_第三十二阶段_信任根_契约覆盖_反向引用_真机待验项.md) | 第三十二阶段：信任根、契约覆盖、反向引用与真机待验项 |

| [`SimplCore_第三十三阶段_C++同构后端_能力等价与免费加速.md`](SimplCore_第三十三阶段_C++同构后端_能力等价与免费加速.md) | 第三十三阶段：C++ 同构后端 —— 能力完全相同，性能白得 |

| [`SimplCore_第三十四阶段_干净重建_任务级等价_云端最新对账.md`](SimplCore_第三十四阶段_干净重建_任务级等价_云端最新对账.md) | 第三十四阶段：干净重建、任务级等价与云端最新对账 |

| [`SimplCore_第三十五阶段_页面数值审计_编译稳健性_图谱闭合_快照时效.md`](SimplCore_第三十五阶段_页面数值审计_编译稳健性_图谱闭合_快照时效.md) | 第三十五阶段：页面数值审计、编译稳健性、图谱闭合与快照时效 |

| [`SimplCore_第三十六阶段_§31对账_编译标准_并发契约_长程等价.md`](SimplCore_第三十六阶段_§31对账_编译标准_并发契约_长程等价.md) | 第三十六阶段：§31 对账、编译标准、并发契约与长程等价 |

| [`SimplCore_第三十七阶段_更多C++化_能力不降_性能白得_新问题探查.md`](SimplCore_第三十七阶段_更多C++化_能力不降_性能白得_新问题探查.md) | 第三十七阶段：更多代码 C++ 化、能力不降、性能白得与新问题探查 |

| [`SimplCore_第三十八阶段_全采纳组合路径_加载ABI契约_新候选探查.md`](SimplCore_第三十八阶段_全采纳组合路径_加载ABI契约_新候选探查.md) | 第三十八阶段：全采纳组合路径、加载/ABI 契约与新候选探查 |

| [`SimplCore_第三十九阶段_连续多轮迭代_极端边界_128k+_多进程_内存.md`](SimplCore_第三十九阶段_连续多轮迭代_极端边界_128k+_多进程_内存.md) | 第三十九阶段：连续多轮迭代——极端边界 / 128k+ / 多进程 / 峰值内存 |

## 原始读数（42 份）

全部 `results*.json` 均为机器生成；`*_v1` 为**失败/证伪快照**，按 README「失败配置不删不藏」保留，不与正式读数冲抵。

```
python run_lab30.py && python run_lab30b.py   # 全局最优性审计 / 口径修正
python run_lab31.py                          # 本阶段：必要性 / 交付一致性 / 索引
python judge_realtrain.py --self-test
python purity_guard.py
```

## 源码与工具（48 个）

- 核心算子：`sgc_core.py` / `sgc_bank.py` / `sgc_torch.py` / `train_real.py`；
- 判定与纯度：`judge_realtrain.py` / `judge_realtrain_before.py` / `purity_guard.py`；
- 实验台：`run_lab*.py`（含 `run_lab11_v1` 等失败台）；
- 推送脚手架：`push_safe.sh`（不含任何凭据字面量）。

## 证据账本

- 图谱 **v21：56 条**，**C8 仍唯一 OPEN**（收口后实现在真训口径复现云端统一档结论）；
- `externally_valid=false` 的条目不得与真训口径冲抵；缺料一律 SKIP 不记 FAIL。

## 交付一致性

- 远程 head `fe3e9637f0`，验证目录 **127 个文件**；
- `MANIFEST.sha256.local` 收 **132 条**（排除自身、覆盖 .sh/.ref/.json/.md/.py）；
- `DELIVERY_CHECK.json` 独立背书清单自身；逐位一致 **126/127**，diff=[]。

## 边界（照旧）

- 合成任务 + 冻结混合器 + 闭式 ridge；不与 §7 真训 / 闸门冲抵；
- 128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是空白；
- 真机上仍需跑 A/B、按 P1–P5 填判定表；C8 未过之前不改口说「行」。

## 其他文件

- `BEST_RECIPE.md`
- `BEST_RECIPE.json`
- `INDEX.md`
- `PREREG_REALTRAIN.md`
- `COMMIT_MESSAGE.md`
- `COMMIT_MESSAGE_STAGE28.md`
- `COMMIT_MESSAGE_STAGE29.md`
- `COMMIT_MESSAGE_STAGE30.md`
- `COMMIT_MESSAGE_STAGE31.md`
- `DELIVERY_CHECK.json`
- `PUSH_COMMAND_DRAFT.md`
- `PUSH_COMMAND_DRAFT29.md`
- `MANIFEST.sha256.local`
- `MANIFEST.626ad02.ref`
- `README_SNAPSHOT.md`
- `README_PAGE_V2.md`
- `README_FULL_V3.md`
- `README_FULL_PAGE_V4.md`


## 文件角色分布（第三十二阶段 E150）

远程 head `64c78df43f`，验证目录 **133 个文件**，全部可由 `MANIFEST.sha256.local` / `DELIVERY_CHECK.json` / `INDEX.md` 定位：

- `doc/report`：38
- `manifest`：2
- `readout/config`：44
- `script`：1
- `source/lab`：48

信任根与背书图见 [`CONTRACT_COVERAGE.md`](CONTRACT_COVERAGE.md) 与 `DELIVERY_CHECK.json`。

## C++ 可选加速后端（第三十三阶段）

- [`sgc_fast.cpp`](sgc_fast.cpp) / [`sgc_fast.py`](sgc_fast.py) / [`build_fast.sh`](build_fast.sh)：三个热点的同构 C++ 实现与 ctypes 包装；
- `libsgc_fast.so` 属本地平台产物，不进 git，由 `./build_fast.sh` 一键重建；
- 等价判据与加速读数见 [`results33.json`](results33.json)；不改 `sgc_core.py`、判定器、预注册与 BEST_RECIPE。

- `results34.json`（干净重建 / 任务级等价 / 云端最新对账读数）；C++ 后端任务级等价见第三十四阶段报告

- `HEAD_SNAPSHOT.json`（当前 head 的交付快照，由 git tree 机械重算）；`EVIDENCE_MAP_V26.json`（图谱 v26，补齐 status 字段）；`results35.json`（第三十五阶段读数）

- `results36.json`（§31 对账 / 编译标准 / 并发与错误契约 / 长程等价读数）；C++ 边界契约修复见第三十六阶段报告

- `results37.json`（更多热点 C++ 化 / 等价 / 性能 / 新问题探查读数）；5 个导出与 2 个判负候选见第三十七阶段报告

- `results38.json`（全采纳组合路径 / 加载回退 ABI / 新候选探查读数）；`bench38.py` 与 `results38_bench.json` 为独立进程端到端墙钟

- `results39.json`（连续多轮迭代：极端边界 / 128k+ / 多进程 / 峰值内存 / 回归）；C++ 源码与包装本轮零改动

- `results40.json`（§32 对账 / C 层 ABI 契约 / 20 档编译矩阵 / 真并发 / 交付引用完整性 / cProfile 热点）；`abi40_child.py` 为越界探针独立子进程

## 第四十一阶段：命名审计与底层算子优化（语义名收口）

| 文件 | 职责 |
|---|---|
| [`NAMING_AUDIT.md`](NAMING_AUDIT.md) | 全仓 2376 文件 / 323 字母+数字组合的政策口径分类与选优结论 |
| [`BEST_VARIANT.json`](BEST_VARIANT.json) / [`BEST_VARIANT.md`](BEST_VARIANT.md) | 真实最优版本单一收口（机读 + 摘要） |
| [`POLE_BANK_IIR.md`](POLE_BANK_IIR.md) | POLE_BANK 的 O(1) IIR 视图底层算子优化说明 |
| [`audit_naming.py`](audit_naming.py) | 全仓命名审计 + 验收台（E207–E213） |
| [`pole_bank_iir_bench.py`](pole_bank_iir_bench.py) | 独立干净进程墙钟台架 |
| [`results_naming_audit.json`](results_naming_audit.json) / [`results_pole_bank_iir.json`](results_pole_bank_iir.json) | 审计读数 / 性能读数 |

本轮新增产物一律语义名；既有编号资产按 `NAMING_POLICY.md` §3.3 只读保留。

## 第四十二轮：C++ 重写更多急需补救模块（语义名收口）

| 文件 | 职责 |
|---|---|
| [`OPTIMIZE_MORE.md`](OPTIMIZE_MORE.md) | 候选实测选择、两模块等价/性能/能力不降验收报告 |
| [`optimize_more.py`](optimize_more.py) | 主验收台（E214–E220） |
| [`selective_scan_bench.py`](selective_scan_bench.py) | 独立干净进程 ABBA 墙钟台架 |
| [`results_optimize_more.json`](results_optimize_more.json) / [`results_kernel_and_selective.json`](results_kernel_and_selective.json) | 验收读数 / 性能读数 |
| [`COMMIT_MESSAGE_OPTIMIZE_MORE.md`](COMMIT_MESSAGE_OPTIMIZE_MORE.md) | 本轮提交草案 |

新增产物一律语义名；`sgc_fast.cpp` / `sgc_fast.py` 原地改这一份，未另存 v2 副本。

## 当前 head 指向与正面能力入口（整合层同步，追加导航）

> 本节是**追加导航**，不改写上方「交付一致性」段的历史核对结论
> （`fe3e9637f0` / 127 文件是阶段三十一/三十二的历史快照，按
> `DELIVERY_CHECK.json` 的 `historical_note` 不回填以免写循环）。

- 当前 head：`36da7dab62dab13d67f89450100bf991227414d0`（整合层收口）；验证目录 **199 文件**、
  `MANIFEST.sha256.local` **198 条**、`HEAD_SNAPSHOT.json` 已按 git tree 刷新；
  根目录 `MANIFEST.sha256` **345/345** 零失配。
- 唯一收口入口：[`INTEGRATION/OPTIMAL_VERSION.md`](../INTEGRATION/OPTIMAL_VERSION.md)
  （最优栈 / 任务相关双轴 / 诚实边界），机读版
  [`INTEGRATION/OPTIMAL_STACK.json`](../INTEGRATION/OPTIMAL_STACK.json)，
  覆盖与埋没实证审计 [`INTEGRATION/INTEGRATION_AUDIT.md`](../INTEGRATION/INTEGRATION_AUDIT.md)。

| 正面能力层 | 入口 |
|---|---|
| §33 渐近缩放律 | `docs/ASYMPTOTIC_SCALING_AUDIT.md` |
| §34 超长召回（product-key / int8 定容表） | `docs/ULTRA_LONG_RECALL_AUDIT.md` |
| 融合 IIR 流式解码器 | `docs/BURST_STREAM_AUDIT.md` |
| 统一 SGC 流式核（LTI/LTV） | `docs/STREAM_CORE_AUDIT.md` |
| 并发流式服务回路 | `docs/CONCURRENT_SERVING_AUDIT.md` |
| C++ 8 导出 / 全采纳路径 | `research/sgc_validation/OPTIMIZE_MORE.md` |
| §35 门控相加注入（统一挂载形式） | `docs/UNIFIED_SINGLE_CONFIG_AUDIT.md` |

§34 主台 `NOT_ALL_GATES` 与诊断 `DIAGNOSTIC_NOT_ALL_GATES` 判负全保留；
§35 门控相加注入统一了「LM 主干 + 召回表」的挂载形式（U1~U5 全过，LM 台 +0.00119 bpc），但 U6 召回台判负 ⇒ **召回精度仍由 §34 int8 任务相关配置承载，不宣称单配置通吃**；两轴并列不冲抵；`BEST_RECIPE`
10 项配方一项未改，`DENIED` 主判据不撤销。

## 最终收口（整合层，追加导航）

> 本节是**追加导航**，不改写上方「当前 head 指向」段（`36da7dab62` / 199 文件）
> 与「交付一致性」段的历史核对结论（`fe3e9637f0` / 127 文件）。两者按
> `DELIVERY_CHECK.json` 的 `historical_note` / `historical_snapshot_note` 不回填，
> 以免写循环；本节只补当前指向与证据入口。

- **当前基底 head**：`c2dcbf35cf`（本段写入时远端 `main`，非本段所在 commit）；
  远端 tree **2478 文件**、`INTEGRATION/` **30 文件**、验证目录 **199 文件**。
  当前 head 一律以 `verify_integration.py --tree <远端 tree 快照>` 机械复核为准，
  不在文档内写死本 commit 的 sha。
- **唯一活入口**：[`INTEGRATION/FINAL_DELIVERY.md`](../../INTEGRATION/FINAL_DELIVERY.md)
  （终态交付卡片）；总纲 [`INTEGRATION/OPTIMAL_VERSION.md`](../../INTEGRATION/OPTIMAL_VERSION.md)、
  机读版 [`INTEGRATION/OPTIMAL_STACK.json`](../../INTEGRATION/OPTIMAL_STACK.json)。
- **一条命令验收**：`python INTEGRATION/run_optimal_checks.py`（32 项，
  30 PASS / 2 SKIP / 0 FAIL）；加 `--train` 为 34 项。最短路径见
  [`INTEGRATION/QUICK_START.md`](../../INTEGRATION/QUICK_START.md)。

| 证据链（语义名，按轮次） | 入口 | 一句话 |
|---|---|---|
| 覆盖完备性对账 | `INTEGRATION/COVERAGE_COMPLETENESS.md` | 77 份报告穷举，正向成果并列登记、不冲抵判负 |
| 可执行验收 | `INTEGRATION/OPTIMAL_CHECKS.md` | 一条命令串跑自证 + 抓索引外静默丢失 |
| 最优性/外推/真训对账 | `INTEGRATION/OPTIMALITY_LEDGER.md` | 四句要求逐条机械对账，`cost_law` 判负不改写 |
| 革命性迭代 | `INTEGRATION/REVOLUTION.md` | 质量臂 C++ 同构，89×，帕累托前沿塌缩为单点 |
| 证伪→新路→极大值 | `INTEGRATION/EXTRAPOLATION_PROOF.md` | 绝对 bpc 口径证伪；闭式 O(1)/O(L²) + 共模校正 + 内存墙 |
| 1M 实测 + 3 seeds | `INTEGRATION/ULTIMATE_SCALE.md` | L=1M 实跑 97.2×；16 段续跑逐位同；CI 全正 |
| 流式无限长 | `INTEGRATION/STREAMING_INFINITY.md` | 4M / 931 非均匀段逐位无关；状态可持久化 |
| 证据链收敛 | `INTEGRATION/CONVERGENCE.md` | 落盘跨进程、4 档编译、并发逐位；误差来源已知有界 |
| 全轮次审计 | `INTEGRATION/INTEGRATION_AUDIT.md` | §1~§17 逐轮记录，含每次证伪与台架错误留痕 |

判负结论 `DENIED`、`NOT_ALL_GATES`、`DIAGNOSTIC_NOT_ALL_GATES`、§35 U6、
README §9 诚实边界、`BEST_RECIPE` 10 项配方全部原样保留；
最优栈按任务相关双轴并列登记，**不宣称单配置通吃**，不作超越 Mamba 的
端到端梯度真训 LM 质量宣称。
