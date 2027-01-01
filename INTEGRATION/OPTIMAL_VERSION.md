# 全面最优版本（唯一收口入口）

> 基底：远端 `main` = `36da7dab62`（§35 自选最优，2026-12-29 14:06），
> 2452 个文件，根目录 `MANIFEST.sha256` 345 条逐位零失配，
> 验证目录 199 文件 / `MANIFEST.sha256.local` 198 条。
> 本目录是**整合层**：不新增架构、不改判负结论、不新建带编号的并行版本，
> 只把散落在 146 个提交里的「已知最好」收成一套可查、可复现、可推送的最优栈。
> 终态交付：[`FINAL_DELIVERY.md`](FINAL_DELIVERY.md)（唯一活入口 / 全部边界 / 复现命令）；
> 证据链收敛：[`CONVERGENCE.md`](CONVERGENCE.md)（落盘跨进程 / 编译档与并发 / 误差诊断）；
> 流式无限长：[`STREAMING_INFINITY.md`](STREAMING_INFINITY.md)（4M 非均匀分段 + 状态可持久化）；
> 1M 实测：[`ULTIMATE_SCALE.md`](ULTIMATE_SCALE.md)（流式续跑逐位对偶 + 3 seeds CI）；
> 极大值证明：[`EXTRAPOLATION_PROOF.md`](EXTRAPOLATION_PROOF.md)（证伪→新路→可外推到 L=131072 / 闭式 1G）；
> 革命性迭代：[`REVOLUTION.md`](REVOLUTION.md)（单一配置同时最优秀 + 最便宜）；
> 结构与上手：[`PROJECT_MAP.md`](PROJECT_MAP.md) / [`QUICK_START.md`](QUICK_START.md)；最优性口径：[`OPTIMALITY_LEDGER.md`](OPTIMALITY_LEDGER.md)；
> 机读版：[`OPTIMAL_STACK.json`](OPTIMAL_STACK.json)，
> 审计依据：[`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md)，
> 同步记录：[`SYNC_REPORT.md`](SYNC_REPORT.md)。

## 0. 一句话结论

**最优版本就是当前 `main` 的这份快照 + 本整合层的收口**：核心实现与全部
正面能力都在 HEAD 里，没有整段突破被覆盖丢失；原先的问题是
**收口/导航层滞后**（索引、快照、最佳配方、最佳变体停在旧 head），
加上**一次已修复的测量产物覆盖事件**。收口层现已同步到当前 head，
并把云端并行追加的 §35 门控相加注入纳入最优栈。

## 1. 唯一主架构与最佳配方

- 主名 `mixer="sgc"`；长上下文哈希定容表以 `sgc_h_long_enabled=true`
  **原地融入**同一份实现，`sgc-h` / `sgc-h-long` 仅为兼容别名。
- 状态转移恒为 `s <- p·s + x`（LTI IIR）；无 QKV / softmax 成对打分 /
  RoPE / 位置表 / 随 L 增长的 KV。
- [`research/sgc_validation/BEST_RECIPE.md`](../research/sgc_validation/BEST_RECIPE.md)
  10 项配方（`M=64`、`layered_i2 + analytic_l2`、`L_ref=4·CHAPTER`、
  `L_train=2·CHAPTER`、`theta>=32`、`iir_blockwise + PB + 短卷积 + 瞬时`、
  `judge_realtrain.py` 等）经第三十阶段全局最优性审计：
  37 份读数 / 199 行配置、帕累托前沿 1 行、组合配方未被任何已知配置支配，
  **配方 10 项一项未改**（本轮仅去重重复追加的背书句、追加上层同步字段）。

## 2. 唯一最优变体栈（[`BEST_VARIANT.json`](../research/sgc_validation/BEST_VARIANT.json)）

| 职责组 | 唯一最优 |
|---|---|
| mixer 主名 | `sgc` |
| 可变时间尺度可学性诊断台 | `scripts/variable_delay_learnability_v2.py` |
| POLE_BANK 实极点基组读出 | `sgc_fast.pole_bank_iir`（C++ 导出，中位 12.42×） |
| C++ 同构后端 | `sgc_fast.cpp` + `sgc_fast.py`（原地扩至 **8 导出**） |
| 同构累乘核缓存 | `sgc_fast.kernel_cache`（中位 5.35×） |
| Mamba 对照臂 LTV 递推 | `sgc_fast.selective_scan`（中位 1.18×） |
| 本轮新增交付 | 一律语义名，零编号 |

其余同职责副本按 `SUPERSEDED_EVIDENCE` 只读保留，失败配置不删不藏。

## 3. 正面能力层（按主题，全部在 HEAD 内）

1. **C++ 同构后端**：能力逐位等价、免费加速；第 37/38/42 轮分别追加
   `sgc_kernel_weights` / `sgc_local_conv` / `sgc_kernel_cache` /
   `sgc_selective_scan` 等导出，全采纳路径与加载/ABI 契约见
   `research/sgc_validation/OPTIMIZE_MORE.md`、`CONTRACT_COVERAGE.md`。
2. **流式三连**（`docs/BURST_STREAM_AUDIT.md` → `STREAM_CORE_AUDIT.md` →
   `CONCURRENT_SERVING_AUDIT.md`）：融合 IIR 状态 36→20（−44%）；
   统一流式核从训练权重导出 ρ/θ/gain/pole/w，LTI 对偶 3.6e-15、
   **首次实现 LTV 流式** `h_t=a_t·h_{t−1}+u_t`（8 状态 / 4096 B）；
   并发服务 B=1→64 每会话每 token 成本 9.3× 摊薄（LTV 11.0×），
   任意会话热迁移逐位一致。
3. **§33 渐近缩放律**：可宣称、可外推到 1M、稳定复现，证据
  `docs/ASYMPTOTIC_SCALING_AUDIT.md` / `_EVIDENCE.json` / `_DIAGNOSTIC.json`，
  复现 `scripts/asymptotic_scaling_probe.py`。
4. **§34 超长序列召回轴**（`docs/ULTRA_LONG_RECALL_AUDIT.md`）：
   谱同源 product-key 定容表 6 长度档 ×2 负载 ×3 seeds、
   `sgc-pk − sgc-h-long` **+0.0486 CI95 [+0.0116,+0.0856]**，
   L=16384/32768 实测不衰减；int8 量化定容表状态
   28768 B → **10336 B（比 sgc-h-long 省 19.8%）**，同口径
   **+0.0741 CI [+0.0370,+0.1111]**、J2/J3/J4 全过、dmax=0.0。
5. **§35 自选最优：门控相加注入**（`docs/UNIFIED_SINGLE_CONFIG_AUDIT.md`）：
   把 §34 G5 的 +0.1172 bpc 掉点收窄到 **+0.00119 bpc（99.0%）**，
   受控对照四形式里 `add` 唯一不掉 LM 质量（`dual` −0.0372、
   `replace` −0.1422 显著劣）；U1~U5 全过、单配置状态 26304 B 恒定、
   dmax=0.0、AST 纯度零命中、无 softmax。**统一的是挂载形式，
   不是单配置通吃**（U6 召回台判负见 §4）。
6. **等算力标定与纯度守卫**：`docs/BEST_CALIB_AUDIT.md` 对 Mamba 差距
   +0.6565→+0.4003→+0.1152→**+0.0931**（累计收窄 85.8%），
   108/108 全赢反超 Transformer（−0.5260 bpc），每步成本 ≈1.08×；
   purity_guard 11/11。

7. **基线正向证据层（长期散落，本轮收口）**：
   [`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md`](../docs/REAL_CORPUS_LONGCONTEXT_REPORT.md)
   真实语料 3 seeds 配对：对 RoPE attention **−0.1061 bpc、648/648 窗赢**、
   对 mamba **−0.0336、648/648 赢**，L=4096 状态 15968 B vs attention
   1048576 B（**65.7×**、与 L 无关）；
   [`docs/SGC_H_LONGCONTEXT_REPORT.md`](../docs/SGC_H_LONGCONTEXT_REPORT.md)
   联想召回 EM 0.620、**24/24 赢 mamba（+0.590 EM）**；
   工程侧 `CI_WORKFLOW_SCOPE_AUDIT`（8/8）、`FRESH_CHECKOUT_AUDIT`（224/224）、
   `COMPLEX_GRAD_FIX_AUDIT`（复数梯度修对、实数路径逐位不变）、
   `FIXEDSTEP_REPRO_AUDIT`（可稳定复现与训练上学到首次成立）、
   `VARDELAY_LEARNABILITY_AUDIT`（条件②）、`MICRO_JEPA_REPORT`（7 项机制性质），
   以及 11 份 `TOKENIZER_FREE_*` 的可逆性硬判据。
   这批是「冻结混合器 + 闭式 ridge」**机制对照**口径，按 P5 不与 §7
   真训 / 等预算闸门冲抵，不宣称超越 Mamba。完整分类与 77 份报告对账见
   [`INTEGRATION/COVERAGE_COMPLETENESS.md`](COVERAGE_COMPLETENESS.md)。

## 4. 任务相关挂载口径（不冲抵、不挑一张报）

| 轴 | 配方 | 读数 |
|---|---|---|
| LM 建模质量轴 | §33 LM 主干 + §35 门控相加注入（命中才写回、未命中不注入兜底项） | +0.00119 bpc，216 窗，远低于 +0.02 门槛 |
| 召回精度轴 | §34 int8 product-key 定容表（任务相关配置） | 10336 B、+0.0741 显著更强、不衰减 |

把召回臂**硬路由替换**挂 LM 台会 +0.1172 bpc（§34 G5 真负结果，
216/216 窗全劣）；换成门控相加注入后几乎逐位不掉点。反过来，
把同一统一臂直接放 §34 超长召回台：**−0.3102 CI [−0.3565,−0.2662]、
7/432 胜、状态 26304 B、us/token ≈3×**（§35 U6 如实判负），
根因是 LM 台的 `sgc_blend=0.1` / `local_kernel=4` / `pole_bank_gain=24`
在召回台分别已证伪。**连续低通谱态与离散精确绑定是互补量化级别**，
按仓库纪律两轴并列登记，不作单配置通吃宣称。`DENIED` 主判据与
`NOT_ALL_GATES` 全部保留。

## 5. 证据链与复现入口

- 宣称 / 口径 / 状态 / 证据一张表：`docs/CLAIMS.md`；判负轴归档：
  `docs/AXIS_ARCHIVE_INDEX.md`；宣称状态明细：`CLAIM_STATUS.md`。
- 验证目录单一入口：`research/sgc_validation/INDEX.md`（已追加当前 head
  指向与正面能力入口）；交付背书：`DELIVERY_CHECK.json` /
  `HEAD_SNAPSHOT.json`（推送前快照，由 git tree 机械生成）；
  `DELIVERY_CHECK.json` 的 remote_head/as_of_head 是历史快照，
  其 `historical_note` 已声明不代表当前 head，不作回填以免写循环。
- 复现命令（节选）：
  ```
  python scripts/validate_imports.py            # 8/8 静态自证
  python research/sgc_validation/judge_realtrain.py --self-test
  python scripts/ultra_long_recall_check.py     # §34 8/8
  python scripts/unified_single_config_check.py # §35 8/8
  cat INTEGRATION/FINAL_DELIVERY.md                          # 唯一活入口
  python INTEGRATION/robustness_convergence.py --phase guard  # 证据链收敛
  python INTEGRATION/streaming_infinity.py --quick   # 流式无限长 guard
  python INTEGRATION/ultimate_scale.py --phase million --no-python-dual
  python INTEGRATION/extreme_extrapolation.py --quick  # 极大值外推
  python INTEGRATION/adaptive_optimal.py     # 革命性迭代台架（最优秀+最便宜机械核验）
  python INTEGRATION/run_optimal_checks.py    # 一条命令验收最优版本
  python INTEGRATION/run_optimal_checks.py --train  # 追加真实梯度训练 smoke
  python INTEGRATION/verify_integration.py     # 整合层自检
  python INTEGRATION/verify_integration.py --tree <远端 tree 快照.json>  # 推送后全量复核（11/11）
  ```

## 6. 边界（照旧，不撤销）

- 同算力对 Mamba 仍 `DENIED`；超越 Mamba、端到端梯度真训 LM 质量、
  跨环境 SOTA、350m/1b/3b 与标准评测集均**未成立 / 空白**；
- 200M/10h 真机实验与 GPU 内核收益 `NOT_EXECUTED`，只有 `--check` 静态自证；
- 首句「训练走 FFT」是架构能力描述，numpy 正式台默认 Toeplitz 解析核；
- 门禁 100% ≠ 整体生产可用度 100%；README §9 诚实边界不撤销。

## 7. 整合层处置（做了什么 / 没做什么）

- 做了：新增唯一入口 `OPTIMAL_VERSION.md`、机读栈 `OPTIMAL_STACK.json`、
  实证审计 `INTEGRATION_AUDIT.md`、自检 `verify_integration.py`、
  同步报告 `SYNC_REPORT.md`、推送后全量复核 `POST_PUSH_VERIFY.md`、可执行验收台 `run_optimal_checks.py` 与报告 `OPTIMAL_CHECKS.md`；并在第二轮同步收口层——
  `INDEX.md` 追加当前 head 与 7 个能力入口、`BEST_RECIPE.json` 去重、
  `BEST_VARIANT.json` 修正为 8 导出、`HEAD_SNAPSHOT.json` 刷新、
  `MANIFEST.sha256.local` 重算 4 条；纳入并行推送的 §35。
- 第十二轮做了（最终收口）：发现 `research/sgc_validation/INDEX.md` 与 `BEST_RECIPE`/`BEST_VARIANT` 的当前指向停在第 2 轮 head `36da7dab62`，**落后 9 轮**。追加「最终收口」导航段同步到基底 `c2dcbf35cf`、把 12 轮证据入口收成一张表、指定 `FINAL_DELIVERY.md` 为唯一活入口；两处 JSON 只追加 `final_closeout` 字段（配方 10 项、groups、sync、note 一项未改），`DELIVERY_CHECK` 只追加 `stage43_note`，`MANIFEST.sha256.local` 重算 4 条。`HEAD_SNAPSHOT.head` 与 `DELIVERY_CHECK.remote_head` 按历史快照纪律**不回填**。详见 `FINAL_DELIVERY.md` 与审计 §17。
- 第十一轮做了（证据链收敛）：把上一轮"落盘/跨进程"措辞补成**真 subprocess + 磁盘 state**（3 进程、2 次边界、逐位 0.0）；补新内核缺的 P90 纪律——**4 档编译输出 sha 完全一致**、`-ffast-math` 负对照如实登记但不交付、**3 进程并发 ≡ 顺序逐位 0**；只读诊断对偶误差（相对 RMS 2.99e-06、8 段无位置放大、内核未改）。又抓到并修正 2 次台架设计错误，留痕不藏。17/17 全过，详见 `CONVERGENCE.md`。
- 第十轮做了（流式无限长）：把「1M / 16 段续跑」推到 **4M / 64 粗段 vs 931 非均匀细段**，逐位 0.0；第 32 块边界与 4M 累计状态上两次**状态序列化→恢复均逐位 0.0**（16040 B 定长），证明无限长不依赖单进程内存；累计对偶 32768→1M 长度 ×32 误差仅 ×1.0714 判为饱和；中途抓到并修正一次台架设计错误（先推进再序列化），留痕不藏。11/11 全过，详见 `STREAMING_INFINITY.md`。
- 第九轮做了（补实两处缺口）：把上一轮明确标注的「闭式 1M 外推非实测」补成 **L=1048576 实跑**（C++ 1.345s vs Python 130.771s，97.2×，逐位对偶 1.073e-05）；新增 `sgc_quality_resume` 导出，**16 段续跑与一次连续处理逐位相同（0.0）**，构造性证明 O(1) 常驻状态 ⇒ 可流式无限长；把单 seed 共模诊断补成 **3 seeds × 5 档 bootstrap CI 全正、饱和宽度 0.00116**。11/11 判定全过，详见 `ULTIMATE_SCALE.md`。
- 第八轮做了（证伪→新路→极大值）：主动证伪上一轮结论——冻结头绝对 bpc 6.3747→6.4063（+0.0317）突破阈值，`FALSIFIED`；共模对照诊断显示 sgc 同步 +0.0199、相对优势 L≥8192 饱和 0.101~0.102、C++↔Python 对偶 ≈0，故非退化。选新路 `EXTREME_VALUE_ROUTE`：闭式复杂度阶（O(1) 2496 运算/15968 B vs attention O(L²)/O(L)）+ 共模校正 + 极大值实测 + 内存墙；实测到 L=131072（512× 训练长度）10/10 全过，逐位对偶 1.0e-05，attention 从 L=16384 撞内存墙不可执行；闭式外推 1M/1G 状态比 1.68e4/1.72e7。详见 `EXTRAPOLATION_PROOF.md`。
- 第七轮做了（革命性迭代）：否掉折中（实测条件计算原型被 mamba 支配），把质量最优臂逐行翻译为 C++ 同构实现；逐位对偶 2.38e-06、bpc 6.4200 完全不变、us/token 174.88→1.96（89.2×），在 (bpc, us) 平面**支配全部 4 臂**，单一配置同时最优秀+最便宜；4 次复跑全部打破前沿。详见 `REVOLUTION.md`。
- 第六轮做了：结构/可读性优化（新增 5 个导航层文件、18 个顶层目录职责与 7 步最短路径，既有文件零改动）；把「最便宜/最优秀/可外推/可真实训练」逐条机械对账（帕累托前沿 3 点、成本律 good=0、真训 smoke 实跑、边际成本零增量）；验收台加 `--train`。详见 `OPTIMALITY_LEDGER.md` 与 `PROJECT_MAP.md`。
- 第五轮做了：把「全面最优版本」从文档收口推进到**一条命令可执行验收**（26 项、24 PASS / 2 SKIP / 0 FAIL、自动快照恢复）；抓出并修复 354 个远端文件的静默丢失（API 推送致本地索引落后），补齐索引到 2456 条，出 `OPTIMAL_CHECKS.md`。
- 第四轮做了：以 77 份 `docs/*_AUDIT.md` / `*_REPORT.md` 穷举对账，补正「被埋没的是结论可见性而非代码」；把一批整体正向成果按「各自成立、不冲抵」纪律登记进最优栈，出 `COVERAGE_COMPLETENESS.md`、自检加覆盖完备性核验。
- 第三轮做了：以远端 git tree 为信任根的推送后全量复核（198/198 stable、0 差异、根清单 345/345），实跑 4 套自证并恢复 2 份被自证写回覆盖的已交付读数，把双向覆盖 / 工作区干净 / `--tree` 比对固化进自检脚本。
- 没做：不改任何判负台与读数、不回填 `DELIVERY_CHECK.json` 的历史快照字段、
  不新建带轮次编号的并行版本、不改 `BEST_RECIPE` 配方 10 项、
  不撤销 `DENIED` / `NOT_ALL_GATES` / README §9 边界。
