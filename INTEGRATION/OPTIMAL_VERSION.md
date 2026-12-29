# 全面最优版本（唯一收口入口）

> 基底：远端 `main` = `e0e79cb716`（2026-12-29 13:23），2438 个文件，
> 根目录 `MANIFEST.sha256` 345 条逐位零失配。本目录是**整合层**：
> 不新增架构、不改判负结论、不新建带编号的并行版本，只把散落在
> 145 个提交里的「已知最好」收成一套可查、可复现、可推送的最优栈。
> 机读版：[`OPTIMAL_STACK.json`](OPTIMAL_STACK.json)，
> 审计依据：[`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md)。

## 0. 一句话结论

**最优版本就是当前 `main` 的这份快照 + 本整合层的收口**：核心实现与全部
正面能力都在 HEAD 里，没有整段突破被覆盖丢失；真正的问题是
**收口/导航层滞后**（索引、快照、最佳配方、最佳变体停在旧 head），
加上**一次已修复的测量产物覆盖事件**。本文件把这些成果重新串成一套栈。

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
  **配方 10 项一项未改**。

## 2. 唯一最优变体栈（[`BEST_VARIANT.json`](../research/sgc_validation/BEST_VARIANT.json)）

| 职责组 | 唯一最优 |
|---|---|
| mixer 主名 | `sgc` |
| 可变时间尺度可学性诊断台 | `scripts/variable_delay_learnability_v2.py` |
| POLE_BANK 实极点基组读出 | `sgc_fast.pole_bank_iir`（C++ 导出，中位 12.42×） |
| C++ 同构后端 | `sgc_fast.cpp` + `sgc_fast.py`（原地扩至 8 导出） |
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
5. **等算力标定与纯度守卫**：`docs/BEST_CALIB_AUDIT.md` 对 Mamba 差距
   +0.6565→+0.4003→+0.1152→**+0.0931**（累计收窄 85.8%），
   108/108 全赢反超 Transformer（−0.5260 bpc），每步成本 ≈1.08×；
   purity_guard 11/11。

## 4. 任务相关挂载口径（不冲抵、不挑一张报）

| 轴 | 配方 | 读数 |
|---|---|---|
| LM 建模质量轴 | §11/§33 无表配方 | bpc 6.4165 等既有读数不变 |
| 联想召回轴 | §34 int8 product-key 配方 | 10336 B、+0.0741 显著更强、不衰减 |

把召回臂直接挂 LM 台会 +0.1172 bpc（G5 真负结果，216/216 窗全劣）；
**连续低通谱态与离散精确绑定是互补量化级别**，按仓库纪律两轴并列登记，
不作单配置通吃宣称。`DENIED` 主判据与 `NOT_ALL_GATES` 全部保留。

## 5. 证据链与复现入口

- 宣称 / 口径 / 状态 / 证据一张表：`docs/CLAIMS.md`；判负轴归档：
  `docs/AXIS_ARCHIVE_INDEX.md`；宣称状态明细：`CLAIM_STATUS.md`。
- 验证目录单一入口：`research/sgc_validation/INDEX.md`；
  交付背书：`DELIVERY_CHECK.json` / `HEAD_SNAPSHOT.json`（**历史快照**，
  其 `historical_note` 已声明不代表当前 head，不作回填以免写循环）。
- 复现命令（节选）：
  ```
  python scripts/validate_imports.py            # 8/8 静态自证
  python research/sgc_validation/judge_realtrain.py --self-test
  python scripts/ultra_long_recall_check.py     # §34 8/8
  python INTEGRATION/verify_integration.py     # 整合层自检
  ```

## 6. 边界（照旧，不撤销）

- 同算力对 Mamba 仍 `DENIED`；超越 Mamba、端到端梯度真训 LM 质量、
  跨环境 SOTA、350m/1b/3b 与标准评测集均**未成立 / 空白**；
- 200M/10h 真机实验与 GPU 内核收益 `NOT_EXECUTED`，只有 `--check` 静态自证；
- 首句「训练走 FFT」是架构能力描述，numpy 正式台默认 Toeplitz 解析核；
- 门禁 100% ≠ 整体生产可用度 100%；README §9 诚实边界不撤销。

## 7. 整合层处置（做了什么 / 没做什么）

- 做了：新增唯一入口 `OPTIMAL_VERSION.md`、机读栈 `OPTIMAL_STACK.json`、
  实证审计 `INTEGRATION_AUDIT.md`、自检 `verify_integration.py`；
- 没做：不改任何既有文件字节、不改历史快照的背书语义、不回填旧 head、
  不把判负台改判、不新建带轮次编号的并行版本、不推送。
