# 容量利用 × 写入门接线：3-seed 预注册 A/B 报告

> 判据产物前固定于 `docs/CAPACITY_WIRING_PREREG.md`；源码链核验见 `docs/WIRING_PROBE.json`。**不按结果改判据、不挑档、不冲抵旧台。**

## 1. 结论：DENIED

通关条件 `C1 ∧ C2`：**成立 3 项（C3, C4, C5），不成立 2 项（C1, C2）**。机械 winner = `balance`。

## 2. 源码链核验修正（最尖锐的一条）

- **「五项机制没接进整段训练前向」不成立**：`SpectralGlobalConv.forward → _content_branch → self.mem.forward` 经 `self.mem = LongContextHashMemory(...)` 覆盖确实接上；`forward` 是「反复 step」的构造性对偶（逐位一致）。
- **真正断的是并行通路**：README §6 的「无 Python 逐步循环 / scatter_+cummin+gather / fp32<6e-7」只对基类 `HashAddressedMemory` 事件展平路径成立；long 分支是 L 次 Python step。
- **更隐蔽的断层**：`ste_hash` / `write_gate` 被 `HashAddressedSGC.__init__` 显式消费、构造一个随即被覆盖的 `HashAddressedMemory` ⇒ 死构造，钩子静默失效（无报错、无警告）。现已在 `LongContextHashMemory` 原生接通，基类显式关值。
- `scale_groups` / `hit_modulation` / `hash_alpha` 确为死字段；`capacity.py` 有完整实现、`sgc.py` 有 `gate_cache`，但 trainer 全目录无挂载 ⇒ 已挂上。
- 如实登记：位码 STE 受整数桶号 `>0` / `.long()` 截断，是**名义** STE；写入门改连续乘子 STE，梯度真回传到 `wgate` 与压缩码。

## 3. 契约自证

默认关前向逐位差 `0.0`；容量项梯度 max `2.489e-05`；双路径前向差 `1.78e-15`；参数账不变 `True`；AST 纯度 `True`；零新增参数/算子。
`capacity_terms` = {'specialization': 0.5990413275665155, 'balance': 0.0033003848547869643}（specialization≈ln2 证实门控坍塌在 0.5）。

## 4. 建模台（36 配对窗/格，逐窗 bootstrap）

| 档 | bpc128 | 对 baseline 差 | CI95 | 胜窗 |
|---|---|---|---|---|
| baseline | 3.5696 | — | — | — |
| specialization | 3.5696 | +0.0001 | [+0.0000, +0.0001] | 13/36 |
| balance | 3.5696 | -0.0000 | [-0.0000, +0.0000] | 23/36 |
| both | 3.5696 | +0.0000 | [+0.0000, +0.0001] | 13/36 |

前缀替换 excess 均值：both -0.0024；baseline -0.0024

## 5. 长度台（同一批产物，各自成立）

| 档 | bpc128 | bpc256 | bpc512 | 512−128 |
|---|---|---|---|---|
| baseline | 3.5696 | 3.6031 | 3.5804 | +0.0109 |
| specialization | 3.5696 | 3.6032 | 3.5805 | +0.0109 |
| balance | 3.5696 | 3.6031 | 3.5804 | +0.0109 |
| both | 3.5696 | 3.6032 | 3.5805 | +0.0109 |

## 6. 边界

- 两台各自报数、不得冲抵或挑一张报
- 系数 0.01 取自 CAPACITY_UTILIZATION 推荐起点，不扫系数
- torch 侧无 torch 未实跑 validate_imports/verify_pipeline
- numpy 台为理念映射不冒充 torch 同形实证
- tiny 规模，§9 不撤销
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
