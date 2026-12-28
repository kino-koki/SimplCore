# 最佳配方单一收口（BEST_RECIPE）

> 对应 NAMING_POLICY.md 第 3/4 节：**每次只推已有的最好的那个版本**，过程产物只留本地。本清单不定义新架构，只把前 28 阶段已验证、且**无副作用**的最优项收敛到一处。

| 项 | 取值 | 来源 | 证据 | 新增算子/状态 |
|---|---|---|---|---|
| `mixer` | `sgc` | §1.1 名字收口 | README_FULL_V3 | 否 |
| `state_transition` | `LTI IIR s <- p·s + x` | 内核（全程未动） | purity_guard 11/11 | 否 |
| `M` | `64` | 第十一/十七阶段 | C34/C35 + results17 边界 | 否 |
| `pole_config` | `layered_i2 + analytic_l2` | 第十一/十七/十九阶段 | C17/C34 | 否 |
| `L_ref` | `4·CHAPTER` | 第十五/十九/二十二阶段 | C17/C26/E84 | 否 |
| `L_train` | `2·CHAPTER` | 第十九/二十阶段 | C26/E74 | 否 |
| `theta (freq 阈值)` | `>=32（本负载档）` | 第二十六阶段 | C38/C39/E101 | 否 |
| `state_bytes` | `16,384 B 谱态 / 25,216 B 含 freq` | 第一/二十五/二十六阶段 | C35/C38 | 否 |
| `stream_path` | `iir_blockwise + PB + 短卷积 + 瞬时` | 第十五/二十五阶段 | C35/E97 | 否 |
| `judge` | `judge_realtrain.py（F1–F7 硬化）` | 第二十七/二十八阶段 | C42/C45 | 否 |

## 三个独立因子（已在 16 格组合 + 噪声轴 + 1M 档实证）

- **训练视野 ≥ 2·CHAPTER** 管达标下界；
- **核尺度 4·CHAPTER** 管优势幅度；
- **噪声比** 管难度与放大；
三者互不移动彼此最优点（C26/E84/E92）。

## 硬约束

- 状态转移 `s <- p·s + x` 一行未动，purity_guard 11/11；
- 无 QKV / softmax 成对打分 / 随 L 增长 KV；
- `theta>=32` 使 §6 `scatter_/cummin` 逐位一致条件成立；
- 唯一 OPEN 仍是 **C8**（收口后实现在真训口径复现云端统一档结论），由 `judge_realtrain.py` 按 P1–P5 机械判定。

> 合成任务 + 冻结混合器 + 闭式 ridge 机制对照，按 P5 不与 §7 真训 / 等预算闸门冲抵。
