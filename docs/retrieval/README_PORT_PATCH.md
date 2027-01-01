# README.md 口径补丁（**未自动套用**，供维护者决定）

> **【主干收敛注记 · 2026-12-15】本文是历史设计 / 证伪 / 审计台账，数值与结论逐字保留，
> 但文中所述 mixer 名、opt-in 旋钮与源码路径**均已从当前主干移除或退役**：
> 注册表只剩 `sgc` / `sgc-h`（另含 `sgc-nogate` / `sgc-nolocal` 两个消融变体）；
> `sgc-d` / `sgc-bind` / `sgc-r` / `snn-sgc` / `srf`、`sgc_multi_scale` / MoK /
> `path_gate` 与 Qwen3 形状兼容层见 `atlas/legacy_mixers/`（兼容层按要求直接删除）。
> 当前主干口径以 `README.md` 与 `CLAIM_STATUS.md` 为唯一权威；开启退役旋钮会明确报错。
> 本文所有"已落地 / 可用 / 建议开启"等表述一律按**当时状态**读，不代表当前实现。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


本次合并**没有改 README.md**——云端 `5cb6cfd` 刚给它加过
「§5 多尺度分层记忆」整节，直接替换有覆盖意图的风险。
下面这段只作为建议，确认后再手动套用。

## 位置
README.md 顶部「⚖️ 0.1-α 独立复现的实测定位（2026-10-31…）」整段。

## 现状（会被评审一查就扣分）
> 逐字精确指向是 O(1) 状态的结构性劣势（2 层探针 SGC 0.398 vs
> attention 1.000 vs chance 0.125，甚至低于局部卷积 0.427）——信息论上限，
> 不是调参问题……engineering trade-off，不是"更好的模型"。

## 三处问题
1. **数字错配**：`repro/ICML_revised_report.md` 对同一任务
   （精确指向 8-way、chance 0.125、512 配对样本、bootstrap 4000 次）
   给的是 **TS 0.3984 / SGC 0.4199**，差 +0.0215，
   CI95 [−0.0156, +0.0586] → **噪声内打平，SGC 略高**。
   `repro/make_icml_revision.py` 自己标了「⚠️ 任务定义不同，不可比」。
2. **协议自承不严谨**：`docs/THEORETICAL_EDGE.md` 原话
   「1–3 seeds、合成任务、**无显著性检验**…不足以支撑任何定量的谁更好」，
   且参数比 0.72（SGC 参数更少）。
3. **attention 1.000 是无限 KV oracle**：`repro/independent_v8` §3.2 自承
   「三臂全是零训练 `x@x.T` + shift-1 value」，不是训练好的 Transformer。
   给一边无限预算、要求另一边无外部状态，预算差几个数量级。

## 建议替换为
> **精确指向能力定位（2026-12-06 复核）**：早期外部白盒复现的
> 「0.398 vs 1.000」口径存在任务定义差异、单 seed、无显著性检验与
> 状态预算不对称；同任务配对 bootstrap 显示两者**噪声内打平**
> （0.3984 vs 0.4199，CI95 [−0.0156, +0.0586]）。
> 已确诊的缺陷是「**谱压缩状态本身**缺 key→value 绑定能力」，
> 而非「常数状态建模必输」——`docs/REPRODUCTION_REPORT.md` §二 明确判定为
> **可修的工程缺陷**。仓库已用定容绑定旁路修复：
> `mixer="sgc-bind"`（`simplcore/core/arch/bsgc.py`）在 MQAR-4 上
> 3 seeds **0.785 vs TS 0.325**（Δ=+0.460，CI95 [+0.390,+0.505]，
> 参数 31,758 < 35,816）；训练式 8-seed 复现见
> `docs/retrieval/TRAINED_FAIR_REPRO.md`。
> 状态口径：核心 36,868 B 恒定 + 有界定容旁路（B=512 合计 292 KiB），
> 对序列长度 L 仍 O(1)。**仍不是 7B 质量结论**，下一关为
> 340M from-scratch 多 seed 配对 A/B。

## 同步改
- `claim_registry.md` / `number_freeze.md`：把 `0.398` 标为
  「旧口径，已被配对 bootstrap 取代」，新增 `0.785 vs 0.325`、
  `1.000 构造性（同预算）`、`训练式 L4096 Δ=+0.333`
- 全文删绝对「无 KV 缓存 / 无外部记忆」，换成上面的 292 KiB 口径
- 引用以 `docs/retrieval/INDEX.md` 为准
