# APPLICATION.md 待改补丁（v5 骨架 → v8 口径）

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


提交前逐条替换，别在新旧口径并存的状态下交表。

## 1. 删除绝对否定（§2 已验证）
❌ 「2 层探针 SGC 0.398 vs attention 1.000 vs chance 0.125 —— 信息论上限，
结构性劣势，engineering trade-off，不是更好的模型」
✅ 「早期外部白盒复现的 0.398 口径**任务定义不同、单 seed、无显著性检验**；
仓库 `repro/ICML_revised_report.md` 对同一任务的 512 样本配对 bootstrap 给
TS 0.3984 / SGC 0.4199，CI95 [−0.0156,+0.0586] → **噪声内打平**。
缺陷定位为『**谱压缩状态本身**缺 key→value 绑定』，仓库已用定容绑定旁路
`mixer="sgc-bind"` 修复，不是信息论天花板。」

## 2. 补上三条硬证据（§2 新增一小节）
- 仓库 3 seeds：sgc-bind **0.785 vs TS 0.325**，Δ=+0.460 CI95 [+0.390,+0.505]，
  参数 **31,758 < 35,816**
- 构造性同预算探针：L=4096/G=16，slots **1.000** vs 同预算截断 attention **0.087**，
  slots 状态 16,384 B 恒定 vs full attn 2,097,152 B
- **训练式 8 seeds**：slots 0.449 vs 同预算 attention 0.210，
  配对 Δ=+0.239 CI95 [+0.213,+0.267]；训练 L=64 推到 **L=4096 不掉点**
  （+0.007），attention 臂衰减 −0.087

## 3. 状态口径（全文）
❌ 「无 KV 缓存 / 无外部记忆」
✅ 「核心状态 36,868 B 恒定 + 有界定容旁路 `B×512 B`（B=512 合计 292 KiB，
为 1M KV ~120 GiB 的 1/430,916）；对序列长度 L 仍 O(1)」

## 4. 定位补一句（§1）
「O(1) 状态定位为**选择性寻址器**；精确引用由定容绑定记忆承担
（仓库 `bsgc.py` / `binding_memory.py` / `sidecar.py` 已落地）」

## 5. 规模阶梯改（§3）
- **S1 提前并加重**：340M from-scratch / 15B tok 多 seed 配对 A/B 是
  **归因最干净、成本最低的一关**，必须排在迁移之前
- S2 Qwen3-1.7B 迁移：**只验接口兼容 + 数值等价 + `delta_sidecar>0`**，
  明写「teacher 的 k_proj/v_proj 不参与主干，非能力继承，不作精度证据」
- 引用 `docs/retrieval/COMPAT_V2_NOTE.md` 的形状桥 `Hq·D == hidden_size`

## 6. 理论一节（§4）补限定
「定理 Ω / 引理 A 不变；早期把 Ω(L) 误用于任务条件化检索，已由
推论 Ω-2（率失真只保留 K 个关键关联，`R(ε)≈K·log₂L`）厘清。
Ω-2 是**条件推论非定理**，跨任务（逐字长串复制）会退化，须实测。」

## 7. 禁止清单（追加）
- 不写「已超越 attention 质量」（现有证据止于 2 层/300 步 toy + 8-seed 最小训练）
- 不写 HOLA 340M 的 PPL 22.92 vs 26.88 为我们结果
- 不把本轮 attention 臂 0.210 说成「attention 弱」——它没训好，是配置局限
- 不写回报承诺；不引用 `00bac40` 旧快照；不用 v7 兼容层
