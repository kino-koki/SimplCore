# 两版合并说明（2026-12-06）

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


本次推送把**云端最新版**与**本地补充版**合并，双方内容都保留。

## 云端版（合并前 HEAD = `5cb6cfd`，2 个新 commit）

`476a463` + `5cb6cfd`：**多尺度分层记忆 `sgc_multi_scale`（opt-in）**
+ 蒸馏 / 会说话闸门 + `--override` 失效修复。12 个文件，全部保留。

| 它修什么 | 做法 | 自述边界 |
|---|---|---|
| `logfreq` 网格塌缩（cond≈1.9e16、秩 24/32） | λ 分段 + θ 全局线性正交栅格 | cond 1.02–1.08、秩满 |
| 单一输入无关核，不能「选尺度」 | 逐 token 逐段读门 `α_g(h_t)`，写入门不变（读写分离） | 仍在卷积族内，非 token-token 打分 |
| 读写幅度共用参数 | 独立 `scale_route` | — |

**关键**：`docs/MULTISCALE_MEMORY.md` §3 自己写明
「**做不了精确 key→value 检索**（`docs/RETRIEVAL_BOUND.md` 的容量界仍然成立）」，
并给出 L0–L4 闸门。实测 0.5M/4M token 等预算下与单尺度**持平**，不宣称质量提升。

## 本地补充版（v5→v8，本次全部为新增文件）

| 内容 | 它修什么 |
|---|---|
| `docs/theory/` | 训练成本物理/数学边界（T1–T9、Ω、Ω′），单一权威入口 |
| `APPLICATION.md` + `docs/retrieval/APPLICATION.patch.md` | 申请骨架与口径补丁 |
| `docs/retrieval/` | 公平性审计、定容绑定旁路方案、训练式 8-seed 复现 |
| `scripts/analysis/` | 11 个纯标准库复算脚本 + 10 份结果 JSON + `verify_all.py` |
| `compat/`（**已删除**） | Qwen3 形状兼容层 v2；主干收敛后不再提供兼容层 |

**核心发现**：旧 README 的「SGC 0.398 vs attention 1.000 = 信息论上限」
是**任务定义不同 / 单 seed / 无显著性检验**的旧口径，且 attention 臂拿的是
无限 KV oracle。仓库内 `repro/ICML_revised_report.md` 对同一任务 512 配对样本
bootstrap 给 **TS 0.3984 / SGC 0.4199，CI95 [−0.0156,+0.0586] → 噪声内打平**；
`docs/REPRODUCTION_REPORT.md` §二 更直接写「**这是可修的工程缺陷，不是信息论天花板**」。
仓库已有的 `mixer="sgc-bind"` 3 seeds **0.785 vs TS 0.325**（Δ=+0.460，
CI95 [+0.390,+0.505]）已经把精确检索补上。

## 为什么两版不冲突（这是合并的关键）

| | 云端多尺度 | 本地定容绑定旁路 |
|---|---|---|
| 位置 | **主干核内**（极点分组 + 读门） | **旁路**（`bsgc.py` / `binding_memory.py` / `sidecar.py`） |
| 修的缺陷 | 尺度选择 / 字典塌缩 / 读写耦合 | **key→value 精确检索** |
| 状态 | 与单尺度**逐字节相同**，默认关且逐位等价 | 有界定容槽，合计 292 KiB，对 L 仍 O(1) |
| 默认 | `sgc_multi_scale=false` | `sgc-bind` 已注册，opt-in 切换 |

云端文档明说「精确检索靠别的机制」——正好由本地这条线接上。**不要重复造轮子**：
（已删除的 Qwen3 形状兼容层）的 `build_backbone_from_repo()`
直接实例化仓库已有的 `BindingSpectralConv`，不另写一份 mixer。

## 合并纪律（逐条可核验）

1. 先 `git merge --ff-only FETCH_HEAD` 到 `5cb6cfd`，**云端 12 个文件零改动**
2. 本地内容**全部为新增文件**，不覆盖任何云端文件
3. 唯一共享文件 `CHANGELOG.md` 采用**顶部追加**，云端 21 行原文完整保留
4. `README.md` **不直接改**（云端刚改过，避免覆盖意图）；旧 0.398 口径的
   建议替换段落放在 `docs/retrieval/APPLICATION.patch.md` §1 与
   `docs/retrieval/README_PORT_PATCH.md`，由维护者决定是否套用
5. `docs/retrieval/INDEX.md` 是 v2–v8 材料总索引，标明当前权威与全部作废项
6. `python3 scripts/analysis/verify_all.py` 一键自检（语法 / JSON / 全链数值 /
   作废口径 / 凭证泄漏 / 云端文件完整性）

## 诚实边界（合并后仍成立）

- 云端多尺度：0.5M/4M token 等预算**持平**，不宣称质量提升
- 本地训练式 8-seed：toy 规模，`attention` 臂 0.210 是同配置未训好，
  **不得解读为「attention 弱」**；消融未复现 HOLA 的锐化增益
- 下一关仍是 **340M from-scratch 多 seed 配对 A/B**；它不过就不写「超越」
- 引理 A / 定理 Ω / Ω′ **不变**；被推翻的是「把 Ω(L) 误用到任务条件化检索」
