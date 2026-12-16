# 材料总索引（避免 8 个补充包互相打架）

> 2026-12-06 已合并入库。下表「包」是**历史版本名**，
> 右栏给出合并后在仓库里的真实路径。

## 当前唯一权威入口

| 用途 | 仓库内路径 |
|---|---|
| 理论（T1–T9 + Ω + Ω′、§6 作废口径表） | `docs/theory/THEORY_CONSOLIDATED.md` |
| 申请骨架 | `APPLICATION.md` |
| 申请口径补丁（**必改**） | `docs/retrieval/APPLICATION.patch.md` |
| 检索旁路 / Ω-2 / 判据 / 阶梯 | `docs/retrieval/RETRIEVAL_AND_COMPAT.md` |
| 公平性审计 | `docs/retrieval/FAIRNESS_AUDIT.md` |
| 训练式 8-seed 复现 | `docs/retrieval/TRAINED_FAIR_REPRO.md` |
| 执行清单 | `docs/retrieval/START_HERE.md` |
| 兼容层修正说明 | `docs/retrieval/COMPAT_V2_NOTE.md` |
| 两版合并说明 | `docs/retrieval/MERGE_NOTE.md` |
| README 口径补丁（**未自动套用 · 历史台账**） | `docs/retrieval/README_PORT_PATCH.md` |
| Qwen3 形状兼容层 | **已删除**（不归档）；旧说明见 git 历史 |
| 一键自检 | `python3 scripts/analysis/verify_all.py` |
| v1–v4 历史理论文档（仅溯源） | `docs/theory/legacy/` |
| 旧设计 / 交付 / 审计台账（统一带收敛注记） | `docs/SGC_FAMILY.md`、根目录 `*_REPORT.md` 等 48 篇 |
| **当前主干新增**：C99 索引核心 | `docs/HASH_CORE_C.md` |
| **当前主干新增**：真实语料等预算预注册 | `docs/REAL_CORPUS_PREREG.md` |
| **当前主干新增**：全口径优于 Attention 结果矩阵 | `docs/ALL_GATES_UNIFIED.md` |
| v7 作废兼容层（**已删除**） | `compat/legacy/`（历史路径） |

## 历史包 → 合并后状态

| 包 | 定位 | 状态 |
|---|---|---|
| v1 物理边界包 | T1–T7 | `docs/theory/legacy/`，含作废 `17 J` |
| v2 物理极限阶梯 | L0–L7 + Landauer 修正 | legacy；含作废 `t_ML`/量纲错误 |
| v3 冲线 T9 | 6ND→4ND | legacy；条件乘积勿当预算 |
| v4 定理 Ω | 三维物理联合界 | legacy；§4 已被 Ω′ 收敛 |
| **v5 终版收敛** | 单一理论入口 + APPLICATION + 5 脚本 | ✅ 理论权威（`docs/theory/`） |
| v6 检索与兼容 | Ω-2 / 旁路 / Qwen 形状契约 | ✅ 方案（`docs/retrieval/`），Ω-2 为条件推论 |
| v7 立即开工 | 公平性审计 + 构造性探针 + 初版兼容层 | ⚠️ 审计 ✅ / **兼容层作废并已删除**（历史 `compat/legacy/`） |
| **v8 训练式复现** | 8-seed 复现 + 兼容层 v2 + 申请补丁 | ✅ 最新（`docs/retrieval/` + `compat/`） |
| **云端 `5cb6cfd`** | 多尺度分层记忆 + 蒸馏/会说话闸门 | ✅ 12 文件零改动保留，见 `MERGE_NOTE.md` |

## 全局作废口径（以 `THEORY_CONSOLIDATED.md` §6 为准）

`17 J`、`t_ML=1.75e−16 s 是绝对时间下限`、`3.381e37`、
「SimplCore 已到物理极限」、「无 KV 缓存」绝对口径、
「0.398 vs 1.000 是信息论上限」、v7 初版兼容层、
「三条同时取等可构造」。

## 未变

引理 A、定理 Ω / Ω′、松弛链单调性。被推翻的是
「把 Ω(L) 误用到任务条件化检索」，不是信息论下界本身。
