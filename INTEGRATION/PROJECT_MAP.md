# 项目结构图与可读性导航

> 2457 个文件、18 个顶层目录、48 个根级文件。
> **本轮没有移动、重命名或删除任何一个既有文件**——原因见 §4。
> 机读版：[`PROJECT_MAP.json`](PROJECT_MAP.json)；
> 最短可执行路径：[`QUICK_START.md`](QUICK_START.md)；
> 唯一收口入口：[`OPTIMAL_VERSION.md`](OPTIMAL_VERSION.md)。

## 1. 先回答"从哪开始读"

仓库最大的可读性问题不是文件多，而是**没有一条从 README 到最优版本的
最短路径**：README 952 行、CHANGELOG 751 KB、docs 647 文件、
167 段追加记录、77 份审计报告，新来的人从根目录几乎不可能自己走通。
本轮把它收成 7 步：

| # | 读什么 | 得到什么 |
|---|---|---|
| 1 | `README.md` §1 / §1.1 / §2 / §9 | 架构一句话、唯一主名 `sgc`、自检命令、**诚实边界** |
| 2 | [`QUICK_START.md`](QUICK_START.md) | 6 条可执行命令，从自检到验收台 |
| 3 | [`OPTIMAL_VERSION.md`](OPTIMAL_VERSION.md) | 全面最优版本：主架构 + 10 项配方 + 7 组最优变体 + 7 层能力 |
| 4 | [`OPTIMALITY_LEDGER.md`](OPTIMALITY_LEDGER.md) | "最便宜 / 最优秀 / 可外推 / 可真实训练"的**精确口径**与机械对账 |
| 5 | `research/sgc_validation/INDEX.md` | 验证目录 199 文件的单一导航 |
| 6 | `docs/CLAIMS.md` + `docs/AXIS_ARCHIVE_INDEX.md` | 宣称状态表 / 47 份判负轴归档 |
| 7 | [`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) | 多轮联合开发的混乱、覆盖与静默丢失实证 |

一句话：**读 3 个文件就能用，读 7 个就能审计**。

## 2. 顶层目录职责（按文件数）

| 目录 | 文件 | 职责 | 入口 | 性质 |
|---|---:|---|---|---|
| `docs` | 647 | 交付证据层：审计/报告/预注册/读数 JSON | `docs/CLAIMS.md` | 证据 |
| `simplcore` | 430 | **核心实现**：core(255)、mm、safety、swarm、production、csrc | `simplcore/core` | 核心 |
| `research` | 339 | 研究台：sgc_validation(199)、gated_readout、axis_sweep | `research/sgc_validation/INDEX.md` | 研究 |
| `atlas` | 308 | 本地源码与图谱：local_src(250)、legacy_mixers | `atlas/README.md` | 归档 |
| `scripts` | 268 | 可复现脚本与自证：probe / check / bench / CI | `scripts/validate_imports.py` | 可执行 |
| `repro` | 117 | 第三方复现与独立报告 | `repro/independent_v9_v11` | 归档 |
| `artifacts` | 92 | 实验产物读数 | `artifacts/metrics` | 证据 |
| `Simpl-Cloud` | 39 | 云端/架构源码快照（中文路径） | `Simpl-Cloud/SimplCore_架构源码` | 归档 |
| `experiments` | 35 | 机制探路实验 | `experiments/expressivity_plan` | 研究 |
| `paper` | 34 | 论文与报告文本 | `paper/reports` | 文档 |
| `theory_work` | 24 | 理论推导与结果 | `theory_work/results` | 文档 |
| `configs` | 21 | 配置（含 legacy、350m/1b/3b 规格） | `configs/pretrain` | 配置 |
| `data` | 16 | 数据与身份语料 | `data/identity` | 数据 |
| `runs` | 14 | 运行期读数缓存 | `runs/axis_probe` | 证据 |
| `INTEGRATION` | 9 | **整合层**：收口/最优栈/审计/自检/验收台/导航 | `INTEGRATION/OPTIMAL_VERSION.md` | 整合 |
| `train` | 8 | 训练入口脚本 | `train/superposition_probe` | 可执行 |
| `deploy` | 7 | 部署资产：ci.yml 三 job、k8s | `deploy/ci/ci.yml` | 部署 |
| `benchmarks` | 1 | 基准说明 | `benchmarks/README.md` | 文档 |

18 个顶层目录里此前**只有 2 个有 README/INDEX**，其余靠约定；
现在由本图 + `PROJECT_MAP.json` 统一给出职责与入口，自检会机械核验
每个目录条目及其入口路径真实存在。

## 3. 48 个根级文件分类

| 类 | 数量 | 例子 | 处置 |
|---|---:|---|---|
| 顶层脚本 | 17 | `bpe.py` `chat.py` `train_simplcore.py` `numpy_lm.py` | 历史主线脚本，只读保留；**新入口统一走 `scripts/` 与 `INTEGRATION/`** |
| 规范/报告 MD | 13 | `README.md` `CHANGELOG.md` `CLAIM_STATUS.md` `NAMING_POLICY.md` | 最短路径见 §1，不必通读 |
| 配置/其他 | 12 | `pyproject.toml` `Makefile` `setup.py` `requirements.txt` | 构建与安装入口 |
| 结果/清单 JSON | 6 | `MANIFEST.sha256` `MANIFEST.json` `results_full.json` | `MANIFEST.sha256` 是 345 条逐字节背书，**不可改** |

根级混杂是历史演进的痕迹，不是设计缺陷：这些路径被 README、CHANGELOG、
CI 与清单共同引用，动一个就会牵出一串失配。

## 4. 为什么"优化结构"用导航层而不是搬文件

一次真实的成本收益计算：

- **搬文件的收益**：目录观感更整齐。
- **代价**：根 `MANIFEST.sha256` 345 条路径失配、
  `MANIFEST.sha256.local` 198 条失配、`INDEX.md` 链接断裂、
  167 段 CHANGELOG 与 77 份报告里的引用失效、
  全部历史读数失去可核验的背书链；而且本仓用 Data API 推送，
  本地 git 索引曾落后于远端 tree（`OPTIMAL_CHECKS.md` §3 的
  354 文件静默丢失就是这么来的），批量移动会放大这类风险。

所以结构优化的正确形态是**虚拟结构层**：用
[`PROJECT_MAP.json`](PROJECT_MAP.json) 把职责、入口、归档属性变成
机读数据，由 `verify_integration.py` 核验；用本文件把它变成人读的
一张表。这与 `NAMING_POLICY.md` §3「改进原地改这一份、历史资产只读
保留」是同一条纪律。

## 5. 重复与冗余的处置口径

- 同职责多副本按 `SUPERSEDED_EVIDENCE` / 只读归档保留，**不删不改名**；
  唯一最优由 [`research/sgc_validation/BEST_VARIANT.json`](../research/sgc_validation/BEST_VARIANT.json) 收口；
- 失败配置不删不藏，47 份判负/历史报告统一在
  [`docs/AXIS_ARCHIVE_INDEX.md`](../docs/AXIS_ARCHIVE_INDEX.md)；
- 已修的重复：`BEST_RECIPE.json` 的 `meta.note` 里 v2/v2b 背书句
  重复追加 4 次，已去重为一份完整链，配方 10 项一项未改；
- 整合层新增文件一律语义名、零轮次编号，不制造新的并行版本。

## 6. 自检

`python INTEGRATION/verify_integration.py` 新增两项：
`PROJECT_MAP.json` 覆盖全部顶层目录且入口存在、
`QUICK_START.md` 与最优性账本齐备。推送后照例由
`--tree <远端 tree 快照>` 全量比对背书。
