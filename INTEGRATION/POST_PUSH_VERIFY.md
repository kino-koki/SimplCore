# 推送后全量复核（信任根背书）

> 基准：`main` = `fa9296cfe1`（收口层同步完成后的 head）。
> 方法：以远端 git tree 为唯一信任根，机械重算交付快照的各项口径；
> 再实跑能在当前环境执行的自证脚本；最后把复核能力固化进
> [`verify_integration.py`](verify_integration.py)。
> 相关：[`SYNC_REPORT.md`](SYNC_REPORT.md)、[`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) §8。

## 1. 机械复核（远端 git tree → 清单 → 工作区）

| 项 | 读数 |
|---|---|
| 远端总文件 | 2453（验证目录 199 / INTEGRATION 5） |
| `MANIFEST.sha256.local` | **198 条**，清单自身排除 |
| stable（远端有、清单背书、逐位一致） | **198 / 198** |
| 不一致 | **0 []** |
| 远端有但清单未收 | **0 []** |
| 清单有但远端无（new_A） | **0 []** |
| `diff` | **[]** |
| 根 `MANIFEST.sha256` | **345/345 零失配** |
| 远端 tree vs 本地工作区 | **0 差异** |
| `HEAD_SNAPSHOT.json` 的推送前分类 | 194 stable + 5 pending_M；推送后按同口径重算即 198 stable / 0 pending_M / 0 new_A |

结论：上一轮收口层的 5 个 `pending_M` 已全部落地为稳定文件，
**背书链闭合**：`git tree → MANIFEST.sha256.local → 交付文件`，
`DELIVERY_CHECK.json` 独立背书清单自身，`INDEX.md` 只导航。

## 2. 实跑自证（不只看静态自证）

| 命令 | 结果 |
|---|---|
| `python scripts/ultra_long_recall_check.py` | Q1–Q8 **8/8 PASS** |
| `python scripts/unified_single_config_check.py` | Q1–Q8 **8/8 PASS** |
| `python scripts/check_ci_equiv.py --check` | **PASS**（core 78 / package 3 / full 4） |
| `python INTEGRATION/verify_integration.py` | **10/10 PASS**（本轮增强后为 11/11） |
| `python scripts/validate_imports.py --quick` | **SKIP**：本环境无 `torch`，按仓库「缺料记 SKIP、不记 FAIL」纪律登记 |

## 3. 实跑中复现的覆盖事件（与 §39 同型，已恢复）

两个 `*_check.py` 都会把结果**写回自己的 `docs/*_CHECK.json`**。实跑后：

- `docs/ULTRA_LONG_RECALL_CHECK.json`：2590 B → 被写成含本机环境字段的版本；
- `docs/UNIFIED_SINGLE_CONFIG_CHECK.json`：3049 B → 同样被覆盖；
- 与远端 git tree 出现 **2 处字节差异**，判据读数本身（Q1–Q8）全 PASS 未变。

处置：从远端 git tree 的 blob 恢复两份原字节（2590 / 3049 B），
恢复后远端 tree vs 工作区 **0 差异**、两份清单零失配、
`git status` 干净。**读数、阈值、判据、结论一项未改**，
与 `DELIVERY_CHECK.json` 的 `stage39_restore_note` 所记
「本地实验产物覆盖已交付读数（测量流程缺陷，非代码/结论缺陷）」
完全同型——这证明该纪律不是一次性补丁，而是这类多轮联合开发的
**结构性风险**；也解释了为什么整合层需要机械化的防覆盖核验。

## 4. 固化到自检（原地改这一份，未新建并行副本）

`verify_integration.py` 追加三项只读核验：

1. **验证目录双向覆盖**：实际文件集合与 `MANIFEST.sha256.local`
   逐项对照（清单自身排除），任何未经哈希背书的新文件即 FAIL；
2. **工作区干净**：`git status --porcelain` 必须为空，未提交变化
   会破坏推送后一致性；
3. **`--tree <json>` 模式**：传入 `{"head":..., "blobs":{路径: git blob sha}}`
   快照，机械比对远端 git tree 与本地工作区，用于推送后全量复核。

```
python INTEGRATION/verify_integration.py
python INTEGRATION/verify_integration.py --tree <远端 tree 快照.json>
```

本轮推送完成后以新 head 的 tree 快照复跑：**11/11 PASS**。

## 5. 边界（照旧，不动）

- 不回填 `HEAD_SNAPSHOT.json` 的推送前 head（其 `historical_note`
  已声明不回填以免写循环）；本复核以新报告独立背书当前 head，符合
  仓库「推送后由下一轮全量复核背书」惯例；
- 不动 `DELIVERY_CHECK.json` 的历史快照字段与 `P39` 判据；
- 不改 `BEST_RECIPE` 配方 10 项、任何判负台读数、`DENIED` 主判据、
  `NOT_ALL_GATES` / `DIAGNOSTIC_NOT_ALL_GATES` / §35 U6、README §9；
- 12-15 之前历史被压成单根提交，更早状态无法考古。
