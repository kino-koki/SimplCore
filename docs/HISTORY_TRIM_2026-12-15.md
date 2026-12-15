# 历史瘦身与引用收紧（2026-12-15）

> 本文件是瘦身后的**唯一**新增内容。当前工作树除本文件外，逐 blob 与此前
> `main`（`b7eb537`，tree `9253ae20`）完全相同：1532 个 blob / 45,738,372 B。

## 1. 做了什么

- `main` 由含 199 commits 历史的合并提交，重写为**一条无 parent 的根提交**，
  直接引用上述 tree（仅追加本台账）。旧的 199 commits 及其历史 blob
  从所有可达引用中断开。
- 删除 5 个实验分支引用与 4 个归档 tag 引用（sha 见 §3），使旧对象
  不再被任何 ref 挂住。
- 给 `main` 加分支保护：禁止强推、禁止删除（含管理员）。

## 2. 为什么可以这样收

本轮之前已确认：历史对象与 4 个 tag 是云端 `size` 约 127 MB 的主要来源，
而当前树只有约 43.6 MiB。删分支/tag 只清引用、不清存储；真正瘦身必须
断开历史可达性。当前树里保留了全部主架构、验证链、命名台账、SMM 自进化
治理环与 append-only 证据文档，工作树零资产损失。

## 3. 被删引用与恢复指针（历史只读记录）

| 引用 | sha | 树规模 |
|---|---|---|
| 旧 main | `b7eb537f43e1753cc3b6d5f7272ae6538128aa50` | 1532 blob / 45.7 MB |
| 合并双亲 | `5bb2a5d723e5b0dada471a385a8316e76c97bfb1`、`e9e357d40e6d5b7de0cb441e0823f7147f1aa3b6` | 命名清理线 / SMM 线 |
| 12-14 main | `87e6b5a` | 199 commits 快照锚点 |
| `exp/expressivity-plan` | `62c9de3d` | 10 独有文件 |
| `exp/m3-window` | `9ff64d21` | 12 独有文件 |
| `exp/sgc-unified` | `dac4b46b` | 25 独有文件 |
| `exp/naming-cleanup` | `3a107eee` | 已并入 main 链 |
| `exp/naming-semantic` | `5bb2a5d7` | 已并入 main 链 |

4 个归档 tag（原 4 个旧分支的恢复入口）：

| tag | commit | blob 数 | 字节 |
|---|---|---|---|
| `archive-20261215-merged-with-delta` | `ee3cae96` | 1880 | 42,896,372 |
| `archive-20261215-exp-sgc-purity-parity` | `52b5371f` | 2927 | 193,751,023 |
| `archive-20261215-copilot-save-all-worktree-20261112` | `d9a88bd2` | 908 | 34,251,520 |
| `archive-20261215-a2-qwen3-06b` | `21141e7d` | 2941 | 193,870,267 |

**归档去向**：[SimplCore-Phase](https://github.com/kino-koki/SimplCore-Phase)
的 `archive/simplcore-exp-20261215` 分支（`e795d5bd`）保存了：
- 3 个实验分支共 **47 个独有文件**，按 `<分支名>/<原路径>` 存放，内容逐 blob 一致；
- 4 个 tag 的**完整文件清单**（`tag_manifests/*.tsv`：路径 + git blob sha1 + 大小，
  共 8656 行），可精确审计被断开的历史内容。

## 4. 诚实边界

- 4 个 tag 的**内容本身**没有复制到别处，只留了清单。GitHub 对 dangling
  object 的回收策略由平台决定：在 gc 前仍可按上表 sha 访问，gc 后不可恢复。
  这是一次**有意的、已登记的**历史资产取舍，不是静默删除。
- `size` 是否立刻下降取决于服务端 gc；本文件记录的是**引用层面**的收紧，
  不假装已测到存储下降。
- 重写历史会改变所有 commit sha：任何引用旧 sha 的外部脚本、bookmark、
  论文附录需改指向本仓库当前 `main` 或 Phase 归档分支。
- 架构口径未变：O(1) 流式、纯度 100/100、双形式对偶、SMM 默认关闭、
  `evolution_attainment()` 仍为「还没」。

## 5. 复验

`validate_imports.py --quick` 8/8、`verify_pipeline.py --quick` 5/5+2 SKIP、
`test_smm_self_evolution.py` 12 项、theory `audit.py` 65/65、关键守护测试集全绿；
`mixer_kinds()` 8 个不变，旧模块名残留 0。
