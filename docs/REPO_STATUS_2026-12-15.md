# 仓库状态与清单口径（2026-12-15）

这份文档回答一个具体问题：**清理之后，仓库里还有什么、旧清单还算不算数、哪些东西去哪了**。
它是状态说明，不改变任何现有资产；`MANIFEST.json` 与 `atlas/MANIFEST.sha256` 保持原样，
因为两者都是历史证据，改写它们等于篡改证据。

## 1. 当前结构

| 项 | 值 |
|---|---|
| 默认分支 | `main` |
| 分支数 | **1**（只有 `main`） |
| tag 数 | **4**（均为轻量归档引用） |
| PR / issue / release | 0 / 0 / 0 |
| wiki / projects | 关闭 |
| main 树 | 2873 个文件 / 59.55 MB |
| GitHub `size` | 约 129 MB（含 199 个 commit 的历史对象与 4 个 tag） |

`size` 明显大于当前树，是因为**删分支清的是引用与导航，不是存储**：commit 历史对象和
tag 仍保留。真要瘦身得 rewrite history，那会破坏所有 SHA 引用与恢复清单，不做。

## 2. 四个归档 tag

2026-12-15 把 4 个已收敛的旧分支逐个打 tag 并校验后再删分支，
内容零丢失（树均 `truncated=False`）：

| tag | 原分支 | commit | 树的 blob 数 |
|---|---|---|---|
| `archive-20261215-a2-qwen3-06b` | `a2-qwen3-06b` | `21141e7d` | 2941 |
| `archive-20261215-copilot-save-all-worktree-20261112` | `copilot/save-all-worktree-20261112` | `d9a88bd2` | 908 |
| `archive-20261215-exp-sgc-purity-parity` | `exp/sgc-purity-parity` | `52b5371f` | 2927 |
| `archive-20261215-merged-with-delta` | `merged-with-delta` | `ee3cae96` | 1880 |

它们各自承载 `.archive/`、atlas PDF 等 `main` 没有的历史资产。需要恢复成分支时：

```bash
git push origin refs/tags/archive-20261215-<name>:refs/heads/<name>
```

## 3. 实验分支的去向

| 原分支 | 去向 |
|---|---|
| `exp/phase-trunk` (`8885ee9`) | 12 个差异文件全部落在 [SimplCore-Phase](https://github.com/kino-koki/SimplCore-Phase) 的 `main`（逐路径核对 12/12），commit 仍可按 sha 访问 |
| `exp/bandwidth-index` (`f58b680`) | 26 个 `experiments/bandwidth_index/` 文件 + `ARCHIVE.md` 归档在新仓库 `archive/bandwidth-index` 分支 |

本仓库 homepage 指向新仓库；新仓库 homepage 回指本仓库。

## 4. `MANIFEST.json` 的口径（重要）

根目录 `MANIFEST.json` 是 **V7 生产链路时期的 34 条根目录资产清单**，不是当前树的全量清单。
2026-12-15 逐条用 sha256 核验，结果如下：

| 结果 | 条数 | 说明 |
|---|---|---|
| sha256 一致 | **17** | 与清单记录逐位相同 |
| sha256 不符 | **1** | `README.md`：清单记 6060 字节 / `643282bc…`，当前 11102 字节 / `7781edd5…`。README 后来重写，清单没有跟着更新 |
| 按 PATH_MOVED 归位 | **3** | `contract_check.json`、`contract_check.py`、`migrate_qwen3.py` 现在位于 `Simpl-Cloud/SimplCore_架构源码/02_1.7B生产链路_V7/` |
| 已移出 main | **13** | `model.npz`、`student.npz`、`push_*.ps1`、`modeling_simplcore_v7.py`、`qwen3_tokenizer/*` 等 V7 运行时产物/权重/迁移脚本 |

后两类与 README 开头「第三方模型的微调/迁移脚本、营销与投稿文档、历史产物已移出
（可从 git 历史取回）」以及 `docs/RESTORE_REPORT.md` 的 313 文件归位记录一致，
**不是误删**。想自查时：

```bash
python - <<'PY'
import json, hashlib, os
d = json.load(open('MANIFEST.json'))
for p, v in d.items():
    if not os.path.isfile(p):
        print('MOVED/MISSING', p)
    elif hashlib.sha256(open(p, 'rb').read()).hexdigest() != v['sha256']:
        print('HASH_CHANGED', p)
PY
```

结论：**用 `MANIFEST.json` 判断当前树是否完整是不对的**；它是历史快照。
当前树的权威口径是 `git ls-tree -r main`；`atlas/MANIFEST.sha256` 则是 atlas 归档的独立清单。

## 5. 本轮修掉的真实缺陷

`pyproject.toml` 里两个 console script 声明指向不存在的符号，`pip install -e .` 能成功但一调用就崩：

| 命令 | 原声明（坏） | 现声明 |
|---|---|---|
| `simplcore-corpus` | `simplcore.core.training.data:main` | `simplcore.core.training.data.cli:main` |
| `simplcore-presets` | `simplcore.core.model.config:report_presets` | `simplcore.core.model.config:config_main` |

见 `d3886ea`，只改这 2 行。改动前先确认 `pyproject.toml` 不在 `MANIFEST.json`、
`atlas/MANIFEST.sha256`、`atlas/RESTORE_HASH_COMPARE.tsv` 的 hash 记录中，资产自洽不受影响。
新仓库侧已把「20 个入口全部可导入」加进 `ci/verify.yml` 的回归步骤。

## 6. 验证读数（2026-12-15，CPU fp32）

| 检查 | 结果 |
|---|---|
| `python scripts/validate_imports.py` | **8/8 PASS**（loss 6.9779 → 3.9285） |
| `python scripts/verify_pipeline.py --quick` | **5/5 PASS + 2 SKIP**（SKIP = 本机无教师 ckpt，非回归） |
| `python -m simplcore.core.train --help` | 退出码 0，README 主训练命令可用 |
| `pyproject.toml` 的 20 个 console script | **20/20 可导入且符号存在** |
| 凭据模式扫描（main 2122 个文本 blob） | 6 类模式 **0 命中** |
| README 引用的 14 个 `docs/*` 文件 | **0 缺失** |

CI 尚未启用：新仓库的 `ci/verify.yml` 是写好的完整 workflow，但当前凭据缺 `workflow` scope，
GitHub 拒绝创建 `.github/workflows/*.yml`，README 已如实说明并给出一行启用命令。

## 7. 边界

README §9 的诚实边界继续有效：只验证了机制正确性，没有验证规模化的质量；
与 attention 的对照只在 synthetic 上跑过；任何「追平/超过」的说法都必须过
`simplcore.core.eval.equal_budget` 的配对区间与吞吐闸门。
