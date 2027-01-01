# 文件署名统一登记：kino-koki

> 范围：本地分支 `exp/diffusion-sgc`，**只在本地开发，不推送云端**。
> git 提交署名沿用此前定下的 `kino-koki` 规则（本登记只涉及**文件内容署名**）。

## 1. 改了什么

把全分支文件里的**版权/作者署名主体**统一为 `kino-koki`，不再使用
虚构公司名「青奈科技」及其变体。共 **362 个文件、369 行署名 + 7 条清单同步**：

| 原署名形态 | 行数 | 新署名 |
|---|---|---|
| `# Copyright 20XX (C) 六安市青奈科技有限责任公司` | 337 | `# Copyright 20XX (C) kino-koki` |
| `// Copyright ...`（C++ 头） | 11 | `// Copyright 20XX (C) kino-koki` |
| 无前缀 `Copyright ...` | 8 | `Copyright 20XX (C) kino-koki` |
| 英文双名 `# Copyright ... Lu'an Qingnai Sciences Technology Co., Ltd. / 六安市青奈科技有限责任公司` | 7 | `# Copyright 20XX (C) kino-koki` |
| BOM 开头版权行 | 2 | 保留 BOM，`kino-koki` |
| `LICENSE`：`Copyright (c) 2026 kino-koki` | 1 | 本次统一后维持 `kino-koki`（原改为 `kino-kino`，已回退） |
| `pyproject.toml`：`authors = [{ name = "青奈科技青小团团队" }]` | 1 | `authors = [{ name = "kino-koki" }]` |
| `__author__ = "..."`（2 处） | 2 | `__author__ = "kino-koki"` |
| `MANIFEST.sha256` 受影响条目 | 7 | 按新内容重算，不回填别处 |

替换按**行**精确匹配署名位置，年份、前缀风格（`#` / `//` / BOM / 无）、
`(C)` 标记、`(c)` 标记全部保留；diff 为严格 1:1（376 增 / 376 删），
没有任何非署名内容被截断或改写。

## 2. 明确没改的（不是遗漏）

- **数据正文里的公司名**（约 1191 行）：`data/identity/*.jsonl`、
  `data/multilingual_raw/*`、`corpus.txt` 等语料与 gold/pred 文本里
  的自我介绍属于**实验数据内容，不是署名**；改动会污染身份评测与
  既有证据链，故保留。
- **历史 commit 作者记录**：`docs/FINAL_ALIGNED_EVIDENCE.json`、
  `docs/SEMANTIC_ASSOC_EVIDENCE.json` 里 `"author": "kino-koki"`
  记录的是外部提交的历史事实，改掉等于篡改证据，故回退保留。
- **GitHub 仓库地址**：`github.com/kino-koki/SimplCore` 等是 URL，
  不是署名。
- **描述性句子**：本分支文档里的「git 署名恒为 `kino-koki`」是
  对当时提交元数据的事实陈述，与文件内容署名不是同一层，保留。
- README §9、`EXPECTED_GATES`、既有判定读数一概未动。

## 3. 自检与如实登记

- `MANIFEST.sha256`：7 条按新内容重算，逐条校验 **345/345 mismatch 0**。
- `scripts/repo_state.py --check`：**PASS**，`hash_mismatches=[]`。
- `scripts/diffusion_v2_wiring_check.py`：**WIRING_PASS**（G1~G6）。
- `scripts/diffusion_purity_probe.py`：**PURITY_PASS**（9/9）。
- `scripts/production_readiness_gate.py`：**实跑 223/224**，唯一 FAIL 是
  「仓库实态自证」项；定位为该硬断言要求本地分支列表含 `main`，
  而本工作区只检出 `exp/diffusion-sgc` 与 `feat/omni-sgc-strongest`
  （clone 口径的环境缺口），**不是本次署名替换引入**；HEAD 登记的
  门禁矩阵仍为 `224/224`，`repo_state --check` 报 `224 / 224`。
  门禁运行时产物 `docs/PRODUCTION_READINESS.json` 已回退到 HEAD，
  不把运行时状态混进本次提交。

## 4. 复现

```bash
git diff -U0            # 逐行核对：全部为署名行 / 清单 hash 行
python3 scripts/repo_state.py --check
python3 scripts/diffusion_v2_wiring_check.py
```


## 5. 本次（集成后）口径

按用户指令「署名改为 kino-koki」，集成版 main 已把全部文件内容署名（版权行、`__author__` / `authors`、LICENSE、git 身份判据）统一为 `kino-koki`；git author/committer 恒为 `kino-koki`。本文件记录的是当时 `exp/diffusion-sgc` 分支的旧口径操作，**文件名按「不删任何文件」原则保留**，不作为当前署名依据；当前口径以 `CHANGELOG.md` 本次登记与 `scripts/omni_sgc_gate.py` 的 `delivery: git identity pinned to kino-koki` 为准。
