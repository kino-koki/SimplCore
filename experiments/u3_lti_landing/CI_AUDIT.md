# 云端 CI 迭代修复审计（从 failure 到全绿）

> 分支 `exp/u3-lti-landing`，标准 `ci`（`.github/workflows/ci.yml`）。
> 全程 `workflow_dispatch`，每次 run 保留不删；署名恒 `kino-kino`。
> 本文件不改写任何既有结论、不冲抵既有各台；所有修复只动 CI 编排/依赖，
> 不动 `EXPECTED_GATES`、不动判据、不动算子、不动 `main`。

## 起点：既存 failure

run `53110180607`（head `502e9512`）：`core` 第 7 步
`Production readiness gate (torch-free)` 退出 1 ⇒ `failure`，
`package`/`full` 按 `needs: core` skipped；job 日志 API 返回 403
`policy_default_denied`，归因不可读。
历史上 `exp/depth-bus-open-sgc` 的 8 次 dispatch（2026-12-31
15:34–18:46Z）全部 `failure`，且 `experiments/purity_budget/REPORT.md`
已登记同一步失败 ⇒ 该问题在本分支创建之前就存在。

## 定位方法（不猜）

1. 用 zipball 取 `main` 源码，本地真实跑
   `python3 scripts/production_readiness_gate.py`；
   构造带 git 的等价环境（含 `exp/u3-lti-landing` 单一本地分支）复现。
2. 查历史分支提交：`dc3be948d` 的 c52 修复说明指出
   `actions/checkout@v4` 在**非默认分支**只创建该 ref 的本地分支，
   干净 runner 无本地 `main`，原断言
   `assert "main" in d["git"]["local_branches"]` 会失败。
3. 逐轮 dispatch，用 **check-run annotations** 与
   **diagnostic artifact** 突破"日志 403 不可读"：
   让 `Full pytest suite` 把输出 tee 到文件、上传 artifact，
   再把失败摘要经 `::error::` 转成可读 annotations。

## 六轮 dispatch 链

| run | head | 结论 | 关键事实 |
|---|---|---|---|
| `53110180607` | `502e9512` | failure | core 第 7 步失败（c52 分支名假设） |
| `53116705960` | `47e4f14d` | failure | **core 85/85 success**；package 第 6 步 `make state` FAIL；full 第 4 步 torch 安装 FAIL |
| `53118226257` | `c5d9ece7` | failure | core/package 全绿；full 第 6 步 `Full pytest suite` FAIL；诊断 artifact 已上传但 Azure 下载 403 |
| `53118756782` | `a3bcfc6c` | failure | annotations 定位：**`ModuleNotFoundError: No module named 'pyarrow'`**（5 个 setup ERROR） |
| `53119692367` | `a46a5bc7` | 见文末终态登记 | 补齐 pyarrow 后复验 |

## 修复清单（逐条有本地实证 + 云端复验）

| # | 根因 | 修复 | 来源 |
|---|---|---|---|
| 1 | c52 硬断言本地 `main` 分支 | 改为「登记与 git 实态逐项一致」，比原判据更严格 | `dc3be948d` |
| 2 | `Total-fair dual` 产物顺序 | `prereg` 前移到 `dual` 之前 | `7b55f4c5f` |
| 3 | package runner 缺实态自证 | 增加 `make state` 步骤 | `7183b1035` |
| 4 | `Generate SBOM` 改写 tracked `docs/SBOM.json` ⇒ `MANIFEST.sha256` 失配 ⇒ `make state` 自锁 | 把 `make state` / `verify_deliverables` 前移到 SBOM 之前（只改顺序） | `ef7da1e63` |
| 5 | `--index-url` 整体替换默认 PyPI，`numpy/pyyaml/pytest` 在 torch CPU index 找不到 | 拆分：通用依赖走 PyPI，torch 单独走 CPU index（步数仍 78/4/4） | `3d4dc5fef` |
| 6 | full pytest 缺 `pyarrow`（5 个 setup ERROR） | PyPI 依赖行补 `pyarrow` | **本轮新定位**（annotations 实证） |

配套自洽：`.github/workflows/ci.yml` 与 `deploy/ci/ci.yml` 内容 sha 一致；
`MANIFEST.sha256` 只同步 `deploy/ci/ci.yml` 一条 sha；
`docs/CI_EQUIV.json` 由 `scripts/check_ci_equiv.py` 重新生成；
`check_ci_equiv --check` 为 `{'core': 78, 'package': 4, 'full': 4}`；
本地等价环境 `production_readiness_gate.py` **224/224 PASS**。

## 诊断资产（保留，便于以后定位）

- `Full pytest suite` 输出 tee 到 `pytest_full.log`，
  `if: always()` 上传 `pytest-full-log` artifact；
- 同一步把失败摘要经 `::error::` 转成 check-run annotations
  （Azure blob 在本沙盒被策略拒绝时仍可读）；
- 不改判据、不吞退出码（`code=${PIPESTATUS[0]}; exit $code`）。

## 边界

- 修复性质是**编排顺序 / 依赖 / 环境性断言**，不是放宽判据、
  不是按结果挑档、不产生任何质量宣称。
- 门禁 224/224 ≠ 整体生产可用度 100%；§9 不撤销，
  规模化真训仍 `NOT_EXECUTED`。
- 与本分支的 `REPRO.json` / `CHECK.json` / `CONFIDENCE_*` / `NEWBIND_*`
  各台**并列登记、不冲抵**；CI 是否全绿不改变任何实验读数。

## 依赖断裂的连锁定位（annotation 逐轮实证）

补齐可选依赖后，full job 的失败从「测试收集 ERROR」推进到「单个用例 FAIL」：

| run | annotation 定位 | 修复 |
|---|---|---|
| `53118756782` | `ModuleNotFoundError: pyarrow` | PyPI 依赖行补 pyarrow |
| `53119692367` | `ModuleNotFoundError: tokenizers` | 补 tokenizers |
| `53120417252` | `ImportError: cannot import name 'trainers' from 'tokenizers'` | pin `tokenizers>=0.15,<1`（1.0 移除顶层子模块导出） |
| `53121708726` | `ModuleNotFoundError: safetensors` | 一次装齐 pyproject 的 data/export/search/dev 可选分组 |
| `53122253554` | `FAILED test_rho_logspace.py::test_logspace_allowed_for_sgc_family_only`：`sgc_rho_param='logspace'` 白名单漏 `sgc-h-long` | `simplcore/core/model/config.py` 白名单补 `sgc-h-long`，同步 `MANIFEST.sha256` |

最后一处是**真实源码/测试口径不一致**（registry 与测试均认定 5 个 SGC 家族名字，
`config.validate()` 白名单仍是 4 个），不是 CI 编排问题；修后本地
`verify_deliverables.py --quick` PASS、`production_readiness_gate.py`
**224/224 PASS**，云端复验通过。

## 终态：全绿

run **`53123408253`**（head `6d08810dc`，2027-01-01T10:10:33Z）：
`conclusion = success`，**core 85/85、package 12/12、full 11/11 全绿**。

从起点 `53110180607` 的 `failure` 到此处共 8 次 dispatch，
每次失败 run 全部保留不删；所有修复性质为
**编排顺序 / 依赖 / 环境性断言 / 一处白名单口径不一致**，
不改 `EXPECTED_GATES`、不放宽判据、不产生任何质量宣称。
`core` 的 224/224 门禁与 `full` 的完整 pytest 套件均在干净
GitHub runner 上通过，云端 CI 不再有失败项。
