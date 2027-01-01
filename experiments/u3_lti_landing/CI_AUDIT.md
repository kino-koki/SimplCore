# 云端 CI 核验（如实登记，不修复、不包装）

> `workflow_dispatch` 触发标准 `ci`（`github/workflows/ci.yml`），
> 分支 `exp/u3-lti-landing`，run `53110180607`，head `502e9512`。
> 触发时间 2027-01-01T08:00:12Z，结束 08:01:07Z。

## 结论：**failure（既存问题，与本次新增无关）**

| 项 | 实测 |
|---|---|
| run 结论 | `failure` |
| `core` | `failure`，**第 7 步 `Production readiness gate (torch-free)`** 退出 1 |
| `full` / `package` | `skipped`（`needs: core`） |
| 前 6 步 | 全 `success`：`Set up job` / `checkout@v4` / `setup-python@v5` / `Install minimal deps` / `Byte-compile every Python file` / `Naming policy guard (torch-free)` |
| 后续 75+ 步 | `skipped` |

命令：`python scripts/production_readiness_gate.py --out docs/PRODUCTION_READINESS.json`
（`EXPECTED_GATES = 224`）。**job 日志 API 返回 403 不可读**，因此具体
哪一个门禁 FAIL 无法定位，按纪律登记为**归因不可读**，不猜测、不补写。

## 为什么判「与本次改动无关」

1. 本分支只新增 `experiments/u3_lti_landing/` 下 17 个文件，
   **未改** `main` / `registry.mixer_kinds` / `SimplCoreConfig` 白名单 /
   `EXPECTED_GATES` / `MANIFEST.sha256` / `deploy/ci/ci.yml` / `simplcore/`
   / `README.md` / §9 / `CLAIMS.md` 原表行；parent 仍是 `main@609e37af`。
2. 失败点之前的 `Byte-compile every Python file` 与 `Naming policy guard
   (torch-free)` 均 `success`，说明新增的 3 个 `.py` 与全部文档/JSON
   未破坏编译与命名策略。
3. `production_readiness_gate.py` 的静态扫描根为 `simplcore` / `scripts` /
   `docs` / `deploy` / `benchmarks` / `configs` / `.github`，**不含
   `experiments/`**；冲突标记复用的 `repo_state.conflict_markers` 只扫
   git 跟踪文本文件，本轮产物不含冲突标记。
4. **历史上 8 次** `workflow_dispatch`（`exp/depth-bus-open-sgc`，
   2026-12-31 15:34–18:46Z）**全部** `failure`，且
   `experiments/purity_budget/REPORT.md` 的「云端附带复核」已明确登记
   「core 在第 7 步 `Production readiness gate (torch-free)` 退出 1 ⇒
   run `failure`，`package`/`full` 按 `needs: core` skipped」。
   即该失败在本分支创建之前就存在。

## 纪律登记

- 本分支**不修复**该门禁（修它会触碰 `scripts/` / `docs/` 等受保护路径，
  超出「独立实验分支」授权范围）。
- CI 结论不参与 `CHECK.json` 的 J0–J7 判定，也不改变 `REPRO.json` 的
  `BITWISE_REPRODUCED`；两份读数产物都是本地实跑结果。
- 失败的**具体门禁归因**因日志 403 不可读，状态等价于 `NOT_EXECUTED`，
  不写入任何成功/失败猜测。

## 复现

```bash
# GitHub Actions → ci → Run workflow → branch: exp/u3-lti-landing
# 或
gh workflow run ci.yml --ref exp/u3-lti-landing
```
