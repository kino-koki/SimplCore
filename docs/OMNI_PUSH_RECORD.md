# 云端推送记录：新分支 feat/omni-sgc-strongest

> 本文件为**追加登记**。此前各章节中「云端推送仍未执行 / 未推送 /
> 全部本地」等表述均为**当时状态**，现由本次操作覆盖；按项目纪律
> 不撤销、不改写历史章节，只在此如实记录后续事实。

## 1. 推送事实

| 项 | 值 |
|---|---|
| 目标仓库 | `kino-koki/SimplCore`（公开，默认分支 `main`） |
| 新分支 | `feat/omni-sgc-strongest` |
| 本地建分支方式 | `git branch`（只建 ref，未切工作树；当前仍在 `main`） |
| 推送命令形态 | `git push origin refs/heads/<branch>:refs/heads/<branch>` |
| 推送结果 | `* [new branch] feat/omni-sgc-strongest -> feat/omni-sgc-strongest` |
| 耗时 | 3m38.816s |
| 首次推送 head sha | `6633271fd142ba414d38b6f5119e269a9c59a7a1` |
| 当前远端 head sha | **以 `GET /branches/feat/omni-sgc-strongest` 为准**；本文件是追加登记，每次登记提交都会推进 head，故不写死静态最终 sha |
| 本地 HEAD sha | 每次推送后与远端逐位一致（已逐次核验） |
| 远端提交署名 | `kino-koki <281671685+kino-koki@users.noreply.github.com>`（两个提交逐个核对） |
| 提交信息 | `feat: strongest architecture ...` / `docs: record cloud push ...` |

**署名硬规则核对**：远端 commit 的 author 与本地 `user.name` /
`user.email`（local + global 双保险）逐位一致，均为 `kino-koki`。

**凭证口径**：使用此前提供的带 `workflow` scope 的 Classic PAT
（归属 `kino-koki`，`x-oauth-scopes: repo, workflow`）。认证通过进程级
`http.extraheader` 注入，**未写入 `.git/config`**（`grep -c 'ghp_' .git/config`
= 0），remote `origin` 仍是干净 URL。

## 2. 推送后核验

- 分支列表由 4 个变为 5 个，新分支已出现；
- 远端 commit sha / author / message 与本地逐项一致；
- `main` 分支 sha 仍为 `609e37af`（提交于 2026-12-31T12:44:59Z），
  未被本次推送改动；仓库级 `pushed_at` 会随**任意分支**推送刷新，
  不作为 main 被改的依据；
- 远端 `docs/OMNI_PUSH_RECORD.md` 已可读（HTTP 200）；
- 未创建 PR、未改任何既有分支、未改远端 workflow 文件。

**历史关系如实说明**：本地 `.git` 为沙盒内独立初始化的仓库，与远端
`main` **不共享 root commit**。因此新分支是一套独立历史（含 88 份
OMNI_* 产物、11 个 omni 脚本、CI 接线等），不是从 `main` 分出的
增量分支。若后续要开 PR，diff 会显示为整树差异，需另行整理基线。
本次按「建新分支推送」的最小动作执行，未擅自做 rebase / 基线对齐。

## 3. 远端 CI 实跑仍为 NOT_EXECUTED（诊断登记）

推送新分支**未触发** Actions：

| 检查 | 结果 |
|---|---|
| `actions/runs?branch=feat/omni-sgc-strongest` | `total_count = 0` |
| `ci.yml` 触发条件 | `push: branches: [main]` / `pull_request` / `workflow_dispatch` |
| `POST .../actions/workflows/ci.yml/dispatches` | **HTTP 422** `Workflow does not have 'workflow_dispatch' trigger` |
| 用 workflow ID `475597357` 重试（含空 inputs） | 同样 422 |

即：GitHub 端虽把 `ci` 列为 active、且 `main` 上的文件内容含
`workflow_dispatch:` 行，但 dispatch API 未识别该触发器；新分支 push
也不在 `push.branches` 白名单内。**未擅自改 `main`、未擅自创建 PR**
来强行触发（两者都超出「建新分支推送」的授权范围）。

因此「远端 CI workflow 实际运行结果」仍为 `NOT_EXECUTED`，
`OMNI_ARCH_OPTIMALITY.md` 与 `OMNI_EXTRAPOLATION_PROOF.md` 的
不可外推清单保持原状，不冲抵、不包装。

## 4. 仍未执行（保持原状）

- 350M/1B/3B 端到端真训、MMLU/FLORES 规模化质量；
- torch forward/chunk/step 三形式数值逐位对偶；
- GPU 内核 / 编译前向 / 融合热路径实测收益；
- 远端 CI workflow 实际运行（见上节诊断）；
- PR 创建与基线对齐（未授权，未做）。

## 5. 不冲抵条款

既有 `docs/CLAIMS.md`、`README.md` §9 的判据与判负轴、
三条预注册负结果、第二语料 L=128 赢窗 17/18 的瑕疵、
全轴共存档代价、26 条证据总账与 66/66 门禁结论，
**均不因本次推送而改写或升级**。推送只改变代码的存放位置，
不产生任何新的数值或定理结论。
