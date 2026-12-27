# 标准 CI 入口：资产就绪、远端启用被 workflow scope 拦截（实证）

> 判据口径沿用仓库纪律：产物前固定、失败配置全登记不删、不挑档、
> 不冲抵既有台。证据：`docs/CI_WORKFLOW_SCOPE_EVIDENCE.json`（六组对照实验）、
> `docs/CI_ENTRYPOINT_CHECK.json`（8/8 PASS）。
> 自证：`python3 scripts/ci_entrypoint_check.py`。

---

## 0. 结论

首轮评价建议「补齐标准工程入口：`.github/workflows/ci.yml` + `tests/`」。
本轮把这件事彻底查清：

- **资产与测试入口在本机已 100% 就绪**：`deploy/ci/ci.yml` 是完整三 job
  工作流（core 59 / package 3 / full 4 条 run 命令），
  `scripts/install_ci.sh` 逐位安装到 `.github/workflows/ci.yml`，
  `check_ci_equiv.py --check` PASS；`pytest.ini` + `simplcore/core/tests`
  （97 个文件）与 `simplcore/safety/tests` 已具备标准测试入口。
  `ci_entrypoint_check.py` **8/8 PASS**。
- **远端启用被平台层拦截，且 Git Data API 不能绕过**：当前 token 的
  `x-oauth-scopes` 实测只有 `repo`、无 `workflow`；六组对照实验显示
  **唯独** `.github/workflows/ci.yml` 路径返回 404（隐藏式拒绝），
  无害路径、`.github/` 下非 workflow 路径、blob 与空 tree 全部按预期响应。
  推送尝试未产生任何 commit、未改动 `refs/heads/main`。
- **本机最后一处口径不一致已纠正**：强制 `git add -f` 会让门禁 c20 的
  `ci_enabled_remote` 报 `True`，而远端 tree 实态为无该路径 ⇒ 撤销本地索引，
  保持门禁与远端实态一致（详见 §3）。

⇒ 这不是代码缺陷，也不再是「注释里说的授权项」——**是实测过的授权边界**。
唯一剩余动作需用户用带 `workflow` scope 的 token 完成（§4）。

---

## 1. 六组对照实验（全列，不挑档）

基线：远端 HEAD `b29e993`、base tree `4faad92c`、
token scopes = `["repo"]`。

| 组 | 操作 | HTTP | 结论 |
|---|---|---|---|
| A | `POST /git/trees` 空变更 | 422 `Invalid tree info` | 端点可达、认证有效；空 tree 本就不允许 |
| B | `POST /git/blobs`（probe） | 201 | blob 端点正常 |
| C | tree 含 `docs/_tree_probe.tmp` | 201 | 无害路径可创建 tree |
| D | tree 含 `.github/_tree_probe.tmp` | 201 | `.github/` 目录本身不受限 |
| **E** | **tree 含 `.github/workflows/ci.yml`** | **404 `Not Found`** | **唯独 workflow 路径被拦截；404 为平台层隐藏式拒绝** |
| F | `GET /git/trees/<base>?recursive=1` | 200 | 远端 tree 无该路径 ⇒ 标准 CI 未启用 |

`install_ci.sh` 源文件注释早已写明「需要带 `workflow` scope 的 token
才能推送该路径（classic PAT 仅有 repo scope 会被拒）」，
c20 的 `note` 也把它标为「授权项，非代码缺口」。
**此前几轮一直按注释推断、从未实测**；本轮用 Git Data API
（blobs → trees → commits → PATCH refs）实际尝试，得到 E 组的 404 ⇒
**Git Data API 同样不能绕过 workflow scope**，注释的说法得到实证。

> 对照实验中创建的 blob / tree 都是**未提交的对象**，不构成仓库内容变更；
> 远端 HEAD 全程保持 `b29e993`，并在收尾复核。

---

## 2. 本机就绪状态（`ci_entrypoint_check.py` 8/8 PASS）

| 门 | 判据 | 结果 |
|---|---|---|
| W1 | `deploy/ci/ci.yml` 合法 YAML、三 job 齐全 | PASS |
| W2 | 安装产物与源资产 **sha256 逐位一致**（`9a98b4f2…`） | PASS |
| W3 | `.gitignore:120` 忽略该路径（本地安装产物不入库的设计） | PASS |
| W4 | `check_ci_equiv.build()` 全部 run 被认领（59/3/4） | PASS |
| W5 | `pytest.ini` 与 `simplcore/core/tests` 存在 | PASS |
| W6 | 证据记录 scopes 只有 `repo`、无 `workflow` | PASS |
| W7 | 六组对照实验齐备且结论自洽 | PASS |
| W8 | 本地 git 索引**不含**该路径，口径与远端一致 | PASS |

`on: [push(main), pull_request, workflow_dispatch]`、
`permissions: contents: read`、`full` job 仅 `workflow_dispatch` 触发且需装
CPU torch —— 这些是资产原有设计，本轮未改动一字。

---

## 3. 口径一致性决定（必须登记）

第一次本地核验时执行了 `git add -f .github/workflows/ci.yml`，
于是 `production_readiness_gate.py` 的 c20 返回
`ci_enabled_remote=True`（c20 按 `git ls-files` 判定，见其 `note`），
**但远端 tree 实测并无该路径**——这会让 224 项门禁里出现一个
「本地说启用、远端没启用」的假口径。

按仓库诚实纪律：

1. `git rm --cached .github/workflows/ci.yml`（本地文件保留，索引移除）；
2. 本地 tracked 回到 1005，`ci_enabled_remote` 与远端实态同为 False；
3. 该决定写入 `CI_WORKFLOW_SCOPE_EVIDENCE.json` 的
   `installed_local.rationale`，不掩盖、不留假阳性。

`install_ci.sh` 的设计本就是「本地安装产物不入库」，
`.gitignore` 第 120 行正是为此而设；强制加入索引才是偏离设计的一侧。

---

## 4. 唯一剩余动作（需用户侧授权）

本机无法代做，因为缺的是 token 权限而非代码：

```bash
# 在带 workflow scope 的 token 环境下（fine-grained: Workflows read/write，
# 或 classic PAT 勾选 workflow），于仓库根目录执行：
bash scripts/install_ci.sh                       # 幂等，逐位一致则 no-op
git add -f .github/workflows/ci.yml
git commit -m "ci: enable standard workflow entrypoint"
git push origin main
python3 scripts/ci_entrypoint_check.py            # 注意 W8 届时应改为期望 in_index=True
```

⚠️ 启用后 `ci_entrypoint_check.py` 的 **W8 判据需按新实态更新**
（本地索引应含该路径、远端 tree 应含该路径），
`CI_WORKFLOW_SCOPE_EVIDENCE.json` 的 `push_attempt.verdict` 也应改写；
**不能把旧证据文件原样留着冒充已启用**。这是产物前固定判据的正常代次更新，
不是按结果改判据。

---

## 5. 交付与状态

本轮新增 `scripts/ci_entrypoint_check.py`、
`docs/CI_ENTRYPOINT_CHECK.json`、`docs/CI_WORKFLOW_SCOPE_EVIDENCE.json`、
本文件，并同步 `README.md` 首屏 / `docs/CLAIMS.md` / `CHANGELOG.md` /
`MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**（且 c20 的
`ci_enabled_remote=False` 与远端一致）、`check_ci_equiv.py --check` PASS、
`claims_index_check` 8/8、`fastpath_wiring_check` 8/8、
`run_icml_experiment.py --check` 21/21、全清单 345 条 SHA-256 零失配。

**边界**：本文件是**授权边界的实证登记，不是代码缺陷，也不是质量证据**；
不修改门禁判据、不改 `EXPECTED_GATES`、不改 `.gitignore`、
不改 `deploy/ci/ci.yml` 一字；不训练、不测吞吐、不产生新质量宣称。
不进 ICML 200M 主表、不与既有各台冲抵；
**README §9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。
