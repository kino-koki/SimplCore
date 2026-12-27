# 干净 checkout 第三方复现：抓出上轮接入的真实 CI 断裂

> 判据口径沿用仓库纪律：产物前固定、失败配置全登记不删、不挑档、
> 不冲抵既有台。证据：`docs/FRESH_CHECKOUT_EVIDENCE.json`、
> `docs/FRESH_CHECKOUT_CHECK.json`（8/8）；复现：`scripts/fresh_checkout_check.py`、
> `axis_probe/make_fresh_evidence.py`（沙盒侧，不入库）。

---

## 0. 结论

前几轮所有门禁与自证都跑在**同一个被反复修改的主工作区**：
本地 git 索引、本地安装的 `.github/workflows/ci.yml`、`runs/` 生成物、
自愈重生成的 `REPO_STATE.json` 都在。首轮评价点过"外人无法一眼验证"。
本轮第一次从**远端归档快照**做干净 checkout 并复跑全套，得到两个硬发现：

- **P1 真实缺陷**：上一轮刚接入 CI core 的 `CI entrypoint check` step，
  在干净 checkout 下**必然 FAIL**（W2）。根因是安装产物不入库、
  `actions/checkout@v4` 不会生成它。已修并双环境复验。
- **P2 口径纠正**：`verify_deliverables` 长期报的 17 项
  `untracked_entries` 是**主工作区残缺 git 索引**的假象；
  干净快照下为 `[]`，交付清单与远端实态一致。

干净环境全套：**224/224 PASS**、`deliverables PASS`、
`repo_state check PASS`、四项 8/8、`check_ci_equiv` 65/3/4、
`--check` 21/21。

---

## 1. 干净视角怎么建立

`git clone` 在本沙盒报 `cannot pread pack file: Input/output error`，
改用官方 `GET /repos/kino-koki/SimplCore/tarball/<sha>` 归档
（git archive，**只含 tracked 文件**，等价干净 checkout 的文件视图）：

| 项 | 值 |
|---|---|
| 源 commit | `0f4beaa3d5782073968a209f18be3ed8f40c2c26` |
| 归档 | 21,677,298 B / 2168 条目 / 解出 2053 文件 |
| 等价索引 | `git init` + `git add .` ⇒ **1912 tracked**（141 项被 `.gitignore` 忽略） |
| 主工作区索引 | **1005 tracked**（本会话早期为跑门禁初始化，只 add 了部分文件） |
| 环境前提 | 分支含 `main`、至少一个 commit、`repo_state.py` 自愈生成 `REPO_STATE.json`、c52 要求 `tracked_files > 1000` |

这同时把 c52 的三个"环境性前提"从本地推断变成第三方复现确认：
**真实仓库 tracked 是 1912**，不是 1005，阈值成立得更宽裕。

## 2. P1：真实 CI 断裂（全登记不删）

在**未运行 `install_ci.sh`** 的干净快照上执行
`python3 scripts/ci_entrypoint_check.py`：

```
CI_ENTRYPOINT_CHECK FAIL
gates: W1=True  W2=False  W3~W8=True
detail.W2 = {'source_sha': '4d9b5a9b…', 'installed_sha': None}
```

**根因**：`.github/workflows/ci.yml` 被 `.gitignore:120` 忽略、从不入库，
`actions/checkout@v4` 只取 tracked 文件 ⇒ W2「安装产物与源资产 sha256
逐位一致」找不到安装产物。上一轮 8/8 PASS 是因为主工作区早先跑过
`install_ci.sh` 生成过它。**上轮"接入 5 个自证"里有一个在真实
GitHub Actions 会红**，本地全绿掩盖了这一点。

**修复（不改判据）**：
- `deploy/ci/ci.yml` 该 step 改为
  `bash scripts/install_ci.sh && python scripts/ci_entrypoint_check.py`
  （同一 run 内，core 步数不变；`install_ci.sh` 自带 YAML 校验、
  逐位一致断言、幂等 no-op）。
- `check_ci_equiv.build()` 新增该命令串的**文本覆盖断言**，
  防未来有人删掉前置安装让 W2 再红。
- W2 判据本身保持严格，不在自证脚本里偷偷执行安装（否则失去判别力）。

**复验**：干净快照删掉安装产物后按 CI step 原样执行 ⇒
`CI_ENTRYPOINT_CHECK PASS`（8/8）；`check_ci_equiv` 与 224 门禁同轮通过。

## 3. P2：17 项 untracked_entries 是假象

| 环境 | `verify_deliverables.py --quick` |
|---|---|
| 主工作区 | `untracked_entries` 17 项（`.dockerignore`、`Dockerfile`、`LICENSE`、`Makefile`、`deploy/ci/ci.yml`…） |
| 干净快照 | `untracked_entries: []`、`hash_mismatches: 0`、`duplicates: 0`、`required_present: 281`、`head_match: True` |

`MANIFEST.sha256` 绑定的那些文件在**远端 tree 里都是 tracked**，
只是本地索引没 add 全。⇒ 交付清单无缺陷，此前把 17 项当作"清单绑定了
非跟踪文件"的解读不成立，按诚实纪律纠正登记。

## 4. 65 步代次与并列登记

本轮把 `fresh_checkout_check.py`（8 门、**只读入库证据与资产**、
不依赖安装产物、不依赖本地索引完整性）接入 core ⇒ **64 → 65** 步；
`ci_entrypoint_check` 的 W4 按新代次从 64/3/4 更新为 **65/3/4**，
`check_ci_equiv` 新增该脚本的认领断言，`docs/CI_EQUIV.json` 重新生成。

**代次诚实性**：`FRESH_CHECKOUT_EVIDENCE.json` 的
`clean_environment_results` 是**初次干净复现**的真实读数，
对应 **64 步**代次（修复前快照 `0f4beaa`）；65 步代次在干净快照的
核验另记于 `post_fix_recheck`（`CI_ENTRYPOINT_CHECK PASS`、
`FRESH_CHECKOUT_CHECK PASS`、`check_ci_equiv` 65/3/4）。
两段并列登记、不互相冲抵、不按结果改判据。

`FRESH_CHECKOUT_CHECK` 的 8 门：F1 源/归档字段、F2 W2 断裂如实登记、
F3 ci.yml 含前置安装命令串、F4 覆盖断言存在、F5 干净环境 224/224 与
`untracked_entries=[]`、F6 1005 vs 1912 索引对比、F7 修复后 8/8 与
64/3/4、F8 边界声明齐备。**首次实现 F8 曾因文案未含"不冲抵"连续串
而 FAIL** —— 通过补齐边界文案修正，判据原样未动。

---

## 5. 交付与状态

本轮改动：`deploy/ci/ci.yml`、`scripts/check_ci_equiv.py`、
`scripts/ci_entrypoint_check.py`、新增 `scripts/fresh_checkout_check.py`、
`docs/FRESH_CHECKOUT_AUDIT.md`、`docs/FRESH_CHECKOUT_EVIDENCE.json`、
`docs/FRESH_CHECKOUT_CHECK.json`、`docs/CI_EQUIV.json`、
`docs/CI_ENTRYPOINT_CHECK.json`、`docs/CI_WORKFLOW_SCOPE_EVIDENCE.json`
快照刷新，以及 `README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` /
`MANIFEST.sha256` 同步。

回归（主工作区 + 干净快照双环境）：`production_readiness_gate.py`
**224/224 PASS**、`make deliverables` PASS、`repo_state check` PASS、
`check_ci_equiv --check`（65/3/4）、`claims_index_check` 8/8、
`fastpath_wiring_check` 8/8、`ci_entrypoint_check` 8/8、
`fresh_checkout_check` 8/8、按 CI step 原样的安装+自证链 PASS、
`run_icml_experiment.py --check` 21/21、全清单 345 条 SHA-256 零失配。

**边界**：干净 checkout 复现是**工程可复现性证据，不是质量证据**；
不训练、不测吞吐、不产生新质量宣称；不修改门禁判据、
不改 `EXPECTED_GATES`、不改 `.gitignore`、不改 `install_ci.sh`、
不改三 job 触发设计；不进 ICML 200M 主表、不与既有各台冲抵；
**README §9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。

**推送基线漂移（如实登记）**：执行推送时发现远端 HEAD 由 `0f4beaa3`
变为 `22e146dc`（作者 SGC Validation，`research(sgc): add 10-stage
kernel-preserving validation bundle`，41 个新增文件全部位于
`research/sgc_validation/`，与本轮 15 个待推送文件零重叠、无 modified/
removed）。改用新 HEAD 的 tree 作 `base_tree` 追加本轮 commit，
保留这 41 个文件，未覆盖、未 force。详见
`docs/FRESH_CHECKOUT_EVIDENCE.json` 的 `push_base_drift`。

**剩余三项仍全在授权/设备之外**：带 `workflow` scope 的 CI 启用、
200M/10h 真机 `--execute`、需 torch/GPU 的 fastpath 预注册臂。
