# 云端 CI 编排断裂实证链（与本实验结论并列登记）

> 工程落地缺陷的如实登记，不是质量证据、不进任何主表、不与判负轴冲抵。
> 三个失败 run 全部保留，不删、不挑档。

## 0. 背景：本分支继承的两次修复

`exp/depth-bus-open-sgc` 从 `maint/purity-budget-contract` 拉出，继承：
- `dc3be94`：c52 不再硬断言本地存在 `main` 分支（见
  `experiments/purity_budget/CLOUD_CI_ROOT_CAUSE.md`）；
- `7183b10`：package job 补 `make state`，W4 步数代次 78/4/4。

## 1. 三次 dispatch 的实测（全部保留）

| run | head | core | package | full |
|---|---|---|---|---|
| 52979524111 | dc3be94 | 85/85 success | 第 6 步 `Verify publish manifest` FAIL | `Install torch (CPU)` FAIL |
| 52981231800 | 7183b10 | 85/85 success | 第 6 步 `Repository state self-check` FAIL | `Install torch (CPU)` FAIL |
| 52987846041 | e82810f | 85/85 success | 第 6 步 `Repository state self-check` FAIL | `Install torch (CPU)` FAIL |

**c52 修复被云端证实**：core 从 run 52970870764 的第 7 步失败变成连续三次
85/85 全绿（非默认分支干净 runner 上）。
`full` 的 `Install torch (CPU)` 是 runner 侧安装/网络问题，与本仓代码无关，
按 `NOT_EXECUTED` 口径不冒充全绿、不改写判据。

## 2. 第二次断裂根因：SBOM 改写 tracked 文件 → 清单自锁

package job 原顺序：

```
Build wheel → Generate SBOM → make state → verify_deliverables
```

`Generate SBOM` 会**改写 tracked 的 `docs/SBOM.json`**（不是 ignored 运行时
产物），而 `MANIFEST.sha256` 是逐文件 sha 清单；随后 `make state` 调
`scripts/repo_state.py`，其 `self_check` 在 `scripts/repo_state.py:285`
硬断言 `not mf["hash_mismatches"]` ⇒ **必然 AssertionError 自锁**。

本地复现（每步有实测）：
1. 干净态删 `REPO_STATE.json` / `REPO_STATE.md` / `DELIVERABLES_CHECK.json`
   ⇒ `make state` 正常 224/224 PASS（排除"缺运行时产物"）；
2. 给 `docs/SBOM.json` 加一个字段模拟 runner 上 SBOM 重新生成
   ⇒ 清单失配恰好 `['docs/SBOM.json']`；
3. 同态跑 `make state` ⇒ **exit 2**，`repo_state.py:339 → self_check → 285`
   `AssertionError`，与云端第 6 步失败同构。

这也解释了 `7183b10` 补了 `make state` 反而"移位"失败：补 step 是对的，
但**放错了位置**——它必须在改写 tracked 文件的 step 之前。

## 3. 修复（只改 step 顺序，不动判据）

```
Build wheel → make state → verify_deliverables → Generate SBOM
```

- `deploy/ci/ci.yml` + `install_ci.sh` 同步产物 `.github/workflows/ci.yml`
  sha 一致；`MANIFEST.sha256` 只同步 `deploy/ci/ci.yml` 一条 sha，
  全清单零失配。
- `check_ci_equiv.build()` 仍为 `{'core': 78, 'package': 4, 'full': 4}`，
  `check_ci_equiv.py --check` 与 `ci_entrypoint_check.py`（含 W8）全 PASS；
  `EXPECTED_GATES=224`、`.gitignore`、算子、历史证据文件未动。
- 修复性质：**编排顺序**，不是放宽判据、不是按结果挑档。

## 4. 本地复验（干净 runner 同构）

| 项 | 结果 |
|---|---|
| `make state`（删净 ignored 后） | `repo_state check PASS … 224 / 224` |
| `verify_deliverables.py --quick` | PASS，hash_mismatches 0 / duplicates 0 / untracked 0 |
| `production_readiness_gate.py` | 224/224 PASS |
| 本实验 `check.py` 七闸 | 5 PASS / 2 FAIL，**与修复前逐位相同** |

⇒ CI 编排改动**不影响实验读数与判据结论**。

## 5. 边界

- 与 `CI_WORKFLOW_SCOPE_AUDIT` 的 404 拦截、`FRESH_CHECKOUT_AUDIT` 的
  W2 断装产物断裂、c52 分支名环境假设、本文件 §2 的 SBOM 顺序断裂
  **并列登记、不互相冲抵**。
- 不训练、不测吞吐、不产生新质量宣称；§9 不撤销，
  门禁 224/224 ≠ 整体生产可用度 100%。
- `full` job 的 torch 安装失败不在本轮修复范围，如实保留。

## 6. 第四次 dispatch：core + package 全绿，full 的 index 缺陷

run `52990222869`（head `ef7da1e`）：core **85/85**、package **12/12**
全绿 ⇒ §3 的顺序修复被云端证实；full 仍在第 4 步
`Install torch (CPU) for full checks` 失败。

根因（pip 语义，非 runner 玄学）：原命令
`python -m pip install -q numpy pyyaml pytest torch --index-url https://download.pytorch.org/whl/cpu`
中 `--index-url` **整体替换默认 PyPI**，于是 numpy / pyyaml / pytest 也被迫
去 PyTorch CPU wheel index 解析；该 index 只服务 torch 系 wheel，不提供这些
通用包 ⇒ 安装必失败。修法拆成两行（通用依赖走 PyPI、torch 单独走 CPU
index），不改任何判据、步数仍 78/4/4；`install_ci.sh` 同步产物 sha 一致，
`MANIFEST.sha256` 只动 `deploy/ci/ci.yml` 一条，全清单零失配，
`check_ci_equiv --check` 与 `ci_entrypoint_check`（含 W8）全 PASS，
本地干净 runner 同构复验 224/224、七闸复算与修复前逐位相同。

云端 torch wheel 本身能否装上不由本仓代码决定；若 runner 侧安装仍受阻，
按 `NOT_EXECUTED` 口径如实保留，不冒充全绿、不改写判据。

## 7. 第五次 dispatch：full 的 pytest 套件（本地 NOT_EXECUTED）

run `52991640315`（head `3d4dc5f`）：core **85/85**、package **12/12**、
full 前 5 步含 `Install torch (CPU)` **全部 success** ⇒ §6 的 index 拆分
被云端证实，torch 已装上。full 第 6 步 `Full pytest suite`
（`python -m pytest -q -p no:cacheprovider simplcore/core/tests`）失败，
run conclusion 仍为 `failure`。

**本地不可复现，如实标 `NOT_EXECUTED`，不猜测、不按结果改判据**：
- 本沙盒无 torch；`pip install torch --index-url …/whl/cpu` 返回
  `Could not find a version that satisfies the requirement torch`（网络策略），
  故 97 个测试文件无法本地跑；
- `GET /actions/jobs/<id>/logs` 返回 403 `policy_default_denied`（拒绝重定向
  到 `productionresultssa10.blob.core.windows.net`），**云端日志不可读**，
  只能登记到 step 级，不臆测具体失败用例。

修到这里为止：三处 ci.yml 缺陷（c52 分支名假设、SBOM/manifest 顺序、
`--index-url` 全局替换）全部有本地实证 + 云端复验，core 与 package 已稳定全绿。
full pytest 套件的失败与本实验的七闸判据**无关**，不冒充全绿、不撤销 §9、
不产生任何质量宣称。
