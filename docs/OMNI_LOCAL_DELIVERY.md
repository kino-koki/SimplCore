# 本地交付收口与 CI 预演（本轮）

> 全部为**本地**操作；云端仓库未推送、远端 workflow 未运行。

## 1. 本地初始提交（署名硬规则落地）

此前沙盒 clone 的 `.git` 无 HEAD、全工作树 untracked，导致
`verify_deliverables.py` 因 `git rev-parse HEAD` 失败跑不完（上一轮如实登记的限制）。本轮：

- 配置 `user.name=kino-kino`、`user.email=281671685+kino-koki@users.noreply.github.com`
  （**local + global 双保险**，逐位核对）；
- 分支切到 `main`，做一次本地初始提交：
  `acae697 feat: zero-cost folded OmniSGC with full evidence ledger`
  （**2173 个文件**入库），后续收口提交
  `a70df1e chore: local CI dry-run, delivery self-check, evidence ledger v17`；
  文档收口提交 `a681453 docs: local delivery closure, CI dry-run evidence, dynamic HEAD gate`；
  三个提交署名均为 `kino-kino`，`git status` 干净；
- 未配置带 token 的 remote、未执行任何 push。

署名规则「无论本地 git 工作还是推送云端，git 署名永远 kino-kino」至此
在可执行的配置与提交两层都落地。

## 2. 交付校验解除限制

| 命令 | 结果 |
|---|---|
| `make state` | `repo_state check PASS a70df1e 224 / 224` |
| `make deliverables` | `deliverables check PASS`：345 项清单、0 重复、0 哈希失配、**0 untracked**、281 必需产物齐全、HEAD 匹配、冲突标记 0 |

上一轮"需要有效 git HEAD"的本地限制**已解除**。

## 3. 按 ci.yml 顺序的本地预演

`scripts/omni_ci_dryrun.py` 从 `.github/workflows/ci.yml` **解析** 87 个
`run:` 步骤（不手写清单），按顺序执行并逐条登记 rc / 墙钟。

**抽样范围（如实登记）**：`--only-checks` + 10 条名称匹配的只读步骤，
其余 77 步登记为范围外、不计入判据。执行结果：

| 步骤 | 秒 |
|---|---|
| Omni SGC integration gate | 2.93 |
| Omni bitwise duality / chunk / accounting | 10.19 |
| LM learnability diagnosis | 2.76 |
| Fair arbitration prereg | 4.61 |
| Two-axis LM/longctx prereg + contracts | 4.71 |
| Keyed corpus prereg + contracts | 3.51 |
| Cold-store keyed prereg | 3.88 |
| Table-eviction prereg | 3.63 |
| Hash route scale prereg | 4.14 |
| CI static equivalence check | 2.60 |

**10/10 rc=0**，两份 ci.yml 的 87 步完全一致（`D3=PASS`）。
这回答了上一轮的核心担心：修正 `longctx_sgc_bench.py` /
`omni_sgc_bench.py` 的 `state_bytes()` 口径后，既有只读门禁**没有回退**。

### 环境限制如实登记

- 首次全量预演第 2 步 `python -m compileall -q .` 在 **120s 超时 FAIL**
  （沙盒 IO 慢，3582 文件 / 82M）；单独以 **600s 复跑成功**
  （`COMPILEALL_DONE=0`）。超时是环境限制，不是代码错误；
- `pip install` 跳过（本地依赖已具备）；`make state` / `make deliverables`
  跳过预演顺序、单独执行并通过；`--dual` 产物步骤默认排除；
- **抽样预演不冒称全量 CI 已通过**；`Install torch (CPU)`、
  `Architecture self-check`、`Full pytest suite` 等远端步骤仍需完整环境。

## 4. 仍未执行（NOT_EXECUTED，不冲抵）

- 远端 CI workflow 的实际运行结果（本地预演不是远端实跑）；
- torch 三形式 forward/chunk/step 逐位对偶实测（两安装源分别无匹配
  分发 / 磁盘不足 Errno 28）；
- 350M/1B/3B 端到端规模化真训、MMLU/FLORES 质量、GPU 内核收益；
- **云端推送**：未执行，等用户明确给出目标仓库 / 分支 / 时机。

## 边界

- 本地 commit 只影响本地 `.git`，不改变任何台架数值与结论；
- 既有 `docs/CLAIMS.md` 与 `README.md` §9 的判据、判负轴不冲抵、不撤销；
- 本轮所有登记均为本地实测 / 静态核对，不替代远端 CI 与规模化实验。
