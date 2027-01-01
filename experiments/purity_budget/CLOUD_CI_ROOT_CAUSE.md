# 云端 CI 断裂根因：c52 把「本地有 main 分支」当成了仓库实态判据

> 本文件是**工程落地缺陷**的实证登记，不是质量证据，不进 ICML 主表、
> 不与任何判负轴或 §9 诚实边界冲抵。失败 run 原文保留不删、不挑档。

## 1. 现象（全登记）

新分支 `maint/purity-budget-contract` 用 `workflow_dispatch` 触发标准 CI：
run `52970870764`（head `7b55f4c`），core 第 7 步
`Production readiness gate (torch-free)` 启动 13:12:50、完成 13:13:21（约 31s）
退出 1 ⇒ run `failure`；`package` / `full` 因 `needs: core` skipped，
85 步里只有 8 步 success。check-run `164006250668` 只有
`Process completed with exit code 1` 一条 failure annotation，无明细。
`GET /actions/jobs/<id>/logs` 返回 403 `policy_default_denied`（沙盒网络策略
拒绝重定向到 `productionresultssa10.blob.core.windows.net`），**日志不可读**，
所以只能靠本地构造同构环境复现，不靠猜。

## 2. 定位链（每一步都有实测）

| 步 | 操作 | 结果 | 排除/确认 |
|---|---|---|---|
| L1 | 本地同分支直接跑 gate | 224/224 PASS | 排除代码本身缺陷 |
| L2 | `git clean -Xdf` 删净 ignored 运行时产物后跑 gate | 224/224 PASS | 排除"干净 checkout 缺运行时产物/自愈"类原因 |
| L3 | 构造 **git 实态无本地 main**（`git branch -m main main-tmp`） + `repo_state.py` 重新实跑 | `local_branches=['main-tmp','maint/purity-budget-contract']` | 与 GitHub Actions 非默认分支 checkout 同构 |
| L4 | 该态跑 gate | **223/224**，唯一 FAIL `results[50] 仓库实态自证`，空 `AssertionError` | 精确定位 c52 |
| L5 | 读 `scripts/production_readiness_gate.py:2253` | `assert "main" in d["git"]["local_branches"]` | 根因确认 |

`FRESH_CHECKOUT_AUDIT.md` §1 早就把「分支含 `main`、至少一个 commit、
repo_state 自愈生成、tracked_files>1000」列为 **c52 的环境性前提**，
本轮是第一次在**非默认分支的干净 runner** 上真跑，把其中一条前提撞出来了。
这也解释了为什么 `main` 上的两次 CI（run 52960801942 / 52967012702）
core 能跑到第 21 / 62 步才各自暴露别的问题——`checkout@v4` 在默认分支上
会创建本地 `main`，c52 一直通过。

## 3. 根因与性质

`actions/checkout@v4` 在 `workflow_dispatch` 到 `maint/*` 时只创建该 ref 的
本地分支；干净 runner 的 `git branch --format=%(refname:short)` 不含 `main`。
c52 把**主工作区的环境性前提**写成了仓库实态的硬判据 ⇒ 与分支名耦合。
不是算子、不是质量结论、不是本实验四臂读数的问题；`check.py` 五闸独立
复算仍 PASS，实验结论不受影响。

## 4. 修复（口径纠正，不是按结果放宽判据）

```python
# 旧（环境假设）
assert "main" in d["git"]["local_branches"]
# 新（与 git 实态逐项一致，比旧判据更严格）
assert len(d["git"]["local_branches"]) == d["git"]["branch_count"] >= 1
assert set(d["git"]["local_branches"]) == set(
    git branch --format=%(refname:short))
```

- 判据语义「实态自证必须机器产出、字段与 git 实态自洽」**不变**，
  且新增了逐项一致性硬断言；`EXPECTED_GATES=224`、`.gitignore`、
  `install_ci.sh`、`deploy/ci/ci.yml`、算子与历史证据文件全部未动。
- `MANIFEST.sha256` 只同步 `scripts/production_readiness_gate.py` 一条 sha，
  并由 c19 真源重写校验 `IDENTICAL`、全清单零失配。
- 反向验证：故意让 `REPO_STATE.json` 的分支登记与 git 实态不符 ⇒ 新判据
  当场抓出 `results[50]` FAIL（223/224），证明判别力没有丢失。

## 5. 本地复验

| 态 | gate | 五闸 check.py |
|---|---|---|
| 正常本地（含 main） | 224/224 | 5/5 PASS |
| 模拟 runner（无本地 main） | 224/224 | 5/5 PASS |
| 登记与实态不一致（负对照） | 223/224，c52 FAIL（预期） | 不适用 |

## 6. 边界

- 与 `CI_WORKFLOW_SCOPE_AUDIT` 的 404 拦截、`FRESH_CHECKOUT_AUDIT` 的
  W2 断装产物断裂、上一轮 `make state` 顺序断裂**并列登记、不互相冲抵**。
- 不训练、不测吞吐、不产生新质量宣称；§9 不撤销，
  门禁 224/224 ≠ 整体生产可用度 100%。
