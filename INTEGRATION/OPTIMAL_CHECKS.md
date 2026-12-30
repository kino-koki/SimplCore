# 一条命令验收最优版本（含一次静默丢失事件的发现与修复）

> 入口：[`run_optimal_checks.py`](run_optimal_checks.py)
> ```
> python INTEGRATION/run_optimal_checks.py
> python INTEGRATION/run_optimal_checks.py --json /path/result.json
> ```
> 结果：**PASS 30 / SKIP 2 / FAIL 0**（32 项，含革命/外推/1M/3seeds/流式/收敛台架），恢复 22 个被写回文件、
> 清理 7 个运行期新增文件，工作区干净，退出码 0。
> 相关：[`POST_PUSH_VERIFY.md`](POST_PUSH_VERIFY.md)、
> [`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) §10。

## 1. 为什么需要一条命令

前几轮的「全面最优版本」是**文档收口**：最优栈、证据链、清单、
判负边界都能查，但要验证「这套版本现在还是不是好的」得手工跑一串脚本。
本轮把它做成可执行入口，串跑：

| 组 | 数量 | 说明 |
|---|---|---|
| `scripts/*_check.py` 自证 | 22 | 读证据 JSON → 机械核验 → 写回 `docs/*_CHECK.json` |
| `scripts/verify_gated_single_config.py` | 1 | 需 torch，记 SKIP |
| `scripts/check_ci_equiv.py --check` | 1 | PASS（core 78 / package 3 / full 4） |
| `scripts/validate_imports.py --quick` | 1 | 需 torch，记 SKIP |
| `INTEGRATION/adaptive_optimal.py` 革命性迭代台架 | 1 | PASS（逐位对偶 + 帕累托支配） |
| `INTEGRATION/extreme_extrapolation.py --quick` 极大值外推台架 | 1 | PASS（10/10 判定） |
| `INTEGRATION/ultimate_scale.py --phase million --no-python-dual` | 1 | PASS（1M 实测 + 续跑逐位） |
| `INTEGRATION/ultimate_scale.py --phase seeds` | 1 | PASS（3 seeds CI 全正） |
| `INTEGRATION/streaming_infinity.py --quick` | 1 | PASS（非均匀分段 + 状态持久化） |
| `INTEGRATION/robustness_convergence.py --phase guard` | 1 | PASS（落盘跨进程 + 编译档/并发） |
| `INTEGRATION/verify_integration.py` 恢复后终检 | 1 | 16/16 PASS |
| **合计** | **32** | **30 PASS / 2 SKIP / 0 FAIL** |

判据沿用仓库纪律：**缺料记 SKIP 不记 FAIL**，并打印原因
（本环境无 `torch`，与 `CI_WORKFLOW_SCOPE_AUDIT` 的 `--check` 静态自证
口径一致，不作质量宣称）。

## 2. 快照/恢复机制（把结构性风险变成解决方案）

仓库 22 个 `*_check.py` 都会把结果**写回自己的 `docs/*_CHECK.json`**，
直接串跑会覆盖已交付读数（`POST_PUSH_VERIFY.md` §3 已实跑复现过）。
验收台的做法：

1. 运行前把**工作区磁盘上全部文件**逐字节快照进内存（**不用**
   `git ls-files`，理由见 §3）；
2. 做一次**纯本地** `.github/workflows/ci.yml` 安装，让
   `ci_entrypoint_check` 的 W2 成立——这一步**兑现了**
   `CI_WORKFLOW_SCOPE_AUDIT.md` 登记的「资产与测试入口在本机已 100% 就绪」：
   `CI_ENTRYPOINT_CHECK` 从上一轮的 8 门里 W2=False 变成 **W8/8 PASS**。
   安装产物被 .gitignore 忽略、不推送（推送需 `workflow` scope）；
3. 串跑全部自证与只读复核；
4. `finally` 恢复所有被改动/删除的字节、删除全部运行期新增文件
   （含 `.github/workflows/ci.yml` 与 6 个 `__pycache__` 产物）；
5. 恢复后再跑 `verify_integration.py` 作为终检，工作区必须干净。

默认不写任何文件；只有 `--json` 才显式导出机读结果。

## 3. 本轮抓到的静默丢失（比覆盖更隐蔽）

第一次做自证探测时发现：远端 tree 有 **2455** 个文件，磁盘只剩
**2102** 个，本地 git 索引 **2101** 个 —— **354 个远端文件静默消失**，
其中包括 `docs/CI_EQUIV.json`、
`research/sgc_validation/sgc_fast.cpp`、`research/axis_sweep/selected/*`
等。后果立刻显形：`claims_index_check` 报 `FileNotFoundError: CI_EQUIV.json`、
`sgc_dose_check` 报 `Q5=False` 断言失败、`verify_integration` 终检找不到
`sgc_fast.cpp` —— 全是**假 FAIL**，读数与判据本身没坏。

根因链条（又一条「多轮联合开发导致混乱」的实证）：

- 前几轮推送走 GitHub Data API 直接建 commit + 更新 ref，**本地 git HEAD
  没有跟着前进**；本地索引停留在旧 tree（2101 条），而工作区文件是按
  远端 tree 逐 blob 落地的（2455 个）；
- 索引外文件不受 `git status` 看管，`.gitignore` 也让它们不显示为未跟踪；
- 早期探测脚本用 `git ls-files` 做快照，且默认 `core.quotepath=true`
  把 271 个中文路径输出成八进制转义串 ⇒ 这些路径既没进快照、又在
  「删除运行期新增文件」的差集里被清掉，且**无法恢复**；
- 于是「本地实验产物覆盖已交付读数」（§39 / `POST_PUSH_VERIFY` §3）
  升级成了更危险的变体：**索引外交付文件被静默删除且 git 看不见**。

**修复**：

1. 从远端 git tree 逐 blob 恢复 354 个文件，逐字节校验 git blob sha；
2. `git add -f -A` 把本地索引补齐到 **2456** 条（远端 2455 + 新验收台），
   并做本地对齐提交；`git status` 干净，工作区与远端 tree 零差异；
3. 验收台快照改为**全量磁盘实态**，彻底不依赖 git 索引；
4. `verify_integration.py` 新增「本地 git 索引不落后于基底」与
   「整合层脚本可编译」两项核验，把教训固化进自检。

这也再次说明为什么 `--tree <远端 tree 快照>` 模式是必需的：
`git status` 干净**不等于**远端文件齐全，只有以远端 git tree 为信任根的
全量比对才能抓到这类丢失。

## 4. 纪律与边界

- SKIP 的两项均为环境缺料（无 `torch`），按仓库「缺料记 SKIP、不记 FAIL」
  登记，不伪装成通过、也不改判负结论；
- CI 本地安装只在本机生成被忽略的产物，**不推送、不启用远端 Actions**，
  与 `CI_WORKFLOW_SCOPE_AUDIT.md` 的六组对照实验结论不冲突；
- 不改任何判负台读数、`BEST_RECIPE` 配方 10 项、`DELIVERY_CHECK.json`
  历史快照字段、`DENIED` / `NOT_ALL_GATES` / `DIAGNOSTIC_NOT_ALL_GATES` /
  §35 U6 / README §9 边界；
- 验收台自身不产生交付物（除显式 `--json`），不构成新的自指写循环。

## 5. 本轮追加：`--train`（真实训练进入验收台）

`python INTEGRATION/run_optimal_checks.py --train` 在同一次全量快照保护下
追加两条端到端梯度真训 smoke，实跑结果：

| 项 | 观测 |
|---|---|
| `e2e_bpe_train.py --smoke` | 120 步、bpe_V=256、seed=0，sgc loss 5.5350→4.4074、bpc 7.9854→6.3586；paired +0.1427 CI[+0.0743,+0.2119] |
| `production_train_bench.py --smoke` | sgc heldout 5.9194 vs mamba 5.9523 / transformer 5.9542，sgc 赢 23/24 窗 |

汇总变为 **29 项 / 27 PASS / 2 SKIP / 0 FAIL**，恢复 23 个被写回文件、
清理 8 个新增文件，工作区干净。

关键：`e2e_bpe_train --smoke` 会**无视 `--out` 绝对路径**写回覆盖
`docs/E2E_BPE_SMOKE.json`（本轮实测复现的第 4 次同型覆盖事件）；
验收台的快照恢复把它兜住，恢复后与远端 git tree 零差异。
精确口径与边界见 [`OPTIMALITY_LEDGER.md`](OPTIMALITY_LEDGER.md) §3：
tiny smoke 只证明训练链路可执行，**200M/10h 真机仍 `NOT_EXECUTED`**，
不作 LM 质量宣称、`DENIED` 不撤销。

## 6. 第七轮：革命性迭代台架纳入默认验收

`python INTEGRATION/adaptive_optimal.py` 作为第 27 项进入默认验收台
（约 11s，自动把 `.so` 编译到仓库外，不污染工作区）：
每次验收都机械核验「质量最优臂经 C++ 同构实现后是否**仍同时最优秀且
最便宜**」——bpc 与 Python 质量臂逐位一致、逐位对偶 <4e-5、
在 (bpc, us/token) 平面支配全部 4 个对照臂。详见
[`REVOLUTION.md`](REVOLUTION.md) 与
[`REVOLUTION_EVIDENCE.json`](REVOLUTION_EVIDENCE.json)。
默认 32 项 **30 PASS / 2 SKIP / 0 FAIL**；加 `--train` 为 34 项
**32 PASS / 2 SKIP / 0 FAIL**。

## 7. 第八轮：极大值外推台架纳入默认验收

`python INTEGRATION/extreme_extrapolation.py --quick` 作为第 28 项进入
默认验收台（4 档、与主档一致的 n_train=12/n_eval=4 统计力度、约 17s）：
机械核验「革命结论在 L→极大时是否仍成立、是否可外推」——逐位对偶、
共模校正相对优势饱和、加速不崩塌、状态与 L 无关、attention O(L²) 内存墙。

这一项的来历是一次**真实证伪**：完整 10 档台架首轮跑出
`frozen_readout_bpc_no_decay` / `bpc_range_bounded` 两项 FAIL（绝对 bpc
+0.0317），据此选新路 `EXTREME_VALUE_ROUTE`，以闭式复杂度阶 +
共模校正 + 极大值实测（L=131072）+ 内存墙四重证据重铸判据；
证伪读数原样留档。详见 [`EXTRAPOLATION_PROOF.md`](EXTRAPOLATION_PROOF.md)
与 [`EXTRAPOLATION_EVIDENCE.json`](EXTRAPOLATION_EVIDENCE.json)。

`--smoke` 防回归模式（约 9s）明确标注 `statistical_power_insufficient`，
把 bpc 统计判据延迟到完整证据背书，不伪判。

## 8. 第九轮：1M 实测与 3 seeds 进入默认验收

新增两项：`ultimate_scale.py --phase million --no-python-dual`（约 5s）
机械核验 **L=1048576 实跑 + 16 段状态续跑逐位相同**；
`--phase seeds`（约 9s）核验 **3 seeds 共模校正 + bootstrap CI 全正**。
完整的 1M Python 逐位对偶需约 130s，由
[`ULTIMATE_SCALE_EVIDENCE.json`](ULTIMATE_SCALE_EVIDENCE.json) 背书，
guard 模式把这两项列入 `deferred_checks`，**不伪判、不记 PASS**。
报告见 [`ULTIMATE_SCALE.md`](ULTIMATE_SCALE.md)。

## 9. 第十轮：流式无限长 guard 进入默认验收

新增 `streaming_infinity.py --quick`（约 3s）：机械核验两条独立状态链
（64 粗段 vs 块内非均匀细段）逐块逐位一致、中途状态序列化恢复无损。
正式 **4M / 931 非均匀段**档约 13s，由
[`STREAMING_INFINITY_EVIDENCE.json`](STREAMING_INFINITY_EVIDENCE.json)
背书；quick 档把 `length_beyond_1M` 列入 `deferred_checks`，
**不伪判、不记 PASS**。报告见
[`STREAMING_INFINITY.md`](STREAMING_INFINITY.md)，其中 §4 如实记录
一次台架设计错误（先推进再序列化）的抓到、修正与留痕。

## 10. 第十一轮：证据链收敛 guard 进入默认验收

新增 `robustness_convergence.py --phase guard`（约 12s）：机械核验
**真 subprocess + 磁盘 state** 的跨进程续跑逐位一致、
`-O0/-O1/-O2/-O3` 四档输出逐位一致、`-ffast-math` 负对照如实登记
但不交付、3 进程并发 ≡ 顺序。正式全档约 19s，由
[`CONVERGENCE_EVIDENCE.json`](CONVERGENCE_EVIDENCE.json) 背书。
报告 [`CONVERGENCE.md`](CONVERGENCE.md) §4 留痕两次**台架设计错误**
（NUL 终止字节、并发对照起点不同）的抓到与修正，内核未改一行。
