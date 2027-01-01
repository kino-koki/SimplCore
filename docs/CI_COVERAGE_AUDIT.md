# CI 覆盖补齐：新增自证接入只读复跑，并抓出两处落地缺陷

> 判据口径沿用仓库纪律：产物前固定、失败配置全登记不删、不挑档、
> 不冲抵既有台。证据：`docs/CI_EQUIV.json`（64/3/4）、
> `docs/CI_ENTRYPOINT_CHECK.json`（8/8）、
> `docs/CI_WORKFLOW_SCOPE_EVIDENCE.json`（含 `asset_update_recheck`）。

---

## 0. 结论

上一轮把标准 CI 入口的授权边界实证清楚后，仍有一个**本机可做**的工程缺口：
本会话新增的 12 个语义名脚本，**没有一个进 CI core job 的只读复跑**。
本轮把它补上，并且**接入动作当场抓出两个真实落地缺陷**（不是推断出来的）：

- `scripts/ltv_expressivity_probe.py` 落地时 `ROOT` 未定义 ⇒ `NameError`；
- 9 个落地探针的输出目录 `runs/axis_probe` 未创建 ⇒ `FileNotFoundError`。

两者都已修复并全链复跑通过。CI core 从 **59 → 64** 条 run 命令，
5 个新 step 全是纯静态/只读；真训探针明确**不进** core（30 分钟超时预算）。
授权边界在新资产、新基线下复测仍为 404 ⇒ `BLOCKED` 结论不变。

---

## 1. 缺口与改动

### 1.1 覆盖矩阵（产物前固定）

| 类别 | 脚本 | 是否进 core | 理由 |
|---|---|---|---|
| 静态自证 | `claims_index_check.py`（8 门） | **是** | 纯静态、秒级 |
| 静态自证 | `fastpath_wiring_check.py`（8 门） | **是** | 纯静态、秒级 |
| 静态自证 | `ci_entrypoint_check.py`（8 门） | **是** | 纯静态、秒级 |
| 静态核验 | `check_ci_equiv.py --check` | **是** | 显式复跑，防"CI 加了步、本地没跟上" |
| 前向诊断 | `ltv_expressivity_probe.py` | **是** | 纯前向 numpy、无训练、秒级 |
| 真训台/探路 | `bases_down_*` / `best_calib_formal` / `lr_symmetric_probe` / `lowrank_selective_probe` / `grid_anchor_probe` / `selective_readout_probe` | **否** | 单次 10–18 分钟，会撑爆 30 分钟 core 且属重跑而非核验；由 `compileall` 覆盖语法，由已交付读数文件覆盖结果 |

### 1.2 改动清单

- `deploy/ci/ci.yml`：core 在 `make deliverables` 之后、`Upload readiness matrix`
  之前新增 5 个 step；三 job 触发条件、权限、`full` 的 `workflow_dispatch`
  门槛全部未动。
- `scripts/check_ci_equiv.py`：`build()` 新增 5 条断言，要求 core 认领
  4 个新自证脚本与 `check_ci_equiv` 显式复跑（产物前固定，防未来再漏）。
- `scripts/ci_entrypoint_check.py`：W4 判据按**新代次**从 59/3/4 更新为
  **64/3/4** —— 这是资产变更后的正常判据代次更新，不是按结果改判据。
- `MANIFEST.sha256`：`deploy/ci/ci.yml` 与 `scripts/check_ci_equiv.py`
  两条 sha 同步（清单对该资产有逐文件绑定）。
- `docs/CI_EQUIV.json` 重新生成（64/3/4）。

`install_ci.sh` 幂等复跑后，本地 `.github/workflows/ci.yml` 与新资产
**sha256 逐位一致**（`4d9b5a9b…`）；按仓库设计它仍**不入库**
（`.gitignore:120`），门禁 c20 的 `ci_enabled_remote` 保持 False、与远端一致。

---

## 2. 接入动作抓出的两个真实缺陷（全登记不删）

### 2.1 `ROOT` 未定义

`ltv_expressivity_probe.py` 是纯 numpy 脚本，落地时没有
`sys.path.insert(0, "/data/workspace/axis_probe")` 这行可被替换成 ROOT 定义，
但 `OUT` 被改成了 `ROOT / "runs/axis_probe"` ⇒ 首次作为 CI step 运行时
`NameError: name 'ROOT' is not defined`。
**修复**：补 `ROOT = Path(__file__).resolve().parents[1]`；
并批量排查全部 `scripts/*.py`，无其它 `ROOT` 缺失。

### 2.2 输出目录未创建

补好 ROOT 后复跑，前向诊断本身全 PASS，但写结果时
`FileNotFoundError: runs/axis_probe/LTV_EXPRESSIVITY.json`。
落地版统一把 `OUT` 指向 `runs/axis_probe`（`runs/` 被 gitignore），
本地从未以仓库内脚本身份跑过，目录不存在。
**修复**：9 个落地探针统一加 `OUT.mkdir(parents=True, exist_ok=True)`；
`ltv_expressivity_probe.py` 复跑全链 `N1/N2/N3` 全 PASS、`DONE`。

> 这两处恰好证明接入 CI 的价值：此前"脚本已落地 + `py_compile` 通过"
> 只保证语法，不保证**以仓库内路径运行**能跑通；现在 5 个新 step
> 会在每次 push / PR 实跑这层契约。

---

## 3. 授权边界复测（新资产、新基线）

`CI_WORKFLOW_SCOPE_EVIDENCE.json` 的 `asset_update_recheck` 记录：
HEAD `9a22c083`、base tree `a1fd49c2`、新资产 sha `4d9b5a9b…` 下，
blob 201、无害路径 `docs/_tree_probe2.tmp` 201、
**`.github/workflows/ci.yml` 仍 404** ⇒ 六组对照的 `BLOCKED` 结论不变，
未产生任何 commit、未改动 `refs/heads/main`。

**口径纪律**：证据文件的 `source_asset` 快照与 `installed_local.sha256`
已按新实态更新，`core_run_steps` 59→64；上一轮强调的
"不能把旧证据原样留着冒充已启用"同样适用于资产更新，故同步刷新。

---

## 4. 交付与状态

本轮新增/改动：`deploy/ci/ci.yml`、`scripts/check_ci_equiv.py`、
`scripts/ci_entrypoint_check.py`、`scripts/ltv_expressivity_probe.py`
及 9 个落地探针的目录自创建、`docs/CI_EQUIV.json`、
`docs/CI_ENTRYPOINT_CHECK.json`、`docs/CI_WORKFLOW_SCOPE_EVIDENCE.json`、
`MANIFEST.sha256`、本文件，并同步 `README.md` / `docs/CLAIMS.md` /
`CHANGELOG.md`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv.py --check` PASS（64/3/4）、`ci_entrypoint_check` 8/8、
`claims_index_check` 8/8、`fastpath_wiring_check` 8/8、`run_icml_experiment.py --check` 21/21、
`make deliverables` PASS、`compileall` 全通过、全清单 345 条 SHA-256 零失配。

**边界**：本轮是**工程覆盖与可复现性收尾，不是质量证据**；
不训练（真训探针未跑）、不测吞吐、不产生新质量宣称；
不修改门禁判据、不改 `EXPECTED_GATES`、不改 `.gitignore`、
不改 `install_ci.sh`、不改三 job 触发设计；不进 ICML 200M 主表、
不与既有各台冲抵；**README §9 不撤销**，
门禁 100% ≠ 整体生产可用度 100%。

**剩余三项仍全在授权/设备之外**：带 `workflow` scope 的 CI 启用、
200M/10h 真机 `--execute`、需 torch/GPU 的 fastpath 预注册臂。
本机可做的事到此真正闭环。
