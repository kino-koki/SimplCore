# 第二十七阶段：判定器字段契约修复与「改判据不改读数」元审计

> 读数：`results27_before.json` / `results27_after.json`（`run_lab27.py`）、
> `results27b.json`（`run_lab27b.py`，约 9 秒）。
> **修复前 6/13 → 修复后 13/13**；6 处真缺陷，全部在判定器/报告层，
> 不涉及任何核形式、状态、参数、算子或实验读数。
> 本轮首次**修改**了交接包里的已有文件 `judge_realtrain.py`（之前各阶段都是纯新增）。

---

## 0. 为什么这轮查判定器

前二十六阶段所有判定器自检喂的都是「形状良好」的 dict。`judge_realtrain.py` 是预注册 P1–P5 的**唯一机械执行者**，真机产出格式由 README §7 给出（`runs/eq_real_unified_3seeds.json` / `eq_real_fused_3seeds.json`，`--preset small --seeds 1234 1235 1236`）。若真机 JSON 缺字段、含 NaN、逐窗不等长或有合法的 0 读数，判定器若静默改口径或把数据损坏当成结论，前面写死的全部判据都会空转。

于是按 §7 产出形状构造 **13 条 anchored 契约用例**，期望直接由预注册 P2/P3/P4 与「缺料记 SKIP 不记 FAIL」推出（不预设对错、不挑判据），另 2 条 `observed` 只登记行为。

修复前判定器不是本地猜测：`judge_realtrain_before.py` 取自远程 **`626ad02`** 的 `research/sgc_validation/judge_realtrain.py` 副本，与当前版本分别运行同一审计脚本，两份快照可独立核验。

---

## 1. E110：6/13 → 13/13

| 用例 | 修复前 | 修复后 | 分类 |
|---|---|---|---|
| `normal_pass` / `normal_stat` / `normal_fail_positive` | 3 OK | 3 OK | 基线对照，未变（原有 `self_test` 三档 + E44 分支也全保持） |
| `missing_all`（空报告） | **CRASHED** | SKIP | F2/F6 |
| `empty_diffs`（空数组） | **CRASHED** | SKIP | F2/F6 |
| `ragged_windows`（逐窗不等长） | **CRASHED** | SKIP | F3/F5 |
| `nan_in_diffs` | **FAIL_DIRECTION_POSITIVE** | SKIP | F1/F2 |
| `inf_in_diffs` | **FAIL_DIRECTION_POSITIVE** | SKIP | F1/F2 |
| `zero_rel_duality`（对偶误差 0.0） | **SKIP** | PASS | F4 |
| `zero_collisions`（零碰撞） | **PASS**（detail 串味） | PASS | F4 |
| `freq_triggered` | SKIP_CONDITION | SKIP_CONDITION | E44 分支对照，未变 |
| `loss_not_descent` / `loss_missing` | 2 OK | 2 OK | P2 对照，未变 |

`normal_stat_indistinguishable` 初版 RED 是**模拟数据没标定好**（-0.01/0.30 的 CI 是 [-0.0648,-0.0074] 未跨零），改 0.0/0.6 后 CI [-0.1097, 0.0051] 真跨零 —— 与第十阶段 E48 同款"模拟数据只验逻辑、不是结果"的诊断，改的是构造不是判据。

### 六处修复

- **F1** `paired_bootstrap` 非有限防护；
- **F2** `judge_p3` 空数组 / 非有限 → SKIP 不崩（原 `reshape(1,32)` 在 n=0 时抛 `ValueError`；NaN 经 `hi < 0` 为 False、`mean < 0` 为 False 被静默判成"方向为正判负"）；
- **F3** `extract` 的 rows 路径在逐窗不等长时**不再静默回退**到 seed 级 bpc；
- **F4** 新增显式 `is not None` 的 `pick`，替换三处 `or` 吞 0（`step_vs_forward_rel=0.0` 逐位一致、`per_bucket_collisions=0`、`freq_replacements=0` 都是合法读数）；
- **F5** `run()` 给 ragged 输入明确标注"口径不可比 → SKIP，按 P5 隔离"；
- **F6** `build_report` 全面 `.get`，SKIP 分支补齐 `ci_upper`/`wins`/`wins_total`/`win_frac`/`reason`（原硬键访问是 3 个 CRASHED 的直接原因）。

最要紧的一条不是崩溃，而是 **F1/F2**：**数据损坏被当成"方向为正、如实判负"**。若真机某 seed 产出 NaN，修复前判定器会给出一个看起来很诚实的 FAIL，而不是"数据不合格、SKIP"。这类错误语法检查、AST 纯度、E48 三档自检都查不出。

---

## 2. E111：把「改判据不改读数」变成机器可核验

以远程 `626ad02` 的 `MANIFEST.sha256.local`（95 条）为基准，逐文件比对本地 SHA-256：

- **31/31 份历史 `results*.json` 全部 `IDENTICAL`，changed = []**；
- `judge_realtrain.py` 与取自 626ad02 的副本哈希**不同**（预期：本轮改的就是判定器）；
- 5 份失败/证伪快照全部保留原始失败字段：`results11_v1` / `results13_v1` / `results15_v1` / `results17_v1`，以及 `results26.json` 里 **P28 v1 FAIL（`max_abs_dev=0.0964`）** 仍在；
- 新增本阶段的 `results27_*` 标 `NEW_THIS_STAGE`，不混入基准。

结论就是一句可复核的话：**判定器被修改，历史实验读数一份没动**。前二十六阶段多次声称「改判据不是改事实」，此前是方法论声明，现在有文件哈希层的证据。按 P5，这只是完整性核对，不与任何真训/闸门结论冲抵。

---

## 3. 收口

| 项 | 结果 |
|---|---|
| E110 契约 | **6/13 → 13/13**；6 处修复；原有 self_test 三档 + E44 分支不变 |
| E111 元审计 | **31/31 历史读数逐位不变**；5 份失败快照保留；P28 v1 FAIL 保留 |
| 回归 | py_compile 全过、purity_guard **11/11**、E38、判定器自检 |
| 证据图谱 v17 | **43 条，C8 仍唯一 OPEN** |

`E113 PASS`。这轮没碰 SGC 数学内核，也没碰任何合成实验读数；补的是**交接包最后一公里的判定可靠性**，以及项目自身治理声明的可核验性。前二十六阶段的八轴核验、三因子组合、1M 档 3 seeds CI、组合配方流式对偶、freq 张力定量解决全部不改写。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白。判定器修复也不改变「真机上仍需跑 A/B 填判定表」这一事实。

---

## 4. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab27.py --module judge_realtrain_before --out results27_before.json  # 6/13
python run_lab27.py --module judge_realtrain        --out results27_after.json   # 13/13
python run_lab27b.py    # before/after + 哈希元审计 + 图谱 v17
python judge_realtrain.py --self-test
python purity_guard.py
```

新增：`run_lab27.py` / `results27_before.json` / `results27_after.json`、
`run_lab27b.py` / `results27b.json`、`judge_realtrain_before.py`（远程副本）、
`MANIFEST.626ad02.ref`（远程基准清单）、本报告；**修改**：`judge_realtrain.py`。
