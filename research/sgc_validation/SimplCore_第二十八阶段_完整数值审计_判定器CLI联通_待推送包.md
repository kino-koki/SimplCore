# 第二十八阶段：完整页面数值审计 v2、判定器 CLI 端到端、待推送包

> 用户本轮明确「**等会儿我给你 token，你来进行推送**」⇒ 本阶段 **不执行任何远程写操作**。
> 只落盘、生成待推送清单与 commit message 草案，状态 `PUSH_PENDING_TOKEN`。
> 读数：`results28.json`（`run_lab28.py`，约 13 秒）。`E118 PASS`。
> 仍未执行 torch；合成任务 + 冻结混合器 + 闭式 ridge 读出头机制对照。

---

## 0. 这轮找的是两个没被碰过的缺口

1. 完整页面里那些**精确 CI、逐窗胜数、us-per-token 序列、自检项数、召回台数字**，v1–v3 摘录都没机械对过账；
2. `judge_realtrain.py` 的 **CLI 主流程**（`--a/--b/--out/--json`）从未端到端跑过 —— 前二十七阶段只测了 `run()` 和 `self_test()`。

结果：E114 33 条数值全自洽；E115 抓出**一个真 bug**并修掉，6/6 档通过。

---

## 1. E114：完整页面数值审计 v2（33 条全 verified）

**新对账项（此前完全没碰过）**

- **召回台 N2**：EM 0.620 vs 0.593 ⇒ 0.027（原文 +0.0272，末位舍入，E47 已登记）；CI95 **[+0.0081, +0.0486]** 含点值且**下界 > 0**（显著为正）；对 sgc 与 mamba 各 24/24 赢。注意这与 §7「独立 paper 语料档统计不可分」是不同口径，不得冲抵。
- **两条完整 CI 含点值**：−0.1061 ∈ [−0.1070, −0.1052]、−0.0336 ∈ [−0.0343, −0.0329]；`+0.0314 → −0.0336` 翻转幅度 **0.0650**，与 `0/648 → 648/648 赢` 同源。
- **us/token 序列定量钉死渐近解释**（此前只对了点值）：

| 量 | 长度变化 | 比值 |
|---|---|---|
| SGC 108.7@128 → 109.9@2048 | 16× | **1.011×**（恒定） |
| attention 2.4@128 → 21.4@2048 | 16× | **8.917×** |
| attention 21.4@2048 → 85.3@8192 | 4× | **3.986×** |

  4× 长度 ⇒ 每 token ~4× ⇒ 总 O(L²)，与 16× ⇒ 8.9× 自洽；SGC 恒定。这把 README「常数上涨来自小数组开销而非复杂度」从叙述变成可核算的标度事实。

- **自检项数**：`validate_imports` 8 项；`verify_pipeline` 14 = 5 算子 + 5 教师 + 4 语料；`--quick` 5 通过 + 2 跳过 —— 与 E36/E37 覆盖映射一致。
- **§7 命令字段契约**：7 个 `--sc-override`、`equal_budget` 无 `--config`、`claim_eligible_real_corpus=false`、`--seeds 1234 1235 1236`。

其余为交叉复核：65.7×/131×（8192 = 2×65.7×）、72/72、+0.056→−0.090 跌落 0.146、−0.389 < −0.35、3.36×、0.0189/0.9655 等，全部自洽；末位舍入仍按 E47 口径登记。

`FIRST_FULL_GATE_TABLE` 表体在**完整页面**里仍 `<truncated>` ⇒ 仍 SKIP 不猜、不记 FAIL。历史 E47/E73/E91/E100 结论一条没改写。

---

## 2. E115：判定器 CLI 主流程端到端，抓出 F7 真 bug

按 §7 字段名生成模拟 A/B JSON，用 `subprocess` 实跑 `python judge_realtrain.py --a ... --b ... --out ... --json ...`，核对退出码、`JUDGEMENT.md` 判定、`JUDGEMENT.json` 判定、P5 段与检查表：

| 档 | 修复前 | 修复后 |
|---|---|---|
| PASS / STAT / FAIL / MISSING / NAN | rc=0，报告与 JSON 判定一致 | 5/5 OK |
| **RAGGED**（某 seed 窗口 100 vs 128） | **rc=1，`ValueError: operands could not be broadcast together with shapes (100,) (128,)`** | rc=0，SKIP |

**F7 诊断**：ragged 有两条路径。E27 的 F3 只修了 `extract` 的 `rows` 分支（返回 `wb=None`）；`paired_per_window_bits` 分支会连 `wa/wb` 一起返回，而 `run()` 只检查 `len(wa)==len(wb)`（**组数**），没检查**每组内部长度**，于是广播崩溃。契约审计的 ragged 用例走的是 rows 路径，恰好绕开了这条 —— **CLI 端到端首次把它照出来**。

修复：`run()` 对 `zip(wa, wb)` 每组做等长检查，标记 `ragged` 后给 SKIP 并按 P5 隔离。回归：契约审计仍 **13/13**、`self_test` 三档 + E44 `SKIP_CONDITION` 分支不变、purity 11/11、E38 全绿。

模拟 JSON 只验联通与判定，**不是真训结果**；临时产物在 `.cli_e2e/`，不进交付包。

---

## 3. 一处元审计判据修正（改判据不改读数）

E115 重跑后重跑 `run_lab27b.py`，E111 报 `31/32`、`changed=[]` 却 `integrity=False`。诊断：基准是远程 `626ad02` 的清单，而本阶段新增的 `results28.json` 被算进「应与基准逐位一致」的分母，得到 `MISSING_IN_REF` 假 FAIL。

修正：分母只含基准内文件（`IDENTICAL`/`CHANGED`），基准后新增归 `NEW_AFTER_REF` 不进分母；**实质判据仍是 `changed=[]`**。重审 **31/31 IDENTICAL**，5 份失败/证伪快照保留，`results26.json` 的 P28 v1 FAIL（0.0964）仍在。这是判据分母修正，与第十/二十六阶段同款，改判据不改读数。

---

## 4. E116：待推送包（**本阶段未推送**）

状态 `PUSH_PENDING_TOKEN`，`remote_write_performed=false`。

- `COMMIT_MESSAGE_STAGE28.md`：commit message 草案，含 E114/E115/F7/E111 修正/E116 与图谱 v18；
- `PUSH_COMMAND_DRAFT.md`：推送命令草案与要求（基于最新远程 head、先 fetch 确认 `research/sgc_validation` 仍在、纯增量 `A`/`M`、无删除无 `--force`）；
- 两份草案**经检查不含任何凭据字面量**（`no_credential_literals=true`）；另核验整个 11 文件包**不含完整 token 串**（`ghp_` 前缀仅出现在检测代码与「不含凭据字面量」的说明文字里，非凭据本身）；
- 待推送 11 个文件：7 个新增（报告、`README_FULL_PAGE_V4.md`、`run_lab28.py`、`results28.json`、两份草案）+ 4 个修改（`judge_realtrain.py` F7、`run_lab27b.py` 判据修正、重跑的 `results27_after.json` / `results27b.json`）+ `MANIFEST.sha256.local`。

等 token 到位后直接按草案做 fast-forward 纯增量提交即可。

---

## 5. 收口

| 项 | 结果 |
|---|---|
| E114 数值审计 v2 | **33/33 verified**；召回台新数字、CI、us/token 标度、自检项数 |
| E115 CLI 端到端 | **6/6**，抓出并修复 F7 ragged 广播崩溃 |
| E111 元审计（修正后） | **31/31** 历史读数逐位不变，`changed=[]` |
| E116 | `PUSH_PENDING_TOKEN`，**未执行远程写**，草案无凭据字面量 |
| 回归 | py_compile、purity_guard 11/11、E38、判定器自检、契约 13/13 |
| 证据图谱 v18 | **46 条，C8 仍唯一 OPEN** |

`E118 PASS`。本轮没碰 SGC 数学内核，也没改任何合成实验读数的实质内容；补的是**文档数值的自洽性**与**判定器最后一公里的 CLI 可靠性**。前二十七阶段的八轴核验、三因子组合、1M 档 3 seeds CI、组合配方流式对偶、freq 张力定量解决、判定器契约 13/13 全部不改写。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白；真机上仍需跑 A/B 填判定表。

---

## 6. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab28.py                 # ~13s -> results28.json（E114/E115/E116/E117）
python run_lab27.py --module judge_realtrain --out results27_after.json   # 13/13
python run_lab27b.py                # 元审计 31/31
python judge_realtrain.py --self-test
python purity_guard.py
```
