# 第二十九阶段：云端分支整理、零冲突核验、四轮完善与最佳配方单一收口

> 读数：`results29.json`（`run_lab29.py`，约 17 秒）、`results29b.json`（`run_lab29b.py`）。
> 四轮完善 **P31–P34 全 PASS**；最终零冲突复核后统一推送一次。
> 身份 `kino-koki <1736306360@qq.com>`（author 与 committer 一致）。

---

## 0. 云端全部分支整理

`git ls-remote --heads --tags` + `fetch --depth 20` 的提交链对象层核对：

| 项 | 值 |
|---|---|
| heads | **1**（`refs/heads/main`），HEAD=main |
| tags | **0** |
| 最近 20 次提交 | 我方 10 次（diff 全在 `research/sgc_validation/`）+ 云端并行 9 次（含 §28/§29、轴 X/Y/Z、fix(autograd) 等） |
| 验证目录 | **111 个文件**，含 **21 份中文阶段报告** |
| 混合提交（同时动验证目录与主干） | **0** |
| 命名空间交集 | **[]** |
| 清单隔离 | 云端 `MANIFEST.sha256` / 本台 `MANIFEST.sha256.local` 独立命名 |

**一次判据修正（改判据不改事实）**：初版用 `research(sgc):` 前缀区分归属，把云端自己的两个中文提交（`0966203` §28 收口、`e0ea0e5` §29 重放审计）误判成"我方提交"，得到 **75 条假 violations** 和 2 个假 overlap（`CHANGELOG.md`、`MANIFEST.sha256`）。改成**按 diff 落点分类**后：不存在混合提交、两侧命名空间不相交 —— 这才是"零冲突"的实质命题，不依赖归属猜测。误分类的两个 sha 已登记在 `prefix_misclassification`。

云端最新 `e0ea0e5`（§29 REPLAY_CONSISTENT / 双线一致性审计）按 P5 登记为**外部证据层**，本台不核验正文、不与之冲抵。

---

## 1. 四轮完善

### E120 证据账本（P32 PASS）
46 条 claim：id 唯一、**C8 唯一 OPEN**、`EXTERNAL_EVIDENCE` 项不核验内容。早期图谱条目有 6 条无 `status` 字段（v1–v6 沿用结构），只在检查器登记，**不改历史读数**。

### E121 判定器总判定 hard-FAIL 门（P33 PASS）
`build_report` 的第 2 分支「P3 通过但有条件 FAIL」此前从未端到端测过。注入 `final_train_loss=6.0 > first_log_loss=5.4` 制造 P2 FAIL：P3 仍判 PASS，但报告**不得出现「可改口说『行』」**，必须出现「P3 通过但有条件 FAIL → 整体不改口」。端到端成立。

### E122 最佳配方单一收口（P34 PASS）
`BEST_RECIPE.json` / `BEST_RECIPE.md` 把前 28 阶段已验证、**无副作用**的 10 项收敛到一处，逐项标来源阶段与证据 id：

`mixer=sgc`（唯一主名）· LTI IIR `s ← p·s + x` 一行未动 · `M=64` · `layered_i2 + analytic_l2` · `L_ref=4·CHAPTER` · `L_train=2·CHAPTER` · `θ≥32` · 状态恒定（16,384 B / 含 freq 25,216 B）· 完整流式路径 · F1–F7 硬化判定器。

硬约束逐项验证：**无新算子 / 新状态 / 新参数**，不扩散 mixer 后缀名 —— 正对 `NAMING_POLICY.md` 第 3/4 节「每次只推已有的最好的那个版本，过程产物只留本地」。三个独立因子（视野管下界、核尺度管幅度、噪声管放大）互不移动最优点，已在 16 格组合 + 噪声轴 + 1M 档实证。

### E119 分支/零冲突（P31 PASS）
见第 0 节。

---

## 2. E125 最终零冲突复核

推送前重新 `ls-remote` 取最新 head，逐文件核对：**A 类不在远程 tree、M 类在远程 tree、删除 0**，diff 只允许 `A`/`M`，基于最新 head 做 fast-forward 纯增量，无 `--force`。若期间出现并发推送，基于新 head 重建提交即可，不构成冲突（本项目历次都是这么处理的）。

---

## 3. 收口

| 项 | 结果 |
|---|---|
| 云端分支 | 1 head / 0 tags；混合提交 0；命名空间交集 [] |
| 四轮完善 | P31 / P32 / P33 / P34 **全 PASS** |
| 最佳配方 | 10 项，单一收口，无新增算子/状态/参数 |
| 回归 | py_compile、purity_guard 11/11、E38、判定器自检 |
| 证据图谱 v19 | **50 条，C8 仍唯一 OPEN** |

`E128 READY`。本阶段**只推这一份收敛后的增量**，不扩散版本、不新建后缀名、不删既有键。前二十八阶段的八轴核验、三因子组合、1M 档 3 seeds CI、组合配方流式对偶、freq 张力定量解决、判定器契约 13/13、CLI 六档、完整数值审计 v2 全部不改写。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白；真机上仍需跑 A/B 填判定表。

---

## 4. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab29.py      # ~17s -> results29.json（E119–E122）
python run_lab29b.py     # 图谱 v19 / 最终零冲突复核 / 待推包
python judge_realtrain.py --self-test
python purity_guard.py
```
