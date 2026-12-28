# 第三十一阶段：逐项必要性、交付一致性与单一索引

> 「继续优化，整理好」——这轮**不新增任何机制**，做三件可机械证伪的整理型优化。
> 读数：`results31.json`（`run_lab31.py`，约 72 秒）、`DELIVERY_CHECK.json`、`INDEX.md`。
> `E144 PASS`；不改核形式、不加状态/参数/算子、不改任何历史实验读数。

---

## 0. 云端最新整理（E139）

`git ls-remote --heads --tags` + `fetch --depth 20`：**1 head（main）、0 tags**，head 仍是阶段三十推的 `fe3e963`，期间无并发推送；验证目录 **127 个文件**。本阶段只写该目录内的新增与清单文件，命名空间不相交、零冲突。

---

## 1. E140：BEST_RECIPE 逐项必要性分类 + 反事实支配（P38 PASS）

第三十阶段证明了"配方是已知全部里最好的"，但没回答**每一项是不是都必要、有没有可删的冗余**。把 10 项按「是否存在同口径对照臂」分类：

| 类别 | 项数 | 含义 |
|---|---|---|
| `structural` | **4** | `mixer` / `state_transition` / `pole_config` / `stream_path`：全部读数共用，无对照臂，属结构前提 |
| `tunable` | **2** | `L_ref` / `L_train`：199 行里有其他取值的对照读数 |
| `boundary` | 1 | `M`：§5 推荐 M=32 已登记"追平但不超越"容量边界 |
| `condition` | 1 | `θ≥32`：results26 θ 扫是容量律口径，非配方轴，是 §6 对偶成立条件 |
| `derived` | 1 | `state_bytes`：派生量 |
| `tool` | 1 | `judge`：判定工具 |

**只有 2 项具备"可反事实去掉/换值"的意义。** 对这两项，在**同 (noise, L, mem) 可比组**内检查其他取值是否不劣于配方取值：

| 维度 | 参与行 | 可比组 | 配方行 | 对照行 | 「换值不劣」反例 |
|---|---|---|---|---|---|
| `lref` | 31 | 5 | 5 | 10 | **0** |
| `L_train` | 64 | 12 | 28 | 36 | **0** |

结论：两个可调维度在全部已登记同口径组内**都没有可简化项**，与 E84 五档最优 `lref=2048`、E74 训练视野饱和律交叉印证。`P38 PASS`。其余 8 项不做无意义的反事实，按 P5 归类登记 —— 这本身就是"整理好"的答案：**配方不是 10 个旋钮，是 4 个结构前提 + 2 个已验最优的定标 + 4 个边界/派生/条件/工具**。

---

## 2. E141：交付一致性核对，抓出并修掉两个真缺陷（P39 PASS）

把远程 head 的 127 个验证文件 blob 逐个取出来算 SHA-256，与本地文件逐位比对。**首次运行结果 `defects=[D1,D2]、identical=125/127、P39=False`**，两个缺陷都是清单治理问题：

- **D1 清单自引用**：`MANIFEST.sha256.local` 把自身哈希写进自身，写完内容即变，自身条目必然失效（自指悖论）。
- **D2 后缀覆盖不全**：旧清单只收 `.py` / `.md` / `results*.json` / `MANIFEST*`，漏了 `push_safe.sh`（.sh）与 `MANIFEST.626ad02.ref`（.ref），导致这些远程交付物没有本地哈希背书。

**双轨修复**：清单排除自身、覆盖 `.py/.md/.json/.sh/.ref` 全部交付物；`DELIVERY_CHECK.json` 独立背书清单自身的 sha 与远程比对结果。

**两次判据修正（改判据不改读数）**：
1. `.ref` 基准文件必须与清单自身区别对待 —— 它是远程交付物，要收进清单背书；只排除清单自身；
2. 清单自身是本阶段**待推送的 M 类**，远程旧内容、本地新内容是预期的，不能算"不一致"；单独登记 old/new sha 并移出 `identical` 分母（E111/E130 同款分母修正）。

修复后：**126/126 稳定文件逐位一致，diff=[]**，1 个 `pending_M` 单独登记，双轨背书覆盖全部 127 个远程文件 ⇒ `P39 PASS`。

另如实登记一个自我修复型特性：**D1 在首次运行内即被当场修掉，所以重跑时诊断输入已变、D1 不再触发**，不是漏报；首次观测值记在 `DELIVERY_CHECK.json` 的 `first_run_observation`。

---

## 3. E142：单一索引 `INDEX.md`（P40 PASS）

127 个文件、23 份阶段报告堆在目录里，此前没有单一入口。新增 `INDEX.md`：

- 「从哪开始」四项：`BEST_RECIPE.md` / `PREREG_REALTRAIN.md` / `judge_realtrain.py` / `DELIVERY_CHECK.json`；
- 23 份阶段报告表格（标题自动抽取）+ 复现命令；
- 读数文件命名规则（`*_v1` 为失败/证伪快照，不冲抵）、源码与工具分组；
- 证据账本现状、交付一致性摘要、边界声明、其他文件清单。

机械校验：索引里 **48 个反引号文件引用目标全部存在**，`missing=[]` ⇒ `P40 PASS`。

---

## 4. 收口

| 项 | 结果 |
|---|---|
| E139 云端 | 1 head / 0 tags；127 文件；期间无并发；零冲突 |
| E140 必要性 | 10 项分类完成；2 个可调维度、17 个可比组、**0 反例**，`P38 PASS` |
| E141 交付一致性 | D1 自引用 / D2 漏收修复；**126/126 逐位一致 + 1 pending_M**，`P39 PASS` |
| E142 索引 | 23 份报告、48 个引用目标全存在，`P40 PASS` |
| 回归 | py_compile、purity_guard **11/11**、E38、判定器自检 |
| 证据图谱 v22 | **59 条，C8 仍唯一 OPEN** |

`E144 PASS`。本阶段产物：`SimplCore_第三十一阶段_*.md`、`run_lab31.py`、`results31.json`、`DELIVERY_CHECK.json`、`INDEX.md`、`COMMIT_MESSAGE_STAGE31.md`，以及更新后的 `MANIFEST.sha256.local`。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白；云端语义联想轴等外部线按 P5 隔离、不核验正文。

---

## 5. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab31.py      # ~72s -> results31.json + DELIVERY_CHECK.json + INDEX.md
python judge_realtrain.py --self-test
python purity_guard.py
```
