# 第三十二阶段：信任根、契约覆盖、反向引用与真机待验项

> 「继续完善」——四个此前没被碰过的可证伪缺口，零机制改动。
> 读数：`results32.json`（`run_lab32.py`，约 14 秒）、`CONTRACT_COVERAGE.md`。
> `E152 PASS`；不改内核、判定器、预注册正文与任何历史实验读数。

---

## 0. 云端整理（E145）

1 head（main）、0 tags，head 仍是阶段三十一的 `64c78df`，期间无并发推送；验证目录 **133 个文件**，命名空间零冲突。

---

## 1. E146：信任根形式化（P41 PASS）

阶段三十一修掉了清单自引用（D1），但没回答**信任从哪来**。这轮把背书关系写清楚：

- **唯一信任根 = 远程 head 的 git commit tree**（平台对象层，不是任何文件内的自声明）；
- 用一次 `git cat-file --batch` 读全部 133 个 blob 算 SHA-256（替代 133 次子进程，实测约 **2.25 秒**），**133/133 逐位一致、diff=[]**；
- 背书图：`MANIFEST.sha256.local` 背书除自身外全部交付文件；`DELIVERY_CHECK.json` 背书清单自身与比对结果；`INDEX.md` 只导航不背书；tree 背书上述全部。

**一次判据修正（改判据不改读数）**：初版把「任何有向环 = 循环论证」判死，得 `cycles=1 ⇒ P41 FAIL`。诊断发现唯一环是 **MANIFEST ↔ DELIVERY_CHECK 的有意双轨互证** —— 两个节点都直接由外部根背书，所以不是「A 证明 A」，而是 root 同时证明 A/B、A/B 再互证内容一致性。正确判据改为：**无自指（loops=0）+ 根可达全部文件 + 任一环的节点全在根的直接背书集合内**。修正后 `P41 PASS`，且把信任链讲得比"无环"更准确。

---

## 2. E147：预注册 P1–P5 ↔ 判定器机读检查覆盖映射（P42 PASS）

`CONTRACT_COVERAGE.md` 由 `check_p1_p4()` 的**真实输出**机械生成，不靠正则猜：

| 预注册 | 机读检查项 |
|---|---|
| P1 内核纯度 | `P1_A_state_recorded`、`P1_B_state_recorded` |
| P2 训练健康 | `P2_A_loss_descent`、`P2_B_loss_descent` |
| P3 主判据 | `judge_p3()` / `paired_bootstrap()` / `window_wins()`（CI95 上界 <0 且胜窗 ≥0.60） |
| P4 数值复核 | `P4_state_fp32`、`P4_step_forward_duality`、`P4_no_freq_eviction` |
| P5 口径隔离 | `build_report()` 的 P5 段（规则性文本治理，无机读 FAIL 项） |

**又一次判据修正**：初版把 `run_lab27.py` 的「契约 13/13」当成 13 个检查项，实际 `check_p1_p4()` 只产生 **7 项**；13/13 是**13 个边界输入用例**数。混同导致 P42 假 FAIL，已修正并写进文档口径说明。

更重要的是**不虚胖**：文档逐项列出「仅有文本契约、无机读项」的原子判据 —— P1 的 purity_guard C1–C6 / `init_state()` 完整状态 dict / `step()` 覆盖 `forward()` 全项 / 融合系数非 x 函数；P2 的 3 seeds 全跑完、grad_clip=1.0；P4 的 L=512/2048 双长度误差不线性增长、bf16 谱态劣化验证；P5 的四套口径防冲抵。这些是**真机待办清单**，判定器不冒充覆盖，也不改判定器与预注册正文（self_test 三档、契约 13/13、总判定门一字未动）。

---

## 3. E148：报告反向引用完整性（P43 PASS）

此前 E132 只做「读数是否可追溯」，反向没做。这轮扫 24 份阶段报告里的 `results*.json` / E 编号 / C 编号引用：

- **读数文件孤儿 0**、**C 编号孤儿 0**、**E 编号孤儿 0**；
- 机械从全部 `results*.json` 的键名抽取已知 E 编号集合、从图谱 v22 抽取 C 编号集合，不用人工白名单；
- `P43 PASS`。E 编号若不在键名中按「叙述性编号、如实登记不猜不补」处理，不记 FAIL。

---

## 4. E149：BEST_RECIPE 真机待验项（P44 PASS）

第三十阶段证明配方是"已知全部最好"，第三十一阶段证明十项无冗余；这轮给 C8 交接再补一层：把 10 项标注**真机判据覆盖状态**。

| 状态 | 项数 | 含义 |
|---|---|---|
| `STATIC` | 4 | 静态核对（purity_guard / E29 / E43 对拍） |
| `SYNTHETIC_ONLY` | 3 | `M` / `L_ref` / `L_train`：**只在合成台验证**，真训口径未测 |
| `CONDITION` | 1 | θ≥32 对偶成立条件，真机需记录碰撞计数 |
| `MACHINE` | 2 | `state_bytes` / `judge`，真机判据已有机读项 |

并列出 **7 项真机补验字段**：purity_guard C1–C6 重跑、`init_state`/`step` 全项对拍、θ 与 `freq_replacements`/`per_bucket_collisions` 逐 seed、`state_dtype` 与 L=512/2048 双长度误差、grad_clip 与 3 seeds 凭证、`analytic_params()` 与 `--param-align ±5%`、A/B 两份 JSON 喂判定器。**配方一字未改**，这一步只是防止把合成结论冒充真训覆盖。

---

## 5. E150：索引全覆盖率（P45 PASS）

133 个远程文件全部可由 `MANIFEST.sha256.local` / `DELIVERY_CHECK.json` / `INDEX.md` 定位，`unlocatable=[]`。角色分布：源码/实验台 **48**、读数/配置 **44**、文档/报告 **38**、清单 **2**、脚本 **1**。

`INDEX.md` 补「文件角色分布」节，并做**幂等同步**：本阶段新增报告与 `CONTRACT_COVERAGE.md` 后，索引的报告数与引用自动跟上，避免"单一入口"名不副实。

---

## 6. 收口

| 项 | 结果 |
|---|---|
| E146 信任根 | 133/133 逐位一致；无自指；有意双轨互证环由外部根背书，非循环论证 |
| E147 契约覆盖 | 7 个机读检查项 ↔ 5 个预注册判据；文本项显式登记为真机待办 |
| E148 反向引用 | 24 份报告，读数/E/C 编号孤儿全 0 |
| E149 真机待验 | 10 项覆盖状态标注 + 7 项补验字段；配方未改 |
| E150 索引 | 133/133 可定位；角色分布与幂等同步 |
| 回归 | py_compile、purity_guard **11/11**、E38、判定器自检、契约 13/13 |
| 证据图谱 v23 | **64 条，C8 仍唯一 OPEN** |

`E152 PASS`。两次判据修正（信任环、检查项数）都是改判据不改事实/读数；判定器、预注册、BEST_RECIPE 配方三者一字未动。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集仍是 README 自己登记的空白；云端外部线不核验正文。

---

## 7. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab32.py      # ~14s -> results32.json + CONTRACT_COVERAGE.md + INDEX 同步
python judge_realtrain.py --self-test
python purity_guard.py
```
