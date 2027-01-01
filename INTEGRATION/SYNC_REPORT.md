# 收口层同步报告（第二轮）

> 承接 [`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) §6 的待办：把滞后的
> 收口/导航层同步到当前 head，并连带重算两份清单哈希。
> 当前基底：远端 `main` = `36da7dab62`（§35 自选最优）。

## 1. 期间的重要发现：head 又移动了

第一轮整合层推送 `787b0e73ad` 之后、本轮同步之前，云端**并行推送**了
`36da7dab62`（§35，14:06）：10 个新增文件、3 个变更文件，其中
`scripts/product_key_recall_arm.py` 加了 `inject_only` 开关、
根目录 `MANIFEST.sha256` 与 `CHANGELOG.md` 同步更新。
处置：先按远端 git tree 把 §35 全部文件落地到工作区（新增 10 / 变更 3，
同步后与远端零差异），再以最新 head 为基底重做收口层；
推送只提交本轮 10 个路径，**未覆盖任何并行成果**。

## 2. 已执行的同步动作

| 文件 | 动作 | 纪律 |
|---|---|---|
| `research/sgc_validation/INDEX.md` | 追加「当前 head 指向与正面能力入口」段：head、199 文件 / 198 条 / 345 条、7 个能力入口、整合层三链接 | 不改写 `fe3e9637f0` / 127 文件的历史核对结论 |
| `BEST_RECIPE.json` | `meta.note` 重复 4 次的 v2/v2b 背书句去重为 1 份完整链；追加 `sync` 字段 | 配方 10 项与全部既有键一项未改 |
| `BEST_VARIANT.json` | C++ 同构后端组「6 导出」→「8 导出」，evidence 补 `e2012566b9`；追加 `sync` 字段 | 其余选优结论、policy_check 与既有键全保留 |
| `HEAD_SNAPSHOT.json` | 按 `run_lab35.py:E168` 口径刷新为推送前快照：head、199/198/194、5 个 pending_M、new_A=[] | 由 git tree 机械生成，可随时重算 |
| `MANIFEST.sha256.local` | 4 条 M 类哈希重算（BEST_RECIPE / BEST_VARIANT / HEAD_SNAPSHOT / INDEX），198 条逐位零失配 | 清单自身排除，由 DELIVERY_CHECK 独立背书 |
| `MANIFEST.sha256`（根） | 复算 345/345 零失配，不含验证目录与 INTEGRATION 路径故无需改动 | 不破坏 345/345 门禁 |
| `DELIVERY_CHECK.json` | **不动** | 其 remote_head/as_of_head 是历史快照，`historical_note` 明确不回填以免写循环；也避免扰动 P39 的「pending 恰好 1 个」判据 |

## 3. 新纳入最优栈的 §35

`docs/UNIFIED_SINGLE_CONFIG_AUDIT.md`：门控相加注入（命中才写回、
未命中不注入兜底项）把 §34 G5 的 **+0.1172 bpc** 掉点收窄到
**+0.00119 bpc（99.0%）**，四形式受控对照 `add` 唯一不劣
（`dual` −0.0372、`replace` −0.1422），U1~U5 全过、状态 26304 B 恒定、
`dmax=0.0`、AST 纯度零命中、无 softmax / QKV / 成对打分。

**但 U6 如实判负**：同一统一臂在 §34 超长召回台
−0.3102 CI [−0.3565,−0.2662]、7/432 胜、us/token ≈3×，
故召回精度仍由 §34 int8 任务相关配置承载，**不宣称单配置通吃**。
最优栈据此把「LM 轴」更新为「§33 主干 + §35 门控相加注入」，
两轴并列、不冲抵；`DENIED` 主判据、`NOT_ALL_GATES`、
`DIAGNOSTIC_NOT_ALL_GATES`、README §9 边界全部保留。

## 4. 核验

`python INTEGRATION/verify_integration.py`：**8/8 PASS**
（能力层证据、8 导出、根清单 345/345、local 清单 198/198、
收口层同步、历史快照未回填、覆盖事件闭环、栈字段完整）。
推送后再从远端 git tree 全量复核本轮 10 个路径的逐字节一致性。
