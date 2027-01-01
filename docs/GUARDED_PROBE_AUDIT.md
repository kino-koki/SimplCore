# 最坏单探针双路径守卫 + 条目级选择性提交：本地实验性开发审计

> 状态：**已对齐云端更新并推送**。
> 版权统一为 `kino-koki` 后推送分支 `experiment/guarded-sleep-guard`
> （`0fccec6`）；第八轮继续本地实验性开发；随后按用户指令对齐云端
> `exp/depth-bus-open-sgc` 的更新、保留本地独有，推送 `edc746e`。
>
> 复跑：`python3 scripts/validate_guarded_probe.py` → `168/168 PASS`；
> `python3 scripts/validate_guard_wiring.py` → `49/49 PASS`；
> `python3 -m unittest discover -s simplcore/core/tests -p test_guarded_probe.py` → `26 tests OK`。
> 证据：`docs/GUARDED_PROBE_VALIDATION.json` / `docs/GUARD_WIRING_VALIDATION.json`。
>
> `kino-koki` 署名；`core/arch/` 下算子一行未动；全仓版权归属 `kino-koki`，
> 公司名及其变体零残留。

## 1 一句话结论

把 Adhara2 的 `guarded_sleep` **判据侧**（最坏单探针 × 双路径上界 + 全状态回滚）
合到 SIM 的 Dreaming VERIFY 段后，原有 `regression_gate` 看不见的「均值改善但单点崩塌」
被 3/3 抓出。整轮原子回滚会把同轮良性条目一起丢掉，零漂移要拿平均拟合收益换；
把巩固产物拆成**可独立验收的条目**、只拒有毒条目之后，这笔代价被磨掉。

随后八轮迭代共找出并补上 **29 处缺口**，每处都先造可证伪反例再修实现，
最后把反例转成常驻判据。**168/168 PASS**，**真实 `step()` 运行时接线 49/49**，
**26 项纯标准库测试已纳入仓库 CI testpaths**。

在 1000 轮 / 50 睡眠 / 5 域的三臂同随机流合成协议下，**selective 臂同时做到**
累计最坏漂移 **0.0 nat**、旧域遗忘 **0/24**、良性条目提交率 **100%**、
最终平均 probe loss **7.0**（旧门单独 7.7736、整轮守卫 7.9）、
模块级开销 **≈72 µs/睡眠**、**0 新参数**、全链路常驻状态上限 **7376 B**、
与 L/R 无关；**但端到端接线另有 ≈460–540 µs/轮**，见 §4/§7 的双层口径。

这是**判据、证据链、记忆写入准入与回滚原子性的上一层楼**，不是主干算子的
上一层楼：不宣称 LM 质量、真机吞吐、GPU 收益或 SOTA。机制层能力（抓出盲区、
零累计漂移、逐条拒毒、原子回滚）证据确凿；**语言建模能力未被本仓任何一轮证明**。

## 2 改了什么

| 文件 | 性质 | 说明 |
|---|---|---|
| `simplcore/core/memory/guarded_probe.py` | 新增 | 纯标准库：探针分数+指纹 / `guarded_probe_gate` / 累计·自适应预算（父子池） / 全状态快照 / 因果审计 / 写入准入 + `TrustLedger`·`IsolatedTrustLedger` / `selective_commit`(排序+常数上限+k-way rescue) / `ProbeRegistry`·`RotationPolicy`(环形审计日志)·`audit_probe_view`·标定曲线 / `CorrectionLedger`(有界待确证队列) / `parse_probe_eval`·`parse_entry_delta` / `capture_object_state`·`restore_object_state` / `guard_state_bytes_full` |
| `scripts/validate_guarded_probe.py` | 新增 | 168 项可证伪判据（18 组） |
| `scripts/validate_guard_wiring.py` | 新增 | 49 项**运行时接线**判据（torch facade + 合成包加载真实源码） |
| `simplcore/core/tests/test_guarded_probe.py` | 新增 | **26 项纯标准库 unittest**，落在 `pytest.ini` 的 testpaths 内 |
| `docs/*.json` | 新增 | 两份机器可读证据（固定 seed） |
| `docs/GUARDED_PROBE_AUDIT.md` | 新增 | 本文件 |
| `simplcore/core/memory/dream/loop.py` | 最小接入 | opt-in 字段；CONSOLIDATE 前采基线 + **系统层账本快照**；VERIFY 合取判定 + 预算 + active 切分 + 不可预测审计 + 自动轮换 + held-out 审计 + **atomic_restore 原子回滚**；COMMIT 前只读回放确证；`_write_memory` 接写入准入（可用户隔离）、修正覆盖、**条目级选择性提交** |

所有开关 (`worst_probe_guard` / `admission_gate` / `correction_reconcile` /
`selective_memory_commit` / `rotation_policy` / `unpredictable_audit` /
`trust_isolation` / `probe_registry`) **默认 False / None**：关闭时循环路径与
历史逐位一致。守卫与 `regression_gate` **合取**，任一拒绝即回滚权重、记忆库
**与系统层账本**，不新增阶段、不改 `ReflectionReport` 结构（只写 notes）。

`loop.py` 相对云端 main **+372 行 / −15 行**：**首次出现删除行**，原因是本轮把
9 处重复的 `restore(snap)` + `memory_restore(mem_snap)` 两行调用收敛为
`atomic_restore(snap, mem_snap, rep)` 单行调用。这是为修复原子性做的**结构性重构**，
不是放宽约束；此前七轮保持的「纯增量 / −0」口径在此如实终止。

## 3 判据（与 Adhara2 对齐）

```
Δmax = max_{p ∈ P64, m ∈ {slow, live}} ( L_after(p,m) − L_before(p,m) )
接受 ⟺ Δmax ≤ 0.05 nat  且  平均 loss 改善 > 1e-6  且  Σmax(0,Δmax) ≤ 累计预算
```

**整轮门**：一次睡眠打包判定，超限则整轮回滚。
**条目门**：同一判据，按 `(worst_delta, name)` 确定性排序后逐条验收，
只拒超限条目；对被 ε 拒者再做**有界 k-way 互补检测**（k≤4、组合数封顶）。
`selective_memory_commit` 开启时，它作为 `_write_memory` 的**逐条写入准入**，
delta 由外部只读 verifier 实测（G2），只借 accepted 名单，不改权重、不改探针状态。

配套：全 CPU 快照覆盖 tensors/buffers/`requires_grad`/冻结标志/计数器；
**loop 级 `system_snapshot` / `system_restore` 把 9 类系统层账本纳入同一个
原子回滚域**，`restore` 权重先行、成功后才提交系统层回滚，`atomic_restore`
统一处理三者顺序、失败告警与报告语义；探针集身份指纹；active 判定集与
held-out 审计集分离并自动轮换；`audit_probe_view` 每轮确定性抽 1 条 held-out
临时并入判定（+2 项/轮常数）；因果前缀均值 / 独立门纯度断言；生成与写入解耦的
确定性准入 + 按用户隔离的信任状态机；只读修正覆盖检测（回放**被覆盖值**）；
所有 delta 必须外部确证（L2 治理 G1/G2）。

## 4 证据（168/168 + 49/49 + 26 tests，连跑两次一致）

| 组 | 结果 |
|---|---|
| 判据盲区 | drift 1.55 / 6.00 / 12.73 nat：旧门 CI 下界 **+0.642 / +0.434 / +0.118**（接受），守卫 3/3 抓到 |
| 不误杀/回滚 | 20 seeds 双门同接受 20/20；ε 分界 0.0499/0.0501 精确；**50/50** 全状态回滚逐位一致 |
| 长程三臂 | 累计最坏漂移 **5.2576 → 0.0 → 0.0 nat**；最终平均 loss **7.7736 / 7.9 / 7.0** |
| 免费判据 | selective 不劣于旧门、优于整轮守卫；良性提交率 **1.0000**；逐条拒下 9 条毒化；50/50 轮有提交 |
| 累计预算 | 旧口径 50 步全过但累计 **2.4500 nat**；硬预算 **0.4900 nat**、40 次预算拒绝；耗尽后零漂移仍放行 |
| held-out 轮换 | 200 轮 active 双门全过但 margin **−0.3750**；轮换后隐藏退化 **Δmax=0.0600 > ε** 被抓出 |
| 预算标定 | 三档漂移 **0.49 / 0.049 / 0.0 nat**；如实暴露过紧冻结（10/1/0 轮）；自适应 **0.3430** vs 常数 0.4900 |
| 修正覆盖 | 13 次覆盖事件、只读回放确证、不改账本；**0.058 nat** 代价被 ε 门挡下 |
| 互补 rescue | 成对救回 `x+y`（2.0000→1.9800）；三元 k≤3 救回（→1.9716）；四元 k≤4 救回 `q0+…+q3`（**2.0000→1.9625**、Δmax 0.041）、24 种排列确定 |
| 轮换阈值标定 | 4 档曲线 rotations **[0,0,1,1]**、alarms **[0,0,3,3]**；600 轮持续游走源 **100 代轮换仍 0 拦截**（缺口）；不可预测审计后 **blocked=True**、130 项/轮 |
| 隔离与可归因 | 单标量账本确有跨用户污染（0.715）；隔离后 alice=1.0 / bob=0.700、用户数封顶 64；父子账本 pool=child=**0.4800 ≤ 0.5** |
| **有界事件日志** | 旧 list 日志 1000 轮 = 1000 条（缺口成立）；环形日志封顶 **8** 条、`event_count=500` 不丢计数；待确证队列封顶 **64**、336 次显式拒绝、`events+rejected=400`；`reconcile` 消费队列后 pending=0 |
| **常数状态** | 探针基线 **1032 B** + 账本分项 **6344 B** = **7376 B < 8 KB**，与 L/R 无关（详见 §7 核算口径修订） |
| **回滚原子性** | 修复前被拒轮消耗 **0.06 nat** 预算且留下 3 类账本污染；修复后账本全清零；权重恢复失败 → **明确告警 + 保留快照/账本供重试**；记忆库恢复失败 → 单侧告警且权重/账本侧仍完成；9 处收敛到 `atomic_restore` |
| **引用同一性** | 真实回滚轮 `probe_registry`/`rotation_policy` 仍是同一对象，轮换计数随被拒轮一并回滚；字段级 `capture/restore` 不替换对象 |
| **CI 套件** | 26 项 unittest（6 个 TestCase 类）独立全绿，无 torch / 无 pytest 安装；文件落在 `pytest.ini` 的 testpaths 内 |
| 成本（模块级） | 新增参数 **0**；整轮门 **≈12 µs** vs 旧 bootstrap **≈490–930 µs**；条目门 **≈72 µs/睡眠**（绝对上界 100 µs）。计时读数随机器波动，精确值以证据 JSON 为准 |
| **成本（端到端）** | 真实 `step()` 300 轮三臂：历史 **≈135–149 µs/轮**、全守卫 **≈612–677 µs/轮**、第八轮前旧形状 **≈576–620 µs/轮**；**新增 ≈460–540 µs/轮**（历史路径的 3–5 倍）。最终版 / 旧形状 **1.06–1.09**，分段读数重叠、无显著当期加速。证据 `docs/GUARD_E2E_COST.json`，复跑 `scripts/bench_guard_e2e.py` |
| 复跑一致性 | 14 个结构化字段与 162 项非计时判据逐项一致，仅 4 条计时读数波动；两次 168/168，接线脚本两次 49/49（items 逐项一致） |
| 本地版本 | 本地 commit 链，作者 `kino-koki <281671685+kino-koki@users.noreply.github.com>`；**本轮无 remote、未推送** |

## 5 八轮迭代的 29 个缺口

| 轮 | 缺口 | 反例 → 修复 |
|---|---|---|
| 二 | 累计慢漂移 / 探针集可替换 / 顺序敏感·无常数预算 / 信任恢复死值 / 接口未接线 | 2.45 nat 隐性漂移、换 id 通过、排列改结果等 → 预算、指纹、排序+封顶、信任账本、opt-in 接线 |
| 三 | 长期探针过拟合 / 预算常数化 / 修正覆盖 | margin −0.3750、13 次静默失效 → `ProbeRegistry`、标定+自适应、`CorrectionLedger` |
| 四 | 贪心互补误杀 /「何时轮换」空位 / 仅静态接线证据 / held-out 混进 Δmax | 真实 `step()` 查出 192 项 → 成对 rescue、`RotationPolicy`、运行时验收、`active_view` 切分 |
| 五 | 三元及以上未覆盖 / 接口仍是模块级 / 阈值仅注释标定 / delta 可能被自评分填充 / 轮换追不上下游走 | k≤3 救回、25 项接线判据、4 档曲线、外部确证硬校验、`audit_probe_view` |
| 六 | 信任跨用户污染 / 轮换·审计·回放停留模块级 / 账本无法归因 / `reconcile` 语义反了 / 状态未精确核算 / k-way 只到 3 / 计时判据机器相关 | 单标量拖累全部、真实 step 无策略调用、回放确证 0 条等 → 隔离账本、三项接线、父子账本、回放 `old_value`、`guard_state_bytes_full`、k≤4、两次真优化（81.82→70 µs） |
| 七 | **守卫拒绝只回滚权重/记忆，系统层账本不在回滚域** | 真实 step 时序：被拒轮消耗 **0.06 nat**、留下 3 类账本污染 → `system_snapshot`/`system_restore` 原子域 |
| 七 | **守卫从未进入 CI testpaths** | `pytest.ini` 不含 scripts/ → 新增 23 项纯标准库 unittest 到 `simplcore/core/tests/` |
| 八 | **事件日志随轮数无界增长，违背常数状态/便宜承诺** | 1000 轮旧 list 日志 = 1000 条；`system_snapshot` 每轮 deepcopy 它 → 状态 O(R)、累计 O(R²) → 环形审计日志（8）+ 有界待确证队列（64，超限显式拒 + `reconcile` 消费） |
| 八 | **`system_restore` 用 deepcopy 替换 cfg 对象导致引用分叉** | 回滚后 `cfg.probe_registry is reg` 变 False，与 `inplace=True` 同步承诺冲突 → 字段级 `capture_object_state`/`restore_object_state` 原地写回 |
| 八 | **权重恢复失败时静默部分回滚且无告警** | 旧 `restore` 先系统层后权重、异常被吞 → 账本已回滚、权重没回滚；`memory_restore` 还无条件执行 → 权重先行原子语义 + `atomic_restore` 收敛 9 处 + 双路径告警 note |

第 25 项（七轮）仍是**最严重**的一处：直接违反 Adhara2「原子恢复、误差精确 0.0」
和本模块「拒绝不消耗预算」的承诺，且只有真实 `step()` 时序看得见。第八轮三项
都是围着同一处原子域继续收紧：状态有界、身份不分叉、失败不静默。

## 6 与论文摘要的对齐口径（只做参照，不代入证据链）

| 论文数字 | 本轮用法 |
|---|---|
| `+1.169 held-out domain margin` | 只借「判定集/审计集分离」纪律；本协议 margin 是合成读数 |
| `0.0055 ± 0.0034 nats / 50 sleeps` | 只做累计漂移量级参照，未宣称达到 |
| `44.4% → 61.1% at 0.058 nat unless guarded` | 只借形状：覆盖检测 + 只读回放（被覆盖值）+ 0.058 nat 被 ε 门挡下 |
| `50.00% recall / read gate 0.085 / 194×` | **不移植**：SIM 无 Titans 快权重，该诊断与本报告正交 |
| `6.177 → 5.647` vs `1.55–12.73 nats` | 盲区构造的量级锚（`gain=-0.75` → 改善 0.5394 nat） |
| `<BOS>-isolated ... per user` | 只借「按用户隔离」纪律，落点为系统层信任账本，非 Titans 快权重 |
| `128 automated tests` | 只借「机制车必须自带成套自证」的纪律；本仓是 168 判据 + 49 接线 + 26 CI 测试，数字不可比 |

## 7 诚实边界与风险（不可冲抵）

* **条目级可分解性只对记忆/证据条目成立**。CMT 记忆库、L2 经验账本、证据条目
  本来就按条写读；**单次 torch `optimizer.step` 改共享权重，无法按探针切开**。
  VERIFY 段仍是整轮模型级流程，`selective_commit` 在此只用于**写入准入名单**。
* **运行时验收用 numpy torch facade**：注入最小替身，合成包 `ybguard.*` 按文件级
  加载**真实源码**；被测控制流是真的，但 facade 不是 PyTorch，**不产生任何 torch
  数值结论**、不证明 GPU/真机行为。完整 224/224 自证、torch oracle 与目标机端到端
  行为均未复跑。
* **常数状态核算口径修订（本轮明确登记）**：此前把事件列表登记为「不常驻」，
  与实现不符；本轮改成有界队列并**按上限**计入，故 `total_upper_bound` 从
  2744 B 变成 **7376 B**。这是**核算变严 + 实现变有界**，不是运行时内存涨了 2.7 倍；
  上限仍是常数、与 L/R 无关。
* **「便宜」有两层口径，别混用**（`docs/GUARD_E2E_COST.json`）：
  模块级 `selective_commit` ≈72 µs/睡眠是真的，但**不含接线开销**。在真实
  `step()` 上，全守卫比历史路径**新增 ≈460–540 µs/轮**（历史 ≈135–149，
  全守卫 ≈612–677），即历史路径的 3–5 倍。cProfile 归因显示新增部分主要是
  `system_snapshot` 的 deepcopy（≈37%）、`ProbeScores` 构造与 `isfinite`
  校验（≈22%）、`_write_memory` 的条目级验收（≈27%）；判据核心
  `guarded_probe_gate` 本身很小。**所以端到端上不能再叫「免费」**——代价来自
  为拿到最坏单探针上界而必须做的评测与快照，不是判据算法。
* **第八轮优化的性质**：最终版 / 旧形状 = **1.06–1.09**，分段读数重叠，
  即**当期速度没有显著变快**。第八轮修的是**长程有界性**（状态 O(R)→O(1)、
  引用不分叉、失败不静默），不是吞吐；把「常数状态」误读成「更快」是不成立的。
* **真机 probe_eval 成本未测**：`selective_memory_commit` 开启时
  `cfg.probe_eval` 每轮被调用 **3 次**（CONSOLIDATE 基线、`_write_memory` 取
  全量 ids、VERIFY 终评），此前未登记为成本项。facade 里它只是造列表，
  真机上是 64/96 探针的双路径模型前向，**绝对耗时不可外推**；这是下一层
  该做复用/缓存的缺口。
* **测量口径修订**：numpy bootstrap 在不同 CPU 状态下耗时 464–986 µs 波动约 2 倍，
  纯 Python 条目门稳定 70–80 µs；故「便宜」以**绝对上界 100 µs/睡眠**为主判据、
  保守比例 1/5 为辅，并做了两次真实实现优化。该上界只约束模块级条目门，
  不覆盖端到端接线成本，不是放宽性能主张。
* **原子回滚的失败语义**：权重恢复失败时选择「全部不回滚 + 告警 + 保留快照供重试」，
  而非「能滚多少滚多少」。此时本轮**不得**宣称精确 0.0 回滚；重试需由调用方发起。
  记忆库恢复失败时权重/账本侧已完成，告警指明是单侧失败。
* **隔离的保守桶**：`user_id` 由 `Trajectory.meta` 按证据原文溯源；② 修正记录
  的 value 来自 `Insight.repair`，无法溯源，落 `default` 桶。新用户超 64 上限
  按保守拒绝，不静默复用默认信任。
* **不可预测审计是确定性伪随机抽样**（seed+round），非密码学不可预测；
  每轮只多查 1 条，游走源被抓到是**本合成协议**的结果。轮换阈值曲线只在该
  固定 seed 协议内有效，**不宣称最优阈值**；k-way rescue 只做到 k≤4，
  五元及以上抵消仍未覆盖。环形日志只保留最近 8 条审计详情，
  历史靠 `event_count` 计数，不做完整事件溯源。
* **所有探针 / 域 / 条目 / 睡眠轨迹是固定 seed 的合成机制层协议**，不是语言建模质量、
  真机吞吐、GPU 显存或规模实验，**不得外推**为「SIM 在真实任务上更强」。
  Adhara2 的 0.3B / 3.11B token 真训数字也不代入本仓证据链。
* **协议内指标口径**：良性改善面很广，绝对 loss 被压到远低于初始基线，
  故「相对初始基线的遗忘数」不再是有意义的局部崩塌指标（三臂均为 0/24）；
  局部伤害改由「累计最坏漂移」「相对理想轨迹的更差探针数（128 条）」度量。
* **探针治理**：按 L2 治理 G1，探针集置于写入路径之外、只读、人工预注册；
  不得以本门「0 遗忘」宣称能力无遗忘；所有 delta 必须外部确证（G2）。
* **默认关闭**：本次是 experiment 性质的本地开发，未改默认口径；
  开启后的真实收益须在 torch 环境用 `worst_probe_guard=True` + 真实 `probe_eval` 复验。
* 来源等级：Adhara2 为 2026-12-16 技术报告/预印本 v1 + 机构自发布模型卡，非同行评审；
  本审计只借其**判据侧与审计结论**，不借 GQA / Titans / byte BPE 主干。
* 已按用户指令**对齐云端更新后推送**：`experiment/guarded-sleep-guard`
  从 `0fccec6` 快进到 `edc746e`（parent `0fccec6`，非 force push）；
  `main`、其它研究分支未动。

## 8 复跑与接入

```bash
python3 scripts/validate_guarded_probe.py    # 168/168 PASS
python3 scripts/validate_guard_wiring.py     # 49/49 PASS（真实 step()）
python3 -m unittest discover -s simplcore/core/tests -p test_guarded_probe.py  # 26 OK

# torch 目标机（opt-in）：
cfg = ReflectionConfig(mode="weights", worst_probe_guard=True,
                       probe_epsilon=0.05, probe_budget=0.5,
                       probe_eval=my_probe_eval, admission_gate=True,
                       trust_isolation=True, probe_registry=my_registry,
                       rotation_policy=my_policy, unpredictable_audit=True,
                       correction_reconcile=True, correction_replay=my_replay,
                       selective_memory_commit=True,
                       entry_probe_delta=my_external_verifier)
```
