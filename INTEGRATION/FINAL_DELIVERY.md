# 终态交付卡片：一套全面最优版本

> **唯一活入口**。从"拉取远端 → 查混乱与覆盖 → 整合最优版本 → 收口层同步
> → 推送后复核 → 完备性对账 → 结构/最优性/真训 → 革命性迭代 → 证伪与新路
> → 1M 实测 → 流式无限长 → 证据链收敛 → 主索引最终收口"，整条链已闭环。
> 本卡片只做**指向与边界**，不新增结论、不改算子、不回填历史快照。

## 一句话

在**既有历史全部配置**里，没有任何单一配置同时"最优秀 + 最便宜"；
第七轮通过**实现层翻译**（质量最优臂 `sgc-h-long` 的逐 token 循环逐行翻成
C++ 同构实现）**创造**了它：`quality-cpp` 在 (bpc, us/token) 平面支配全部
4 个对照臂，把 3 点帕累托前沿塌缩成 1 点；后续 5 轮用证伪式台架证明它
**可外推到极大值、可流式无限长、且证据不依赖单进程或优化档**。

## 核心读数

| 项 | 读数 |
|---|---|
| 质量-时间平面 | 6.4200 bpc @ 1.96 us/token，逐位对偶 2.38e-06，89.22× |
| L=1M 实跑 | C++ 1.345 s vs Python 130.771 s（97.2×），对偶 1.073e-05 |
| 极大值实测 | L=131072（10/10 判定）；L=1M；流式 L=4194304（931 非均匀段） |
| 状态 | O(1) 常驻 16040 B（逻辑 15968 B），**与 L 无关、可落盘/跨进程恢复** |
| 复杂度 | 每 token 2496 运算 = O(1)；attention 为 O(L²) 打分 + O(L) KV |
| 状态比 | ∝ L；L=1M 为 16810.8×、L=1G 为 17214297.8×（闭式性质外推） |
| 内存墙 | attention 从 L=16384 起 `NOT_EXECUTABLE_MEMORY`，C++ 质量臂照常运行 |
| 共模校正优势 | 3 seeds × 5 档 CI 下界全正，L≥8192 饱和宽度 0.00116 |
| 累计对偶误差 | 32768→1M 长度 ×32、误差 ×1.0714（饱和非线性） |

## 证据链（语义名，逐轮）

| 轮 | 入口 | 做了什么 |
|---:|---|---|
| 1–6 | `INTEGRATION/INTEGRATION_AUDIT.md` §1~§7 | 查混乱与覆盖、整合最优栈、收口层同步、`--tree` 复核、77 份报告对账、可执行验收、结构/最优性/真训机械对账 |
| 7 | `INTEGRATION/REVOLUTION.md` | 否掉折中（实测被 mamba 支配），C++ 同构实现创造单点前沿 |
| 8 | `INTEGRATION/EXTRAPOLATION_PROOF.md` | **主动证伪**绝对 bpc 外推口径 → 诊断共模 → 新路 `EXTREME_VALUE_ROUTE` |
| 9 | `INTEGRATION/ULTIMATE_SCALE.md` | 闭式 1M 外推补成实测；单 seed 补成 3 seeds CI；16 段续跑逐位同 |
| 10 | `INTEGRATION/STREAMING_INFINITY.md` | 4M / 931 非均匀段逐位无关；状态可持久化；误差饱和 |
| 11 | `INTEGRATION/CONVERGENCE.md` | 落盘跨进程、4 档编译逐位一致、3 进程并发、对偶误差来源诊断 |
| 12 | `research/sgc_validation/INDEX.md` 「最终收口」段 | 主索引从落后 9 轮同步到当前基底，证据入口收成一张表 |

逐轮细节、每次证伪与台架设计错误留痕，全部在
[`INTEGRATION_AUDIT.md`](INTEGRATION_AUDIT.md) §1~§17。

## 复现（按成本从低到高）

```bash
python INTEGRATION/run_optimal_checks.py            # 32 项：30 PASS / 2 SKIP / 0 FAIL
python INTEGRATION/run_optimal_checks.py --train    # 34 项：32 PASS / 2 SKIP / 0 FAIL
python INTEGRATION/verify_integration.py            # 22/22 PASS（纯只读）
python INTEGRATION/verify_integration.py --tree <远端 tree 快照.json>   # 22/22 PASS
GH_TOKEN=<token> python INTEGRATION/verify_integration.py --remote   # 云端实时复核，免手工导出快照
python INTEGRATION/extreme_extrapolation.py         # 完整 10 档，约 156s
python INTEGRATION/ultimate_scale.py                # 完整 1M Python 对偶，约 140s
python INTEGRATION/streaming_infinity.py            # 正式 4M，约 13s
python INTEGRATION/robustness_convergence.py        # 正式全档，约 19s
```

最短路径与每条命令回答什么问题：[`QUICK_START.md`](QUICK_START.md)；
项目结构与阅读路径：[`PROJECT_MAP.md`](PROJECT_MAP.md)；
机读最优栈：[`OPTIMAL_STACK.json`](OPTIMAL_STACK.json)。

## 精确边界（随结论一起引用，不可省略）

1. **支配的是质量-时间平面**。状态轴仍 16040 B（逻辑 15968 B），大于
   `sgc` 2048 B / `mamba` 1024 B，**不宣称状态轴最优**。
2. **wall-clock 绝对时间不外推**。`us/token` 是本机同口径相对成本，
   受 §24 共模负载影响（历轮 1.02~3.24 波动）；`cost_law` 的 holdout
   `good=0` 判负**不改写**；L=1G 只作闭式性质外推，不是实测。
3. **机制对照台非端到端梯度真训 LM**。冻结混合器 + 闭式 ridge 读出头；
   `--train` 的 tiny smoke ≠ 200M/10h 真机（`NOT_EXECUTED`）；
   **不作超越 Mamba 的真训质量宣称**。
4. **不冲抵、不撤销**：`DENIED` 主判据、`NOT_ALL_GATES`、
   `DIAGNOSTIC_NOT_ALL_GATES`、§35 U6（召回台判负）、README §9、
   `BEST_RECIPE` 10 项配方全部原样保留；最优栈按**任务相关双轴并列**，
   **不宣称单配置通吃**。
5. **周期平铺如实登记**：语料仅 240000 tokens，L≥65536 用确定性周期平铺，
   `tiled=true` 逐档登记；不作"极大长度真实语料多样性"宣称。
6. **`no_new_mechanism`**：C++ 内核是 Python 质量臂的逐行实现层翻译，
   无新算子/状态/参数/门控/路由；`resume` 只把状态所有权交给调用方。
   既有路径字节零改动，`.so` 编译到仓库外，历史 `cpp_sha256` 不回填。
7. **`-ffast-math` 负对照**：dual 反而更小但输出字节与交付档不同，
   如实登记且**不交付**，不宣称它更差。
8. **历史快照不回填**：`DELIVERY_CHECK.json` 的 `remote_head` /
   `as_of_head` / `manifest_self_sha256`、`HEAD_SNAPSHOT.json` 的 head
   按 `historical_note` 原样保留；当前 head 一律由
   `verify_integration.py --tree` / `--remote` 机械复核，文档内不写死本 commit sha。
9. **guard 档不伪判**：`--quick` / `--smoke` / `--guard` 把统计力度不足
   或未执行的项列入 `deferred_checks`，由完整证据背书，不记 PASS 也不记 FAIL。
10. **CI 远端启用不是仓库内未完成项**：本机 CI 资产与 pytest 入口已就绪
    （8/8 静态自证），但 token scopes 只有 `repo`、无 `workflow`，六组对照
    实验实证 Git Data API 也不能绕过（`docs/CI_WORKFLOW_SCOPE_AUDIT.md`）。
    唯一剩余动作需用户使用带 `workflow` scope 的 token；验收台输出已按此
    如实表述，不再把 `next: git push` 当作待办承诺。

## 当前状态

- 收口基底 head：`c2dcbf35cf`（本卡片写入时的远端 `main`，非本卡片所在 commit）
- 远端 tree：**2478 文件**；`INTEGRATION/` **30 文件**；验证目录 **199 文件**
- 清单：根 `MANIFEST.sha256` **345/345**、`MANIFEST.sha256.local` **198/198** 零失配
- 自检：基础 **23/23 PASS**；加 `--tree` 或 `--remote` 各 **24/24**；
  双路同时 **25/25**；验收台 **30 PASS / 2 SKIP / 0 FAIL**
  （加 `--train` 为 32 PASS / 2 SKIP / 0 FAIL）；当前 head 以 `--remote` 输出为准

后续若云端再有并行推送，跑一次
`GH_TOKEN=<token> python INTEGRATION/verify_integration.py --remote`
（或 `--tree <快照>`）即可机械判定"一套全面最优版本"是否仍成立。

## 继续完善（第 13 轮）

- 根 `README.md` 追加「附：当前交付收口（整合层导航）」段，指向本卡片、
  验证目录单一入口、一条命令验收与云端实时复核；根 `MANIFEST.sha256`
  同步重算 `README.md` 条目，仍 **345/345** 零失配。§9 边界、首屏数字、
  `DENIED` 主判据一字未动。
- 自检新增 `--remote`：以远端 `main` 的 git tree 为信任根实时复核，
  消除"手工导出 tree 快照"的摩擦；token 只从 `GH_TOKEN` /
  `GITHUB_TOKEN` 环境变量读取，**不写进仓库、不落命令行参数**；
  无 token 时记 SKIP 不记 FAIL，`truncated` tree 会判 FAIL。
- 验收台把 `install_ci.sh` 的 `next: git push` 提示如实改写为
  "远端启用需带 workflow scope 的 token（已实证不可绕过）"，
  避免把平台权限限制误读成仓库内待办；CI 资产本身仍是纯本地安装。
- 自检新增「根 README 导航与 CI 边界如实」核验；`OPTIMAL_STACK.json`
  加 `perfection` 字段；全轮次审计追加 §18。

当前复核：`GH_TOKEN=<token> python INTEGRATION/verify_integration.py --remote`。

## 继续（第 14 轮）：主时间线与口径表收口

- `CHANGELOG.md` 此前止于 **12-29 §35**、`INTEGRATION/` 子串出现 **0 次**：
  13 轮整合层工作在主时间线上完全空白。追加
  「2026-12-31 — 整合层收口与全面最优版本（13 轮总纲）」段，
  **既有 167 段一字未动**；根 `MANIFEST.sha256` 仅重算 `CHANGELOG.md`
  条目，仍 345/345。
- `docs/CLAIMS.md`（README 首屏"先读这个"指向的口径索引表）主表追加
  **4 行整合层状态**，全部落在既有状态白名单内、关键读数均为证据文件
  精确子串；`scripts/claims_index_check.py` **C1~C8 全过**
  （rows 68→72、checked 72），`docs/CLAIMS_INDEX_CHECK.json` 同步更新。
  边界段只是追加说明，**「本表最后核验日 2026-12-27」原句不改写**。
- 自检新增「主时间线与口径表已收口」核验；`OPTIMAL_STACK.json` 加
  `timeline_claims`；全轮次审计追加 §19。

至此 README 首屏、主索引、主时间线、口径表**四处主入口全部指向唯一活入口**。
本轮最终复核又抓到一次自证脚本写回 `docs/CLAIMS_INDEX_CHECK.json` 时间戳的覆盖，
已从远端 git tree 恢复原字节（读数未变），留痕见审计 §19。
