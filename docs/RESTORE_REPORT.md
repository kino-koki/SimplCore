# SimplCore 误删恢复报告：三版本对照与原路径归位

> 2026-12-07 · append-only · **零删除、零改写**：云端 main 既有文件一行不动，
> 只把 12-06 `5f6c687` 误删的**真正有用**资产加回**原路径**。
> 与上一轮 `atlas/`（本地手册与源码归位）互补，不重叠。

## 一、三版本集合（先给数字）

| 版本 | 文件数 | 来源 |
|---|---|---|
| 云端 slim 前 `199e084` | 2919 | 本次实时下载的官方 tarball |
| 云端 slim 后 `82bca3c` | 446 | 实时 tarball |
| 本地快照并集（`simplcore_push` + `v11`） | 1554 | 沙盒内两份历史快照 |
| 本地 ∩ 云端原版 | 1168 | 说明本地不是凭空造的 |
| **其中云端当前已缺失** | **837** | 误伤候选全集 |
| 按预设规则过滤后 | 363 | 去掉图片/PDF/权重/第三方/归档 |
| **本次实际恢复** | **313** | 3.9 MiB，占被删量约 12% |

`5f6c687` 一次删了 2528 个文件 / 1,688,851 行。其中 936 个是
`.loop_frames/` 视频帧、130 个 `.archive/`、519 个 `repro/`、152 个
`paper/` 构建图、92 个第三方迁移 —— **绝大多数确实该收敛**。
本轮不撤消 slim，只把「删完之后还被引用、或让能力链断开」的那部分补回。

## 二、判定规则（预先声明，不事后挑）

一个文件同时满足四条才算「真正有用」：
1. 云端 slim **前**存在（架构原有资产）；
2. 本地快照**也存在**（我方认可其价值）；
3. 云端**当前缺失**；
4. 不属于：第三方迁移 / 权重 / 图片 PDF / 视频帧 / 历史归档 /
   一次性推送脚本 / 与当前 README 口径冲突的旧论文稿 / >1 MiB 大文件。

优先级 A = 当前 main 仍引用但文件不存在（悬空）；
优先级 B = 可执行理论链、实测证据、独立复现、被删的架构子包。

## 三、恢复分组（313 个，全部回到原路径）

| 组 | 数量 | 代表 | 为什么算误伤 |
|---|---|---|---|
| G1 `paper/reports/` | 28 | `paper/reports/ARCH_FINAL_REPORT.md`, `paper/reports/GOVERNANCE_SUMMARY.md` … 共 28 | `APPLICATION.md`、`docs/retrieval/*` 仍引用 `claim_registry.md` / `number_freeze.md` / `proof_audit.md`，文件却不在 |
| G2 `theory_work/` | 24 | `governance.py`、`info_bound.py`、`one_bit_theorem.py` + 16 份 results JSON | 治理 S4 / 数字冻结的可执行链，删了只剩结论无出处 |
| G3 `artifacts/` | 55 | `binding_probe/*`、`metrics/*`、`smm_sgc_results.json`、`theorem15/49_results.json` | 论文与手册里每个数字的原始证据 |
| G4a `repro/` 核心 | 117 | `verify.py`、`verify_all.py`、`sgc_core.py`、`independent_v8/`、`independent_v9_v11/`、证据分级台账 | 独立复现入口；`runtime_r34/35/r40` 仍留在 git 历史与 `atlas/`，不重复搬回 |
| G4b `train/superposition_probe/` | 8 | `smm_sgc_fusion.py`、`tsc_stack_arch.py`、`check_physics.py` | SMM×SGC 融合的可执行复现 |
| G5 `configs/` | 6 | `tuan-150m/350m/1b/1_3b/2b/3b.json` | README 与 docs 里 `tuan-1b` / `tuan-2b` 出现 20 / 19 次，预设 JSON 却全删了 |
| G6 `simplcore/{moa,pipeline,swarm,runtime,sgc}` | 37 | `swarm/blackboard.py`、`moa/arbiter.py`、`pipeline/self_correct.py` | `simplcore/mm/run_tests.py` 明确指向 `moa/tests/`、`swarm/tests/`，删后路径失效 |
| G7 根级验收脚本 | 17 | `verify_arch.py`、`verify_final.py`、`verify_governance.py` | 4 处 retrieval 文档引用「仓库 `verify_arch.py` 的 `delta_sgc` 判据」 |
| G8 精选 `docs/` | 12 | `EVIDENCE_CHAIN.md`、`EDGE_TRAINING_REPORT.md`、`REPRODUCTION_REPORT*.md` | 证据链与复现说明，不含旧 0.1-α / 0.2-β 稿 |
| G9 `paper/artifacts/` 纯文本 | 9 | `SimplCore_Paper.md`、`paper_fulltext.txt` | 技术主稿与数字溯源文本 |

**未恢复**（有理由，不是遗漏）：`.loop_frames/` 936、`migration/` 92、
`modelzoo/` 9、`weights/`、`.archive/` 130、`tmp/` 58、
全部 `.png/.pdf/.npz/.zip` 构建产物、`train/corpus.txt`（6.3 MiB）、
旧 `docs/SimplCore_Paper_v0.1alpha.md` / `v0.2beta.md`（与当前 README
「收敛到纯 SGC」口径冲突）、`repro/runtime_r34/35/r40`（397 文件，
git 历史可取回，且本地源码已在 `atlas/`）、一次性 `push_*.py` / `.ps1`。

## 四、云端原版 vs 本地快照（逐文件 SHA-256）

| 判定 | 数量 | 含义 |
|---|---|---|
| `SAME` | 271 | 两个版本逐字节一致，恢复用云端原版即可 |
| `DIFF` | 9 | 内容有演进（主要是 `moa/*`、`SimplCore_Paper.md`、`CHANGELOG`） |
| `LOCAL_MISSING` | 33 | 只在云端原版有，本地快照未收录 |
| 路径迁移 | 43 | 同一份文件在两版里位置不同（如本地根级 `claim_registry.md` ↔ 云端 `paper/reports/claim_registry.md`） |

完整逐行对照见 `atlas/RESTORE_HASH_COMPARE.tsv`。
**恢复一律采用云端 slim 前原版**（保证与 git 历史一致）；
`DIFF` 的 9 个文件把本地较新副本另存在 `atlas/local_variants/`，不覆盖原路径。

## 五、悬空引用闭合（恢复前 → 恢复后）

| 当前 main 里的引用 | 恢复前 | 恢复后 |
|---|---|---|
| `APPLICATION.md` → `claim_registry.md` / `number_freeze.md` | ❌ | ✅ |
| `docs/retrieval/*` → `verify_arch.py` 的 `delta_sgc` 判据 | ❌ | ✅ |
| `docs/THEORETICAL_EDGE.md` → `paper_audit` 交叉引用 | ❌（脚本不恢复，见下） | ⚠️ 仅文档表述 |
| `simplcore/mm/run_tests.py` → `moa/tests` / `swarm/tests` | ❌ | ✅ |
| `README.md` / `docs/*` → `tuan-1b` / `tuan-2b` 预设 | ⚠️ config.py 内建，JSON 缺失 | ✅ |

⚠️ `simplcore/core/eval/paper_audit.py` **不恢复**：slim 提交已把它的三处出口
（core 导出 / 兼容别名 / console script）一并修掉，现在恢复脚本反而会重建
悬空入口。CHANGELOG 里那句引用是历史叙述，保留即可。

## 六、不破坏收敛后的架构

- `pytest.ini` 的 `testpaths` 只含 `simplcore/core/tests` 与
  `simplcore/safety/tests`；本次恢复的 `moa/pipeline/swarm` tests **不在 CI
  收集范围**，不会重演 slim 修掉的 26 条红。
- 主架构 `simplcore/core/` 一行未改、`scripts/validate_imports.py` 一行未改、
  两道纯度防线一行未改；恢复的全是**资产 / 证据 / 外围子包**。
- 本地校验：`compileall` 全量语法通过、恢复集与当前 main 路径交集为空
  （不会覆盖任何现有文件）、全仓零凭据 / 零沙盒绝对路径。
- ⚠️ 沙盒无 `torch` / `pytest`，8 项自检与全量 pytest **未在沙盒内实跑**；
  这两项由云端 CI 承担，本报告不冒充已验证。

## 七、与上一轮 `atlas/README.md` 的口径衔接

上一版写「`simplcore/{runtime,swarm,moa,pipeline}` 是外围资产，不是架构模块」。
本轮把这四个子包**按原路径加回**，理由是它们被 `mm/run_tests.py` 引用且
承载多模型协作能力；它们仍不是 LM 主干，不进入 `simplcore/core/` 前向。
**以本报告为准**，`atlas/README.md` 作为上一轮 append-only 记录原样保留。

## 八、一句话

**slim 没伤到架构本体，但确实把「文档的出处、数字的证据、可执行复现、
被引用的外围子包」一起扫掉了。本轮把这 313 个加回原路径，
主架构依旧是那个干净、纯、可自检的 SimplCore。**
