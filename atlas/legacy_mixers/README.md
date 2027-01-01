# 归档 mixer（已从主干注册表移除）

本目录是 append-only 归档区，收录 2026-12-15 主干收敛时被移出的分支 mixer
及其守护测试与冻结配方。**它们不再构成可用 mixer**：`config.validate()` 的
白名单来自 `simplcore/core/arch/registry.py`，现只含
`sgc` / `sgc-nogate` / `sgc-nolocal` / `sgc-h`。

## 下线清单

| 原 mixer | 实现 | 守护测试 | 下线理由 |
|---|---|---|---|
| `sgc-d` | `arch/content_addressed.py` + `arch/delta.py` | `tests/test_sgcd.py` | DeltaNet 系线性 attention，`key_w/qry_w/val_w` 即 Q/K/V 换名；与"无注意力算子"声明冲突 |
| `sgc-bind` | `arch/bsgc.py` | `tests/test_bsgc.py` | 快路径字面 `softmax(τ·q·k/√D)`；逐 token Python 循环，长 L 报错/OOM |
| `sgc-r` | `arch/sgc.py::RoutedSpectralGlobalConv` | `tests/test_sgc_routed.py` | 路由自由度退回均匀解（熵≈ln4），A 类零增益 |
| `snn-sgc` | `arch/snn_sgc.py` | `tests/test_snn_sgc.py` | 实验性脉冲读出，与内容通路无互补证据 |
| `srf` | `arch/srf.py` | `tests/test_srf.py`, `test_srf_stream.py` | 输入相关 Δ 替代谱核、破 FFT/IIR 对偶 |

## 保留在 `arch/` 的兼容件

`simplcore/core/__init__.py`、`core/_compat_aliases.py`、`ops/srf_stream.py`
及部分通用测试在 import 期引用上述实现文件，故文件本体仍留在 `arch/`，
但**不进注册表 / `_MIXER_CLASS_PATHS` / mixer 白名单**，不得作为 mixer 构造。
对应 `sgc_route_*` / `sgc_bind_*` / `sgc_delta_*` / `srf_*` / `snn_*` 配置字段
一并降级为 legacy 旋钮，仅供兼容垫片与历史测试。

## 冻结配方

`configs/` 中原 `mixer: srf` 的两份历史档位配方
（`srf-30m.yaml`、`tuan-120b.yaml`）移入本目录 `configs/`，
保持"数值逐位冻结"的承诺，不再参与 `configs/**/*.yaml` 的 validate 扫描。

## 取回方式

`git show <commit>:<原路径>` 或直接从本目录复制回原路径，并重新在
`registry.py` 登记 `MixerSpec` 与 `_MIXER_CLASS_PATHS`。
**重新登记会让"无 softmax / 无 QKV / 无注意力算子"的声明失效**，需同步改口径。

## 追加：归一化路由轴退役（同支线第二轮）

`simplcore/core/arch/sgc.py` 内三处 softmax 归一化路由门已删除，行为固定为
确定路径（单核 `coef` + 三路等权相加），对应参数、checkpoint 热启动、
`_kernel_route_weights` / `_scale_alpha` / `build_kernels` / `_build_band_kernel`
等方法一并移除。**接口保留四个退役参数名**（`num_kernels` / `path_gate` /
`multi_scale` / `scale_groups`），默认值透传不崩，任何非默认开启在
`SpectralGlobalConv.__init__` 与 `SimplCoreConfig.validate()` 明确抛
`retired` 错误——不做静默忽略。

| 归档项 | 位置 |
|---|---|
| `RoutedSpectralGlobalConv` 源码快照 | `arch/routed_spectral_sgc.py.txt` |
| `BindingSpectralConv`（字面 softmax 内容寻址） | `arch/bsgc.py` |
| 尺度路由诊断脚本 | `scripts_diagnose_scale_routing.py` |
| MoK / 多尺度守护测试 | `tests/test_sgc_mok.py`, `test_sgc_multiscale.py` |
| 多尺度设计与读数 | `docs/MULTISCALE_MEMORY.md`, `docs/EVIDENCE_MULTISCALE.json` |

`simplcore/core/arch/` 剩余唯一 softmax 调用是 `accel.py` 的输出采样层
（logits→概率），与序列混合 / 注意力无关，按口径保留。

## 第三轮：兼容垫片彻底清场

按"证伪即请出主干"的一贯逻辑，又清掉 8 个不进注册表、无主干 import 的
归档实现/兼容垫片：`content_addressed.py`、`delta.py`、`gated_carry.py`、
`writable_address.py`、`evolution_mixer.py`、`self_rewrite_wiring.py`、
`snn_sgc.py`、`srf.py`。同步删除 `core/__init__.py` 对
`SpikingSpectralGlobalConv` / `SpectralResonanceFlow` 的导出与 `_compat_aliases.py`
的 `srf` 别名；Qwen3 形状兼容桥按本人要求**直接删除、不归档**（连归档副本、
`compat/legacy/` 初版兼容层、`docs/retrieval/COMPAT_V2_NOTE.md` 一并移除，
需要时从更早的 git 历史取回；`docs/retrieval/` 内三处悬空指向已改为删除说明）。

保留判定（试过的另一批）：`collision_theory.py`、`nonlinear_readout_probe.py`、
`theorem_chain_consistency.py` 等理论探针虽不进注册表，但相互按文件路径动态
加载、被 `scripts/acceptance_verifier.py` 等证据链脚本消费，且不含 softmax /
内容寻址打分算子，属**证据可复现资产**而非兼容垫片，故保留。

## 第四轮：口径补齐（不删历史证据）

`docs/` 下 12 篇主干旧设计 / 证伪 / 审计台账（`SGC_FAMILY.md`、
`BINDING_MEMORY_MIXER.md`、`mok_architecture_fix.md`、`ARCHITECTURE.md`、
`THEORETICAL_EDGE.md`、`MODULE_NAMING.md`、`BRANCH_MERGE_DECISION.md`、
`REPRODUCTION_REPORT.md` 与 `docs/retrieval/` 内 4 篇）统一加**收敛注记横幅**：
数值与结论一字未改，只声明"文中 mixer 名 / 旋钮 / 源码路径均已移除或退役，
当前口径见 README.md 与 CLAIM_STATUS.md"。这样既保住证据链，又消除
"已落地 / 建议开启"被读成当前状态的风险。

同步项：`simplcore/lab/conditions_ledger.py` 与 `scripts/speech_gate.py` 的报告
字段不再输出退役旋钮；`simplcore/core/theory/proofs_second.py` 的 3 处 source
字符串改指归档路径；`config.py` 给 `srf_heads` 等退役专字段加兼容注释；
README §9 把定理级结论里的 delta 记忆标注为**归档通路**，并明确固定状态
容量上界不随实现下线作废，sgc-h 哈希表同样受约束。

保留判定：`configs/legacy/*.yaml` 里的退役旋钮全部是 `false` 默认值，属于
"只读别名逐位相同"承诺的一部分，不动；`research/`、`atlas/local_src/`、
`Simpl-Cloud/` 为历史研究快照，不改。

## 第五轮：主干运行时死分支 + 全部历史台账收口

**主干代码（真改）**：
- `core/eval/equal_budget.py` / `longctx.py` 删除 `sgc-bind` 专用槽容分支；
  `claims_audit.py` 删除 `srf` 专用默认字段；`training/train/cli.py` 删除 SGC-R 预算注释。
- `core/eval/axis_probe.py`：原**默认臂组**含已下线的 `sgc-bind`，运行时必崩；
  改为 `sgc` / `sgc-h` / `local` / `ts`，新增 `sgc-h` 臂、移除 `srf` 臂、
  删 `srf_heads/srf_chunk` 透传，并修正悬空的 `__all__` 名。
- `docs/TRAINING.md` §3 参数账由归档 `sgc-d` 的 `3D²` 推导改为 `sgc-h` 的
  `D·c + c·t + c·D + 4`，配方表与 `docs/CONFIGS.md` §2 对齐（原 342.6M 等旧数字
  属归档口径，曾与 CONFIGS 新表直接冲突）。
- `docs/SGC_CORE.md` §10（SGC-R）、`docs/MIXER_STREAM.md` §3.2（SRF 融合）加局部
  归档标注，后者测试路径改指归档目录；csrc/ops 的 SRF 融合文件作为**可选后端
  资产**保留（不进主干构造路径）。

**历史台账（只加横幅，正文逐字保留）**：根目录 9 篇交付/投稿/理论文档 +
`docs/` 下 12 篇设计/审计/契约文档，共 21 篇，累计 35 篇带统一收敛注记。

**判定保留并登记**：`scripts/bench_streaming.py`、`scripts/train_30m_dialogue.py`、
`scripts/compare_curves.py` 中的 `srf_heads` / `srf_chunk` / `srf` 曲线键，
与 `configs/legacy/*.yaml`、`research/`、`atlas/local_src/`、`Simpl-Cloud/` 同属
历史实验工具与只读快照；它们**不会崩**（退役字段仍在 config 里兼容透传），
但也不构造当前主干 mixer，逐字保留以维持旧曲线/档位的可复现性，不再重复扫出。

## 第六轮：权威文档参数账三处对齐 + 细粒度标注

**修掉一处真冲突**：`README.md` §4 配方表仍是归档 `sgc-d` 时代的
342.6M / 1013.9M / 3491.7M，与 `docs/CONFIGS.md` §2、`docs/TRAINING.md` §3
（上一轮已改）的新表直接矛盾。现三处统一为 `analytic_params()` 实算值：
280.2M / 825.7M / 2863.9M；`configs/ci/tiny.yaml` 的 0.2M 也是历史值，
实算为 0.63M / non-embed 0.50M，两处一并更正。
`README.md` §6 的 X-mqar 命令改为 `--steps 120 ... --seeds 1`，与表内读数口径一致。

**第二处真冲突**：`README.md` §2 仍写 `verify_pipeline.py` 是 "13 项 / 6 项备料 /
--quick 5 项 4 秒"，与当前脚本不符。实跑核对后改为 **14 项**（算子层 5 项免备料、
教师侧 5 项、语料侧 4 项），`--quick` 为 5 项通过 + 2 项跳过、约 6 秒；
并补上 `override_effective` 检查同时守"合法 override 生效"与"退役旋钮明确拒绝"。

**细粒度标注**（不是无脑给所有文档贴"历史"）：
- 10 篇历史契约 / 前哨 / 收口报告加统一收敛注记；
- `docs/frequency_grid_fix.md` 标为**当前有效**（`sgc_init_mode=linear` 是 README §5
  推荐配方，`test_linear_grid.py` 在跑），防止被误归档；
- `docs/SIMPLUNITY.md` / `SIMPLUNITY_SGC.md` 标注为**独立 opt-in 子系统**
  （`simplcore/unity/`，默认关闭、不进注册表），未随路由轴下线，仍属当前资产，
  但文中旧 mixer 名按当时状态读。
- 累计 48 篇带注记。

**判定保留并登记（不再重复扫出）**：
- `MANIFEST.json`（34 项，其中 15 项文件早已不在树、3 项因本轮文档改动 hash 失配）
  与 `atlas/MANIFEST.sha256` 都是 V7 交付包的**历史证据**；`docs/REPO_STATUS_2026-12-15.md`
  已明写"改写等于篡改证据"，故一律不重算、不删除。
- `configs/tuan-2b.json` 是历史配置快照（含 `srf_heads` / `sgc_path_gate: false`），
  退役字段仅作兼容透传且值为 false，不触发拒绝；`configs/**/*.yaml` 才是唯一真源，
  `validate_imports.py` 也只扫 YAML。
- `docs/theory/legacy/` 两篇位于明确标注的历史目录，`docs/retrieval/INDEX.md`
  已说明"v1–v4 历史理论文档仅溯源"，无需再加横幅。
- 三个历史脚本（`bench_streaming.py` / `train_30m_dialogue.py` / `compare_curves.py`）
  的 `srf_*` 曲线键与 `scripts/verify_pipeline.py`、`scripts/distill.py` 中
  "退役旋钮必须明确拒绝"的守护文本，均属**有意保留**，不是死代码。

## 第七轮备注（当前主干，非归档项）

本轮新增的 C99 索引核心与真实语料真训**不属于退役台账**，见
`docs/HASH_CORE_C.md` 与 `docs/REAL_CORPUS_PREREG.md`。
真实语料 3-seed 等预算对照按预注册判据判定 sgc-h 在该档**未替代** attention；
这条结论写进 `CLAIM_STATUS.md`，不需要回滚任何已归档 mixer，也不改注册表。
