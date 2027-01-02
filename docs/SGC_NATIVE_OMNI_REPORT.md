# 完全 SGC 原生的最佳 Omni：门禁结果

> 产物前预注册 `docs/SGC_NATIVE_OMNI_PREREG.md`（N1~N9 不放宽）；原语收口与最佳性登记 `docs/SGC_NATIVE_OMNI.md`；同轮复用 `unified_axes_gate` 37/37。

结论：**COMPLETE_SGC_NATIVE_BEST_OMNI**（26/26 PASS）。

## 完全 SGC 原生

- `sgc_omni.py` 的 import 集合 ⊆ 六个 SGC 原生 arch 模块 + `torch` 白名单；**零** `sgc_diffusion` / `memory` / attention 家族懒导入（AST 全文件核对，含函数体内 ImportFrom）；
- `softmax` / `log_softmax` / `scaled_dot_product_attention` / `bmm` 精确调用 **0 命中**；定义级纯度标识符扫描 0 命中；唯一可学打分为 `(B,T,1)` 逐位置标量门、零初始化；
- `diffusion` 轴改为冻结 LSH 探针 + 固定维直接注入 + LTI 谱态跨步衰减；`fresh_bind` 改为冻结 D 维常量逐通道调制；`purity_budget` / `guarded_sleep` 明确不引用外部模块。

## 最佳性证据链（复用既有同轮 JSON，不重跑、不冲抵）

| 口径 | 读数 |
|---|---|
| 10M 流式时间 | **1.678 us/tok** |
| 常驻状态 | **930 B** |
| 流式 bpc | **6.3963** |
| 对原版 omni | **3.6836× 加速** （time_vs_omni=0.2715） |
| 对 linear-gate | 0.997×，bpc 差 0.0 |
| 状态比 / mamba3 时间比 | 0.0579 / 0.9917 |
| 冻结表 | **15808 B** （O(V·TD)，逐项与判负档一致） |
| 12 档状态对偶 / 召回 | max&#124;Δ&#124;=0.0 / True |
| 全轴合并门禁 / 数值探针 | 37/37 / NO_CONFLICT_COEXISTENCE |
| 等权稀释对照 | 0.113999 vs 0.999966 |
| linear-gate 轮判词 | FULL_U5A_ATTAINABLE_WITH_LINEAR_FROZEN_FOOTPRINT |

## 逐项判据

| 判据 | 结果 | 证据 |
|---|---|---|
| N1 import whitelist (SGC-native arch only) | PASS | imports=['.hsgc', '.sgc', '.sgc_h_long', '.sgc_pole_expand', '.sgc_spectral_ssm', '.spectral_product_memory', '__future__', 'math', 'torch', 'torch.nn', 'torch.nn.functional', 'typing']; outside_whitelist=[] |
| N1 no sgc_diffusion / memory / attention / softmax imports | PASS | token scan on import nodes only; docstrings/comments excluded |
| N1 no lazily-imported external module in function bodies | PASS | nested_imports=[] (AST-level, not string-level) |
| N2 zero softmax / attention / bmm calls | PASS | banned_calls=[] (AST 精确调用扫描，不误命中 docstring 的「无 softmax」) |
| N2 definition-level purity identifier scan | PASS | hits=[] |
| N2 no Q/K/V / attention self-attrs | PASS | bad=[]; self_attrs=30 |
| N2 no cross-slot normalization / (L,L) score matrix | PASS | 结构证据：唯一可学打分为 (B,T,1) 逐位置标量门，零初始化 |
| N2 purity: sgc-native marker kept | PASS |  |
| N3 ten-axis Omni intact (reuse U1~U4) | PASS |  |
| N3 U1~U4 all PASS | PASS | reused_fail=[] |
| N4 conflicts C1~C7 not regressed (reuse U5) | PASS |  |
| N5 default / naming §6 (reuse U6~U7) | PASS |  |
| N6 best-in-family evidence chain (reused JSONs) | PASS | evidence={'10M_us_per_token': 1.678, '10M_state_bytes': 930, '10M_stream_bpc': 6.3963, 'omni_speedup': 3.6836, 'time_vs_omni': 0.2715, 'time_vs_linear_gate': 0.997, 'state_ratio_to_omni': 0.0579, 'stream_bpc_vs_gate': 0.0, 'time_ratio_to_mamba3': 0.9917, 'bridge_verdict': 'BRIDGE_LEVER_ATTAINABLE', 'bridge_frozen_table': 15808, 'bridge_state_max': 0.0, 'bridge_recall_ok': True, 'bridge_mcmillan': 5, 'unified_gate': '37/37', 'probe_verdict': 'NO_CONFLICT_COEXISTENCE', 'probe_zero_delta': 0.0, 'equal_weight_cosine': 0.113999, 'learnable_cosine': 0.999966, 'linear_gate_verdict': 'FULL_U5A_ATTAINABLE_WITH_LINEAR_FROZEN_FOOTPRINT'} |
| N6 no 10M rerun / no cherry-pick / no offsetting | PASS |  |
| N7 purity / LTI / McMillan 5 | PASS | mcmillan=5, frozen=15808 B |
| N7 numpy gate-machinery untouched (G/gb preserved) | PASS | touched_numpy_files=[] |
| N8 protected file untouched: docs/EXPERIMENT_BRANCH_MERGE_GATE.md | PASS | git show main: 逐字一致（仅消除末尾换行口径差） |
| N8 protected file untouched: docs/CLAIMS.md | PASS | git show main: 逐字一致（仅消除末尾换行口径差） |
| N8 protected file untouched: README.md | PASS | git show main: 逐字一致（仅消除末尾换行口径差） |
| N8 protected file untouched: docs/SGC_UNIFICATION.md | PASS | git show main: 逐字一致（仅消除末尾换行口径差） |
| N8 no main / no other branches / no PR | PASS |  |
| N8 merge gate double-threshold not lifted | PASS |  |
| N8 this round touched only allowed files | PASS | touched=['docs/SGC_NATIVE_OMNI.md', 'docs/SGC_NATIVE_OMNI_GATE.json', 'docs/SGC_NATIVE_OMNI_PREREG.md', 'docs/SGC_NATIVE_OMNI_REPORT.md', 'scripts/omni_sgc_gate.py', 'scripts/sgc_native_omni_gate.py', 'simplcore/core/arch/sgc_omni.py']; outside=[] |
| N9 NOT_EXECUTED registered | PASS |  |
| N9 honest boundary in audit | PASS |  |
| N9 recomputation-caliber fix leaves criteria untouched | PASS | 首跑字符串粗扫误命中 docstring 已由 AST 精确调用扫描替代，留痕 |

## 诚实边界

- 「完全 SGC 的最佳 SGC」指固定嵌入表 + 冻结探针 + 冻结校验门 + 5 阶/维显式谱态新族内的帕累托前沿，不指跨族全局最优；V7 下界 1514.8 B、V8/V13 旧族结论不撤销；
- 十轴共存是源码层构造性对偶 + 静态账本 + numpy 机制对照，不等于 torch 三形式对偶实测或规模化真训质量仲裁；各轴正向结论仅限各自原台口径，不宣称合并后叠加收益；
- 冻结表按总足迹口径是真实代价，不与 930 B 状态或时间/质量收益冲抵；约 0.8% 时间余量属噪声边界，不跨机器外推；
- 既有门禁同轮读数：`unified_axes_gate --check` **37/37 PASS**；`omni_sgc_gate.py --check` **78/81 PASS**，余下 3 项为历史既有的 CI 接线 FAIL 与浅克隆/新分支下 `REPO_STATE.json` 的 head 动态核对口径缺口，与本轮改动无关，不回填、不改判据；
- `--check` 首跑的 FAIL 全部来自门禁复算口径（`git show` 末尾换行 strip、以 `HEAD~1` 取改动集合），已改为逐字 rstrip 比对与 `git status --porcelain` 解析；**N1~N9 判据文本逐字未改**，留痕、不挑档；
- `EXPERIMENT_BRANCH_MERGE_GATE.md` 双门槛未解除，本轮不主张解禁、不动 main / 他人分支 / 不建 PR；torch 三形式、规模化真训、GPU 内核、远端 CI 仍 `NOT_EXECUTED`。
