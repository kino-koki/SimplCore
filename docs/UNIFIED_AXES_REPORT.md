# 统一实现全轴无冲突合并：门禁结果

> 产物前预注册 `docs/UNIFIED_AXES_PREREG.md`（U1~U10 不放宽）；合并审计 `docs/UNIFIED_AXES.md`；数值探针 `docs/UNIFIED_AXES_PROBE.json`。

结论：**UNIFIED_OMNI_ALL_AXES_NO_CONFLICT**（37/37 PASS）。

## 逐项

| 判据 | 结果 | 证据 |
|---|---|---|
| syntax: four edited files | PASS | ast.parse OK |
| U1 single source: OMNI_AXES / config / gate / AXIS_SOURCES | PASS | arch=('u', 'hash_long', 'hash', 'spectral', 'diffusion', 'depth_bus', 'fresh_bind', 'purity_budget', 'guarded_sleep', 'gate_bridge'), sources=10 |
| U2 three forms for every axis | PASS | missing=[] |
| U2 single getattr dispatch | PASS | getattr(self, f"_{form}_{name}") |
| U2 single content_state container | PASS |  |
| U3 _axis_init covers all axes | PASS | missing=[] |
| U3 _axis_bytes covers all axes | PASS | missing=[] |
| U3 zero-state axes explicitly zero | PASS | zero_axes=['fresh_bind', 'purity_budget', 'gate_bridge'] |
| U4 source branches covered | PASS | branches=['exp/depth-bus-open-sgc', 'exp/diffusion-sgc', 'exp/u3-lti-landing', 'experiment/guarded-sleep-guard', 'feat/omni-linear-gate-bridge', 'main', 'maint/purity-budget-contract'] |
| U4 best-part and evidence registered | PASS | entries=10 |
| U4 negative results listed as not adopted | PASS | prereg §1 / §0 |
| U5 conflict C1 resolved | PASS | evidence=present |
| U5 conflict C2 resolved | PASS | evidence=present |
| U5 conflict C3 resolved | PASS | evidence=present |
| U5 conflict C4 resolved | PASS | evidence=present |
| U5 conflict C5 resolved | PASS | evidence=present |
| U5 conflict C6 resolved | PASS | evidence=present |
| U5 conflict C7 resolved | PASS | evidence=present |
| U5 conflict matrix registered in audit | PASS | conflicts=7 |
| U6 historical default axes | PASS | default=('u', 'hash_long', 'hash', 'spectral') |
| U6 opt-in branch untouched | PASS |  |
| U6 zero-init complementary gains | PASS |  |
| U6 construction-only axis not in default | PASS |  |
| U6 config default-fold path intact | PASS |  |
| U6 config runtime validation (registry stub) | PASS | stub-isolated torch-free: {'default': True, 'omni_empty_axes': True, 'omni_all_axes': True, 'omni_diffusion_all_axes': True, 'legacy_diffusion': True} |
| U7 config fields unchanged vs main | PASS | main=['sgc_omni_axes', 'sgc_omni_axis_gain', 'sgc_omni_enabled', 'sgc_omni_fold', 'sgc_omni_fold_probe', 'sgc_omni_fold_spec', 'sgc_omni_fold_u', 'sgc_omni_inject', 'sgc_omni_residual_scale'], cur=['sgc_omni_axes', 'sgc_omni_axis_gain', 'sgc_omni_enabled', 'sgc_omni_fold', 'sgc_omni_fold_probe', 'sgc_omni_fold_spec', 'sgc_omni_fold_u', 'sgc_omni_inject', 'sgc_omni_residual_scale'] |
| U7 no new sgc_*_enabled fields | PASS | fields=9 |
| U7 main mixer name and module untouched | PASS |  |
| U8 definition-level identifier scan | PASS | hits=[] |
| U8 no softmax / cross-slot weights / score matrix | PASS | purity 二元守卫仍适用；成对打分矩阵由 (B,T,1) 逐位置标量门的结构证据排除。复算口径修正：首跑字符串粗扫误命中 docstring 的「无 softmax」与注释「无 (L,L)」，判据逐字未改 |
| U9 zero-init bitwise equivalence | PASS | max|Δ|=0.0 |
| U9 any-axis combos state/finite contract | PASS | combos=5, bytes=7440 |
| U9 equal-weight dilution vs learnable gain | PASS | cos_learn=0.999966 > cos_equal=0.113999 |
| U9 probe verdict | PASS | NO_CONFLICT_COEXISTENCE |
| U10 merge gate document unchanged | PASS | 门槛 A/B 未解除，本轮不主张解禁 |
| U10 no main / no PR / no claim rewrite | PASS |  |
| U10 NOT_EXECUTED registered | PASS | 静态自证不得代替 |

## 数值机制对照（U9）

- 零初始化增益与主线 max&#124;Δ&#124; = **0.0**（逐位等价）；
- 状态键 ['freq', 'lbuf', 'occ', 'pb', 'pj', 'pt', 'sgc', 't', 'v']、状态 7440 B 恒定，5 组轴组合全有限；
- 等权累加余弦 **0.113999** vs 零初始化可学增益余弦 **0.999966** ⇒ 等权累加稀释目标绑定信号，零初始化增益不注入互补输出。

## 既有门禁与复算口径登记

- `scripts/omni_sgc_gate.py --check` 在本研究分支上读数 **78/81 PASS**；余下 3 项 FAIL 中 2 项为历史既有的 CI 接线 FAIL，1 项为浅克隆/新分支下 `REPO_STATE.json` 的 head 动态核对口径缺口，均与本次合并改动无关，不回填、不改判据。
- U8 复算口径修正：首跑以字符串粗扫判定「无 softmax / 无 (L,L) 打分矩阵」，误命中 docstring 与注释中的否定描述；改为 AST 精确调用扫描 + (B,T,1) 逐位置标量门的结构证据。**判据 U8 文本逐字未改**，读数与判负留痕、不挑档。

## 诚实边界

- 全轴合并是源码层构造性对偶 + 静态账本 + numpy 机制对照，不是 torch 三形式逐位对偶实测或规模化质量仲裁；
- 各实验分支判负档一字不改、不撤销、不冲抵、不升级为主干宣称；
- 「真正的 Omni」指所有最佳轴无冲突共存于同一份实现，不指 `EXPERIMENT_BRANCH_MERGE_GATE.md` 门槛 A 的「一切超越」，本轮不主张解禁、不动 main / 他人分支 / 不建 PR。
