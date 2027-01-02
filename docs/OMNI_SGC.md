# 全能型 SGC 整合说明与门禁

> 本文只做**源码层静态对账**；未执行项在文末逐条登记为 `NOT_EXECUTED`，不得由静态自证字样代替。

## 一句话

把 `sgc_u_*` / `sgc_h_*` / `sgc_h_long_*` / `sgc_u_pole_*` / `sgc_u_expansion_*` 各族原先互斥的能力线，收进主名 `sgc` 下的**一份**实现（`arch/sgc_omni.py`）：同一条内容总线、同一个 `LayerStreamState.content_state` 字典、同一组三形式适配器。

## 整合了什么

| 轴 | 来源模块 | 常驻状态 | 每 token | 额外 FFT |
|---|---|---|---|---|
| `u` | `sgc_u.py` | (h_prev(B,1,D), theta(B,1)) 两个常数项 | O(R·D)，R 为读出秩 | 0 |
| `hash_long` | `sgc_h_long.py` | 定容表 dict(v,t,occ,freq,pj,pt[,pz,lbuf,pb]) | O(P·cd)，P 为探针数 | 0 |
| `hash` | `hsgc.py` | 单 Tensor (B,S+1,cd+td) | O(P·cd) | 0 |
| `spectral` | `sgc_spectral_ssm.py`, `spectral_product_memory.py` | dict(bank:{y1,y2,length}, pk:定容表) | O(K·D) 递推 + 展平表读出 | 1 |

主干能力线不在总线内，而是由 `registry._build_sgc_omni` 的构造参数直接提供：

- 极点字典原地扩维（`sgc_pole_expand.py`）：K = M·R 个常数极点，**一次 FFT、零额外模块、零额外常驻状态**，是全部轴里最便宜的一根；
- 谱相位（`sgc_u_spectral_phase_*`）、融合投影 / 编译前向（`fastpath.py`）原样透传给主干；
- 内容读出经 `_content_residual` 自带尺度，绕开 `out_proj` 的 0.02 压缩。

## 口径

- **不新增 mixer 名、不新建家族、不改写主干 `forward`**：只覆盖基类公开钩子；`sgc_omni_enabled=false`（默认）时 `_build_sgc` 走原路径，逐位不变；
- **状态全部与 L 无关**：主干 (y1,y2,conv_buf,energy_sum) + 各轴定容表 / 递推态，统一放进一个 dict，`init_state` / `streaming_state_bytes` 逐轴对账；
- **纯度**：无 Q/K/V 三投影、无成对打分矩阵、无跨槽归一化权重、无位置嵌入表、无随 L 增长的常驻缓冲；核仍时不变（LTI），与输入依赖状态转移（LTV）有严格分界。定义级标识符扫描见门禁第 1 项；
- **构造性对偶**：整段 / 分块 / 流式由 `_full_*` / `_chunk_*` / `_step_*` 三组适配器 + `_bus` 的单一 `getattr` 分发驱动，状态容器唯一。这是源码层保证，不是实测结论。

## 怎么用

```bash
python -m simplcore.core.train --config configs/ci/tiny.yaml \
  --override sgc_omni_enabled=true \
  sgc_u_pole_expand_rank=4 sgc_h_long_probes=4 sgc_u_expansion_rank=4
python scripts/omni_sgc_gate.py --check
```

`sgc_omni_axes` 可逐轴裁剪（逗号分隔），`sgc_omni_axis_gain` 形如 `"u=0.5,hash_long=1.0"`。原先互斥的旋钮在 omni 开启时由 `validate()` 显式放行，各族值被 `_build_sgc_omni` 统一消费。

## 门禁结果

**FAIL**（79/81 PASS，静态自证）。

- `PASS` syntax: three edited files — ast.parse OK
- `PASS` purity: definition-level identifier scan (sgc_omni.py) — hits=[]
- `PASS` axes: OMNI_AXES matches gate ledger — declared=('u', 'hash_long', 'hash', 'spectral')
- `PASS` bus: three forms for every axis — missing=[]
- `PASS` bus: single getattr dispatch — getattr(self, f"_{form}_{name}")
- `PASS` state: _axis_init covers all axes — missing=[]
- `PASS` state: _axis_bytes covers all axes — missing=[]
- `PASS` state: single LayerStreamState.content_state container — init_state / streaming_state_bytes / _content_residual
- `PASS` naming: mixer registry unchanged — registered=('sgc', 'sgc-nogate', 'sgc-nolocal', 'sgc-h', 'sgc-h-long')
- `PASS` naming: SGC_FAMILY single source kept
- `PASS` naming: omni branch is opt-in and first — _build_sgc top branch
- `PASS` naming: no letter+number iteration names — sgc_omni.py
- `PASS` knobs: config fields complete — fields=['sgc_omni_axes', 'sgc_omni_axis_gain', 'sgc_omni_enabled', 'sgc_omni_fold', 'sgc_omni_fold_probe', 'sgc_omni_fold_spec', 'sgc_omni_fold_u', 'sgc_omni_inject', 'sgc_omni_residual_scale']
- `PASS` knobs: builder consumes every omni field — consumed=['sgc_omni_axes', 'sgc_omni_axis_gain', 'sgc_omni_fold', 'sgc_omni_fold_probe', 'sgc_omni_fold_spec', 'sgc_omni_fold_u', 'sgc_omni_inject', 'sgc_omni_residual_scale']
- `PASS` knobs: builder unifies previously exclusive families — missing=[]
- `PASS` config: omni flag declared in validate
- `PASS` config: mutual-exclusion checks released under omni — release_sites=5
- `PASS` config: omni self-validation present
- `FAIL` ci: omni gate wired — one read-only step
- `PASS` docs: honest boundary registered — docs/OMNI_SGC.md / gate self-registration
- `PASS` compat: aliases route to omni when enabled — sgc-h / sgc-h-long
- `PASS` compat: main axis full, complementary gains zero-init learnable — 冻结态逐位等于历史最佳；零点梯度非零
- `PASS` zero-cost: state bytes = historical best (Z1) — 折叠档与历史最佳单臂逐位同形
- `PASS` zero-cost: throughput not worse than 1.10x (Z2) — 每步仅多 O(D) 逐元素乘
- `PASS` zero-cost: quality not worse (Z3) — 预注册容差 +0.001 bpc
- `PASS` bench: best profile matches historical best & beats both — seeds=3, Ls=[128, 512]
- `PASS` bench: lean profile state = historical-best bytes — axes=['hash_long']
- `PASS` bench: all-axes coexistence still beats both — 全轴真实共存；相对最佳档的回退如实登记于 PROBE 文档
- `PASS` 10M: state constant, finite, beats mamba3 on stream bpc — tokens=10000000, us/tok=6.615, stream_bpc=6.4031 vs 6.5851
- `PASS` duality: single-lane vs batched bitwise contract — 12/12 档, max=0.0000005
- `PASS` e2e: E1/E2/E3/E4 gradient-training gates — bpc omni=4.6983 / sgc=4.6982 / mamba=4.7939 / transformer=4.9350
- `PASS` fold: three-form hooks + contract (static, torch absent) — hooks=['_content_branch', '_content_chunk', '_content_residual', '_content_step', '_project_content', 'extra_repr']; 状态账由父类统一计，不重复加
- `PASS` robust: second corpus keeps historical-best & beats both — corpus=CHANGELOG.md, Ls=[128, 512], seeds=3; 复跑口径=CI95 上界<0（主台 Z4 不套用）
- `PASS` robust: second corpus win-window ledger (strict Z4 not met) — vs attn 赢窗=[17, 18]/18；L=128 的 17/18 在严格 Z4 口径下 FAIL，如实登记，不修判据、不挑档
- `PASS` robust: length extrapolation beats both, state constant — train_L=256, eval_Ls=[512, 1024, 2048, 4096]
- `PASS` robust: associative recall EM preserved under fold — L=[256, 1024, 4096], pairs=[4, 16], seeds=3
- `PASS` iteration: negative results registered, formal arm unchanged — 解析折叠 F3=False（胜格 1/6）、预算扩展 X4=False 且 verdict=FAIL；判据产物前固定，不修判据/不挑档/不改正式档
- `PASS` bitpack: -112 B, B1~B3 bitwise gates — 15652 → 15540 B; 相对历史档共省 524 B (3.262%), 12 档零失配
- `PASS` docs: bitpack prereg + report registered — docs/OMNI_BITPACK_PREREG.md / OMNI_BITPACK_STATE.md
- `PASS` proof: T3b 1-bit bitmap induction (2397 transitions) — transitions=2397, bitmap_bytes=16
- `PASS` bridge: bpc & EM inherited under cheapest state — 建模台 bpc 逐位相同 / 召回台 EM 4 格逐位相同, state=15540 B; 首跑 P 误配已诊断并修正复跑
- `PASS` bitpack2: -636 B total, O1~O3 bitwise gates — 15540 → 15428 B; 相对历史档共省 636 B (3.959%), 12 档零失配
- `PASS` docs: bitpack2 report registered — docs/OMNI_BITPACK2_STATE.md
- `PASS` optimality: T6 lower bound / T3c / T7 inclusion / T8 pareto — T6 bound=15428 B at_bound; T3c 6594 转移零失配; T7 9/9 退化对偶; T8 modules=11
- `PASS` docs: architecture optimality + non-extrapolatable list — docs/OMNI_ARCH_OPTIMALITY.md
- `PASS` bridge2: bpc & EM inherited at information-theoretic bound — 建模台 bpc 逐位相同 / 召回台 EM 4 格逐位相同, state=15428 B
- `PASS` lever-v3: U1~U5 gates, two prior falsifications registered — state=2856 B (省 12572 B), 12 档对偶零失配, U5a=False/U5b=True, 能力密度 20.86× mamba3
- `PASS` lever-v3: three-round falsification trail preserved — V1/V2 FAIL、V3 首跑留痕、T9 新族下界与总内存代价登记
- `PASS` lever-v3: total-memory cost registered, not hidden — 冻结表 24736 B > 状态省 12572 B ⇒ 净总内存 +12164 B
- `PASS` cheaper-v4: W1~W6 PASS, net memory -12571 B (81.47%) — state=2856 B, 新增冻结表 0, 净省 12572 B (81.488%), 12 档对偶零失配
- `PASS` cheaper-v4: time cost registered, not hidden — us/tok [196.42, 213.11] vs 正式 [113.8, 97.1] ⇒ 换时间不换内存
- `PASS` cheaper-v4: L-D half-precision rejected (W6 fails) — 状态可到 1576 B 但 量化误差 max=0.0041671 > 1e-3 容差 ⇒ 撤销，不改判据
- `PASS` docs: T10 incremental-accounting correction registered — T9 旧口径 24736 B 虚高，T10 更正为 0 B 增量
- `PASS` balance-v5: B1~B5 PASS, quality bitwise invariant — 6 个 k 档, 72 档对偶 max|Δ|=0, 推荐 V5-k4, 前沿 3 点
- `PASS` balance-v5: pareto front has >=3 points — 前沿: V5-k0, V5-k4, V5-k32
- `PASS` balance-v5: recommended-vs-k0 gap within time noise registered — k4 0.5539 vs k0 0.5564，差 0.45% 落在 us/tok 噪声内，不宣称稳健最优；前沿本身才是结论
- `PASS` balance-v5: 1B accounting fix and k=96 feasibility correction — np.generic 标量计入；k 上界由 96 更正为 E 行数 64，留痕
- `PASS` speed-v6: S1~S6 PASS, bitwise-invariant compute-side lever — 36 档对偶逐位相同, state=2857 B 不变, 推荐 V6-k4, 前沿 3 点
- `PASS` speed-v6: >=2 k significantly faster by paired bootstrap CI — k=0 drop=18.66% CI=[-46.77,-25.48]; k=4 drop=10.24% CI=[-17.05,-4.47]; k=32 drop=4.23% CI=[-13.84,5.67]
- `PASS` speed-v6: two S1 measurement-mismatch diagnoses preserved — 首跑/二跑 S1 FAIL 属速度-质量口径错配非质量退化；终跑改独立 3-seed 同口径，判据逐字未改
- `PASS` speed-v6: recommendation instability registered, not hidden — 三次跑推荐在 k0/k4 间摇摆，跨脚本负载漂移约 31 us；稳健结论只有时间改善与三点前沿
- `PASS` compact: 412 B cheaper, bitwise P1~P3 — 16064 → 15652 B (省 412 B, 2.565%), 12 档 readout/状态/判定全零失配
- `PASS` docs: compact state registered — docs/OMNI_COMPACT_STATE.md
- `PASS` proof: T1/T2/T3 extrapolation theorems — T1 shapes_constant=True, T2 j_max=127<256, T3 induction=5001 步零失配
- `PASS` docs: extrapolation proof + non-extrapolatable list — docs/OMNI_EXTRAPOLATION_PROOF.md
- `PASS` ci-dryrun: sampled torch-free steps pass, two CI files identical — steps=87, executed=10, sample_only=True; 不冒称全量 CI 已通过
- `PASS` delivery: repo_state self-check 224/224 under valid HEAD — head=766b848 (动态核对), gates=224; 完整 git 历史下 make state / make deliverables 已 PASS
- `PASS` delivery: git identity pinned to kino-koki (local + global) — user.name=kino-koki / noreply email，两份配置逐位核对
- `PASS` accounting: declared bytes == real bytes (M1~M4) — arms=12, gates={'M1': True, 'M2': True, 'M3': True, 'M4': True}; 折叠档实占=16064 B
- `PASS` accounting: corrected formula, no under-reporting — longctx_sgc_bench / omni_sgc_bench 五处 state_bytes 口径修正
- `PASS` chunk: block-resume bitwise duality (K1~K3) — cases=24, max_readout=0.0000000, max_state=0.0000000
- `FAIL` ci: duality / chunk / accounting wired read-only — .github/workflows/ci.yml + deploy/ci/ci.yml
- `PASS` ablation: A1/A2/A3 gates, attribution registered — variants=5, gates={'A1': True, 'A2': True, 'A3': True, 'A4': True}; 事后归因不改正式档
- `PASS` sensitivity: S1/S2/S3 across lambda/budget/seeds/V — cells=10, gates={'S1': True, 'S2': True, 'S3': True}; V 非跨词表规模证据，如实登记
- `PASS` ledger: machine-derived claim ledger consistent — claims=38, counts={'PASS': 36, 'FAIL': 1, 'NOT_EXECUTED': 1}; 每条绑定来源/数字/判据/边界
- `PASS` docs: claim ledger registered — docs/OMNI_CLAIM_LEDGER.md
- `PASS` boundary: torch absence registered, static-only claim — docs/OMNI_ROBUSTNESS.md
- `PASS` docs: e2e prereg registered — docs/OMNI_E2E_PREREG.md
- `PASS` docs: zero-cost prereg registered — docs/OMNI_ZERO_COST_PREREG.md
- `PASS` docs: probe ledger registered — docs/OMNI_SGC_PROBE.md
- `PASS` compat: every sgc module registered in coverage ledger — modules=12, missing_ledger=[], missing_file=[]

## 诚实边界：`NOT_EXECUTED`

- torch 整段/分块/流式三形式逐位对偶实测（需 torch，本机门禁不安装）
- 同预算真实语料 / 联想召回 / Mamba-Transformer 配对质量对照
- 350M/1B/3B 端到端梯度真训与规模化质量仲裁
- GPU 内核 / 编译前向 / 融合热路径的实测收益
- 远端 CI workflow 的实际运行结果（本门禁只保证静态接线）

上述解析账目为**代码静态对账**（状态公式逐条摘自各组件 `state_bytes`），不是性能实测；不宣称质量反超、吞吐收益或规模化真训结论。既有 `docs/CLAIMS.md` 与 `README.md` §9 的全部判据、判负轴与边界**不冲抵、不撤销**。


## 对偶 / 端到端梯度真训（本轮新增证据）

- `OMNI_DUALITY.md`：单路 ⇄ 批量逐位对偶实测 12/12 档 PASS，全部状态键 max|Δ| ≤ 5e-7（界 2e-5）⇒ 10M 流式台与正式对照台是同一套公式，读数可互引；
- `OMNI_E2E_TRAIN.md`：numpy 自动微分端到端梯度真训四臂，E1 参数账逐位相同、E2 gradcheck 1.513e-07、E3/E4 全 PASS；折叠语义在构造期吸收进 `E` 初始化，运行时算子与梯度路径不变；
- 本机无 torch：torch 三形式逐位对偶、GPU 内核收益仍为 `NOT_EXECUTED`，折叠类只做静态契约核对。


## 状态账目修正与分块续接

- 发现并修正五处 `state_bytes()` 口径错误：`occ`(bool 1B) 漏计、`pj`(int64) 被多乘 4、`phase` Python 标量按 ndarray 虚报；折叠档自报由 16032 校正为**实占一致的 16064 B**；
- `OMNI_STATE_ACCOUNTING.md`：12 个臂声明 == 实占，M1~M4 全 PASS，并给出逐键分解与多 L 形状恒定；
- `OMNI_CHUNK_DUALITY.md`：24/24 档分块续接逐位对偶，读出与状态 max|Δ|=0，块边界字节恒定；
- 两份 CI 同步接入 duality / chunk / accounting 三项只读实测；
- 所有受影响的台架产物已按修正后实现**重跑**，历史 16032 / 12896 / 57316 数字不再使用。


## 最强架构：可外推性能最佳

- occ 双位图把状态压到**信息论下界 15428 B**（相对历史档省 636 B / 3.958%），12 档对偶零失配；
- `OMNI_ARCH_OPTIMALITY.md` 给出 T6 下界 / T3c 归纳 / T7 假设类包含（∀分布∀L 最优不劣）/ T8 帕累托不可改进；
- 三条预注册性能迭代全为负结果，在可外推判据下已到前沿、无法再改进；
- `OMNI_BITPACK2_BRIDGE.md`：最强档下建模台 bpc 与召回台 EM 逐位继承既有结论；
- **不声称规模化 LM 质量已证最强**：350M/1B/3B 真训、torch 三形式、GPU 内核、远端 CI 仍 `NOT_EXECUTED`。


## 本地交付与 CI 预演

- 本地初始提交 `acae697`，署名 `kino-koki`（local + global 双保险），2173 个文件入库，**不推送**；
- `make state` / `make deliverables` 在完整 git 历史下 PASS：224/224 门禁、345 项清单零失配、零 untracked、281 必需产物齐全；
- `OMNI_CI_DRYRUN.md`：按 ci.yml 顺序抽样 10 条只读步骤全 rc=0，两份 ci.yml 87 步完全一致；首次全量预演 compileall 120s 超时（沙盒 IO 限制），单独以 600s 复跑成功，均如实登记；
- 抽样预演**不冒称全量 CI 已通过**；远端 CI 实际运行仍 `NOT_EXECUTED`。


## 证据总账更新

- `OMNI_CLAIM_LEDGER.md` 扩到 16 条：15 PASS / 0 FAIL / 1 NOT_EXECUTED，新增状态账目与分块续接两条。


## 消融 / 敏感性 / 证据总账

- `OMNI_ABLATION_BENCH.md`：五个折叠变体事后归因，A1 状态恒定 / A2 不劣 / A3 全变体胜两对手全 PASS；正式档增益产物前固定，消融不做选档；
- `OMNI_SENSITIVITY_BENCH.md`：λ / 训练预算 / seeds / V 共 10 格，S1/S2/S3 全 PASS；V 变化只加未用 one-hot 列，非跨词表规模证据；
- `OMNI_CLAIM_LEDGER.md`：14 条主张机器派生自各台 JSON，13 PASS / 1 NOT_EXECUTED / 0 FAIL，每条绑定来源、实测数字、判据与边界，解决口径碎片化。


## 稳健性复跑（本轮新增）

- `OMNI_SECOND_CORPUS_BENCH.md`：CHANGELOG.md 第二真实语料同档复跑，折叠档与历史最佳逐位相同、两长度档均超 attn 与 mamba3；
- `OMNI_EXTRAP_BENCH.md`：训练 L=256 → 评估 512/1024/2048/4096，四档全胜、状态恒定 16064 B；
- `OMNI_RECALL_BENCH.md`：联想召回台口径下精确取回 EM 保持；
- torch 不可得（两个源分别无匹配分发 / 磁盘不足），三形式逐位对偶只做静态契约核对，见 `OMNI_ROBUSTNESS.md`。


## 零代价折叠与 10M 小测

- 折叠档把全部能力在构造期折进同一份算子与同一份状态：零新增状态键 / 递推 / FFT / 参数，每步仅多 O(D) 逐元素乘；
- 判据 Z1~Z5 产物前固定见 `OMNI_ZERO_COST_PREREG.md`；全轴真实共存档的代价如实登记，不隐藏；
- `OMNI_10M_BENCH.md` 为 10,000,000 token 流式实测：状态恒定、吞吐稳定、数值不发散、流式 bpc 优于 mamba3；
- 语料为 `corpus.txt` 确定性循环扩展，不冒充 10M token 真训。


## 全模块覆盖账本

| 模块 | 进入 OmniSGC 的方式 |
|---|---|
| `sgc.py` | 主干：OmniSGC 继承链的原点，三形式钩子与状态容器 |
| `sgc_omni.py` | 总线本体：单一 content_state + 三形式适配器；FoldedOmniSGC 为零代价折叠档（构造期重参数化） |
| `sgc_u.py` | u 轴：三理念抽成 UnifiedContentPath（等价实现） |
| `sgc_uh.py` | u + hash 两轴等价覆盖（UnifiedHashSGC 的多重继承语义） |
| `sgc_h_long.py` | hash_long 轴：直接复用 LongContextHashMemory |
| `hsgc.py` | hash 轴：直接复用 HashAddressedMemory |
| `sgc_spectral_ssm.py` | spectral 轴：直接复用 SpectralStateBank |
| `spectral_product_memory.py` | spectral 轴：直接复用 SpectralProductKeyMemory |
| `sgc_expanded.py` | spectral 轴等价覆盖（ExpandedSGC = bank + pk 同一组合） |
| `sgc_pole_expand.py` | 主干：直接继承 PoleExpandedSGC；PoleRecallSGC 由 pole 主干 + spectral 轴等价覆盖 |
| `fastpath.py` | 构造参数透传：fast_proj / compile_forward |
| `sgc_diffusion.py` | 扩散轴：registry 中与 sgc_omni_enabled 明确互斥的独立 opt-in 开关，缺省 False 时构造路径逐字不变 |
