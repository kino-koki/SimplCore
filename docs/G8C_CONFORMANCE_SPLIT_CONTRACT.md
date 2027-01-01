# R55 契约：9 项 conformance 判据分层（函数入口 BLOCKED 不变，判据语义本地独立重算）

> 本文件**先于** `scripts/g8c_conformance_probe.py`、
> `scripts/g8c_verifier_entry.py`、`scripts/validate_g8c_conformance.py`
> 落盘，沿用 R46/R50–R54「先契约后写码」范式。
> 对应 `docs/SELF_RESEARCH_PATH.md` §14.5 登记的下一件
> **9 项 conformance / G8-c**。

## 0 ★ 本轮不是认错，是把声明分层

R54 §16.3 写：

> 9 项 `conformance_runner` | 未登记 | **BLOCKED（真：`import torch`）**

**这个判断成立，本轮不改、不翻案、不作废。**
`conformance_runner.py` 顶层 `import torch`，`BackendAdapter` 接口全是
`torch.Tensor`，`CtypesBackendAdapter` 段内 `torch` 出现 111 次。
既有 `run_conformance(load_backend(...))` **函数本体**在沙盒确实跑不了
（实测 `torch: NO`）。

但「**函数入口跑不了**」与「**9 项判据的语义能否在本地独立重算**」
是两层不同的声明。R54 只登记了第一层。本轮把第二层补上：

| 层 | 对象 | 状态 |
|---|---|---|
| **L1 函数入口** | `run_conformance(load_backend("…so"))` 本体 | **仍 BLOCKED**（R54 原判，不变） |
| **L2 判据语义** | 9 项各自的判据（数值/逐位/结构审查） | **8 项本地独立重算真跑，1 项真 BLOCKED** |
| **L3 设备二进制** | nvcc/hipcc、PTX/HSACO、warp/wavefront 归约 | **仍 BLOCKED**（G8-c，真） |

`paper/reports/claim_registry.md` 开篇「失败模式几乎从不是定理不够多，而是
**声明体系互相打架**」—— 本轮的贡献是**给同一件事标清三层口径**，
不是宣布上一轮错了。R49–R54 六份分层报告结论**一份不改**。

## 1 ★ 最关键的纪律：独立重算 ≠ 调用既有函数

本轮所有真跑都是**独立重算**：

- 不 import `conformance_runner` / `backend_bridge` / `CtypesBackendAdapter`
  （它们顶层 `import torch`）；
- 只加载本仓冻结契约文本（`backend_contract.py` / `backend_bridge.py` 的
  `ABI_SPEC` / `OP_TO_METHODS`）+ 标准库 + NumPy + ctypes；
- 真编译 `simplcore/csrc/sc_ref_backend.c`（`-ffp-contract=off`）后
  `ctypes.CDLL` 直连调用真 C 内核；
- 输入用 **NumPy `default_rng` 固定 seed**、**小规格**
  （dual-form `L=512`、chunked-carry `L=64`），**不是**
  既有默认 profile（`L=4096` / `chunk=512` / `torch.Generator`）。

因此：

> **「8 项判据语义独立重算通过」不得表述成「9 项 conformance 达成」、
> 「Phase 0 闸门达成」或「`run_conformance` 已跑」**（S22）。

`docs/REF_BACKEND.md` 与 `scripts/test_ref_backend.py` docstring 原文
「torch 集成跑批（conformance_runner）在装 torch 的目标机上执行」
**继续有效** —— 本轮跑的不是那个集成跑批。

## 2 9 项逐项处置清单（口径先写死）

判据原文取自 `conformance_runner.py` 的 9 个 `_check_*`。

| # | 检查名 | 判据 | 本轮处置 |
|---|---|---|---|
| 1 | P0-backend-conformance | 16 契约算子有实现且冒烟可运行 | **独立重算**：16 op + 14 ABI 键 + dlopen 15 符号 + 5 算子 ctypes 冒烟 |
| 2 | P0-stream-bitexact | 并行(psi 谱核/FFT) vs 流式(IIR)，fp32 `max\|Δ\|<4e-5` | **独立重算**：NumPy 四层完整口径，`L=512`，**容差** |
| 3 | P0-chunked-carry | 分块 vs 整段，输出与终态**逐位**一致 | **独立重算**（NumPy IIR `tobytes()`）+ **既有 C 后端字节级证据锚定** |
| 4 | P0-frozen-mask | 冻结位 p/m/v **逐位**不动，可训位 ≈ 手工 AdamW | **独立重算**：调真 C 内核 `sc_adamw_frozen_mask` |
| 5 | P0-bf16-accum | bf16 输入 / fp32 累加 vs fp64，相对误差 ≤1e-2 | **BLOCKED**：沙盒无 `torch.bfloat16` / 无 `ml_dtypes`；**不自造位截断冒充** |
| 6 | P0-shard-2way | 2 路 all-reduce **逐位**、4 路容差内 | **独立重算**：NumPy 语义（`shard_allreduce` 是宿主簿记，不进 ABI） |
| 7 | P0-no-attention | 注册表结构审查，零禁止名 | **独立重算**：ast 解析 19 个 `REQUIRED_METHODS` + 禁止词扫描（**纯结构，零 torch**） |
| 8 | C-stream-serialize | 状态 serialize→deserialize **逐位**往返 | **独立重算**：5 个状态张量按 dtype 打包/解包 `tobytes()` |
| 9 | C-rollback | 快照→回滚→续跑 与 不间断续跑 **逐位**一致 | **独立重算**：NumPy IIR 状态快照/重放 `tobytes()` |

**汇总**：`n_local_independent_recompute = 8`、
`n_anchored_existing = 1`（第 3 项另有既有 C 证据）、
`n_blocked = 1`（第 5 项 bf16）。
**9 项 conformance 作为整体仍不达成。**

## 3 ★ 口径边界：两个「双形式」不是一回事

本轮第 2 项（P0-stream-bitexact）很容易被拿去冒充 R53 的 D1，
必须先写死：

| | conformance P0-stream-bitexact | **R53 D1** |
|---|---|---|
| 对照臂 | psi 谱核 **FFT 因果卷积** ↔ 二阶 **IIR 递推**（同一 mixer 的两种形式） | NumPy **稠密 Toeplitz** `einsum` ↔ `stream_step` |
| 判据 | `max\|Δ\| < 4e-5`（**容差**） | `tobytes()` **逐位** |
| 结果 | 本轮独立重算 `2.15e-6` → **通过** | **False**（15 组合全负面，34–17377 ULP） |
| 关系 | **不同实体、不同判据** | **不因本轮改变** |

- **不把第 2 项的容差通过说成 D1 已修复或逐位一致**；该容差通过**不构成 D1 修复**（S23）；
- 同理，第 3 项的 NumPy IIR 逐位与 R54 锚定的
  **`sc_chunked_iir_scan` 内部分块 vs 整段**字节级一致，
  也是**两个独立证据**，不互相替代；
- 第 4/6/8/9 项的「独立重算」是**判据语义重算**，不是调用
  `TorchHostOps` / `CtypesBackendAdapter` 的宿主算子。

## 4 真未覆盖项（不假跑、不伪装）

| 项 | 状态 | 原因 |
|---|---|---|
| `run_conformance(load_backend(…))` 函数入口 | **BLOCKED** | 顶层 `import torch`；R54 原判不变 |
| `backend_bridge.load_backend` 完整链 | **BLOCKED** | `CtypesBackendAdapter` 全用 torch；`ctypes.CDLL` 直连 dlopen 已真跑但不等于完整链 |
| P0-bf16-accum | **BLOCKED** | 无 bfloat16 dtype；不用位截断自造 oracle |
| G8-c cuda/hip_dcu 设备二进制 | **BLOCKED** | 实测 `nvcc: NO` / `hipcc: NO`；契约自标 `local_verifiable: False` |
| `-ffp-contract=off` 适用范围 | **仅 CPU 参考编译** | nvcc/hipcc 的 FMA 收缩与归约顺序未验 |
| D1 双形式逐位 | **STILL_FALSE** | 见 §3 |

## 5 独立验证器部署（延续 R51 已达成能力）

`scripts/g8c_verifier_entry.py` 起**独立 OS 子进程**，只加载标准库 +
NumPy + ctypes，**不加载**探针 / 审计 / 改进器等被验证对象；
从 witness（规格、seed、chunk 切分、期望 9 项名、期望 8/1 分层）
独立重算关键判据，不接收自报 verdict。

witness 字段白名单 + 污染负例见 §6。本轮特别加三条：
- **`run_conformance_called: true` 必须 REJECT**（禁止把独立重算冒充函数入口）；
- **`g8_cleared: true` / `d1_repaired: true` 必须 REJECT**（S22/S23）；
- **把 `bf16` 项改成 `PASS` 必须 REJECT**（禁止假跑 bf16）。

## 6 污染负例（V1–V6，全部可证伪）

| # | 注入 | 期望 |
|---|---|---|
| V1 | 篡改 seed / L / chunk 切分 / 9 项名（含重算 checksum） | `REJECT` |
| V2 | 注入 `confidence` / `score` / `verdict` / 权重字节 | `REJECT` |
| V3 | **`run_conformance_called:true`** | `REJECT` |
| V4 | **`g8_cleared:true` / `d1_repaired:true` / `device_verified`** | `REJECT` |
| V5 | **`bf16_item_passed:true`**（假跑 bf16） | `REJECT` |
| V6 | 判定器自身：`-0.0`、1 ULP、shape、dtype、NaN 五负例 + 报告层谎报 | 全部被抓 |

## 7 声明口径对齐（延续 R52 §14.5 / R53 §13.4 / R54 §14.4）

外部页面快照两份页面：上游 `MiniCPM5-1B-TS2SC`（v10.3 SCOPED
DELIVERY，219/219 COPY bit-identical）与 SimplCore 旧快照
（HEAD `00bac40`, Dec 3）。按 **S10**，上游 1B 权重与文档
**仍不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。

四条「自进化」线（SE1–SE5/CT7(c) 有限过程、R50–R51 RSI-like 有界二阶、
R52 M3 数值规格、R53 G8-a 参考层状态一致性）互不冒充；
R54 是口径纠偏、R55 是判据分层，**两者都不是新的能力线**。
既有 `paper/reports/*` 与 `docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

## 8 不改什么（治理⑦）

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、R54 治理⑥、S1–S21 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`simplcore/csrc/sc_ref_backend.c`、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` 的 V1/V2/V3、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`g8b_claim_audit.py`、`endogenous_probe.py`、`docs/REF_BACKEND.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重 **一行不改**。
R49–R54 六份分层报告 **不改写结论**，R55 是第七份。

本轮既有脚本**仅改 2 个**：`scripts/validate_backend.py`（V21 聚合）
与 `scripts/build_backend.sh`（计数），与 R52/R53/R54 同口径。

## 9 判定分层（不因本轮翻案）

| | R54 | **R55** |
|---|---|---|
| `run_conformance` 函数入口 | BLOCKED | **仍 BLOCKED（不变）** |
| 9 项判据语义本地独立重算 | 未登记 | **8 项通过 / 1 项 BLOCKED（分层补登记）** |
| G8-c 设备二进制 | BLOCKED | **仍 BLOCKED** |
| G8-a / G8-b | PARTIAL / ACHIEVED | **不变** |
| `g8_cleared` | false | **仍 false** |
| D1 双形式逐位 | False | **仍 False** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S21 **一字不改**。
新增 **S22 / S23**（见 §17.7）。本轮是**判据分层**，
不是能力变强、不是递归加速、不是开放世界反馈。


---

## 10 R55 实测数值登记（契约 §2 口径下的原始结果）

```
环境                : torch NO / ml_dtypes NO / nvcc NO / hipcc NO
                     gcc 11.4.0 / numpy YES / ctypes YES
真编译              : cc -std=c99 -O2 -ffp-contract=off -fPIC -shared
                     simplcore/csrc/sc_ref_backend.c -> .so
                     （不 import conformance_runner / backend_bridge）
输入规格            : NumPy default_rng(2026) 固定 seed
                     dual-form B=2 L=512 D=16 M=8 K=4 chunk=128
                     chunked-carry B=2 L=64 D=8 M=4 切分[7,9,11,13,24]
                     frozen-mask n=4096 / shard n=1024
                     serialize 5 张量 / rollback half=32
                     —— 不是既有默认 L=4096 / torch.Generator profile

9 项判据语义独立重算:
  1 P0-backend-conformance   PASS  16 op / 14 ABI / 15 符号 / ABI v1 / 5 冒烟
  2 P0-stream-bitexact       PASS  max|Δ|=2.1457672119140625e-06 < 4e-5（容差）
                                   max_rel=1.6889e-06  ★ >0 即非逐位
  3 P0-chunked-carry         PASS  y/终态 0 ULP，5 切分（另锚定既有 C 证据）
  4 P0-frozen-mask           PASS  真 C 内核 rc=0，冻结位逐位，
                                   可训位 max|Δ|=2.384e-07 allclose
  5 P0-bf16-accum            BLOCKED  无 bfloat16 dtype，不自造位截断
  6 P0-shard-2way            PASS  2 路逐位 / 4 路 4.768e-07 容差内
  7 P0-no-attention          PASS  ast 19 方法，禁止名命中 []
  8 C-stream-serialize       PASS  5 张量逐位，blob 910 B
  9 C-rollback               PASS  尾段 0 ULP

汇总: n_independent_recompute_pass = 8
      n_anchored_existing         = 1
      n_blocked                   = 1
      nine_item_conformance_achieved = false
      run_conformance_entry_called   = false

三层: L1 函数入口 BLOCKED（R54 原判不变）
      L2 判据语义 8/9 本地独立重算
      L3 设备二进制 BLOCKED（nvcc/hipcc 实测缺失）

g8.g8a_cpu_ref_numeric     = PARTIAL
g8.g8b_cpu_ref_compile     = ACHIEVED
g8.g8c_device_binary       = BLOCKED
g8.conformance_9_items     = FUNCTION_ENTRY_BLOCKED /
                             JUDGMENT_SEMANTICS_8_OF_9_LOCAL
g8.g8_cleared              = false
g8.status                  = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED
boundaries.d1_dual_form_bitwise = STILL_FALSE
strict_rsi                 = NOT_ACHIEVED
```

独立子进程 `probe_module_loaded=false` / `torch_imported=false`，
重算 8/9 分层与 dual-form `2.15e-6` 逐项一致；
**15/15 污染负例 `REJECT`**，其中专挡
`-ffp-contract=off` 被去掉、`run_conformance_called:true`、
`g8_cleared:true`、`d1_repaired:true`、`bf16_item_passed:true`；
报告层谎报「9 项达成 / 入口已调 / G8 销账 / D1 修复」全被检出。

报告 `docs/G8C_CONFORMANCE_SPLIT_VALIDATION.json` 固定写
`g8.g8_cleared: false`、`g8.d1_dual_form_bitwise: false`、
`strict_rsi.status: NOT_ACHIEVED`、
`g8.g3_1b_status: STILL_BLOCKED`。

**不销账**：L1 函数入口 / bf16 项 / G8-c / `load_backend` 完整链 /
G1–G7 / M3 1B 目标机仍 BLOCKED；真实任务收益仍无。
