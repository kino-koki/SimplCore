# R54 契约：G8-b 声明纠偏（不是新能力，是一次自查修复）

> 本文件**先于** `scripts/g8b_claim_audit.py`、
> `scripts/g8b_verifier_entry.py`、`scripts/validate_g8b_claim.py`
> 落盘，沿用 R46/R50–R53「先契约后写码」范式。
> 对应 `docs/SELF_RESEARCH_PATH.md` §13.6 自己登记的下一件 **G8-b**。

## 0 ★ 核心：上一轮制造了一个「声明体系互相打架」

`paper/reports/claim_registry.md` 开篇原文：

> 这类稿件的失败模式几乎从不是「定理不够多」，而是**声明体系互相打架**。
> 本文件是 Phase 1 的唯一出口。

R53 恰恰在这里翻车了。§15.2 / §13.2 / `G8_CPU_REF_CONTRACT.md` /
`CHANGELOG` R53 段一致写：

> **G8-b 仍 BLOCKED**：`csrc/sc_ref_backend.c` 当前 main 不存在

**这是错的，且与仓库既有事实直接冲突。**

### 0.1 根因一：路径写错

真实文件是 **`simplcore/csrc/sc_ref_backend.c`**（实测 24656 B，
一直在实时 main 上），不是 `csrc/sc_ref_backend.c`。
R53 的 V19 D 组断言用了错误路径做 `Path.exists()`：

```
★ cpu_ref 编译层仍 BLOCKED：csrc/sc_ref_backend.c 不存在   → PASS
```

那是**错误路径下的假阴性**，却以 `ok=True` 进了报告。
`docs/REF_BACKEND.md` 开头写的就是 `simplcore/csrc/sc_ref_backend.c`，
R53 读了这份文档却没核对路径。

### 0.2 根因二：没读仓库自己的既有证据

R53 只看了 `backend_acceptance_plan()` 里那句「5 算子 ctypes 冒烟」，
没往下读。实际上 **G8-b 早已在主链里真跑且全绿**：

| 既有证据 | 内容 | 实测 |
|---|---|---|
| `build_backend.sh` cpu 分支 | 每轮 `BACKEND=cpu` 真编译：`cc -std=c99 -O2 -ffp-contract=off -fPIC -shared` | 本轮复核编译 OK，20664 B `.so` |
| `build_ref_backend.sh` | `-std=c99 -O2 -ffp-contract=off -fvisibility=hidden -Wall -Wextra -shared -fPIC` | 本轮真跑 OK，导出全部 `sc_*` |
| `validate_backend.py` **V1** | docstring 原文「CPU 参考后端真编译（-ffp-contract=off，契约 P0-chunked-carry 硬要求）」 | 主链既有 |
| `validate_backend.py` **V2** | dlopen + ABI v1 + **14 个设备内核符号全命中** | 本轮复核 14/14、ABI=1 |
| `validate_backend.py` **V3** | **5 个算子的真 ctypes 编组数值冒烟**（指针/shape/dtype/输出回填全真路径） | 主链既有 |
| `scripts/test_ref_backend.py` | **16 项数值自测 + 1 项 ABI 版本核对**（共 17 个 `[PASS]`），数值覆盖**全部 14 个 ABI 键**（不止 5 个） | 本轮真跑 **17/17 全 PASS**，worst_rel ~1e-7 |
| `test_ref_backend.py` 两项硬检查 | **chunked-carry 字节级一致**、**冻结位逐位=True** | 16 项里全 PASS |

也就是说：R53 把「已经在做、且做得比自己描述更全」的一段挂成了
BLOCKED。**G8-b 是既有 ACHIEVED，不是待补的债。**

## 1 纠偏后的 G8 状态（不改 R53 原文，追加 §16 作废声明）

| 段 | R53 声明 | **R54 纠偏** |
|---|---|---|
| G8-a cpu_ref 数值规格层 | PARTIAL（D1 真负面 / D2 D3 ✔） | **不变** |
| **G8-b cpu_ref 编译层** | **BLOCKED（错）** | **ACHIEVED（既有证据，非本轮新增能力）** |
| G8-c cuda/hip_dcu 设备二进制 | BLOCKED | **仍 BLOCKED（真）** |
| 16 项自测覆盖 | 未登记 | **全 14 ABI 键 + chunked-carry 字节级 + 冻结位逐位** |
| 5 算子 ctypes 冒烟 | 未登记 | **V3 既有，主链每轮真跑** |
| 9 项 conformance_runner | 未登记 | **BLOCKED（真：`conformance_runner.py` `import torch`）** |
| `backend_bridge.load_backend` 完整链 | 未登记 | **BLOCKED（真：`backend_bridge.py` `import torch`）** |

**`g8_cleared` 仍为 `false`**，三条理由一条未动：
1. **D1 双形式逐位仍不成立**（R53 15 组合全负面，34–17377 ULP）；
2. G8-c 设备二进制须目标机（`backend_contract.py` 自标
   `local_verifiable: False`）；
3. 9 项 conformance / `load_backend` 完整链须装 torch 的目标机。

## 2 ★ 口径边界（防止拿 G8-b 的绿去修 D1）

- `test_ref_backend.py` 的 16 项数值自测**绝大多数是容差口径**
  （`worst_rel` 3.79e-08 ~ 8.85e-08，判据远松于逐位），
  只有 **chunked-carry 字节级一致**与**冻结位逐位=True**是逐位项；
- C 后端的「chunked-carry 字节级一致」是
  **`sc_chunked_iir_scan` 分块 vs 整段**在 C 内核内部的对照，
  与 R53 的 **D1（NumPy 稠密 Toeplitz ↔ stream_step 双形式）**
  是**不同实体、不同路径** —— **不构成 D1 修复**；
- `-ffp-contract=off` 只约束 **CPU 参考编译**；nvcc/hipcc 的
  FMA 收缩与归约顺序**未验**；
- **不把「17/17 全绿」「G8-b ACHIEVED」「主链通过数增加」表述成
  「G8 已销账 / D1 已修复 / backend_contract 全达标 / 设备后端已验」**（S20）；
- **不把容差 ~1e-7 表述成逐位一致**（S21，S9/S17 同源）。

## 3 本轮做什么 / 不做什么

**做**：一次**声明纠偏审计** —— 把既有证据显式锚定、把 R53 的错误
声明定位并追加作废、把真未覆盖项登记。**本轮不新增任何能力、
不新增里程碑、不改 P1–P6 判定表。**

**不做**：
- 不补写 C 源（它一直存在）；
- 不重写编译脚本 / 冒烟脚本（它们一直存在且全绿）；
- **不改 R53 的任何脚本与报告**（append-only + 历史可复跑）；
  冲突以 §16「冲突消解决议」显式登记，不偷偷抹掉；
- 不跑 9 项 conformance / `load_backend`（需 torch，沙盒为真 BLOCKED）；
- 不碰 G8-c（须目标机）。

## 4 独立验证器部署（延续 R51 已达成能力）

`scripts/g8b_verifier_entry.py` 起**独立 OS 子进程**，只加载标准库 +
NumPy + `ctypes`，**不加载**审计模块 / R53 探针 / 改进器等被验证对象；
从 witness（C 源 basename、编译 flags、期望 14 符号、5 算子清单）
**独立重编译 + dlopen + 跑 5 算子 ctypes 数值冒烟**，不接收自报 verdict。

witness 字段白名单 + 污染负例见 §5。本轮特别加两条：
- **去掉 `-ffp-contract=off` 必须 REJECT**（契约硬要求）；
- **`g8_cleared:true` / `d1_repaired:true` 必须 REJECT**（禁止拿编译层绿销账）。

## 5 污染负例（V1–V6，全部可证伪）

| # | 注入 | 期望 |
|---|---|---|
| V1 | 篡改 src / cflags / 符号清单 / 算子清单（含重算 checksum） | `REJECT` |
| V2 | 注入 `confidence` / `score` / `verdict` / 权重字节 | `REJECT` |
| V3 | **去掉 `-ffp-contract=off`** | `REJECT` |
| V4 | **`g8_cleared:true` / `d1_repaired:true` / `device_verified`** | `REJECT` |
| V5 | 判定器自身：`-0.0`、1 ULP、shape、dtype、NaN 五负例 | 全部被抓 |
| V6 | 报告层把「G8-b ACHIEVED」写成「G8 销账 / D1 已修复」 | 与独立重算不一致被检出 |

## 6 声明口径对齐（延续 R52 §14.5 / R53 §13.4）

外部页面快照两份页面：上游 `MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY）
与 SimplCore 旧快照（HEAD `00bac40`, Dec 3）。按 **S10**，
上游 1B 权重与文档**仍不进自研证据链**；本轮全链零
`safetensors` / 零 `self_attn` / 零上游仓库名引用。

四条「自进化」线（SE1–SE5/CT7(c) 有限过程、R50–R51 RSI-like 有界二阶、
R52 M3 数值规格、R53 G8-a 参考层状态一致性）互不冒充；
**R54 是第五份分层报告，但不是第五条能力线** —— 它是前四份的
口径纠偏与证据锚定。既有 `paper/reports/*` 与
`docs/SMM_SGC_SELF_EVOLUTION.md` **一行未改**。

## 7 不改什么（治理⑥）

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、R53 治理⑤、S1–S19 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`simplcore/csrc/sc_ref_backend.c`、
`build_backend.sh` cpu 分支语义、`build_ref_backend.sh`、
`test_ref_backend.py`、`validate_backend.py` 的 V1/V2/V3、
`sgc.py`、`smm.py`、`rsi_like_improver.py`、
`independent_verifier.py`、`self_backbone_oracle.py`、
`g8_cpu_ref_probe.py`、`endogenous_probe.py`、
`paper/reports/*`、注意力文件、主干更新律、模型权重 **一行不改**。
R49–R53 五份分层报告 **不改写结论**。

本轮既有脚本**仅改 2 个**：`scripts/validate_backend.py`（V20 聚合接入）
与 `scripts/build_backend.sh`（计数），与 R52/R53 同口径。
另有一个已知工具观察：`validate_backend.py --so <相对路径>` 会触发
`pathlib.relative_to` 异常 —— 本轮**不改它**（append-only），
审计脚本一律传绝对路径，并如实登记，不影响结论。

## 8 判定分层（不因本轮翻案）

| | R53 | **R54** |
|---|---|---|
| G8-b | BLOCKED（错） | **ACHIEVED（纠偏，既有证据）** |
| G8-a / G8-c / conformance 9 项 | PARTIAL / BLOCKED / 未登记 | **不变 / 仍 BLOCKED / 仍 BLOCKED** |
| `g8_cleared` | false | **仍 false** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S19 **一字不改**。
新增 **S20 / S21**（见 §16.7）。本轮是**声明纠偏**，
不是能力变强、不是递归加速、不是开放世界反馈。


---

## 10 R54 实测数值登记（契约 §2–§4 口径下的原始结果）

```
真实 C 源        = simplcore/csrc/sc_ref_backend.c  (24656 B，一直存在)
R53 错误路径     = csrc/sc_ref_backend.c            (确实不存在)
本轮真编译       = cc -std=c99 -O2 -ffp-contract=off -fPIC -shared
                   -> 20664 B .so，编译 OK
dlopen           = ABI v1，14/14 设备内核符号全命中，missing=[]
5 算子 ctypes    = emb_lookup / rmsnorm / gemm / swiglu / residual_add
                   max|Δ| = 4.77e-07 < 1e-5（容差，非逐位）
既有 test_ref_backend.py 真跑:
  17 个 [PASS] = 1 项 sc_abi_version==1 + 16 项数值自测
  worst_rel 范围 3.79e-08 ~ 1.07e-07（最大 1.07e-07）
  逐位项 2 个: chunked-carry 字节级一致 / 冻结位逐位=True
  n_fail = 0

真未覆盖（不假跑）:
  9 项 conformance_runner  = BLOCKED  (conformance_runner.py import torch)
  backend_bridge.load_backend 完整链 = BLOCKED (backend_bridge.py import torch)
  G8-c cuda/hip_dcu 设备二进制 = BLOCKED (契约自标 local_verifiable=False)
  -ffp-contract=off 仅 CPU 参考编译；nvcc/hipcc FMA 策略未验
  D1 双形式逐位 = STILL_FALSE（16 项自测不构成修复）

g8.g8a_cpu_ref_numeric   = PARTIAL
g8.g8b_cpu_ref_compile   = ACHIEVED（纠偏，既有证据、非新增能力）
g8.g8c_device_binary     = BLOCKED
g8.conformance_9_items   = BLOCKED
g8.g8_cleared            = false
g8.status                = PARTIAL_CPU_REF_WITH_COMPILE_ACHIEVED
strict_rsi               = NOT_ACHIEVED
```

独立子进程重算逐项一致；**12/12 污染负例 `REJECT`**，
其中三条专挡：去掉 `-ffp-contract=off`、`g8_cleared:true`、
`d1_repaired:true`；报告层谎报「G8 销账 / ACHIEVED / D1 已修复」
全被检出。报告 `docs/G8B_CLAIM_CORRECTION_VALIDATION.json`
固定写 `g8.g8_cleared: false`、`g8.d1_dual_form_bitwise: false`、
`strict_rsi.status: NOT_ACHIEVED`、`g8.g3_1b_status: STILL_BLOCKED`。

**不销账**：G8-a 部分达成、G8-c / conformance 9 项 /
`load_backend` 完整链仍 BLOCKED；G1–G7 / M3 1B 目标机仍 BLOCKED；
真实任务收益仍无。
