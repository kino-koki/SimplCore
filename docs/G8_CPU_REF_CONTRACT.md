# G8 拆分契约：cpu_ref 数值规格层沙盒真跑（R53）

> 本文件**先于** `simplcore/core/memory/g8_cpu_ref_probe.py`、
> `scripts/g8_verifier_entry.py` 落盘，沿用 R46/R50/R51/R52
> 「先契约后写码」范式。对应 `docs/SELF_RESEARCH_PATH.md` §12.6
> 自己登记的下一件实证债 **G8**。

## 0 先认账：R52 把整个 G8 挂「须目标机」是口径过宽

R52 §14.3 写「G8：须目标机在设备二进制上复跑 FFT↔IIR 逐位一致性
（bf16/fp32）」。但 `simplcore/core/backend/backend_contract.py` 的
`backend_acceptance_plan()` **自己**把 `cpu_ref` 标成：

```
backend_kind="cpu_ref"  ->  {"local_verifiable": True,
    "checks": base + ["-ffp-contract=off 编译",
                      "5 算子 ctypes 数值冒烟",
                      "scripts/validate_backend.py 全绿"],
    "device_only": []}
```

其中 `base` 第四项原文是
**「FFT↔IIR 双形式、分块状态携带、回滚逐位恢复」**。
也就是说：契约把「双形式 / 分块携带 / 回滚」三项列进了
**`local_verifiable: True` 的 cpu_ref 清单**，而 `cuda` / `hip_dcu`
才标 `local_verifiable: False` + `device_only` 非空。

R52 只测了第一项（双形式逐位，得真负面），却把**整条 G8** 挂到
「须目标机设备二进制」。本轮收窄：G8 拆成三段，
**其中 cpu_ref 的数值规格层本轮沙盒真跑**。

## 1 G8 三段拆分（不销账）

| 段 | 内容 | 本轮状态 |
|---|---|---|
| **G8-a** | cpu_ref **数值规格层**：双形式 / 分块状态携带 / 回滚逐位恢复 | **已真跑 → PARTIAL**（D2/D3 成立、D1 真负面） |
| **G8-b** | cpu_ref **编译层**：`-ffp-contract=off` 编译 + 5 算子 ctypes 冒烟 | **仍 BLOCKED**：`csrc/sc_ref_backend.c` 沙盒不存在 |
| **G8-c** | **设备二进制** cuda / hip_dcu：nvcc/hipcc 编译、PTX/HSACO、warp/wavefront 归约、9 项 conformance_runner | **仍 BLOCKED**：契约自己 `local_verifiable: False` |

**G8 整体仍不销账。** 本轮做的是「把一条模糊的『须目标机』拆成
可证伪的三段，真跑其中本地可验的一段」，不是把 G8 补完。

## 2 三项实测口径（先写死，避免事后挑数字）

固定规格沿用 R52：`V=32, d=16, R=2, K=3, n_layers=2, rho=0.90, seed=7`，
tokens 为 `(2, 8)` 固定合成序列，fp64。判定一律
`np.ascontiguousarray(a).tobytes()` 全字节相等，ULP 用 `view(np.int64)`
整数位型差。

对照对象限于**第 0 层 SGC 分支**（与 R52 `dense_vs_stream` 同口径）：

| # | 判据 | 对照臂 |
|---|---|---|
| **D1** | FFT↔IIR 双形式逐位 | 稠密 `einsum(C,k,v,optimize=True)` + `einsum(S,q,optimize=True)` ↔ `stream_step` 逐步递推 |
| **D2** | **分块状态携带逐位** | 整段 `stream_step` ↔ 在多个边界把 `S` 做 `copy()` 快照/恢复后继续；比 y 序列 + 最终状态 |
| **D3** | **回滚逐位恢复** | 从 t=cut 的状态快照重放尾段 ↔ 直接跑尾段；比 y 尾段 + 最终状态 |

- D2 在 4 种切分（`{2}`、`{3,6}`、`{1,3,5,7}`、逐点）上复核；
- D3 在 5 个回滚点（t=1,3,5,6,7）上复核；
- **D1 在 5 seed × 3 rho = 15 组合**上复核，报 ULP 范围而非单一常数；
- 恒真对照：同一段代码同序跑两次逐位一致 → 显式标
  `health_gate_informative: false`，**不提供区分力**（延续 R51/R52 口径）。

## 3 预期并如实登记的结论

### 3.1 D2 / D3 是真·正面结果（跨路径，非恒真）

分块携带与回滚走的是**不同执行路径**（快照/恢复 vs 一气跑完），
不是同一段代码自比较。实测 0 ULP、含最终状态逐位一致。
但这是**本仓 NumPy fp64 参考层**的结论，
**不能推出** CUDA/HIP/DCU 设备二进制达标（G8-c 仍开）。

### 3.2 D1 仍是真负面，且归因显示「不是换求和顺序能修」

R52 报 34 ULP（seed=7/rho=0.9）。本轮 15 组合复核：
**全为 `False`，ULP 范围 34–17377** —— 34 只是特定配置的实测值，
**不是普适常数**，不得当固定数字引用。

归因（逐层拆开）：
- `einsum(..., optimize=True)` vs `optimize=False` 在**同一输入**下
  S 层就有 1152 ULP 差、ys 层 23 ULP —— BLAS/einsum 路径选择本身
  已是偏差源；
- `rho**(t-u)` 预计算幂 vs `rho*S` 递归加权，在 S 层另有 1664 ULP 差；
- 构造「同序规范候选」（pow 展开按 u 升序 + 无 optimize einsum）
  与流式仍差 **45 ULP / 99 元素** —— **候选失败，如实登记**
  （早期手算稿写 34/154，以本模块实测为准，此处一并更正）。

所以偏差是**多条浮点运算路径的组合差异**，不是单一求和顺序问题。
这对设备后端反而更不利：不同 arch 的归约顺序、FMA 收缩策略
（`-ffp-contract=off` 正是为此）会再引入一层。
**不把「容差通过」或「D2/D3 通过」包装成 D1 逐位通过**（S9/S17）。

### 3.3 cpu_ref 编译层仍缺件

`docs/REF_BACKEND.md` 在，但 `csrc/sc_ref_backend.c` 在当前 main
**不存在**，故 `-ffp-contract=off` 编译与 5 算子 ctypes 冒烟本轮做不了。
如实登记为 G8-b，不假跑、不伪造二进制。

## 4 独立验证器部署（延续 R51 已达成能力）

`scripts/g8_verifier_entry.py` 起**独立 OS 子进程**，只加载本仓冻结规格
`numpy_lm.py` + 标准库，`probe_module_loaded=false`，从
`(config, tokens, boundaries, rollback_points)` **独立重算** D1/D2/D3，
不接收任何自报 verdict。witness 字段白名单 + 污染负例见 §5。
本轮特别加一条：**把 D2/D3 的绿包装成「G8 已销账」必须被检出**。

## 5 污染负例（V1–V5，全部可证伪）

| # | 注入 | 期望 |
|---|---|---|
| V1 | 篡改 token / seed / rho / boundaries / 回滚点（含重算 checksum） | `REJECT` |
| V2 | 注入 `confidence` / `score` / `verdict` / 权重字节 | `REJECT` |
| V3 | 注入 `g8_cleared: true` / `device_verified` 自报结论 | `REJECT` |
| V4 | 判定器自身：`-0.0`、1 ULP、shape、dtype、NaN 五负例 | 全部被抓 |
| V5 | 把 D1 的 `False` 谎报为 `True`、或把 34 ULP 当普适常数 | `REJECT`（S9/S19） |

## 6 声明口径对齐（延续 R52 §14.5）

外部页面快照两份仓库页面：上游 `MiniCPM5-1B-TS2SC`（v10.3 SCOPED
DELIVERY，219/219 COPY bit-identical）与 SimplCore 旧快照
（HEAD `00bac40`, Dec 3）。按 R49 的 **S10**，上游 1B 权重与文档
**仍不进自研证据链**；本轮全链零 `safetensors` / 零 `self_attn` /
零上游仓库名引用。三条「自进化」线（SE1–SE5 / RSI-like / M3
数值规格）互不冒充，R52 §14.5 已登记，本轮不改写。

## 7 不改什么（治理⑤）

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
R52 治理④、S1–S17 **逐字不变**。`numpy_lm.py`、
`backend_contract.py`、`sgc.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`endogenous_probe.py`、
`paper/reports/*`、`docs/SMM_SGC_SELF_EVOLUTION.md`、
注意力文件、主干更新律、模型权重 **一行不改**。
既有 `docs/SELF_BACKBONE_ORACLE_VALIDATION.json` 等四份分层报告
**不改写结论**，R53 是第五份。

## 8 判定分层（不因本轮翻案）

| | R52 | **R53** |
|---|---|---|
| G8 cpu_ref 数值规格层 | 未测 | **已真跑：D2/D3 ✔、D1 ✘（PARTIAL）** |
| G8 cpu_ref 编译层 / 设备二进制 | BLOCKED | **仍 BLOCKED（G8-b / G8-c）** |
| G1–G7 / M3 1B 目标机 | BLOCKED | **仍 BLOCKED** |
| 真实任务收益 | 无 | **仍无** |
| P1 / P2 | 已补齐 | 不变 |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S17 **一字不改**。
新增 S18/S19（见 §15.7）。本轮跑出的是**参考层数值规格证据**，
不是能力变强、不是递归加速、不是开放世界反馈。


---

## 9 R53 实测数值登记（契约 §2 口径下的原始结果）

```
config  = {V:32, d:16, R:2, K:3, n_layers:2, rho:0.90, seed:7}
tokens  = (2, 8) 固定合成序列；fp64；第 0 层 SGC 分支
判定    = tobytes() 全字节；ULP = view(int64) 整数位型差

D1  dense(optimize=True) vs stream_step:
      bitwise = False
      max_ulp = 34, n_unequal = 150 / 256
      max_rel_err = 2.439e-16 → 容差口径 passed=True
D1 归因:
      einsum opt vs noopt, S 层      = 1152 ULP / 675 元素
      ys 层 opt vs noopt（同 S）    = 23 ULP
      pow 展开 vs 递归加权, S 层    = 1664 ULP / 701 元素
      ★ 同序规范候选 vs 流式        = 45 ULP / 99 元素 → 候选失败
D1 15 组合 sweep (seed 0/1/7/13/42 × rho 0.7/0.9/0.95):
      全为 False；ULP 范围 34 – 17377（34 不是普适常数）

D2  分块状态携带（4 切分 {2}/{3,6}/{1,3,5,7}/逐点）:
      y 序列 + 最终状态全部 bitwise=True，0 ULP
D3  回滚逐位恢复（t=1,3,5,6,7）:
      尾段 + 最终状态全部 bitwise=True，0 ULP
恒真对照（同段代码跑两次）= True，但 health_gate_informative=false

g8.status = PARTIAL_CPU_REF_ONLY
g8.g8_cleared = false
g8.g8b_cpu_ref_compile = BLOCKED   # csrc/sc_ref_backend.c 不存在
g8.g8c_device_binary   = BLOCKED   # 契约自标 local_verifiable=False
```

独立子进程重算逐项一致；**11/11 污染负例 `REJECT`**
（含 `g8_cleared:true` 与 `bitwise_override`）；报告层谎报
「D1 翻绿 / G8 销账 / ACHIEVED」全被检出。
报告 `docs/G8_CPU_REF_VALIDATION.json` 固定写
`g8.status: PARTIAL_CPU_REF_ONLY`、`g8.g8_cleared: false`、
`strict_rsi.status: NOT_ACHIEVED`、`g8.g3_1b_status: STILL_BLOCKED`。

**不销账**：G8-b / G8-c / G1–G7 / M3 1B 目标机仍 BLOCKED；
真实任务收益仍无；bf16 计算 / fp32 累加的设备路径未模拟。
