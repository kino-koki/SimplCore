# M3 契约：本仓自研主干 logits 逐位 oracle（R52）

> **【主干收敛注记 · 2026-12-15】本文为历史设计 / 契约 / 前哨 / 收口报告，
> 正文数字与结论逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` /
> ``sgc-h``（另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` /
> ``sgc-bind`` / ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK /
> ``path_gate`` 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``
> （兼容层按要求直接删除）。唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 本文件**先于** `simplcore/core/memory/self_backbone_oracle.py`、
> `scripts/oracle_verifier_entry.py` 落盘，沿用 R46/R50/R51
> 「先契约后写码」范式。对应 `docs/SELF_RESEARCH_PATH.md` §7 自己登记的
> 第一件实证债 **M3**。

## 0 先认账：上一轮把 M3 判成「沙盒 BLOCKED」是框架前提错了

R48 写「M3 须目标机，`torch`/`transformers`/`safetensors` 四项全缺、
磁盘 0.42 GiB < 2.013 GiB」—— 那个判断针对的是**上游 1B attention
teacher 权重**（G3 协议）。但 M3 的定义是「用 **SimplCore 自己**的
主干跑 logits 逐位 oracle，不借上游 1B」。换成本仓主干后，那两个理由
**都不成立**：

| | G3（上游 1B） | **M3（本仓自研主干）** |
|---|---|---|
| 权重 | `MiniCPM5-1B-TS2SC` 2.013 GiB | **不需要**，本仓 `numpy_lm.py` 自带随机初始化规格 |
| 运行时 | torch + transformers + safetensors | **NumPy fp64**（沙盒实测可用） |
| 架构 | attention teacher（96 `self_attn` 张量） | **无注意力** SGC / SRFN 主干（本仓自己） |
| 沙盒状态 | BLOCKED | **可跑** |

实测环境：`torch=NO`、`transformers=NO`、`safetensors=NO`、
**`numpy=YES`、`scipy=YES`**。`numpy_lm.SimplCoreV7` 是纯 NumPy fp64、
无 `N×N` attention、无 KV cache、带稠密 Toeplitz ↔ O(1) streaming
双形式 —— 正是本仓**冻结数值规格**的最小可跑形态。
所以 M3 的沙盒可做部分**本轮真跑**，不再挂「须目标机」。

## 1 三层证据（不互相冒充，延续 R48 口径）

| | 证据 | 本轮状态 |
|---|---|---|
| **E1** | 上游权重 COPY 一致 | R49 已剔除（S10），不进自研链 |
| **E2** | 结构律 / 整数域代数自洽 | R49 已做，不是 logits |
| **E3a** | **本仓主干 fp64 logits 确定性逐位** | **本轮真跑** |
| **E3b** | **稠密 Toeplitz ↔ O(1) streaming 双形式逐位** | **本轮真跑：不成立（真负面结果）** |
| **E3c** | **SGC 分支 gate 关闭 → 零贡献结构律逐位** | **本轮真跑** |
| **E4** | 1B 权重 / 目标机 torch / 真实任务收益 | **仍 BLOCKED / UNVERIFIED** |

**E3 的三个子项必须分开报**：两个成立、一个不成立。不许只报绿的。

## 2 实测口径（先写死，避免事后挑数字）

- logits = `xf @ E.T`（`SimplCoreV7.forward` 的 softmax 之前），
  **fp64**、shape `(B, L, V)`；
- 逐位判定 = `np.ascontiguousarray(a).tobytes()` 全字节相等，
  **不用** `np.array_equal`（后者放过 `-0.0`）；
- 双形式偏差用**整数 ULP**（`view(np.int64)` 差的绝对值）报「最大 ULP /
  不等元素数」，同时报 `max_abs_err`；
- 双形式对照限定**第 0 层 SGC 输出**（与本仓
  `check_stream_equivalence()` 同口径），但判据从
  `max_rel_err < 1e-9` 收紧为**逐位**；
- 零贡献：独立第二实现 `forward_gate_off()` 令 `y = local`（不调用
  `_block_forward`），与主路径把 `alpha` 强制为 0 的结果逐位比对；
  并断言 gate 开/关 logits **确实不同**（防恒等假胜）。

## 3 ★ 预期并如实登记的真负面结果

`simplcore/core/backend/backend_contract.py` 原文要求
「**FFT↔IIR 双形式、分块状态携带、回滚逐位恢复**」一致性必须达标。
本仓 `check_stream_equivalence()` 用的是 `max_rel_err < 1e-9` 的**容差**
口径（实测 2.44e-16 判 `passed=True`），**不是逐位**。

在 fp64 NumPy 参考路径上，稠密 `einsum(..., optimize=True)` 与
`stream_step` 的求和顺序不同，**逐位不等**（实测最大 34 ULP / 150 个
不等元素 / `max_abs_err=8.88e-16`）。因此：

> **契约要求的「双形式逐位一致性」在本仓 fp64 参考路径上未达标。**

口径收窄（不夸大也不抹平）：
- 该契约针对的是 **bf16 计算 / fp32 累加**的设备后端（CUDA/HIP/DCU），
  NumPy fp64 只是**规格参考**，不能据此断言设备后端不达标；
- 但「逐位」这一要求本身在参考路径上不成立，须目标机在设备二进制上
  复跑确认 → 登记为新实证债 **G8**；
- **不把容差通过包装成逐位通过**（S9 同源口径）。

## 4 独立验证器部署（把 P2 真正用到新实证债上）

R51 的验证器只在验收脚本里离线演示，没有部署到实际判定路径。本轮
`scripts/oracle_verifier_entry.py` 起**独立 OS 子进程**，只加载本仓冻结
规格 `numpy_lm.py` + 标准库，从 `(config, tokens)` **独立重算** E3a/E3b/E3c，
不接收 oracle 的自报 verdict。witness 字段白名单 + 污染负例见 §5。

这不是新的「改进器隔离」（P2 已达成），是**把已达成的能力部署到 M3**，
因此不新增里程碑、不改 P1–P6 判定表。

## 5 污染负例（V1–V5，全部可证伪）

| # | 注入 | 期望 |
|---|---|---|
| V1 | 篡改 token / seed / 超参（含重算 checksum） | `REJECT` |
| V2 | 注入 `confidence` / `score` / `verdict` / 权重字节 | `REJECT` |
| V3 | 伪造 `logits` digest / ULP 数 | `REJECT` |
| V4 | 判定器自身：`-0.0`、1 ULP、shape、dtype、NaN 五负例 | 全部被抓 |
| V5 | 把「容差通过」写成「逐位通过」 | `REJECT`（S9） |

## 6 声明口径对齐（仓库自己最在意的治理点）

`paper/reports/claim_registry.md` 开篇：「这类稿件的失败模式几乎从不是
定理不够多，而是**声明体系互相打架**」。仓库既有
`docs/SMM_SGC_SELF_EVOLUTION.md` / `paper/reports/SMM_SGC_FUSION_THEORY.md`
已经有一条「自进化可证正结果」线：**SE1–SE5 / CT7(c)，在精确定义的
有限过程上，正交登记零串扰恒等式**；该文档自己写明「训练/实验全部
停止」「仍只有合成单跳任务（V=64, L=9）」「≥10M token 主实验全部未跑」。
`paper/reports/创世级架构路线图.md` 自评「C5 通过，C1 部分，
C2/C3/C4 未通过……现在不是创世级」。

R50/R51 的「RSI-like 有界二阶」是**另一条线**：改进机制（元规则）被
经验替换 + 独立验证器隔离，在 `GF(2**61-1)` 整数域合成探针上。
两者**互不冒充**：

| | SE1–SE5 / CT7(c) | R50/R51 RSI-like |
|---|---|---|
| 对象 | SGC 码本内的正交登记 | 元规则 / policy 选择 |
| 结论 | 有限过程上检索准确率恒等于登记比例 | 改进机制成为可写状态 |
| 证据 | 代数恒等式 + 27/27 守恒 | 独立重放 + 子进程验证器 |
| 真实任务收益 | 文档自认未跑 | **同样未跑** |
| 严格 RSI | 未声称 | `NOT_ACHIEVED` |

本轮 M3 的 E3 是**第三条线**（主干 logits 数值规格），也不冒充前两条。
三份口径登记进 `docs/SELF_RESEARCH_PATH.md` §12，不改写任何既有文档。

## 7 不改什么（治理④）

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、R51 治理③、
S1–S15 **逐字不变**。`numpy_lm.py`、`sgc.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`endogenous_probe.py`、注意力文件、主干更新律、模型权重 **一行不改**。
既有 `paper/reports/*` 与 `docs/SMM_SGC_SELF_EVOLUTION.md` **一行不改**。
本轮只新增外挂 oracle 工具与审计脚本。

## 8 判定分层（不因本轮翻案）

| | R51 | **R52** |
|---|---|---|
| M3 沙盒可做部分 | 未做 | **已真跑**（E3a ✔ / E3b ✘ / E3c ✔） |
| M3 1B / 目标机 / 设备二进制 | BLOCKED | **仍 BLOCKED（G8 新增）** |
| 真实任务收益 | 无 | **仍无** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S15 **一字不改**。
新增 S16/S17（见 §14）。M3 跑出的是**数值规格证据**，不是能力变强、
不是递归加速、不是开放世界反馈；P3–P6 四项定义性不成立仍原样。

## 9 外部页面快照仓库快照（如实说明）

外部页面快照 SimplCore 页面 HEAD 是 `00bac40`（Dec 3, 2026），实时 `main`
已是 `b911506` 之后的提交；页面里列的 `SMM_SGC_SELF_EVOLUTION.md`、
`SMM_SGC_FUSION_THEORY.md`、`创世级架构路线图.md`、`claim_registry.md`、
`GOVERNANCE_SUMMARY.md`、`ARCH_FINAL_REPORT.md` 在**当前 main 的
`paper/reports/` 与 `docs/`** 下（不在根目录）—— 本轮已逐一读原文核对，
按实时 `main` 工作，不按旧页面推断。


---

## 10 R52 实测数值登记（契约 §2 口径下的原始结果）

```
config  = {V:32, d:16, R:2, K:3, n_layers:2, rho:0.90, seed:7}
tokens  = (2, 8) 固定合成序列
logits  = fp64 (2, 8, 32)，softmax 之前

E3a  两次 forward tobytes() 逐位一致 = True   digest dd333ac15fac14d6…
E3b  第 0 层 dense vs stream:
      bitwise = False
      max_ulp = 34, n_unequal = 150 / 256
      max_abs_err = 8.881784197001252e-16
      max_rel_err = 2.439e-16  → 容差口径 passed=True
      state_bytes = 2048（与 L 无关）
E3c  a=[0.0, 0.0], 两层 y==local 逐位 True
      独立第二实现 vs 主路径 logits 逐位 True
      gate 开/关 Δmax = 1.0134（非恒等假胜）
all_bitwise（三项真值合取）= False
```

独立子进程重算逐项一致；9/9 污染负例 `REJECT`；判定器五负例
（`-0.0` / 1 ULP / shape / dtype / NaN）全被抓。
报告 `docs/SELF_BACKBONE_ORACLE_VALIDATION.json` 固定写
`m3.e3b_dual_form_bitwise: false`、`m3.negative_result_registered: true`、
`strict_rsi.status: NOT_ACHIEVED`、`m3.g3_1b_status: STILL_BLOCKED`。

**不销账**：G8（设备二进制 bf16/fp32 逐位复跑）未做；
G3 1B 权重 oracle 仍 `BLOCKED`；真实任务收益仍无。
