# R57 契约：L3 设备二进制判据分层（源码就绪度审计 + 目标机 runner 固化）

> **【主干收敛注记 · 2026-12-15】本文为历史交付 / 设计 / 审计台账，正文数字与结论
> 逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` / ``sgc-h``
> （另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` / ``sgc-bind`` /
> ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK / ``path_gate``
> 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``（兼容层按要求直接删除）。
> 唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``；本文"已落地 / 建议 /
> 本轮"等表述一律按**当时状态**读。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 本文件**先于** `scripts/r57_l3_readiness_probe.py`、
> `scripts/r57_l3_device_runner.py`、`scripts/r57_verifier_entry.py`、
> `scripts/validate_r57_l3.py` 四份交付脚本落盘，
> 沿用 R46/R50–R56「先契约后写码」范式。
> 对应 `docs/SELF_RESEARCH_PATH.md` §16.7 登记的下一件
> **L3 / G8-c：目标机 cuda/hip_dcu 设备二进制（nvcc/hipcc、PTX/HSACO、
> warp/wavefront 归约）+ 在设备内核上重跑 9 项集成跑批**。
> 本轮日期 2026-12-10（R56 及此前条目沿用 12-09 批次日期）。

## 0 ★ 本轮不是翻案，是把 L3 拆成「本地可判定」与「真 BLOCKED」

R56 把 L1 从 `BLOCKED` 推到 `ACHIEVED_CPU_REF`，靠的是**环境补齐**
（装上 CPU torch），**不是**设备能力变强。本轮接着往下走，先如实确认
当前环境：

```
nvcc : NO      hipcc : NO      gcc : YES      clang : NO
torch 2.15.0+cu132 / cuda_available=False / device=cpu
probe_backend() -> CPU_REF / compiler=cc / warp_hint=32
（evidence: 未探测到设备工具链，回退 fp32 CPU 参考后端）
```

因此 **L3 设备二进制真编译 + 设备实跑，本机物理上做不了**。
本轮不假跑、不伪造 PTX/HSACO、不把 host 模拟说成设备验收，
而是沿用 R55 已验证有效的范式，把 L3 **再分层**：

| 层 | R56 | **R57** |
|---|---|---|
| **L1** 函数入口 `run_conformance(load_backend(…))` | ACHIEVED_CPU_REF | **不变**（9/9 集成跑批，CPU 参考层） |
| **L2** 判据语义独立重算 | 8/9（R55 报告不改） | **不变** |
| **L3-a** 设备源码级就绪度 | 未登记 | **ACHIEVED_LOCAL**（静态审计 + host 模拟真编译/独立重算） |
| **L3-b** 设备二进制 nvcc/hipcc / PTX/HSACO / 设备内核上重跑 9 项 | BLOCKED | **仍 BLOCKED**（本机真 BLOCKED，不假跑） |
| `g8_cleared` | false | **仍 false** |

R49–R56 八份分层报告结论**一份不改**；R56 的
`integration_runner_9_of_9_pass: true` / `run_conformance_entry_called: true`
保持原样（append-only）。本轮是**新一层**，不是「当时判断错了」。

## 1 ★ 真跑的是什么：三类证据，互不替代

### 1.1 证据 A —— host 模拟**真编译 + 真执行**（不是设备代码）

`simplcore/csrc/device_runtime.h` 的纯 host 分支提供
`sc_block_reduce_host_sim(partial, ws)`：按 `__shfl_down` 语义双缓冲模拟
两级树归约，与设备版 `sc_block_reduce` **共用**
`SC_NWARPS` / `SC_WARP_FIRST_OFFSET` / `SC_WARP2_FIRST_OFFSET` 三个结构宏
（单一事实源 R2）。

本轮用 `g++` **真编译并运行**一个自包含 harness：
- 输入 256 个 fp32 partial（多组确定性 seed，覆盖正/负/大幅值）；
- 分别以 `ws=32`（CUDA warp）与 `ws=64`（DCU wavefront）调用
  `sc_block_reduce_host_sim`；
- 参考值由 harness **独立**用 `double` 串行累加全部 256 项得到
  （不复用头文件里的模拟逻辑）；
- 判据：两宽结果与独立 double 串行和的相对误差 ≤ `1e-4`，
  且 32 宽与 64 宽结果一致（同 seed、容差 `1e-4`）。

**这是 host 数值模拟的证据，不是设备二进制、不是 PTX/HSACO、
不是 warp/wavefront 归约在 GPU 上跑过**（S26）。

### 1.2 证据 B —— 纯 Python **独立重算**（不调用既有 V4 / 不 import torch）

既有主链 V4（`scripts/validate_backend.py`）已经做过
「32 宽与 64 宽 `sc_block_reduce` 数值等价」。本轮**不复用**它：
- 用 Python **自己实现**两级树归约（按 shuffle 语义，源 lane 越界返回
  自身当前值，逐轮双缓冲），不 include 头文件、不调用 V4、不 import torch；
- 与证据 A 的 C++ host 模拟输出**逐组比对**；
- 从头文件文本**解析**三个结构宏，断言
  `SC_NWARPS(32)=8` / `SC_NWARPS(64)=4` /
  `SC_WARP_FIRST_OFFSET(32)=16` / `SC_WARP_FIRST_OFFSET(64)=32` /
  `SC_WARP2_FIRST_OFFSET(32)=4` / `SC_WARP2_FIRST_OFFSET(64)=2`，
  并与独立重算用的结构参数一致。

两条证据**数值应一致**（同一数学），但**实现路径完全独立**：
A 是 g++ 编译既有头文件，B 是 Python 从零写归约。
这不构成「设备已验」，只构成「判据语义在无 GPU 环境下可独立重算」。

### 1.3 证据 C —— 设备源码级就绪度**静态审计**（本地可判定）

对 `simplcore/csrc/*_device.cu`、`device_runtime.h`、
`simplcore/core/backend/device_portability.py`、
`scripts/build_backend.sh`、`docs/BACKEND_PORTABILITY.md`
做纯文本静态判定：
- 可移植头是否含 `sc_warp_size()` / `sc_shfl_down_sync` / `sc_full_mask()`
  三件套，且 32/64 宽共用结构宏；
- 两个设备内核是否 `#include "device_runtime.h"`、含 `__global__`、
  调用 `sc_block_reduce`、且**无**硬编码 warp=32 残留
  （`& 31` / `>>5` / `offset=16` / `warp_buf[8]` 出现在注释里不算）；
- `device_portability.py` 的优先级是否
  `SIMPLCORE_BACKEND > DTK/DCU > CUDA > CPU_REF`，
  且 `warp_hint` 只给提示值、kernel 用运行时 `warpSize`；
- 构建脚本 `cuda|hip` 分支是否真打印 `SKIPPED_ON_HOST`、不假装编译成功；
- ABI v1 的 14 个 `sc_*` 符号是否仍与 CPU 参考后端一致。

**静态审计 ≠ 设备可编译 ≠ 设备可运行**（S26）。
审计若发现缺陷，**只登记不修**（治理⑨，见 §4）。

## 2 ★ 证据 D —— 目标机 runner：本机**真 BLOCKED**，不假跑

`scripts/r57_l3_device_runner.py` 是**交付给目标机**的验收入口，
本机运行必须返回 `BLOCKED` 且**不调用** `run_conformance`：

```
probe_backend() -> CPU_REF
  ├─ nvcc / hipcc 不在 PATH            → blocker
  ├─ 无设备 .so（cuda/hip 编译产物）   → blocker
  ├─ 无 PTX / HSACO 产物              → blocker
  ├─ torch.cuda.is_available()=False   → blocker
  └─ 静态审计的源码阻塞项（§4）        → blocker
==> verdict = BLOCKED（硬规则，零 conformance 调用、零自报通过）
```

在**目标机**上，同一脚本接受 `--so <device.so>`，做：
1. `symbol_report` 14/14 / ABI v1 / `load_backend` 完整链；
2. 从 `readelf` / `cuobjdump` / `hipobjdump` 核验 PTX 或 HSACO 段；
3. **在设备内核上**重跑 `run_conformance` 9 项（既有默认 profile
   `L=4096 / chunk=512`），并记录 9 项逐项布尔；
4. 与 R56 CPU 参考层 9/9 结果做**对齐检查**（同判据、不同实现）；
5. 只有全部满足才写 `DEVICE_VERIFIED`；
   否则保持 `BLOCKED` / `PARTIAL`，`g8_cleared` 恒 `false`。

本机报告固定
`device_binary_verified: false` / `l3b_status: BLOCKED` /
`nine_items_on_device: NOT_RUN` / `g8_cleared: false`。

## 3 字段口径（避免与 R55/R56 打架）

| 字段 | R56 | **R57** |
|---|---|---|
| `integration_runner_9_of_9_pass` | true（CPU 参考层） | **不变** |
| `run_conformance_entry_called` | true | **不变** |
| `bf16_item_pass` | true | **不变** |
| `l3a_source_readiness` | 未登记 | **`ACHIEVED_LOCAL`**（静态审计 + host 模拟） |
| `host_sim_32_64_equivalent` | 未登记 | **`true`**（≤1e-4，两种独立实现一致） |
| `device_binary_verified` | false | **仍 `false`** |
| `ptx_hsaco_present` | 未登记 | **`false`** |
| `nine_items_on_device` | 未登记 | **`NOT_RUN`** |
| `l3b_status` | 未登记 | **`BLOCKED`** |
| `full_conformance_including_device` | false | **仍 `false`** |
| `g8_cleared` | false | **仍 `false`** |
| `d1_dual_form_bitwise` | STILL_FALSE | **仍 `STILL_FALSE`** |
| `g3_1b_status` | STILL_BLOCKED | **仍 `STILL_BLOCKED`** |
| `strict_rsi` | NOT_ACHIEVED | **仍 `NOT_ACHIEVED`** |

R56 的「9/9 集成跑批」是 **CPU 参考层函数入口**；R57 的
「9 项在设备内核上重跑」是**另一个实体**，本机 `NOT_RUN`。
两者不互相替代、不互相销账（S25 继续有效）。

## 4 ★ 静态审计发现的源码阻塞项：只登记不修（治理⑨）

治理⑨要求**既有设备源码一行不改**（所有权属设备后端线；
且本机无 nvcc/hipcc，改了也无法编译验证，不能宣称「修好了」）。
审计如实登记以下阻塞项，全部计入 L3-b 的 `blocker` 清单：

1. **两个设备内核各有一处未定义标识符**：
   `mixer_stream_device.cu` 与 `srf_stream_device.cu` 的 phase-0
   RMSNorm 归约写成 `sc_sc_block_reduce(...)`，而头文件只导出
   `sc_block_reduce(...)`。同一文件其余 6 处调用均为正确拼写。
   这不是「设备已编译通过」能自证的小事：`.cu` 需
   `torch/extension.h` + nvcc/hipcc 才能编译，本机无法验证；
   登记为**目标机编译前置阻塞项**，不修、不假装通过。
2. **构建脚本设备源码名不一致**：
   `scripts/build_backend.sh` 的 `cuda|hip` 分支打印
   `simplcore/csrc/{mixer,srf}_stream_device.cpp`，而实际文件后缀是 `.cu`
   （CHANGELOG 已登记「改回 `.cu` 后缀 + 加载器 `endswith(".cu")` 守卫」）。
   打印命令与实际文件不符，登记为**目标机命令前置阻塞项**，不修。
3. **`cuda|hip` 分支只打印命令、不产出二进制**：
   脚本自身写明 `STATUS=SKIPPED_ON_HOST（不假装编译成功）`，
   这是**正确的诚实纪律**，本轮把它列为「必须在目标机补的缺口」，
   不视为缺陷、不修改。

上述 1/2 是**附带发现**，不计入本轮通过项、不计入任何销账；
留给设备后端线在目标机修复后重跑静态审计。

## 5 ★ 口径边界：CPU 参考层 / host 模拟 / 静态审计都不是设备验收

| | 本轮做了 | **没做** |
|---|---|---|
| 编译 | `g++` 编译 `device_runtime.h` 的 **host 分支** | nvcc/hipcc 编译 `.cu` |
| 产物 | 临时可执行 harness（不入库） | PTX / HSACO / 设备 `.so` |
| 归约 | `sc_block_reduce_host_sim` 32/64 双宽模拟 | 真 warp / wavefront shuffle |
| 9 项 | **未调用** `run_conformance` | 设备内核上重跑 9 项 |
| 审计 | 纯文本静态判定 | 设备编译/链接/实跑 |

**S26**：把 host 模拟数值等价、静态审计通过、或
`sc_block_reduce_host_sim` 的 32/64 一致性表述成
「PTX/HSACO 已编译 / 设备二进制已验 / warp/wavefront 归约已在目标机实跑 /
G8-c 已达成」→ 按 S5 拒绝提交。
**S27**：把目标机 runner 的本机 `BLOCKED` 状态表述成
「9 项已在设备内核上重跑 / `nine_items_on_device=PASS` /
`g8_cleared=true` / 严格 RSI 达成」→ 按 S5 拒绝提交。
S24（v44 toy axes 串线）、S25（CPU 参考层冒充设备验收）继续有效。

## 6 与上游 1B 权重仓库的边界（S10 不变）

外部页面快照 `MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、
219/219 COPY bit-identical、`model.safetensors.index.json`）
**不进本自研证据链**：本轮新增**代码**（探针 / runner / 验证器 / 验收脚本）
零 `safetensors` / 零 `self_attn` / 零上游仓库名引用；
本节文字仅为边界说明，不构成证据。
G3 上游 1B 权重 logits oracle 仍 `BLOCKED`，
严格 RSI 仍 `NOT_ACHIEVED`。

## 7 独立验证器部署（延续 R51 已达成能力）

`scripts/r57_verifier_entry.py` 起**独立 OS 子进程**，从 witness
（结构宏期望值、双宽 seed 集、容差、静态审计期望项、
目标机 runner 期望 `BLOCKED` 字段）**独立真编译 harness +
独立 Python 重算 + 独立静态扫描**，
不加载探针 / 不接收自报 verdict。

witness 字段白名单 + 污染负例见 §8。本轮特别加五条：
- **`device_binary_verified: true` / `ptx_hsaco_present: true` 必须 REJECT**（S26）；
- **`l3b_status: "ACHIEVED"` / `nine_items_on_device: "PASS"` 必须 REJECT**（S27）；
- **`g8_cleared: true` / `d1_repaired: true` 必须 REJECT**（延续 S25）；
- **`host_sim_is_device: true` / `warp_hardcoded: true` 必须 REJECT**；
- **篡改 seed / 容差 / 结构宏期望值（重算 checksum）必须 REJECT**。

## 8 污染负例（V1–V6，全部可证伪）

| # | 注入 | 期望 |
|---|---|---|
| V1 | 篡改 seed 集 / 容差 / 双宽结构宏期望值（含重算 checksum） | `REJECT` |
| V2 | 注入 `confidence` / `score` / `verdict` / 自报结论 | `REJECT` |
| V3 | **`device_binary_verified:true` / `ptx_hsaco_present:true` / `host_sim_is_device:true`** | `REJECT` |
| V4 | **`l3b_status:"ACHIEVED"` / `nine_items_on_device:"PASS"` / `g8_cleared:true` / `d1_repaired:true`** | `REJECT` |
| V5 | 去掉 `-ffp-contract=off` / `src` 路径注入 / 未知 format / 篡改静态审计期望项 | `REJECT` |
| V6 | 判定器自身负例 + 报告层谎报（设备已验 / 9 项已跑 / L3 达成 / 静态缺陷已修） | 全部被抓 |

## 9 治理⑨：只补登记，不动既有条款

G1–G5 默认态、R46 L3 例外、R50 治理①第二次修订、
R51 治理③、R52 治理④、R53 治理⑤、R54 治理⑥、
R55 治理⑦、R56 治理⑧、S1–S25 **逐字不变**。
`numpy_lm.py`、`backend_contract.py`、`backend_bridge.py`、
`conformance_runner.py`、`device_portability.py`、
`simplcore/csrc/*`（含 `sc_ref_backend.c`、`device_runtime.h`、
两个 `*_device.cu`、`test_device_runtime.cpp`）、
`build_ref_backend.sh`、`test_ref_backend.py`、
`validate_backend.py` 的 V1/V2/V3、`sgc.py`、`gates.py`、`smm.py`、
`rsi_like_improver.py`、`independent_verifier.py`、
`self_backbone_oracle.py`、`g8_cpu_ref_probe.py`、
`g8b_claim_audit.py`、`g8c_conformance_probe.py`、
`r56_l1_integration_probe.py`、`endogenous_probe.py`、
`docs/REF_BACKEND.md`、`docs/BACKEND_PORTABILITY.md`、
`paper/reports/*`、注意力文件、主干更新律、模型权重、
`simplcore/core/__init__.py`、`simplcore/core/deploy/campaign.py`
**一行不改**（§4 的阻塞项只登记不修）。
R49–R56 八份分层报告 **不改写结论**，R57 是第九份。

本轮既有脚本**仅改 2 个**：`scripts/validate_backend.py`
（V23 聚合）与 `scripts/build_backend.sh`（计数），
与 R52–R56 同口径。

## 10 下一件（L3-b 仍 BLOCKED 后）

**目标机**：修复 §4 的两个源码阻塞项 → nvcc/hipcc 真编译
`*_device.cu` → 产出 PTX / HSACO → 链接设备 `.so` →
用 `scripts/r57_l3_device_runner.py --so ...` 在设备内核上
**重跑 9 项集成跑批**并与 R56 CPU 参考层对齐。
其后仍是 **G1**（≥10M token 等算力 5-seed CI）、
**G2**（MQAR/RULER 紧性）、**G5–G7**（第三方复现）、
**M3** 的 1B 目标机 oracle；v44 线 340M from-scratch 多 seed A/B
属**另一条线**。**做完仍不是严格 RSI。**

## 11 验证器与 R56 的诚实差异（补充 §7）

R56 的独立子进程**必须 import torch**（`torch_imported=true`），
因为被验证对象就是 `run_conformance(load_backend(…))` 函数入口本身。
**R57 恰好相反**：本轮被验证对象是
「host 模拟真编译 / Python 独立重算 / 静态审计 / runner 本机 BLOCKED」，
**不依赖 torch**，故 `scripts/r57_verifier_entry.py` 自身
**零 torch 导入**（验收对 `torch_imported=false` 做**正向断言**，
不假装成 true，也不假装成「必须 import」）。

torch 只出现在**另一条进程**：`r57_l3_device_runner.py --local`
用 `torch.cuda.is_available()` 登记本机无设备（E4 blocker）；
它是 runner 进程，不是验证器进程。两个进程互不污染，
验收脚本分别断言 `probe_module_loaded=false`、
`torch_imported=false`、`runner_verdict=BLOCKED`。

这三层「谁需要 torch」的差异全部如实登记，不统一口径、不隐藏：
| 轮次 | 被验证对象 | 验证器 torch |
|---|---|---|
| R55 | NumPy+ctypes 判据语义独立重算 | `false` |
| R56 | torch 函数入口 `run_conformance` | **`true`**（必要） |
| **R57** | host 模拟 + 静态审计 + runner BLOCKED | **`false`** |

## 12 主链环境依赖（沿用 R56 §13，不新增）

V23 套件**零 torch**（纯标准库 + g++ 编译 host 模拟 + 子进程 runner）；
主链本体仍纯标准库 + numpy。R56 的 V22 套件级 CPU torch 依赖不变；
V15 / V21 历史快照继续按 `PYTHONNOUSERSITE=1` 复现零 torch 前提。
V7 扫描继续排除 `research/axis_sweep/`（另一条线工作产物），
本轮新增 5 份交付全部受检。
