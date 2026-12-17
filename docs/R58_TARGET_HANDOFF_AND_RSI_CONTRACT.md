# R58 契约：把「做完」闭合到目标机交接，把「另辟蹊径」变成可判定定理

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


> 本文件**先于** `scripts/r58_l3b_handoff.py`、
> `scripts/r58_rsi_reachability.py`、`scripts/r58_verifier_entry.py`、
> `scripts/validate_r58.py` 落盘，沿用 R46/R50–R57「先契约后写码」范式。
> 外部输入。
> 本轮日期 2026-12-10。R49–R57 九份分层报告结论**一份不改**。

## 0 两条线，先说清楚各自「做完」是什么意思

| 线 | 用户的话 | 本轮交付 | 是否可达 |
|---|---|---|---|
| **A** | 「那就做完」 | **L3-b 目标机一键交接包**：内置 2 处最小补丁、补丁有效性的**编译级证据**、`nvcc`/`hipcc` 双路径完整命令、PTX/HSACO 核验、设备内核重跑 9 项、与 R56 CPU 参考层对齐 | **本地全部闭合**；只剩目标机硬件（真 BLOCKED 不变） |
| **B** | 「另辟蹊径达到 RSI」 | **定理 R**：把 P3–P6 形式化为机器可判定谓词，证明在契约 C 内严格 RSI 不可达（**与未跑实验无关**）；5 条候选路径真值表；唯一分叉点 = 显式放弃 C 并列出作废清单 | **契约内不可达**；换路需用户显式授权另开分支 |

**严格 RSI 仍 `NOT_ACHIEVED`。** 但本轮与前面几十轮不同：前几轮说「不可达」是列举式边界，本轮把它变成**由契约推出的可判定结论**，并给出换契约的明确价目表——不是「再做几轮再说」。

## 1 线 A：目标机交接包（不改仓库一行源码）

### 1.1 R57 登记的两个源码阻塞项

| id | 位置 | 内容 |
|---|---|---|
| B1 | `simplcore/csrc/mixer_stream_device.cu:55`<br>`simplcore/csrc/srf_stream_device.cu:50` | `float ss = sc_sc_block_reduce(ss_part, warp_buf);` —— 头文件只导出 `sc_block_reduce` |
| B2 | `scripts/build_backend.sh:37` | 打印 `{mixer,srf}_stream_device.cpp`，实际后缀 `.cu`（同文件 L44/L47 已是 `.cu`） |

R57 治理⑨写「只登记不修」，理由是本仓无 `nvcc`/`hipcc`、改了也无法编译验证。
本轮**仍不改仓库源码**（append-only / R57 V23 断言保持 78/78），
改为把补丁**内置进交接脚本**：目标机编译前在一个独立临时目录里
生成打过补丁的副本，**绝不写回仓库**。

理由要讲透：留着 B1/B2 不是「留待以后」，而是**目标机编译必然失败**；
把它们留在仓库里当历史事实，同时给目标机一条能真正跑通的入口，
比偷偷改掉更诚实——历史可复跑，目标机不被坑。

### 1.2 补丁正确性的**编译级证据**（本地真跑，不是字符串自证）

`scripts/r58_l3b_handoff.py` 做：

1. 从两个真实 `.cu` 里用精确正则**抽取** `sc_sc_block_reduce(...)` 那一整行
   （不是自造示例），断言各命中 1 处、共 2 处；
2. 生成两个最小 C++ 翻译单元，各自 `#include "device_runtime.h"`
   （纯 host 分支）+ stub 的 `warp_buf` / `ss_part` 声明，
   函数体里**贴入抽取到的真实源码行**：
   - `unpatched`：原样 `sc_sc_block_reduce(...)` → `g++ -fsyntax-only` **必须失败**（未定义标识符）；
   - `patched`：仅替换该标识符为 `sc_block_reduce(...)` → **必须成功**；
3. 断言两者退出码不同、且失败侧 stderr 含 `sc_sc_block_reduce`。

★ 边界：这是**符号级补丁有效性验证**，不是「整个 `.cu` 已可编译」。
两个 `.cu` 还含 `torch::`（22/23 处）、`__global__`、`<<<>>>`、
`__shared__`，须 `torch/extension.h` + nvcc/hipcc，
**本机做不了也不假装做**（S26 不破）。
补丁只保证「这两个未定义标识符被消除」，不保证设备编译全绿。

### 1.3 目标机交接内容（一条命令可跑）

交接脚本输出 `docs/R58_TARGET_HANDOFF.json`，含：

- **PATCHES**：2 条精确 `old → new` + 期望命中次数 + 目标机应用方式
  （写到 `${SC_DEVICE_SRC_DIR}/`，不写回仓库）；
- **BUILD_CUDA**：`nvcc -O3 -arch=${SC_DEVICE_ARCH:-native}
  -DMIXER_STREAM_BUILD_DEVICE` + torch include 路径 + 两个 `.cu` →
  `.o` → 链接设备 `.so`；
- **BUILD_HIP_DCU**：`hipcc -O3 --offload-arch=${SC_DEVICE_ARCH:-gfx936}
  -DMIXER_STREAM_BUILD_DEVICE -I/opt/dtk/include`，注明
  DTK 路径是 `/opt/dtk` 不是社区 `/opt/rocm`、
  DCU 在 DTK torch fork 里以 `device.type=="cuda"` 暴露、
  `warpSize=64` 由 `device_runtime.h` 运行时自适应；
- **VERIFY_STEPS**：`symbol_report` 14/14 + ABI v1 →
  `cuobjdump`/`hipobjdump` 核验 PTX/HSACO →
  `scripts/r57_l3_device_runner.py --so <device.so>` 在设备内核重跑 9 项 →
  与 `docs/G8C_L1_INTEGRATION_VALIDATION.json` 的 CPU 参考层 9/9 对齐；
- **EXPECTED_LOCAL_VERDICT**：本机 `--local` 仍 `BLOCKED`，
  `device_binary_verified=false`、`ptx_hsaco_present=false`、
  `nine_items_on_device=NOT_RUN`、`g8_cleared=false`。

### 1.4 「做完」的准确口径

| | R57 | **R58** |
|---|---|---|
| 源码阻塞项 B1/B2 | 只登记不修 | **保留在仓库（历史可复跑）+ 交接包内置补丁 + 编译级有效性证据** |
| 目标机 runner | 已交付 `--so` 模式 | **不变**（复用，不重写） |
| 完整编译命令 | 散在 `build_backend.sh` 打印 | **结构化写进交接 JSON（cuda / hip 双路径）** |
| PTX/HSACO 核验 + 9 项对齐 | 在 runner 里 | **不变** |
| L3-b 设备二进制 | BLOCKED | **仍 BLOCKED**（`nvcc: NO` / `hipcc: NO` / `cuda_available=False`） |
| `g8_cleared` | false | **仍 false** |

**本地能判定的全部闭合；剩下的是硬件，不是代码、不是判据、不是再写一轮文档。**

## 2 线 B：定理 R —— 契约内严格 RSI 不可达

### 2.1 把 P3–P6 从「文字边界」变成机器可判定谓词

`scripts/r58_rsi_reachability.py` 从**仓库真实状态**取值，不手填分数：

| 谓词 | 取值来源 | 本机实测 |
|---|---|---|
| `Q_grad` 存在梯度回路可改主干权重 | `numpy_lm.py` / `sgc.py` 是否含 `backward`/`grad` 写回 + 契约禁代码自改 | `False` |
| `Q_selfmodify` 允许运行时改写自身更新律 | 全仓 `exec(` / `eval(` / `setattr(__main__` 扫描 + G5 | `False` |
| `Q_openworld` 反馈来自开放世界（非封闭合成） | 现有 L2/L3/RSI-like 探针的 seed 集与族定义是否固定 | `False` |
| `Q_improver_stronger` 改进者严格强于被改进者 | `POLICY_SPACE` / 元规则空间基数 vs 主干表达集 | `False`（有限枚举，无生成式新算子） |
| `Q_acceleration` 改进增益随轮次递增（递归加速） | 既有实测 `verified_hits=[12]×6` / `Δ=[0]×5` / `gains=[0.6]×8` | `False`（饱和/平） |
| `Q_verifier_independent` 验证者 ≠ 被验证者 | R51 / R57 独立子进程 | `True`（已达成，但只是可验证性） |

### 2.2 定理 R（契约内可证，不依赖任何未跑实验）

> 设契约 `C = {逐位确定性 ∧ 可回滚 ∧ 禁代码自改 ∧ 封闭反馈 ∧ 有限改进者空间}`。
> 严格 RSI 的必要条件至少含
> `N1 改进机制可被自身输出改写`、
> `N2 改进者能力可严格超过被改进者`、
> `N3 存在开放世界反馈或递归加速`。
> 在 C 下：`N1` 与「禁代码自改 ∧ 逐位可回滚」矛盾；
> `N2` 与「有限改进者空间」（`POLICY_SPACE` 6 个 / 元规则 5 个，
> 无生成式新算子）矛盾；
> `N3` 与「封闭反馈」矛盾，且实测 `Δ` 为平。
> ⇒ **C ⊢ ¬RSI**。该结论不含任何 `NOT_MEASURED` 项，
> 因此**继续在 C 内加模块不可能到达 RSI**，与 GPU / 1B 语料 / 目标机
> 是否补齐无关。

**这不是「还差几轮」，是一条在当前契约下已闭合的否定结论。**
`Q_verifier_independent=True` 提高的是可验证性，不改变改进者力量关系
（P3 仍 `False`）——这一条最容易被误读成「离 RSI 更近」，明确挡掉。

### 2.3 「另辟蹊径」5 条候选路径真值表（逐条真跑判定）

| 路径 | 想换什么 | 需要放弃的契约 | 本地可判定？ | 判定 |
|---|---|---|---|---|
| **A1** 开放世界反馈闭环 | 接真实任务/工具/环境回报 | 封闭反馈 + 可回滚逐位 | 否（须真实环境） | `REQUIRES_AUTHORIZATION` |
| **A2** 自生成改进者 | 元元改进器生成新 meta-rule / 新算子 | 有限改进者空间 + 禁代码自改 | 否（须生成式能力） | `REQUIRES_AUTHORIZATION` |
| **A3** 代码自改写（L4） | 运行时改 `sgc.py` / 更新律 | 禁代码自改 + I0 零贡献 + 逐位回滚 | 否（且是安全禁区） | `REQUIRES_AUTHORIZATION` |
| **A4** 验证者纳入改进环 | 让 verifier 反过来提改进 | 无（不放弃契约） | **是** | `NO_GAIN`（已验：独立性 ≠ 改进者变强） |
| **A5** 把策略空间做成开放生成式 | 策略由模型生成而非枚举 | 有限改进者空间 | 否（须主干生成能力） | `REQUIRES_AUTHORIZATION` |

**关键结论**：A4 是唯一「不放弃契约」的候选，而它在本仓**已经做过且实测无增益**
（R51 独立验证器 47/47 只提高可验证性，`strict_rsi` 仍 `NOT_ACHIEVED`）。
其余四条都不是「再加一个模块」，而是**换契约**。

### 2.4 换契约的价目表（按维护约定）

显式授权另开分支后，以下判定**同时作废**，不能只挑方便的那条：

- I0 零贡献不变量、逐位回滚基线；
- §9.3 严格 RSI / L4 / L5 判定表、§9.6 对外表述；
- S1–S27 全套停止条件与治理①–⑩；
- G1–G7 实证债与 `claim_registry.md` 的 claim–evidence 分级；
- `QUALITY_SUPERIORITY_PROVEN=False` / `ALL_AXES_STRICT_DOMINATION=ILL_POSED`
  的适用范围需重新界定；
- 确定性、双进程逐位一致、删缓存协议等全部复现性保证。

**默认不启用。** 本轮只交付定理 R、真值表与价目表，
**不擅自放弃任何契约**，也不把「没跑过的真实环境」写成「差一点」。

## 3 字段口径（与 R55/R56/R57 不打架）

| 字段 | R57 | **R58** |
|---|---|---|
| `l3a_source_readiness` | ACHIEVED_LOCAL | **不变** |
| `l3b_status` | BLOCKED | **仍 BLOCKED** |
| `handoff_ready` | 未登记 | **`READY_FOR_TARGET_MACHINE`** |
| `patches_compile_verified` | 未登记 | **`true`**（符号级，S26 不破） |
| `source_blockers_in_repo` | 2（只登记不修） | **仍 2**（append-only，历史可复跑） |
| `source_blockers_in_handoff` | 未登记 | **`0`**（交接副本已打补丁） |
| `rsi_theorem_r` | 未登记 | **`C_IMPLIES_NOT_RSI`** |
| `alternative_paths` | 未登记 | **5 条真值表（1 条 NO_GAIN / 4 条 REQUIRES_AUTHORIZATION）** |
| `contract_released` | 未登记 | **`false`**（默认不放弃契约） |
| `g8_cleared` / `d1_dual_form_bitwise` / `g3_1b_status` | false/false/BLOCKED | **全部不变** |
| `strict_rsi` | NOT_ACHIEVED | **仍 NOT_ACHIEVED**（本轮由定理 R 加强） |

## 4 独立验证器（延续 R51/R57 已达成能力）

`scripts/r58_verifier_entry.py` 起**独立 OS 子进程**，零 torch
（`torch_imported=false` 正向断言），从 witness 独立：
- 重算 6 个谓词取值（不读探针自报）；
- 独立真编译 unpatched / patched 两个翻译单元，复核退出码相反；
- 独立扫描补丁命中次数、交接 JSON 的必备字段；
- 独立复核 5 条路径真值表与定理 R 的合取式。

污染负例专挡：把 `strict_rsi` 改成 `ACHIEVED`、
`contract_released:true`、`device_binary_verified:true`、
`handoff_means_device_verified:true`、`patches_applied_to_repo:true`、
`rsi_reachable_in_C:true`、`g8_cleared:true`、
「拿 A4 独立性冒充改进者变强」等。

## 5 新增停止条件

- **S28** 把「交接包 READY / 补丁编译级验证通过 / 定理 R / 5 条真值表」
  表述成「设备二进制已编译 / PTX/HSACO 已产出 / L3-b 已达成 /
  G8 已销账 / RSI 已达成」→ 按 S5 拒绝提交。
- **S29** 在**未获用户显式授权**前，把任何候选路径
  （A1/A2/A3/A5）表述成「已在契约内实现 / 已达成 RSI」，
  或悄悄把 `contract_released` 置 true → 按 S5 拒绝提交；
  授权后必须同步作废 §2.4 价目表列出的全部判定，不许只挑方便的。

## 6 治理⑩：本轮不改任何既有源码

R57 治理⑨、S1–S27、G1–G5 默认态、R46–R56 全部条款**逐字不变**。
`simplcore/csrc/*`（含两个 `.cu`、`device_runtime.h`、
`sc_ref_backend.c`）、`scripts/build_backend.sh` 的**打印内容**、
`scripts/r57_*`、`scripts/validate_backend.py` 的 V1–V23 断言、
`docs/G8C_*` 九份报告、`paper/reports/*`、注意力文件、主干更新律、
模型权重、`simplcore/core/__init__.py`、`campaign.py`
**一行不改**。
R49–R57 九份分层报告**不改写结论**，R58 是第十份。
本轮既有脚本**仅改 2 个**：`validate_backend.py`（V24 聚合）
与 `build_backend.sh`（计数），与 R52–R57 同口径。

## 7 上游 1B 权重仓边界（S10 不变）

外部页面快照 `MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、
219/219 COPY bit-identical、`model.safetensors.index.json`）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零 `self_attn` / 零上游仓库名引用。
G3 上游 1B 权重 logits oracle 仍 `BLOCKED`，
严格 RSI 仍 `NOT_ACHIEVED`。

## 8 下一件（真的只剩硬件与授权）

1. **目标机**：用 `docs/R58_TARGET_HANDOFF.json` 的命令 →
   nvcc/hipcc 真编译 → PTX/HSACO → 设备 `.so` →
   `r57_l3_device_runner.py --so` 重跑 9 项并与 R56 对齐；
2. **G1–G7 / M3** 实证债；
3. **若要严格 RSI**：需用户显式授权放弃契约 C、另开分支，
   并接受 §2.4 全部作废。

**做完 1/2 仍不是严格 RSI；只有 3 才是换路，且不是本轮擅自做的事。**
