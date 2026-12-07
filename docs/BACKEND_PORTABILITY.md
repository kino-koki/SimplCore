# 后端可移植性：从单 CUDA 到设备无关（含海光 BW1000 DCU）

日期：2026-12-07 · 本轮起，**架构层不再绑定任何具体加速卡**。

## 一、改了什么

| 项 | 改前 | 改后 |
|---|---|---|
| 算子源码 | `mixer_stream_cuda.cu` / `srf_stream_cuda.cu`（仅 nvcc） | `mixer_stream_device.cpp` / `srf_stream_device.cpp`（nvcc 或 hipcc 同源编译） |
| 归约假设 | 硬编码 warp=32：`&31`、`>>5`、`offset=16`、`__shared__ warp_buf[8]`、`__shfl_down_sync(0xffffffff,…)` | `csrc/device_runtime.h` 的 `sc_block_reduce`，按运行时设备内建变量 `warpSize` 自适应 |
| 后端选择 | 契约头部写死「目标硬件为单张 目标加速设备」 | `core/backend/device_portability.py` 在部署期探测；契约层零型号 |
| 构建入口 | 单卡战役脚本 | `scripts/build_backend.sh BACKEND=cpu\|cuda\|hip`，arch 由工具链给出 |
| 单卡专项脚本 | `bench_train_throughput.py`、`train_tuan_local_proof.ps1`、`arm_boot.pid`、`AUDIT_CUDA_BACKEND.md` | 已删除；通用 `bench_streaming.py` 保留（测 O(1) 状态，与型号无关） |

**16-op `sc_*` ABI 一字未改**，`purity.py`、`SimplCoreConfig.validate()` 一字未改，
FFT↔IIR 双形式与因果约束不变。改动只发生在「设备适配层」，不动数学。

## 二、为什么是 HIP / DTK

海光 BW1000 属 DCU 系列，软件栈为 DTK（基于 ROCm/HIP 定制），编译器 `hipcc`，
运行时头文件 `hip/hip_runtime.h`，CUDA API 由 `hipify-perl` / `hipify-clang`
映射到 `hipMalloc` / `hipMemcpy` / `hipStreamCreate` 等；`<<<grid,block>>>`
启动语法与 CUDA 一致 [citation:3][citation:9][citation:13]。

三个必须记住的事实（写进代码注释，避免再踩）：

1. **DCU 在 DTK 的 torch fork 里以 `device.type == "cuda"` 形态暴露**，
   所以「是不是 DCU」不能靠 `torch.cuda` 判断；`probe_backend()` 改查
   `hy-smi` / `hipcc` / `DTK_HOME` / `/opt/dtk` [citation:8]。
2. **wavefront 宽度 64，NVIDIA warp 是 32**。硬编码 32 位 lane 掩码、
   `&31`、`<<5`、32 位整数移位在 64 宽束上会静默出错 [citation:6][citation:9]。
   这就是本轮把 `block_reduce` 换成 `sc_block_reduce` 的原因。
3. **DTK ≠ 社区 ROCm**：路径通常是 `/opt/dtk` 而非 `/opt/rocm`，
   直接用社区 ROCm 镜像会踩坑；`hy-smi` 只在容器内存在 [citation:7][citation:8]。

## 三、构建与验收

```bash
# CPU 参考后端（任何机器可跑，fp32 数值 oracle）
BACKEND=cpu bash scripts/build_backend.sh

# CUDA 与 HIP 由构建机工具链决定，arch 不写死在脚本里
BACKEND=cuda bash scripts/build_backend.sh
BACKEND=hip  bash scripts/build_backend.sh     # 海光 DTK / DCU
```

验收清单（与 `backend_contract.py` 的 9 项一致性检查对齐）：

- [x] `dlopen` 符号校验：**14 个 ABI 设备内核 + 1 个版本符号**全命中
  （契约 16 op 中 `evidence_uncertainty_gate` 拆 3 个 ABI 符号，
  4 个宿主簿记按设计不进 ABI；详见 `backend_contract.ABI_SYMBOL_MAP`）
- [ ] FFT↔IIR 双形式逐位一致、分块状态携带、回滚逐位恢复
- [ ] 32 宽与 64 宽束下 `sc_block_reduce` 结果一致（同 seed、容差 1e-4）
- [ ] 纯度守卫仍 `PURE`（无 Q/K/V、无 SDPA、无 KV cache、无位置表）
- [ ] 设备探测回退链：显式 override > DCU > CUDA > CPU_REF

## 四、诚实边界（本轮未做的）

- 沙盒无 `nvcc` / `hipcc` / DTK / torch，**未编译任何设备二进制、未在 DCU 上实跑**；
  本轮交付的是源码级可移植改造 + host 分支语法自检 + 探测模块的离线运行验证。
- `hipify` 自动转换不覆盖内联 PTX、NVIDIA 专有库扩展与部分 launch_bounds 语义，
  本项目 kernel 未使用这些特性，但真实工具链上的编译与性能仍需在目标机验收 [citation:10][citation:13]。
- **不承诺性能等价**：wavefront 分化、寄存器占用、arch 相关优化由部署侧处理，
  架构层只保证数学契约一致。
- 历史留档（`CHANGELOG`、`paper/reports/REVISION_LOG.md`、`atlas/`、
  `artifacts/` 证据 JSON）里仍保留当时的卡型号字样，那是**读数记录**，
  不代表现行架构支持或绑定该型号，本轮刻意不篡改证据。


---

## 五、R42 补充：本地可判定项已全部跑实（2026-12-07）

上一版的诚实边界写的是「未编译任何设备二进制、未在 DCU 实跑」。
本轮把其中**所有在无 GPU 机器上能判定**的部分补成一条命令：

```bash
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh
# 或
python3 scripts/validate_backend.py
```

`scripts/validate_backend.py` 纯标准库 + numpy，**零 torch / 零 GPU / 零 DTK**，
26 项断言分七组：

| 组 | 补实了什么 |
|---|---|
| V1 | CPU 参考后端**真编译**；修了上一版脚本漏掉的 `-ffp-contract=off`（契约 `P0-chunked-carry` 禁止 FMA 收缩的硬要求，漏了会让分块 vs 整段无法逐位一致） |
| V2 | 真 `dlopen` + `sc_abi_version()==1` + **14 个 ABI 设备符号**全命中；并显式断言 4 个宿主簿记不进 ABI |
| V3 | 5 个算子走**真 ctypes 编组**（指针 / shape / dtype / 输出回填），与 numpy 参考对照，max\|Δ\| < 1e-5 |
| V4 | `sc_block_reduce` 的 32 宽 warp 与 64 宽 wavefront **数值等价**：8 trials，`worst_rel=2.47e-07`、`worst_cross=4.93e-07`；并断言设备版与模拟版共用结构宏 |
| V5 | 后端探测：override 优先级、`hy-smi` DCU 桩、`nvcc` CUDA 桩、无工具链 CPU 回退、`warp_hint` 32/64 |
| V6 | 16-op 契约对 HEAD 逐位不变、`purity.py`/`config.py` 未改、改造层零具体卡型号 |
| V7 | 全仓零真 token / 零沙盒绝对路径 |

报告输出到 `docs/BACKEND_VALIDATION.json`。

### 两处口径修正（比新增断言更重要）

**① 「16/16 个 `sc_*` 符号全命中」是错的。** 契约的 16 个 op 里：
`evidence_uncertainty_gate` 在 ABI v1 拆成 `evidence_gate_parallel` /
`evidence_gate_chunk` / `uncertainty_gate` 三个符号；
`stream_state_init` / `stream_state_serialize` / `weight_decay_exempt` /
`shard_allreduce` 是**宿主侧簿记**，按 `backend_bridge.py` 的设计约定不进 ABI。
所以 `16 - 1 - 4 + 3 = 14` 个 ABI 键 + 1 个版本符号才是正确口径。
单一事实源已写进 `backend_contract.ABI_SYMBOL_MAP` 与 `abi_symbols()`。

**② 上一版只做了 `g++ -fsyntax-only`，没验数值。** 那版 host 分支的
`sc_shfl_down_sync` 是恒等 `(v)`，归约根本没真跑。本轮新增
`sc_block_reduce_host_sim`：按 `__shfl_down` 语义（源 lane 越界返回自身值）
逐轮双缓冲模拟，设备版与模拟版共用 `SC_NWARPS` / `SC_WARP_FIRST_OFFSET` /
`SC_WARP2_FIRST_OFFSET` 三个结构宏，改结构必须改宏，不许各改一份。

### `backend_acceptance_plan(kind)`

`backend_contract.py` 新增按探测后端生成验收清单的函数（不 import torch、
不绑定卡型号）：`cpu_ref` 全本地可验；`hip_dcu` 追加 hipcc/DTK 编译、
wavefront=64 归约一致、`hy-smi` 设备枚举；`cuda` 追加 nvcc 与 warp=32 对照。
与 `device_portability.probe_backend()` 串起来就是「部署期决定后端 → 自动生成该后端的验收表」。

### 仍未做（不因本地全绿而抹掉）

- 无 `nvcc` / `hipcc` / DTK / torch → **未编译任何设备二进制、未在 BW1000 DCU 实跑**；
  V4 是 host 数值模拟，不是设备执行。
- 9 项 `conformance_runner` 对照 torch oracle 仍须目标机跑（该模块 import torch）。
- `hipify` 不覆盖内联 PTX / NVIDIA 专有库扩展 / 部分 launch_bounds 语义；
  arch 参数、wavefront 分化、寄存器占用、RCCL 多卡扩展都在部署侧 [citation:10][citation:13]。
- **不承诺性能等价**。本地全绿只证明数学契约与可移植结构自洽。
