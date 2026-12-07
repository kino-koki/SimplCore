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

- [ ] `dlopen` 符号校验：16 个 `sc_*` 全命中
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
