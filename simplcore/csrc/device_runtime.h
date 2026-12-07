// Copyright 2026 (C) 六安市青奈科技有限责任公司
// -*- coding: utf-8 -*-
//
// SimplCore 设备后端可移植层 —— 同一份算子源码由 nvcc 或 hipcc 编译。
//
// 为什么需要它
// ------------
// 原来的 mixer_stream_device.cpp / srf_stream_device.cpp 把 NVIDIA 的 warp=32 写死在
// 归约里（threadIdx.x & 31、>>5、offset=16、__shared__ warp_buf[8]）。海光 DCU
// 走 ROCm/HIP 生态，wavefront 宽度是 64，直接照搬会让 lane 掩码与二级归约错位。
// 本层把「设备相关」的部分收敛成三个宏/函数，kernel 主体数学一行不改：
//   * sc_warp_size()      —— 运行时取设备内建变量 warpSize（32 或 64）
//   * sc_shfl_down_sync   —— CUDA 的 __shfl_down_sync / HIP 的 __shfl_down
//   * sc_full_mask()      —— 全掩码，不再假设 32 位 lane
//
// 支持的实现（同一份 16-op 契约，见 backend_contract.py）：
//   CPU 参考 (sc_ref_backend.c) / CUDA (nvcc) / HIP (hipcc, 海光 DTK, 含 BW1000 DCU)
//
// 诚实边界：本层是源码级可移植宏，不提供性能等价保证；DCU 上的 wavefront
// 分化、寄存器占用、arch 参数由构建/部署侧的工具链探测决定，不在本层写死。
#ifndef SIMPLCORE_DEVICE_RUNTIME_H
#define SIMPLCORE_DEVICE_RUNTIME_H

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(__HCC__)
#  define SC_BACKEND_HIP 1
#  include <hip/hip_runtime.h>
#else
#  define SC_BACKEND_HIP 0
#endif

#if defined(__CUDACC__) && !SC_BACKEND_HIP
#  define SC_BACKEND_CUDA 1
#  include <cuda_runtime.h>
#else
#  define SC_BACKEND_CUDA 0
#endif

#define SC_BLOCK_THREADS 256
#define SC_MAX_WARPS_PER_BLOCK 16   /* 256/32=8 与 256/64=4 都覆盖 */

#if SC_BACKEND_HIP || SC_BACKEND_CUDA
#  define SC_HD __host__ __device__
#  define SC_DEVICE __device__
   // HIP 与 CUDA 均提供设备内建变量 warpSize；host 端语法检查由下面的分支兜底
#  if SC_BACKEND_HIP
#    define sc_shfl_down_sync(mask, v, d) __shfl_down(v, d)
#  else
#    define sc_shfl_down_sync(mask, v, d) __shfl_down_sync(mask, v, d)
#  endif
static SC_DEVICE inline unsigned sc_full_mask(void) { return 0xffffffffu; }
static SC_DEVICE inline int sc_warp_size(void) { return warpSize; }
#else
/* 纯 host 分支：仅用于 g++ -fsyntax-only 语法自检，不产生设备代码 */
#  define SC_HD
#  define SC_DEVICE
#  define __syncthreads() ((void)0)
#  define sc_shfl_down_sync(mask, v, d) (v)
/* 仅用于 g++ -fsyntax-only 的占位；设备编译时由 HIP/CUDA 运行时提供 */
struct ScThreadIdxStub { unsigned x; };
static ScThreadIdxStub sc_thread_idx_stub = {0};
#  define threadIdx sc_thread_idx_stub
static const int warpSize = 32;
static inline unsigned sc_full_mask(void) { return 0u; }
static inline int sc_warp_size(void) { return warpSize; }
#endif

/// 块内全归约：按运行时 warpSize 分两级，32/64 宽束都正确。
/// 调用方需提供 __shared__ float warp_buf[SC_MAX_WARPS_PER_BLOCK]。
static SC_DEVICE inline float sc_block_reduce(float partial, float* warp_buf) {
    const int ws      = sc_warp_size();                 // 32 (CUDA) / 64 (DCU)
    const int lane    = (int)(threadIdx.x) & (ws - 1);
    const int wid     = (int)(threadIdx.x) / ws;
    const int nwarps  = SC_BLOCK_THREADS / ws;
    float sum = partial;
    for (int offset = ws / 2; offset > 0; offset >>= 1)
        sum += sc_shfl_down_sync(sc_full_mask(), sum, offset);
    if (lane == 0 && wid < SC_MAX_WARPS_PER_BLOCK) warp_buf[wid] = sum;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwarps) ? warp_buf[lane] : 0.0f;
        for (int offset = nwarps / 2; offset > 0; offset >>= 1)
            total += sc_shfl_down_sync(sc_full_mask(), total, offset);
        if (lane == 0) warp_buf[0] = total;
    }
    __syncthreads();
    return warp_buf[0];
}

#endif  // SIMPLCORE_DEVICE_RUNTIME_H
