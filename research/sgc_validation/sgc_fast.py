"""
sgc_fast.py —— C++ 同构后端的可选 ctypes 包装（drop-in 加速）。

契约：八个函数与 numpy 版**同签名、同 dtype、同 shape、同算子**
（阶段三十三 3 个 + 阶段三十七 2 个 + 阶段四十一 1 个 + 阶段四十二 2 个，
 另有 2 个候选判负回退）；
仅是同一 LTI 算子的实现层翻译，不新增算子/状态/参数/门控/路由。
加载失败或 .so 不存在时 `available=False`，调用方应回退 numpy 版。

构建：./build_fast.sh  （g++ -O3 -ffp-contract=off -fPIC -shared）
"""
from __future__ import annotations
import ctypes as _ct
from pathlib import Path
import numpy as np

F32 = np.float32
C64 = np.complex64

_LIB = Path(__file__).with_name('libsgc_fast.so')
available = _LIB.exists()
_lib = None
if available:
    try:
        _lib = _ct.CDLL(str(_LIB))
        _P = _ct.POINTER(_ct.c_float)
        _lib.sgc_kernel_recursive.argtypes = [_P, _P, _P, _ct.c_int,
                                             _ct.c_int, _ct.c_int, _P]
        _lib.sgc_kernel_recursive.restype = _ct.c_int
        _lib.sgc_iir_stepwise.argtypes = [_P, _P, _P, _P, _P, _P, _P,
                                         _ct.c_int, _ct.c_int, _ct.c_int,
                                         _P, _P, _P]
        _lib.sgc_iir_stepwise.restype = _ct.c_int
        _lib.sgc_analytic_energy.argtypes = [_P, _P, _ct.c_int, _P]
        _lib.sgc_analytic_energy.restype = _ct.c_int
        _lib.sgc_kernel_weights.argtypes = [_P, _P, _ct.c_int,
                                            _ct.c_int, _P]
        _lib.sgc_kernel_weights.restype = _ct.c_int
        _lib.sgc_local_conv.argtypes = [_P, _ct.c_int, _ct.c_int,
                                       _ct.c_int, _P]
        _lib.sgc_local_conv.restype = _ct.c_int
        _lib.sgc_pole_bank_iir.argtypes = [_P, _ct.c_int, _ct.c_int,
                                          _P, _ct.c_int, _P]
        _lib.sgc_pole_bank_iir.restype = _ct.c_int
        _U8 = _ct.POINTER(_ct.c_ubyte)
        _D64 = _ct.POINTER(_ct.c_double)
        _lib.sgc_kernel_cache.argtypes = [_P, _P, _P, _U8, _ct.c_int,
                                         _ct.c_int, _ct.c_int, _P, _P, _P]
        _lib.sgc_kernel_cache.restype = _ct.c_int
        _lib.sgc_selective_scan.argtypes = [_P, _P, _P, _D64, _ct.c_int,
                                           _ct.c_int, _ct.c_int, _P]
        _lib.sgc_selective_scan.restype = _ct.c_int

    except OSError:
        available = False


def _ptr(a):
    return a.ctypes.data_as(_ct.POINTER(_ct.c_float))


def _f32(a):
    a = np.ascontiguousarray(a, dtype=F32)
    return a


def _check_L(L):
    """阶段三十八契约修复：负 L 在 np.empty 预分配前统一报错文案，
    与其余 drop-in 的 'sgc_* 参数非法' 保持一致（避免 numpy 原生
    'negative dimensions are not allowed' 泄漏到包装层）。"""
    if L < 0:
        raise ValueError('sgc_kernel_weights 参数非法')


def kernel_recursive(rho, theta, a, L):
    """同构于 sgc_core.kernel_recursive：返回 (L,D) float32 核。"""
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    rho, theta, a = _f32(rho), _f32(theta), _f32(a)
    M, D = a.shape
    _check_L(L)
    out = np.empty((L, D), dtype=F32)
    rc = _lib.sgc_kernel_recursive(_ptr(rho), _ptr(theta), _ptr(a),
                                   M, D, L, _ptr(out))
    if rc != 0:
        raise ValueError('sgc_kernel_recursive 参数非法')
    return out


def iir_stepwise(x, rho, theta, a, s0=None, gate=None):
    """同构于 sgc_core.iir_stepwise：返回 (out (L,D) f32, state (M,D) c64)。"""
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    x, rho, theta, a = _f32(x), _f32(rho), _f32(theta), _f32(a)
    L, D = x.shape
    M = len(rho)
    g = _f32(gate) if gate is not None else None
    if g is not None and g.shape != (L, D):
        raise ValueError('gate shape 不匹配')
    sr = np.empty((M, D), dtype=F32)
    si = np.empty((M, D), dtype=F32)
    out = np.empty((L, D), dtype=F32)
    s0r = s0i = None
    if s0 is not None:
        s0 = np.ascontiguousarray(s0, dtype=C64)
        if s0.shape != (M, D):
            raise ValueError('s0 shape 不匹配')
        s0r, s0i = _f32(s0.real.copy()), _f32(s0.imag.copy())
    rc = _lib.sgc_iir_stepwise(
        _ptr(x), _ptr(rho), _ptr(theta), _ptr(a),
        _ptr(g) if g is not None else None,
        _ptr(s0r) if s0r is not None else None,
        _ptr(s0i) if s0i is not None else None,
        L, D, M, _ptr(out), _ptr(sr), _ptr(si))
    if rc != 0:
        raise ValueError('sgc_iir_stepwise 参数非法')
    state = (sr + 1j * si).astype(C64)
    return out, state


def analytic_energy(rho, theta):
    """同构于 sgc_core.analytic_energy：返回 (M,) float32 解析能量。"""
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    rho, theta = _f32(rho), _f32(theta)
    out = np.empty((len(rho),), dtype=F32)
    rc = _lib.sgc_analytic_energy(_ptr(rho), _ptr(theta), len(rho), _ptr(out))
    if rc != 0:
        raise ValueError('sgc_analytic_energy 参数非法')
    return out


def kernel_weights(rho, theta, L):
    """同构于 sgc_core.kernel 的权重生成层：返回 (L,M) f32。"""
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    rho, theta = _f32(rho), _f32(theta)
    M = len(rho)
    _check_L(L)
    w = np.empty((L, M), dtype=F32)
    rc = _lib.sgc_kernel_weights(_ptr(rho), _ptr(theta), M, L, _ptr(w))
    if rc != 0:
        raise ValueError('sgc_kernel_weights 参数非法')
    return w


def kernel_analytic(rho, theta, a, L):
    """同构于 sgc_core.kernel（kernel_mode='analytic' 对照臂）：返回 (L,D) f32 核。

    权重生成层走 C++（省 3 个大临时），matmul 仍走 BLAS ⇒ 与 numpy 版逐位一致。
    """
    return (kernel_weights(rho, theta, L) @ np.asarray(a, dtype=F32)).astype(F32)


def local_conv(x, k=4):
    """同构于 run_lab.local_conv：返回 (L,D) f32 短程因果卷积。"""
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    x = _f32(x)
    L, D = x.shape
    out = np.empty((L, D), dtype=F32)
    rc = _lib.sgc_local_conv(_ptr(x), L, D, k, _ptr(out))
    if rc != 0:
        raise ValueError('sgc_local_conv 参数非法')
    return out


def pole_bank_iir(x, rho):
    """同构于 run_lab11.fft_pole_bank 的 **IIR 视图**：返回 (L, P*D) f32。

    rho 为 POLE_BANK=(0, 0.5, 0.9, 0.99) 这类常数实极点；同一 LTI 算子的
    O(1) 流式递推 y[t] = r*y[t-1] + (1-r)*x[t]，不重写 pocketfft。
    与 FFT 视图的差属于已登记的 FFT≡IIR 对偶误差（<4e-5）。
    """
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    x, rho = _f32(x), _f32(np.asarray(rho))
    L, D = x.shape
    P = len(rho)
    if L < 0 or D <= 0 or P <= 0:
        raise ValueError('sgc_pole_bank_iir 参数非法')
    out = np.empty((L, P * D), dtype=F32)
    rc = _lib.sgc_pole_bank_iir(_ptr(x), L, D, _ptr(rho), P, _ptr(out))
    if rc != 0:
        raise ValueError('sgc_pole_bank_iir 参数非法')
    return out


def kernel_cache(rho, theta, a, fast_mask, L):
    """同构于 run_lab11.sgc_kernels：一次返回三组 (L,D) f32 同构累乘核缓存。

    fast_mask 为 (M,) bool；三组分别是 all / fast 子集 / slow 子集，
    浮点路径与 kernel_recursive 完全相同（共用 C++ helper）。
    """
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    rho, theta, a = _f32(rho), _f32(theta), _f32(a)
    M, D = a.shape
    mask = np.ascontiguousarray(fast_mask, dtype=np.uint8)
    if mask.shape != (M,):
        raise ValueError('fast_mask shape 不匹配')
    _check_L(L)
    outs = [np.empty((L, D), dtype=F32) for _ in range(3)]
    rc = _lib.sgc_kernel_cache(_ptr(rho), _ptr(theta), _ptr(a),
                               mask.ctypes.data_as(_ct.POINTER(_ct.c_ubyte)),
                               M, D, L, _ptr(outs[0]), _ptr(outs[1]), _ptr(outs[2]))
    if rc != 0:
        raise ValueError('sgc_kernel_cache 参数非法')
    return {'all': outs[0], 'fast': outs[1], 'slow': outs[2]}


def selective_scan(x, Cmat, Wdelta, bias):
    """同构于 run_lab11.selective_forward（numba njit 版）的 C++ 对照实现。

    输入依赖 α_t ⇒ LTV，状态 (M,D) float64，与 SGC 谱态同形同预算；
    返回 (L,D) f32。不新增算子/状态/参数。
    """
    if not available:
        raise RuntimeError('libsgc_fast.so 未构建：先运行 ./build_fast.sh')
    x, Cmat, Wdelta = _f32(x), _f32(Cmat), _f32(Wdelta)
    bias = np.ascontiguousarray(bias, dtype=np.float64)
    L, D = x.shape
    M = Cmat.shape[0]
    if Wdelta.shape != (D, M) or bias.shape != (M,):
        raise ValueError('sgc_selective_scan 参数 shape 不匹配')
    out = np.empty((L, D), dtype=F32)
    rc = _lib.sgc_selective_scan(_ptr(x), _ptr(Cmat), _ptr(Wdelta),
                                 bias.ctypes.data_as(_ct.POINTER(_ct.c_double)),
                                 L, D, M, _ptr(out))
    if rc != 0:
        raise ValueError('sgc_selective_scan 参数非法')
    return out

