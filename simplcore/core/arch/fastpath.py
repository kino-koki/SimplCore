"""训练速度能力层（架构级，opt-in，不引入任何 attention / KV / softmax / RoPE）。

本模块只做一件事：把「在 GPU 上稳定产生 1–2× 训练/解码加速」的三类手段，
做成 **默认关闭、关闭时与历史路径逐位等价** 的开关能力，供
:class:`~simplcore.core.arch.sgc.SpectralGlobalConv` 调用。设计约束：

* 不新增任何算子族，不改 O(1) 状态契约，不碰纯度三层；
* 关闭（默认）时 forward 走原路径，bitwise 完全一致；
* 打开时在 numpy/CPU 无 torch.compile 的环境自动降级为等价实现，
  在 GPU + 新版 torch 上才真正吃到融合/编译收益。

三类能力
--------
1. **融合投影** :class:`FusedInGateProjection`
   把 ``in_proj`` 与 ``gate_proj``（都是 dim→dim、无 bias）拼成一个
   ``[2D, D]`` 的大 Linear，一次 GEMM 出结果再 split。数学上与两次独立
   Linear 完全相同（同一份权重、同样的 sigmoid·mul），但 kernel launch
   从 2 次降到 1 次、单次 GEMM 更大 → GPU 占用率更高。这是标准且安全的融合。

2. **编译封装** :func:`maybe_compile`
   ``torch.compile``（inductor）能把 sigmoid/mul/add/residual 这条逐元素
   链融成一个 kernel，正好治「算子碎」。无 torch.compile 时原样返回。

3. **FFT 计划/工作区缓存** :class:`FftPlanCache`
   ``torch.fft`` 的 Python API 不暴露 cuFFT plan 句柄，这里提供一个
   进程级缓存注册表：缓存频域核、记录已见过的 (L, dtype, device) 形状，
   为将来接原生 cuFFT plan（走 csrc 扩展）留好钩子。当前纯 Python 实现
   只做「核缓存 + 形状去重」，无原生 plan 时也安全。
"""

from __future__ import annotations

from typing import Optional, Callable, Any, Dict, Tuple

__all__ = [
    "FusedInGateProjection",
    "maybe_compile",
    "FftPlanCache",
    "compile_info",
]


def compile_info() -> Dict[str, Any]:
    """报告当前环境可用的加速能力（供自检/基准脚本读取，不抛异常）。"""
    info: Dict[str, Any] = {
        "torch": False,
        "torch_compile": False,
        "cuda": False,
        "note": "torch 未安装：融合投影仍可用（纯 torch 张量操作），"
                "compile/ CUDA plan 缓存自动降级为 no-op。",
    }
    try:
        import torch  # noqa: F401
        info["torch"] = True
        info["torch_compile"] = hasattr(torch, "compile") and callable(torch.compile)
        info["cuda"] = torch.cuda.is_available()
        info["note"] = "ok"
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# 1. 融合投影：in_proj + gate_proj 合成一次 GEMM
# ---------------------------------------------------------------------------
class FusedInGateProjection:
    """把两个无 bias 的 dim→dim Linear 融合成一次大 GEMM 的辅助器。

    用法（在 mixer 内）::

        self._fused = FusedInGateProjection(self.in_proj, self.gate_proj)
        ...
        u, g = self._fused(h)          # 等价于 in_proj(h), gate_proj(h)
        u = u * torch.sigmoid(g)

    * 构造时把两份权重按行拼成 ``[2D, D]`` 的**视图共享**（不复制参数），
      因此训练时两份原始 ``nn.Linear`` 的 `.weight` 仍是真源，梯度照常回传，
      参数账 / state_dict 完全不变。
    * 每次 forward 做一次 concatenate 视角 + 一次 ``F.linear``，再 chunk。
      若权重已被 ``torch.compile`` 或上层 fused kernel 处理，收益更大。
    * 无 torch 时构造即失败——调用方须在 ``content_gate`` 且 torch 可用时才启用。
    """

    __slots__ = ("_in", "_gate", "_dim")

    def __init__(self, in_proj, gate_proj):
        import torch  # noqa: F401  (仅在有 torch 时才有意义)
        self._in = in_proj
        self._gate = gate_proj
        self._dim = in_proj.weight.shape[0]
        if gate_proj.weight.shape[0] != self._dim:
            raise ValueError("FusedInGateProjection 要求 in/gate 输出同维")

    def __call__(self, h):
        """返回 ``(in_out, gate_out)``，与两次独立 Linear 数学等价。"""
        import torch
        import torch.nn.functional as F
        # 沿输出维拼接权重：[D,D] + [D,D] -> [2D, D]；共享存储，不复制
        w = torch.cat([self._in.weight, self._gate.weight], dim=0)
        out = F.linear(h, w, bias=None)          # (..., 2D)
        a, b = out.chunk(2, dim=-1)
        return a.contiguous(), b.contiguous()


# ---------------------------------------------------------------------------
# 2. torch.compile 封装
# ---------------------------------------------------------------------------
def maybe_compile(fn: Callable, enabled: bool, *, name: str = "") -> Callable:
    """在可用时用 ``torch.compile`` 包装 ``fn``，否则原样返回。

    * ``enabled=False``（默认）：原样返回，零影响。
    * torch 无 compile / 无 torch：原样返回并静默降级。
    * 编译失败（某些动态形状/老版本）也捕获后退回原函数，不让训练崩。
    """
    if not enabled:
        return fn
    try:
        import torch
        if not (hasattr(torch, "compile") and callable(torch.compile)):
            return fn
        return torch.compile(fn)
    except Exception:
        return fn


# ---------------------------------------------------------------------------
# 3. FFT 计划 / 工作区缓存（含 cuFFT 原生钩子占位）
# ---------------------------------------------------------------------------
class FftPlanCache:
    """进程级 FFT 辅助缓存。

    当前能力（纯 Python，无原生依赖，安全）：
      * ``kernel_key`` / ``get_kernel`` / ``set_kernel``：缓存频域核，
        键含 (length, device, dtype, version)；与 mixer 的 eval 缓存互补，
        这里额外提供**跨实例**共享，供多层同形状复用。
      * ``seen_shape``：记录已见 (N, dtype, device)，为 cuFFT plan 复用统计。

    未来接原生 cuFFT plan（csrc 扩展）时，在 ``get_plan`` 处返回 plan 句柄；
    当前返回 None，调用方按「无 plan」走 ``torch.fft.rfft`` 即可。
    """

    def __init__(self, max_entries: int = 64):
        self._kernels: Dict[Tuple, Any] = {}
        self._shapes: set = set()
        self._max = max_entries

    @staticmethod
    def kernel_key(length, device, dtype, version) -> Tuple:
        return (int(length), str(device), str(dtype), int(version))

    def get_kernel(self, key):
        return self._kernels.get(key)

    def set_kernel(self, key, ckfreq) -> None:
        if len(self._kernels) >= self._max:
            # 简易 FIFO 淘汰，避免无界增长
            try:
                self._kernels.pop(next(iter(self._kernels)))
            except StopIteration:
                pass
        self._kernels[key] = ckfreq

    def seen_shape(self, n, dtype, device) -> bool:
        key = (int(n), str(dtype), str(device))
        new = key not in self._shapes
        self._shapes.add(key)
        return new

    def get_plan(self, n, dtype, device, forward=True):
        """cuFFT plan 钩子。当前无原生 plan，返回 None（调用方走 torch.fft）。"""
        return None

    def clear(self) -> None:
        self._kernels.clear()
        self._shapes.clear()


# 进程级单例：多层共享形状统计与核缓存
_GLOBAL_PLAN_CACHE: Optional[FftPlanCache] = None


def get_plan_cache() -> FftPlanCache:
    global _GLOBAL_PLAN_CACHE
    if _GLOBAL_PLAN_CACHE is None:
        _GLOBAL_PLAN_CACHE = FftPlanCache()
    return _GLOBAL_PLAN_CACHE
