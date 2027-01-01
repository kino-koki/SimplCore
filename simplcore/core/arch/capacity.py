# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-

"""容量利用（Capacity Utilization）——治"给了容量不用"的训练侧约束.

背景（见 README「追平、差距，以及为什么仍是 SGC」与 docs/CAPACITY_UTILIZATION.md）：
SGC 的序列混合是 ``u = in_proj(h) * sigmoid(gate_proj(h))``——逐基（per-basis）
sigmoid 门 × M 个阻尼振荡基。结构上给了 M 维表达力，但实测反复出现
**自由度退回均匀解**：路由熵锁在 ≈ln4、新轴零增益、λ→0.982。根因不是容量不够，
而是**门控坍塌到均匀**——每个 token 把 M 个基等权混合（sigmoid 全≈0.5），
M 个基退化成一个有效核，容量白给。这和 MoE 的"专家坍塌/负载均衡"是同一类病，
但 SGC 的门是逐基 sigmoid（不是归一化路由），所以约束写法不同。

本模块提供**训练侧**的两项辅助损失，都不改架构、不加参数、不引入任何
注意力算子 / 三投影 / 归一化路由 / 位置编码 / 缓存：

1. ``specialization``（逐 token  selectivity）：把每个 token 的门推向"有选择"
   （远离 0.5 的伯努利均匀点）——用伯努利熵 $-\\sum_m [g\\log g+(1-g)\\log(1-g)]$
   度量，最小化它即最大化逐 token 的选择性。防止"每个 token 都把全部基等权混"。
2. ``balance``（跨 token / batch 的利用率）：把每个基在批上的平均使用率推向
   ``target``（默认 0.5），惩罚"死基"（永远≈0）与"常开基"（永远≈1）。
   防止"M 个基里只有 4 个在被用"。

二者方向互补：specialization 让**单个 token 有偏好**，balance 让**不同 token
偏好不同基**，合起来逼出门控的"分工"，把 M 维容量真正用起来。

严重度是**可调标量**，默认 0（完全不影响训练），仅当训练配方显式打开时才计入。
这是一个"到卡上才能验证收益"的训练侧杠杆；本模块只保证数学正确、逐位可控、
默认零影响，不声称任何未实测的加速/质量数字。
"""

from __future__ import annotations

from typing import Dict, Optional

import torch


def _as_float(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.bfloat16, torch.float16) else t


def bernoulli_entropy(gates: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """逐元素的伯努利熵  ``-[g log g + (1-g) log(1-g)]``.

    ``gates`` 取值应在 (0,1)（sigmoid 输出）。均匀点 g=0.5 处熵最大（=ln2），
    两端 g→0/1 熵→0。 shape 不变。
    """
    g = _as_float(gates).clamp(eps, 1.0 - eps)
    return -(g * torch.log(g) + (1.0 - g) * torch.log(1.0 - g))


def specialization_loss(gates: torch.Tensor) -> torch.Tensor:
    """逐 token 选择性损失：最小化 → 每个 token 的门更"尖锐"（远离 0.5）.

    ``gates``: (..., M) 的 sigmoid 门值。对最后一维（基维）求伯努利熵再取均值。
    返回标量。均匀（全 0.5）时取得最大值 ln2；完全选择（全 0/1）时为 0。
    """
    ent = bernoulli_entropy(gates)          # (..., M)
    return ent.mean()


def balance_loss(gates: torch.Tensor, target: float = 0.5) -> torch.Tensor:
    """跨 token 利用率损失：最小化 → 每个基的平均使用率贴近 ``target``.

    对除最后一维外的所有维求均值（即"每个基在 batch×seq 上的平均激活率"），
    惩罚偏离 ``target``：死基（→0）与常开基（→1）都被推回 target。返回标量。
    """
    g = _as_float(gates)
    per_basis = g.mean(dim=tuple(range(g.ndim - 1)))      # (M,)
    t = g.new_full(per_basis.shape, float(target))
    return ((per_basis - t) ** 2).mean()


class CapacityUtilizationLoss:
    """可调用的容量利用损失聚合器（无参数，纯函数式）.

    Args:
        specialization: 逐 token 选择性项系数（≥0）。0 关闭该项。
        balance: 跨 token 利用率项系数（≥0）。0 关闭该项。
        balance_target: 每个基目标平均使用率（默认 0.5）。

    调用 ``loss(gates)`` 返回加权标量；``gates`` 为 (..., M) 的 sigmoid 门值。
    ``terms(gates)`` 返回各项未加权读数，便于日志/校准（不进反向）。
    两项系数都为 0 时 ``loss`` 恒返回 0（且不做任何计算图的额外保留）。
    """

    def __init__(self, specialization: float = 0.0, balance: float = 0.0,
                 balance_target: float = 0.5) -> None:
        self.specialization = float(specialization)
        self.balance = float(balance)
        self.balance_target = float(balance_target)
        if self.specialization < 0 or self.balance < 0:
            raise ValueError("specialization / balance 系数必须 ≥ 0")

    def enabled(self) -> bool:
        return self.specialization > 0.0 or self.balance > 0.0

    def terms(self, gates: torch.Tensor) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.specialization > 0.0:
            out["specialization"] = float(specialization_loss(gates).detach().cpu())
        if self.balance > 0.0:
            out["balance"] = float(
                balance_loss(gates, self.balance_target).detach().cpu())
        return out

    def __call__(self, gates: torch.Tensor) -> torch.Tensor:
        if not self.enabled():
            return gates.new_zeros(())
        total = gates.new_zeros(())
        if self.specialization > 0.0:
            total = total + self.specialization * specialization_loss(gates)
        if self.balance > 0.0:
            total = total + self.balance * balance_loss(gates, self.balance_target)
        return total


class GateCache:
    """训练期门控缓存：收集各层各步的门值供容量损失消费（推理/默认不启用）.

    设计：mixer 在 ``self.training`` 且缓存被挂上时把当层门值 append 进来；
    训练循环在每个优化步 ``drain()`` 取出并拼接（带梯度）算损失，随后清空。
    ``enabled=False``（默认）时 mixer 完全不触碰，零开销、逐位等价。
    """

    def __init__(self, enabled: bool = False, max_items: Optional[int] = None) -> None:
        self.enabled = bool(enabled)
        self.max_items = max_items
        self._items = []

    def push(self, gates: torch.Tensor) -> None:
        if not self.enabled:
            return
        # 只保留门值张量（带梯度）；调用方负责在优化步内 drain
        self._items.append(gates)

    def drain(self):
        """取出并清空。返回拼接后的张量（保留梯度）或 None（无内容/未启用）。"""
        if not self.enabled or not self._items:
            self._items = []
            return None
        import torch as _torch
        items = self._items
        self._items = []
        try:
            return _torch.cat(items, dim=0)
        except Exception:
            # shape 不齐（不同层 M 不同）时返回列表，交由调用方逐项处理
            return items

    def clear(self) -> None:
        self._items = []

    def __len__(self) -> int:
        return len(self._items)


def attach_gate_cache(model, enabled: bool = True) -> int:
    """给模型内所有带 ``gate_cache`` 的 mixer 挂上/摘下门控缓存.

    返回被处理的 mixer 数量。训练脚本在构建模型后调用一次
    ``attach_gate_cache(model, True)``，优化步内用
    ``collect_and_compute(model, loss_fn)`` 取损失，收尾 ``enabled=False`` 摘下。
    """
    n = 0
    for m in model.modules():
        cache = getattr(m, "gate_cache", None)
        if cache is not None:
            cache.enabled = bool(enabled)
            cache.clear()
            n += 1
    return n


def collect_gates(model):
    """汇总模型内所有 mixer 缓存的门值。返回拼接张量或 list 或 None。"""
    import torch as _torch
    chunks = []
    flat_ok = True
    for m in model.modules():
        cache = getattr(m, "gate_cache", None)
        if cache is None or not cache.enabled:
            continue
        got = cache.drain()
        if got is None:
            continue
        if isinstance(got, _torch.Tensor):
            chunks.append(got)
        else:
            flat_ok = False
            chunks.extend(got)
    if not chunks:
        return None
    if flat_ok:
        try:
            return _torch.cat(chunks, dim=0)
        except Exception:
            return chunks
    return chunks


def collect_and_compute(model, loss_fn: "CapacityUtilizationLoss"):
    """从模型收集门值并算容量损失。无内容/未启用时返回 (None, {})。"""
    gates = collect_gates(model)
    if gates is None:
        return None, {}
    if isinstance(gates, list):
        import torch as _torch
        total = gates[0].new_zeros(())
        terms = {}
        for g in gates:
            t = loss_fn(g)
            total = total + t
        return total, loss_fn.terms(gates[0])
    return loss_fn(gates), loss_fn.terms(gates)


__all__ = [
    "bernoulli_entropy",
    "specialization_loss",
    "balance_loss",
    "CapacityUtilizationLoss",
    "GateCache",
    "attach_gate_cache",
    "collect_gates",
    "collect_and_compute",
]
