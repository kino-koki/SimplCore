# -*- coding: utf-8 -*-
"""极小 reverse-mode 自动微分（纯 numpy，无 torch 依赖）。

生产级训练底座：三臂共享同一套算子、同一 tape、同一 Adam，
使「公平对照」在梯度实现层面也成立。每个训练 step 后清空 tape
（截断 BPTT，与 --train-chunk 块间 detach 同口径），内存与 L 无关。

支持算子：+ - * / @ T、sum/mean、exp/log、sigmoid/tanh/relu、
softmax、logsumexp、reshape/transpose、concat、slice、指数掩码。
"""
from __future__ import annotations
import numpy as np


def _cast_like(g, ref):
    """复数梯度回传实数 Tensor 时取实部（FFT/DFT 并行路径所需）。"""
    if np.iscomplexobj(g) and not np.iscomplexobj(ref):
        return np.asarray(g).real
    return g


class Tensor:
    __slots__ = ("data", "grad", "req", "_backward", "_children", "name",
                 "__weakref__")

    def __init__(self, data, req=False, _children=(), _backward=None, name=None):
        self.data = np.asarray(data, dtype=(np.complex128 if np.iscomplexobj(data)
                                            else np.float64))
        self.grad = np.zeros_like(self.data) if req else None
        self.req = bool(req)
        self._children = tuple(_children)
        self._backward = _backward
        self.name = name

    # -- 构造 -------------------------------------------------------------
    @staticmethod
    def param(arr, name=None):
        return Tensor(arr, req=True, name=name)

    @property
    def shape(self): return self.data.shape

    def numpy(self): return self.data

    # -- 基础算子 ---------------------------------------------------------
    def _bin(self, other, out, grad_a, grad_b):
        b = other if isinstance(other, Tensor) else Tensor(other)
        req = self.req or b.req
        t = Tensor(out, req=req, _children=(self, b))
        if req:
            def bw():
                if self.req: self.grad += grad_a(t.grad)
                if b.req: b.grad += grad_b(t.grad)
            t._backward = bw
        return t

    def __add__(self, o):
        y = o.data if isinstance(o, Tensor) else np.asarray(o)
        return self._bin(o, self.data + y,
                         lambda g: _reduce(g, self.shape),
                         lambda g: _reduce(g, (o.shape if isinstance(o, Tensor) else np.shape(y))))

    def __radd__(self, o): return self.__add__(o)

    def __neg__(self): return self * -1.0

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Tensor) else Tensor(o)))

    def __rsub__(self, o): return (o if isinstance(o, Tensor) else Tensor(o)) + (-self)

    def __mul__(self, o):
        y = o.data if isinstance(o, Tensor) else np.asarray(o)
        sh = o.shape if isinstance(o, Tensor) else np.shape(y)
        # 约定（与既有实数台逐位一致）：Tensor.grad 存 ∂L/∂x + i∂L/∂y，
        # 全纯 f 的回传为 g·conj(f')；实数目标接收复数梯度时取实部。
        return self._bin(o, self.data * y,
                         lambda g: _cast_like(_reduce(g * np.conj(y), self.shape), self.data),
                         lambda g: _cast_like(_reduce(g * np.conj(self.data), sh), y))

    def __rmul__(self, o): return self.__mul__(o)

    def __truediv__(self, o):
        # 分母是 Tensor 时必须进 tape：旧实现只取 .data 求倒数，把分母的
        # 梯度整条丢弃（解析归一化 gain_mode="l2" 正踩在这条路径上）。
        if not isinstance(o, Tensor):
            return self * (np.asarray(o) ** -1)
        b = o
        t = Tensor(self.data / b.data, req=(self.req or b.req),
                   _children=(self, b))
        if t.req:
            def bw():
                g = t.grad
                cb = np.conj(b.data)
                if self.req:
                    self.grad += _cast_like(_reduce(g / cb, self.shape), self.data)
                if b.req:
                    b.grad += _cast_like(
                        _reduce(-g * np.conj(self.data) / (cb ** 2), b.shape), b.data)
            t._backward = bw
        return t

    def __rtruediv__(self, o):
        return Tensor(np.asarray(o)) / self

    def __matmul__(self, o):
        assert isinstance(o, Tensor)
        a, b = self.data, o.data
        t = Tensor(a @ b, req=self.req or o.req, _children=(self, o))
        if t.req:
            def bw():
                g = t.grad
                if self.req:
                    ga = g @ np.conj(np.swapaxes(b, -1, -2))
                    while ga.ndim > a.ndim: ga = ga.sum(axis=0)
                    self.grad += _cast_like(_reduce(ga, a.shape), self.data)
                if o.req:
                    gb = np.conj(np.swapaxes(a, -1, -2)) @ g
                    while gb.ndim > b.ndim: gb = gb.sum(axis=0)
                    o.grad += _cast_like(_reduce(gb, b.shape), o.data)
            t._backward = bw
        return t

    @property
    def T(self):
        t = Tensor(self.data.T, req=self.req, _children=(self,))
        if self.req:
            t._backward = lambda: setattr(self, 'grad', self.grad + _cast_like(t.grad.T, self.data))
        return t

    # -- 激活 / 归约 ------------------------------------------------------
    def _un(self, out, der):
        t = Tensor(out, req=self.req, _children=(self,))
        if self.req:
            t._backward = lambda: setattr(self, 'grad', self.grad + _cast_like(der(t.grad), self.data))
        return t

    def sum(self, axis=None):
        t = Tensor(self.data.sum(axis=axis), req=self.req, _children=(self,))
        if self.req:
            def bw():
                g = t.grad
                if axis is None: self.grad += np.ones_like(self.data) * g
                else:
                    sh = list(self.data.shape)
                    ax = axis if isinstance(axis, tuple) else (axis,)
                    for a in ax: sh[a % len(sh)] = 1
                    self.grad += _cast_like(g.reshape(sh) * np.ones_like(self.data), self.data)
            t._backward = bw
        return t

    def mean(self, axis=None):
        n = self.data.size if axis is None else np.prod([self.data.shape[a] for a in
              (axis if isinstance(axis, tuple) else (axis,))])
        return self.sum(axis=axis) / float(n)

    def exp(self):
        y = np.exp(self.data)
        return self._un(y, lambda g: g * np.conj(y))

    def log(self):
        return self._un(np.log(self.data), lambda g: g / np.conj(self.data))

    def sigmoid(self):
        y = 1.0 / (1.0 + np.exp(-np.clip(self.data, -30, 30)))
        return self._un(y, lambda g: g * y * (1 - y))

    def cos(self):
        y = np.cos(self.data)
        return self._un(y, lambda g: -g * np.sin(self.data))

    def sin(self):
        y = np.sin(self.data)
        return self._un(y, lambda g: g * np.cos(self.data))

    def tanh(self):
        y = np.tanh(self.data)
        return self._un(y, lambda g: g * (1 - y * y))

    def relu(self):
        return self._un(np.maximum(self.data, 0), lambda g: g * (self.data > 0))

    def reshape(self, *sh):
        t = Tensor(self.data.reshape(*sh), req=self.req, _children=(self,))
        if self.req:
            t._backward = lambda: setattr(self, 'grad', self.grad + _cast_like(t.grad.reshape(self.data.shape), self.data))
        return t

    def transpose(self, *axes):
        t = Tensor(self.data.transpose(*axes), req=self.req, _children=(self,))
        if self.req:
            inv = tuple(np.argsort(axes)) if len(axes) > 1 else (0,)
            t._backward = lambda: setattr(self, 'grad', self.grad + _cast_like(t.grad.transpose(*inv), self.data))
        return t

    def __getitem__(self, key):
        t = Tensor(self.data[key], req=self.req, _children=(self,))
        if self.req:
            def bw():
                g = np.zeros_like(self.data); g[key] += t.grad; self.grad += _cast_like(g, self.data)
            t._backward = bw
        return t

    def fft(self, axis=-1):
        """复数 FFT（未归一化）；伴随为 ifft·N，用于 SGC 并行训练路径。"""
        N = self.data.shape[axis]
        out = np.fft.fft(self.data, axis=axis)
        t = Tensor(out, req=self.req, _children=(self,))
        if self.req:
            def bw():
                g = np.fft.ifft(t.grad, axis=axis) * N
                self.grad += _cast_like(g, self.data).real
            t._backward = bw
        return t

    def ifft(self, axis=-1):
        """复数 IFFT（numpy 归一化）；伴随为 fft/N。"""
        N = self.data.shape[axis]
        out = np.fft.ifft(self.data, axis=axis)
        t = Tensor(out, req=self.req, _children=(self,))
        if self.req:
            def bw():
                g = np.fft.fft(t.grad, axis=axis) / N
                self.grad += _cast_like(g, self.data)
            t._backward = bw
        return t

    def real(self):
        """复数 Tensor 取实部（用于 FFT/DFT 并行路径，反向为单位实投影）。"""
        return self._un(np.asarray(self.data).real,
                        lambda g: np.asarray(g, dtype=self.data.dtype))

    def softmax(self, axis=-1):
        z = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(z); y = e / e.sum(axis=axis, keepdims=True)
        t = Tensor(y, req=self.req, _children=(self,))
        if self.req:
            def bw():
                g = t.grad
                self.grad += _cast_like(y * (g - (g * y).sum(axis=axis, keepdims=True)), self.data)
            t._backward = bw
        return t

    # -- 反向 -------------------------------------------------------------
    def backward(self):
        topo, seen = [], set()
        def visit(v):
            if id(v) in seen: return
            seen.add(id(v))
            for c in v._children: visit(c)
            topo.append(v)
        visit(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            if v._backward is None: continue
            # tape 用完即焚：反向闭包常捕获大中间数组（FFT 频谱 / Toeplitz 核），
            # 若保留到下一次 GC 会在长训练里逐步吃到 GB 级；执行后立即断链，
            # 无需 gc.collect，且不改变任何数值结果。
            bw, v._backward = v._backward, None
            bw()
        # 同时断开 _children：反向闭包里若保留了算子中间量，断链后引用计数
        # 立即回收，避免依赖 GC 时机造成长训练内存阶梯式上涨。
        for v in topo: v._children = ()

    def zero_grad(self):
        if self.req: self.grad = np.zeros_like(self.data)


def _reduce(g, shape):
    """把广播后的梯度归约回原形状。"""
    if g.shape == tuple(shape): return g
    while g.ndim > len(shape): g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)


def concat(ts, axis=-1):
    data = np.concatenate([t.data for t in ts], axis=axis)
    out = Tensor(data, req=any(t.req for t in ts), _children=tuple(ts))
    if out.req:
        def bw():
            idx, sizes = 0, [t.data.shape[axis] for t in ts]
            for t, s in zip(ts, sizes):
                if t.req:
                    sl = [slice(None)] * t.data.ndim
                    sl[axis] = slice(idx, idx + s)
                    t.grad += _cast_like(out.grad[tuple(sl)], t.data)
                idx += s
        out._backward = bw
    return out


def tape_nodes(root):
    """拓扑序（供 gradcheck / 诊断）。"""
    out, seen = [], set()
    def v(x):
        if id(x) in seen: return
        seen.add(id(x))
        for c in x._children: v(c)
        out.append(x)
    v(root); return out


def cross_entropy(logits, targets):
    """logits: (B,L,V) Tensor；targets: (B,L) int array。返回平均 nats。"""
    z = logits.data - logits.data.max(axis=-1, keepdims=True)
    e = np.exp(z); p = e / e.sum(axis=-1, keepdims=True)
    idx = np.arange(targets.size).reshape(targets.shape)
    correct = z[np.arange(targets.shape[0])[:, None],
                np.arange(targets.shape[1])[None, :], targets]
    lse = np.log(e.sum(axis=-1, keepdims=True)).squeeze(-1)
    loss = float((lse - correct).mean())
    t = Tensor(np.array(loss), req=logits.req, _children=(logits,))
    if logits.req:
        def bw():
            g = p.copy()
            g[np.arange(targets.shape[0])[:, None],
              np.arange(targets.shape[1])[None, :], targets] -= 1.0
            g /= targets.size
            logits.grad += _cast_like(g * t.grad, logits.data)
        t._backward = bw
    return t


def finite_diff_gradcheck(fn, params, loss_fn, n=6, eps=1e-5, seed=0):
    """随机挑 n 个参数分量做中心差分，返回最大相对误差。"""
    rng = np.random.default_rng(seed)
    base = [p.data.copy() for p in params]
    out = fn()
    loss = loss_fn(out)
    loss.backward()
    ana = [p.grad.copy() for p in params]
    worst = 0.0
    for _ in range(n):
        i = rng.integers(len(params))
        j = tuple(int(rng.integers(s)) for s in params[i].data.shape)
        for p in params: p.zero_grad()
        params[i].data[j] += eps
        lp = float(loss_fn(fn()).data)
        params[i].data[j] -= 2 * eps
        lm = float(loss_fn(fn()).data)
        params[i].data[j] += eps
        num = (lp - lm) / (2 * eps)
        a = float(ana[i][j])
        rel = abs(a - num) / max(1e-8, abs(a) + abs(num))
        worst = max(worst, rel)
    for p, b in zip(params, base): p.data = b
    return worst
