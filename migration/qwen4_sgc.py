# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""把一层全注意力拟合成**因果低秩 FIR 谱卷积**，以及运行时的模块替换.

为什么不用"频域逐点相乘"
------------------------
先写了一版 FFT 分带拟合，本地 512 token 合成信号上测出两个硬问题：

1. 频带平均把相邻频点混在一起，时域表现为**振铃**——改最后一个 token，
   前面 token 的输出跟着变 0.0127，因果性破了；
2. 逐频点闭式解是 (D×D) 规模、D=2048、1025 个频点，每层体积 GB 级，装不进包。

所以换成**时域低秩因果 FIR**：``y_t = Σ_{lag<L} K[lag] · (U x_{t-lag})``。
这个形式天生因果（只回看 L-1 步）、天生 O(1) 流式（留 L 个 r 维状态）、
体积只有 ``L·r·D`` 个数（L=16/r=16/D=2048 时 2 MB）。

拟合仍是闭式（岭回归，不做反向传播），10 层十几秒能跑完：把
``[x_t, x_{t-1}, …, x_{t-L+1}]`` 的 r 维投影拼成特征，解 ``(L·r)×(L·r)`` 线性系统，
所有输出维共用同一个 Gram。

已知边界（不粉饰）
------------------
注意力是**内容相关**的（softmax(QK) 随输入变），线性 FIR 只能拟合"这批捕获 token
上的平均传输"。所以捕获语料要杂、PPL 必须实测；PPL 不过就退回"只换 k/v 投影、
保留 o 投影"的保守版，而不是硬说迁移成功。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────── 拟合（闭式岭回归） ──────────────────────────
def fit_causal_fir(x: torch.Tensor, y: torch.Tensor, *, rank: int = 16,
                   taps: int = 16, ridge: float = 1e-2,
                   causal: bool = True) -> Dict[str, torch.Tensor]:
    """``x/y``: (N, D) float32 → ``{"proj": (D,r), "kern": (L,r,D), "taps", "rank"}``."""
    if x.dim() != 2 or y.shape != x.shape:
        raise ValueError(f"x/y 形状要一致，得到 {tuple(x.shape)} / {tuple(y.shape)}")
    n, d = x.shape
    u, s, vh = torch.linalg.svd(x.float(), full_matrices=False)
    r = max(1, min(rank, int((s > 1e-8).sum())))
    proj = vh[:r].T.contiguous()                       # (D, r)
    xp = x.float() @ proj                              # (N, r)

    feats = _shift_stack(xp, taps, causal)             # (N, L, r)
    feats = feats.reshape(n, taps * r)
    gram = feats.T @ feats + ridge * torch.eye(taps * r)
    sol = torch.linalg.solve(gram, feats.T @ y.float())       # (L*r, D)
    kern = sol.reshape(taps, r, d).contiguous()
    return {"proj": proj, "kern": kern, "taps": torch.tensor(taps),
            "rank": torch.tensor(r), "causal": torch.tensor(bool(causal))}


def _shift_stack(xp: torch.Tensor, taps: int, causal: bool) -> torch.Tensor:
    """把 ``xp`` 堆成 (N, L, r)：因果版只回看；双向版前后各半（视觉塔用）."""
    n = xp.shape[0]
    if causal:
        return torch.stack([F.pad(xp, (0, 0, lag, 0))[:n] for lag in range(taps)], dim=1)
    half = taps // 2
    out = []
    for lag in range(-half, taps - half):
        if lag >= 0:
            out.append(F.pad(xp, (0, 0, lag, 0))[:n])
        else:
            out.append(F.pad(xp, (0, 0, 0, -lag))[-lag:])
    return torch.stack(out, dim=1)


class SGCConvMixer(nn.Module):
    """运行时替换件：接口对齐 HF 的 attention 模块（返回 ``(out, None)``）."""

    def __init__(self, hidden: int, kern: torch.Tensor, proj: torch.Tensor,
                 taps: int, causal: bool = True, out_arity: int = 2,
                 scales: int = 1, factor: int = 16) -> None:
        super().__init__()
        # scales>1 走多速率金字塔（10M 上下文），=1 就是原始单级 FIR
        self.scales = int(scales)
        self.factor = int(factor)
        self._msf = None
        self._stream_mode = False
        self._live = None
        self.hidden = hidden
        self.taps = int(taps)
        self.causal = bool(causal)
        # HF 各版本对 attention 返回元组的要求不同（2 元 / 3 元），装配时按实测选
        self.out_arity = int(out_arity)
        self.register_buffer("proj", proj.float())
        self.register_buffer("kern", kern.float())
        if self.scales > 1:                    # 提前建好，span 等属性可直接查
            from simplcore.sgc.context import MultiScaleFIR
            self._msf = MultiScaleFIR(self.kern, self.proj, self.taps,
                                      scales=self.scales, factor=self.factor,
                                      out_dim=self.kern.shape[-1])


    def reset_stream(self):
        self._live = None

    def forward(self, hidden_states, *args, **kwargs):
        if self._live is not None or (self.scales > 1 and self._stream_mode):
            # 流式：一次一个 token，金字塔状态自己往前滚（10M 上下文就是靠这条）
            x = hidden_states
            sq = x.dim() == 2
            x = x.unsqueeze(0) if sq else x
            if x.shape[1] != 1:
                raise RuntimeError(f"流式模式下只接受单 token，收到 {tuple(x.shape)}")
            if self._msf is None:
                from simplcore.sgc.context import MultiScaleFIR
                self._msf = MultiScaleFIR(self.kern, self.proj, self.taps,
                                          scales=self.scales, factor=self.factor,
                                          out_dim=self.kern.shape[-1])
            if self._live is None:
                self._live = self._msf.init_state(x.shape[0], device=x.device)
            y, self._live = self._msf.push(x[:, 0], self._live)
            out = y.unsqueeze(1)
            out = out.squeeze(0) if sq else out
            return (out, None) if self.out_arity == 2 else (out, None, None)
        if self.scales > 1 and hidden_states.dim() >= 2 and hidden_states.shape[-2] > 0:
            x2 = hidden_states
            sq = x2.dim() == 2
            x2 = x2.unsqueeze(0) if sq else x2
            ys = []
            for b in range(x2.shape[0]):
                st = None
                seq = []
                for t in range(x2.shape[1]):
                    y, st = self.step(x2[b, t:t + 1], st)
                    seq.append(y)
                ys.append(torch.cat(seq, 0))
            out = torch.stack(ys, 0)
            out = out.squeeze(0) if sq else out
            return (out, None) if self.out_arity == 2 else (out, None, None)
        x = hidden_states
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        b, n, d = x.shape
        xp = torch.einsum("bnd,dr->bnr", x.float(), self.proj)      # (B,N,r)
        feats = _shift_stack(xp[0], self.taps, self.causal).unsqueeze(0)   # (1,N,L,r)
        y = torch.einsum("bnlr,lrd->bnd", feats, self.kern)
        y = y.to(x.dtype)
        out = y.squeeze(0) if squeeze else y
        return (out, None) if self.out_arity == 2 else (out, None, None)

    # ---- 流式：只留 L 个 r 维历史，状态 O(1) ----
    def step(self, x_t: torch.Tensor, state) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.scales > 1:                                   # 多速率金字塔（10M）
            if self._msf is None:
                from simplcore.sgc.context import MultiScaleFIR
                self._msf = MultiScaleFIR(self.kern, self.proj, self.taps,
                                          scales=self.scales, factor=self.factor,
                                          out_dim=self.kern.shape[-1])
            st = state if state is not None else self._msf.init_state(
                x_t.shape[0], device=x_t.device, dtype=torch.float32)
            return self._msf.push(x_t, st)
        b, d = x_t.shape
        xp = x_t.float() @ self.proj
        hist = (state if state is not None
                else torch.zeros(b, self.taps, xp.shape[-1], device=x_t.device))
        hist = torch.cat([xp.unsqueeze(1), hist[:, :-1]], dim=1)
        y = torch.einsum("blr,lrd->bd", hist, self.kern)
        return y.to(x_t.dtype), hist


# ────────────────────────── 运行时替换 ──────────────────────────
def patch_model(model, payload: Dict[int, dict], *, verbose: bool = True,
                arity: int = 2, scales: int = 6, factor: int = 16) -> int:
    """``scales>1`` 时装多速率金字塔（10M 上下文）；``scales=1`` 退回单级 FIR."""
    """把 payload 里每层的谱核装进对应 decoder layer，替换 ``self_attn``."""
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        raise RuntimeError("找不到 model.layers，模型结构与预期不符")
    n = 0
    for i, spec in payload.items():
        layer = layers[i]
        # transformers 5.x 有的实现叫 attn，有的叫 self_attn，两种都认
        attr = "self_attn" if hasattr(layer, "self_attn") else ("attn" if hasattr(layer, "attn") else None)
        if attr is None:
            raise RuntimeError(f"第 {i} 层既没有 self_attn 也没有 attn")
        old = getattr(layer, attr)
        hidden = (getattr(old, "head_dim", 0) * getattr(old, "num_heads", 0)) \
            or getattr(layer, "hidden_size", 2048)
        mixer = SGCConvMixer(hidden, spec["kern"], spec["proj"], int(spec["taps"]),
                             bool(spec.get("causal", torch.tensor(True)).item()),
                             out_arity=arity, scales=scales, factor=factor)
        try:
            dev = next(old.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        mixer = mixer.to(dev)
        setattr(layer, attr, mixer)
        n += 1
        if verbose:
            print(f"  [patch] layer {i}: attention -> SGCConvMixer "
                  f"(L={mixer.taps}, rank={mixer.proj.shape[1]}, "
                  f"{mixer.kern.numel() * 4 / 2 ** 20:.1f} MB)", flush=True)
    return n


def patch_vision(model, payload: Dict[int, dict], *, verbose: bool = True) -> int:
    """视觉塔：把每块的 ``attn`` 换成**双向**谱卷积（看视频没有因果约束）."""
    vit = None
    for name, mod in model.named_modules():
        if "visual" in name and hasattr(mod, "blocks"):
            vit = mod
            break
    if vit is None:
        raise RuntimeError("找不到视觉塔（含 visual 且带 blocks 的模块）")
    n = 0
    for i, spec in payload.items():
        blk = vit.blocks[i]
        old = getattr(blk, "attn", None) or getattr(blk, "self_attn", None)
        if old is None:
            raise RuntimeError(f"视觉块 {i} 没有 attn")
        hidden = getattr(old, "hidden_size", None) or getattr(old, "embed_dim", 1152)
        mixer = SGCConvMixer(hidden, spec["kern"], spec["proj"], int(spec["taps"]),
                             causal=False)
        try:
            dev = next(old.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")
        mixer = mixer.to(dev)
        if hasattr(blk, "attn"):
            blk.attn = mixer
        else:
            blk.self_attn = mixer
        n += 1
        if verbose:
            print(f"  [patch/vision] block {i} -> 双向 SGC (L={mixer.taps}, "
                  f"rank={mixer.proj.shape[1]})", flush=True)
    return n


def payload_mb(payload: Dict[int, dict]) -> float:
    return round(sum(v["kern"].numel() + v["proj"].numel() for v in payload.values())
                 * 4 / 2 ** 20, 1)


def save_payload(payload: Dict[int, dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    blob = {f"layer{i}": {k: (v if not torch.is_tensor(v) else v.clone())
                          for k, v in spec.items()} for i, spec in payload.items()}
    p = out_dir / "sgc_filters.pt"
    torch.save(blob, p)
    return p


def load_payload(path: Path) -> Dict[int, dict]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return {int(k.replace("layer", "")): v for k, v in blob.items()}
