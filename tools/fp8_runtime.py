# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""FP8 权重的前向直读：不还原成 bf16，边算边反量化（W8A16）.

为什么不在加载时反量化
----------------------
33B 稠密模型反量化回 bf16 就是 66 GB，一块 64 GB 卡放不下，白压。
所以把 `nn.Linear` 换成 `FP8Linear`：权重**以 fp8 存在显存里**（约 34 GB），
每次 forward 取 `w.to(dtype) * scale` 再走 GEMM。代价是每层一次元素级转换，
换来的是**装得下**。

用法
----
    from tools.fp8_runtime import load_fp8_causal
    m = load_fp8_causal("/root/models/nb43_fp8", device="cuda")
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FP8Linear(nn.Module):
    """fp8 权重 + 每输出通道 scale；前向时逐次反量化。"""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features,
                                               dtype=torch.float8_e4m3fn), requires_grad=False)
        self.scale = nn.Parameter(torch.ones(out_features, 1), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w, self.bias)

    @classmethod
    def from_fp8(cls, w: torch.Tensor, scale: torch.Tensor, bias=None) -> "FP8Linear":
        lin = cls(w.shape[1], w.shape[0], bias=bias is not None)
        lin.weight.data = w
        lin.scale.data = scale.reshape(-1, 1).float()
        if bias is not None:
            lin.bias.data = bias
        return lin

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, fp8=1B+per-channel"


def _weight_map(dst: Path) -> dict[str, str]:
    p = dst / "model.safetensors.index.json"
    if p.exists():
        return json.loads(p.read_text())["weight_map"]
    single = sorted(dst.glob("*.safetensors"))
    if len(single) != 1:
        raise SystemExit(f"[fp8] 无法定位权重：{dst} 有 {len(single)} 个 safetensors 且无 index")
    return {"*": single[0].name}


class _ShardReader:
    """按需读 shard，最多留 2 个在内存（单个 shard 4~5 GB，够用）。"""

    def __init__(self, dst: Path, wmap: dict[str, str], cache: int = 2):
        self.dst, self.wmap, self.n, self.cache = dst, wmap, 0, cache
        self.sd: dict[str, dict] = {}

    def fn(self, name: str) -> str:
        return self.wmap.get(name) or self.wmap["*"]

    def get(self, name: str) -> torch.Tensor:
        fn = self.fn(name)
        if fn not in self.sd:
            from safetensors.torch import load_file
            if len(self.sd) >= self.cache:
                self.sd.pop(next(iter(self.sd)))
            self.sd[fn] = load_file(str(self.dst / fn), device="cpu")
        return self.sd[fn][name]

    def get_scale(self, name: str) -> torch.Tensor | None:
        fn = self.fn(name)
        p = self.dst / (fn + ".scales")
        if not p.exists():
            return None
        from safetensors.torch import load_file
        sd = load_file(str(p), device="cpu")
        return sd[name] if name in sd else None          # keep 名单里的张量没有 scale


def load_fp8_causal(dst: str | Path, device: str = "cuda", dtype=torch.bfloat16,
                    trust_remote_code: bool = False):
    """按 config 建骨架（meta）→ 逐张量填 fp8/bf16 权重。峰值显存 ≈ 模型 fp8 体积。"""
    from transformers import AutoConfig, AutoModelForCausalLM

    dst = Path(dst)
    cfg = AutoConfig.from_pretrained(str(dst), trust_remote_code=trust_remote_code)
    meta = json.loads((dst / "QUANT.json").read_text())
    keep = [k for k in meta["keep"]]
    reader = _ShardReader(dst, _weight_map(dst))

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=trust_remote_code)

    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            # 根层（如 lm_head）没有父名，必须挂在 model 上，否则会挂成 lm_head.lm_head
            parent = model if "." not in name else model.get_submodule(name.rsplit(".", 1)[0])
            setattr(parent, name.rsplit(".", 1)[-1],
                    FP8Linear(mod.in_features, mod.out_features, bias=mod.bias is not None))
    model = model.to_empty(device="cpu")

    quant = plain = 0
    # ① 先把每个 fp8 线性层的 weight + scale 装上（它们不是 checkpoint 里的普通参数）
    fp8_names = [n for n, m in model.named_modules() if isinstance(m, FP8Linear)]
    for base in fp8_names:
        mod = model.get_submodule(base)
        wname = base + ".weight"
        sc = reader.get_scale(wname)
        if sc is None:                                       # keep 规则下存的是 bf16
            mod.weight.data = reader.get(wname).to(device, dtype=dtype)
            mod.scale.data = torch.ones(mod.out_features, 1)  # 反量化恒等
            plain += 1
            continue
        mod.weight.data = reader.get(wname).to(device)
        mod.scale.data = sc.to(device).float().reshape(-1, 1)
        quant += 1
    # ② 其余参数（embed / norm / lm_head / bias）按名字装
    fp8_owner = {n: model.get_submodule(n.rsplit(".", 1)[0]) for n in fp8_names} if False else None
    for name, p in list(model.named_parameters()):
        owner = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else None
        if isinstance(owner, FP8Linear):
            continue                                         # ①② 已处理
        raw = reader.get(name)
        p.data = raw.to(device, dtype=dtype) if p.is_floating_point() else raw.to(device)
        plain += 1
        del raw

    model.eval()
    print(f"[fp8] 装好 {dst.name}：fp8 线性层 {quant} 个、其余张量 {plain} 个，"
          f"keep={keep}")
    return model


__all__ = ["FP8Linear", "load_fp8_causal"]
