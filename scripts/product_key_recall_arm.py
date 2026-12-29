# -*- coding: utf-8 -*-
# purity: sgc-native
"""§34 谱同源 product-key 召回臂（longctx 召回台的 numpy 实现）。

把 §13 `simplcore/core/arch/spectral_product_memory.py` 的三条机制
平移到 `longctx_sgc_bench` 的纯 numpy `Arm` 接口，以便在同一张召回台上
与历史最强 `sgc-h-long` 做**同口径、同预算、含超长 L 档**的对照：

1. **位码同源化 / content 源**：桶号两个子码都由冻结正交投影作用在
   内容码 `z = val_proj @ x` 上的符号位给出（不是上下文谱态），
   因此写入事件用的前驱桶号与查询用的当前桶号不错开（§13 关键修正）。
   冻结投影是 SGC 压缩码投影同族的正交行组，不是可学 query-key 打分。
2. **product-key 定容表**：`slot = j1*R + j2`，`S=R²` 个定容槽，
   精确整数寻址，O(1)、与 L 无关。无 Q/K/V 三投影、无 softmax 成对
   打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、无随 L 增长的 KV。
3. **门控路由（硬路由，非凸组合）**：严格逐槽校验门命中 ⇒ 用表读出
   **替换**谱态兜底；未命中 ⇒ 平滑退回 SGC 阻尼振荡基谱态。
   这是对 `sgc_blend` 加权融合在召回台 −0.090 负结果的直接修正。
   外加高频碰撞槽选择性淘汰（freq≥θ 且不同 key 碰撞才替换），
   稀有精确绑定 freq=1 永不淘汰 ⇒ 表永远可写、不出现 insert-if-absent 饱和。

纯度分界：极点 ρ/θ 常数、状态转移是确定性 scatter/gather、无输入依赖
状态转移 ⇒ 严格 LTI，与 Mamba selective SSM（LTV）数学分界不变。
"""
from __future__ import annotations
import math

import numpy as np

import longctx_sgc_bench as B

CD, TD, M, D = B.CD, B.TD, B.M, B.D


def _ortho(rng, a, b):
    return B.ortho(rng, a, b)


class ProductKeyRecallArm(B.Arm):
    name = "sgc-pk"

    def __init__(self, R=8, probes=2, gain=12.0, theta=2.0,
                 hash_seed=4242, store_dtype="float32", quant_scale=63.0,
                 inject_only=False):
        self.R = int(R)
        self.S = self.R * self.R
        self.P = int(probes)
        self.gain, self.theta = float(gain), float(theta)
        # 位码由 codec 的冻结 LSH 探针组给出（与 val_proj 同族正交行组），
        # product-key 分解只由 R 决定，无额外位码宽度旋钮。
        # store_dtype：槽表 (v,t) 的存储精度（实现级，不改算子/纯度/位码）。
        #   "float32" 逐位等于 §34 主台；"int8" 为对称量化（scale 固定），
        #   状态账按实际字节计 ⇒ 256 槽从 28768 B 降到 10336 B。
        if store_dtype not in ("float32", "int8"):
            raise ValueError("store_dtype must be float32 | int8")
        self.store_dtype = store_dtype
        self.qscale = float(quant_scale)
        # inject_only=True：step 只返回「命中才非 0」的门控表读出，
        # 供 §35 统一臂把它作为残差注入到 LM 主干（不替换、不凸组合）。
        # 默认 False 逐位等于 §34 主台/诊断台读数。
        self.inject_only = bool(inject_only)

    def _slots(self, z, codec):
        """product-key 分解：SGC 同源内容位码（冻结 LSH）拆成 (j1,j2)。

        位码取自 codec.probe 的符号位（与 val_proj 同族冻结正交行组），
        与 `CollisionAwareHashArm` 同源；不再用外挂正交投影，
        写入事件的前驱位码与查询的当前位码严格不错开。
        """
        bits = (np.stack([p @ z for p in codec.probe]) > 0).astype(np.int64)
        pw = 1 << np.arange(bits.shape[1], dtype=np.int64)
        codes = (bits * pw).sum(-1)
        out = []
        for p in range(self.P):
            c = int(codes[p])
            j1 = c % self.R
            j2 = (c // self.R) % self.R
            out.append(j1 * self.R + j2)
        return np.array(out, dtype=np.int64)

    def _q(self, a):
        return np.clip(np.rint(a * self.qscale), -127, 127).astype(np.int8)

    def _dq(self, a):
        return a.astype(np.float32) / self.qscale

    def init(self):
        dt = np.int8 if self.store_dtype == "int8" else np.float32
        return dict(v=np.zeros((self.S, CD), dt),
                    t=np.zeros((self.S, TD), dt),
                    occ=np.zeros(self.S, bool),
                    freq=np.zeros(self.S, np.float32),
                    ps=np.zeros(self.P, np.int64),
                    pt=np.zeros(TD, np.float32),
                    sgc=np.zeros((2, M, D), np.float32))

    def step(self, st, x, codec):
        z = codec.val_proj @ x                            # (CD,)
        tag = np.tanh(codec.tag_proj @ z)
        tag = tag / (np.linalg.norm(tag) + 1e-9)
        j = self._slots(z, codec)

        # --- SGC 谱态（阻尼振荡基二阶 IIR，严格 LTI）---
        y1, y2 = st["sgc"][0], st["sgc"][1]
        a = (2 * codec.rho * np.cos(codec.theta))[:, None]
        b = (-(codec.rho ** 2))[:, None]
        yn = a * y1 + b * y2 + x[None, :]
        st["sgc"] = np.stack([yn, y1])
        r_spec = (codec.coef * yn).sum(0) / math.sqrt(M)

        # --- 逐槽严格校验门读出（当前桶号 / 当前 tag）---
        outs = np.zeros(CD, np.float32)
        nh = 0
        for s in j:
            t_s = self._dq(st["t"][s]) if self.store_dtype == "int8" else st["t"][s]
            chk = codec.chk(t_s, tag, self.gain) * float(st["occ"][s])
            if chk > 0.5:
                v_s = self._dq(st["v"][s]) if self.store_dtype == "int8" else st["v"][s]
                outs += chk * v_s
                nh += 1
        if nh > 0:
            r_tab = codec.val_proj.T @ (outs / nh)
        else:
            r_tab = np.zeros(D, np.float32)
        if self.inject_only:
            r = r_tab                                     # 门控注入：命中才非 0
        elif nh > 0:
            r = r_tab                                     # 硬路由：替换
        else:
            r = r_spec                                    # 未命中：平滑退回谱态

        # --- 确定性写入（前驱桶号 / 前驱 tag）---
        for s in st["ps"]:
            if not st["occ"][s]:
                st["v"][s] = self._q(z) if self.store_dtype == "int8" else z
                st["t"][s] = self._q(st["pt"]) if self.store_dtype == "int8" else st["pt"]
                st["occ"][s] = True; st["freq"][s] = 1.0
            elif codec.chk(self._dq(st["t"][s]) if self.store_dtype == "int8"
                           else st["t"][s], st["pt"], self.gain) > 0.5:
                st["freq"][s] += 1.0                     # 同 key 复现：只加固
            elif st["freq"][s] >= self.theta:
                st["v"][s] = self._q(z) if self.store_dtype == "int8" else z
                st["t"][s] = self._q(st["pt"]) if self.store_dtype == "int8" else st["pt"]   # 高频 filler 槽：替换
                st["freq"][s] = 1.0
            else:
                st["freq"][s] += 1.0
        st["ps"], st["pt"] = j, tag
        return r, st

    def state_bytes(self):
        el = 1 if self.store_dtype == "int8" else 4
        return self.S * (CD + TD) * el + (self.S + self.S + TD
                                          + self.P * 8 + 2 * M * D) * 4
