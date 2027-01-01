# -*- coding: utf-8 -*-
"""长上下文主干 ``sgc-h-long`` 的 torch 实现（SGC 原生，opt-in）。

机制（与 ``scripts/longctx_sgc_bench.py`` 的 ``CollisionAwareHashArm`` 逐条对应）
----------------------------------------------------------------------------
1. **严格逐槽校验门**：tag 单位化后 ``sigmoid(gain*(dot/sqrt(td) - 0.5/sqrt(td)))``，
   gain=12。云端默认 ``check_bias=0`` 会让碰撞槽以约 0.64 半幅放行；带基线后
   同向≈0.89、正交≈0.11，长上下文的信噪比不再随 filler 数退化。
2. **高频碰撞槽选择性淘汰**：每槽一个 ``freq`` 标量（与 L 无关）。写入时
   - 空槽 ⇒ 写入；
   - 同 key 复现（校验门 > 0.5）⇒ 只加固 freq，不动值；
   - 不同 key 碰撞 且 freq ≥ θ ⇒ **替换**（高频 ⇒ 疑似 filler 绑定）；
   - 否则丢弃。
   稀有真绑定（freq=1）永不淘汰，表永远可写，破除 insert-if-absent 的表满饱和。
   这与仓库预注册证伪的「last-occurrence 无差别覆写」是不同机制：只在严格校验门
   判定为碰撞、且槽频次达阈值时替换。对照台实测相对 sgc-h 显著为正。
3. **谱卷积融合**：哈希读出经 ``out_proj`` 后由 ``_content_residual`` 注入 SGC 主干，
   主干二阶 IIR 与 FFT/IIR 对偶原样保留；未命中时天然退回纯 SGC。

约束：无 Q/K/V 三投影、无 softmax 打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、
无随 L 增长的 KV。状态 = 哈希 (B,S,c+t) + occ/freq (B,2S) + 前驱码 (B,P+td)，
**全部与 L 无关**。整段 / chunk / step 三形式由「forward 即反复 step」构造保证对偶。

注意：本环境无 torch，本模块只经语法编译、AST 纯度标识符与注册表一致性静态核对，
未在有 torch 的机器上实跑三形式对偶与梯度检查；实证结论见
``docs/SGC_H_LONGCONTEXT_REPORT.md``（纯 numpy 对照台）。

**源码链核验补记（docs/WIRING_PROBE.json）**：``LongContextHashSGC`` 不重写
``forward``，但 ``SpectralGlobalConv.forward → _content_branch → self.mem.forward``
经 ``self.mem`` 覆盖确实接上本类的五项机制；``forward`` 是「反复 step」的
**构造性对偶**（逐位一致），不是基类 ``HashAddressedMemory`` 的事件展平并行
路径。因此 README §6 的「整段训练无 Python 逐步循环 / scatter_+cummin+gather /
fp32<6e-7」只对基类路径成立；本分支的对应断言是**构造性对偶逐位一致**。
另：``ste_hash`` / ``write_gate`` 此前被 ``HashAddressedSGC.__init__``
显式消费、构造出一个随即被覆盖的 ``HashAddressedMemory`` ⇒ 死构造、钩子静默
失效。现已在 ``LongContextHashMemory`` 内原生接通（默认全关、逐位不变）。

**整段前向补记**：``forward`` 现按条件分派到 ``_flat_forward``（按 (b,slot)
分组的严格等价展平，整段无 over-L 逐步循环）或 ``_step_forward``（原有
构造性对偶逐步实现，跨块继承与钩子开启时回退）。二者是同一算子、同一
状态字典，无新机制、无新配置键、无新状态键；缺省行为逐位不变。
"""
# purity: sgc-native
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hsgc import HashAddressedSGC

__all__ = ["LongContextHashMemory", "LongContextHashSGC"]

Table = Dict[str, torch.Tensor]


# SGC 阻尼振荡基的实极点退化组（θ=0）：ρ 常数 ⇒ LTI，非输入依赖 selective SSM。
# 0.0 = 逐通道瞬时项；其余为三个固定衰减实极点。由 pole_bank_gain 旋钮启用。
POLE_BANK = (0.0, 0.5, 0.9, 0.99)


class LongContextHashMemory(nn.Module):
    """定容哈希表 + 严格校验门 + 高频碰撞槽选择性淘汰。"""

    def __init__(self, dim: int, n_slots: int = 128, tag_dim: int = 16,
                 code_dim: int = 16, n_probes: int = 2, n_bits: int = 12,
                 seed: int = 0, check_gain: float = 12.0,
                 theta: float = 2.0, local_read_k: int = 0,
                 local_read_decay: float = 0.5,
                 local_read_gain: float = 0.0,
                 pole_bank_gain: float = 0.0,
                 ste_hash: bool = False, write_gate: bool = False) -> None:
        super().__init__()
        if n_slots & (n_slots - 1):
            raise ValueError("n_slots must be a power of two")
        self.dim, self.n_slots = int(dim), int(n_slots)
        self.cd, self.td = int(code_dim), int(tag_dim)
        self.P, self.n_bits = int(n_probes), int(n_bits)
        self.gain, self.theta = float(check_gain), float(theta)
        self.check_bias = 0.5 / math.sqrt(self.td)
        # L2 原生钩子（默认全关 ⇒ 逐位不变）：符号码对称直通估计 / 内容依赖写入门
        self.ste_hash, self.write_gate = bool(ste_hash), bool(write_gate)
        if self.write_gate:
            # 只依赖 (前驱码, 当前码)，不读表状态 ⇒ 与「forward 即反复 step」
            # 的构造性对偶兼容，整段/分块/流式三形式一致；与门控递归的
            # input gate 同性质，不构成跨槽兼容性打分、不破纯度。
            self.wgate = nn.Linear(2 * self.cd, 1)
            nn.init.zeros_(self.wgate.weight)
            nn.init.constant_(self.wgate.bias, 1.0)   # β≈0.73 > 0.5 ⇒ 初值全写
        # SGC 原生短程深度因果卷积读出：固定小窗口、确定性加权，状态 K·D 与 L 无关
        self.local_read_k = int(local_read_k)
        self.local_read_decay = float(local_read_decay)
        self.local_read_gain = float(local_read_gain)
        if self.local_read_k:
            w = torch.tensor([self.local_read_decay ** k for k in range(self.local_read_k)])
            self.register_buffer("local_w", (w / w.sum()).float(), persistent=False)
        # 固定实极点基组读出：只读旋钮，0 = 关闭且逐位不变。ρ 常数、无输入依赖
        # 状态转移；状态 K·D 与 L 无关。任务相关：真实语料台启用，召回台取 0。
        self.pole_bank_gain = float(pole_bank_gain)
        if self.pole_bank_gain > 0:
            rho = torch.tensor(POLE_BANK)
            self.register_buffer("pole_rho", rho.float(), persistent=False)
            w = (torch.arange(len(POLE_BANK)).float() + 1.0) ** -0.5
            self.register_buffer("pole_w", (w / w.sum()).float(), persistent=False)
        g = torch.Generator().manual_seed(seed)
        P = torch.randn(self.P, self.n_bits, self.cd, generator=g)
        self.register_buffer("probe", F.normalize(P, dim=-1))   # 冻结 LSH
        self.register_buffer("pw", (1 << torch.arange(self.n_bits, dtype=torch.int64)).float())
        q, _ = torch.linalg.qr(torch.randn(dim, self.cd, generator=g))
        self.register_buffer("val_proj", q.T.contiguous())       # 冻结正交压缩码
        self.tag_proj = nn.Linear(self.cd, self.td, bias=False)
        self.out_proj = nn.Linear(self.cd, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.cd))

    # -- 编码 --------------------------------------------------------------
    def codes(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B,D) -> (桶号 (B,P), 单位 tag (B,td), 码 (B,cd))。"""
        z = x @ self.val_proj.T                                  # (B,cd)
        proj = torch.einsum("pnc,bc->bpn", self.probe, z)        # (B,P,n_bits)
        hard = (proj > 0).to(self.pw.dtype)
        if self.ste_hash:
            # 对称直通估计（与基类 _sym_sign 同形）。如实登记：桶号是
            # 确定性整数索引，``>0`` / ``.long()`` 会截断梯度，故位码 STE
            # 在此路径是**名义**的（前向逐位不变、不提供可学路由梯度）。
            # 真正可学的写入决策由下面的 write_gate 连续乘子承担。
            bits = hard + proj - proj.detach()
        else:
            bits = hard.detach()
        j = ((bits * 0.0 + hard * self.pw).sum(-1).long() % self.n_slots)  # (B,P)
        tag = torch.tanh(self.tag_proj(z))
        tag = F.normalize(tag, dim=-1)
        return j, tag, z

    @torch.no_grad()
    def check(self, tag_q: torch.Tensor, tag_s: torch.Tensor) -> torch.Tensor:
        """逐槽标量门；与官方 _check 同形，但强制带 0.5/sqrt(td) 基线。"""
        sim = (tag_q * tag_s).sum(-1) / math.sqrt(self.td)
        return torch.sigmoid(self.gain * (sim - self.check_bias))

    # -- 状态 --------------------------------------------------------------
    def init_state(self, batch: int, device=None, dtype=torch.float32) -> Table:
        v = torch.zeros(batch, self.n_slots, self.cd, device=device, dtype=dtype)
        t = torch.zeros(batch, self.n_slots, self.td, device=device, dtype=dtype)
        return {"v": v, "t": t,
                "occ": torch.zeros(batch, self.n_slots, device=device, dtype=torch.bool),
                "freq": torch.zeros(batch, self.n_slots, device=device, dtype=dtype),
                "pj": torch.zeros(batch, self.P, device=device, dtype=torch.long),
                "pt": torch.zeros(batch, self.td, device=device, dtype=dtype),
                "pz": (torch.zeros(batch, self.cd, device=device, dtype=dtype)
                       if self.write_gate else None),
                "lbuf": (torch.zeros(batch, self.local_read_k, self.dim, device=device,
                                     dtype=dtype) if self.local_read_k else None),
                "pb": (torch.zeros(batch, len(POLE_BANK), self.dim, device=device,
                                   dtype=dtype) if self.pole_bank_gain > 0 else None)}

    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        it = torch.empty(0, dtype=dtype).element_size()
        return int(batch * (self.n_slots * (self.cd + self.td)
                            + 2 * self.n_slots + self.td
                            + (self.cd if self.write_gate else 0)
                            + self.local_read_k * self.dim
                            + (len(POLE_BANK) * self.dim if self.pole_bank_gain > 0 else 0)) * it)

    # -- 单步（整段 / chunk / step 共用的唯一实现）-------------------------
    def step(self, x: torch.Tensor, st: Table) -> Tuple[torch.Tensor, Table]:
        B = x.shape[0]
        j, tag, z = self.codes(x)
        v, t, occ, freq = st["v"], st["t"], st["occ"], st["freq"]
        # 读：多探针 gather + 逐槽校验门（无跨槽归一化权重）
        outs = torch.zeros(B, self.cd, device=x.device, dtype=v.dtype)
        hits = []
        for p in range(self.P):
            jj = j[:, p]                                        # (B,)
            chk = self.check(tag, t[torch.arange(B, device=x.device), jj])
            chk = chk * occ[torch.arange(B, device=x.device), jj].to(chk.dtype)
            hits.append(chk)
            outs = outs + chk.unsqueeze(-1) * v[torch.arange(B, device=x.device), jj]
        nhit = torch.stack([(h > 0.5).to(outs.dtype) for h in hits], 0).sum(0)
        rd = outs / nhit.clamp(min=1.0).unsqueeze(-1)
        o = self.out_proj(rd)
        # 写：键取前驱码桶号；精确绑定永不覆写
        idx = torch.arange(B, device=x.device)
        nv, nt, nocc, nfreq = v, t, occ, freq
        beta = None
        if self.write_gate:
            # β 只依赖 (前驱码 pz, 当前码 z)：硬门 + STE，让"记什么/何时记"
            # 由内容决定，核的 ρ/θ 仍常数 ⇒ 不越 Mamba 的 LTV 分界。
            sig = torch.sigmoid(self.wgate(
                torch.cat([st["pz"], z], dim=-1)).squeeze(-1))
            # 硬门 STE：前向 0/1，梯度经 (sig - sig.detach()) 恒等回传到
            # wgate 与压缩码 z（进而输入 h）。这是真梯度通路，不是名义钩子。
            beta = (sig > 0.5).to(sig.dtype) + sig - sig.detach()  # (B,)
        for p in range(self.P):
            jj = st["pj"][:, p]
            same = self.check(st["pt"], nt[idx, jj]) > 0.5
            empty = ~nocc[idx, jj]
            hi = nfreq[idx, jj] >= self.theta
            replace = empty | ((~same) & hi)            # (B,) 离散写条件
            keep = (~replace) & same
            nv = nv.clone(); nt = nt.clone(); nocc = nocc.clone(); nfreq = nfreq.clone()
            if beta is not None:
                # 连续乘子：前向 β∈{0,1} 与硬门逐位一致；梯度经 β 的 STE
                # 回传，使"记什么/何时记"真正可学（不读表状态 ⇒ 三形式一致）。
                w = replace.to(z.dtype).unsqueeze(-1) * beta.unsqueeze(-1)
                nv[idx, jj] = nv[idx, jj] * (1.0 - w) + w * z
                nt[idx, jj] = nt[idx, jj] * (1.0 - w) + w * st["pt"]
                eff = replace & (beta > 0.5)
            else:
                eff = replace
                nv[idx, jj] = torch.where(replace.unsqueeze(-1), z, nv[idx, jj])
                nt[idx, jj] = torch.where(replace.unsqueeze(-1), st["pt"], nt[idx, jj])
            nocc[idx, jj] = nocc[idx, jj] | eff
            nfreq[idx, jj] = torch.where(eff, torch.ones_like(nfreq[idx, jj]),
                                        nfreq[idx, jj] + torch.ones_like(nfreq[idx, jj]))
        # SGC 原生固定实极点基组读出：pb_i = ρ_i·pb_i + (1-ρ_i)·x，ρ_i 常数 ⇒ LTI。
        # 无输入依赖状态转移、无打分 / 归一化；状态 K·D 与 L 无关。
        if self.pole_bank_gain > 0:
            pb = st["pb"]
            npb = (self.pole_rho.view(1, -1, 1) * pb
                   + (1.0 - self.pole_rho.view(1, -1, 1)) * x.unsqueeze(1))
            o = o + self.pole_bank_gain * (npb * self.pole_w.view(1, -1, 1)).sum(1)
        else:
            npb = None
        # SGC 原生局部卷积读出（确定性加权，无打分 / 无归一化）
        if self.local_read_k:
            buf = st["lbuf"]
            r_local = (buf * self.local_w.view(1, -1, 1)).sum(1)
            nbuf = torch.roll(buf, 1, dims=1)
            nbuf[:, 0] = x
            o = o + self.local_read_gain * r_local
        else:
            nbuf = None
        return o, {"v": nv, "t": nt, "occ": nocc, "freq": nfreq,
                   "pj": j, "pt": tag,
                   "pz": (z.detach() if self.write_gate else None),
                   "lbuf": nbuf, "pb": npb}

    # -- 整段前向：条件分派（展平 / 构造性对偶逐步）------------------------
    def _flat_ok(self) -> bool:
        """展平实现的前提：无输入依赖写入门、无常数增益读出、无位码 STE。

        前提不满足时按设计明确回退 ``_step_forward``，不静默、不破
        三形式对偶；既有钩子全部保持 opt-in 语义。
        """
        return (not self.write_gate
                and self.pole_bank_gain == 0.0
                and self.local_read_k == 0
                and not self.ste_hash)

    def _step_forward(self, h: torch.Tensor, state: Optional[Table] = None
                      ) -> Tuple[torch.Tensor, Table]:
        """「forward 即反复 step」的构造性对偶（原实现，逐位保留）。

        跨块继承（``state`` 非空）与钩子开启时走这条路；整段 / chunk /
        step 三形式由唯一 ``step`` 实现保证对偶。
        """
        B, L, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device, torch.float32)
        outs = []
        for t in range(L):
            o, st = self.step(h[:, t], st)
            outs.append(o)
        return torch.stack(outs, 1), st

    def forward(self, h: torch.Tensor, state: Optional[Table] = None
                ) -> Tuple[torch.Tensor, Table]:
        if state is None and self._flat_ok():
            return self._flat_forward(h)
        return self._step_forward(h, state)

    chunk_forward = forward

    def _flat_forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, Table]:
        """按 (b,slot) 分组的严格等价展平前向（整段无 over-L 逐步循环）。

        与 ``_step_forward`` 是同一算子：写事件的 eff 只依赖同槽内更早
        事件的 eff，故按槽内序号 k 做 K(=实际最大槽深) 轮 (B,S) 张量递推；
        读路径由 (B,S,K) 的 eff 掩码取回「最近 eff 事件的全局编号 e」，
        再对 (B,N,*) 的事件值直接 gather，消去 K 维。
        无新算子、无新状态键、无输入依赖状态转移。
        """
        B, L, D = h.shape
        dev, dt = h.device, h.dtype
        S, P, cd, td = self.n_slots, self.P, self.cd, self.td
        N = L * P

        # 1. 全段 codes（一次性，无逐步循环）
        z = h.reshape(B * L, D) @ self.val_proj.T
        proj = torch.einsum('pnc,bc->bpn', self.probe, z)
        hard = (proj > 0).to(self.pw.dtype)
        j_all = ((hard * self.pw).sum(-1).long() % S).reshape(B, L, P)
        tag_all = F.normalize(torch.tanh(self.tag_proj(z)), dim=-1).reshape(B, L, td)
        z = z.reshape(B, L, cd)

        # 2. 写事件 e=t*P+p：槽取前驱桶号、值取当前 z、tag 取前驱 tag
        pj0 = torch.zeros(B, 1, P, dtype=torch.long, device=dev)
        slot = torch.cat([pj0, j_all[:, :-1, :]], dim=1).reshape(B, N)
        tag0 = torch.zeros(B, 1, td, device=dev, dtype=dt)
        ev_tag = torch.cat([tag0, tag_all[:, :-1, :]], dim=1) \
                     .unsqueeze(2).expand(-1, -1, P, -1).reshape(B, N, td)
        ev_val = z.unsqueeze(2).expand(-1, -1, P, -1).reshape(B, N, cd)

        # 3. 按 (b,slot,rank) 重排
        oh = F.one_hot(slot, S).to(dt)
        rank = oh.cumsum(1).gather(2, slot.unsqueeze(-1)).squeeze(-1).long() - 1
        K = int(rank.max().item()) + 1
        eidx = torch.arange(N, device=dev).view(1, N, 1).expand(B, N, 1)

        def _group(src, fill):
            out = torch.full((B, S, K, *src.shape[2:]), fill,
                             device=dev, dtype=src.dtype)
            bi = torch.arange(B, device=dev).view(B, 1, 1).expand(B, N, 1)
            idx3 = torch.cat([bi, slot.unsqueeze(-1), rank.unsqueeze(-1)], -1)
            out.index_put_(tuple(idx3.unbind(-1)), src, accumulate=False)
            return out

        g_idx = _group(eidx, -1).squeeze(-1)
        g_tag = _group(ev_tag, 0.0)
        g_val = _group(ev_val, 0.0)
        valid = g_idx >= 0

        # 4. K 轮 (B,S) 递推求 eff 掩码（与 step 的写规则逐条同构）
        last_e = torch.full((B, S), -1, device=dev, dtype=torch.long)
        last_tag = torch.zeros(B, S, td, device=dev, dtype=dt)
        last_val = torch.zeros(B, S, cd, device=dev, dtype=dt)
        freq = torch.zeros(B, S, device=dev, dtype=dt)
        eff_all = torch.zeros(B, S, K, device=dev, dtype=torch.bool)
        for k in range(K):
            tv, vd = g_tag[:, :, k], valid[:, :, k]
            sim = (tv * last_tag).sum(-1) / math.sqrt(td)
            same = torch.sigmoid(self.gain * (sim - self.check_bias)) > 0.5
            hi = freq >= self.theta
            eff = ((last_e < 0) | ((~same) & hi)) & vd
            nf = torch.where(eff, 1.0, freq + 1.0)
            nf = torch.where(vd, nf, freq)
            last_e = torch.where(eff, g_idx[:, :, k], last_e)
            last_tag = torch.where(eff.unsqueeze(-1), tv, last_tag)
            last_val = torch.where(eff.unsqueeze(-1), g_val[:, :, k], last_val)
            freq = nf
            eff_all[:, :, k] = eff

        # 5. 读：只取 P 个探针槽，读前缀 e < t*P
        LP = L * P
        sel = j_all.reshape(B, LP)
        thr = (torch.arange(L, device=dev) * P).view(1, L, 1) \
                  .expand(B, L, P).reshape(B, LP)
        si = sel.unsqueeze(-1).expand(B, LP, K)
        eff_sel = eff_all.gather(1, si)
        idx_sel = g_idx.gather(1, si)
        before = eff_sel & (idx_sel < thr.unsqueeze(-1))
        kar = torch.arange(K, device=dev).view(1, 1, K)
        kk = (before.to(torch.long) * (kar + 1)).amax(-1) - 1
        ok = kk >= 0
        kc = kk.clamp(min=0)
        sel_e = idx_sel.gather(2, kc.view(B, LP, 1)).squeeze(-1)
        le = sel_e.clamp(min=0)
        v_rd = ev_val.gather(1, le.unsqueeze(-1).expand(B, LP, cd))
        t_rd = ev_tag.gather(1, le.unsqueeze(-1).expand(B, LP, td))
        tag_q = tag_all.unsqueeze(2).expand(-1, -1, P, -1).reshape(B, LP, td)
        chk = self.check(tag_q, t_rd) * ok.to(dt)
        chk = chk.reshape(B, L, P)
        v_rd = v_rd.reshape(B, L, P, cd)
        outs = (chk.unsqueeze(-1) * v_rd).sum(2)
        nhit = (chk > 0.5).to(dt).sum(2).clamp(min=1.0)
        o = self.out_proj(outs / nhit.unsqueeze(-1))

        # 6. 末状态 = 所有写事件处理完（键与 _step_forward 逐项相同）
        st = {"v": last_val, "t": last_tag, "occ": last_e >= 0, "freq": freq,
              "pj": j_all[:, -1, :], "pt": tag_all[:, -1, :],
              "pz": None, "lbuf": None, "pb": None}
        return o.to(dt), st

class LongContextHashSGC(HashAddressedSGC):
    """唯一主名 ``mixer="sgc"`` 的长上下文本干实现（``sgc_h_long_enabled=true``）。

    把哈希定容表作为谱卷积共存的本干调制源；``mixer="sgc-h-long"`` 仅是
    指向本类的兼容别名，不再是独立机制名。全部改动仍为 SGC 原生组件。
    """

    def __init__(self, dim: int, *, check_gain: float = 12.0,
                 collision_theta: float = 2.0, n_probes: int = 2,
                 sgc_blend: float = 0.0, local_read_k: int = 0,
                 local_read_decay: float = 0.5, local_read_gain: float = 0.0,
                 pole_bank_gain: float = 0.0,
                 scale_groups: int = 4,
                 hit_modulation: float = 1.0, hash_alpha: float = 0.0,
                 ste_hash: bool = False, write_gate: bool = False,
                 **kwargs: Any) -> None:
        tag_dim = int(kwargs.get("tag_dim", 16))
        n_slots = int(kwargs.get("n_slots", 128))
        code_dim = int(kwargs.get("code_dim", 16))
        seed = int(kwargs.pop("hash_seed", 0))
        # 钩子由本类显式消费并传给 LongContextHashMemory；显式给基类关值，
        # 避免基类拿 ste_hash/write_gate 构造一个随即被覆盖的 mem（死构造）。
        super().__init__(dim=dim, n_probes=n_probes,
                         check_gain=check_gain,
                         check_bias=0.5 / math.sqrt(tag_dim),
                         ste_hash=False, write_gate=False, **kwargs)
        self.mem = LongContextHashMemory(
            dim=dim, n_slots=n_slots, tag_dim=tag_dim, code_dim=code_dim,
            n_probes=n_probes, seed=seed,
            check_gain=check_gain, theta=collision_theta,
            local_read_k=local_read_k, local_read_decay=local_read_decay,
            local_read_gain=local_read_gain, pole_bank_gain=pole_bank_gain,
            ste_hash=bool(ste_hash), write_gate=bool(write_gate))
        self.ste_hash, self.write_gate = bool(ste_hash), bool(write_gate)
        self.sgc_blend = float(sgc_blend)
        # 兼容早期旋钮名（实验期登记，不参与当前实现）
        self.scale_groups = int(scale_groups)
        self.hit_modulation = float(hit_modulation)
        self.hash_alpha = float(hash_alpha)
        with torch.no_grad():
            # 与 numpy 对照台 r = r_hash + sgc_blend * r_sgc 同构：
            # _content_residual 把哈希读出加到谱态残差上，故 content_scale=1、
            # base_scale=sgc_blend 即谱态兜底幅度（0 = 纯哈希主干）。
            self.base_scale.fill_(self.sgc_blend)
            self.content_scale.fill_(1.0)

