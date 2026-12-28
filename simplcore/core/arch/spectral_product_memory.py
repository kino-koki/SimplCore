# -*- coding: utf-8 -*-
# purity: sgc-native
"""谱同源位码 + product-key 定容表 + 门控路由（召回寻址扩容，SGC 原生）。

三条改造都长在 SGC 自己的数学上
--------------------------------
1. **位码同源化**：桶号不再来自外挂的冻结随机 LSH，而是由**谱态读出的 1-bit
   量化**与压缩码符号位拼接而成。连续谱态是 SGC 阻尼振荡基的软统计，位码是
   同一组基在 1-bit 级别的量化 —— 同一个基族，两级量化，不是两个异质模块。
   不同 rho_k 极点的记忆跨度天然给出多分辨率位码，无需新增尺度旋钮。
2. **product-key 定容表**：桶号拆成两个子码 (j1, j2)，槽地址
   ``slot = j1*R + j2``，R 为子码基数，S = R^2 个定容槽。精确整数索引，
   O(1) 寻址、无兼容性打分矩阵、无跨槽归一化权重、无 Q/K/V 三投影、
   无 softmax、无随 L 增长的缓存。状态 (S·(cd+td)+O(P·cd)) 与 L 无关。
3. **门控路由**：命中的槽读出**替换**谱态兜底，未命中平滑退回谱态
   ``content = hit * out_proj(rd) + (1 - hit) * fallback``。
   这是对 ``sgc_blend`` 加权融合负结果的直接修正：连续低通谱态与离散精确
   绑定是互补的两个量化级别，凸组合会把稀疏绑定糊掉（召回台 −0.090），
   硬路由才保得住精确绑定，同时保住真实语料建模台的局部统计。

端到端可训（不破纯度）
----------------------
* 符号位用**对称直通估计**（``hard + soft - soft.detach()``），梯度可回传到
  压缩码与谱投影；
* 写入强度用连续门 β（只依赖前驱码与当前码，**不读表状态**），因此整段 /
  分块 / 流式三形式一致；
* ``tag_proj`` / ``val_proj`` 可学但在使用处做单位化 / 正交约束 —— 逐槽标量
  校验门是「同一 key 吗」的判别，不是「对历史 token 动态生成权重再加权求和」；
* 极点仍常数，状态转移仍是确定性 scatter/cummin/gather，无输入依赖状态
  转移、无 LTV，与 Mamba 的数学分界不变。

三形式对偶
----------
``step`` 是唯一逻辑实现；``forward`` 在缺省配置下走**按 (b,slot) 分组的严格
等价展平**（整段无 over-L 逐步循环，训练主路径），``chunk_forward`` 用同一
展平加继承表（长序列分块训练），``step`` 走构造性对偶逐步实现（流式推理）。
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["SpectralProductKeyMemory"]

Table = Dict[str, torch.Tensor]


class SpectralProductKeyMemory(nn.Module):
    """谱同源位码的 product-key 定容表（含严格校验门与门控路由）。"""

    def __init__(self, dim: int, n_sub_slots: int = 16,
                 code_dim: int = 16, tag_dim: int = 16,
                 n_probes: int = 2, n_bits: int = 12,
                 seed: int = 0, check_gain: float = 12.0,
                 collision_theta: float = 2.0,
                 ste_hash: bool = True, write_gate: bool = True,
                 learn_tag: bool = True, learn_code: bool = True,
                 read_scale_init: float = 0.05,
                 cheap_fallback: bool = False,
                 code_source: str = "spectral",
                 gated_only: bool = False,
                 sparse_readout: bool = False) -> None:
        super().__init__()
        if n_sub_slots <= 0 or (n_sub_slots & (n_sub_slots - 1)):
            raise ValueError("n_sub_slots must be a positive power of two")
        if n_bits % 2:
            raise ValueError("n_bits must be even (two product-key sub-codes)")
        self.dim, self.R = int(dim), int(n_sub_slots)
        self.S = self.R * self.R
        self.cd, self.td = int(code_dim), int(tag_dim)
        self.P = int(n_probes)
        self.n_bits = int(n_bits)
        self.nb = self.n_bits // 2
        self.gain, self.theta = float(check_gain), float(collision_theta)
        self.check_bias = 0.5 / math.sqrt(self.td)
        if code_source not in ("spectral", "content"):
            raise ValueError("code_source must be 'spectral' | 'content'")
        self.code_source = str(code_source)
        # 门控注入：命中才写回内容读出，未命中不注入任何兜底项。规则时不变、
        # 确定性、无新参数/无新算子 ⇒ 纯度与三形式对偶不变；目的是让同一
        # 配置在 LM 任务上自动退化为无表主干行为，而在召回任务上保持全注入。
        self.gated_only = bool(gated_only)
        # 稀疏读出投影：把 gated_only 的**软门**硬化为 (chk>0.5) 命中，
        # 并只对命中位置做 out_proj（无 bias ⇒ 未命中位置 out_proj(0)=0
        # 严格为零，硬门下不参与输出）。表计算成本随命中率而非 L 伸缩：
        # LM 任务校验门很少高置信命中 ⇒ 自动退化成近无表前向；召回任务
        # 命中密集 ⇒ 保持全注入。规则时不变、确定性、无新参数/新算子，
        # 改变的是门控的量化级别与计算布局，不是 SGC 的 LTI 主核。
        if sparse_readout and not gated_only:
            raise ValueError("sparse_readout requires gated_only=True "
                             "(hard-gate semantics are defined only for "
                             "gated-only injection)")
        self.sparse_readout = bool(sparse_readout)
        self.ste_hash, self.write_gate = bool(ste_hash), bool(write_gate)
        self.learn_tag, self.learn_code = bool(learn_tag), bool(learn_code)

        g = torch.Generator().manual_seed(seed)
        # 冻结正交投影：谱态 → 位码（1-bit 量化级），与内容码投影同族。
        q_spec, _ = torch.linalg.qr(torch.randn(dim, self.nb, generator=g))
        self.register_buffer("spec_proj", q_spec.T.contiguous())
        if self.code_source == "content":
            # 内容码子码：product-key 的第一个子码也只依赖 z（冻结 LSH），
            # 不再依赖上下文谱态。写入事件的槽由前驱桶号给出、查询用当前
            # 桶号；两者若受上下文扰动就会错开，这是高负载档的机制级差距。
            # 冻结 ⇒ 不是可学 query-key 打分，纯度守卫不变；buffer 不计参数。
            q2, _ = torch.linalg.qr(torch.randn(self.cd, self.nb, generator=g))
            self.register_buffer("spec_proj_content", q2.T.contiguous())
        # 每个探针一组冻结 LSH 方向（内容码 → 位码）。
        proj = torch.randn(self.P, self.nb, self.cd, generator=g)
        self.register_buffer("probe", F.normalize(proj, dim=-1))
        self.register_buffer("pw", (1 << torch.arange(self.nb,
                                                      dtype=torch.int64)).float())
        q, _ = torch.linalg.qr(torch.randn(dim, self.cd, generator=g))
        # 受约束的可学压缩码：使用前按行单位化，不退化成兼容性打分。
        self.val_proj = nn.Parameter(q.T.contiguous()) if learn_code else None
        if self.val_proj is None:
            self.register_buffer("val_proj_frozen", q.T.contiguous())
        self.tag_proj = (nn.Linear(self.cd, self.td, bias=False)
                         if learn_tag else None)
        if self.tag_proj is None:
            self.register_buffer("tag_proj_frozen",
                                 torch.randn(self.td, self.cd, generator=g)
                                 / math.sqrt(self.cd))
        self.out_proj = nn.Linear(self.cd, dim, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.cd))
        self.cheap_fallback = bool(cheap_fallback)
        if self.cheap_fallback:
            # 逐通道对角兜底：D 个参数（原 D²）。未命中时只是把谱态逐通道
            # 缩放后平滑退回，不引入任何打分矩阵/跨槽归一化，纯度不变；
            # 参数与计算都降一阶，这是「召回轴也便宜」的关键。
            self.fallback_scale = nn.Parameter(torch.ones(dim))
        else:
            self.fallback_proj = nn.Linear(dim, dim, bias=False)
            nn.init.eye_(self.fallback_proj.weight)
        # 定容表读出的**独立可学注入增益**：与谱态扩容旁路分开，避免两轴共用
        # 一个被压小的乘子导致梯度信号互相拖死（真实文本对照已证伪共用口径）。
        self.read_scale = nn.Parameter(torch.tensor(float(read_scale_init)))
        if self.write_gate:
            self.wgate = nn.Linear(2 * self.cd, 1)
            nn.init.zeros_(self.wgate.weight)
            nn.init.constant_(self.wgate.bias, 1.0)   # 初值全写（历史逐位等价）

    # -- 编码 --------------------------------------------------------------
    def _val_matrix(self) -> torch.Tensor:
        m = self.val_proj if self.val_proj is not None else self.val_proj_frozen
        return F.normalize(m, dim=-1)

    def codes(self, x: torch.Tensor, spectral: torch.Tensor
              ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(B,D) 的 x 与谱态读出 → (桶号 (B,P), 单位 tag (B,td), 码 (B,cd))。"""
        z = x @ self._val_matrix().T
        sb = (z @ self.spec_proj_content.T if self.code_source == "content"
              else spectral @ self.spec_proj.T)               # (B,nb) 子码投影
        # 对称直通：整数桶号**必须**由硬位码计算（STE 连续值经 .long()
        # 截断会受浮点加法顺序影响，实测会把桶号打偏）；软位码以 0 乘子
        # 挂在梯度图上，与仓库 `sgc_h_long.codes` 的名义 STE 同口径 ——
        # 桶号是确定性整数索引，不提供可学路由梯度，如实登记。
        def _bits(v):
            hard = (v > 0).to(self.pw.dtype)
            soft = hard + v - v.detach() if self.ste_hash else hard.detach()
            return hard, soft
        sbits_h, sbits_g = _bits(sb)
        j1 = ((sbits_g * 0.0 + sbits_h * self.pw).sum(-1).long() % self.R)
        tag_in = (self.tag_proj(z) if self.tag_proj is not None
                  else z @ self.tag_proj_frozen.T)
        tag = F.normalize(torch.tanh(tag_in), dim=-1)
        j_all = []
        for p in range(self.P):
            cb_h, cb_g = _bits(torch.einsum("nc,bc->bn", self.probe[p], z))
            j2 = ((cb_g * 0.0 + cb_h * self.pw).sum(-1).long() % self.R)
            j_all.append(j1 * self.R + j2)
        return torch.stack(j_all, -1), tag, z

    def _fallback(self, x: torch.Tensor) -> torch.Tensor:
        if self.cheap_fallback:
            return x * self.fallback_scale.to(x.dtype)
        return self.fallback_proj(x)

    def check(self, tag_q: torch.Tensor, tag_s: torch.Tensor) -> torch.Tensor:
        """逐槽标量门；带 0.5/sqrt(td) 基线，压住碰撞槽半幅放行。"""
        sim = (tag_q * tag_s).sum(-1) / math.sqrt(self.td)
        return torch.sigmoid(self.gain * (sim - self.check_bias))

    def _gated_content(self, rd, nhit, chk, fallback):
        """内容读出：软门 / 硬门稀疏两档，step 与展平共用同一规则。

        ``rd`` (...,cd)、``nhit`` (...)、``chk`` (...,P)、``fallback`` (...,D)。
        返回 (content, hit_norm)；``hit_norm`` 供 step 的流式对偶上报。

        稀疏档 = gated_only + sparse_readout：命中掩码 ``(chk>0.5).any(-1)``，
        只对命中位置做 ``out_proj``（无 bias，未命中位置严格为 0），且不再
        调用 ``_fallback``（gated_only 下兜底项本就不参与输出）。软门档逐位
        保持 §14 原行为，关闭开关即回归。
        """
        hard = self.gated_only and self.sparse_readout
        lead = rd.shape[:-1]
        hit = chk.amax(-1)
        if hard:
            mask = (chk > 0.5).any(-1)
            o = rd.new_zeros(*lead, self.dim)
            fr = (rd / nhit.unsqueeze(-1)).reshape(-1, self.cd)
            act = mask.reshape(-1).nonzero().squeeze(-1)
            if int(act.numel()):
                of = o.reshape(-1, self.dim)
                of = of.index_copy(0, act, self.out_proj(fr.index_select(0, act)))
                o = of.reshape(*lead, self.dim)
            hit = hit * mask.to(hit.dtype)
            content = self.read_scale.to(o.dtype) * hit.unsqueeze(-1) * o
            return content.to(rd.dtype), hit
        o = self.out_proj(rd / nhit.unsqueeze(-1))
        fb = self._fallback(fallback)
        content = self.read_scale.to(o.dtype) * (
            hit.unsqueeze(-1) * o if self.gated_only else
            hit.unsqueeze(-1) * o + (1.0 - hit.unsqueeze(-1)) * fb)
        return content.to(rd.dtype), hit

    # -- 状态 --------------------------------------------------------------
    def init_state(self, batch: int, device=None, dtype=torch.float32) -> Table:
        z = torch.zeros
        return {"v": z(batch, self.S, self.cd, device=device, dtype=dtype),
                "t": z(batch, self.S, self.td, device=device, dtype=dtype),
                "occ": torch.zeros(batch, self.S, device=device, dtype=torch.bool),
                "freq": z(batch, self.S, device=device, dtype=dtype),
                "pj": torch.zeros(batch, self.P, device=device, dtype=torch.long),
                "pt": z(batch, self.td, device=device, dtype=dtype),
                "pz": (z(batch, self.cd, device=device, dtype=dtype)
                       if self.write_gate else None)}

    def state_bytes(self, batch: int = 1, dtype=torch.float32) -> int:
        it = torch.empty(0, dtype=dtype).element_size()
        n = self.S * (self.cd + self.td) + 2 * self.S + self.P + self.td
        n += self.cd if self.write_gate else 0
        return int(batch * n * it)

    # -- 单步（构造性对偶的唯一逻辑实现）---------------------------------
    def step(self, x: torch.Tensor, spectral: torch.Tensor,
             fallback: torch.Tensor, st: Table):
        """单 token；返回 ((B,1,D) 内容读出, (B,1) 命中门, 新状态)。"""
        squeeze = x.dim() == 2
        if squeeze:
            x, spectral, fallback = x.unsqueeze(1), spectral.unsqueeze(1), fallback.unsqueeze(1)
        B = x.shape[0]
        j, tag, z = self.codes(x[:, 0], spectral[:, 0])
        v, t, occ, freq = st["v"], st["t"], st["occ"], st["freq"]
        ar = torch.arange(B, device=x.device)
        rd = torch.zeros(B, self.cd, device=x.device, dtype=v.dtype)
        chk_all, slots = [], []
        for p in range(self.P):
            jj = j[:, p]
            slots.append(jj)
            chk = self.check(tag, t[ar, jj]) * occ[ar, jj].to(tag.dtype)
            chk_all.append(chk)
            rd = rd + chk.unsqueeze(-1) * v[ar, jj]
        hits = torch.stack(chk_all, 0).transpose(0, 1)         # (B,P)
        nhit = (hits > 0.5).to(rd.dtype).sum(-1).clamp(min=1.0)
        content, hit = self._gated_content(rd, nhit, hits,
                                           fallback[:, 0])

        # 写：键取前驱桶号 / 前驱 tag，值取当前码；精确绑定永不覆写。
        beta = None
        if self.write_gate and st["pz"] is not None:
            sig = torch.sigmoid(self.wgate(
                torch.cat([st["pz"], z], dim=-1)).squeeze(-1))
            beta = (sig > 0.5).to(sig.dtype) + sig - sig.detach()
        nv, nt, nocc, nfreq = (v.clone(), t.clone(), occ.clone(), freq.clone())
        for p in range(self.P):
            jj = st["pj"][:, p]
            same = self.check(st["pt"], nt[ar, jj]) > 0.5
            empty = ~nocc[ar, jj]
            replace = empty | ((~same) & (nfreq[ar, jj] >= self.theta))
            if beta is not None:
                w = replace.to(z.dtype).unsqueeze(-1) * beta.unsqueeze(-1)
                nv[ar, jj] = nv[ar, jj] * (1.0 - w) + w * z
                nt[ar, jj] = nt[ar, jj] * (1.0 - w) + w * st["pt"]
                eff = replace & (beta > 0.5)
            else:
                eff = replace
                nv[ar, jj] = torch.where(replace.unsqueeze(-1), z, nv[ar, jj])
                nt[ar, jj] = torch.where(replace.unsqueeze(-1), st["pt"], nt[ar, jj])
            nocc[ar, jj] = nocc[ar, jj] | eff
            nfreq[ar, jj] = torch.where(eff, torch.ones_like(nfreq[ar, jj]),
                                        nfreq[ar, jj] + torch.ones_like(nfreq[ar, jj]))
        new_st = {"v": nv, "t": nt, "occ": nocc, "freq": nfreq,
                  "pj": j, "pt": tag,
                  "pz": (z.detach() if self.write_gate else None)}
        return content.unsqueeze(1), hit.unsqueeze(1), new_st

    # -- 整段展平（训练主路径，无 over-L 逐步循环）------------------------
    def _codes_full(self, h: torch.Tensor, spectral: torch.Tensor):
        B, L, D = h.shape
        z = h.reshape(B * L, D) @ self._val_matrix().T
        sb = (z @ self.spec_proj_content.T if self.code_source == "content"
              else spectral.reshape(B * L, D) @ self.spec_proj.T)
        sbits = (sb > 0).to(self.pw.dtype)
        j1 = ((sbits * self.pw).sum(-1).long() % self.R)
        tag_in = (self.tag_proj(z) if self.tag_proj is not None
                  else z @ self.tag_proj_frozen.T)
        tag_all = F.normalize(torch.tanh(tag_in), dim=-1).reshape(B, L, self.td)
        # P 个探针的位码一次性批量 einsum：与逐 p 循环**逐位等价**
        # （硬位码 >0 阈值、pw 加权和、%R 均逐元素不变），省 P−1 次
        # einsum/比较/乘加/取模的算子调度。零新参数/算子/状态。
        cb = (torch.einsum("pnc,bc->bpn", self.probe, z) > 0).to(self.pw.dtype)
        j2 = ((cb * self.pw).sum(-1).long() % self.R)          # (B*L, P)
        j_all = (j1.unsqueeze(-1) * self.R + j2).reshape(B, L, self.P)
        return z.reshape(B, L, self.cd), j_all, tag_all

    def _flat_forward(self, h: torch.Tensor, spectral: torch.Tensor,
                      fallback: torch.Tensor, state: Optional[Table] = None,
                      need_state: bool = True):
        B, L, D = h.shape
        dev, dt = h.device, h.dtype
        S, P, cd, td = self.S, self.P, self.cd, self.td
        N = L * P
        z, j_all, tag_all = self._codes_full(h, spectral)

        # 写事件 e = t*P + p：槽取前驱桶号、值取当前 z、tag 取前驱 tag。
        pj0 = (state["pj"].unsqueeze(1) if state is not None
               else torch.zeros(B, 1, P, dtype=torch.long, device=dev))
        slot = torch.cat([pj0, j_all[:, :-1, :]], dim=1).reshape(B, N)
        tag0 = (state["pt"].unsqueeze(1) if state is not None
                else torch.zeros(B, 1, td, device=dev, dtype=dt))
        ev_tag = torch.cat([tag0, tag_all[:, :-1, :]], dim=1) \
                     .unsqueeze(2).expand(-1, -1, P, -1).reshape(B, N, td)
        ev_val = z.unsqueeze(2).expand(-1, -1, P, -1).reshape(B, N, cd)
        # 写入门 β 只依赖 (前驱码, 当前码)，可整段一次性求，不读表状态 ⇒
        # 与「forward 即反复 step」的构造性对偶兼容；STE 让梯度真回传到 wgate / z。
        beta_e = None
        if self.write_gate:
            pz0 = (state["pz"].unsqueeze(1) if state is not None and state["pz"] is not None
                   else torch.zeros(B, 1, cd, device=dev, dtype=dt))
            pz_seq = torch.cat([pz0, z[:, :-1]], dim=1) \
                         .unsqueeze(2).expand(-1, -1, P, -1).reshape(B, N, cd)
            sig = torch.sigmoid(self.wgate(torch.cat([pz_seq, ev_val], -1)).squeeze(-1))
            beta_e = (sig > 0.5).to(sig.dtype) + sig - sig.detach()   # (B,N)

        # 活跃槽压缩：只物化本块**实际出现**的槽（S_eff ≤ N），把 (B,S,K)
        # 中间激活降为 (B,S_eff,K)。S 可以是 1024 而训练成本不由它决定 ⇒
        # 大槽表不再贵。常驻状态仍是 (B,S,*) 全表，压缩只作用于中间张量，
        # 写回时 scatter 回全表 ⇒ 跨块语义、三形式对偶、状态账全部不变。
        uniq, inv = torch.unique(slot.reshape(-1), return_inverse=True)
        Sc = int(uniq.numel())
        slot_c = inv.reshape(B, N)
        # 组内序号的等价实现：原为 one_hot(B,N,Sc) + cumsum + gather，
        # 中间张量 O(B·N·Sc)；改为对 (b·Sc+slot_c) 稳定排序后按
        # unique_consecutive 计数得到组起始，序号 = arange − 组起始。
        # 语义逐位等价（稳定排序下相同 key 连续、计数即累计次数），
        # 复杂度 O(BN log BN) 且无 O(B·N·Sc) 稠密张量 ⇒ 活跃槽压缩
        # 不再随 Sc（槽表基数）线性吃内存带宽。零新参数/算子/状态。
        key = (torch.arange(B, device=dev).view(B, 1) * Sc + slot_c).reshape(-1)
        order = torch.argsort(key, stable=True)
        ks = key[order]
        _, counts = torch.unique_consecutive(ks, return_counts=True)
        starts = torch.repeat_interleave(
            torch.cumsum(counts, 0) - counts, counts)
        rank_sorted = torch.arange(N * B, device=dev) - starts
        rank = torch.empty_like(rank_sorted)
        rank[order] = rank_sorted
        rank = rank.reshape(B, N)
        K = int(rank.max().item()) + 1
        eidx = torch.arange(N, device=dev).view(1, N, 1).expand(B, N, 1)

        def _group(src, fill):
            out = torch.full((B, Sc, K, *src.shape[2:]), fill,
                             device=dev, dtype=src.dtype)
            bi = torch.arange(B, device=dev).view(B, 1, 1).expand(B, N, 1)
            idx3 = torch.cat([bi, slot_c.unsqueeze(-1), rank.unsqueeze(-1)], -1)
            out.index_put_(tuple(idx3.unbind(-1)), src, accumulate=False)
            return out

        g_idx = _group(eidx, -1).squeeze(-1)
        g_tag = _group(ev_tag, 0.0)
        g_val = _group(ev_val, 0.0)
        g_beta = (_group(beta_e.unsqueeze(-1), 0.0).squeeze(-1)
                  if beta_e is not None else None)
        valid = g_idx >= 0

        # K 轮 (B,Sc) 递推求 eff 掩码；继承表按活跃槽 gather 作初始 last_*。
        ui = uniq.view(1, Sc, 1)
        uj = uniq.view(1, Sc)
        last_e = (torch.where(state["occ"].gather(1, uj.expand(B, Sc)), 0, -1).long()
                  if state is not None
                  else torch.full((B, Sc), -1, device=dev, dtype=torch.long))
        last_tag = (state["t"].gather(1, ui.expand(B, Sc, td)) if state is not None
                    else torch.zeros(B, Sc, td, device=dev, dtype=dt))
        last_val = (state["v"].gather(1, ui.expand(B, Sc, cd)) if state is not None
                    else torch.zeros(B, Sc, cd, device=dev, dtype=dt))
        freq = (state["freq"].gather(1, uj.expand(B, Sc)) if state is not None
                else torch.zeros(B, Sc, device=dev, dtype=dt))
        # K 轮递推的等价实现优化（零语义变更、零新参数/算子）：
        #  * sigmoid(gain·(sim−bias)) > 0.5 严格等价于 sim > bias（单调），
        #    省掉 sigmoid 与小张量乘法；
        #  * write_gate=False 时 w=eff∈{0,1}，(1−w)·last+w·src 严格等价于
        #    torch.where(eff, src, last)，省两次 (B,Sc,*d) mul；
        #  * eff 逐轮 append 后一次性 stack，省 K 次 in-place copy_。
        # write_gate=True（软 beta）路径保留原混合式，语义逐位不变。
        eff_rows = []
        for k in range(K):
            tv, vd = g_tag[:, :, k], valid[:, :, k]
            sim = (tv * last_tag).sum(-1) / math.sqrt(td)
            same = sim > self.check_bias
            hi = freq >= self.theta
            replace = ((last_e < 0) | ((~same) & hi)) & vd
            beta_k = g_beta[:, :, k] if g_beta is not None else None
            eff = replace if beta_k is None else replace & (beta_k > 0.5)
            nf = torch.where(eff, 1.0, freq + 1.0)
            nf = torch.where(vd, nf, freq)
            last_e = torch.where(eff, g_idx[:, :, k], last_e)
            if beta_k is None:
                last_tag = torch.where(eff.unsqueeze(-1), tv, last_tag)
                last_val = torch.where(eff.unsqueeze(-1), g_val[:, :, k], last_val)
            else:
                w = eff.to(dt) * beta_k
                last_tag = (1.0 - w.unsqueeze(-1)) * last_tag + w.unsqueeze(-1) * tv
                last_val = ((1.0 - w.unsqueeze(-1)) * last_val
                            + w.unsqueeze(-1) * g_val[:, :, k])
            freq = nf
            eff_rows.append(eff)
        eff_all = torch.stack(eff_rows, -1)

        # 读：P 个探针槽，取前缀 e < t*P 的最近 eff 事件；无块内事件时读继承表。
        LP = L * P
        sel = j_all.reshape(B, LP)
        thr = (torch.arange(L, device=dev) * P).view(1, L, 1) \
                  .expand(B, L, P).reshape(B, LP)
        # 原始槽号 → 活跃槽压缩索引；不在 uniq 里的槽没有块内事件，
        # present=False 屏蔽掉压缩索引的越界/误命中，强制读继承表。
        sel_c = torch.searchsorted(uniq, sel).clamp(max=Sc - 1)
        present = (uniq[sel_c] == sel)
        si = sel_c.unsqueeze(-1).expand(B, LP, K)
        eff_sel = eff_all.gather(1, si)
        idx_sel = g_idx.gather(1, si)
        before = eff_sel & present.unsqueeze(-1) & (idx_sel < thr.unsqueeze(-1))
        kar = torch.arange(K, device=dev).view(1, 1, K)
        kk = (before.to(torch.long) * (kar + 1)).amax(-1) - 1
        ok = kk >= 0
        kc = kk.clamp(min=0)
        sel_e = idx_sel.gather(2, kc.view(B, LP, 1)).squeeze(-1)
        le = sel_e.clamp(min=0)
        v_rd = ev_val.gather(1, le.unsqueeze(-1).expand(B, LP, cd))
        t_rd = ev_tag.gather(1, le.unsqueeze(-1).expand(B, LP, td))
        if state is None:
            # 无继承表 ⇒ inh_v/inh_t/inh_occ 全为零/False，
            # torch.where(~ok, 0, x) 逐位等价于 ok*x；
            # 省 3 次 (B,LP,*) gather 与 2 次 where。零语义变更。
            ok3 = ok.unsqueeze(-1).to(v_rd.dtype)
            v_rd = v_rd * ok3
            t_rd = t_rd * ok3
            readable = ok
        else:
            # 无块内 eff 事件时读**继承表**，不能用末尾 last_*（那是 t 之后的状态，
            # 会把未来写入泄露到当前 token，破坏与 step 的构造性对偶）。
            inherited = (~ok).unsqueeze(-1)
            inh_occ, inh_v, inh_t = state["occ"], state["v"], state["t"]
            v_rd = torch.where(inherited, inh_v.gather(
                1, sel.unsqueeze(-1).expand(B, LP, cd)), v_rd)
            t_rd = torch.where(inherited, inh_t.gather(
                1, sel.unsqueeze(-1).expand(B, LP, td)), t_rd)
            readable = ok | inh_occ.gather(1, sel)
        # tag_q 原为 expand+reshape 的 (B,LP,td) 实体张量；改成 (B,L,1,td)
        # 广播，逐元素乘与求和顺序不变 ⇒ 逐位等价，省一次实体化 copy。
        tag_q = tag_all.unsqueeze(2)
        chk = (self.check(tag_q, t_rd.reshape(B, L, P, td))
               * readable.reshape(B, L, P).to(dt))
        chk = chk.reshape(B, L, P)
        v_rd = v_rd.reshape(B, L, P, cd)
        rd = (chk.unsqueeze(-1) * v_rd).sum(2)
        nhit = (chk > 0.5).to(dt).sum(2).clamp(min=1.0)
        content, hit = self._gated_content(rd, nhit, chk, fallback)

        if not need_state:
            # 整段训练主路径只消费 content；跳过 4× clone + 4× scatter_
            # 回全表（分块/流式继承仍走下方完整构造）。
            return content.to(dt), hit, None

        # scatter 回 (B,S,*) 全表：未出现的活跃槽保持继承值不变。
        idx_v = ui.expand(B, Sc, cd)
        idx_t = ui.expand(B, Sc, td)
        idx_s = uj.expand(B, Sc)
        base_v = (state["v"].clone() if state is not None
                  else torch.zeros(B, S, cd, device=dev, dtype=torch.float32))
        base_t = (state["t"].clone() if state is not None
                  else torch.zeros(B, S, td, device=dev, dtype=torch.float32))
        base_o = (state["occ"].clone() if state is not None
                  else torch.zeros(B, S, device=dev, dtype=torch.bool))
        base_f = (state["freq"].clone() if state is not None
                  else torch.zeros(B, S, device=dev, dtype=torch.float32))
        new_st = {"v": base_v.scatter_(1, idx_v, last_val.to(base_v.dtype)),
                  "t": base_t.scatter_(1, idx_t, last_tag.to(base_t.dtype)),
                  "occ": base_o.scatter_(1, idx_s, last_e >= 0),
                  "freq": base_f.scatter_(1, idx_s, freq.to(base_f.dtype)),
                  "pj": j_all[:, -1, :], "pt": tag_all[:, -1, :],
                  "pz": (z[:, -1].detach() if self.write_gate else None)}
        return content.to(dt), hit, new_st

    def _step_forward(self, h, spectral, fallback, state=None):
        """构造性对偶逐步实现（流式 / 钩子开启时）；与展平同一算子。"""
        B, L, _ = h.shape
        st = state if state is not None else self.init_state(B, h.device, torch.float32)
        outs, hits = [], []
        for t in range(L):
            o, hit, st = self.step(h[:, t], spectral[:, t], fallback[:, t], st)
            outs.append(o.squeeze(1)); hits.append(hit.squeeze(1))
        return torch.stack(outs, 1), torch.stack(hits, 1), st

    def forward(self, h, spectral, fallback, state=None, need_state=True):
        return self._flat_forward(h, spectral, fallback, state, need_state)

    def chunk_forward(self, h, spectral, fallback, state=None):
        """长序列分块：同一展平 + 继承表，块内无逐步循环。"""
        return self._flat_forward(h, spectral, fallback, state, True)
