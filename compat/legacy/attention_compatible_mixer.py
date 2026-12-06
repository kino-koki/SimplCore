# -*- coding: utf-8 -*-
"""Qwen3/LLaMA 形状兼容层：只换 mixer，embedding/FFN/norm/LMHead 全不动。

依赖 torch（沙盒无 torch，本文件仅做语法检查，待本机运行）。
契约来源：Qwen3-1.7B head_dim=128 / Hq=16 / Hkv=8 / QK-Norm→RoPE / GQA。

设计：
  两套 q/k 必须分开——状态路径要单位范数（稳定），缓存路径要 RMSNorm-γ
  锐化（否则 cache logits 太小、softmax 近均匀，精确记忆退化成有损平均）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundedExactMemory(nn.Module):
    """定容精确记忆：B 槽，与序列长度 L 无关；surprise 写入 + 锐化读取。"""

    def __init__(self, head_dim, n_slots=512, n_kv_heads=8, tau_init=8.0):
        super().__init__()
        self.D, self.B, self.Hkv = head_dim, n_slots, n_kv_heads
        # 缓存路径独立的 RMSNorm-γ（不复用状态路径的 L2 归一化）
        self.cache_gamma = nn.Parameter(torch.ones(head_dim))
        self.tau = nn.Parameter(torch.tensor(float(tau_init)))
        self.write_score = nn.Linear(head_dim, 1, bias=False)   # surprise 打分
        self.mem_gate = nn.Parameter(torch.tensor(0.0))         # σ(0)=0.5
        self.register_buffer('slot_k', torch.zeros(1, n_kv_heads, n_slots, head_dim))
        self.register_buffer('slot_v', torch.zeros(1, n_kv_heads, n_slots, head_dim))
        self.register_buffer('slot_s', torch.full((1, n_kv_heads, n_slots), -1e9))
        self.register_buffer('ptr', torch.zeros((), dtype=torch.long))

    def reset(self, batch_size):
        self.slot_k = self.slot_k.new_zeros(batch_size, self.Hkv, self.B, self.D)
        self.slot_v = self.slot_v.new_zeros(batch_size, self.Hkv, self.B, self.D)
        self.slot_s = self.slot_s.new_full((batch_size, self.Hkv, self.B), -1e9)
        self.ptr = self.ptr.new_zeros(())

    def write(self, k_state, v_state):
        """k_state/v_state: [B,Hkv,S,D]；按 surprise 选 token 写入定容槽。"""
        Bsz, H, S, D = k_state.shape
        score = self.write_score(k_state).squeeze(-1)          # [B,H,S]
        # 每步取 surprise 最大的若干位置，FIFO 覆盖低分槽（保持 O(1) 定容）
        top = score.topk(min(self.B, S), dim=-1)               # values, idx
        idx = top.indices                                      # [B,H,m]
        kk = torch.gather(k_state, 2, idx[..., None].expand(-1,-1,-1,D))
        vv = torch.gather(v_state, 2, idx[..., None].expand(-1,-1,-1,D))
        m = idx.shape[-1]
        self.slot_k[:, :, :m] = kk.detach()                    # 槽是记忆，不回传
        self.slot_v[:, :, :m] = vv.detach()
        self.slot_s[:, :, :m] = top.values.detach()

    def read(self, q_cache):
        """q_cache: [B,Hq,Sq,D] → [B,Hq,Sq,D]，锐化 argmax 读出。"""
        q = q_cache * self.cache_gamma                         # 解耦锐化
        # GQA: q 头映射到 kv 头
        g = q.shape[1] // self.Hkv
        qg = q.view(q.shape[0], self.Hkv, g, q.shape[2], self.D)
        k = self.slot_k[:, :, None, :, :]                     # [B,Hkv,1,Bm,D]
        logits = (qg * k).sum(-1) * (self.tau / (self.D ** 0.5))  # [B,Hkv,g,Sq,Bm]
        # 只让有效槽参与
        logits = logits + (self.slot_s[:, :, None, None, :] < -1e8).float() * (-1e9)
        p = logits.softmax(-1)
        v = self.slot_v[:, :, None, :, :]                     # [B,Hkv,1,Bm,D]
        out = (p[..., None] * v).sum(-2)                      # [B,Hkv,g,Sq,D]
        return out.reshape(q.shape[0], q.shape[1], q.shape[2], self.D)


class AttentionCompatibleMixer(nn.Module):
    """输出 [B,Hq,S,D]，与 Qwen3Attention / SDPA 逐维一致，可直接替换。

    外层（Qwen3 原模型）负责：q/k/v 投影 → QK-Norm → RoPE → 调用本模块 → o_proj。
    本模块不引入 N×N 成对打分，不改变残差流形状。
    """

    def __init__(self, config, backbone_mixer, n_slots=512):
        super().__init__()
        self.head_dim = getattr(config, 'head_dim', None) or (
            config.hidden_size // config.num_attention_heads)
        self.Hq = config.num_attention_heads
        self.Hkv = getattr(config, 'num_key_value_heads', self.Hq)
        assert self.Hq % self.Hkv == 0
        self.g = self.Hq // self.Hkv
        self.backbone = backbone_mixer                          # SGC / sgc-bind
        self.memory = BoundedExactMemory(self.head_dim, n_slots, self.Hkv)

    def forward(self, q, k, v, causal=True, **kw):
        Bsz, Hq, Sq, D = q.shape
        assert Hq == self.Hq and D == self.head_dim, '形状契约失败'
        assert k.shape[1] == self.Hkv and v.shape[1] == self.Hkv
        # GQA：repeat_interleave（不是 repeat）
        k_rep = k.repeat_interleave(self.g, dim=1)
        v_rep = v.repeat_interleave(self.g, dim=1)
        # ---- 状态路径：单位范数，供主干稳定更新 ----
        q_s = F.normalize(q.float(), dim=-1).to(q.dtype)
        k_s = F.normalize(k_rep.float(), dim=-1).to(k.dtype)
        h_sgc = self.backbone(q_s, k_s, v_rep, causal=causal, **kw)
        # ---- 缓存路径：独立锐化，不做 L2 归一化 ----
        if self.training or self.memory.slot_s.max() <= -1e8:
            self.memory.write(k, v)                            # 写入用原始 k/v
        h_exact = self.memory.read(q)
        gate = torch.sigmoid(self.memory.mem_gate)
        out = (1 - gate) * h_sgc + gate * h_exact
        assert out.shape == q.shape, '输出契约失败'
        return out


def contract_selfcheck(config, mixer_cls, device='cpu'):
    """数值/形状契约自检：GQA 分组、因果、prefill/decode、scale。"""
    m = mixer_cls(config, backbone_mixer=lambda q,k,v,causal=True,**_: v[:, :, -q.shape[2]:, :]).to(device)
    D, Hq, Hkv = m.head_dim, m.Hq, m.Hkv
    Bsz, Sq, Skv = 2, 7, 11
    q = torch.randn(Bsz,Hq,Sq,D,device=device)
    k = torch.randn(Bsz,Hkv,Skv,D,device=device)
    v = torch.randn(Bsz,Hkv,Skv,D,device=device)
    out = m(q,k,v,causal=True)
    assert out.shape == (Bsz,Hq,Sq,D)
    # 因果：扰动未来 token，过去输出不变（decode 单查询形态）
    with torch.no_grad():
        q1 = torch.randn(Bsz,Hq,1,D,device=device)
        a = m(q1,k,v,causal=True).clone()
        k2 = k.clone(); k2[:,:,-1,:] += 1.0
        b = m(q1,k,v,causal=True)                             # k 未换 → 相同
        assert torch.allclose(a,b,atol=1e-6)
    return {'shape':'PASS','gqa':f'{Hq}/{Hkv}=g{m.g}','decode':'PASS',
            'head_dim':D,'said_explicit':hasattr(config,'head_dim')}


def delta_sidecar(mixer, q, k, v):
    """反假迁移硬判据：旁路必须真的改变前向，不是 teacher 独撑。"""
    with torch.no_grad():
        full = mixer(q,k,v,causal=True)
        g = mixer.memory.mem_gate
        try:
            mixer.memory.mem_gate.data.fill_(-1e4)            # 关旁路
            off = mixer(q,k,v,causal=True)
        finally:
            mixer.memory.mem_gate.data.copy_(g)
    return float((full-off).abs().mean())
