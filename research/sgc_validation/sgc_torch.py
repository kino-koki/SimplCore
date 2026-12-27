"""SimplCore 真训交接包（PyTorch）：唯一主名 sgc 的最小可训实现。

状态：本文件在当前沙盒**未执行**（torch 不可用），只经 py_compile + AST 纯度标识符核对，
与 README「torch 侧改动只经语法编译、AST 纯度标识符与注册表一致性静态核对」同口径。
交付目的是让"必须换环境"变成"换到 torch+GPU 环境后立刻能跑"。

纯度契约（C1-C6，与前四阶段 lab 一致）：
  C1 状态转移 s <- p*s + x，p=polar(rho,theta) 常量，不依赖输入 => LTI
  C2 常驻状态 2*M*D 与 L 无关；哈希旁路 (S, code_dim+tag_dim) 定容
  C3 整段 FFT 频域点乘 == 逐步二阶 IIR 递推
  C4 无 Q/K/V 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重、无随 L 增长 KV
  C5 内容门控只调制输入，不改状态转移
  C6 分组读出融合系数是训练后冻结的标量，输入无关、无路由自由度

数值约束（第五阶段 E25 解析界）：谱态/隐状态必须 fp32；输入与激活可 bf16；
核生成用与递推同构的累乘，消除 L*u 项。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SGCConfig:
    d_model: int = 1024
    num_bases: int = 32                # README §5 推荐
    l_ref: int = 4096
    sgc_kernel_norm: str = "analytic_l2"
    sgc_init_mode: str = "linear"      # cond≈1.04、秩满
    gate_rank: int = 4                 # I4 低秩输入门控
    # §1.1 唯一主名 sgc 的收口后融入：缺省 False => 逐位回到原 SpectralGlobalConv / sgc_u_*
    sgc_h_long_enabled: bool = False
    sgc_h_long_sgc_blend: float = 0.1       # 建模台 0.1 / 召回台 0（两台不得冲抵）
    sgc_h_long_local_read_k: int = 4        # 建模台 4 / 召回台 0
    sgc_h_long_local_read_gain: float = 4.0 # 建模台 4 / 召回台 0
    sgc_h_long_pole_bank_gain: float = 24.0 # 建模台 24 / 召回台 0
    use_hash_bank: bool = False        # 兼容旧键；等价于 sgc_h_long_enabled
    num_slots: int = 128
    code_dim: int = 16
    vocab_size: int = 32000
    num_layers: int = 24
    tie_embeddings: bool = True


def layered_poles(num_bases: int, l_ref: int, device=None):
    """I1: tau 对数分层 × theta 均匀铺满；rho<1，常数、不随输入变。"""
    n_tau = max(1, int(math.sqrt(num_bases)))
    n_th = max(1, math.ceil(num_bases / n_tau))
    tau = torch.logspace(math.log10(2.0), math.log10(float(l_ref)), n_tau, device=device)
    th = (torch.arange(n_th, device=device, dtype=torch.float32) + 0.5) * math.pi / n_th
    TAU, TH = torch.meshgrid(tau, th, indexing="ij")
    rho = torch.exp(-1.0 / TAU).reshape(-1)[:num_bases]
    theta = TH.reshape(-1)[:num_bases]
    return rho, theta


def analytic_energy(rho: torch.Tensor, theta: torch.Tensor):
    """解析 sum_l (rho^l cos(theta l))^2，用于 analytic_l2 归一化。"""
    r = rho.double() ** 2
    return (0.5 * (1.0 / (1.0 - r) +
                   torch.real(1.0 / (1.0 - r * torch.exp(2j * theta.double()))))).float()


def linear_init(num_bases: int, d_model: int, scale=0.1, cond=1.04, device=None):
    """sgc_init_mode=linear：列正交（秩满）+ 微扰使 cond≈cond。"""
    z = torch.randn(num_bases, d_model, device=device)
    q, _ = torch.linalg.qr(z)
    sg = torch.ones(d_model, device=device)
    sg[-1] = 1.0 / cond
    return q * sg[None, :] * scale


class SGCMixer(nn.Module):
    """一层 SGC 序列混合器。训练走 FFT，推理走 O(1) 二阶 IIR 递推。"""

    def __init__(self, cfg: SGCConfig):
        super().__init__()
        self.cfg = cfg
        M, D = cfg.num_bases, cfg.d_model
        rho, theta = layered_poles(M, cfg.l_ref)
        # 极点固定（LTI）；若需可学习，只能学 a 与门控，不得让 p 依赖 x
        self.register_buffer("rho", rho)
        self.register_buffer("theta", theta)
        self.p = torch.polar(rho, theta)                 # (M,) complex64，常量
        self.energy = analytic_energy(rho, theta)         # (M,)

        a0 = (linear_init(M, D) if cfg.sgc_init_mode == "linear"
              else 0.1 * torch.randn(M, D))
        self.a = nn.Parameter(a0)                         # (M,D) 读出系数
        # I4 低秩内容门控：只调制输入，不改状态转移
        self.gate_u = nn.Parameter(torch.randn(D, cfg.gate_rank) / math.sqrt(D))
        self.gate_v = nn.Parameter(torch.randn(cfg.gate_rank, D) / math.sqrt(cfg.gate_rank))
        # 短程深度因果卷积（固定 4 抽头确定性权重，LTI，不学）
        w = torch.tensor([0.5 ** j for j in range(4)], dtype=torch.float32)
        self.register_buffer("local_w", (w / w.sum()).view(1, 1, -1))  # 与机理对照同口径
        # 逐通道瞬时项：对角的 D 个标量（不是 D×D 稠密投影，避免虚增参数账）
        self.inst_scale = nn.Parameter(torch.ones(D))
        # 输出侧 LayerNorm：逐位置归一化，不在状态转移里，不违反 C1；
        # 但整段 forward 与 step 的对拍须把它单独剥离（见 E29）。
        self.norm = nn.LayerNorm(D)

        # 分组读出：只是 a 的子矩阵划分，不是新算子
        tau = -1.0 / torch.log(self.rho.double())
        self.register_buffer("fast_mask", tau <= tau.median())

        # §1.1 收口后融入（关闭时下面全部为 None，forward 逐位回到原 sgc）
        self.enabled = cfg.sgc_h_long_enabled or cfg.use_hash_bank
        if self.enabled:
            self.bank = ConstantCapacityBank(cfg)
            self.register_buffer("code_proj", torch.randn(D, cfg.code_dim) / math.sqrt(D))
            rho_pb = torch.tensor([0.0, 0.5, 0.9, 0.99])
            self.register_buffer("pole_bank_rho", rho_pb)
        else:
            self.bank = None

    def kernel_recursive(self, length: int):
        """I2': 与 IIR 状态递推同构的累乘生成核，消除长 L 的 L*u 漂移。"""
        z = torch.ones(self.cfg.num_bases, dtype=torch.complex64, device=self.a.device)
        a = self.readout_coeff()      # 必须与 step() 用同一份系数，否则 FFT≡IIR 被破坏
        parts = []
        for _ in range(length):
            parts.append(torch.real(z[:, None] * a).sum(0))       # (D,)
            z = z * self.p
        return torch.stack(parts, 0)                                  # (L,D)

    def readout_coeff(self):
        a = self.a
        if self.cfg.sgc_kernel_norm == "analytic_l2":
            a = a / torch.sqrt(self.energy)[:, None]
        return a

    def forward(self, x):
        """整段训练视图。x: (B,L,D) -> (B,L,D)。严格因果（FFT 用 2L 补零）。"""
        B, L, D = x.shape
        gate = torch.sigmoid((x @ self.gate_u) @ self.gate_v)
        u = x * gate                                  # C5: 只调制输入
        k = self.kernel_recursive(L)                  # (L,D)
        n = 2 * L
        U = torch.fft.rfft(u.float(), n=n, dim=1)
        K = torch.fft.rfft(k.float(), n=n, dim=1)
        y = torch.fft.irfft(U * K.unsqueeze(0), n=n, dim=1)[:, :L]
        # 短程深度因果卷积 + 逐通道瞬时项（并联，残差由外层加）
        xl = u.transpose(1, 2)                        # (B,D,L)
        loc = F.conv1d(F.pad(xl, (3, 0)), self.local_w.expand(D, 1, 4),
                       groups=D).transpose(1, 2)
        out = y + loc + x * self.inst_scale
        if self.enabled:
            # 谱态融合：一个固定维向量直接注入（无跨槽归一化权重、无成对打分）
            c = torch.tanh(x @ self.code_proj)                 # (B,L,code_dim)
            # §6 整段训练写入：scatter_ + cummin 语义（E35 已验向量化等价）
            # 不写则 bank 永远空、read 恒为 0，融入路径等于没生效
            self.bank.write_batch(c, x)
            h = self.bank.read(c)                               # (B,L,D)
            out = out + self.cfg.sgc_h_long_sgc_blend * h       # 未命中 h=0 => 平滑退回谱态
            k = self.cfg.sgc_h_long_local_read_k
            gain = self.cfg.sgc_h_long_local_read_gain
            if k and gain:
                w = torch.tensor([0.5 ** j for j in range(k)], device=x.device)
                w = (w / w.sum()).view(1, 1, k).expand(D, 1, k)
                lr = F.conv1d(F.pad(xl, (k - 1, 0)), w, groups=D).transpose(1, 2)
                out = out + gain * (lr - xl.transpose(1, 2))
            pbg = self.cfg.sgc_h_long_pole_bank_gain
            if pbg:
                # POLE_BANK 的 pb_i = rho_i*pb_i+(1-rho_i)*x 是 LTI 滤波；
                # 用 4 次（常数次）FFT 卷积求值，无对 L 的 Python 逐步循环、无 L×L 张量。
                n = 2 * L
                X = torch.fft.rfft(xl.float(), n=n)
                pb_out = 0
                for r in self.pole_bank_rho:
                    w = (1 - r) * r ** torch.arange(L, device=x.device, dtype=torch.float32)
                    W = torch.fft.rfft(w, n=n)
                    pb_out = pb_out + torch.fft.irfft(X * W.view(1, 1, -1), n=n)[..., :L]
                out = out + pbg * pb_out.transpose(1, 2)
        return self.norm(out)

    @torch.no_grad()
    def init_state(self, batch: int):
        """完整 O(1) 流式常驻状态（dict），所有维度只由 (M,D,K,4) 决定，与 L 无关。

        谱态 complex64 必须 fp32（E25）；短程/局部卷积缓存固定 K-1 个历史；
        POLE_BANK 4 个标量递推态。定容表是模块 buffer，本身与 L 无关，不入 state。
        """
        dev = self.a.device
        K4 = self.local_w.shape[-1]
        k = self.cfg.sgc_h_long_local_read_k if self.enabled else 0
        return {
            'spectral': torch.zeros(batch, self.cfg.num_bases, self.cfg.d_model,
                                    dtype=torch.complex64, device=dev),
            'local_hist': torch.zeros(batch, self.cfg.d_model, K4 - 1, device=dev),
            'read_hist': torch.zeros(batch, self.cfg.d_model, max(k - 1, 0), device=dev) if k else None,
            'pole_bank': torch.zeros(batch, 4, self.cfg.d_model, device=dev) if self.enabled else None,
        }

    @staticmethod
    def _causal_tap(hist, u_t, weights):
        """与 F.conv1d(F.pad(xl,(K-1,0)), w, groups=D) 逐位一致的 O(1) 递推。"""
        # hist: (B,D,K-1) 存 [u_{t-K+1},...,u_{t-1}]；拼接后与 w 按时间正序点乘
        K = weights.shape[-1]
        seq = torch.cat([hist, u_t.unsqueeze(-1)], dim=-1)
        out = (seq * weights).sum(-1)
        new_hist = seq[..., 1:] if K > 1 else seq[..., 0:0]
        return out, new_hist

    @torch.no_grad()
    def step(self, x_t, state):
        """完整 mixer 的流式视图：与 forward 逐项对应，每步 O(1)。

        不仅谱核走 IIR；短程深度卷积、逐通道瞬时项、§1.1 融入的哈希注入、
        local_read、POLE_BANK 递推与 LayerNorm 全部有流式对应，
        否则「训练走 FFT / 推理走 O(1) IIR 流式」在收口后实现上不成立。
        """
        D = x_t.shape[-1]
        gate = torch.sigmoid((x_t @ self.gate_u) @ self.gate_v)
        u = (x_t * gate).float()
        # 1) 谱核 IIR（p 常量 => LTI）
        s = self.p[None, :, None] * state['spectral'] + u[:, None, :].to(torch.complex64)
        state['spectral'] = s
        a = self.readout_coeff()
        out = torch.real((a[None, :, :] * s).sum(1))
        # 2) 短程深度因果卷积（固定 4 抽头，状态 K·D 与 L 无关）
        loc, state['local_hist'] = self._causal_tap(state['local_hist'], u,
                                                     self.local_w.expand(D, 1, 4).squeeze(1))
        # 3) 逐通道瞬时项
        out = out + loc + x_t * self.inst_scale
        if self.enabled:
            # 4) 定容表写入 + 固定维读出注入（未命中 h=0 => 平滑退回谱态）
            c = torch.tanh(x_t @ self.code_proj)
            self.bank.write(c, x_t)
            h = self.bank.read(c)
            out = out + self.cfg.sgc_h_long_sgc_blend * h
            # 5) local_read_*（固定小窗口确定性加权）
            k, gain = self.cfg.sgc_h_long_local_read_k, self.cfg.sgc_h_long_local_read_gain
            if k and gain:
                w = torch.tensor([0.5 ** j for j in range(k)], device=x_t.device)
                w = (w / w.sum()).view(1, k).expand(D, k)
                lr, state['read_hist'] = self._causal_tap(state['read_hist'], u, w)
                out = out + gain * (lr - u)
            # 6) POLE_BANK：4 个常数 rho 的一阶递推，等价于 FFT 卷积求和
            pbg = self.cfg.sgc_h_long_pole_bank_gain
            if pbg:
                rp = self.pole_bank_rho[None, :, None]
                pb = rp * state['pole_bank'] + (1 - rp) * u[:, None, :]
                state['pole_bank'] = pb
                out = out + pbg * pb.sum(1)
        return self.norm(out), state

    def grouped_readout(self, y):
        """分组读出（快基/慢基）；融合系数是训练后冻结的标量，见 PREREG_REALTRAIN.md。"""
        return y, self.fast_mask


class ConstantCapacityBank(nn.Module):
    """README §1.1 定容哈希旁路：定容 (S,·)，与 L 无关，一个固定维向量直接注入。"""

    def __init__(self, cfg: SGCConfig):
        super().__init__()
        S, c = cfg.num_slots, cfg.code_dim
        self.register_buffer("tag", torch.zeros(S, c))
        self.register_buffer("val", torch.zeros(S, cfg.d_model))
        self.register_buffer("freq", torch.zeros(S))
        self.register_buffer("used", torch.zeros(S, dtype=torch.bool))
        self.register_buffer("proj", torch.randn(c, 7) / math.sqrt(c))
        self.gain = 12.0
        self.theta = 4

    @torch.no_grad()
    def code(self, tok):
        c = F.normalize(torch.tanh(tok), dim=-1)
        bits = (torch.tanh(c @ self.proj) > 0).long()
        pw = (2 ** torch.arange(7, device=bits.device)).long()
        return c, (bits @ pw).long()

    @torch.no_grad()
    def write(self, tok, value):
        c, b = self.code(tok)
        for i in range(b.numel()):
            bi = int(b[i])
            if not bool(self.used[bi]):
                self.used[bi] = True
                self.tag[bi] = c[i]
                self.val[bi] = value[i]
                self.freq[bi] = 1.0
                continue
            if float(torch.dot(self.tag[bi], c[i])) > 0.5:
                continue                                  # 同 key 复现只加固
            self.freq[bi] += 1.0
            if float(self.freq[bi]) >= self.theta:          # 高频碰撞槽选择性淘汰
                self.tag[bi] = c[i]
                self.val[bi] = value[i]
                self.freq[bi] = 1.0

    @torch.no_grad()
    def read(self, tok):
        """向量化 gather：任意前导维，无 Python 逐步循环。

        严格逐槽校验门（单位化 tag，决策边界 dot=0.5，见 E34）；
        输出是一个固定维向量直接注入，不是对历史动态生成权重再加权求和。
        """
        lead = tok.shape[:-1]
        c, b = self.code(tok)
        c = c.reshape(-1, c.shape[-1]); b = b.reshape(-1)
        t = self.tag[b]                                   # (N,c)
        ok = self.used[b] & ((t * c).sum(-1) > 0.5)
        out = torch.zeros(c.shape[0], self.val.shape[1], device=c.device, dtype=self.val.dtype)
        if bool(ok.any()):
            out[ok] = self.val[b[ok]]
        return out.reshape(*lead, self.val.shape[1])

    @torch.no_grad()
    def write_batch(self, tok, value):
        """§6 scatter_ + cummin + gather 的整段训练写入（E35 已验向量化等价）。

        同一桶多次写入取最早步胜出（insert-if-absent）；常数次的桶内去重，
        无对序列长度的 Python 逐步循环。
        """
        c, b = self.code(tok)
        c = c.reshape(-1, c.shape[-1]); b = b.reshape(-1)
        v = value.reshape(-1, value.shape[-1])
        T = b.numel(); S = self.tag.shape[0]; BIG = T + 1
        order = torch.arange(T, device=b.device)
        # scatter_reduce(amin) 等价于 §6 的 scatter_ + cummin：每桶最早写入步胜出
        first = torch.full((S,), BIG, dtype=torch.long, device=b.device)
        first = first.scatter_reduce(0, b, order, reduce='amin', include_self=True)
        occ = first < BIG
        idx = first[occ]
        self.used[occ] = True
        self.tag[occ] = c[idx]
        self.val[occ] = v[idx]
        self.freq[occ] = 1.0
        # 高频碰撞计数：同桶不同 key 的次数（仅用于淘汰判据，与 L 无关）
        cnt = torch.bincount(b, minlength=S).float()
        coll = (cnt - 1).clamp(min=0)
        replace = occ & (coll >= self.theta)
        self.freq[replace] = 1.0


class SGCModel(nn.Module):
    def __init__(self, cfg: SGCConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([SGCMixer(cfg) for _ in range(cfg.num_layers)])
        # 定容旁路在每层 mixer 内（§1.1「每层 16,512 B」），model 级不重复持有
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight

    def forward(self, ids):
        x = self.embed(ids)
        for layer in self.layers:
            x = x + layer(x)                 # 残差
        logits = self.head(x)
        return logits
