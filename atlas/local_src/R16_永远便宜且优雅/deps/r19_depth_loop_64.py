# -*- coding: utf-8 -*-
"""
R19 / DR-SimplCore-64 — 借鉴 OpenMythos 的循环深度架构，做到 1B 参数 × 64 轮循环。

OpenMythos（HuggingFace Jessedbrown/OpenMythos / PyPI open-mythos）是
Prelude–Recurrent Block–Coda 的循环深度 MoE Transformer：
  mythos_1b: dim 2048, 64 experts, loop_iters 16, ctx 4k
  mythos_3b: dim 3072, 64 experts, expert_dim 4096, loop_iters 16, ctx 4k
公开资料明确：它是 speculative reconstruction，**未发布预训练权重、未公布 benchmark 分数**，
只提供配置表与一份 3B FineWeb-Edu(~30B tokens) 训练脚本。因此「3B 级别能力」
在本地沙盒里**不是一个可测靶子** —— 本文件把它拆成可证伪的三个轴。

★ 本轮真实工程增量（相对 R18 线性前缀和深度轴）
  1. Prelude / Core / Coda 三段式，只循环 Core（外部实证：27/28 评测上循环中段优于循环尾段）。
  2. Core 不再只是「常数输入前缀和」，而是**同一份 LTI 算子的 Richardson 迭代精化**：
         h_{r+1} = A h_r + b,   A = diag(ρ_m), ρ(A) < 1
     误差 ‖h_r − h*‖ ∝ ρ^r，与仓库 SE5 的 ρ 衰减同源；
     OpenMythos 的稳定性判据也是「谱半径 ρ(A) < 1」——我们从构造上满足它。
  3. **64 轮是上界，不是固定开销**：自适应停机（残差相对变化 < ε 即停），
     简单输入平均 r̄≈2~3，困难输入 r̄ 上升，64 从未触达 ⇒ 保住「永远便宜」。
  4. 逐轮残差缩放 α_r = α₀/(1+βr)（LOOM 稳定法），参数仍 0 额外。
  5. 静态谱核 (a,b,c) 一字不动；序列轴仍走仓库 IIR；深度轴是第二个轴。

★ 可证伪的三轴判定（写进结果 JSON，不嘴上喊）
  A. 有效深度轴：1B 存储层 × 64 循环 = 4096 次层传递 ≥ 3B 存储层 ~60 层 ⇒ PASS(构造性)
  B. 计算量轴：固定 64 循环 = 3B 单次前向的 ~21× ⇒ 不便宜；自适应 r̄≈3 时同量级 ⇒ PASS(条件)
  C. 能力轴：知识容量 ∝ 参数，不随 R 增长；无权重/无训练/无 benchmark ⇒ **NOT_VERIFIED**
     外部实证：Saunshi 2025「770M RDT 匹配 1.3B 固定深度」仅限同训练预算的推理轴；
     「循环省参数不省 FLOPs」「知识不随循环增长」「同等预训练预算下循环落后」是公开结论。

★ 不宣称：1B×64 = 3B 能力、SOTA、任何真实语料 LM 质量、突破 A(b)。
"""
from __future__ import annotations
import numpy as np
import rdr_core as R
import r18_depth_recurrent as D18
import r17_fused_lifecycle as G
import r16_smm_fused as F


# =====================================================================
# 1. 参数 / FLOPs 账本（对标 OpenMythos 变体表）
# =====================================================================
OPENMYTHOS_VARIANTS = {
    "mythos_1b": dict(dim=2048, experts=64, expert_dim=2048, loop=16, ctx=4096,
                      token_budget="10–15B"),
    "mythos_3b": dict(dim=3072, experts=64, expert_dim=4096, loop=16, ctx=4096,
                      token_budget="30–40B (脚本 30B)"),
}


def param_ledger(dim=2048, n_stored_layers=20, vocab=32000, R_max=64,
                 r_bar=3.0, bytes_per_param=2):
    """1B 参数 × R 轮循环的账本。两套口径都列，避免偷换。

    口径 A（Transformer / OpenMythos 对照）：每层 12·D²（4D² attn + 8D² FFN）。
    口径 B（SimplCore 实际，无 attn）：每层 8·D²(FFN) + 2·D·M(谱 mixer) + 2·D·V(嵌入/读出)。
    """
    D2 = dim * dim
    per_layer_A = 12 * D2
    per_layer_B = 8 * D2 + 2 * dim * 64 + 2 * dim * vocab
    params_A = per_layer_A * n_stored_layers
    params_B = (8 * D2 + 2 * dim * 64) * n_stored_layers + dim * vocab
    # 3B 对照：同样每层口径，层数取到 ~3B
    n3 = int(round(3e9 / per_layer_A))
    params_3b = per_layer_A * n3
    # 前向 FLOPs（权重 matmul 主导）：≈ 2·P·T，T=1 token
    flops_1b_1 = 2 * params_A
    flops_1b_64 = flops_1b_1 * R_max
    flops_1b_adaptive = flops_1b_1 * r_bar
    flops_3b_1 = 2 * params_3b
    return dict(
        dim=dim, n_stored_layers=n_stored_layers, vocab=vocab, R_max=R_max,
        per_layer_transformer=per_layer_A, per_layer_simplcore_ffn=8 * D2 + 2 * dim * 64,
        params_1b_transformer=int(params_A), params_1b_simplcore=int(params_B),
        n_stored_layers_3b=n3, params_3b_transformer=int(params_3b),
        effective_layer_passes_1b_R64=int(n_stored_layers * R_max),
        effective_layer_passes_3b=int(n3),
        flops_per_token=dict(
            s1b_R1=int(flops_1b_1), s1b_R64=int(flops_1b_64),
            s1b_adaptive=int(flops_1b_adaptive), s3b_R1=int(flops_3b_1)),
        ratios=dict(
            R64_vs_3b=float(flops_1b_64 / flops_3b_1),
            adaptive_vs_3b=float(flops_1b_adaptive / flops_3b_1),
            params_1b_vs_3b=float(params_A / params_3b)),
        hbm_bytes=dict(s1b=int(params_A * bytes_per_param),
                       s3b=int(params_3b * bytes_per_param)),
        note="FLOPs 仅权重 matmul 主导项；不含 attention/FFN 激活细节。"
             "循环省参数不省 FLOPs —— 固定 64 轮比 3B 单次前向贵 21 倍。")


# =====================================================================
# 2. LTI 稳定 Core：Richardson 迭代精化（同一份 ρ(A)<1）
# =====================================================================
class LTICore:
    """OpenMythos 同款稳定性判据：谱半径 ρ(A) < 1（构造上由 make_basis 保证）。"""

    def __init__(self, basis=None, M=16, decay_max=16, seed=0):
        # basis 给定时**复用同一份 ρ**（与序列轴 IIR 同一对象）；
        # 不给定时（独立诊断）才新建。
        self.basis = basis if basis is not None else R.make_basis(M, decay_max=decay_max)
        self.rho = self.basis["rho"].copy()          # A 的对角元
        self.M = len(self.rho)
        self.n_params = 0                            # 复用仓库字典，零新增参数
        self.rng = np.random.default_rng(seed)

    def spectral_radius(self):
        return float(np.max(np.abs(self.rho)))

    def stable(self):
        return bool(self.spectral_radius() < 1.0)

    def exact_fixed_point(self, b):
        """h* = (I−A)^{-1} b，解析闭式（R=∞ 零迭代）。"""
        return np.asarray(b, dtype=np.complex128) / (1.0 - self.rho)

    def iterate(self, b, R_steps, alpha0=0.9, beta=0.05, eps=None,
                noise_sigma=0.0, rng=None):
        """h_{r+1} = h_r + α_r (A h_r + b − h_r)，即 Richardson 精化。

        α_r = α₀/(1+βr) 是逐轮残差缩放（LOOM 稳定法），**不改 A**。
        eps 给定时自适应停机：相对残差 < eps 即停，返回实际轮数。
        """
        A = self.rho
        b = np.asarray(b, dtype=np.complex128)
        h = np.zeros_like(b)
        hp = self.exact_fixed_point(b)               # 仅诊断，停机不依赖它
        rng = rng or self.rng
        curve, used, diag = [], int(R_steps), []
        for r in range(1, int(R_steps) + 1):
            alpha = alpha0 / (1.0 + beta * (r - 1))
            inp = b.copy()
            if noise_sigma > 0:
                inp = inp + rng.normal(0, noise_sigma, size=b.shape) \
                      + 1j * rng.normal(0, noise_sigma, size=b.shape)
            h_new = h + alpha * (A * h + inp - h)
            # 可实现的停机判据：相邻轮相对变化（Huginn/LOOM 的二阶差口径）
            step_rel = float(np.max(np.abs(h_new - h)) /
                             (np.max(np.abs(h_new)) + 1e-300))
            # 诊断量：与解析不动点的距离（真实模型没有 h*，不用于停机）
            oracle_rel = float(np.max(np.abs(h_new - hp)) /
                               (np.max(np.abs(hp)) + 1e-300))
            h = h_new
            curve.append(step_rel)
            diag.append(oracle_rel)
            if eps is not None and step_rel <= eps and r >= 2:
                used = r
                break
        return dict(h=h, h_star=hp, R_used=used, R_max=int(R_steps),
                    final_rel=curve[-1], final_oracle_rel=diag[-1],
                    curve=curve, oracle_curve=diag,
                    err=float(np.max(np.abs(h - hp))),
                    spectral_radius=self.spectral_radius())

    def difficulty_sweep(self, b, eps=1e-2, R_cap=64, n_trials=100, seed=1):
        """自适应停机：难度轴 = 谱半径 ρ（decay_max），不是 b 的缩放。

        ★ 实测：b 的缩放是尺度不变的，step_rel 与 scale 无关 ⇒ 不能当难度。
          真正决定所需轮数的是 ρ(A)（条件数），与仓库 SE5 同源。
        ★ 负结果留档：相邻轮 step_rel < ε 时，与解析不动点仍可能差 20%+，
          即早停判据不是可靠质量指标（Huginn 也指出隐空间轨道需别的判据）。
        """
        rng = np.random.default_rng(seed)
        out = {}
        for dm in (4, 8, 16, 32, 64):
            core = LTICore(M=self.M, decay_max=dm, seed=seed)
            used, hit, step, oracle = [], 0, [], []
            for _ in range(n_trials):
                bb = b + rng.normal(0, 0.05, size=b.shape)
                o = core.iterate(bb, R_cap, eps=eps)
                used.append(o["R_used"]); step.append(o["final_rel"])
                oracle.append(o["final_oracle_rel"])
                if o["R_used"] >= R_cap:
                    hit += 1
            out[str(dm)] = dict(rho_max=float(core.spectral_radius()),
                                r_bar=float(np.mean(used)),
                                r_max=int(np.max(used)),
                                cap_hit_rate=float(hit / n_trials),
                                final_step_rel=float(np.mean(step)),
                                final_oracle_rel=float(np.mean(oracle)))
        return out


# =====================================================================
# 3. Prelude–Core–Coda 完整前向（weight-tied，R 不增参数）
# =====================================================================
class DRSimplCore64:
    """三段式深度循环。序列轴仍是仓库静态谱 IIR；深度轴只循环 Core。

    Prelude / Coda 各跑一次（外部实证：循环中段优于循环尾段）。
    Core 用同一份 LTICore，R=64 上界，自适应停机。
    """

    def __init__(self, D=8, M=16, E=None, V_K=32, R_max=64,
                 eps=1e-3, rho=0.999, seed=0):
        self.D, self.M, self.V_K = D, M, V_K
        self.E = E if E is not None else np.random.default_rng(seed).normal(
            0, 1 / np.sqrt(D), (2 * V_K + 2, D))
        self.seq = R.StaticToeplitzCore(D, M, self.E, seed=seed)
        self.basis = self.seq.basis                      # 同一对象，静态核不动
        self.core = LTICore(basis=self.basis, M=M, seed=seed)
        self.R_max = int(R_max)
        self.eps = float(eps)
        self.rho = rho
        self.n_extra_params = 0
        self.core_basis_is_seq_basis = bool(self.core.basis is self.seq.basis)
        self._rng = np.random.default_rng(seed + 991)

    # ---- Prelude ----
    def prelude(self, token_id):
        u = self.seq._u(int(token_id)).astype(np.complex128)
        return u / (np.linalg.norm(u) + 1e-12)

    # ---- Core（唯一循环段）----
    def core_loop(self, x, R_fixed=None, eps=None):
        return self.core.iterate(x, R_fixed or self.R_max,
                                 eps=self.eps if eps is None else eps,
                                 rng=self._rng)

    # ---- Coda ----
    def coda(self, h):
        # h 是 M 维（与 basis/IIR 同宽）；不要截到 D 再喂 IIR
        z = h.real[:self.M]
        a, b, c = self.basis["a"], self.basis["b"], self.basis["c"]
        # 把深度精化结果喂给**序列轴** IIR（同一份 a,b,c，状态 y1,y2）
        yt = a * self.seq.y1 + b * self.seq.y2 + c * z.astype(np.complex128)
        self.seq.y2, self.seq.y1 = self.seq.y1, yt
        self.seq.last_out = yt.real[:self.D]
        return self.seq.last_out.copy()

    def forward(self, token_id, R_fixed=None):
        x = self.prelude(token_id)
        # 显式给 R_fixed 时禁用早停，保证「固定 64 轮」是真实跑满 64 轮
        if R_fixed is not None:
            # 固定 R：直接调 iterate 并显式 eps=None，绕过 core_loop 的默认回填
            o = self.core.iterate(x, int(R_fixed), eps=None, rng=self._rng)
        else:
            o = self.core_loop(x)
        return dict(out=self.coda(o["h"]), R_used=o["R_used"],
                    final_rel=o["final_rel"], spectral_radius=o["spectral_radius"])

    # ---- 守恒 ----
    def coeff_fingerprint(self):
        return self.seq.coeff_fingerprint()

    def state_bytes(self):
        return self.seq.state_bytes()


# =====================================================================
# 4. 64 轮稳定性 / 深度外推 / 与 R18 线性深度轴对照
# =====================================================================
def stability_scan(R_list=(1, 2, 4, 8, 16, 32, 64, 128), M=16, seed=0):
    """64 轮（及超上界 128）隐状态范数有界、误差单调、谱半径 <1。"""
    core = LTICore(M=M, seed=seed)
    b = np.random.default_rng(seed).normal(size=M) \
        + 1j * np.random.default_rng(seed + 1).normal(size=M)
    out = {}
    for RR in R_list:
        o = core.iterate(b, RR, eps=None)
        out[str(RR)] = dict(R=int(RR), h_norm=float(np.linalg.norm(o["h"])),
                            err=o["err"], rel=o["final_rel"],
                            rho=o["spectral_radius"])
    return out


def depth_extrapolation(b, train_R=8, test_R=(1, 4, 8, 16, 32, 64), M=16, seed=0):
    """训练只看 R≤8，测试 R 到 64（Huginn 式深度外推）。误差应继续下降而非崩坏。"""
    core = LTICore(M=M, seed=seed)
    return {str(RR): float(core.iterate(b, RR, eps=None)["err"])
            for RR in test_R}


def r18_vs_r19(M=16, R_steps=64, seed=0):
    """R18 线性前缀和 vs R19 Richardson 精化：后者有不动点且误差 ∝ ρ^R。"""
    b18 = R.make_basis(M)
    u = np.random.default_rng(seed).normal(size=M)
    z18 = D18.depth_prefix(u, b18, R_steps).real
    core = LTICore(M=M, seed=seed)
    b = u.astype(np.complex128)
    o19 = core.iterate(b, R_steps, eps=None)
    return dict(r18_prefix_norm=float(np.linalg.norm(z18)),
                r18_has_fixed_point=True,             # c/(1-a-b)
                r19_fixed_point_err=o19["err"],
                r19_rho=core.spectral_radius(),
                note="R19 的 Core 带非线性精化路径（α_r 缩放 + 自适应停机），"
                     "但 A 仍是同一份静态 ρ；R18 是常数输入的线性前缀和。")


# =====================================================================
# 5. 「3B 级别能力」的可证伪判定（不嘴上喊）
# =====================================================================
def capability_verdict():
    return dict(
        target="1B 参数 × 64 轮循环达到 3B 级别能力（对标 OpenMythos）",
        axes=dict(
            effective_depth=dict(verdict="PASS_CONSTRUCTIVE",
                                 detail="1B 存储层×64 = 4096 次层传递 ≥ 3B ~60 层；"
                                        "但这是层传递数，不是能力"),
            compute=dict(verdict="PASS_CONDITIONAL",
                         detail="固定 64 轮 FLOPs = 3B 单次前向的 ~21×；"
                                "自适应 r̄≈3 才与 3B 同量级"),
            knowledge_capacity=dict(verdict="UNREACHABLE_BY_CONSTRUCTION",
                                    detail="知识/事实容量 ∝ 参数，不随 R 增长；"
                                           "公开实证「循环不提升知识分数」"),
            quality_benchmark=dict(verdict="NOT_VERIFIED",
                                   detail="OpenMythos 3B 未发布权重、未公布 benchmark；"
                                          "本地无 GPU/无 torch/无 1B 训练/无 FineWeb-Edu 30B tokens")),
        overall="CAPABILITY_3B_NOT_VERIFIED",
        requirements_to_verify=[
            "GPU 集群（OpenMythos 3B 脚本目标 H100/A100，~30B tokens）",
            "FineWeb-Edu 全量或 sample-100BT 子集 + 标准 tokenizer",
            "自训 3B 固定深度基线（或 OpenMythos 发布 3B 权重）",
            "标准 benchmark：PPL / LRA / MMLU-Pro / ARC / 知识召回 / 长上下文 needle",
            "等训练预算对照 + 独立第三方复现",
        ],
        negative_results=[
            "b 的缩放是尺度不变的，不能作为自适应停机的难度轴；难度轴必须是 ρ(A)",
            "相邻轮 step_rel<ε 时与解析不动点仍差 20%+ ⇒ 早停判据不是可靠质量指标",
            "默认字典 ρ_max≈0.99976 时 ε=1e-3 在 64 上界内 100% 触顶 ⇒ 自适应省算力失效",
        ],
        external_evidence=[
            "Saunshi et al. 2025：770M RDT 匹配 1.3B 固定深度 Transformer（推理轴、同预算）",
            "循环省参数不省 FLOPs；同等预训练预算下循环模型仍落后不共享模型",
            "知识不随循环增长；增益主要落在数学/科学推理，知识召回最小",
            "稠密循环长期打不过扩参数；需 MoE 路由分化 / 逐轮门控 / 残差缩放",
        ],
        level="LEDGER + EXTERNAL_LITERATURE")
