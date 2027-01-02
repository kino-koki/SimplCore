# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""SimplCore configuration objects and GPU scale presets."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
import warnings
from dataclasses import dataclass, asdict, field
from typing import Optional


# ---------------------------------------------------------------------------
# 对外品牌标识
# ---------------------------------------------------------------------------
# 架构内核仍为 SGC（谱全局卷积 mixer，simplcore.core.sgc）；对外发布的模型产品
# 命名为「青小团」，英文代号 Tuan。预设规模名（tuan-150m …）即此品牌下的型号。
MODEL_NAME = "青小团"
MODEL_CODENAME = "Tuan"

#: 统一实现内容总线的轴清单（与 arch/sgc_omni.OMNI_AXES 静态对账，
#: 由 scripts/unified_axes_gate.py 守卫；config 不得连带 import torch）。
#: 新增能力一律作为轴名追加，不新增 sgc_*_enabled 式字段（NAMING_POLICY §6）。
OMNI_AXES = ("u", "hash_long", "hash", "spectral",
             "diffusion", "depth_bus", "fresh_bind",
             "purity_budget", "guarded_sleep", "gate_bridge")


@dataclass(frozen=True)
class SelfRewriteConfig:
    """Opt-in rule-version ledger wiring — DEFAULT OFF.

    Wiring only: not a sequence mixer, no per-token path change, no effect
    on C(sigma) or the analytic parameter budget.  Enabling requires explicit
    ``graded_keys``; see ``SimplCoreConfig.validate``.
    """
    enabled: bool = False
    primitive_space_size: int = 6
    graded_keys: tuple = ()


@dataclass
class GateConfig:
    """抗幻觉闸门的统一配置 —— 把分散在 ``SimplCoreConfig`` 上的多个开关与阈值收敛到一处。

    默认全关。四层闸门（L2/L3 证据与不确定门、L4 拒答头）本质是**可选的监督增强**：
    只有在你提供外部证据 / grounded 标签去训练它们时才有意义。未给监督时一律关闭，
    模型退化为纯 SGC —— 这正是消除「监督缺失即空转」双刃剑的做法。

    字段映射
    --------
    * ``use_abstain`` / ``evidence_gate`` / ``uncertainty_gate`` → ``SimplCoreConfig`` 同名开关；
    * ``tau_grounded`` / ``coverage_answer`` / ``coverage_hedge`` / ``tau_retrieval`` /
      ``w_grounded`` / ``w_coverage`` / ``w_retrieval`` / ``min_coverage`` / ``min_ngram``
      → 传给 ``abstain.GroundedPolicy``（L4 四态拒答的判定阈值，详见 ``abstain.py``）。
    """

    use_abstain: bool = False
    evidence_gate: bool = False
    uncertainty_gate: bool = False
    # —— L4 拒答策略阈值（对应 abstain.GroundedPolicy 字段）——
    tau_grounded: float = 0.50
    coverage_answer: float = 0.80
    coverage_hedge: float = 0.50
    tau_retrieval: float = 0.25
    w_grounded: float = 0.45
    w_coverage: float = 0.45
    w_retrieval: float = 0.10
    min_coverage: float = 0.62
    min_ngram: float = 0.35

    def policy(self):
        """构造对应的 ``abstain.GroundedPolicy``（仅当 ``use_abstain`` 时消费）。"""
        from ..arch.abstain import GroundedPolicy
        return GroundedPolicy(
            tau_grounded=self.tau_grounded, coverage_answer=self.coverage_answer,
            coverage_hedge=self.coverage_hedge, tau_retrieval=self.tau_retrieval,
            w_grounded=self.w_grounded, w_coverage=self.w_coverage,
            w_retrieval=self.w_retrieval, min_coverage=self.min_coverage,
            min_ngram=self.min_ngram)


@dataclass
class SimplCoreConfig:
    """Configuration of a SimplCore language model (non-attention backbone).

    Note there is **no positional-embedding table and no ``max_len``**: the causal
    spectral convolution is inherently position aware, so sequences longer than
    any value seen in training remain well defined — and, unlike a Transformer
    decoder, there is **no softmax self-attention and no KV cache** that grows
    with the sequence.

    **Streaming precision invariant (bf16 GPUs):** the recurrent O(1) state
    (IIR oscillator state for SGC / gated-SGC, and the complex SSM state for SRF)
    is always held in ``float32`` when the compute dtype is ``bfloat16`` /
    ``float16`` — see :func:`simplcore.core.sgc.recurrent_dtype`. This keeps the
    headline O(1) streaming numerically honest on low-precision hardware (a bf16
    IIR / SSM recurrence would otherwise accumulate rounding error token by token),
    while all I/O stays in the compute dtype. With ``float32`` compute the state is
    ``float32`` already, so behaviour is unchanged. The policy is uniform across all
    three mixer families (SGC, SRF, GatedSpectralConv2) and the fused hot path.

    Attributes:
        vocab_size: tokenizer vocabulary size.
        dim: model width D.
        num_layers: number of blocks.
        ffn_hidden: SwiGLU hidden width; ``None`` -> ``ffn_ratio * dim``.
        ffn_ratio: FFN expansion when ``ffn_hidden`` is None.
        mixer: mixer kind — one of the non-attention families:
            ``sgc`` (content-gated spectral global conv),
            ``sgc-nogate`` (no content gate),
            ``sgc-nolocal`` (no depthwise local FIR),
            ``snn-sgc`` (experimental signed-LIF readout over SGC),
            ``srf`` (Spectral Resonance Flow: selective-SSM spectral conv).
        num_bases: number of damped-oscillator bases M of the global kernel.
        decay_max: longest decay time constant (kernel initialisation scale).
        local_kernel: depthwise causal conv width.
        content_gate: input-dependent (selective) gating.
        out_gate: output gating.
        evidence_gate: L2 evidence gate (causal-prefix energy damps the long path).
            **Default OFF.** The gate is an opt-in anti-hallucination feature that only
            earns its keep when you train it with external grounded / evidence labels.
            An *untrained* gate would sit at a non-identity weight and silently attenuate
            the long-range path — the "supervision absent = idle" double-edged sword.
            Turn it on only when you actually have the supervision signal.
        uncertainty_gate: L3 uncertainty gate (long/local disagreement damps the long path).
            **Default OFF.** Same opt-in discipline as ``evidence_gate``.
        use_abstain: attach the L4 abstention head to the model. **Default OFF** — it
            needs external evidence labels to train; otherwise it stays a no-op head.
        use_memory: attach the CMT memory-injection projection (D×D).
        norm: ``rmsnorm`` or ``layernorm``.
        num_heads: head count for the multi-head spectral mixer variant
            (``GatedSpectralConv2``); ignored by SGC / SRF mixers.
        tie_embeddings: tie the output head to the token embedding.
        dropout: residual/embedding dropout.
        norm_eps: normalisation epsilon.
        fft_dtype: dtype for the FFT path (``"float32"`` recommended).
        grad_checkpoint: wrap blocks in activation checkpointing.
        init_std: std of the normal-distribution init for linear layers.
        gate_ab: enable GLA/Mamba2-style channel-independent gamma/beta content
            gates on the multi-head spectral mixer variant.
        use_mixer_stream: 启用融合 C++/CUDA 流式热路径（``simplcore.ops.mixer_stream``，
            ``SpectralGlobalConv`` mixer 专属）。默认 False；仅当 fp32 且扩展已构建
            时生效，否则自动回退纯 PyTorch。
        srf_heads: ``srf`` mixer Delta-head count (channels within a head share stride).
        srf_chunk: ``srf`` chunked-scan block length.
        codec_kind: codec type for the vocab-free mode ("char" | "byte" | "bpe").
        codec_kwargs: kwargs passed through to ``tokenization.make_codec``.
    """

    vocab_size: int = 32000
    dim: int = 768
    num_layers: int = 12
    ffn_hidden: Optional[int] = None
    ffn_ratio: float = 4.0
    mixer: str = "sgc"
    num_bases: int = 64
    decay_max: float = 8192.0
    local_kernel: int = 4
    content_gate: bool = True
    out_gate: bool = False
    evidence_gate: bool = False
    uncertainty_gate: bool = False
    use_abstain: bool = False
    use_memory: bool = False
    #: 物理世界模型（**实验功能，opt-in 默认关闭**）——物理一致性判据，
    #: 与 L2 证据门/L3 不确定门正交的第三抗幻觉信号源。
    #: **tuan-2b 等全部预设完全不使用**（预设不置 True）；训练主路径零引用
    #: （test_physics_world.py 守护）。只有显式置 True 才接线，未开时
    #: 零行为差异、零依赖。见 ``model/physics_world.py`` 的诚实边界。
    use_physics_world_model: bool = False
    norm: str = "rmsnorm"
    num_heads: int = 12
    tie_embeddings: bool = True
    dropout: float = 0.0
    norm_eps: float = 1e-6
    fft_dtype: str = "float32"
    grad_checkpoint: bool = False
    init_std: float = 0.02
    #: 深度缩放（ReZero/LayerScale 式，**opt-in 默认关闭**）。设为 float 时，
    #: 每个 block 的 mixer / ffn 残差分支各获得一个可学习标量，前向为
    #: ``x = x + scale * (branch(x) - x)``：scale 小值初始化时深层从近恒等起步、
    #: 训练中逐步学会"改写浅层已定型的表示"，专治"深度堆叠学不动 / 新轴零增益"。
    #: None（默认）= 不创建参数、走原路径，**逐位等价**。不引入任何注意力算子；
    #: 与 capacity.py（容量利用）正交——那条治"门控坍塌"，这条治"深度不用"。
    #: 典型取值：1e-4（LayerScale，CaiT）或 0.0（ReZero，严格从恒等起步）。
    depth_scale_init: Optional[float] = None
    gate_ab: bool = False
    use_mixer_stream: bool = False
    # -- fastpath 训练加速能力层（opt-in，默认关闭；关闭时逐位等价）----------
    #: 融合内容门投影：把 ``in_proj`` 与 ``gate_proj`` 合成一次 GEMM
    #: （``simplcore.core.arch.fastpath.FusedInGateProjection``）。数学等价、
    #: 权重视图共享 ⇒ 参数账 / state_dict / 纯度三层不变；只是 kernel launch
    #: 从 2 次降到 1 次。无 torch / 无 content_gate 时自动降级为原路径。
    #: **CPU 单层实测 1.05–1.34×、GPU 收益未实测**，见 docs/FASTPATH_BENCH.md。
    fast_proj: bool = False
    #: 用 ``torch.compile`` 包装 mixer forward，融合 sigmoid/mul/add/residual
    #: 这条逐元素链。无 torch.compile / 编译失败时静默降级为原函数。
    #: **CPU 上 inductor 明确不融合复数算子，收益不稳定**；1–2× 是 GPU 可达
    #: 目标而非已得结论，见 docs/FASTPATH_BENCH.md §2。
    compile_forward: bool = False
    # -- SRFN（谱振流网络）-----------------------------------------------------
    #: 【已退役】``srf`` mixer 的 Delta 头数。字段仅为兼容旧脚本默认值透传，
    #: mixer="srf" 已移出注册表；下列 srf_* / sgc_* 退役旋钮同理。
    #: ``srf`` mixer 的 Delta 头数：同一个头内的通道共享步长。
    #: 取 ``dim // 40`` 附近比较自然（head_dim≈40 时 8 个头）。
    srf_heads: int = 8
    #: ``srf`` chunked scan 的块长。32 是 CPU/GPU 折中：块越大 (C,C) 矩阵乘
    #: 越贵，但跨块串行次数越少。对话场景 T<=512，32 已经够。
    srf_chunk: int = 32
    # SimplCore 无词表模式（vocab-free）：编解码器类型（"char" | "byte" | "bpe"），
    # 及其参数字典（透传给 tokenization.make_codec）。
    # 模型 vocab_size 仍须与 codec.size() 一致（validate 不做自动校验，
    # 由调用方保证；init_simplcore_from_hf 的 cfg_override 路径推荐用
    # ``SimplCoreConfig.from_codec(codec)`` 工厂方法自动填充）。
    codec_kind: str = "char"
    codec_kwargs: Optional[dict] = None
    # -- 训练期上下文 / 序列长度课程（非模型超参，模型前向完全忽略）----------------
    #: 训练编排元信息：超长上下文课程、max_seq_len 等。仅 ``train.py`` 读取，
    #: 不影响模型结构或推理（SGC 本身无 max_len、O(1) 状态，4M 在架构上可行）。
    #: 形如 ``{"max_seq_len": 4000000, "curriculum": [{"seq_len":4096,"until_frac":0.1},
    #:        {"seq_len":16384,"until_frac":0.25}, ..., {"seq_len":4000000}]}``。
    #: 缺省 None = 固定 ``--seq-len``，行为与旧版逐位一致（零回归）。
    context: Optional[dict] = None

    # -- SGC v1.2 增强（全部默认关；开启不影响 FFT/IIR 对偶与纯洁性）----------
    #: 三路（长程/局部/瞬时）softmax 自适应混合：w_t = softmax(W h_t + b)，
    #: 逐位置因果，并行/流式逐位一致。关闭时保持固定相加。
    # 以下四个是已退役归一化路由轴的 legacy 旋钮（见 arch/sgc.py 的拒绝分支）；
    # 另有 srf_heads / srf_chunk / sgc_bind_* 等退役 mixer 专字段，均为兼容透传，
    # 不参与任何当前主干构造；新配置请勿使用。
    # 保留字段名只为兼容旧脚本默认值透传，validate() 显式拒绝开启。
    sgc_path_gate: bool = False
    #: 瞬时项非线性 feed·SiLU(u)（关闭时 feed·u）。
    sgc_inst_nonlin: bool = False
    #: 振荡基网格初始化："logfreq"（默认，theta 对数分布，周期与衰减窗口
    #: 尺度配对，且无 legacy 网格的公共零点）| "legacy"（theta 均匀分布，
    #: 存在公共零点（首个 tau=2M-1、周期 2M，即 tau=2Mk-1 全体），显式选择需过 _assert_no_common_zero
    #: 守护）。仅影响初始值。
    sgc_init_mode: str = "logfreq"
    #: 既有实验 分层多尺度衰减（**实验，opt-in 默认 1.0 逐位不变**）：层 i 的
    #: decay_max = decay_max · decay_scale^i（几何递增——深层看更长的记忆）。
    #: 仅重置 SGC 家族的振荡网格；其它 mixer / scale=1.0 零行为差异。
    decay_scale: float = 1.0
    #: 衰减极点参数化："sigmoid"（默认，兼容旧 checkpoint，最长记忆 ~1e6）|
    #: "logspace"（``rho = exp(-softplus(raw))``，可表达 4M 所需 0.99999975，
    #: 仅 SGC 家族 mixer 支持；state_dict 自动迁移）。
    sgc_rho_param: str = "sigmoid"
    #: 核归一化："none"（默认，逐位兼容旧 checkpoint）| "analytic_l2"
    #: （每振荡基按无限长 L2 能量归一 readout 系数，消除注入幅度随序列
    #: 长度的漂移；闭式、与 L 无关，FFT/IIR 对偶保持）。零新增参数。
    sgc_kernel_norm: str = "none"
    #: **多尺度分层记忆（opt-in，默认关，关闭时与旧路径逐位等价）**：
    #: 把 M 个极点按时间尺度几何分段（段 0 短记忆、段 G-1 长记忆），
    #: θ 用全局线性正交栅格（避开 logfreq 的 1/|sinθ| 病态），每段有独立的
    #: 逐 token 读出门 α_g(h_t)。写入门仍是内容门 → 读写分离。
    #: 流式状态字节与单尺度**完全相同**（分组只切 M 维）；FFT/IIR 对偶保持
    #: （α 是当前 token 的因果函数，只缩放已算好的逐段卷积）。
    sgc_multi_scale: bool = False
    #: 尺度段数 G（≥2）；num_bases 不必整除 G（余数给前段）。
    sgc_scale_groups: int = 2
    #: ``snn-sgc`` 的 LIF 膜电位泄漏、阈值与 surrogate 梯度斜率。
    #: 只在实验性脉冲 mixer 中消费，其他 mixer 的行为不受影响。
    snn_decay: float = 0.9
    snn_threshold: float = 0.1
    snn_surrogate_slope: float = 5.0
    #: **NCM（Next Concept Modeling）实验路径**：在 SGC / SNN 主干上增加因果
    #: 概念状态递归，并通过标准 next-token loss 端到端训练；当前实现没有独立
    #: 的概念标签/辅助损失，因此不应解释为显式概念分类器。默认关闭。
    use_ncm: bool = False
    #: 概念状态宽度；仅 use_ncm=True 时消费。
    ncm_dim: int = 64
    #: 新概念写入递归状态的固定比例，范围 [0, 1]；0 表示冻结状态。
    ncm_alpha: float = 0.15
    #: 概念回写到 token 隐状态的残差系数，范围 [0, 1]。
    ncm_beta: float = 0.7
    #: 自监督未来隐状态预测辅助损失权重。
    ncm_future_weight: float = 1.0
    #: 可选外部概念标签分类数；0 表示不创建该预测头。
    ncm_label_classes: int = 0
    #: 可选外部概念标签辅助损失权重。
    ncm_label_weight: float = 1.0
    #: 可选 token-group 分类数；0 表示不创建该预测头。
    ncm_group_classes: int = 0
    #: 可选 token-group 辅助损失权重。
    ncm_group_weight: float = 1.0
    # -- SGC-R 谱专家路由（已归档）------------------------------------------
    #: 把 M 个振荡基按频率连续分成 G 组"谱专家"，逐 token 路由器 top-k 选择
    #: 注入组（MoE 路由，无 token↔token 成对打分，非注意力）。O(1) 流式
    #: 状态与 sgc 逐字节相同。要求 num_bases % G == 0。
    sgc_route_groups: int = 4
    #: 每 token 激活的专家数 k（1 ≤ k ≤ sgc_route_groups）。
    sgc_route_topk: int = 2
    #: switch 负载均衡辅助损失权重（0 = 关闭；训练侧显式取用，
    #: model/train 主路径不自动加）。
    sgc_route_aux: float = 1.0
    # -- SGC-Bind 定容绑定记忆辅助通路（已归档）-----------------------------
    #: 槽数 S（定容 O(S·D)，与序列长度无关）。应 ≥ 任务的关键绑定数；
    #: 序列长于 S 时最老绑定被 FIFO 覆盖。
    sgc_bind_slots: int = 128
    #: 注入强度 ``mem_gate`` 的初始 logit（默认 0 → σ=0.5 起步）。
    sgc_bind_gate_init: float = 0.0
    #: 槽写入模式：``"bound"``（默认，硬 FIFO one-hot，探针实证可学）|
    #: ``"soft"``（逐槽 σ 门控——**失败对照**，探针实证槽内容趋同、梯度相消）。
    sgc_bind_mode: str = "bound"
    # -- SGC 统一旋钮（mixer="sgc" 的三理念原生实现，前缀统一 sgc_u_）--------
    #: 指数-梯形离散化对应的数据依赖宽度 2 输入卷积（λ 初值 0.5，可学）。
    sgc_u_trapezoid: bool = False
    #: 数据依赖累计相位作用在逐位置投影侧（NoPE，不写状态转移）。
    sgc_u_phase: bool = False
    #: MIMO / rank-R 读出秩；状态尺寸不变，每 token 计算 ×R。
    sgc_u_mimo_rank: int = 1
    #: 注入通路掩码尺度修复（默认 False ⇒ 历史 0.02，逐位等价）；
    #: True ⇒ 1/sqrt(R)，消除「零初始化乘子 × 极小掩码」的增益瓶颈。
    sgc_u_gain_unit: bool = False
    #: 注入乘子初值（默认 0.0 ⇒ 历史逐位等价）；>0 消除零初始化 + Adam
    #: 尺度不变导致的「长训练打不开」瓶颈。
    sgc_u_inject_init: float = 0.0
    # -- 谱态扩容 + 谱同源定容表（唯一主名 mixer="sgc" 的原地增强）---------
    #: 主开关。True ⇒ `_build_sgc` 原地构造 `ExpandedSGC`（主干核不动，
    #: 加性接入 LTI 谱态扩容 + product-key 定容表 + 门控路由），
    #: 与 `sgc_h_long_enabled` 互斥（明确报错，不静默忽略）。
    sgc_u_expansion_enabled: bool = False
    #: 每个 SGC 阻尼振荡基的多分辨率分片数 R，扩容后基字典 K = num_bases*R。
    sgc_u_expansion_rank: int = 4
    #: 分片衰减指数间距；0 = 全部分片重合（退化对照）。
    sgc_u_expansion_decay_spread: float = 1.0
    #: 扩容基的核归一（与主干同口径，消除注入幅度随 L 漂移）。
    sgc_u_expansion_kernel_norm: str = "analytic_l2"
    #: product-key 子码基数 R_sub（2 的幂），定容槽数 S = R_sub^2，与 L 无关。
    sgc_u_expansion_sub_slots: int = 16
    #: 冗余探针数（固定小常数，不做跨槽打分）。
    sgc_u_expansion_probes: int = 2
    #: 位码宽度（偶数；前半为谱态符号位，后半为内容码符号位）。
    sgc_u_expansion_bits: int = 12
    #: 定容表侧注入乘子初值（可学，仅作用于 mem 读出）：小值起步让新旁路不
    #: 扰动主干早期训练，由梯度自己打开；1.0 会在 step1 把哈希读出以残差同
    #: 量级压进主干。真实文本 tiny 对照登记见 docs/SGC_EXPANSION.md §8。
    sgc_u_expansion_content_scale: float = 0.05
    #: 谱态扩容侧独立注入乘子初值（可学，仅作用于 bank 读出）。与 mem 侧
    #: 解耦：两轴共用被压小的乘子会互相拖死梯度（§8 已证伪共用口径）。
    sgc_u_expansion_bank_scale: float = 0.3
    #: 原生极点字典扩维（SGC 数学本质）：把极点集合与 coef 从 M 原地换成
    #: K=M*R，主干算子一行不改 ⇒ 一次 FFT、零额外模块、零 scatter/gather。
    #: 与旁路式 sgc_u_expansion_enabled 互斥（两条扩容路线不同口径）。
    sgc_u_pole_expand_enabled: bool = False
    #: 每个原极点派生的多分辨率分片数 R，K = num_bases * R。
    sgc_u_pole_expand_rank: int = 4
    #: alpha_r 分片间距 s（0 ⇒ 所有分片退化为原极点，仅作诊断）。
    sgc_u_pole_expand_decay_spread: float = 1.0
    #: 新增 (K−M) 个极点的读出系数初值增益：补偿 out_proj 的 0.02 初始化压缩。
    #: 只改初值，不改算子/模块数/参数量；1.0 = 与主干同口径。
    #: 10.0 为采纳默认（§11 三 seed 探路：10 显著优于 1/50/100，后两者判负）。
    sgc_u_pole_expand_readout_gain: float = 10.0
    #: 极点网格构造规则：'r_shard'（默认，rho0^alpha 的 R 分片，逐位不变）/
    #: 'log_rho'（按 log 衰减率均匀铺开的多尺度极点，quad 契约不变）。
    #: 只改构造期极点初值，零新参数/算子/状态；与 §23 的对数网格校准配套。
    sgc_u_pole_expand_grid: str = "r_shard"
    #: log_rho 网格的**数学形状轴**（§25）：θ 低频偏置指数（1=均匀，默认）、
    #: log 衰减率 λ=-logρ 的上下界。只改构造期极点初值，零前向成本，
    #: 默认值逐位复现 §23 的 log_rho 网格。
    sgc_u_pole_expand_grid_theta_power: float = 1.0
    sgc_u_pole_expand_grid_logrho_lo: float = 0.02
    sgc_u_pole_expand_grid_logrho_hi: float = 5.0
    #: 召回轴共存：原生极点扩维 + 谱同源 product-key 定容表，同一主名 sgc。
    #: 两条轴数学上不冲突（连续 LTI 谱态 / 离散确定性状态转移）；
    #: 与自带表的 sgc_u_expansion_enabled / sgc_h_long_enabled 互斥。
    sgc_u_pole_recall_enabled: bool = False
    #: product-key 子码基数，表槽 S = R²。
    sgc_u_pole_recall_sub_slots: int = 4
    #: 冗余探针数 [1,4]；位码宽（偶数）。
    sgc_u_pole_recall_probes: int = 2
    sgc_u_pole_recall_bits: int = 8
    #: 表读出注入乘子初值（可学）；探路后定采纳默认。
    sgc_u_pole_recall_read_scale: float = 0.05
    #: 兜底投影用逐通道对角（D 参数）替代 D² Linear，纯度不变、便宜一阶。
    sgc_u_pole_recall_cheap_fallback: bool = True
    #: 写入门（STE 门 + 高频碰撞槽选择性淘汰）。MQAR 探路判负并采纳关闭：
    #: 关闭后退化为 insert-if-absent + 稀有精确绑定永不淘汰，与仓库
    #: 「last-occurrence 覆写」预注册证伪结论同族。关闭还省 2c+1 参数/层。
    sgc_u_pole_recall_write_gate: bool = False
    #: product-key 第一个子码的来源：'spectral' = 谱态位码（§12 采纳），
    #: 'content' = 内容码的冻结 LSH 位码（桶号不再受上下文谱态扰动）。
    #: 谱同源体现在 tag 校验门与极点字典，桶号仍是确定性整数索引。
    sgc_u_pole_recall_code_source: str = "content"
    #: 门控注入：只在校验门命中时写回内容读出，未命中不注入兜底项。
    #: 确定性时不变规则、无新参数 ⇒ 纯度与三形式对偶不变；探路后定采纳默认。
    sgc_u_pole_recall_gated_only: bool = False
    #: 稀疏读出投影：把 gated_only 的软门硬化为 (chk>0.5) 命中，并只对命中
    #: 位置做 out_proj。表计算成本随命中率而非 L 伸缩；关闭时逐位回 §14。
    #: 与 gated_only 绑定（仅该语义下定义硬门），不引入新参数/新算子。
    sgc_u_pole_recall_sparse_readout: bool = False
    #: 复相位读出：每个极点自带读出相位 phi，基函数从
    #: rho^t sin((t+1)theta) 升级为 rho^t sin((t+1)theta+phi)，即把实系数
    #: 升级为复系数（共享幅度、逐极点相位的低秩版）。极点集合与状态递推
    #: 完全不变 ⇒ 严格 LTI、零额外状态、零额外 FFT、流式仍 O(1)。
    sgc_u_spectral_phase_enabled: bool = False
    #: 相位初值模式：'golden' 构造期黄金比相位（零可学参数）/ 'quarter'
    #: 固定 pi/2 / 'zero' 固定 0（逐位不变）/ 'learned' 可学（+K 参数/层）。
    sgc_u_spectral_phase_init: str = "golden"
    sgc_u_expansion_base_scale: float = 1.0
    #: 端到端可训钩子：符号位对称直通、内容依赖写入门、可学 tag / 压缩码。
    #: 写入门只依赖 (前驱码, 当前码)，不读表状态 ⇒ 三形式一致、不构成 LTV。
    sgc_u_expansion_ste_hash: bool = True
    sgc_u_expansion_write_gate: bool = True
    sgc_u_expansion_learn_tag: bool = True
    sgc_u_expansion_learn_code: bool = True
    # -- SGC-H 哈希寻址定容表（mixer="sgc-h"）--------------------------------
    #: 槽数 S（必须是 2 的幂）；常驻状态 (S+1)(code_dim+tag_dim)·4 B，与 L 无关。
    #: 统一档 × 哈希定容表合并模块（默认 False ⇒ 历史 sgc-h 逐位等价）。
    #: True 时 sgc-h 同时带三条 SGC 原生理念（trapezoid / phase / rank-4），
    #: 状态仍是单个 dict 容器、与 L 无关；不新增 mixer 名。
    sgc_h_unified: bool = False
    #: 合并模块里三理念注入乘子的初值（0 ⇒ 通路不激活，仅名义合并）。
    sgc_h_unified_inject: float = 0.5
    #: surprise 写入门（opt-in，默认 False）：只让"新息"写表，减少 filler 覆写。
    sgc_h_write_gate: bool = False
    sgc_h_slots: int = 128
    #: 压缩码维度；推荐远小于 dim。
    sgc_h_code_dim: int = 16
    #: 校验 tag 维度。
    sgc_h_tag_dim: int = 16
    #: 多探针数（固定小常数，不做跨槽打分）。
    sgc_h_probes: int = 2
    #: 符号码直通估计；False = 硬哈希（码不可微），两者数值等价。
    sgc_h_ste_hash: bool = False
    #: insert-if-absent：取最早一次写入，避免 filler 覆写真绑定。
    sgc_h_first_write: bool = True
    #: 冻结 LSH 投影的随机种子。
    sgc_h_seed: int = 0
    # -- 容量利用（训练侧约束，零架构改动）--------------------------------
    #: 逐 token 选择性项系数（0 = 关）。逼门远离 0.5，防止 M 个基等权混合。
    capacity_specialization: float = 0.0
    #: 跨 token 利用率项系数（0 = 关）。防死基/常开基，逼不同 token 偏好不同基。
    capacity_balance: float = 0.0
    #: 每个基的目标平均使用率。
    capacity_balance_target: float = 0.5
    # -- 长上下文本干旋钮（融入唯一主名 mixer="sgc"）----------------------
    #: 把哈希定容表长上下文机制并入 `mixer="sgc"` 的唯一开关。
    #: 默认 False ⇒ `_build_sgc` 逐位不变（SpectralGlobalConv 或 sgc_u_* 统一档）；
    #: True ⇒ 原地走同一份 `LongContextHashSGC` 实现，得到当前主架构。
    #: `mixer="sgc-h-long"` 作为兼容别名直接指向该实现，不新增后缀名。
    sgc_h_long_enabled: bool = False
    #: 冗余探针数（同一绑定写多个槽，冲突时任一存活即可读出）。
    sgc_h_long_probes: int = 4
    #: 逐槽校验门增益（带 0.5/sqrt(tag_dim) 基线，压住碰撞槽半幅放行）。
    sgc_h_long_check_gain: float = 12.0
    #: 槽按 SGC 阻尼因子分的尺度段数。
    sgc_h_long_scale_groups: int = 4
    #: 命中信号对卷积注入门的调制强度。
    sgc_h_long_hit_modulation: float = 1.0
    #: 哈希读出直接叠加到输出的系数；0 = 只走注入门调制（语料建模档），
    #: >0 = 联想召回档（见 docs/SGC_H_LONGCONTEXT_REPORT.md 双协议结论）。
    sgc_h_long_hash_alpha: float = 0.0
    #: 高频碰撞槽选择性淘汰阈值（当前主干机制）：freq ≥ θ 且判定为不同 key
    #: 碰撞才替换；稀有精确绑定 freq=1 永不淘汰，表永远可写。
    sgc_h_long_collision_theta: float = 2.0
    #: 谱态融合系数（任务相关旋钮）：联想召回台取 0、真实语料建模台取 0.1，
    #: 两张对照各自成立、不得互相冲抵或挑一张报。默认 0 = 纯哈希主干。
    sgc_h_long_sgc_blend: float = 0.0
    #: SGC 原生短程深度因果卷积（local_kernel 的优雅化改编）：固定小窗口、
    #: 确定性加权读出，状态 K·D 与 L 无关。任务相关旋钮：真实语料建模台
    #: 取 4 / gain 4，联想召回台取 0（启用会显著损害召回，已登记证伪）。
    sgc_h_long_local_read_k: int = 0
    sgc_h_long_local_read_decay: float = 0.5
    sgc_h_long_local_read_gain: float = 0.0
    #: 固定实极点基组读出增益（SGC 阻尼振荡基 θ=0 退化 + 瞬时项，LTI）。
    #: ρ=(0,0.5,0.9,0.99) 为常数，状态 4·D 与 L 无关；0 = 关闭且逐位不变。
    #: 任务相关旋钮：真实语料建模台取 24，联想召回台取 0（启用显著损害召回，
    #: 判负对照见 docs/SGC_H_LONGCONTEXT_SEARCH.md）。
    sgc_h_long_pole_bank_gain: float = 0.0
    # -- 全能型 SGC（mixer="sgc" 的单份整合实现）-----------------------------
    #: 开启后 ``registry._build_sgc`` 走 ``_build_sgc_omni``：原先互斥的
    #: sgc_u_* / sgc_h_* / sgc_h_long_* / sgc_u_pole_* / sgc_u_expansion_*
    #: 各族旋钮由同一份 :class:`OmniSGC` 统一消费，不再挑分支。
    #: 默认 False ⇒ 构造路径与既有全部证据链逐位不变。
    sgc_omni_enabled: bool = False
    #: 零代价折叠档（默认）：全部能力构造期折进同一份算子与同一份状态，
    #: 状态字节 = 历史最佳单臂；false 时走全轴真实共存档（代价如实登记）。
    sgc_omni_fold: bool = True
    #: 折叠档的构造期派生系数（形状不变、参数账不变、零运行时开销）。
    sgc_omni_fold_spec: float = 0.0
    sgc_omni_fold_probe: float = 0.02
    sgc_omni_fold_u: float = 0.1
    #: 内容总线上启用的轴，逗号分隔；空串 = 全部轴（见 arch/sgc_omni.OMNI_AXES）。
    sgc_omni_axes: str = ""
    #: 逐轴可学增益初值，形如 ``"u=0.5,hash_long=1.0"``；未列出的轴取 1.0。
    sgc_omni_axis_gain: str = ""
    #: 总线统一注入乘子 / 内容残差读出尺度的初值（零点梯度非零、可学）。
    sgc_omni_inject: float = 1.0
    sgc_omni_residual_scale: float = 1.0
    # -- 扩散-SGC：掩码扩散过程（预注册设计，缺省逐位不变）------------------
    #: 主开关。True ⇒ `_build_sgc` 走 `DiffusionSGC`：D0 吸收态掩码前向、
    #: D1 双边谱核、D2 λ 只走增益、D3 谱态跨步复用、D4 哈希定容表旁路。
    #: 基于 feat/omni-sgc-strongest 整合分支原地迭代，仍登记在主名 sgc 下，
    #: 不新增 mixer 名；与全能档明确互斥（不静默忽略）。
    sgc_diffusion_enabled: bool = False
    #: 去噪步数 T（推理 O(T·L)，状态与 T 线性、与 L 无关）。
    sgc_diffusion_steps: int = 8
    #: 双边核开关；关闭时退回单边谱核（该档未纳入正式台，仅登记）。
    sgc_diffusion_bidir: bool = True
    #: 谱态跨去噪步保留系数（新假设，未验证；0.9 为设计缺省值）。
    sgc_diffusion_carry: float = 0.9
    #: 低置信度重掩码，独立 opt-in 轴，不进主干；insert/delete 明确退役。
    sgc_diffusion_remask: bool = False
    # 说明：本段及以下 sgc_route_/sgc_bind_/sgc_delta_ 字段为归档 mixer 的
    # legacy 旋钮。实现文件保留在 arch/ 以兼容 __init__ 与历史测试，但已从
    # 注册表与 mixer 白名单移除，不构成可用 mixer。
    # -- SGC-D delta 规则内容寻址（已归档）--------------------------------
    #: delta 记忆的头数 H（``dim % H == 0``）；每头独立一个 ``d×d`` 矩阵状态，
    #: ``d = dim/H``。状态字节 = ``H·d²`` = ``dim²/H``（与序列长度无关）。
    sgc_delta_heads: int = 8
    #: 分块并行（训练路径）的块长 C：块内一次 ``C×C`` 单位下三角求解，
    #: 块间只传递 ``d×d`` 状态。C 越大 matmul 越省、三角求解越贵（O(C³)）。
    sgc_delta_chunk: int = 64
    #: 记忆注入门 ``mem_gate`` 的初始 logit（默认 0 → σ=0.5，记忆立即可用）。
    # sgc-d：delta 记忆的 key 通道移位（0=不移位；1=key 取上一 token）。
    # MQAR 的 [k_i, v_i] 相邻配对需要它，等价于宽度 2 的因果短卷积。
    sgc_delta_shift: int = 0
    # sgc-d：记忆注入门的 logit 初值（0 → sigmoid=0.5，立即可用）。
    sgc_delta_gate_init: float = 0.0
    # sgc-d：三路混合（长程/局部/瞬时）的初始幅度。0.1 = 先学绑定、后学长程。
    sgc_base_scale_init: float = 0.1
    # sgc-d：内容通路**自带的残差读出尺度**。``out_proj`` 以 0.02 初始化，
    # 三路混合的输出因此比残差小 ~50×；内容读出若共用同一个 ``out_proj``
    # 会被压到 1/50，训练只停在 ln G。1.0 = 与残差同量级。
    sgc_content_scale_init: float = 1.0
    # sgc-d：本层只留内容通路（三路基线乘 0）。用于"绑定层 / SGC 层"交错，
    # 也用于隔离实验：证明 MQAR 上的 ln G 捷径确实来自三路混合的 bag-of-tokens。
    sgc_delta_only: bool = False
    #: Opt-in bounded self-rewrite ledger; default-OFF so C(sigma) and the
    #: parameter budget are unchanged.  NOT a mixer, never enters the registry.
    self_rewrite: SelfRewriteConfig = field(default_factory=SelfRewriteConfig)

    @classmethod
    def from_gate_policy(cls, gate: "GateConfig", **kw) -> "SimplCoreConfig":
        """用统一的 :class:`GateConfig` 一次性注入所有抗幻觉开关，再叠加其余模型参数。

        例::

            cfg = SimplCoreConfig.from_gate_policy(
                GateConfig(evidence_gate=True, uncertainty_gate=True,
                           use_abstain=True, tau_grounded=0.6),
                dim=768, num_layers=12)

        显式传入的同名 ``kw`` 优先于 ``gate``（``setdefault`` 语义）。
        """
        kw.setdefault("use_abstain", gate.use_abstain)
        kw.setdefault("evidence_gate", gate.evidence_gate)
        kw.setdefault("uncertainty_gate", gate.uncertainty_gate)
        return cls(**kw)

    # -- derived -------------------------------------------------------------
    @property
    def hidden(self) -> int:
        if self.ffn_hidden is not None:
            return int(self.ffn_hidden)
        # SwiGLU keeps ~ the same parameter count as a 4x GELU MLP at ratio 4.
        return int(self.ffn_ratio * self.dim)

    def resolve_fft_dtype(self):
        import torch
        return {"float32": torch.float32, "float64": torch.float64,
                "bfloat16": torch.bfloat16, "float16": torch.float16,
                "none": None, "auto": None}.get(self.fft_dtype, torch.float32)

    # -- io ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "SimplCoreConfig":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown SimplCoreConfig fields: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_codec(cls, codec, **kw) -> "SimplCoreConfig":
        """由编解码器构造 config：自动填充 ``vocab_size = codec.size()`` 及
        ``codec_kind`` / ``codec_kwargs``（供检查点序列化还原 codec）。

        额外 kw 透传给 ``SimplCoreConfig``（如 ``dim`` / ``num_layers`` / ``mixer``）。
        这是"舍去传统 Transformer 词表"的推荐入口：

            from simplcore.core import CharTokenizer, SimplCoreConfig
            cfg = SimplCoreConfig.from_codec(CharTokenizer(), dim=384, num_layers=6)
            m = SimplCoreModel(cfg)   # vocab_size 自动 = codec.size()
        """
        from .tokenization import Tokenizer
        assert isinstance(codec, Tokenizer)
        kind = type(codec).__name__
        kw.setdefault("vocab_size", codec.size())
        kw.setdefault("codec_kind",
                      "char" if kind == "CharTokenizer"
                      else "byte" if kind == "ByteTokenizer"
                      else "bpe")
        kw.setdefault("codec_kwargs", {})
        return cls(**kw)

    def rebuild_codec(self):
        """从 ``codec_kind`` / ``codec_kwargs`` 还原编解码器（检查点加载路径）。

        BPE 需要额外 vocab/merges 数据，由调用方通过 ``codec_kwargs`` 传入；
        数据缺失时返回 None（模型仍可按纯数字 ID 流运行，仅无法自动编解码文本）。
        """
        from .tokenization import make_codec
        if self.codec_kwargs is None:
            self.codec_kwargs = {}
        try:
            return make_codec(self.codec_kind, **self.codec_kwargs)
        except (ValueError, KeyError):
            return None

    @classmethod
    def from_json(cls, path: str) -> "SimplCoreConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def validate(self) -> "SimplCoreConfig":
        # mixer 白名单来自注册表（simplcore/core/registry.py）的单一事实源，
        # 不再手写元组——新增 mixer 只需在注册表登记，validate 自动放行。
        from ..arch.registry import get_mixer_spec
        if self.dim % 2:
            raise ValueError("dim must be even for the FFT path")
        get_mixer_spec(self.mixer)          # 未登记 mixer 在这里抛 ValueError
        # 全能档把下面各族互斥旋钮统一收进一份实现，故互斥检查仅在关闭时生效。
        _omni = bool(getattr(self, "sgc_omni_enabled", False))
        if self.sgc_diffusion_enabled:
            if self.mixer != "sgc":
                raise ValueError("sgc_diffusion_* knobs belong to mixer='sgc' only")
            if _omni:
                # 无冲突合并：扩散不再另开构造分支，而是由内容总线的
                # `diffusion` 轴统一消费（见 arch/sgc_omni.py 与
                # docs/UNIFIED_AXES.md 冲突矩阵）。缺省轴增益零初始化，
                # 冻结态逐位等于历史最佳主轴；不改写既有判负档。
                if "diffusion" not in (self.sgc_omni_axes or "").split(",") \
                        and (self.sgc_omni_axes or "").strip():
                    raise ValueError(
                        "sgc_diffusion_enabled requires the 'diffusion' axis "
                        "when the unified implementation is enabled")
            if self.sgc_diffusion_steps < 1:
                raise ValueError("sgc_diffusion_steps must be >= 1")
            if not 0.0 <= self.sgc_diffusion_carry <= 1.0:
                raise ValueError("sgc_diffusion_carry must be in [0, 1]")
        _sr = getattr(self, "self_rewrite", None)
        if getattr(_sr, "enabled", False) and not getattr(_sr, "graded_keys", ()):
            raise ValueError("self_rewrite.graded_keys must be non-empty when enabled")
        if self.use_ncm:
            if self.ncm_dim <= 0 or self.ncm_dim > self.dim:
                raise ValueError(f"ncm_dim must be in (0, dim], got {self.ncm_dim}")
            if not math.isfinite(self.ncm_alpha) or not 0.0 <= self.ncm_alpha <= 1.0:
                raise ValueError(f"ncm_alpha must be in [0, 1], got {self.ncm_alpha}")
            if not math.isfinite(self.ncm_beta) or not 0.0 <= self.ncm_beta <= 1.0:
                raise ValueError(f"ncm_beta must be in [0, 1], got {self.ncm_beta}")
            if self.ncm_label_classes < 0 or self.ncm_group_classes < 0:
                raise ValueError("NCM class counts must be non-negative")
            for name in ("ncm_future_weight", "ncm_label_weight",
                         "ncm_group_weight"):
                value = getattr(self, name)
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"{name} must be finite and non-negative")
        if self.sgc_u_mimo_rank < 1:
            raise ValueError("sgc_u_mimo_rank must be >= 1")
        if _omni:
            # 与 arch/sgc_omni.py 的 OMNI_AXES 对账由 scripts/omni_sgc_gate.py 守卫；
            # 此处只做无 torch 依赖的格式校验（config 不得连带 import torch）。
            _axes = OMNI_AXES
            if self.mixer != "sgc":
                raise ValueError("sgc_omni_enabled belongs to mixer='sgc' only")
            if self.gate_ab:
                raise ValueError(
                    "sgc_omni_enabled is mutually exclusive with gate_ab: "
                    "gate_ab replaces the mixer before the registry is consulted")
            names = tuple(x.strip() for x in (self.sgc_omni_axes or "").split(",")
                          if x.strip()) or _axes
            if any(n not in _axes for n in names):
                raise ValueError(f"sgc_omni_axes must be a subset of {_axes}, "
                                 f"got {names!r}")
            for item in (self.sgc_omni_axis_gain or "").split(","):
                item = item.strip()
                if not item:
                    continue
                key, sep, value = item.partition("=")
                if not sep or key.strip() not in _axes:
                    raise ValueError("sgc_omni_axis_gain entries must be "
                                     "'<axis>=<float>' with a known axis")
                try:
                    float(value)
                except ValueError as exc:
                    raise ValueError("sgc_omni_axis_gain value must be float") from exc
            for name in ("sgc_omni_inject", "sgc_omni_residual_scale"):
                value = getattr(self, name)
                if not math.isfinite(value):
                    raise ValueError(f"{name} must be finite, got {value!r}")
        if self.sgc_u_expansion_enabled:
            if self.mixer != "sgc":
                raise ValueError("sgc_u_expansion_* knobs belong to mixer='sgc' only")
            if self.sgc_h_long_enabled and not _omni:
                raise ValueError(
                    "sgc_u_expansion_enabled and sgc_h_long_enabled are mutually "
                    "exclusive: the expansion path already carries its own "
                    "product-key bounded table and gated routing")
            if self.sgc_u_expansion_rank < 1:
                raise ValueError("sgc_u_expansion_rank must be >= 1")
            sub = int(self.sgc_u_expansion_sub_slots)
            if sub <= 0 or (sub & (sub - 1)):
                raise ValueError("sgc_u_expansion_sub_slots must be a power of two")
            if int(self.sgc_u_expansion_bits) % 2:
                raise ValueError("sgc_u_expansion_bits must be even")
            if not (1 <= self.sgc_u_expansion_probes <= 4):
                raise ValueError("sgc_u_expansion_probes must be in [1,4]")
            if self.sgc_u_expansion_kernel_norm not in ("none", "analytic_l2"):
                raise ValueError("sgc_u_expansion_kernel_norm must be "
                                 "'none' | 'analytic_l2'")
            if self.sgc_u_expansion_decay_spread < 0:
                raise ValueError("sgc_u_expansion_decay_spread must be >= 0")
        if self.sgc_u_spectral_phase_enabled:
            if self.mixer != "sgc":
                raise ValueError("sgc_u_spectral_phase_* knobs belong to mixer='sgc' only")
            if not _omni and (self.sgc_h_long_enabled or self.sgc_u_expansion_enabled):
                raise ValueError(
                    "sgc_u_spectral_phase_enabled is mutually exclusive with "
                    "sgc_h_long_enabled / sgc_u_expansion_enabled (those paths "
                    "do not inherit the native pole-dictionary readout)")
            if self.sgc_u_spectral_phase_init not in (
                    "golden", "quarter", "zero", "quad", "learned"):
                raise ValueError("sgc_u_spectral_phase_init must be "
                                 "'golden'|'quarter'|'zero'|'quad'|'learned'")
        if self.sgc_u_pole_expand_enabled:
            if self.mixer != "sgc":
                raise ValueError("sgc_u_pole_expand_* knobs belong to mixer='sgc' only")
            if not _omni and (self.sgc_u_expansion_enabled or self.sgc_h_long_enabled):
                raise ValueError(
                    "sgc_u_pole_expand_enabled is mutually exclusive with "
                    "sgc_u_expansion_enabled / sgc_h_long_enabled: native pole "
                    "expansion replaces the dictionary in place, not a bypass. "
                    "内容寻址召回轴由 sgc_h_long_enabled 单独开启（同一主名 sgc "
                    "下的另一条旋钮），见 docs/SGC_EXPANSION.md §6 非合成协议")
            if self.sgc_u_pole_expand_rank < 1:
                raise ValueError("sgc_u_pole_expand_rank must be >= 1")
            if self.sgc_u_pole_expand_decay_spread < 0:
                raise ValueError("sgc_u_pole_expand_decay_spread must be >= 0")
            if self.sgc_u_pole_expand_grid not in ("r_shard", "log_rho"):
                raise ValueError("sgc_u_pole_expand_grid must be "
                                 "'r_shard' | 'log_rho'")
            if (self.sgc_u_pole_expand_grid == "log_rho"
                    and (self.num_bases * self.sgc_u_pole_expand_rank) % 2):
                raise ValueError("sgc_u_pole_expand_grid=log_rho requires "
                                 "even K = num_bases * rank")
            if self.sgc_u_pole_expand_grid_theta_power < 1.0:
                raise ValueError("sgc_u_pole_expand_grid_theta_power must be >= 1")
            if not (0.0 < self.sgc_u_pole_expand_grid_logrho_lo
                    < self.sgc_u_pole_expand_grid_logrho_hi):
                raise ValueError("log_rho grid requires "
                                 "0 < logrho_lo < logrho_hi")
            if (self.sgc_u_pole_expand_grid != "log_rho"
                    and (self.sgc_u_pole_expand_grid_theta_power != 1.0
                         or self.sgc_u_pole_expand_grid_logrho_lo != 0.02
                         or self.sgc_u_pole_expand_grid_logrho_hi != 5.0)):
                raise ValueError("grid shape knobs only apply to "
                                 "sgc_u_pole_expand_grid=log_rho")
        if self.sgc_u_pole_recall_enabled:
            if self.mixer != "sgc":
                raise ValueError("sgc_u_pole_recall_* knobs belong to mixer='sgc' only")
            if not self.sgc_u_pole_expand_enabled and not _omni:
                raise ValueError(
                    "sgc_u_pole_recall_enabled requires sgc_u_pole_expand_enabled: "
                    "the recall table is attached to the native pole-expanded "
                    "dictionary, not to a bypass")
            if not _omni and (self.sgc_u_expansion_enabled or self.sgc_h_long_enabled):
                raise ValueError(
                    "sgc_u_pole_recall_enabled is mutually exclusive with "
                    "sgc_u_expansion_enabled / sgc_h_long_enabled (those paths "
                    "already carry their own bounded table)")
            sub = int(self.sgc_u_pole_recall_sub_slots)
            if sub <= 0 or (sub & (sub - 1)):
                raise ValueError("sgc_u_pole_recall_sub_slots must be a power of two")
            if int(self.sgc_u_pole_recall_bits) % 2:
                raise ValueError("sgc_u_pole_recall_bits must be even")
            if not (1 <= self.sgc_u_pole_recall_probes <= 4):
                raise ValueError("sgc_u_pole_recall_probes must be in [1,4]")
            if self.sgc_u_pole_recall_code_source not in ("spectral", "content"):
                raise ValueError("sgc_u_pole_recall_code_source must be "
                                 "'spectral' | 'content'")
            if (self.sgc_u_pole_recall_sparse_readout
                    and not self.sgc_u_pole_recall_gated_only):
                raise ValueError("sgc_u_pole_recall_sparse_readout requires "
                                 "sgc_u_pole_recall_gated_only=True")
        if (self.sgc_u_trapezoid or self.sgc_u_phase or self.sgc_u_mimo_rank > 1) \
                and self.mixer != "sgc":
            raise ValueError(
                "sgc_u_* knobs belong to the unified mixer='sgc' only")
        if self.mixer == "sgc-h":
            slots = self.sgc_h_slots
            if slots <= 0 or (slots & (slots - 1)):
                raise ValueError("sgc_h_slots must be a positive power of two")
            if self.sgc_h_code_dim <= 0 or self.sgc_h_tag_dim <= 0:
                raise ValueError("sgc_h_code_dim / sgc_h_tag_dim must be positive")
            if not (1 <= self.sgc_h_probes <= 4):
                raise ValueError("sgc_h_probes must be in [1,4]")
        if self.num_bases < 1:
            raise ValueError("num_bases must be >= 1")
        if self.local_kernel < 1:
            raise ValueError("local_kernel must be >= 1")
        if self.decay_scale <= 0:
            raise ValueError(f"decay_scale must be positive, got {self.decay_scale}")
        # P0-1（上游待修清单）：init_mode="linear" 已在 sgc.py 实现且有 10 项
        # 守护测试，但这里的历史白名单漏了它，导致 SimplCoreConfig →
        # SimplCoreModel 主路径无法启用频率网格修复。放行并保持默认 logfreq。
        init_mode = getattr(self, "sgc_init_mode", "logfreq")
        if init_mode not in ("legacy", "logfreq", "hybrid", "linear"):
            raise ValueError(
                f"sgc_init_mode must be 'legacy' | 'logfreq' | 'hybrid' | "
                f"'linear', got {init_mode!r}")
        if init_mode == "legacy":
            # legacy 均匀网格存在不可修的代数公共零点，构造期
            # _assert_no_common_zero 会显式抛 ValueError；在这里提前说明，
            # 免得用户看到的是算子层的间接报错。
            warnings.warn(
                "sgc_init_mode='legacy' has an unfixable algebraic common "
                "zero (kernel identically zero at tau=2M-1); mixer "
                "construction will be rejected. Use 'logfreq' / 'linear' "
                "/ 'hybrid'.", RuntimeWarning, stacklevel=2)
        rho_param = getattr(self, "sgc_rho_param", "sigmoid")
        if rho_param not in ("sigmoid", "logspace"):
            raise ValueError(
                f"sgc_rho_param must be 'sigmoid' or 'logspace', "
                f"got {rho_param!r}")
        if rho_param == "logspace" and self.mixer not in (
                "sgc", "sgc-nogate", "sgc-nolocal", "sgc-h", "sgc-h-long"):
            # SRF / selective 的 SSM 复极点参数化不同；静默忽略会让配置
            # "看起来开了 logspace"却仍被 1e-6 夹住 —— 直接拒绝。
            raise ValueError(
                "sgc_rho_param='logspace' 仅支持 SGC 家族 mixer "
                f"(sgc/sgc-nogate/sgc-nolocal/sgc-h/sgc-h-long)，got {self.mixer!r}")
        # 已退役的归一化路由轴：不做静默忽略，开启即明确拒绝。
        for knob in ("sgc_path_gate", "sgc_multi_scale"):
            if bool(getattr(self, knob, False)):
                raise ValueError(
                    f"{knob} retired: softmax-normalized routing was falsified "
                    "(uniform-solution collapse, zero A-class gain); "
                    "see atlas/legacy_mixers/README.md")
        if int(getattr(self, "num_kernels", 1) or 1) != 1:
            raise ValueError("num_kernels retired (Mixture-of-Kernels routing); "
                             "see atlas/legacy_mixers/README.md")
        if self.gate_ab:
            # gate_ab 走 GatedSpectralConv2 的多头谱基（每 head 独立谱基），
            # 因此 dim 必须能被 num_heads 整除。
            if self.num_heads < 1:
                raise ValueError("num_heads must be >= 1 when gate_ab is enabled")
            if self.dim % self.num_heads:
                raise ValueError(
                    "dim must be divisible by num_heads when gate_ab is enabled "
                    f"(dim={self.dim}, num_heads={self.num_heads}); "
                    "GatedSpectralConv2 splits the channel dim across heads")
        return self


# ---------------------------------------------------------------------------
# Config I/O：YAML 是唯一真源（预设只是 YAML 的别名）
# ---------------------------------------------------------------------------
# 历史版本在 ``config.py`` 里维护了一张 **硬编码** 的 ``SIMPLCORE_PRESETS`` 表
# （tuan-30m / tuan-1b / tuan-2b …），42 处调用按名字去查。问题是：模型规模
# 变成代码常量——改宽度/深度要么改 Python，要么用一个 preset 名隐式带入一堆
# 没写进实验记录的字段。
#
# 现在的分工：
#   * ``configs/**/*.yaml`` 是**数据**，唯一的数值来源；
#   * ``configs/legacy/*.yaml`` 把历史档位的每个字段逐字冻结（从 82bca3c 的
#     旧表机械导出），所以 archive/复现脚本仍能拿到**逐位相同**的 config；
#   * ``SIMPLCORE_PRESETS`` / ``get_preset`` 保留为**只读别名**：按名字去
#     ``configs/legacy/<name>.yaml`` 惰性加载。代码里不再有任何规模数字。
#
# 这样 archive 里的 42 处 ``get_preset("tuan-1b")`` 不用改，而"想改规模"这件事
# 也从"改代码"变成"改 YAML"。给新代码的入口只有 ``load_config``。

_LEGACY_PRESET_DIR = (
    Path(__file__).resolve().parents[3] / "configs" / "legacy")


class _PresetIndex(Mapping):
    """``name → SimplCoreConfig`` 的惰性只读映射，背后是 ``configs/legacy/*.yaml``。

    ``SIMPLCORE_PRESETS[name]`` 返回 config（历史调用点都这么用），
    ``sorted(SIMPLCORE_PRESETS)`` 给 argparse 的 choices，``.items()`` 遍历。
    每次 ``__getitem__`` 都重新读文件（配置很小，且允许用户就地改 YAML 后立刻
    生效）；不做缓存是为了避免"改了 YAML 但进程里还是旧值"这种静默错误。
    """

    _cache: Optional[dict] = None

    def _names(self) -> list:
        if not _LEGACY_PRESET_DIR.is_dir():
            return []
        return sorted(p.stem for p in _LEGACY_PRESET_DIR.glob("*.yaml"))

    def __getitem__(self, name: str) -> "SimplCoreConfig":
        path = _LEGACY_PRESET_DIR / f"{name}.yaml"
        if not path.is_file():
            raise KeyError(
                f"unknown preset {name!r}; 可选：{self._names()}。"
                f"（预设只是 configs/legacy/*.yaml 的别名，可直接给 --config）")
        return load_config(str(path))

    def __iter__(self):
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __repr__(self) -> str:
        return f"SIMPLCORE_PRESETS({self._names()})"


SIMPLCORE_PRESETS: Mapping = _PresetIndex()


def __getattr__(name: str):
    """历史导出的两个 4M 上下文常量，改为从 legacy YAML 的 ``context`` 段取。

    ``_CTX_LONGCTX_4M`` / ``_CTX_2B_4M`` 曾是写在 config.py 里的字面 dict，
    被 campaign / mathproof / 预算测试直接 import。现在它们的数值只存在于
    ``configs/legacy/*.yaml``，这里是**按名字延迟解析**的兼容出口（PEP 562），
    既不复制数字，也不在 ``import simplcore`` 时多读文件。
    """
    if name == "_CTX_2B_4M":
        return load_config(str(_LEGACY_PRESET_DIR / "tuan-2b.yaml")).context
    if name == "_CTX_LONGCTX_4M":
        return load_config(str(_LEGACY_PRESET_DIR / "tuan-1b.yaml")).context
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_preset(name: str) -> "SimplCoreConfig":
    """按名字取历史档位（``configs/legacy/<name>.yaml``）。

    保留本函数只为 archive / 复现脚本兼容；**新代码请用 :func:`load_config`**，
    并把 ``--config`` 当成唯一入口。名字不存在时抛 ``KeyError``，不会静默退回
    某个默认规模。
    """
    return SIMPLCORE_PRESETS[name]

def load_config(path: str) -> "SimplCoreConfig":
    """从 YAML/JSON 读一个 config。

    两种写法都接受：

    1. 扁平（整份文件就是 ``SimplCoreConfig`` 的字段）::

           dim: 1024
           num_layers: 20
           mixer: sgc-d

    2. 分段（``model:`` 下是模型字段，其余段落由训练器自己消费）::

           model: {dim: 1024, num_layers: 20, mixer: sgc-d}
           train: {lr: 3e-4, max_steps: 100000}
           data:  {seq_len: 4096, data_dir: data/processed/zh}
    """
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: config must be a mapping, got {type(raw)}")
    model = raw.get("model", raw)
    # 分段写法里 model 段之外的键不属于 SimplCoreConfig
    model = {k2: v for k2, v in model.items() if k2 in
             SimplCoreConfig.__dataclass_fields__}
    cfg = SimplCoreConfig.from_dict(model)
    cfg.validate()
    return cfg


def recipe_sections(path: str) -> dict:
    """读配置里的非模型段（train / data / eval），原样返回给训练器。"""
    import os
    if not os.path.exists(path):
        raise FileNotFoundError(f"config not found: {path}")
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    else:
        import yaml
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    return {k2: v for k2, v in raw.items() if k2 != "model"}


def config_main(argv=None) -> int:
    """``simplcore-config <file.yaml>``：打印解析后的 config 与解析式参数量。"""
    import argparse
    ap = argparse.ArgumentParser(prog="simplcore-config",
                                 description="解析 config（YAML）并给出解析式参数量")
    ap.add_argument("config", help="configs/ 下的 YAML 路径")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    n = analytic_params(cfg)
    print(f"config     : {a.config}")
    print(f"model      : dim={cfg.dim} layers={cfg.num_layers} "
          f"vocab={cfg.vocab_size} mixer={cfg.mixer}")
    print(f"params     : {n:,} ({n * 2 / 1e9:.2f} GB bf16 weights)")
    print(f"non-embed  : {n - cfg.vocab_size * cfg.dim:,}")
    return 0



# ---------------------------------------------------------------------------
# Analytic parameter accounting
# ---------------------------------------------------------------------------
def sgc_gate_params(cfg: SimplCoreConfig) -> int:
    """四层闸门在**单个 SGC mixer** 上额外引入的标量参数量。

    * L2 证据门：``evidence_gain`` + ``evidence_pos_gain`` + ``evidence_bias``（3 个标量）
    * L3 不确定门：``uncertainty_logit``（1 个标量）

    L4 拒答门在模型层（``use_abstain``），不计入 mixer。
    """
    n = 0
    if getattr(cfg, "evidence_gate", False):
        n += 3
    if getattr(cfg, "uncertainty_gate", False):
        n += 1
    return n


def analytic_params(cfg: SimplCoreConfig) -> int:
    """Exact parameter count of :class:`~simplcore.core.model.SimplCoreModel` for ``cfg``.

    Computed from the architecture formula rather than by instantiating the model,
    so the 1.3B/3B presets can be inspected on a machine that cannot hold them.
    The count includes the token embedding (and the tied output head, which shares
    it) and every per-layer term:

    * SGC mixer: in/out projections (2·D²), optional content gate (D²),
      optional output gate (D²), oscillator bank (M·D coefficients + 2·M
      parameters), instantaneous ``feed`` (D), depthwise local conv (D·K),
      ``out_scale`` (1); SRFN replaces the oscillator bank with a selective
      SSM (2·M·D coupling + 2·M + 2·D + 1);
    * each block: SwiGLU gate/up/down (3·D·H) + two norm weights (2·D);
    * the final RMSNorm ``ln_f`` (D weight).

    ``gate_ab`` adds ``2·D² + 2·D`` to the multi-head spectral mixer term
    (gamma/beta channel gates: two ``D×D`` projections plus two length-``D``
    bias vectors).  Verified bit-exactly against
    ``SimplCoreModel(cfg).num_params()`` in ``tests/test_mixer_math.py``.

    mixer 家族分支来自注册表（``MixerSpec.family``），变体语义
    （``sgc-nogate`` 不吃 content_gate、``sgc-nolocal`` 不吃 local_conv）
    也从注册表读取——构造分支与参数公式不再各写一遍。
    """
    cfg.validate()
    d, L, V, h = cfg.dim, cfg.num_layers, cfg.vocab_size, cfg.hidden

    from ..arch.registry import get_mixer_spec
    spec = get_mixer_spec(cfg.mixer)

    def sgc_per() -> int:
        per = 2 * d * d
        if cfg.content_gate and spec.respects_content_gate:
            per += d * d
        if cfg.out_gate:
            per += d * d
        if cfg.gate_ab:
            # γ/β 通道门：两个 Linear(dim→dim) 各 D²，加上两个独立偏置向量各 D
            per += 2 * d * d + 2 * d
        if spec.family == "srf":
            # selective SSM 的耦合项：b_in 与 coef 各 M·D（SGC 只有 coef 一份），
            # 加直通 skip(D)、dt_proj(D+1)、rho/theta 各 M。
            per += 2 * cfg.num_bases * d + 2 * cfg.num_bases + 2 * d + 1
        else:
            per += cfg.num_bases * d + cfg.num_bases * 2 + d
        k = cfg.local_kernel if spec.respects_local_conv else 1
        per += d * k + 1
        per += sgc_gate_params(cfg)
        # SGC-H 哈希寻址定容表：val_proj(D×c) + tag_proj(c×t) +
        # out_proj(c×D) + 四个标量（gate / read_scale / base_scale /
        # content_scale）。冻结 LSH 投影是 buffer，不计参数；
        # hash_in / wgate 仅在 opt-in 时启用，默认配置不含。
        if cfg.mixer == "sgc-h":
            c, t = cfg.sgc_h_code_dim, cfg.sgc_h_tag_dim
            per += d * c + c * t + c * d + 4
        if getattr(cfg, "sgc_u_expansion_enabled", False):
            # 谱态扩容 bank：coef(K,D) + raw_rho(K) + raw_theta(K) + gain(1)。
            K = cfg.num_bases * cfg.sgc_u_expansion_rank
            per += K * d + 2 * K + 1
            # 谱同源定容表：可学压缩码(d,c) + tag 投影(c,t) + 读出(c,d) +
            # 兜底投影(d,d) + 写入门(2c+1) + 两个尺度标量。冻结的谱位码投影 /
            # probe / pw 是 buffer，不计参数。
            c, t = cfg.sgc_h_code_dim, cfg.sgc_h_tag_dim
            per += d * d + 2                     # 兜底投影 + 两个尺度标量
            if cfg.sgc_u_expansion_learn_code:
                per += d * c
            if cfg.sgc_u_expansion_learn_tag:
                per += c * t
            per += c * d                         # 读出投影恒存在
            if cfg.sgc_u_expansion_write_gate:
                per += 2 * c + 1
        if getattr(cfg, "sgc_u_pole_expand_enabled", False):
            # 原生极点字典扩维：只是把 coef(M,D)+raw_rho(M)+raw_theta(M)
            # 原地换成 K 维，主干其余算子/参数完全不变、无额外模块。
            K = cfg.num_bases * cfg.sgc_u_pole_expand_rank
            per += (K - cfg.num_bases) * (d + 2)
        if getattr(cfg, "sgc_u_pole_recall_enabled", False):
            # 谱同源定容表：可学压缩码(d,c) + tag(c,t) + 读出(c,d) +
            # 兜底(d 或 d²) + read_scale(1) + 写入门(2c+1)。
            c, t = cfg.sgc_h_code_dim, cfg.sgc_h_tag_dim
            per += d * c + c * t + c * d
            per += d if cfg.sgc_u_pole_recall_cheap_fallback else d * d
            per += 1                     # read_scale
            if cfg.sgc_u_pole_recall_write_gate:
                per += 2 * c + 1         # wgate
        if getattr(cfg, "sgc_u_spectral_phase_enabled", False) \
                and cfg.sgc_u_spectral_phase_init == "learned":
            # 只有可学相位计入参数（K 个/层）；'golden'/'quarter'/'zero'
            # 是构造期 buffer，零参数。K 由极点扩维后的字典规模决定。
            per += cfg.num_bases * (cfg.sgc_u_pole_expand_rank
                                    if cfg.sgc_u_pole_expand_enabled else 1)
        return per

    per = sgc_per()
    per += 3 * d * h + 2 * d
    total = V * d + L * per          # token embedding (tied head shares it)
    if not cfg.tie_embeddings:
        total += V * d               # separate, untied output head
    total += d                       # final RMSNorm (ln_f) weight
    if getattr(cfg, "use_memory", False):
        total += d * d               # CMT 记忆注入投影 (memory_in)
    if getattr(cfg, "use_ncm", False):
        total += 3 * d * cfg.ncm_dim  # 状态投影、回写投影、未来隐状态预测头
        total += cfg.ncm_dim * (
            cfg.ncm_label_classes + cfg.ncm_group_classes)
    return total


