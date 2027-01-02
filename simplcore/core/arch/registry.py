# Copyright 2026 (C) kino-koki
# -*- coding: utf-8 -*-
"""Mixer 注册表 —— SimplCore 非注意力 mixer 的**单一事实源**.

为什么需要它
------------
在注册表出现之前，新增一种 mixer 需要同步修改四处平行实现：

1. ``config.validate()`` 里的白名单元组；
2. ``config.analytic_params()`` 里的解析参数公式分支；
3. ``model.SimplCoreBlock.__init__`` 里的 if/elif 构造分支；
4. ``purity`` 的判定口径（靠人肉保持一致）。

四处只要漏改一处，就会出现"配置能过 validate、模型造不出来"或
"参数预算与实际模型不符"这类静默漂移。注册表把「 mixer 叫什么、
怎么构造、参数怎么算」收敛到一个 ``MixerSpec`` 里：

* ``build(cfg)`` —— 构造 mixer 实例（惰性 import，保持 config 无 torch 依赖）；
* ``family`` —— 解析参数公式的家族分支（``"sgc"`` 振荡器项 / ``"srf"`` SSM 项）；
* ``respects_content_gate`` / ``respects_local_conv`` —— 配置开关是否生效
  （``sgc-nogate`` 不吃 content_gate、``sgc-nolocal`` 不吃 local_kernel，
  这两个语义以前散落在构造分支和参数公式两处，现在只写一遍）。

新增 mixer 的完整步骤（只有两处，且都有测试兜底）::

    1. 实现 mixer 类并提供 ``init_state`` / ``step``（O(1) 流式）；
    2. 在本文件 ``_register_builtin()`` 里登记一个 ``MixerSpec``。

``gate_ab`` 是横切开关（把 mixer 覆盖为 ``GatedSpectralConv2`` 多头谱基），
不属于任何一种 mixer，因此不在注册表内，由 ``model.SimplCoreBlock``
在查表前处理——``analytic_params`` 对它有对应的 +2·D²+2·D 项。

纯度约束：注册表里的类一律不得是注意力模块。``purity.assert_registry_pure()``
会在 CI 里遍历注册表做类名断言；新增条目若是注意力实现，注册当场被测出。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Tuple

__all__ = [
    "MixerSpec",
    "get_mixer_spec",
    "build_mixer",
    "mixer_kinds",
    "iter_mixer_classes",
    "register_mixer",
]


@dataclass(frozen=True)
class MixerSpec:
    """一种 mixer 的全部静态事实。

    Attributes:
        name: ``SimplCoreConfig.mixer`` 的合法取值。
        build: ``(cfg) -> nn.Module`` 构造函数（内部惰性 import mixer 类）。
        family: 解析参数家族——``"sgc"``（振荡器基字典项）或
            ``"srf"``（selective SSM 项）。新增家族需同步扩展
            ``config.analytic_params`` 的对应分支。
        respects_content_gate: ``cfg.content_gate`` 对该 mixer 是否生效。
        respects_local_conv: ``cfg.local_kernel``（深度局部卷积）是否生效。
        docstring: 一句话说明（``simplcore-presets`` 报表用）。
    """

    name: str
    build: Callable
    family: str
    respects_content_gate: bool = True
    respects_local_conv: bool = True
    docstring: str = ""


_REGISTRY: Dict[str, MixerSpec] = {}


def register_mixer(spec: MixerSpec) -> None:
    """登记一种 mixer；重名登记直接抛错（防止无意覆盖既有语义）."""
    if spec.name in _REGISTRY:
        raise ValueError(f"mixer {spec.name!r} is already registered")
    _REGISTRY[spec.name] = spec


# ----------------------------------------------------------------------------
# 内置 mixer 的构造函数（惰性 import：config.py 引用本模块时不得连带 torch）
# ----------------------------------------------------------------------------
def _build_sgc(cfg):
    """唯一主名：长上下文本干融入开关 / sgc_u_* 旋钮打开时走对应实现，否则逐位不变。

    融入（不是覆盖）：``sgc_h_long_enabled=true`` 时原地复用
    :func:`_build_sgc_h_long` 这**同一份**实现，不新建类、不新建文件；
    关闭时仍回到原来的 ``SpectralGlobalConv`` / ``UnifiedSGC`` 路径，
    缺省行为逐位不变。兼容别名 ``sgc-h-long`` 也指向同一实现。
    """
    # 扩散轴：基于 omni 整合分支原地迭代的独立 opt-in 开关，仍在主名 sgc 下。
    # 缺省 False 时下面各分支逐字不变；与 sgc_omni_enabled 由 config.validate
    # 明确互斥，不静默忽略。
    if bool(getattr(cfg, "sgc_diffusion_enabled", False)):
        return _build_sgc_diffusion(cfg)
    # 全能档优先：把原先互斥的各能力线一次性收进同一份实现（见 sgc_omni.py）。
    # 关闭时下面各分支逐字不变，缺省行为逐位等价。
    if bool(getattr(cfg, "sgc_omni_enabled", False)):
        return _build_sgc_omni(cfg)
    if bool(getattr(cfg, "sgc_u_pole_expand_enabled", False)):
        return _build_sgc_pole_expand(cfg)
    if bool(getattr(cfg, "sgc_u_expansion_enabled", False)):
        return _build_sgc_expanded(cfg)
    if bool(getattr(cfg, "sgc_h_long_enabled", False)):
        return _build_sgc_h_long(cfg)
    knobs = (bool(getattr(cfg, "sgc_u_trapezoid", False)),
             bool(getattr(cfg, "sgc_u_phase", False)),
             int(getattr(cfg, "sgc_u_mimo_rank", 1)))
    if any((knobs[0], knobs[1], knobs[2] > 1)):
        from .sgc_u import UnifiedSGC
        return UnifiedSGC(
            dim=cfg.dim,
            trapezoid=knobs[0], phase=knobs[1], mimo_rank=knobs[2],
            gain_unit=bool(getattr(cfg, "sgc_u_gain_unit", False)),
            inject_init=float(getattr(cfg, "sgc_u_inject_init", 0.0)),
            num_bases=cfg.num_bases,
            decay_max=cfg.decay_max,
            local_kernel=cfg.local_kernel,
            content_gate=cfg.content_gate,
            out_gate=cfg.out_gate,
            evidence_gate=cfg.evidence_gate,
            uncertainty_gate=cfg.uncertainty_gate,
            norm=cfg.norm,
            fft_dtype=cfg.resolve_fft_dtype(),
            eps=cfg.norm_eps,
            use_mixer_stream=cfg.use_mixer_stream,
                    inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
            init_mode=getattr(cfg, "sgc_init_mode", "logfreq"),
            rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
            kernel_norm=getattr(cfg, "sgc_kernel_norm", "none"),
                )
    from .sgc import SpectralGlobalConv
    return SpectralGlobalConv(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=cfg.use_mixer_stream,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode=getattr(cfg, "sgc_init_mode", "logfreq"),
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm=getattr(cfg, "sgc_kernel_norm", "none"),
        spectral_phase=bool(getattr(cfg, "sgc_u_spectral_phase_enabled", False)),
        spectral_phase_init=str(getattr(cfg, "sgc_u_spectral_phase_init", "golden")),
        # fastpath 能力层接线：只接主名 sgc 的 SpectralGlobalConv 一份；
        # 其它旋钮分支（UnifiedSGC / sgc_u_* / sgc_h_long / expanded …）
        # 是不同实现，不传这两个参数，避免静默忽略或 TypeError。
        # getattr 兼容不带该字段的旧 config 对象；缺省 False 逐位不变。
        fast_proj=bool(getattr(cfg, "fast_proj", False)),
        compile_forward=bool(getattr(cfg, "compile_forward", False)),
    )


def _build_sgc_expanded(cfg):
    """原地扩容：谱态 LTI 扩维 + 谱同源 product-key 定容表。

    不新增 mixer 名、不新建家族：仍登记在主名 ``sgc`` 下，主干
    ``SpectralGlobalConv`` 的核、门控、局部卷积、out_proj 原样保留。
    """
    from .sgc_expanded import ExpandedSGC
    return ExpandedSGC(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=False,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode=getattr(cfg, "sgc_init_mode", "linear"),
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm=getattr(cfg, "sgc_kernel_norm", "analytic_l2"),
        expansion_rank=int(getattr(cfg, "sgc_u_expansion_rank", 4)),
        expansion_decay_spread=float(getattr(cfg, "sgc_u_expansion_decay_spread", 1.0)),
        expansion_kernel_norm=getattr(cfg, "sgc_u_expansion_kernel_norm", "analytic_l2"),
        sub_slots=int(getattr(cfg, "sgc_u_expansion_sub_slots", 16)),
        mem_code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
        mem_tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
        mem_probes=int(getattr(cfg, "sgc_u_expansion_probes", 2)),
        mem_bits=int(getattr(cfg, "sgc_u_expansion_bits", 12)),
        mem_check_gain=float(getattr(cfg, "sgc_h_long_check_gain", 12.0)),
        mem_collision_theta=float(getattr(cfg, "sgc_h_long_collision_theta", 2.0)),
        mem_seed=int(getattr(cfg, "sgc_h_seed", 0)),
        mem_ste_hash=bool(getattr(cfg, "sgc_u_expansion_ste_hash", True)),
        mem_write_gate=bool(getattr(cfg, "sgc_u_expansion_write_gate", True)),
        mem_learn_tag=bool(getattr(cfg, "sgc_u_expansion_learn_tag", True)),
        mem_learn_code=bool(getattr(cfg, "sgc_u_expansion_learn_code", True)),
        mem_scale_init=float(getattr(cfg, "sgc_u_expansion_content_scale", 0.05)),
        bank_scale_init=float(getattr(cfg, "sgc_u_expansion_bank_scale", 0.3)),
        base_scale_init=float(getattr(cfg, "sgc_u_expansion_base_scale", 1.0)),
    )


def _build_sgc_pole_expand(cfg):
    """原生极点字典扩维：原地换极点集合与 coef，主干算子一行不改。

    与 ``_build_sgc_expanded`` 是两条不同扩容路线（原地扩维 / 加性旁路），
    不新增 mixer 名，也不新建家族；一次 FFT、零额外模块。
    """
    from .sgc_pole_expand import PoleExpandedSGC, PoleRecallSGC
    recall = bool(getattr(cfg, "sgc_u_pole_recall_enabled", False))
    cls = PoleRecallSGC if recall else PoleExpandedSGC
    extra = {}
    if recall:
        extra = dict(
            recall_sub_slots=int(getattr(cfg, "sgc_u_pole_recall_sub_slots", 4)),
            recall_code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
            recall_tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
            recall_probes=int(getattr(cfg, "sgc_u_pole_recall_probes", 2)),
            recall_bits=int(getattr(cfg, "sgc_u_pole_recall_bits", 8)),
            recall_read_scale=float(getattr(cfg, "sgc_u_pole_recall_read_scale", 0.05)),
            recall_cheap_fallback=bool(getattr(cfg, "sgc_u_pole_recall_cheap_fallback", True)),
            recall_write_gate=bool(getattr(cfg, "sgc_u_pole_recall_write_gate", False)),
            recall_code_source=str(getattr(cfg, "sgc_u_pole_recall_code_source", "content")),
            recall_gated_only=bool(getattr(cfg, "sgc_u_pole_recall_gated_only", False)),
            recall_sparse_readout=bool(getattr(
                cfg, "sgc_u_pole_recall_sparse_readout", False)),
            recall_seed=int(getattr(cfg, "sgc_h_seed", 0)))
    return cls(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=False,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode=getattr(cfg, "sgc_init_mode", "linear"),
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm=getattr(cfg, "sgc_kernel_norm", "analytic_l2"),
        expansion_rank=int(getattr(cfg, "sgc_u_pole_expand_rank", 4)),
        expansion_decay_spread=float(getattr(cfg, "sgc_u_pole_expand_decay_spread", 1.0)),
        readout_init_gain=float(getattr(cfg, "sgc_u_pole_expand_readout_gain", 1.0)),
        grid_mode=str(getattr(cfg, "sgc_u_pole_expand_grid", "r_shard")),
        grid_theta_power=float(getattr(
            cfg, "sgc_u_pole_expand_grid_theta_power", 1.0)),
        grid_logrho_lo=float(getattr(
            cfg, "sgc_u_pole_expand_grid_logrho_lo", 0.02)),
        grid_logrho_hi=float(getattr(
            cfg, "sgc_u_pole_expand_grid_logrho_hi", 5.0)),
        spectral_phase=bool(getattr(cfg, "sgc_u_spectral_phase_enabled", False)),
        spectral_phase_init=str(getattr(cfg, "sgc_u_spectral_phase_init", "golden")),
        **extra,
    )


def _build_sgc_nogate(cfg):
    from .sgc import SpectralGlobalConv
    return SpectralGlobalConv(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=False,          # sgc-nogate：内容门控被本变体移除
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=cfg.use_mixer_stream,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode=getattr(cfg, "sgc_init_mode", "logfreq"),
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm=getattr(cfg, "sgc_kernel_norm", "none"),
    )


def _build_sgc_nolocal(cfg):
    from .sgc import SpectralGlobalConv
    return SpectralGlobalConv(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=1,              # sgc-nolocal：深度局部卷积被本变体移除
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=cfg.use_mixer_stream,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode=getattr(cfg, "sgc_init_mode", "logfreq"),
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm=getattr(cfg, "sgc_kernel_norm", "none"),
    )


def _build_sgc_h(cfg):
    """SGC + LSH 哈希寻址定容表（``sgc-h``）。

    确定性整数索引读出，无兼容性打分、无归一化指数算子、无 Q/K/V 三投影；
    状态为 (S+1)(code_dim+tag_dim) 的有界表，与序列长度无关。
    """
    if bool(getattr(cfg, "sgc_omni_enabled", False)):
        # 兼容别名与全能档同时工作：所有历史 SGC 名都指向同一份整合实现，
        # 不再让别名各自构造一份平行状态（缺省 omni 关闭时逐位不变）。
        return _build_sgc_omni(cfg)
    extra = {}
    if bool(getattr(cfg, "sgc_h_unified", False)):
        # 统一档 × 哈希定容表：互补两根轴合成单个模块（docs/FIX_GAIN.md）
        from .sgc_uh import UnifiedHashSGC
        cls = UnifiedHashSGC
        extra["unified_inject"] = float(
            getattr(cfg, "sgc_h_unified_inject", 0.5))
    else:
        from .hsgc import HashAddressedSGC
        cls = HashAddressedSGC
    return cls(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=False,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode="linear",
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm="analytic_l2",
        n_slots=int(getattr(cfg, "sgc_h_slots", 128)),
        code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
        tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
        n_probes=int(getattr(cfg, "sgc_h_probes", 2)),
        ste_hash=bool(getattr(cfg, "sgc_h_ste_hash", False)),
        first_write=bool(getattr(cfg, "sgc_h_first_write", True)),
        hash_seed=int(getattr(cfg, "sgc_h_seed", 0)),
        write_gate=bool(getattr(cfg, "sgc_h_write_gate", False)),
        **extra,
    )


def _build_sgc_h_long(cfg):
    """长上下文主干：SGC 谱卷积 × 哈希定容表（严格校验门 + 冗余探针 + 命中调制）。"""
    if bool(getattr(cfg, "sgc_omni_enabled", False)):
        # 兼容别名与全能档同时工作：所有历史 SGC 名都指向同一份整合实现，
        # 不再让别名各自构造一份平行状态（缺省 omni 关闭时逐位不变）。
        return _build_sgc_omni(cfg)
    from .sgc_h_long import LongContextHashSGC
    return LongContextHashSGC(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=False,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode="linear",
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm="analytic_l2",
        n_slots=int(getattr(cfg, "sgc_h_slots", 128)),
        code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
        tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
        n_probes=int(getattr(cfg, "sgc_h_long_probes", 4)),
        check_gain=float(getattr(cfg, "sgc_h_long_check_gain", 12.0)),
        scale_groups=int(getattr(cfg, "sgc_h_long_scale_groups", 4)),
        hit_modulation=float(getattr(cfg, "sgc_h_long_hit_modulation", 1.0)),
        hash_alpha=float(getattr(cfg, "sgc_h_long_hash_alpha", 0.0)),
        collision_theta=float(getattr(cfg, "sgc_h_long_collision_theta", 2.0)),
        sgc_blend=float(getattr(cfg, "sgc_h_long_sgc_blend", 0.0)),
        local_read_k=int(getattr(cfg, "sgc_h_long_local_read_k", 0)),
        local_read_decay=float(getattr(cfg, "sgc_h_long_local_read_decay", 0.5)),
        local_read_gain=float(getattr(cfg, "sgc_h_long_local_read_gain", 0.0)),
        pole_bank_gain=float(getattr(cfg, "sgc_h_long_pole_bank_gain", 0.0)),
        ste_hash=bool(getattr(cfg, "sgc_h_ste_hash", False)),
        first_write=bool(getattr(cfg, "sgc_h_first_write", True)),
        hash_seed=int(getattr(cfg, "sgc_h_seed", 0)),
        write_gate=bool(getattr(cfg, "sgc_h_write_gate", False)),
    )


def _build_sgc_diffusion(cfg):
    """扩散-SGC：主名 sgc 下的掩码扩散过程开关（设计 §2 的同构融入做法）。

    与 `_build_sgc_omni` 一样不新建 mixer 名；五个旋钮统一由
    ``sgc_diffusion_*`` 消费，缺省 False 时 `_build_sgc` 逐位不变。
    """
    from .sgc_diffusion import DiffusionSGC
    return DiffusionSGC(
        dim=cfg.dim,
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        norm=cfg.norm,
        eps=cfg.norm_eps,
        fft_dtype=cfg.resolve_fft_dtype(),
        diffusion_steps=int(getattr(cfg, "sgc_diffusion_steps", 8)),
        diffusion_bidir=bool(getattr(cfg, "sgc_diffusion_bidir", True)),
        diffusion_carry=float(getattr(cfg, "sgc_diffusion_carry", 0.9)),
        diffusion_remask=bool(getattr(cfg, "sgc_diffusion_remask", False)),
    )


def _build_sgc_omni(cfg):
    """全能型：把原先互斥的各 SGC 能力线**一次性**收进同一份实现。

    与 ``_build_sgc`` 的其它分支不同，这里不挑分支、不新建 mixer 名：
    ``sgc_u_*`` / ``sgc_h_*`` / ``sgc_h_long_*`` / ``sgc_u_pole_*`` /
    ``sgc_u_expansion_*`` 各族旋钮在此被**统一消费**（不再是互斥开关），
    由 :class:`~.sgc_omni.OmniSGC` 的内容总线合成一份状态容器。
    """
    from .sgc_omni import OMNI_AXES, FoldedOmniSGC, OmniSGC
    # 零代价折叠档（默认）：全部能力在构造期折进同一份算子与同一份状态，
    # 状态字节 = 历史最佳单臂；sgc_omni_fold=false 时回到全轴真实共存档。
    if bool(getattr(cfg, "sgc_omni_fold", True)):
        return FoldedOmniSGC(
            dim=cfg.dim,
            fold_spec=float(getattr(cfg, "sgc_omni_fold_spec", 0.0)),
            fold_probe=float(getattr(cfg, "sgc_omni_fold_probe", 0.02)),
            u_gain=float(getattr(cfg, "sgc_omni_fold_u", 0.1)),
            num_bases=cfg.num_bases,
            decay_max=cfg.decay_max,
            local_kernel=cfg.local_kernel,
            content_gate=cfg.content_gate,
            out_gate=cfg.out_gate,
            evidence_gate=cfg.evidence_gate,
            uncertainty_gate=cfg.uncertainty_gate,
            norm=cfg.norm,
            fft_dtype=cfg.resolve_fft_dtype(),
            eps=cfg.norm_eps,
            use_mixer_stream=False,
            inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
            init_mode="linear",
            rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
            kernel_norm="analytic_l2",
            expansion_rank=int(getattr(cfg, "sgc_u_pole_expand_rank", 4)),
            expansion_decay_spread=float(getattr(
                cfg, "sgc_u_pole_expand_decay_spread", 1.0)),
            readout_init_gain=float(getattr(
                cfg, "sgc_u_pole_expand_readout_gain", 1.0)),
            grid_mode=str(getattr(cfg, "sgc_u_pole_expand_grid", "r_shard")),
            spectral_phase=bool(getattr(cfg, "sgc_u_spectral_phase_enabled", False)),
            spectral_phase_init=str(getattr(
                cfg, "sgc_u_spectral_phase_init", "golden")),
            fast_proj=bool(getattr(cfg, "fast_proj", False)),
            compile_forward=bool(getattr(cfg, "compile_forward", False)),
            n_slots=int(getattr(cfg, "sgc_h_slots", 128)),
            code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
            tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
            n_probes=int(getattr(cfg, "sgc_h_long_probes", 4)),
            check_gain=float(getattr(cfg, "sgc_h_long_check_gain", 12.0)),
            collision_theta=float(getattr(
                cfg, "sgc_h_long_collision_theta", 2.0)),
            local_read_k=int(getattr(cfg, "sgc_h_long_local_read_k", 4)),
            local_read_gain=float(getattr(
                cfg, "sgc_h_long_local_read_gain", 4.0)),
            pole_bank_gain=float(getattr(
                cfg, "sgc_h_long_pole_bank_gain", 24.0)),
            hash_seed=int(getattr(cfg, "sgc_h_seed", 0)),
        )
    raw = str(getattr(cfg, "sgc_omni_axes", "") or "")
    # 缺省仍为历史四轴 ⇒ 冻结态逐位等于既有最佳主轴（NAMING_POLICY §4）；
    # 各分支最佳部分作为可选轴显式列出才启用，统一实现仍叫 sgc-omni。
    axes = (tuple(x.strip() for x in raw.split(",") if x.strip())
            or ("u", "hash_long", "hash", "spectral"))
    gains = {}
    for item in str(getattr(cfg, "sgc_omni_axis_gain", "") or "").split(","):
        item = item.strip()
        if not item:
            continue
        key, _, value = item.partition("=")
        gains[key.strip()] = float(value)
    return OmniSGC(
        dim=cfg.dim,
        active_axes=axes,
        axis_gain=gains,
        inject_init=float(getattr(cfg, "sgc_omni_inject", 1.0)),
        residual_scale=float(getattr(cfg, "sgc_omni_residual_scale", 1.0)),
        # -- 各分支最佳轴：统一消费既有旋钮族，不新增平行旋钮 ------------
        diffusion_steps=int(getattr(cfg, "sgc_diffusion_steps", 8)),
        diffusion_carry=float(getattr(cfg, "sgc_diffusion_carry", 0.9)),
        # -- 主干：原生极点字典扩维（一次 FFT、零额外状态）------------------
        num_bases=cfg.num_bases,
        decay_max=cfg.decay_max,
        local_kernel=cfg.local_kernel,
        content_gate=cfg.content_gate,
        out_gate=cfg.out_gate,
        evidence_gate=cfg.evidence_gate,
        uncertainty_gate=cfg.uncertainty_gate,
        norm=cfg.norm,
        fft_dtype=cfg.resolve_fft_dtype(),
        eps=cfg.norm_eps,
        use_mixer_stream=False,
        inst_nonlin=getattr(cfg, "sgc_inst_nonlin", False),
        init_mode="linear",
        rho_param=getattr(cfg, "sgc_rho_param", "sigmoid"),
        kernel_norm="analytic_l2",
        expansion_rank=int(getattr(cfg, "sgc_u_pole_expand_rank", 4)),
        expansion_decay_spread=float(getattr(
            cfg, "sgc_u_pole_expand_decay_spread", 1.0)),
        readout_init_gain=float(getattr(
            cfg, "sgc_u_pole_expand_readout_gain", 1.0)),
        grid_mode=str(getattr(cfg, "sgc_u_pole_expand_grid", "r_shard")),
        grid_theta_power=float(getattr(
            cfg, "sgc_u_pole_expand_grid_theta_power", 1.0)),
        grid_logrho_lo=float(getattr(
            cfg, "sgc_u_pole_expand_grid_logrho_lo", 0.02)),
        grid_logrho_hi=float(getattr(
            cfg, "sgc_u_pole_expand_grid_logrho_hi", 5.0)),
        spectral_phase=bool(getattr(cfg, "sgc_u_spectral_phase_enabled", False)),
        spectral_phase_init=str(getattr(
            cfg, "sgc_u_spectral_phase_init", "golden")),
        fast_proj=bool(getattr(cfg, "fast_proj", False)),
        compile_forward=bool(getattr(cfg, "compile_forward", False)),
        # -- 各轴：统一消费既有旋钮族，不新增平行旋钮 ----------------------
        u_rank=int(getattr(cfg, "sgc_u_mimo_rank", 4)),
        hash_long_n_slots=int(getattr(cfg, "sgc_h_slots", 128)),
        hash_long_probes=int(getattr(cfg, "sgc_h_long_probes", 4)),
        hash_long_check_gain=float(getattr(cfg, "sgc_h_long_check_gain", 12.0)),
        hash_long_collision_theta=float(getattr(
            cfg, "sgc_h_long_collision_theta", 2.0)),
        hash_long_local_read_k=int(getattr(cfg, "sgc_h_long_local_read_k", 0)),
        hash_long_local_read_gain=float(getattr(
            cfg, "sgc_h_long_local_read_gain", 0.0)),
        hash_long_pole_bank_gain=float(getattr(
            cfg, "sgc_h_long_pole_bank_gain", 0.0)),
        hash_n_slots=int(getattr(cfg, "sgc_h_slots", 128)),
        hash_probes=int(getattr(cfg, "sgc_h_probes", 2)),
        hash_code_dim=int(getattr(cfg, "sgc_h_code_dim", 64)),
        bank_rank=int(getattr(cfg, "sgc_u_expansion_rank", 4)),
        bank_gain=float(getattr(cfg, "sgc_u_expansion_bank_scale", 0.3)),
        pk_sub_slots=int(getattr(cfg, "sgc_u_expansion_sub_slots", 16)),
        pk_probes=int(getattr(cfg, "sgc_u_expansion_probes", 2)),
        pk_bits=int(getattr(cfg, "sgc_u_expansion_bits", 12)),
        pk_code_dim=int(getattr(cfg, "sgc_h_code_dim", 16)),
        pk_tag_dim=int(getattr(cfg, "sgc_h_tag_dim", 16)),
        pk_read_scale=float(getattr(cfg, "sgc_u_expansion_content_scale", 0.05)),
        hash_seed=int(getattr(cfg, "sgc_h_seed", 0)),
    )


def _register_builtin() -> None:
    for spec in (
        MixerSpec(
            name="sgc",
            build=_build_sgc,
            family="sgc",
            docstring="唯一主名 SGC：内容门控因果谱全局卷积；sgc_h_long_enabled 融入长上下文本干",
        ),
        MixerSpec(
            name="sgc-nogate",
            build=_build_sgc_nogate,
            family="sgc",
            respects_content_gate=False,
            docstring="SGC 去内容门控消融变体",
        ),
        MixerSpec(
            name="sgc-nolocal",
            build=_build_sgc_nolocal,
            family="sgc",
            respects_local_conv=False,
            docstring="SGC 去深度局部卷积消融变体",
        ),
        MixerSpec(
            name="sgc-h",
            build=_build_sgc_h,
            family="sgc",
            docstring="SGC + LSH 哈希寻址定容表（确定性整数索引、无 softmax、O(1) 流式）",
        ),
        MixerSpec(
            name="sgc-h-long",
            build=_build_sgc_h_long,
            family="sgc",
            docstring="兼容别名：等价 mixer=sgc + sgc_h_long_enabled=true（不再新增后缀名）",
        ),

    ):
        register_mixer(spec)


_register_builtin()


#: 各 mixer 的实现类路径（惰性 import；purity 纯度检查用）
_MIXER_CLASS_PATHS = {
    "sgc": ("sgc", "SpectralGlobalConv"),
    "sgc-nogate": ("sgc", "SpectralGlobalConv"),
    "sgc-nolocal": ("sgc", "SpectralGlobalConv"),
    "sgc-h": ("hsgc", "HashAddressedSGC"),
    "sgc-h-long": ("sgc_h_long", "LongContextHashSGC"),
}


#: SGC 家族命名单一真源。规则：
#:  * **唯一主名是 ``sgc``**：所有能力（含长上下文本干）由旋钮融入这一份实现；
#:  * ``mixer`` 名只表示「序列混合机制族」，不再为每条增强新增名字；
#:  * 可学习增强走统一前缀 ``sgc_u_*``，本干机制走 ``sgc_h_long_*``；
#:  * 带后缀的历史机制名**保留为兼容别名**、标注等价入口，不再扩散、不再新增。
SGC_FAMILY: Dict[str, dict] = {
    "sgc": {"kind": "唯一主名（当前主架构；旋钮融入长上下文本干）",
            "knobs": "sgc_u_* / sgc_h_long_*", "status": "recommended-main"},
    "sgc-nogate": {"kind": "消融", "knobs": "content_gate=False", "status": "ablation"},
    "sgc-nolocal": {"kind": "消融", "knobs": "local_kernel=1", "status": "ablation"},
    "sgc-h": {"kind": "兼容别名（历史 LSH 召回通路配方）", "knobs": "sgc_h_*",
              "status": "alias"},
    "sgc-h-long": {"kind": "兼容别名（等价 mixer=sgc + sgc_h_long_enabled=true）",
                   "knobs": "sgc_h_long_*", "status": "alias"},
}


def family_legend() -> Dict[str, dict]:
    """返回 SGC 家族命名表（供文档 / 自检 / 配置提示共用）。"""
    return dict(SGC_FAMILY)


# ----------------------------------------------------------------------------
# 查询接口
# ----------------------------------------------------------------------------
def get_mixer_spec(name: str) -> MixerSpec:
    """按名取 spec；未登记的 mixer 名在此报错（validate 的白名单即来源于此）."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown mixer {name!r}; SimplCore ships non-attention mixers only "
            f"({', '.join(sorted(_REGISTRY))})"
        ) from None


def build_mixer(cfg):
    """按 ``cfg.mixer`` 查表构造 mixer 实例."""
    return get_mixer_spec(cfg.mixer).build(cfg)


def mixer_kinds() -> Tuple[str, ...]:
    """所有已登记 mixer 名（``config.validate()`` 的白名单）."""
    return tuple(sorted(_REGISTRY))


def iter_mixer_classes() -> Iterator[Tuple[str, type]]:
    """遍历 ``(mixer 名, mixer 类)``，供 ``purity.assert_registry_pure`` 使用.

    类路径单独成表（惰性 import），只为纯度检查服务；新增 mixer 时
    ``purity`` 测试会强制这里的键与注册表一致。
    """
    import importlib
    for name, (mod_name, cls_name) in _MIXER_CLASS_PATHS.items():
        mod = importlib.import_module(f".{mod_name}", __package__)
        yield name, getattr(mod, cls_name)
