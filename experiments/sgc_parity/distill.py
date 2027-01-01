# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""蒸馏闭合 —— 用 attention 教师把差距"教"进纯 SGC 学生。

这是本分支唯一允许 attention 出现的合法方式：

* 教师是 :class:`simplcore.core.eval.equal_budget.TransformerBaseline`，
  只在**训练期**冻结前向，不进学生、不进 checkpoint、不进推理路径；
* 学生始终是 :class:`simplcore.core.model.model.SimplCoreModel`，实例级
  过 :func:`simplcore.core.arch.purity.assert_attention_free`；
* 交付物只有学生的 ``state_dict`` —— 一个不含任何 attention 的纯 SGC 模型。

对照三臂（同一份 token、同一组超参、同一 seed 序列）：

==============  ==========================================================
T-teacher       参数对齐的 TS，正常训练到预算，作为上限与教师
S-ce            纯 SGC，只用硬标签 CE（= 现状）
S-kd            纯 SGC，CE + ``T²·KL(teacher‖student)``（温度 T）
==============  ==========================================================

只要 ``S-kd`` 相对 ``T-teacher`` 的配对 ppl 比与 CI 进入
:class:`~experiments.sgc_parity.protocol.ParityCriterion` 的容差，就说明
"差距可以被蒸馏搬过来，而不是必须靠 attention 补"。反之说明差距是
架构性的，需要回头看阶梯里哪一档的假设错了。
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from . import protocol

__all__ = ["DistillRecipe", "run_distill"]


@dataclass(frozen=True)
class DistillRecipe:
    """蒸馏配方。默认按 Hinton 标准：T=2、``alpha=1``。"""

    temperature: float = 2.0
    kd_weight: float = 1.0
    #: 是否同时把教师 top-1 的错误也当负样本（关闭时只做软分布 KL）。
    label_smoothing: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return dict(temperature=self.temperature, kd_weight=self.kd_weight,
                    label_smoothing=self.label_smoothing)


def _pairs(preset: str, seq_len: Optional[int], corpus_root: Any,
           token_budget: int) -> Tuple[Any, Any, Any, Any, int, int]:
    """构造学生配置、教师配置、训练/验证窗口源。口径与 ``equal_budget`` 一致。"""
    from simplcore.core.eval.equal_budget import (
        SyntheticWindowSource, TSConfig, WindowStream, match_ts_layers,
        open_window_source, _default_sc_cfg, ts_non_embedding_params)
    from simplcore.core.scaling import non_embedding_params as sc_nep

    _ = WindowStream, ts_non_embedding_params  # 显式说明：训练流在下面单独建
    sc_cfg = _default_sc_cfg(preset)
    sc_non_emb = int(sc_nep(sc_cfg))
    ts_dim = max(sc_cfg.dim, 16)
    ts_ffn = int(sc_cfg.ffn_hidden or sc_cfg.ffn_ratio * sc_cfg.dim)
    ts_layers, ts_non_emb = match_ts_layers(sc_non_emb, ts_dim, ts_ffn,
                                            sc_cfg.num_layers)

    if seq_len is None:
        seq_len = 64 if preset == "smoke" else 512

    if corpus_root is not None:
        src = open_window_source(corpus_root, "train",
                                 max_windows=max(64, token_budget // max(seq_len - 1, 1) * 2))
        eval_src = open_window_source(corpus_root, "val")
        if src.seq_len < seq_len:
            raise ValueError(f"corpus seq_len {src.seq_len} < requested {seq_len}")
        seq_len = src.seq_len
        vocab = src.vocab_size
        sc_cfg.vocab_size = vocab
        sc_cfg.validate()
    else:
        n_win = max(64, (token_budget // max(seq_len - 1, 1)) * 4 + 32)
        src = SyntheticWindowSource(vocab_size=sc_cfg.vocab_size, seq_len=seq_len,
                                    n_windows=n_win, seed=20261111)
        eval_src = SyntheticWindowSource(
            vocab_size=sc_cfg.vocab_size, seq_len=seq_len,
            n_windows=max(64, 8 * 8), seed=20261112, transition_seed=20261111)
        vocab = sc_cfg.vocab_size

    ts_cfg = TSConfig(vocab_size=vocab, dim=ts_dim, num_layers=ts_layers,
                      ffn_hidden=ts_ffn, num_heads=max(1, ts_dim // 32))
    return sc_cfg, ts_cfg, src, eval_src, seq_len, vocab


def _optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999), eps=1e-8)


def _lr_at(step: int, total_steps: int, lr: float, warmup: int) -> float:
    warm = min(warmup, max(1, total_steps // 10))
    if step < warm:
        return lr * (step + 1) / warm
    t = (step - warm) / max(total_steps - warm, 1)
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0))))


def _train_student_ce(model: nn.Module, source: Any, eval_source: Any, *,
                      token_budget: int, seq_len: int, seed: int, lr: float,
                      batch_size: int, eval_windows: int,
                      eval_every_tokens: int) -> Dict[str, Any]:
    """纯硬标签 CE 训练（与学生 KD 臂共用同一批次与同一超参）。"""
    from simplcore.core.eval.equal_budget import WindowStream

    torch.manual_seed(seed)
    stream = WindowStream(source.n_windows, seed=seed)
    tokens_per_step = batch_size * (seq_len - 1)
    total_steps = max(1, token_budget // tokens_per_step)
    opt = _optimizer(model, lr, 0.1)
    ev_idx = list(range(min(eval_windows, eval_source.n_windows)))
    evb = eval_source.batch(ev_idx)
    evx, evy = evb[:, :-1], evb[:, 1:]

    def evaluate() -> float:
        model.eval()
        with torch.no_grad():
            _, loss = model(evx, evy)
        model.train()
        return float(loss)

    best = evaluate()
    curve: List[Tuple[int, float]] = [(0, best)]
    tokens_seen = 0
    t0 = time.time()
    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, total_steps, lr, 20)
        batch = source.batch(stream.take(batch_size))
        x, y = batch[:, :-1], batch[:, 1:]
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_seen += tokens_per_step
        if tokens_seen >= eval_every_tokens or step == total_steps - 1:
            vl = evaluate()
            curve.append((tokens_seen, vl))
            best = min(best, vl)
    return {"arm": "S-ce", "best_val_loss": best, "final_val_loss": curve[-1][1],
            "tokens_trained": tokens_seen, "steps": total_steps,
            "wall_seconds": time.time() - t0, "loss_curve": curve}


def _train_student_kd(model: nn.Module, teacher: nn.Module, source: Any,
                      eval_source: Any, *, recipe: DistillRecipe,
                      token_budget: int, seq_len: int, seed: int, lr: float,
                      batch_size: int, eval_windows: int,
                      eval_every_tokens: int) -> Dict[str, Any]:
    """CE + 温度缩放 KL。教师冻结（``eval()`` + ``no_grad``），永不更新。"""
    from simplcore.core.eval.equal_budget import WindowStream

    torch.manual_seed(seed)
    stream = WindowStream(source.n_windows, seed=seed)
    tokens_per_step = batch_size * (seq_len - 1)
    total_steps = max(1, token_budget // tokens_per_step)
    opt = _optimizer(model, lr, 0.1)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    ev_idx = list(range(min(eval_windows, eval_source.n_windows)))
    evb = eval_source.batch(ev_idx)
    evx, evy = evb[:, :-1], evb[:, 1:]

    def evaluate() -> float:
        model.eval()
        with torch.no_grad():
            _, loss = model(evx, evy)
        model.train()
        return float(loss)

    T = float(recipe.temperature)
    best = evaluate()
    curve: List[Tuple[int, float]] = [(0, best)]
    tokens_seen = 0
    t0 = time.time()
    for step in range(total_steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, total_steps, lr, 20)
        batch = source.batch(stream.take(batch_size))
        x, y = batch[:, :-1], batch[:, 1:]
        logits, ce = model(x, y)
        with torch.no_grad():
            t_logits, _ = teacher(x)
        flat_s = logits.reshape(-1, logits.size(-1))
        flat_t = t_logits.reshape(-1, t_logits.size(-1))
        kd = F.kl_div(F.log_softmax(flat_s / T, dim=-1),
                      F.softmax(flat_t / T, dim=-1),
                      reduction="batchmean") * (T * T)
        loss = ce + recipe.kd_weight * kd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_seen += tokens_per_step
        if tokens_seen >= eval_every_tokens or step == total_steps - 1:
            vl = evaluate()
            curve.append((tokens_seen, vl))
            best = min(best, vl)
    return {"arm": "S-kd", "best_val_loss": best, "final_val_loss": curve[-1][1],
            "tokens_trained": tokens_seen, "steps": total_steps,
            "wall_seconds": time.time() - t0, "loss_curve": curve,
            "kd_final_ce": float(ce), "kd_final_kd": float(kd)}


def _report_like(preset: str, seed: int, paired: Dict[str, Any],
                 tokens_sc: int, tokens_ts: int, wall_sc: float, wall_ts: float,
                 param_dev: float) -> Dict[str, Any]:
    """拼一份最小 ``equal_budget`` 形状的报告，交给 :func:`protocol.judge`。"""
    return {
        "mode": "equal_token",
        "preset": preset,
        "baseline": "transformer",
        "seed": seed,
        "gates": {
            "X-equal-budget": {"passed": tokens_sc == tokens_ts},
            "X-param-budget": {"actual_deviation": param_dev},
        },
        "budget": {
            "simplcore": {"tokens_trained": tokens_sc, "wall_seconds": wall_sc},
            "transformer": {"tokens_trained": tokens_ts, "wall_seconds": wall_ts},
        },
        "paired": paired,
    }


def run_distill(*, preset: str = "smoke", token_budget: int = 64000,
                seq_len: Optional[int] = None, corpus_root: Any = None,
                seed: int = 1234, lr: float = 1e-3, batch_size: int = 8,
                eval_windows: int = 16, eval_every_tokens: int = 32000,
                recipe: Optional[DistillRecipe] = None,
                out_path: Any = None,
                criterion: Optional[protocol.ParityCriterion] = None
                ) -> Dict[str, Any]:
    """跑 T-teacher / S-ce / S-kd 三臂，返回含裁决与纯度证据的报告。"""
    from simplcore.core.arch.purity import assert_attention_free, assert_pure_config
    from simplcore.core.eval.equal_budget import (
        TransformerBaseline, paired_eval, train_arm, ts_non_embedding_params)
    from simplcore.core.model.model import SimplCoreModel
    from simplcore.core.scaling import non_embedding_params as sc_nep

    recipe = recipe or DistillRecipe()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc_cfg, ts_cfg, src, eval_src, seq_len, vocab = _pairs(
        preset, seq_len, corpus_root, token_budget)
    sc_non_emb = int(sc_nep(sc_cfg))
    ts_non_emb = int(ts_non_embedding_params(ts_cfg.num_layers, ts_cfg.dim,
                                             ts_cfg.ffn_hidden))
    param_dev = abs(ts_non_emb - sc_non_emb) / max(sc_non_emb, 1)

    # ---- 教师 ----------------------------------------------------------
    torch.manual_seed(seed + 1)
    teacher = TransformerBaseline(ts_cfg).to(dev)
    t_res = train_arm("T-teacher", teacher, src, token_budget, seq_len,
                      eval_source=eval_src, seed=seed, lr=lr,
                      batch_size=batch_size, eval_every_tokens=eval_every_tokens)
    if t_res.state_dict is not None:
        teacher.load_state_dict(t_res.state_dict)

    # ---- 学生（两臂同初始化，唯一差异是 KD 项）--------------------------
    def new_student() -> Any:
        torch.manual_seed(seed)
        cfg = type(sc_cfg)(**sc_cfg.to_dict())
        cfg.vocab_size = vocab
        cfg.validate()
        assert_pure_config(cfg)
        model = SimplCoreModel(cfg).to(dev)
        assert_attention_free(model)
        return model

    ce_student = new_student()
    s_ce = _train_student_ce(ce_student, src, eval_src, token_budget=token_budget,
                             seq_len=seq_len, seed=seed, lr=lr,
                             batch_size=batch_size, eval_windows=eval_windows,
                             eval_every_tokens=eval_every_tokens)

    torch.manual_seed(seed)      # 与 S-ce 完全同初始化
    kd_student = new_student()
    s_kd = _train_student_kd(kd_student, teacher, src, eval_src, recipe=recipe,
                              token_budget=token_budget, seq_len=seq_len,
                              seed=seed, lr=lr, batch_size=batch_size,
                              eval_windows=eval_windows,
                              eval_every_tokens=eval_every_tokens)

    # ---- 配对评估（同一批验证窗逐窗配对）--------------------------------
    paired_ce = paired_eval(ce_student, teacher, eval_src,
                            n_windows=max(16, eval_windows), seed=seed + 9,
                            baseline_name="transformer")
    paired_kd = paired_eval(kd_student, teacher, eval_src,
                            n_windows=max(16, eval_windows), seed=seed + 9,
                            baseline_name="transformer")

    purity = {
        "attention_free": True,
        "asserted": ["assert_pure_config", "assert_attention_free"],
        "student_mixer": getattr(sc_cfg, "mixer", "sgc"),
        "teacher_is_eval_only_baseline": True,
        "teacher_params": int(sum(p.numel() for p in teacher.parameters())),
        "student_params": int(sum(p.numel() for p in kd_student.parameters())),
    }

    report_like = _report_like(
        preset, seed, paired_kd,
        tokens_sc=int(s_kd["tokens_trained"]), tokens_ts=int(t_res.tokens_trained),
        wall_sc=float(s_kd["wall_seconds"]), wall_ts=float(t_res.wall_seconds),
        param_dev=float(param_dev))
    verdict_kd = protocol.judge(report_like, criterion=criterion, purity=purity)
    report_like_ce = _report_like(
        preset, seed, paired_ce,
        tokens_sc=int(s_ce["tokens_trained"]), tokens_ts=int(t_res.tokens_trained),
        wall_sc=float(s_ce["wall_seconds"]), wall_ts=float(t_res.wall_seconds),
        param_dev=float(param_dev))
    verdict_ce = protocol.judge(report_like_ce, criterion=criterion, purity=purity)

    result = {
        "protocol": "X-sgc-parity-distill",
        "preset": preset,
        "seed": seed,
        "seq_len": int(seq_len),
        "vocab_size": int(vocab),
        "recipe": recipe.to_dict(),
        "param_alignment": {"sc_non_embedding": sc_non_emb,
                            "ts_non_embedding": ts_non_emb,
                            "deviation": float(param_dev)},
        "teacher": {"best_val_loss": t_res.best_val_loss,
                    "tokens_trained": int(t_res.tokens_trained),
                    "wall_seconds": float(t_res.wall_seconds)},
        "students": {"ce": s_ce, "kd": s_kd},
        "paired": {"ce_vs_teacher": paired_ce, "kd_vs_teacher": paired_kd},
        "verdict": {"kd": verdict_kd, "ce": verdict_ce},
        "purity": purity,
        "delta": {
            "kd_minus_ce_best_val_loss": (s_kd["best_val_loss"] - s_ce["best_val_loss"]),
            "kd_minus_ce_ppl_ratio": (paired_kd["ppl_ratio_sc_over_baseline"]
                                      - paired_ce["ppl_ratio_sc_over_baseline"]),
        },
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                     encoding="utf-8")
    return result
