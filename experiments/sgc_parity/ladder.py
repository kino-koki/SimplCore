# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""纯度安全杠杆阶梯 —— "追平 attention"只允许按这个顺序加东西。

设计原则
--------
1. **单变量**：每一档只相对上一档改一个开关，其余全部冻结。否则事后没人
   说得清收益来自选择门还是来自 FFT 核归一。
2. **纯度安全**：所有档位都在 :mod:`simplcore.core.model.config` 的白名单内，
   全部经 :func:`simplcore.core.arch.purity.assert_pure_config` 与
   :func:`~simplcore.core.arch.purity.assert_attention_free` 实例级复核。
   任何需要 attention 的"提升"直接不进阶梯——那是另一个分支的事。
3. **账本化**：每档跑完落一份 JSON + 一行 JSONL，含 override、config hash、
   git commit、判据裁决。没进账本的数字不算证据。

阶梯本身（L0 → L6）都在同一个 ``decay_max`` 上做，避免"顺手把上下文拉长"
把差距藏进预算差里；真正的长上下文对照必须换 ``decay_max`` 并单独记账。

**收敛注记（2026-12-16）**：L2–L6 用到的 ``sgc_path_gate`` / ``sgc-r`` /
``sgc-bind`` 已被证伪并移出主干（归一化路由轴 uniform-solution collapse、
A 类零增益；softmax 定容槽属 attention 系）。这些档位定义**逐字保留**在
``RETIRED_RUNGS`` 作证据链，但不再可构造：``config.validate`` /
``registry.get_mixer_spec`` 会明确抛错。``RUNGS`` 只保留当前主干能跑的
L0 / L1；``run_rung`` 遇到退役档会在纯度取证阶段直接失败，不会静默忽略。
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import protocol

__all__ = ["Rung", "RUNGS", "RETIRED_RUNGS", "rungs_by_name",
           "student_purity", "run_rung", "run_ladder", "append_ledger"]


@dataclass(frozen=True)
class Rung:
    name: str
    hypothesis: str
    overrides: Dict[str, Any] = field(default_factory=dict)


#: 单变量阶梯（历史全表，L0 原生 SGC → L6 纯度内最强形态）。
#: L2–L6 已退役，定义逐字保留作证据链；见文件头收敛注记。
_LADDER_HISTORY: Sequence[Rung] = (
    Rung(
        "L0-native",
        "原生 SGC：logfreq 初始网格 + sigmoid 极点 + 无核归一。作为全部对照的零点。",
        {},
    ),
    Rung(
        "L1-kernel-norm",
        "读出处按无限长 L2 能量归一回读系数后，注入幅度不再随序列长度漂移。"
        "零新增参数，FFT/IIR 对偶不变。",
        {"sgc_kernel_norm": "analytic_l2"},
    ),
    Rung(
        "L2-path-gate",
        "三路（长程/局部/瞬时）softmax 路径门：让模型自己决定这个 token"
        "该看多远，而不是固定相加。逐位置因果、并行与流式逐位一致。",
        {"sgc_kernel_norm": "analytic_l2", "sgc_path_gate": True},
    ),
    Rung(
        "L3-inst-nonlin",
        "瞬时项改 feed·SiLU(u)：给内容寻址一个非线性入口"
        "（静态 LTI 在真实语料上的内容寻址赤字就在这里）。",
        {"sgc_kernel_norm": "analytic_l2", "sgc_path_gate": True,
         "sgc_inst_nonlin": True},
    ),
    Rung(
        "L4-logspace",
        "极点参数化换成 logspace：长记忆可以到 1e-8 量级的 1-ρ，"
        "为后面拉长衰减窗口做准备（本档仍不拉长 decay_max）。",
        {"sgc_kernel_norm": "analytic_l2", "sgc_path_gate": True,
         "sgc_inst_nonlin": True, "sgc_rho_param": "logspace"},
    ),
    Rung(
        "L5-route",
        "谱专家路由（sgc-r）：M 个振荡基按频率分组、逐 token top-k 选择注入组。"
        "是 MoE 路由，没有 token↔token 打分；O(1) 状态与 sgc 逐字节相同。",
        {"sgc_kernel_norm": "analytic_l2", "sgc_path_gate": True,
         "sgc_inst_nonlin": True, "sgc_rho_param": "logspace",
         "mixer": "sgc-r", "sgc_route_groups": 4, "sgc_route_topk": 2},
    ),
    Rung(
        "L6-bind",
        "定容绑定记忆（sgc-bind）：给「记住哪个键对应哪个值」一条 O(S·D) 的"
        "硬 FIFO 通路。这一步才是长程检索类任务的主战场。"
        "注：sgc-bind 不支持 logspace 极点参数化（config.validate 直接拒绝），"
        "本档退回 sigmoid —— 相对 L5 同时换了 mixer 与极点参数化，"
        "所以 L6 只与 L0 做独立对照，不与 L5 做逐位归因。",
        {"sgc_kernel_norm": "analytic_l2", "sgc_path_gate": True,
         "sgc_inst_nonlin": True, "mixer": "sgc-bind"},
    ),
)

#: 当前主干可构造的档位（不碰任何退役旋钮）。
RUNGS: Sequence[Rung] = tuple(r for r in _LADDER_HISTORY
                              if r.name in ("L0-native", "L1-kernel-norm"))
#: 已证伪/已下线档位，保留定义与假设文本，仅供回溯与拒绝测试使用。
RETIRED_RUNGS: Sequence[Rung] = tuple(r for r in _LADDER_HISTORY
                                      if r not in RUNGS)


def rungs_by_name(names: Optional[Sequence[str]] = None) -> List[Rung]:
    if not names:
        return list(RUNGS)
    table = {r.name: r for r in RUNGS}
    unknown = [n for n in names if n not in table]
    if unknown:
        retired = [n for n in unknown
                   if n in {r.name for r in RETIRED_RUNGS}]
        hint = ("；这些档位已退役，见 RETIRED_RUNGS 与 "
                "atlas/legacy_mixers/README.md" if retired else "")
        raise ValueError(f"unknown rung(s) {unknown}; available: "
                         f"{sorted(table)}{hint}")
    return [table[n] for n in names]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001 — 非 git 环境（打包分发）不应阻断实验
        return "unknown"


def student_purity(preset: str, overrides: Optional[Dict[str, Any]] = None,
                   seq_len: Optional[int] = None) -> Dict[str, Any]:
    """构造与对照 harness **完全相同**的学生配置，并做实例级纯度取证。

    这里刻意复用 ``equal_budget._default_sc_cfg``：预设口径只有一处真源，
    否则"判据说纯、跑的不是那个模型"就是自欺。
    """
    from simplcore.core.arch.purity import assert_attention_free, assert_pure_config
    from simplcore.core.eval.equal_budget import _default_sc_cfg
    from simplcore.core.model.model import SimplCoreModel

    cfg = _default_sc_cfg(preset, **(overrides or {}))
    if getattr(cfg, "mixer", "sgc") == "sgc-bind":
        cfg.sgc_bind_slots = max(cfg.sgc_bind_slots, 2 * (seq_len or 64))
    assert_pure_config(cfg)
    model = SimplCoreModel(cfg)
    assert_attention_free(model)
    cfg_hash = _sha(json.dumps(cfg.to_dict(), sort_keys=True, default=str))
    return {
        "attention_free": True,
        "asserted": ["assert_pure_config", "assert_attention_free"],
        "mixer": getattr(cfg, "mixer", "sgc"),
        "config_hash": cfg_hash,
        "params": int(sum(p.numel() for p in model.parameters())),
        "overrides": dict(overrides or {}),
    }


def append_ledger(ledger_path: str | Path, row: Dict[str, Any]) -> None:
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_rung(rung: Rung, *, preset: str = "smoke", mode: str = "equal_token",
             token_budget: int = 64000, seq_len: Optional[int] = None,
             corpus_root: Any = None, seed: int = 1234, lr: float = 1e-3,
             out_dir: str | Path = "runs/sgc_parity",
             ledger_path: str | Path = "runs/sgc_parity/ledger.jsonl",
             criterion: Optional[protocol.ParityCriterion] = None,
             dry_run: bool = False) -> Dict[str, Any]:
    """跑一档，裁决，落账。返回含 ``report`` / ``verdict`` 的完整记录。"""
    from simplcore.core.eval.equal_budget import run_comparison

    purity = student_purity(preset, rung.overrides, seq_len)
    report = run_comparison(
        preset=preset, mode=mode, baseline="transformer",
        token_budget=token_budget, seq_len=seq_len, corpus_root=corpus_root,
        seed=seed, lr=lr, sc_overrides=rung.overrides, dry_run=dry_run)
    verdict = protocol.judge(report, criterion=criterion, purity=purity)

    record = {
        "rung": rung.name,
        "hypothesis": rung.hypothesis,
        "overrides": dict(rung.overrides),
        "preset": preset,
        "mode": mode,
        "token_budget": int(token_budget),
        "seed": seed,
        "dry_run": bool(dry_run),
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purity": purity,
        "verdict": verdict,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{rung.name}.json").write_text(
        json.dumps({"record": record, "report": report}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    append_ledger(ledger_path, {
        "rung": rung.name, "verdict": verdict["verdict"],
        "ppl_ratio": verdict["metrics"]["ppl_ratio"],
        "logloss_diff": verdict["metrics"]["mean_logloss_diff_sc_minus_ts"],
        "ci95_diff": verdict["metrics"]["ci95_diff"],
        "tokens": verdict["metrics"]["tokens_sc"],
        "config_hash": purity["config_hash"],
        "git_commit": record["git_commit"],
        "preset": preset, "seed": seed, "mode": mode,
        "created_utc": record["created_utc"],
    })
    return record


def run_ladder(*, names: Optional[Sequence[str]] = None, **kwargs: Any) -> List[Dict[str, Any]]:
    """按顺序跑多档；任一档不是 ``parity`` 就停在该档并返回已有记录。"""
    records: List[Dict[str, Any]] = []
    for rung in rungs_by_name(names):
        rec = run_rung(rung, **kwargs)
        records.append(rec)
        if rec["verdict"]["verdict"] != "parity":
            break
    return records
