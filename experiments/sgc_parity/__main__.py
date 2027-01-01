# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""命令行入口：``python -m experiments.sgc_parity <rung|ladder|distill>``。

用法::

    # 只跑一档（默认 smoke 预设、12k token，CPU 可跑）
    python -m experiments.sgc_parity rung --name L0-native

    # 按阶梯顺序跑到第一次不达标为止
    python -m experiments.sgc_parity ladder --preset small --tokens 20000000

    # 蒸馏：attention 教师 → 纯 SGC 学生
    python -m experiments.sgc_parity distill --preset smoke --tokens 32000
"""
from __future__ import annotations

import argparse
import json
from typing import List, Optional, Sequence

from . import distill, ladder, protocol


def _common(p: argparse.ArgumentParser, *, default_tokens: int) -> None:
    p.add_argument("--preset", default="smoke", choices=("smoke", "small", "1b"))
    p.add_argument("--mode", default="equal_token",
                   choices=("equal_token", "equal_flops"))
    p.add_argument("--tokens", type=int, default=default_tokens,
                   help="SimplCore 臂 token 预算")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--corpus", default=None,
                   help="真实语料目录（含 index.json）；缺省用合成窗口流")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out-dir", default="runs/sgc_parity")
    p.add_argument("--ledger", default="runs/sgc_parity/ledger.jsonl")
    p.add_argument("--ppl-tolerance", type=float, default=1.02,
                   help="追平判据：ppl 比上限")
    p.add_argument("--min-throughput-ratio", type=float, default=0.90,
                   help="追平判据：SGC 吞吐下限（相对基线）。CPU/小 dim 上 FFT "
                        "常数开销占主导，改这个必须写进报告理由")
    p.add_argument("--dry-run", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="experiments.sgc_parity",
                                description="纯 SGC 追平 attention 的实验入口")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rung", help="跑单档")
    r.add_argument("--name", required=True)
    _common(r, default_tokens=12000)

    l = sub.add_parser("ladder", help="按阶梯顺序跑")
    l.add_argument("--rungs", default=None,
                   help="逗号分隔的档位名；缺省=全部，按序")
    _common(l, default_tokens=12000)

    d = sub.add_parser("distill", help="attention 教师 → 纯 SGC 学生")
    d.add_argument("--temperature", type=float, default=2.0)
    d.add_argument("--kd-weight", type=float, default=1.0)
    _common(d, default_tokens=32000)
    return p


def _criterion(args: argparse.Namespace) -> protocol.ParityCriterion:
    return protocol.ParityCriterion(ppl_ratio_max=args.ppl_tolerance,
                                    min_throughput_ratio=args.min_throughput_ratio)


def _print_verdict(tag: str, verdict: dict) -> None:
    m = verdict["metrics"]
    print(f"[{tag}] verdict={verdict['verdict']}")
    if m.get("ppl_ratio") is not None:
        print(f"  ppl sc={m['ppl_sc']:.4f} ts={m['ppl_ts']:.4f} "
              f"ratio={m['ppl_ratio']:.4f} (上限 {verdict['criterion']['ppl_ratio_max']})")
    if m.get("ci95_diff") is not None:
        print(f"  paired logloss diff sc-ts={m['mean_logloss_diff_sc_minus_ts']:+.4f} "
              f"ci95={m['ci95_diff']}  wins={m['sc_wins']}/{m['paired_windows']}")
    if m.get("throughput_ratio_sc_over_ts") is not None:
        print(f"  throughput sc/ts={m['throughput_ratio_sc_over_ts']:.3f}")
    for reason in verdict["reasons"]:
        print(f"  - {reason}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    crit = _criterion(args)
    common = dict(preset=args.preset, mode=args.mode, token_budget=args.tokens,
                  seq_len=args.seq_len, corpus_root=args.corpus, seed=args.seed,
                  lr=args.lr, out_dir=args.out_dir, ledger_path=args.ledger,
                  criterion=crit)

    if args.cmd == "rung":
        rec = ladder.run_rung(ladder.rungs_by_name([args.name])[0],
                              dry_run=args.dry_run, **common)
        _print_verdict(rec["rung"], rec["verdict"])
        print(f"  record: {args.out_dir}/{rec['rung']}.json")
        return 0

    if args.cmd == "ladder":
        names: Optional[List[str]] = (
            [s.strip() for s in args.rungs.split(",") if s.strip()]
            if args.rungs else None)
        records = ladder.run_ladder(names=names, dry_run=args.dry_run, **common)
        for rec in records:
            _print_verdict(rec["rung"], rec["verdict"])
        stopped = len(records) < len(ladder.rungs_by_name(names))
        print(f"\n{len(records)} 档完成；"
              f"{'在第一个未达标档停下' if stopped else '全部档通过'}")
        print(f"ledger: {args.ledger}")
        return 0

    res = distill.run_distill(
        preset=args.preset, token_budget=args.tokens, seq_len=args.seq_len,
        corpus_root=args.corpus, seed=args.seed, lr=args.lr,
        recipe=distill.DistillRecipe(temperature=args.temperature,
                                     kd_weight=args.kd_weight),
        out_path=f"{args.out_dir}/distill.json", criterion=crit)
    _print_verdict("S-kd", res["verdict"]["kd"])
    _print_verdict("S-ce", res["verdict"]["ce"])
    d = res["delta"]
    print(f"\nKD 相对 CE：Δbest_val_loss={d['kd_minus_ce_best_val_loss']:+.4f} "
          f"Δppl_ratio={d['kd_minus_ce_ppl_ratio']:+.4f}")
    print(f"teacher ppl_ratio vs teacher=1.0；学生纯度="
          f"{res['purity']['attention_free']}（{res['purity']['student_mixer']}）")
    print(f"report: {args.out_dir}/distill.json")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
