#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BPE 真实语料 × 仓库原生三臂 × 端到端梯度真训（手册 §8/§10/§13 落地）。

依据《SimplCore 端到端真训：完全执行与开发手册》开发：
把手册验证有效的「现学 BPE 词表 + 端到端梯度真训 + 5-seed 预注册扩展」
变成仓库一等可复跑协议。不改主干源码、不改主干默认行为：直接复用
``production_train_bench`` 的 ``train_arm`` / ``eval_bpc`` / ``make_params`` /
``Adam`` / ``bootstrap_ci``，只把 ``Corpus`` 换成 ``bpe_corpus.BPECorpus``。

**口径声明（不得冲抵）**：本脚本的臂是仓库 ``production_train_bench`` 原生臂，
与手册实验台 ``sgc_hash_native``/``bpe_e2e`` 的臂实现**不是同一份代码**；
本轮读数是新档，手册 §12 的 13 档矩阵另作台账登记，互不冒充。
与轴 6/7 的 char V=62 公平仲裁、§1.1 冻结+ridge 机制对照各自成立。

    python3 scripts/e2e_bpe_train.py --check
    python3 scripts/e2e_bpe_train.py --gradcheck
    python3 scripts/e2e_bpe_train.py --smoke
    python3 scripts/e2e_bpe_train.py --bpe-V 1024 --steps 400 --arms sgc,mamba
"""
from __future__ import annotations
import argparse, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
from np_autograd import Tensor, cross_entropy, finite_diff_gradcheck
from bpe_corpus import BPECorpus

ARMS = ("sgc", "mamba", "transformer")        # 串联顺序，不得改
DEFAULT = dict(bpe_V=1024, d=32, n_layers=1, seq=64, batch=8, steps=400,
               lr=3e-3, warmup=10, b1=0.9, b2=0.999, eps=1e-8,
               seeds=(0, 1, 2), n_eval=24, eval_len=64,
               grad_clip=1.0, log_every=50)
CI_SEED = 20261217


def cfg_from(a):
    return dict(DEFAULT, bpe_V=a.bpe_V, d=a.d, n_layers=a.n_layers,
                seq=a.seq, batch=a.batch, steps=a.steps, lr=a.lr,
                warmup=a.warmup, seeds=tuple(int(s) for s in a.seeds.split(",")),
                n_eval=a.n_eval, eval_len=a.eval_len,
                log_every=min(DEFAULT["log_every"], max(1, a.steps // 4)))


def param_ledger(P, V, d):
    return dict(embed=int(P["E"].data.size),
                non_embed=int(sum(v.data.size for k, v in P.items() if k != "E")),
                total=int(sum(v.data.size for v in P.values())))


def state_bytes(cfg):
    """手册 §13.3：建模台关表 = (2·M·d + K·d + 4·d)·4，与 L 无关。"""
    M, K, d = 8, 4, cfg["d"]
    return dict(sgc=(2 * M * d + K * d + 4 * d) * 4,
                mamba=M * d * 4,
                transformer=cfg["seq"] ** 2 * 4,
                note="sgc/mamba 与 L 无关；transformer 随 seq 二次（RoPE 表）")


def paired(ws_sgc, ws_base):
    d = np.array(ws_sgc) - np.array(ws_base)
    lo, hi = ptb.bootstrap_ci(d, n=4000, seed=CI_SEED)
    return dict(mean_diff=float(d.mean()), ci95=[float(lo), float(hi)],
                wins=int((d < 0).sum()), windows=int(len(d)))


def run(cfg, arms, corpus_path, out, smoke=False):
    c = BPECorpus(ROOT / corpus_path, cfg["bpe_V"])
    t0 = time.time()
    wins = {}
    curves = {}
    for arm in arms:
        assert arm in ARMS, arm
        w, cu = [], []
        for seed in cfg["seeds"]:
            P, curve = ptb.train_arm(arm, c, cfg, seed)
            bpc, per = ptb.eval_bpc(P, arm, c, cfg, seed=12345 + seed * 100)
            w.append(float(bpc)); cu.extend(curve)
            for i, x in enumerate(per):
                wins.setdefault((arm, seed), []).append(float(x))
        curves[arm] = cu
        print(f"  {arm}: mean bpc {np.mean(w):.4f}", flush=True)
    # 逐 seed 逐窗对齐配对（不跨 seed 混配）
    res = {}
    for base in arms:
        if base == "sgc": continue
        diffs = []
        for seed in cfg["seeds"]:
            diffs.extend(np.array(wins[("sgc", seed)]) -
                         np.array(wins[(base, seed)]))
        lo, hi = ptb.bootstrap_ci(np.array(diffs), n=4000, seed=CI_SEED)
        res[f"sgc_vs_{base}"] = dict(mean_diff=float(np.mean(diffs)),
                                      ci95=[float(lo), float(hi)],
                                      wins=int((np.array(diffs) < 0).sum()),
                                      windows=int(len(diffs)))
    P = ptb.make_params(c.V, cfg["d"], cfg["n_layers"], 0)
    d = dict(generated_by="scripts/e2e_bpe_train.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             corpus=dict(path=corpus_path, sha=c.sha, chars_per_token=c.chars_per_token,
                         vocab=c.V, tokens=int(len(c.train) + len(c.val)),
                         bpe_algorithm="现学 BPE，非空白/空白块交替、块内最高频相邻对合并、无 UNK"),
             contract=dict(cfg), arms=list(arms), arm_order=list(ARMS),
             param_ledger=param_ledger(P, c.V, cfg["d"]),
             state_bytes=state_bytes(cfg),
             mean_bpc={arm: float(np.mean([np.mean(wins[(arm, s)])
                                           for s in cfg["seeds"]])) for arm in arms},
             paired=res, curves=curves,
             elapsed_s=round(time.time() - t0, 2),
             smoke=bool(smoke),
             status="UNUSED_DIRECTION",
             note="用户判定 '这个方向是错误的，仍然不会'；本脚本及 bpe_corpus.py "
                  "仅作未采用方向留痕，不进主表、不用于任何超越宣称；"
                  "后续攻坚改走 SGC 内部杠杆（longctx_lm_bench.py）。",
             boundaries=["本脚本臂为仓库 production_train_bench 原生实现，"
                         "与手册实验台 sgc_hash_native/bpe_e2e 不是同一份代码；"
                         "读数为本轮新档，不冒充手册 §12 台账",
                         "与轴 6/7 char V=62 公平仲裁、§1.1 冻结+ridge 机制对照"
                         "各自成立、不得冲抵",
                         "tiny 规模（最大 V=1536 / d=64 / 1 层 / 400 步），"
                         "350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白，§9 不撤销",
                         "CI95 上界 < 0 才算赢，下界 > 0 算输，跨 0 记平；"
                         "bootstrap_ci seed 固定 20261217"])
    Path(out).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== paired ===", res, flush=True)
    print(f"-> {out} ({d['elapsed_s']}s)", flush=True)
    return d


def check():
    c = BPECorpus(ROOT / "corpus.txt", 256)
    assert c.V == 256 and c.sha == "5b845410a64ff553"
    assert abs(c.chars_per_token - 1.582) < 0.002
    cfg = dict(DEFAULT)
    P = ptb.make_params(c.V, cfg["d"], cfg["n_layers"], 0)
    led = param_ledger(P, c.V, cfg["d"])
    assert led["embed"] == 256 * 32 and led["non_embed"] == 4112, led
    assert state_bytes(cfg)["sgc"] == 3072
    assert ARMS == ("sgc", "mamba", "transformer") and CI_SEED == 20261217
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    assert "def train_arm(" in src and "def eval_bpc(" in src
    print("e2e_bpe_train check PASS (BPE 词表 / 参数账 4112 / 状态 3072 B / 串联顺序 / CI seed)")


def gradcheck():
    cfg = dict(DEFAULT, seq=16, batch=2, n_eval=4, eval_len=16, steps=5)
    c = BPECorpus(ROOT / "corpus.txt", 256)
    P = ptb.make_params(c.V, cfg["d"], cfg["n_layers"], 0)
    tok, tgt = c.batch(np.random.default_rng(3), cfg["seq"], cfg["batch"])
    params = [v for v in P.values()]
    worst = finite_diff_gradcheck(
        lambda: ptb.ARM_FN["sgc"](P, tok, cfg), params,
        lambda o: cross_entropy(o, tgt), n=8)
    print("e2e_bpe_train gradcheck worst rel err", worst)
    assert worst < 1e-4, worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--bpe-V", type=int, default=DEFAULT["bpe_V"], dest="bpe_V")
    ap.add_argument("--d", type=int, default=DEFAULT["d"])
    ap.add_argument("--n-layers", type=int, default=DEFAULT["n_layers"], dest="n_layers")
    ap.add_argument("--seq", type=int, default=DEFAULT["seq"])
    ap.add_argument("--batch", type=int, default=DEFAULT["batch"])
    ap.add_argument("--steps", type=int, default=DEFAULT["steps"])
    ap.add_argument("--lr", type=float, default=DEFAULT["lr"])
    ap.add_argument("--warmup", type=int, default=DEFAULT["warmup"])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-eval", type=int, default=DEFAULT["n_eval"],
                    dest="n_eval")
    ap.add_argument("--eval-len", type=int, default=DEFAULT["eval_len"],
                    dest="eval_len")
    ap.add_argument("--arms", default="sgc,mamba")
    ap.add_argument("--corpus", default="corpus.txt")
    ap.add_argument("--out", default="docs/E2E_BPE_RUN.json")
    a = ap.parse_args()
    if a.check: return check()
    if a.gradcheck: return gradcheck()
    arms = [x for x in a.arms.split(",") if x]
    cfg = cfg_from(a)
    if a.smoke:
        cfg.update(dict(bpe_V=256, steps=120, seeds=(0,), n_eval=12, log_every=30))
        arms = ["sgc", "mamba"]
        a.out = "docs/E2E_BPE_SMOKE.json"
    assert all(x in ARMS for x in arms)
    assert [x for x in ARMS if x in arms] == arms, "串联顺序必须是 sgc -> mamba -> transformer"
    run(cfg, arms, a.corpus, str(ROOT / a.out) if not a.out.startswith("/") else a.out,
        smoke=a.smoke)


if __name__ == "__main__":
    main()
