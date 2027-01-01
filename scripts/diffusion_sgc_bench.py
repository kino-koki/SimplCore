#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""扩散-SGC 实验台（纯 numpy，冻结混合器 + 闭式 ridge 读出头的机制对照）。

对应预注册 docs/SGC_DIFFUSION_PREREG.md，三台各自成立、不互相冲抵：

  --bench assoc   台 B 语义联想召回（主判据，复用 v2 语料与配对 bootstrap 口径）
  --bench real    台 A 真实语料建模 + 长度外推（复用 real_corpus_sgc_bench 口径）
  --bench search  任务相关旋钮单变量扫，失败配置全登记（不挑好看的档）

不是端到端梯度真训；台 C 及 torch/GPU 相关一律 NOT_EXECUTED。
产物只写本地 runs/diffusion/（过程产物不进提交、不推送云端）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import longctx_sgc_bench as B
import real_corpus_sgc_bench as R
import semantic_assoc_v2 as V2          # 覆盖 S1 常量（v2 口径：V=62/K=18/DELAY=6）
import semantic_assoc_axis as S1
import diffusion_sgc_numpy as DN

OUT = ROOT / "runs" / "diffusion"
OUT.mkdir(parents=True, exist_ok=True)

ASSOC_ARMS = ("sgc", "mamba", "sgc-diffusion", "mdm-base")
REAL_ARMS = ("sgc", "mamba", "rope-attn", "sgc-diffusion", "mdm-base")
TRIG = V2.TRIG
VOCAB = V2.V
SEQ = S1.SEQ
LAM_RIDGE = 1e-2


# ---------------------------------------------------------------------------
# 统一特征接口
# ---------------------------------------------------------------------------
def make_arm(arm, cfg, seed, hash_gain=1.0, pole_gain=1.0, local_gain=1.0):
    if arm == "sgc-diffusion":
        return DN.DiffusionSGCArm(cfg, seed=seed, hash_gain=hash_gain,
                                  pole_gain=pole_gain, local_gain=local_gain)
    if arm == "mdm-base":
        return DN.MdmBaseArm(cfg, seed=seed)
    return None


def features(codec, arm, win, attn, cfg, seed, knobs=None):
    knobs = knobs or {}
    a = make_arm(arm, cfg, seed, **knobs)
    if a is not None:
        return a.readouts(codec, win)
    return R.features(codec, arm, win, attn, 0.0)


def state_bytes(arm, L, attn, cfg, knobs=None):
    knobs = knobs or {}
    a = make_arm(arm, cfg, 0, **knobs)
    if a is not None:
        return a.state_bytes(B.D, B.M)
    return R.state_bytes(arm, L, attn)


def codec_for(sd, vocab):
    c = B.Codec(3000 + sd)
    c.E = B.unitvec(np.random.default_rng(9000 + sd), vocab, B.D)
    return c, R.RopeAttn(B.D, B.M)


def boot_ci(d, n=4000):
    rng = np.random.default_rng(20261216)
    m = len(d)
    vals = [np.mean(rng.choice(d, size=m, replace=True)) for _ in range(n)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    lo, hi = boot_ci(d)
    return dict(diff=float(d.mean()), ci95=[lo, hi],
                wins=int((d < 0).sum()), windows=int(len(d)))


# ---------------------------------------------------------------------------
# 台 B：语义联想召回（主判据）
# ---------------------------------------------------------------------------
def assoc_windows(n_train, n_eval, seed):
    """v2 语料：任意联想映射 + 抗干扰；各臂共享同一划分。"""
    seg, _ = S1.segments(n_train + n_eval, SEQ, seed)
    tok, tgt = seg[:, :-1], seg[:, 1:]
    return (tok[:n_train], tgt[:n_train]), (tok[n_train:], tgt[n_train:])


def assoc_fit(Fs, toks, tgts, lam=LAM_RIDGE):
    Rm, Y = [], []
    for F, tok, tgt in zip(Fs, toks, tgts):
        ti = np.nonzero(tok == TRIG)[0]          # 单窗口 (L,) 的 TRIG 位置
        Rm.append(F[ti])
        yy = np.zeros((len(ti), VOCAB), np.float32)
        yy[np.arange(len(ti)), tgt[ti]] = 1.0
        Y.append(yy)
    Rm, Y = np.concatenate(Rm), np.concatenate(Y)
    return np.linalg.solve(Rm.T @ Rm + lam * np.eye(Rm.shape[1]), Rm.T @ Y)


def assoc_bpc(F, tok, tgt, W):
    ti = np.nonzero(tok == TRIG)[0]              # 单窗口 (L,) 的 TRIG 位置
    logits = F[ti] @ W
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return float(-lp[np.arange(len(ti)), tgt[ti]].mean() / math.log(2.0))


def diffusion_win(tok):
    """扩散臂：把 target 位置（TRIG+1）替换为 [M]，避免双向核偷看答案。"""
    w = tok.copy()                              # 单窗口 (L,)
    ti = np.nonzero(tok == TRIG)[0]
    ok = (ti + 1 < w.shape[0])
    w[ti[ok] + 1] = DN.MASK_ID
    return w


def assoc_cell(sd, arm, cfg, knobs, n_train, n_eval, corpus_seed):
    c, attn = codec_for(sd, VOCAB)
    (tr, trt), (ev, evt) = assoc_windows(n_train, n_eval, corpus_seed)
    t0 = time.perf_counter()
    masked = arm in ("sgc-diffusion", "mdm-base")
    ftr = [features(c, arm, diffusion_win(w) if masked else w,
                    attn, cfg, 20270101 + sd, knobs) for w in tr]
    W = assoc_fit(ftr, tr, trt)
    fev = [features(c, arm, diffusion_win(w) if masked else w,
                    attn, cfg, 20270101 + sd, knobs) for w in ev]
    per = [assoc_bpc(F, w, t, W) for F, w, t in zip(fev, ev, evt)]
    dt = time.perf_counter() - t0
    return dict(arm=arm, seed=sd, bpc=float(np.mean(per)),
                per_window=[float(x) for x in per],
                us_per_token=round(dt * 1e6 / ((n_train + n_eval) * SEQ), 2),
                state_bytes=state_bytes(arm, SEQ, attn, cfg, knobs))


def run_assoc(args):
    cfg = DN.DiffusionConfig(enabled=True, steps=args.steps,
                             bidir=True, carry=args.carry, remask=args.remask)
    rounds = ((3, 4, 5), (6, 7, 8))
    out = dict(generated_by="scripts/diffusion_sgc_bench.py --bench assoc",
               prereg="docs/SGC_DIFFUSION_PREREG.md",
               corpus=f"v2 联想召回 V={VOCAB}/K={V2.K}/GROUP={V2.GROUP}/DELAY={V2.DELAY}",
               protocol="冻结混合器 + 闭式多类 ridge 读出头；只在 TRIG 位置预测关联 target；"
                        "扩散臂把 target 位置替换为 [M] 后 T 步迭代精修",
               arms=list(ASSOC_ARMS), cfg=dict(steps=args.steps, carry=args.carry,
                                               remask=args.remask),
               n_train=args.n_train, n_eval=args.n_eval, rounds=[])
    for ri, seeds in enumerate(rounds):
        cells = {}
        for arm in ASSOC_ARMS:
            for sd in seeds:
                key = f"{arm}/{sd}"
                cells[key] = assoc_cell(sd, arm, cfg, None, args.n_train,
                                        args.n_eval, 20261229 + ri * 7919)
                print(f"  R{ri+1} {key:22s} bpc={cells[key]['bpc']:.4f} "
                      f"us/tok={cells[key]['us_per_token']:.1f}", flush=True)
        pw = {}
        for arm in ASSOC_ARMS:
            pw[arm] = np.concatenate([cells[f"{arm}/{s}"]["per_window"] for s in seeds])
        pairs = {
            "sgc-diffusion-mamba": paired(pw["sgc-diffusion"], pw["mamba"]),
            "sgc-diffusion-sgc": paired(pw["sgc-diffusion"], pw["sgc"]),
            "sgc-mamba": paired(pw["sgc"], pw["mamba"]),
            "mdm-base-mamba": paired(pw["mdm-base"], pw["mamba"]),
        }
        gap_sgc = pairs["sgc-mamba"]["diff"]
        gap_diff = pairs["sgc-diffusion-mamba"]["diff"]
        narrow = (gap_sgc - gap_diff) / abs(gap_sgc) if gap_sgc > 0 else None
        ci_ok = pairs["sgc-diffusion-mamba"]["ci95"][1] < 0
        rec = dict(round=ri + 1, seeds=list(seeds), cells=cells, paired=pairs,
                   gap_sgc=gap_sgc, gap_diff=gap_diff, narrow=narrow,
                   ci_upper_negative=bool(ci_ok),
                   cond_narrow_50=bool(narrow is not None and narrow >= 0.5),
                   cond_ci=bool(ci_ok))
        out["rounds"].append(rec)
        print(f"  R{ri+1} gap_sgc={gap_sgc:+.4f} gap_diff={gap_diff:+.4f} "
              f"narrow={narrow} CI上限={pairs['sgc-diffusion-mamba']['ci95'][1]:+.4f} "
              f"wins={pairs['sgc-diffusion-mamba']['wins']}/"
              f"{pairs['sgc-diffusion-mamba']['windows']}", flush=True)
    # 门槛：两轮各自成立、不挑好看的档
    all_narrow = all(r["cond_narrow_50"] for r in out["rounds"])
    all_ci = all(r["cond_ci"] for r in out["rounds"])
    out["main_gate"] = dict(narrow_50_all_rounds=bool(all_narrow),
                            ci_negative_all_rounds=bool(all_ci),
                            pass_b=bool(all_narrow and all_ci))
    p = OUT / "SGC_DIFFUSION_ASSOC.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ASSOC_DONE gate={out['main_gate']} -> {p}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 台 A：真实语料建模 + 长度外推
# ---------------------------------------------------------------------------
def run_real(args):
    cfg = DN.DiffusionConfig(enabled=True, steps=args.steps,
                             bidir=True, carry=args.carry, remask=args.remask)
    corpus = R.Corpus(str(ROOT / "corpus.txt"), V=96)
    grid = [(L, None) for L in (128, 256, 512)] + [(256, Le) for Le in args.extrap]
    out = dict(generated_by="scripts/diffusion_sgc_bench.py --bench real",
               prereg="docs/SGC_DIFFUSION_PREREG.md",
               corpus=dict(path="corpus.txt", sha=corpus.sha, V=corpus.V),
               protocol="冻结混合器 + 闭式 ridge 读出头的机制对照；非端到端梯度真训",
               arms=list(REAL_ARMS), cfg=dict(steps=args.steps, carry=args.carry),
               n_train=args.n_train, n_eval=args.n_eval, seeds=args.seeds,
               grid=[])
    for L, Le in grid:
        row = dict(L=L, L_eval=Le, res={})
        for arm in REAL_ARMS:
            cells = []
            for sd in range(args.seeds):
                c, attn = codec_for(sd, corpus.V)
                tr, ev = corpus.windows(L, args.n_train, args.n_eval, sd, L_eval=Le)
                t0 = time.perf_counter()
                ftr = [features(c, arm, w, attn, cfg, 20270101 + sd) for w in tr]
                W = R.fit_readout(ftr, tr, corpus.V, LAM_RIDGE)
                ce_tr = [R.eval_window(F, w, W) for F, w in zip(ftr, tr)]
                ce_ev = []
                for w in ev:
                    F = features(c, arm, w, attn, cfg, 20270101 + sd)
                    ce_ev.append(R.eval_window(F, w, W))
                dt = time.perf_counter() - t0
                cells.append(dict(bpc=float(np.mean(ce_ev)),
                                  train_bpc=float(np.mean(ce_tr)),
                                  per_window=[float(x) for x in ce_ev],
                                  us_per_token=round(dt * 1e6 /
                                                     (len(tr) * L + len(ev) * (Le or L)), 2),
                                  state_bytes=state_bytes(arm, Le or L, attn, cfg)))
            pw = [x for c in cells for x in c["per_window"]]
            row["res"][arm] = dict(
                bpc=round(float(np.mean([c["bpc"] for c in cells])), 4),
                bpc_seeds=[c["bpc"] for c in cells],
                us_per_token=round(float(np.mean([c["us_per_token"] for c in cells])), 2),
                state_bytes=cells[0]["state_bytes"], per_window=pw)
            print(f"  L={L}->{Le or L:<5} {arm:14s} bpc={row['res'][arm]['bpc']:.4f} "
                  f"state={row['res'][arm]['state_bytes']}", flush=True)
        d = paired(row["res"]["sgc-diffusion"]["per_window"],
                   row["res"]["sgc"]["per_window"])
        row["diffusion_vs_sgc"] = d
        row["not_worse_than_sgc"] = bool(d["ci95"][1] < 0.02)
        out["grid"].append(row)
        print(f"    sgc-diffusion − sgc: {d['diff']:+.4f} "
              f"CI95=[{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}] "
              f"wins={d['wins']}/{d['windows']} 不劣于={row['not_worse_than_sgc']}",
              flush=True)
    extrap_rows = [r for r in out["grid"] if r["L_eval"] is not None]
    out["a_gate"] = dict(extrap_rows=len(extrap_rows),
                         not_worse_all=all(r["not_worse_than_sgc"] for r in extrap_rows))
    p = OUT / "SGC_DIFFUSION_REAL.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"REAL_DONE gate={out['a_gate']} -> {p}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 失败配置全登记：联想召回台单变量扫（不抄真实语料台旋钮）
# ---------------------------------------------------------------------------
def run_search(args):
    base = DN.DiffusionConfig(enabled=True, steps=8, bidir=True,
                              carry=0.9, remask=False)
    grid = []
    for v in (0.0, 0.5, 0.9, 1.0):
        grid.append(("carry", v, DN.DiffusionConfig(**{**base.__dict__, "carry": v}), {}))
    for v in (4, 8, 16):
        grid.append(("steps", v, DN.DiffusionConfig(**{**base.__dict__, "steps": v}), {}))
    for v in (False, True):
        grid.append(("remask", v, DN.DiffusionConfig(**{**base.__dict__, "remask": v}), {}))
    for v in (0.0, 0.5, 1.0, 2.0):
        grid.append(("hash_gain", v, base, {"hash_gain": v, "pole_gain": 1.0,
                                            "local_gain": 1.0}))
    for v in (0.0, 0.5, 1.0):
        grid.append(("pole_gain", v, base, {"hash_gain": 1.0, "pole_gain": v,
                                            "local_gain": 1.0}))
    for v in (0.0, 0.5, 1.0, 2.0):
        grid.append(("local_gain", v, base, {"hash_gain": 1.0, "pole_gain": 1.0,
                                             "local_gain": v}))
    out = dict(generated_by="scripts/diffusion_sgc_bench.py --bench search",
               prereg="docs/SGC_DIFFUSION_PREREG.md §4 记录纪律",
               protocol="联想召回台单变量扫；1 seed=3；失败配置全登记、不删不挑档",
               note="sgc_blend / local_read_* / pole_bank_gain 历史上均已被证伪；"
                    "本台扩散臂重新单变量扫，不直接抄真实语料台旋钮",
               rows=[])
    for knob, value, cfg, knobs in grid:
        r = assoc_cell(3, "sgc-diffusion", cfg, knobs, 12, 18, 20261229)
        row = dict(knob=knob, value=value, bpc=r["bpc"],
                   us_per_token=r["us_per_token"], state_bytes=r["state_bytes"])
        out["rows"].append(row)
        print(f"  {knob:12s} {str(value):6s} bpc={r['bpc']:.4f} "
              f"us/tok={r['us_per_token']:.1f}", flush=True)
    p = OUT / "SGC_DIFFUSION_SEARCH.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SEARCH_DONE rows={len(out['rows'])} -> {p}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=("assoc", "real", "search"), default="assoc")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--carry", type=float, default=0.9)
    ap.add_argument("--remask", action="store_true")
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=36)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--extrap", type=int, nargs="*", default=[512, 1024, 2048, 4096])
    a = ap.parse_args()
    t0 = time.time()
    {"assoc": run_assoc, "real": run_real, "search": run_search}[a.bench](a)
    print(f"ELAPSED {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
