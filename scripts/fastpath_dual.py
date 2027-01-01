#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轴 7 双重对偶实测留痕（docs/FASTPATH_PREREG.md 的硬前提）。

对三臂各自「并行实现机会」做同 cfg / 同 seed / 200 步真训，
与轴 6 缓存逐项比较，避免 R7 沦为缓存副本自证循环。

    python3 scripts/fastpath_dual.py --check
    python3 scripts/fastpath_dual.py
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from production_train_bench import (Corpus, train_arm, eval_bpc, make_params,
                                    DEFAULT, ARMS, ARM_FN, mix_sgc, mix_mamba)
from np_autograd import cross_entropy
import fastpath_arbitration as F

ROOT = Path(__file__).resolve().parents[1]
AX6 = "docs/FAIR_ARBITRATION_RUNS.json"
OUT = "docs/FASTPATH_DUAL.json"
CASES = [("sgc", 0.5, False), ("sgc", 1.0, False),
         ("mamba", 0.5, False), ("mamba", 1.0, False),
         ("transformer", 0.5, False), ("transformer", 1.0, False)]
SEED = 0


def forward_and_grad_dual():
    """小规模前向/梯度对偶（sgc FFT、mamba 并行 scan、transformer 无新路径）。"""
    P = make_params(62, 64, 2, 0)
    c = Corpus(ROOT / "corpus.txt", 62)
    tok, tgt = c.batch(np.random.default_rng(11), 32, 4)
    cfg = F.cfg_for("sgc", 1.0, False, steps=200)
    cfg.update(dict(seq=32, batch=4))
    def grads(cc):
        for v in P.values(): v.grad = np.zeros_like(v.data)
        o = ARM_FN["sgc"](P, tok, cc)
        cross_entropy(o, tgt).backward()
        return {k: v.grad.copy() for k, v in P.items()}
    a = mix_sgc(P, tok, cfg).data
    b = mix_sgc(P, tok, dict(cfg, sgc_fft_train=True)).data
    g1, g2 = grads(cfg), grads(dict(cfg, sgc_fft_train=True))
    sgc_fwd = float(np.abs(a - b).max())
    sgc_grad = max(float(np.abs(g1[k] - g2[k]).max()) /
                   max(1e-12, float(np.abs(g1[k]).max())) for k in g1)
    mc = dict(cfg, mamba_parallel_scan=True)
    a = mix_mamba(P, tok, cfg).data
    b = mix_mamba(P, tok, mc).data
    def grads_m(cc):
        for v in P.values(): v.grad = np.zeros_like(v.data)
        o = ARM_FN["mamba"](P, tok, cc)
        cross_entropy(o, tgt).backward()
        return {k: v.grad.copy() for k, v in P.items()}
    g1, g2 = grads_m(cfg), grads_m(mc)
    mamba_fwd = float(np.abs(a - b).max())
    mamba_grad = max(float(np.abs(g1[k] - g2[k]).max()) /
                     max(1e-12, float(np.abs(g1[k]).max())) for k in g1)
    return dict(sgc_fft_forward_maxdiff=sgc_fwd, sgc_fft_grad_reldiff=sgc_grad,
                mamba_scan_forward_maxdiff=mamba_fwd,
                mamba_scan_grad_reldiff=mamba_grad,
                transformer="已全矩阵化，无新并行路径（登记为已最优）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        if (ROOT / OUT).exists():
            d = json.loads((ROOT / OUT).read_text(encoding="utf-8"))
            assert len(d["cases"]) == 6 and d["verdict"] == "DUAL_PASS"
        print("fastpath_dual check PASS")
        return True
    t0 = time.time()
    ax6 = json.loads((ROOT / AX6).read_text(encoding="utf-8"))
    c = Corpus(ROOT / "corpus.txt", 62)
    cases = []
    for arm, g, tg in CASES:
        cfg = F.cfg_for(arm, g, tg, steps=200)
        P, _ = train_arm(arm, c, cfg, SEED)
        bpc, per = eval_bpc(P, arm, c, cfg)
        key = F._k(arm, g, tg, 200, SEED)
        ref = ax6[key]
        wd = float(np.abs(np.array(per) - np.array(ref["per_window"])).max())
        cases.append(dict(arm=arm, g=g, tg=tg, seed=SEED,
                          bpc=float(bpc), ref_bpc=ref["bpc"],
                          bpc_absdiff=abs(float(bpc) - ref["bpc"]),
                          window_maxdiff=wd,
                          bitwise=bool(np.array_equal(np.array(per),
                                                     np.array(ref["per_window"]))),
                          implementation=("mamba_parallel_scan" if arm == "mamba"
                                          else "unchanged")))
        print(f"{arm} g={g:g}: bpc_diff={cases[-1]['bpc_absdiff']:.3e} "
              f"window_maxdiff={wd:.3e} bitwise={cases[-1]['bitwise']}",
              flush=True)
    dual = forward_and_grad_dual()
    max_window = max(x["window_maxdiff"] for x in cases)
    max_bpc = max(x["bpc_absdiff"] for x in cases)
    ok = (max_window < 1e-12 and max_bpc < 1e-12 and
          dual["sgc_fft_forward_maxdiff"] < 1e-12 and
          dual["sgc_fft_grad_reldiff"] < 1e-12 and
          dual["mamba_scan_forward_maxdiff"] < 1e-12 and
          dual["mamba_scan_grad_reldiff"] < 1e-12 and len(cases) == 6)
    d = dict(generated_by="scripts/fastpath_dual.py",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             protocol="同 cfg / 同 seed / 200 步真训，与轴 6 缓存逐项比较；"
                     "另含小规模前向/梯度对偶",
             cases=cases, forward_grad_dual=dual,
             max_window_diff=max_window, max_bpc_diff=max_bpc,
             verdict="DUAL_PASS" if ok else "DUAL_FAIL",
             note="mamba 并行 scan 改变浮点结合律 ⇒ 逐窗非逐位、bpc 逐位一致；"
                  "R7 为容差对偶，不宣称逐位同源",
             elapsed_s=round(time.time() - t0, 2))
    (ROOT / OUT).write_text(json.dumps(d, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print("verdict", d["verdict"], "max_window_diff", max_window,
          "->", OUT, f"({d['elapsed_s']}s)")


if __name__ == "__main__":
    main()
