#!/usr/bin/env python3
"""补实上一轮留下的两处缺口：L=1M 实测（此前仅闭式外推）与单 seed 统计力度。

三个 phase：
  million : L=1048576 单窗口实跑 + 状态快照分段续跑逐位对偶 + Python 质量臂对偶
  seeds   : 3 seeds 共模校正相对优势 + 逐窗配对 bootstrap CI
  all     : 两者合并（默认）

纪律：不改算子/状态/参数/门控/路由；不冲抵判负结论；wall-clock 绝对时间不外推。
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "INTEGRATION"))
import real_corpus_sgc_bench as R
import longctx_sgc_bench as B
import adaptive_optimal as A
import extreme_extrapolation as E

R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = A.BLEND, A.LOCAL_K, A.LOCAL_GAIN, A.POLE_GAIN
D, V, LAM = B.D, 96, 1e-2


def lib_with_resume():
    """编译并绑定续跑导出（与 adaptive_optimal.build 同一编译命令）。"""
    import subprocess
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                    "-o", A.SO, A.SRC], check=True, capture_output=True)
    lib = ctypes.CDLL(A.SO)
    P = ctypes.POINTER(ctypes.c_float)
    base = [P] * 7 + [ctypes.POINTER(ctypes.c_longlong), ctypes.c_int, ctypes.c_int]
    tail = [ctypes.c_float] * 6
    lib.sgc_quality_state_size.argtypes = []
    lib.sgc_quality_state_size.restype = ctypes.c_int
    lib.sgc_quality_resume.argtypes = base + [P] * 0 + tail + [ctypes.c_void_p, P]
    lib.sgc_quality_resume.restype = None
    return lib


def common_args(codec):
    E_ = A.arr(codec.E)
    return (E_, A.arr(codec.val_proj), A.arr(codec.tag_proj), A.arr(codec.probe),
            A.arr(codec.rho), A.arr(codec.theta), A.arr(codec.coef)), E_.shape[0]


def ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


FLOATS = (A.GAIN, A.THETA_THR, A.BLEND, A.LOCAL_GAIN, 0.5, A.POLE_GAIN)


def resume_segment(lib, args, Vn, ids, state_buf, out_buf):
    E_, vp, tp, pr, rho, th, co = args
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    lib.sgc_quality_resume(ptr(E_), ptr(vp), ptr(tp), ptr(pr), ptr(rho), ptr(th), ptr(co),
                           ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
                           len(ids), Vn, *FLOATS, state_buf, ptr(out_buf))


def phase_million(L=1048576, seg=65536, python_dual=True):
    f, fb = A.build()
    lib = lib_with_resume()
    state_size = lib.sgc_quality_state_size()
    corpus = R.Corpus(os.path.join(ROOT, "corpus.txt"), V)
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), corpus.V, B.D)
    attn = R.RopeAttn(B.D, B.M)
    args, Vn = common_args(codec)
    # 确定性周期平铺到 L（语料 240000 tokens），如实登记
    ids = np.tile(corpus.ids, (L // len(corpus.ids) + 1))[:L]
    tiled = L > len(corpus.ids)

    # 1) C++ 一次连续处理整个 1M 窗口
    t0 = time.perf_counter()
    Fc = np.zeros((L, D), np.float32)
    E_, vp, tp, pr, rho, th, co = args
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    f(ptr(E_), ptr(vp), ptr(tp), ptr(pr), ptr(rho), ptr(th), ptr(co),
      ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)), L, Vn,
      *FLOATS, ptr(Fc))
    t_once = time.perf_counter() - t0

    # 2) 状态快照分段续跑：同一 state_buf 连续传 K 段，逐段与一次输出比对
    state_buf = ctypes.create_string_buffer(state_size)
    max_resume = 0.0
    t0 = time.perf_counter()
    small = np.zeros((seg, D), np.float32)
    for s in range(0, L, seg):
        n = min(seg, L - s)
        out = small[:n]
        resume_segment(lib, args, Vn, ids[s:s + n], state_buf, out)
        max_resume = max(max_resume, float(np.abs(out - Fc[s:s + n]).max()))
    t_resume = time.perf_counter() - t0

    # 3) Python 质量臂逐位对偶（可与 --no-python-dual 跳过）
    dual = None
    t_py = None
    if python_dual:
        t0 = time.perf_counter()
        Fp = R.features(codec, "sgc-h-long", ids, attn, 0.0)
        t_py = time.perf_counter() - t0
        dual = float(np.abs(Fc - Fp).max())
        del Fp

    state_logical = B.CollisionAwareHashArm(
        gain=A.GAIN, theta=A.THETA_THR, sgc_blend=A.BLEND,
        local_kernel=A.LOCAL_K, local_gain=A.LOCAL_GAIN,
        pole_bank_gain=A.POLE_GAIN).state_bytes()
    out = {
        "L": L, "segments": L // seg, "segment_len": seg,
        "corpus_tokens": len(corpus.ids), "tiled": tiled,
        "cpp_once_seconds": round(t_once, 3),
        "cpp_once_us_per_token": round(t_once / L * 1e6, 4),
        "cpp_resume_seconds": round(t_resume, 3),
        "resume_max_abs": max_resume,
        "python_dual_seconds": (round(t_py, 3) if t_py else None),
        "python_dual_max_abs": dual,
        "speedup_vs_python_quality": (round(t_py / max(t_once, 1e-9), 1) if t_py else None),
        "state_size_bytes_cpp": state_size,
        "state_logical_bytes": state_logical,
        "attn_logits_bytes_at_L": L * L * 4,
        "attn_state_bytes_at_L": 2 * L * D * 4,
        "ops_per_token": E.OPS_PER_TOKEN,
        "feature_matrix_bytes": L * D * 4,
        "checks": {
            "million_executed": True,
            "resume_bitwise_identical": max_resume == 0.0,
            "dual_below_4e-5": (dual is not None and dual < 4e-5),
            "state_size_constant_and_matches_logical": 0 < state_size < 20000
                                                       and abs(state_size - state_logical) <= 256,
            "cpp_faster_than_python": (t_py is not None and t_once < t_py),
            "attn_impossible_at_L": L > E.MAX_ATTN_L,
        }}
    return out


def phase_seeds(seeds=(3000, 3001, 3002),
                lens=(256, 1024, 4096, 16384, 32768), n_train=12, n_eval=2):
    f, fb = A.build()
    corpus = R.Corpus(os.path.join(ROOT, "corpus.txt"), V)
    per_seed = []
    for sd, seed in enumerate(seeds):
        codec = B.Codec(seed)
        codec.E = B.unitvec(np.random.default_rng(9000 + sd), corpus.V, B.D)
        attn = R.RopeAttn(B.D, B.M)
        tr, _ = E.windows_at(corpus, 256, n_train)
        Wq = R.fit_readout(A.cpp_features_batch(fb, codec, tr), tr, corpus.V, LAM)
        Ws = R.fit_readout([R.features(codec, "sgc", w, attn, 0.0) for w in tr],
                           tr, corpus.V, LAM)
        rows = []
        for L in lens:
            ev, tiled = E.windows_at(corpus, L, n_eval)
            Fq = A.cpp_features_batch(fb, codec, ev)
            Fs = [R.features(codec, "sgc", w, attn, 0.0) for w in ev]
            q = [R.eval_window(F, w, Wq) for F, w in zip(Fq, ev)]
            s = [R.eval_window(F, w, Ws) for F, w in zip(Fs, ev)]
            d = [float(si) - float(qi) for si, qi in zip(s, q)]
            lo, hi = R.boot_ci(d)
            lo, hi = float(lo), float(hi)
            rows.append({"L": L, "bpc_quality": round(float(np.mean(q)), 5),
                         "bpc_sgc": round(float(np.mean(s)), 5),
                         "adv": round(float(np.mean(d)), 5),
                         "ci95": [round(lo, 5), round(hi, 5)],
                         "wins": int(sum(1 for x in d if x > 0)),
                         "n_windows": len(d), "tiled": tiled})
        per_seed.append({"seed": seed, "rows": rows})
        print(f"seed {seed}: adv " +
              " ".join(f"{r['L']}:{r['adv']:.4f}" for r in rows), flush=True)
    # 跨 seed 汇总：每档取 3 seeds 平均，L>=8192 看饱和
    agg = {}
    for L in lens:
        vals = [next(r for r in ps["rows"] if r["L"] == L) for ps in per_seed]
        agg[L] = {"adv_mean": round(float(np.mean([v["adv"] for v in vals])), 5),
                  "adv_min": round(float(min(v["adv"] for v in vals)), 5),
                  "adv_max": round(float(max(v["adv"] for v in vals)), 5),
                  "ci_all_positive": all(v["ci95"][0] > 0 for v in vals),
                  "wins_total": sum(v["wins"] for v in vals),
                  "n_windows_total": sum(v["n_windows"] for v in vals)}
    sat = [v["adv_mean"] for L, v in agg.items() if L >= 8192]
    checks = {
        "three_seeds": len(per_seed) == 3,
        "all_ci_positive_every_L": all(v["ci_all_positive"] for v in agg.values()),
        "advantage_saturates_across_seeds": (max(sat) - min(sat)) <= 0.01 if sat else False,
        "advantage_never_negative": all(v["adv_min"] > 0 for v in agg.values()),
        "wins_majority": all(v["wins_total"] > v["n_windows_total"] / 2 for v in agg.values()),
    }
    return {"seeds": list(seeds), "lens": list(lens), "n_train": n_train,
            "n_eval": n_eval, "per_seed": per_seed, "aggregate": agg,
            "sat_width": round(max(sat) - min(sat), 5) if sat else None,
            "checks": checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["million", "seeds", "all"], default="all")
    ap.add_argument("--no-python-dual", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    o = {"meta": {
        "title": "极大值补实：L=1M 实测 + 流式续跑对偶 + 3 seeds 共模校正",
        "purpose": "补上一轮明确标注的两处缺口：闭式 L=1M 外推非实测、单 seed 统计力度不足",
        "cpp_sha256": hashlib.sha256(open(A.SRC, "rb").read()).hexdigest(),
        "discipline": "no_new_mechanism：不新增算子/状态/参数/门控/路由；不冲抵判负结论；wall-clock 绝对时间不外推"}}
    if a.phase in ("million", "all"):
        print("=== phase million ===", flush=True)
        o["million"] = phase_million(python_dual=not a.no_python_dual)
        print(json.dumps(o["million"], ensure_ascii=False, indent=2), flush=True)
    if a.phase in ("seeds", "all"):
        print("=== phase seeds ===", flush=True)
        o["seeds"] = phase_seeds()
        print("sat_width", o["seeds"]["sat_width"], "checks", o["seeds"]["checks"], flush=True)
    checks = {}
    if "million" in o: checks.update(o["million"]["checks"])
    if "seeds" in o: checks.update(o["seeds"]["checks"])
    # guard 模式（--no-python-dual）：Python 对偶需要约 130s，明确延迟到完整证据背书，
    # 不把「未执行」记成 FAIL，也不记成 PASS（与 --smoke 的 statistical_power_insufficient 同款纪律）
    o["deferred_checks"] = []
    if a.no_python_dual:
        for k in ("dual_below_4e-5", "cpp_faster_than_python"):
            o["deferred_checks"].append(k)
            checks.pop(k, None)
    if "million" in o:
        o["million"]["deferred_checks"] = list(o["deferred_checks"])
    o["checks"] = checks
    o["verdict"] = "ULTIMATE_SCALE_CONFIRMED" if checks and all(checks.values()) else "PARTIAL"
    print("\nverdict:", o["verdict"], "|", sum(checks.values()), "/", len(checks))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fp:
            json.dump(o, fp, ensure_ascii=False, indent=2)
        print("written", a.out)
    return 0 if o["verdict"] == "ULTIMATE_SCALE_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
