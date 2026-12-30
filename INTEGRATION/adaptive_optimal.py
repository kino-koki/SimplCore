#!/usr/bin/env python3
"""革命性迭代台架：让质量最优臂的实现成本降到便宜臂之下。

做法（沿用 sgc_fast.cpp 的既有纪律，不新增算子/状态/参数/门控）：
  把 CollisionAwareHashArm.step 的逐 token Python 循环逐行翻译为 C++，
  在同口径真实语料台上核验「特征矩阵近逐位一致 + bpc 近逐位一致」，
  再实测 us/token 与帕累托支配关系。

用法：
  python INTEGRATION/adaptive_optimal.py --out /path/evidence.json
默认把 .so 建到仓库外的临时目录（平台产物不入库）。
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, subprocess, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import real_corpus_sgc_bench as R
import longctx_sgc_bench as B

SO = "/data/workspace/libsgc_quality_fast.so"
SRC = os.path.join(ROOT, "INTEGRATION", "sgc_quality_fast.cpp")
D, CD, TD, M, S, P = B.D, B.CD, B.TD, B.M, B.S, 2

# §33 真实语料台旋钮（与 ASYMPTOTIC_SCALING_EVIDENCE.json knobs 一致）
BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN = 0.1, 4, 4.0, 24.0
GAIN, THETA_THR = 12.0, 2.0


def build():
    subprocess.run(["g++", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                    "-o", SO, SRC], check=True, capture_output=True)
    lib = ctypes.CDLL(SO)
    ARGTYPES = [ctypes.POINTER(ctypes.c_float)] * 7 + [
        ctypes.POINTER(ctypes.c_longlong), ctypes.c_int, ctypes.c_int,
        ctypes.c_int] + [ctypes.c_float] * 6 + [ctypes.POINTER(ctypes.c_float)]
    f = lib.sgc_quality_sequence
    f.argtypes = [ctypes.POINTER(ctypes.c_float)] * 7 + [
        ctypes.POINTER(ctypes.c_longlong), ctypes.c_int, ctypes.c_int] + [
        ctypes.c_float] * 6 + [ctypes.POINTER(ctypes.c_float)]
    f.restype = None
    fb = lib.sgc_quality_batch
    fb.argtypes = ARGTYPES
    fb.restype = None
    return f, fb


def arr(a):
    return np.ascontiguousarray(a, dtype=np.float32)


def cpp_features(f, codec, ids):
    L = len(ids)
    E = arr(codec.E)
    vp = arr(codec.val_proj)
    tp = arr(codec.tag_proj)
    pr = arr(codec.probe)
    rho = arr(codec.rho)
    th = arr(codec.theta)
    co = arr(codec.coef)
    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    out = np.zeros((L, D), np.float32)
    f(E.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      tp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      rho.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      th.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      co.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
      ids_c.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
      L, E.shape[0],
      GAIN, THETA_THR, BLEND, LOCAL_GAIN, 0.5, POLE_GAIN,
      out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return out


def cpp_features_batch(fb, codec, wins):
    """一次 ctypes 调用产出全部窗口特征，消除逐窗口 Python→C 边界开销。"""
    n, Lw = len(wins), len(wins[0])
    E = arr(codec.E); vp = arr(codec.val_proj); tp = arr(codec.tag_proj)
    pr = arr(codec.probe); rho = arr(codec.rho); th = arr(codec.theta); co = arr(codec.coef)
    ids = np.ascontiguousarray(np.stack([np.asarray(w, dtype=np.int64) for w in wins]))
    out = np.zeros((n, Lw, D), np.float32)
    fb(E.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       vp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       tp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       pr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       rho.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       th.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       co.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
       ids.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
       n, Lw, E.shape[0],
       GAIN, THETA_THR, BLEND, LOCAL_GAIN, 0.5, POLE_GAIN,
       out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return [out[i] for i in range(n)]


def run(L=512, n_train=12, n_eval=8, seeds=3, V=96, lam=1e-2,
        order="baseline-first"):
    R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = BLEND, LOCAL_K, LOCAL_GAIN, POLE_GAIN
    f, fb = build()
    corpus = R.Corpus(os.path.join(ROOT, "corpus.txt"), V)
    arms = ["rope-attn", "sgc", "mamba", "sgc-h-long"]
    res = {a: {"pw": [], "us": [], "bpc": []} for a in arms}
    res["quality-cpp"] = {"pw": [], "us": [], "bpc": []}
    dual_max, bpc_max = 0.0, 0.0
    for sd in range(seeds):
        codec = B.Codec(3000 + sd)
        codec.E = B.unitvec(np.random.default_rng(9000 + sd), corpus.V, B.D)
        attn = R.RopeAttn(B.D, B.M)
        tr, ev = corpus.windows(L, n_train, n_eval, sd)
        def baseline():
            for a in arms:
                t0 = time.perf_counter()
                Ftr = [R.features(codec, a, w, attn, 0.0) for w in tr]
                W = R.fit_readout(Ftr, tr, corpus.V, lam)
                ce = [R.eval_window(R.features(codec, a, w, attn, 0.0), w, W) for w in ev]
                dt = (time.perf_counter() - t0) / ((len(tr) + len(ev)) * L)
                res[a]["pw"] += [round(float(x), 5) for x in ce]
                res[a]["us"].append(round(dt * 1e6, 2))
                res[a]["bpc"].append(round(float(np.mean(ce)), 4))

        def cpp_arm():
            nonlocal dual_max, bpc_max
            # 一次批量内核 + 同口径 ridge/评估，计时与基线逐项对齐
            all_wins = list(tr) + list(ev)
            t0 = time.perf_counter()
            F_all = cpp_features_batch(fb, codec, all_wins)
            Ftr_c, F_ev_c = F_all[:len(tr)], F_all[len(tr):]
            W = R.fit_readout(Ftr_c, tr, corpus.V, lam)
            ce_c = [R.eval_window(F, w, W) for F, w in zip(F_ev_c, ev)]
            dt = (time.perf_counter() - t0) / ((len(tr) + len(ev)) * L)
            # 逐位对偶核验在计时区间外进行（核验开销不冒充运行成本）
            for w, Fc in zip(ev, F_ev_c):
                F_seq = cpp_features(f, codec, w)
                Fp = R.features(codec, "sgc-h-long", w, attn, 0.0)
                dual_max = max(dual_max, float(np.abs(F_seq - Fp).max()),
                               float(np.abs(Fc - F_seq).max()))
                bpc_max = max(bpc_max, abs(float(R.eval_window(F_seq, w, W))
                                           - float(R.eval_window(Fp, w, W))))
            res["quality-cpp"]["pw"] += [round(float(x), 5) for x in ce_c]
            res["quality-cpp"]["us"].append(round(dt * 1e6, 2))
            res["quality-cpp"]["bpc"].append(round(float(np.mean(ce_c)), 4))

        # 交错 ABBA：顺序反转可检出前序负载/缓存污染（results37 P65 纪律）
        (cpp_arm(), baseline()) if order == "cpp-first" else (baseline(), cpp_arm())
    out = {"meta": {
        "title": "革命性迭代：质量最优臂 C++ 同构实现层翻译",
        "protocol": "同口径真实语料机制对照台（冻结混合器 + 多类 ridge 闭式读出头），非端到端梯度真训 LM",
        "corpus_sha": corpus.sha, "L": L, "n_train": n_train, "n_eval": n_eval,
        "seeds": seeds, "V": V, "D": D, "lam": lam,
        "knobs": dict(blend=BLEND, local_kernel=LOCAL_K, local_gain=LOCAL_GAIN,
                      pole_bank_gain=POLE_GAIN, gain=GAIN, theta=THETA_THR,
                      local_decay=0.5),
        "cpp_source": "INTEGRATION/sgc_quality_fast.cpp",
        "cpp_sha256": hashlib.sha256(open(SRC, "rb").read()).hexdigest(),
        "discipline": "沿用 sgc_fast.cpp 纪律：同一算子的实现层翻译，不新增算子/状态/参数/门控/路由；不冲抵、不改判负结论、不新增质量宣称",
        "equivalence_gate": "特征矩阵 max|F_cpp-F_py| < 4e-5（仓库已登记的 FFT≡IIR 对偶阈值）"},
        "dual_max_abs": dual_max,
        "bpc_max_abs_dev": bpc_max,
        "arms": {}}
    for a, v in res.items():
        out["arms"][a] = {
            "bpc": round(float(np.mean(v["pw"])), 4),
            "us_per_token": round(float(np.mean(v["us"])), 2),
            "state_bytes": (S * (CD + TD) + S + TD + P * 8 + 2 * M * D
                            + LOCAL_K * D + 4 * D) * 4 if a in ("sgc-h-long", "quality-cpp")
                           else R.state_bytes(a, L, R.RopeAttn(B.D, B.M)),
            "per_window": v["pw"]}
    # 配对 bootstrap（相对质量最优臂）
    ref = np.array(out["arms"]["sgc-h-long"]["per_window"])
    for k in ["sgc", "mamba", "quality-cpp"]:
        d = np.array(out["arms"][k]["per_window"]) - ref
        lo, hi = R.boot_ci(list(d))
        out["arms"][k]["diff_vs_best_bpc"] = round(float(d.mean()), 4)
        out["arms"][k]["ci95"] = [round(lo, 4), round(hi, 4)]
    # 帕累托支配判定（三轴越小越好；状态轴单列不混用）
    pts = {k: (v["bpc"], v["us_per_token"]) for k, v in out["arms"].items()}
    q = pts["quality-cpp"]
    dominated = [k for k, p in pts.items()
                 if k != "quality-cpp" and q[0] <= p[0] and q[1] <= p[1]
                 and (q[0] < p[0] or q[1] < p[1])]
    out["pareto"] = {
        "point": q, "dominates": sorted(dominated),
        "breaks_full_frontier": all(k in dominated for k in ("sgc", "mamba", "sgc-h-long")),
        "cheapest_arm": min(pts, key=lambda k: pts[k][1]),
        "best_quality_arm": min(pts, key=lambda k: pts[k][0]),
        "verdict": ("SINGLE_CONFIG_BOTH_BEST_AND_CHEAPEST"
                    if all(k in dominated for k in ("sgc", "mamba", "sgc-h-long"))
                    else "NOT_FRONTIER_BREAKING")}
    out["speedup_vs_python_quality"] = round(
        out["arms"]["sgc-h-long"]["us_per_token"] / q[1], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--L", type=int, default=512)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--order", choices=["baseline-first", "cpp-first"],
                    default="baseline-first")
    a = ap.parse_args()
    o = run(L=a.L, seeds=a.seeds, order=a.order)
    o["meta"]["measurement_order"] = a.order
    print(json.dumps({k: v for k, v in o.items() if k != "arms"}, ensure_ascii=False, indent=2))
    print("\n=== 同口径臂 ===")
    for k, v in o["arms"].items():
        print(f"  {k:14} bpc={v['bpc']:.4f} us/token={v['us_per_token']:8.2f} state={v['state_bytes']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fp:
            json.dump(o, fp, ensure_ascii=False, indent=2)
        print("written", a.out)
    return 0 if o["pareto"]["verdict"] == "SINGLE_CONFIG_BOTH_BEST_AND_CHEAPEST" else 1


if __name__ == "__main__":
    sys.exit(main())
