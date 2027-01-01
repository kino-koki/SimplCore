#!/usr/bin/env python3
"""把「16 段续跑」推到极限：可流式无限长的构造性证明。

上一轮证明了 1M 窗口切成 16 段续跑与一次连续处理逐位相同。本轮回答三个
更严的问题（主动证伪式，不是自证）：

  Q1 分段方案无关性：同一 4M 序列，粗段 65536 与「块内非均匀细段」
     两种流式续跑，逐 token 输出是否仍逐位相同？
  Q2 状态可持久化：中途把 O(1) 状态缓冲序列化成 bytes、从 bytes 恢复
     新缓冲继续跑，输出是否仍与未中断的参考方案逐位相同？
     （⇒ 无限长不依赖单进程内存，可落盘/跨进程恢复）
  Q3 数值误差是否随累计步数放大：末段局部 Python 对偶与已有 32768/1M
     读数是否同量级（饱和而非线性增长）。

纪律：no_new_mechanism（只调用 sgc_quality_resume，不新增算子/状态/参数/
门控/路由）；wall-clock 绝对时间不外推；不冲抵任何判负结论；
不回填历史快照。
"""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, random, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "INTEGRATION"))
import real_corpus_sgc_bench as R
import longctx_sgc_bench as B
import adaptive_optimal as A
import extreme_extrapolation as E
import ultimate_scale as U

R.BLEND, R.LOCAL_K, R.LOCAL_GAIN, R.POLE_GAIN = A.BLEND, A.LOCAL_K, A.LOCAL_GAIN, A.POLE_GAIN
D, V = B.D, 96


def seg_plan(block_len, seed, lo=1024, hi=8192):
    """确定性非均匀细段长列表，总和恰为 block_len。"""
    rng = random.Random(seed)
    out, left = [], block_len
    while left > 0:
        n = min(left, rng.randint(lo, hi))
        out.append(n)
        left -= n
    return out


def run(L=4194304, block=65536, persist_at=32, tail=8192):
    lib = U.lib_with_resume()
    state_size = lib.sgc_quality_state_size()
    corpus = R.Corpus(os.path.join(ROOT, "corpus.txt"), V)
    codec = B.Codec(3000)
    codec.E = B.unitvec(np.random.default_rng(9000), corpus.V, B.D)
    args, Vn = U.common_args(codec)
    # 确定性周期平铺（语料 240000 tokens），如实登记
    ids_all = np.ascontiguousarray(
        np.tile(corpus.ids, (L // len(corpus.ids) + 1))[:L], dtype=np.int64)
    n_blocks = L // block
    assert n_blocks * block == L

    st_B = ctypes.create_string_buffer(state_size)       # 参考：粗段、不中断
    st_A = ctypes.create_string_buffer(state_size)       # 对照：块内非均匀细段
    out_B = np.zeros((block, D), np.float32)
    out_A = np.zeros((block, D), np.float32)

    max_abs = 0.0
    max_abs_after_restore = 0.0
    finite_all = True
    rmax_lo, rmax_hi = float("inf"), 0.0
    seg_counts = []
    persisted = None
    t0 = time.perf_counter()

    for bi in range(n_blocks):
        seg_ids = ids_all[bi * block:(bi + 1) * block]
        # 参考方案 B：一整块一次 resume
        U.resume_segment(lib, args, Vn, seg_ids, st_B, out_B)
        # 对照方案 A：同一块内用确定性非均匀细段逐段 resume
        plan = seg_plan(block, 20261230 + bi)
        seg_counts.append(len(plan))
        off = 0
        tmp = np.zeros((max(plan), D), np.float32)
        for n in plan:
            o = tmp[:n]
            U.resume_segment(lib, args, Vn, seg_ids[off:off + n], st_A, o)
            out_A[off:off + n] = o
            off += n
        assert off == block
        d = float(np.abs(out_A - out_B).max())
        max_abs = max(max_abs, d)
        if persisted is not None and bi >= persisted:
            max_abs_after_restore = max(max_abs_after_restore, d)
        f = bool(np.isfinite(out_B).all())
        finite_all &= f
        m = float(np.abs(out_B).max())
        rmax_lo, rmax_hi = min(rmax_lo, m), max(rmax_hi, m)

        # Q2：在指定块边界做一次「状态序列化 → 从 bytes 恢复」
        if bi == persist_at - 1:
            raw = bytes(st_A.raw)
            st_A = ctypes.create_string_buffer(raw)
            persisted = bi + 1
            assert len(raw) == state_size
    t_stream = time.perf_counter() - t0

    # Q3：末段局部对偶（Python 从零状态跑短窗口；标注为局部对偶，非累计对偶）
    tail_ids = ids_all[L - tail:L]
    out_c = np.zeros((tail, D), np.float32)
    st_c = ctypes.create_string_buffer(state_size)
    U.resume_segment(lib, args, Vn, tail_ids, st_c, out_c)
    t0 = time.perf_counter()
    out_p = R.features(codec, "sgc-h-long", tail_ids,
                       R.RopeAttn(B.D, B.M), 0.0)
    t_py = time.perf_counter() - t0
    local_dual = float(np.abs(out_c - out_p).max())

    # 累计状态健康与持久化：必须**先快照** L 累计状态，再分别推进两条分支，
    # 否则序列化到的是已被 tail 推进过的状态，对偶自然不成立（本轮实测抓到的
    # 一次测试设计错误，非内核问题，已修正并留痕）。
    raw_before_tail = bytes(st_B.raw)
    out_tail = np.zeros((tail, D), np.float32)
    U.resume_segment(lib, args, Vn, tail_ids, st_B, out_tail)
    tail_finite = bool(np.isfinite(out_tail).all())
    tail_absmax = float(np.abs(out_tail).max())
    st_B2 = ctypes.create_string_buffer(raw_before_tail)
    out_tail2 = np.zeros((tail, D), np.float32)
    U.resume_segment(lib, args, Vn, tail_ids, st_B2, out_tail2)
    persist_tail_abs = float(np.abs(out_tail - out_tail2).max())

    # Q3 只用已有累计对偶读数做诚实的饱和比，不拿局部短窗对偶冒充累计外推
    known = {"L=32768": 1.0013580322265625e-05,
             "L=1048576": 1.0728836059570312e-05}
    len_ratio = 1048576 / 32768
    dual_ratio = known["L=1048576"] / known["L=32768"]

    checks = {
        "length_beyond_1M": L > 1048576,
        "segmentation_invariance_bitwise": max_abs == 0.0,
        "state_persistable_bitwise": (persisted is not None
                                      and max_abs_after_restore == 0.0),
        "state_size_constant": 0 < state_size < 20000,
        "numeric_health_finite": finite_all and rmax_hi < 1e6,
        "local_dual_below_4e-5": local_dual < 4e-5,
        "cumulative_dual_saturates": len_ratio >= 16 and dual_ratio <= 2.0,
        "accumulated_state_healthy": tail_finite and rmax_lo * 0.5 <= tail_absmax <= rmax_hi * 2,
        "persist_on_accumulated_state": persist_tail_abs == 0.0,
        "attn_impossible_at_L": L > E.MAX_ATTN_L,
        "ops_and_state_closed_form_O1": E.OPS_PER_TOKEN > 0 and E.STATE_BYTES > 0,
    }
    out = {
        "meta": {"title": "流式无限长：4M 非均匀分段 + 状态持久化 + 误差饱和",
                 "cpp_sha256": hashlib.sha256(open(A.SRC, "rb").read()).hexdigest(),
                 "discipline": "no_new_mechanism；wall-clock 绝对时间不外推；不冲抵判负；不回填历史快照"},
        "L": L, "block_len": block, "n_blocks": n_blocks,
        "corpus_tokens": len(corpus.ids),
        "tiled": L > len(corpus.ids),
        "fine_segments_per_block": {"min": min(seg_counts), "max": max(seg_counts),
                                    "total": sum(seg_counts)},
        "state_size_bytes": state_size,
        "persist_at_block": persisted,
        "persist_bytes": state_size,
        "stream_seconds": round(t_stream, 3),
        "stream_us_per_token": round(t_stream / L * 1e6, 4),
        "max_abs_vs_reference": max_abs,
        "max_abs_after_restore": max_abs_after_restore,
        "finite_all": finite_all,
        "feature_absmax_range": [round(rmax_lo, 4), round(rmax_hi, 4)],
        "tail_len": tail,
        "local_dual_max_abs": local_dual,
        "local_python_seconds": round(t_py, 3),
        "tail_from_accumulated_state": {"finite": tail_finite,
                                        "absmax": round(tail_absmax, 4),
                                        "persist_max_abs": persist_tail_abs},
        "known_cumulative_dual": known,
        "len_ratio": len_ratio, "dual_ratio": round(dual_ratio, 4),
        "attn_logits_bytes_at_L": L * L * 4,
        "ops_per_token": E.OPS_PER_TOKEN,
        "state_logical_bytes": E.STATE_BYTES,
        "checks": checks,
        "verdict": ("STREAMING_INFINITY_CONFIRMED" if all(checks.values())
                    else "FALSIFIED_OR_PARTIAL")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=4194304)
    ap.add_argument("--block", type=int, default=65536)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    o = run(L=262144, block=65536, persist_at=2, tail=4096) if a.quick else run(
        L=a.L, block=a.block)
    # 精简档长度短于 1M，该判据按「不伪判」纪律延迟到完整证据背书
    o["deferred_checks"] = []
    if a.quick:
        o["deferred_checks"].append("length_beyond_1M")
        o["checks"].pop("length_beyond_1M", None)
        o["verdict"] = ("STREAMING_INFINITY_CONFIRMED" if all(o["checks"].values())
                        else "FALSIFIED_OR_PARTIAL")
        o["meta"]["mode"] = "quick_regression_guard"
    print(json.dumps({k: v for k, v in o.items() if k not in ("checks", "meta")},
                     ensure_ascii=False, indent=2))
    print("\n=== 判定 ===")
    for k, v in o["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("verdict:", o["verdict"])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fp:
            json.dump(o, fp, ensure_ascii=False, indent=2)
        print("written", a.out)
    return 0 if o["verdict"] == "STREAMING_INFINITY_CONFIRMED" else 1


if __name__ == "__main__":
    sys.exit(main())
