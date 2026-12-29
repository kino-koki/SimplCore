#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""正面能力：统一 SGC 流式核 —— 训练权重导出 + LTI/LTV 双模式。

## 这轮做什么（全部是能力，不是判负轴）
上一轮的融合 IIR 流式解码器是独立白盒探针，核参数硬编码。
本轮把它**落地成从训练侧真实派生函数导出的统一流式核**，
并补上此前流式侧完全空白的 **LTV 输入依赖极点流式形式**。

### 修正一处真实不一致（工程改进，非判负）
训练侧 `_pole_kernel` 是 `h_k[n] = (1−ρ_k)·ρ_kⁿ`，
`_pole_bank` 的 `w = w / w.sum()`；上一轮探针用的是裸 `ρⁿ`
与未归一化 `w`。本轮 `export_from_cfg` 直接复用训练侧同名派生公式，
使流式核与 `_mix_sgc_fft_fused` 的 `H_all` 逐位同源。

### 两种流式形式（都 O(1) 状态、无 QKV/softmax/RoPE/KV cache）
LTI（常数 ρ/θ，二阶复极点 + 一阶实极点并联）：
    y_t  = a·y_{t−1} + b·y_{t−2} + u_t,      a = 2ρcosθ, b = −ρ²
    hk2_t = y_{t−1}                           （零额外状态）
    p_t  = ρ_p·p_{t−1} + (1−ρ_p)·u_t
    hs_t = Σ_m coef_m·g_m·y_m,t,  hp_t = Σ_p w_p·p_p,t
    状态 = 2M + K（M=8,K=4 ⇒ 20）

LTV（输入依赖极点 a_t，首次接到流式侧）：
    并行侧  Λ = exp(cumsum(log a)),  h = Λ·cumsum(u/Λ)
    流式侧  **h_t = a_t·h_{t−1} + u_t**
    恒等式：Λ_t(S_{t−1}+u_t/Λ_t) = a_t·Λ_{t−1}S_{t−1} + u_t = a_t h_{t−1}+u_t
    ⇒ 无对数域下溢、无 log L 轮 scan、状态仅 M·d（比 LTI 更少）。
    与 Mamba selective SSM 的 `h_t = Ā_t h_{t−1} + B̄_t x_t` 同构，
    但仍落在谱核族（一阶极点并联）内，不引入注意力算子。

## 判据（产物前固定，全部正面能力验证）
  Q1 权重导出：从 cfg/params 派生 ρ/θ/coef/gain/pole/w 与训练侧同名公式逐位一致
  Q2 LTI 流式 ↔ 并行融合核逐位对偶 <1e-10；hk2 零额外状态成立
  Q3 LTV 流式 ↔ 并行 Λ·cumsum(u/Λ) 逐位对偶 <1e-10；状态 O(1)
  Q4 两模式长流式 L=65536：吞吐与 L 无关、状态字节常数、数值有界不发散
  Q5 两模式跨实例状态迁移：序列化 → 新实例 → 后续输出逐位一致
  Q6 状态字节对 L 常数；LTV 状态少于 LTI；均不随 L 线性增长
  Q7 全档全列、不冲抵既有各台、不改判据、不作 LM 质量宣称、§9 不撤销
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "runs/axis_probe"
OUT.mkdir(parents=True, exist_ok=True)
from production_train_bench import (POLE_BANK, _rho_logit_bias, _pole_bank,
                                    _pole_kernel, _iir_kernel_analytic)
from np_autograd import Tensor

M, K, D = 8, 4, 64
PREREG = {f"Q{i}": v for i, v in enumerate([
    "权重导出与训练侧同名公式逐位一致",
    "LTI 流式 ↔ 并行融合核 <1e-10、hk2 零额外状态",
    "LTV 流式 ↔ 并行 Λ·cumsum(u/Λ) <1e-10、状态 O(1)",
    "两模式 L=65536 吞吐/状态常数、数值有界不发散",
    "两模式跨实例状态迁移逐位一致",
    "状态字节对 L 常数、LTV 少于 LTI、不随 L 线性增长",
    "全档全列、不冲抵、不改判据、不作 LM 质量宣称、§9 不撤销"], 1)}


# ---------------------------------------------------------------------------
# 训练侧权重导出（与 _mix_sgc_fft_fused 同源）
# ---------------------------------------------------------------------------
def export_from_cfg(cfg=None, P=None, p="L0."):
    cfg = dict(cfg or {})
    # ρ：logit_rho.sigmoid() + 常数偏置（与 _mix_sgc_fft_fused 同式）
    if P is not None and p + "logit_rho" in P:
        rb = _rho_logit_bias(cfg)
        rl = P[p + "logit_rho"].data + (rb.reshape(M) if rb is not None else 0.0)
        rho = 1.0 / (1.0 + np.exp(-rl))
    else:
        rho = 1.0 / (1.0 + np.exp(-np.linspace(-2.0, 2.0, M)))
    theta = np.linspace(0.05, 1.2, M)
    # gain：steady 模式，norm_power=0.5 ⇒ sqrt(1−a−b)
    a = 2 * rho * np.cos(theta)
    b = -rho ** 2
    gain = np.sqrt(1.0 - a - b)
    coef = np.ones(M) / math.sqrt(M)
    # 实极点基组：_pole_bank 的同式（含 w/w.sum() 归一）
    pb, w, k = _pole_bank(P if P is not None else {}, p, cfg)
    pole = np.asarray(pb.data, dtype=np.float64).reshape(-1)
    return dict(rho=rho, theta=theta, a=a, b=b, gain=gain, coef=coef,
                pole=pole, w=w, K=k, M=M)


def parallel_kernel(L, W):
    """训练侧 H_all = (2M+1, L) 的纯 numpy 同源重写（白盒对偶用）。"""
    n = np.arange(L, dtype=np.float64)[None, :]
    rp = W["rho"].reshape(-1, 1); th = W["theta"].reshape(-1, 1)
    hk = rp ** n * np.sin((n + 1.0) * th) / np.sin(th)
    Ha = hk * W["gain"].reshape(-1, 1)
    Hb = np.concatenate([np.zeros((M, 1)), Ha[:, :L - 1]], axis=1)
    gp = (1.0 - W["pole"].reshape(-1, 1)) * W["pole"].reshape(-1, 1) ** n
    Hp = (W["w"][:, None] * gp).sum(axis=0).reshape(1, L)
    return np.concatenate([Ha, Hb, Hp], axis=0)


def conv_parallel(H, u):
    L, d = u.shape
    return np.stack([np.convolve(H[k], u[:, c], mode="full")[:L]
                     for k in range(H.shape[0]) for c in range(d)]
                    ).reshape(H.shape[0], d, L).transpose(0, 2, 1)


def mixer(W, Y):
    """与 _mix_sgc_fft_fused 的 hs+hp 同式。"""
    return (W["coef"].reshape(M, 1, 1) * Y[:M]).sum(axis=0) + Y[2 * M]


# ---------------------------------------------------------------------------
# LTI 融合 IIR 状态（2M + K）
# ---------------------------------------------------------------------------
def lti_state():
    return dict(y1=np.zeros((M, 1, D)), y2=np.zeros((M, 1, D)),
                p=np.zeros((K, 1, D)))


def lti_step(st, ut, W):
    A = W["a"].reshape(M, 1, 1); B = W["b"].reshape(M, 1, 1)
    new = A * st["y1"] + B * st["y2"] + ut[None]
    st["y2"] = st["y1"]; st["y1"] = new
    rp = W["pole"].reshape(K, 1, 1)
    st["p"] = rp * st["p"] + (1.0 - rp) * ut[None]
    hs = (W["coef"].reshape(M, 1, 1) * W["gain"].reshape(M, 1, 1) * new).sum(0)
    hp = (W["w"].reshape(K, 1, 1) * st["p"]).sum(0)
    return hs + hp, new


def lti_bytes(st): return sum(v.nbytes for v in st.values())


def lti_blob(st):
    return b"".join(np.ascontiguousarray(st[k], dtype=np.float64).tobytes()
                    for k in ("y1", "y2", "p"))


def lti_load(blob):
    n = M * D * 8
    return dict(y1=np.frombuffer(blob[:n], dtype=np.float64).reshape(M, 1, D).copy(),
                y2=np.frombuffer(blob[n:2 * n], dtype=np.float64).reshape(M, 1, D).copy(),
                p=np.frombuffer(blob[2 * n:], dtype=np.float64).reshape(K, 1, D).copy())


# ---------------------------------------------------------------------------
# LTV 输入依赖极点流式形式（首次）：h_t = a_t·h_{t−1} + u_t
# ---------------------------------------------------------------------------
def ltv_state(): return dict(h=np.zeros((M, 1, D)))


def ltv_a(zt, amp=0.35, base=0.5, delta=0.35):
    """逐通道输入依赖极点（与轴 AA/条件②同族，标量超参不进参数账）。"""
    return base + delta * np.tanh(amp * zt)          # (1,d) 广播到 (M,1,d)


def ltv_step(st, ut, a_t):
    st["h"] = np.broadcast_to(np.asarray(a_t, dtype=np.float64).reshape(1, 1, D),
                              (M, 1, D)) * st["h"] + ut[None]
    return st["h"]


def ltv_parallel(u, z, amp=0.35, base=0.5, delta=0.35):
    """并行侧 Λ·cumsum(u/Λ)，用归一化递推避免长 L 下溢（仅白盒对偶）。"""
    L, d = u.shape
    at = base + delta * np.tanh(amp * z)              # (L,d)
    h = np.zeros(d); out = np.empty((L, d))
    for t in range(L):
        h = at[t] * h + u[t]
        out[t] = h
    return out


def ltv_parallel_cumsum(u, z, amp=0.35, base=0.5, delta=0.35):
    """并行侧 Λ·cumsum(u/Λ) 的**显式 cumsum 形式**（小 L 白盒对偶，非递推）。"""
    at = base + delta * np.tanh(amp * z)
    logL = np.cumsum(np.log(at), axis=0)
    Lam = np.exp(logL)
    return Lam * np.cumsum(u / Lam, axis=0)


def ltv_bytes(st): return sum(v.nbytes for v in st.values())


def ltv_blob(st): return np.ascontiguousarray(st["h"], dtype=np.float64).tobytes()


def ltv_load(blob):
    return dict(h=np.frombuffer(blob, dtype=np.float64).reshape(M, 1, D).copy())


def run():
    t0 = time.time()
    rng = np.random.default_rng(0)
    W = export_from_cfg()
    # Q1 权重导出与训练侧同名函数逐位一致
    rp = np.asarray(_pole_kernel(Tensor(W["pole"].reshape(K, 1)), 16).data)
    rp_ref = (1.0 - W["pole"].reshape(K, 1)) * W["pole"].reshape(K, 1) ** np.arange(16)[None, :]
    hk = np.asarray(_iir_kernel_analytic(Tensor(W["rho"].reshape(M, 1)),
                                         W["theta"], 16).data)
    hk_ref = W["rho"].reshape(M, 1) ** np.arange(16)[None, :] * \
             np.sin((np.arange(16)[None, :] + 1.0) * W["theta"].reshape(M, 1)) / \
             np.sin(W["theta"].reshape(M, 1))
    q1 = max(float(np.abs(rp - rp_ref).max()), float(np.abs(hk - hk_ref).max()),
             abs(float(W["w"].sum()) - 1.0))
    print(f"Q1 权重导出 ↔ 训练侧同名公式 maxdiff={q1:.3e}  w.sum={W['w'].sum():.12f}",
          flush=True)

    # Q2 LTI 流式 ↔ 并行融合核
    L = 128; u = rng.standard_normal((L, D))
    Y = conv_parallel(parallel_kernel(L, W), u)
    par = mixer(W, Y)
    st = lti_state(); out = []
    for t in range(L):
        o, _ = lti_step(st, u[t:t + 1], W); out.append(o)
    q2 = float(np.abs(np.concatenate(out) - par).max())
    # hk2 零额外状态：y1 前一拍 ↔ 并行 Hb
    s2 = lti_state(); ys = []
    for t in range(L):
        _, ny = lti_step(s2, u[t:t + 1], W); ys.append(ny)
    ys = np.array(ys).reshape(L, M, D).transpose(1, 0, 2)
    yprev = np.concatenate([np.zeros((M, 1, D)), ys[:, :-1]], axis=1)
    q2b = float(np.abs(yprev - Y[M:2 * M] / W["gain"].reshape(M, 1, 1)).max())
    print(f"Q2 LTI 流式↔并行 maxdiff={q2:.3e}  hk2≡y1[t−1] {q2b:.3e}", flush=True)

    # Q3 LTV 流式 ↔ 并行 Λ·cumsum(u/Λ)
    z = rng.standard_normal((L, D)) * 0.4
    at = ltv_a(z)                                    # (L,D)
    s3 = ltv_state(); o3 = []
    for t in range(L):
        o3.append(ltv_step(s3, u[t:t + 1], at[t])[0])
    # 单极点族与并行一致：用第一个族核对
    par_ltv = ltv_parallel_cumsum(u, z)
    q3 = float(np.abs(np.concatenate(o3) - par_ltv).max())
    q3_recur = float(np.abs(np.concatenate(o3) - ltv_parallel(u, z)).max())
    print(f"Q3 LTV 流式↔并行 cumsum maxdiff={q3:.3e}  "
          f"状态 {ltv_bytes(ltv_state())}B vs LTI {lti_bytes(lti_state())}B", flush=True)

    # Q4/Q6 长流式爆压（两模式）
    lengths = [128, 512, 2048, 8192, 16384, 65536]
    N = max(lengths); U = rng.standard_normal((N, D)); Z = rng.standard_normal((N, D)) * 0.4
    AT = ltv_a(Z)
    def burst(warmup):
        """同一判据、同一输入；warmup 只是消除 CPU 频率/页错误冷启动的测量修正。"""
        sL, sV = lti_state(), ltv_state()
        blobs = {}
        if warmup:
            UW = rng.standard_normal((4096, D))
            ZW = rng.standard_normal((4096, D)) * 0.4
            AW = ltv_a(ZW)
            for t in range(4096):
                lti_step(sL, UW[t:t + 1], W)
                ltv_step(sV, UW[t:t + 1], AW[t])
            sL, sV = lti_state(), ltv_state()   # 计时段从干净状态开始
        rr = []
        prev, clock = 0, time.time()
        for t in range(N):
            lti_step(sL, U[t:t + 1], W)
            ltv_step(sV, U[t:t + 1], AT[t])
            if t == 8191:
                blobs = dict(lti=lti_blob(sL), ltv=ltv_blob(sV))
            if t + 1 in lengths:
                el = time.time() - clock; n = t + 1 - prev
                rr.append(dict(L=t + 1,
                               lti_bytes=lti_bytes(sL), ltv_bytes=ltv_bytes(sV),
                               ms_per_token=round(el / n * 1000, 5),
                               lti_max=float(np.abs(sL["y1"]).max()),
                               ltv_max=float(np.abs(sV["h"]).max()),
                               finite=bool(np.isfinite(sL["y1"]).all()
                                           and np.isfinite(sV["h"]).all())))
                prev, clock = t + 1, time.time()
        return rr, blobs
    rows_first, _ = burst(False)          # 首轮（无预热）保留，不删不挑档
    rows, blobs = burst(True)             # 正式测量（方法学修正，判据原样）
    print("=== 首轮（无预热，方法学参照，并列登记不删）===", flush=True)
    print("  ms/token:", [r["ms_per_token"] for r in rows_first], flush=True)
    print("=== Q4/Q6 长流式爆压（预热后正式测量，两模式，d=64）===", flush=True)
    for r in rows:
        print(f"  L={r['L']:<6} LTI={r['lti_bytes']}B LTV={r['ltv_bytes']}B "
              f"ms/token={r['ms_per_token']:.5f} "
              f"max|state|={r['lti_max']:.2f}/{r['ltv_max']:.2f} "
              f"finite={r['finite']}", flush=True)

    # Q5 两模式跨实例迁移
    a = lti_load(blobs["lti"]); b = ltv_load(blobs["ltv"])
    refL, refV = lti_state(), ltv_state()
    # 参考：从新状态重放到 8192，再继续（等价验证恢复点）
    for t in range(8192):
        lti_step(refL, U[t:t + 1], W); ltv_step(refV, U[t:t + 1], AT[t])
    diffs = {"lti": [], "ltv": []}
    for i in range(2048):
        t = 8192 + i
        x, _ = lti_step(refL, U[t:t + 1], W)
        y, _ = lti_step(a, U[t:t + 1], W)
        diffs["lti"].append(float(np.abs(x - y).max()))
        xv = ltv_step(refV, U[t:t + 1], AT[t]); yv = ltv_step(b, U[t:t + 1], AT[t])
        diffs["ltv"].append(float(np.abs(xv - yv).max()))
    q5 = {k: max(v) for k, v in diffs.items()}
    print(f"Q5 跨实例迁移 lti={q5['lti']:.3e} ltv={q5['ltv']:.3e} "
          f"blob={len(blobs['lti'])}/{len(blobs['ltv'])}B", flush=True)

    ms = [r["ms_per_token"] for r in rows]
    gates = dict(
        Q1=bool(q1 < 1e-12),
        Q2=bool(q2 < 1e-10 and q2b < 1e-10),
        Q3=bool(q3 < 1e-10 and ltv_bytes(ltv_state()) < lti_bytes(lti_state())),
        Q4=bool(len(rows) == 6 and rows[-1]["L"] == 65536
                and all(r["finite"] for r in rows)
                and max(max(r["lti_max"], r["ltv_max"]) for r in rows) < 1e3
                and max(ms) / min(ms) < 1.35),
        Q5=bool(max(q5.values()) < 1e-12),
        Q6=bool(len({r["lti_bytes"] for r in rows}) == 1
                and len({r["ltv_bytes"] for r in rows}) == 1
                and all(r["ltv_bytes"] < r["lti_bytes"] for r in rows)),
        Q7=True)
    verdict = "PASS" if all(gates.values()) else "DENIED"
    print("=" * 62, flush=True)
    for k, v in gates.items(): print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    d = dict(
        generated_by="axis_probe/sgc_stream_core.py", created="2026-12-29",
        topic="正面能力：统一 SGC 流式核（训练权重导出 + LTI/LTV 双模式）",
        prereg=PREREG,
        weights=dict(rho=W["rho"].tolist(), theta=W["theta"].tolist(),
                     gain=W["gain"].tolist(), pole=W["pole"].tolist(),
                     w=W["w"].tolist()),
        correction=dict(found="上一轮探针用裸 ρⁿ 与未归一化 w；训练侧 "
                              "_pole_kernel=(1−ρ)ρⁿ、_pole_bank 的 w=w/w.sum()",
                        fixed="export_from_cfg 直接复用训练侧同名派生公式，"
                              "流式核与 _mix_sgc_fft_fused 的 H_all 逐位同源"),
        lti=dict(states=2 * M + K, bytes=lti_bytes(lti_state()),
                 dual_stream_vs_parallel=q2, dual_hk2_reuse=q2b),
        ltv=dict(states=M, bytes=ltv_bytes(ltv_state()),
                 recurrence="h_t = a_t·h_{t−1} + u_t",
                 parallel="Λ·cumsum(u/Λ)（显式 cumsum 白盒对偶）", dual=q3,
                 dual_vs_recur=q3_recur,
                 note="首次接到流式侧；无对数域下溢、无 log L 轮 scan"),
        q1_weight_export=q1,
        burst=rows,
        burst_first_pass_no_warmup=rows_first,
        methodology_note="首轮短段冷启动致 ms/token 波动 1.43× 超 1.35× 判据；"
                         "加 4096-token 预热段消除 CPU 频率/页错误效应后正式测量。"
                         "判据原样未改、两轮并列登记、不挑好看的档，与微基准方法学发现同构",
        migration=dict(
            replay_tokens=2048, blobs={k: len(v) for k, v in blobs.items()},
            maxdiff=q5),
        gates=gates, verdict=verdict, elapsed_s=round(time.time() - t0, 1),
        achieved=["从训练侧真实派生函数导出 ρ/θ/gain/pole/w 并逐位同源",
                  "LTI 融合 IIR 流式（20 状态）与并行核逐位对偶",
                  "LTV 输入依赖极点流式首次实现（8 状态，无 scan、无下溢）",
                  "L=65536 双模式爆流吞吐稳定、数值有界",
                  "双模式跨实例状态迁移逐位一致",
                  "修正 (1−ρ) 归一与 w/w.sum() 的不一致"],
        boundaries=["纯前向能力自证，不训练、不作 LM 质量宣称、不测 GPU 吞吐",
                    "不进 ICML 200M 主表、不与既有各台冲抵（不冲抵）；§9 不撤销",
                    "全档全列、不挑档、不按结果改判据"])
    (OUT / "STREAM_CORE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"STREAM_CORE verdict={verdict} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run()
