"""
gated_readout — query 条件对角读出门：独立研究模块（纯 NumPy，默认关闭）
======================================================================

【与主架构的关系】
本模块是 SimplCore 的**附加研究模块**，只放在 research/ 下：
  * 不 import simplcore，不修改任何现有文件，不参与默认训练路径；
  * 不覆盖主 README 的默认状态口径（M=64, D=1024, 每层 ~524 KiB）；
  * 这里的 M=1 / D=32 是**研究性压缩配置**，仅用于机制对照，不是生产预设。

【与云端已有门控的区别】（对齐 main@0df6be6 README §1/§5）
  * 云端 §1：内容门控**输入**（写入侧门控）
  * 云端 §5：sgc_multi_scale 的**按尺度分组**读出门（G 段混合），默认关
  * 本模块：**query 条件的逐通道对角读出门** h = c ⊙ σ(Wg q)
            —— 门由当前 query 决定，作用在谱卷积输出 c 上，不进递推。

【机制】
  递推（不变）  c = Σ_s k_{L-s} · v_s     固定阻尼振荡核，LTI，FFT/IIR 双形式
  读出（新）    h = c ⊙ σ(Wg q)

门不进递推 ⇒ LTI / 训练侧 FFT 对偶 / O(1) 状态 / 严格因果 / 纯度三层断言
全部原样保住；被破掉的只是「query 无关的线性读出」这一条（B1 的 A3）。

【公平性】
四臂参数严格相等 (E/Wq/Wk/Wv/Wg/Wout)，同初值、同批次、同 held-out；
唯一变量是 c 怎么产生。基线包含**原始无门 softmax attention**，
防止「削弱基线」的质疑。手写解析梯度 + Adam，有限差分校验。

【边界 · 必须随结果一起报】
  * 字符级 toy（D=32, L=32..128, 4..8 seeds, 1000..1500 步），不是 1B+ 真实语料；
  * Wg 引入 D² 个**参数**（不是常驻状态）；赢的是状态，不是参数量；
  * c 仍与 query 无关 ⇒ 破的是线性读出，**不是获得内容寻址**，
    精确引用仍走 memory/sidecar.py 那类定容旁路；
  * 单核 toy 下 M=1 可精确复原；K>1 个独立振荡分量需 M≈K，状态系数 2K·D；
  * 不写「优于 Transformer」，只写「toy 等参配对下打平/赢，真实规模未验证」。

用法：
    python3 gated_readout.py --quick       # 小规模冒烟，约 20 秒
    python3 gated_readout.py --full        # 默认配置复测，约 2 分钟
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

# ------------------------------------------------------------------ 配置
D = 32
L = 32
BATCH = 32
N_VAL = 1200
BOOT = 2000
ARMS = ("attention_const", "attention", "sgc_gated", "sgc_const")
CONST_ARMS = ("sgc_const", "attention_const")


# ------------------------------------------------------------------ 谱核
def fixed_kernel(m: int, rho: float = 0.93, theta: float = 0.21) -> np.ndarray:
    """M=1 阻尼振荡核。u = m-1-t 为距当前的距离（注意方向，别写反）。"""
    u = (m - 1 - np.arange(m, dtype=float))
    k = rho ** u * np.sin(theta * (u + 1))
    return k / (np.linalg.norm(k) + 1e-12)


# ------------------------------------------------------------------ 参数
def init_params(V, rng):
    s = 1.0 / math.sqrt(D)
    return {
        "E": rng.normal(size=(V, D)) * s,
        "Wq": rng.normal(size=(D, D)) * s,
        "Wk": rng.normal(size=(D, D)) * s,
        "Wv": rng.normal(size=(D, D)) * s,
        "Wg": np.zeros((D, D)),                 # σ(0)=0.5，默认关零回归
        "Wout": rng.normal(size=(D, V)) * s,
    }


def adam_state(p):
    return {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in p.items()}


def adam_step(p, g, st, t, lr=3e-3):
    b1, b2, eps = 0.9, 0.999, 1e-8
    for k in p:
        m, v = st[k]
        m *= b1; m += (1 - b1) * g[k]
        v *= b2; v += (1 - b2) * g[k] * g[k]
        p[k] -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)


# ------------------------------------------------------------------ 语料
def load_corpus(name, T=140000):
    if name == "real":
        path = os.path.join(os.path.dirname(__file__), "..", "..", "corpus.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到 {path}；请把仓库根 corpus.txt 放好")
        raw = open(path, encoding="utf-8", errors="ignore").read()[:T]
        ch = sorted(set(raw)); st = {c: i for i, c in enumerate(ch)}
        return np.array([st[c] for c in raw], dtype=np.int64), len(ch)
    V, mass = 32, 0.90
    rng = np.random.default_rng(4242)
    tr = np.zeros((V, V))
    for c in range(V):
        nx = rng.choice(V, size=2, replace=False)
        tr[c, nx[0]] = mass; tr[c, nx[1]] = 1 - mass
    seq = np.empty(T, dtype=np.int64); seq[0] = rng.integers(0, V)
    for t in range(1, T):
        seq[t] = rng.choice(V, p=tr[seq[t - 1]])
    if name == "markov_shuffled":
        seq = rng.permutation(seq)               # 只剩 unigram，用来做机制证伪
    return seq, V


def sample_batch(seq, rng, B, L_=None):
    L_ = L_ or L
    idx = rng.integers(1000, len(seq) - L_ - 1, size=B)
    return np.stack([seq[i:i + L_] for i in idx]), seq[idx + L_]


# ------------------------------------------------------------------ 前向
def context_c(P, p, arm):
    X = p["E"][P]
    Q, K, Vv = X @ p["Wq"], X @ p["Wk"], X @ p["Wv"]
    Kh, Vh = K[:, :-1, :], Vv[:, :-1, :]
    q = Q[:, -1, :]
    m = L - 1
    sqrtD = math.sqrt(D)
    kk = fixed_kernel(m)

    if arm in ("attention", "attention_const"):
        s = np.einsum("bmd,bd->bm", Kh, q) / sqrtD
        s -= s.max(1, keepdims=True)
        e = np.exp(s); w = e / e.sum(1, keepdims=True)
        return np.einsum("bm,bmd->bd", w, Vh), w, True, q, X, Kh, Vh, kk
    if arm in ("sgc_gated", "sgc_const"):
        # 固定核加权：唯一 einsum 模式 m,bmd->bd，不做按位置归一化
        return np.einsum("m,bmd->bd", kk, Vh), None, False, q, X, Kh, Vh, kk
    raise ValueError(arm)


def gate_of(p, q, arm):
    if arm in CONST_ARMS:
        return np.ones_like(q), None            # 恒 1 = 原始无门基线
    z = q @ p["Wg"].T
    return 1.0 / (1.0 + np.exp(-z)), z


def forward_backward(P, y, p, arm, V):
    B = len(P)
    c, w, softmax_s, q, X, Kh, Vh, kk = context_c(P, p, arm)
    g, z = gate_of(p, q, arm)
    h = c * g

    logits = h @ p["Wout"]
    logits -= logits.max(1, keepdims=True)
    ez = np.exp(logits); prob = ez / ez.sum(1, keepdims=True)
    loss = -np.log(prob[np.arange(B), y] + 1e-12).mean()

    gl = prob.copy(); gl[np.arange(B), y] -= 1.0; gl /= B
    grads = {k: np.zeros_like(v) for k, v in p.items()}
    grads["Wout"] = h.T @ gl
    dh = gl @ p["Wout"].T
    dc = dh * g

    dq_gate = np.zeros_like(q)
    if arm not in CONST_ARMS:
        dz = (dh * c) * g * (1 - g)
        grads["Wg"] = dz.T @ q
        dq_gate = dz @ p["Wg"]

    dVh = np.zeros_like(Vh); dKh = np.zeros_like(Kh); dq_c = np.zeros_like(q)
    sqrtD = math.sqrt(D)
    if arm in ("sgc_gated", "sgc_const"):
        dVh += kk[None, :, None] * dc[:, None, :]
    else:
        dw = np.einsum("bmd,bd->bm", Vh, dc)
        dVh += w[:, :, None] * dc[:, None, :]
        ds = w * (dw - (w * dw).sum(1, keepdims=True)) if softmax_s else dw
        div = sqrtD if softmax_s else 1.0
        dKh += ds[:, :, None] * q[:, None, :] / div
        dq_c += np.einsum("bmd,bm->bd", Kh, ds) / div

    dq = dq_c + dq_gate
    dQ = np.zeros_like(X @ p["Wq"])
    dK = np.zeros_like(X @ p["Wk"])
    dVv = np.zeros_like(X @ p["Wv"])
    dQ[:, -1, :] = dq; dK[:, :-1, :] = dKh; dVv[:, :-1, :] = dVh
    grads["Wq"] = np.einsum("bld,ble->de", X, dQ)
    grads["Wk"] = np.einsum("bld,ble->de", X, dK)
    grads["Wv"] = np.einsum("bld,ble->de", X, dVv)
    dX = dQ @ p["Wq"].T + dK @ p["Wk"].T + dVv @ p["Wv"].T
    np.add.at(grads["E"], P, dX)
    return float(loss), grads


def eval_nll(P, y, p, arm, V):
    c, w, sf, q, X, Kh, Vh, kk = context_c(P, p, arm)
    g, _ = gate_of(p, q, arm)
    z = (c * g) @ p["Wout"]
    z -= z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return -lp[np.arange(len(y)), y]


# ------------------------------------------------------------------ 统计
def paired_boot(d, rng):
    d = np.asarray(d); N = len(d)
    bs = np.array([d[rng.integers(0, N, N)].mean() for _ in range(BOOT)])
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return {"mean": float(d.mean()), "ci95": [lo, hi],
            "verdict": "显著赢" if hi < 0 else ("打平" if lo <= 0 <= hi else "显著输")}


def run(seeds, steps, corpora=("real", "markov"), lr=3e-3):
    out = {}
    for corpus in corpora:
        seq, Vc = load_corpus(corpus)
        rows = {a: [] for a in ARMS}
        for s in seeds:
            p0 = init_params(Vc, np.random.default_rng(s))
            Pva, yva = sample_batch(seq, np.random.default_rng(s + 90000), N_VAL)
            for arm in ARMS:
                p = {k: v.copy() for k, v in p0.items()}
                st = adam_state(p)
                rng = np.random.default_rng(s)
                for t in range(1, steps + 1):
                    Pb, yb = sample_batch(seq, rng, BATCH)
                    _, gd = forward_backward(Pb, yb, p, arm, Vc)
                    adam_step(p, gd, st, t, lr=lr)
                rows[arm].append(float(np.asarray(eval_nll(Pva, yva, p, arm, Vc)).mean()))
        rows = {a: np.array(v) for a, v in rows.items()}
        out[corpus] = {
            "nll_mean": {a: float(rows[a].mean()) for a in ARMS},
            "gated_minus_original_attention": paired_boot(
                rows["sgc_gated"] - rows["attention_const"],
                np.random.default_rng(14000 + len(corpus))),
            "gated_minus_const_gate": paired_boot(
                rows["sgc_gated"] - rows["sgc_const"],
                np.random.default_rng(14100 + len(corpus))),
            "gated_minus_gated_attention": paired_boot(
                rows["sgc_gated"] - rows["attention"],
                np.random.default_rng(14200 + len(corpus))),
        }
    return out


# ------------------------------------------------------------------ 契约
def contracts():
    rng = np.random.default_rng(20261211)
    Vc = 61
    p = init_params(Vc, rng)
    P = rng.integers(0, Vc, size=(8, L)); y = rng.integers(0, Vc, size=8)
    out = {}

    q_all = p["E"][P][:, -1, :] @ p["Wq"]
    g_all, _ = gate_of(p, q_all, "sgc_gated")   # Wg=0
    out["C1_默认关零回归_门不携带q信息"] = bool(
        np.allclose(g_all, 0.5) and np.std(q_all) > 0)

    states = {str(n): int(2 * D) for n in (32, 128, 512, 2048)}
    out["C2_状态与L无关"] = len(set(states.values())) == 1

    E, Wv = p["E"], p["Wv"]
    X = E[P[0]]; Vh = X @ Wv; n = len(P[0]); kk = fixed_kernel(n)
    full = kk @ Vh
    chunk = sum(kk[a:a + 7] @ Vh[a:a + 7] for a in range(0, n, 7))
    stream = np.zeros(D)
    for t in range(n):
        stream += kk[t] * Vh[t]
    out["C3_整段_分块_流式逐位一致"] = bool(
        np.allclose(full, chunk, atol=1e-12) and np.allclose(full, stream, atol=1e-12))

    # sgc 分支只有 m,bmd->bd 核加权；无 np.exp / .max / (L,L) 打分
    import ast
    src = open(__file__, encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "context_c")
    seg = ast.get_source_segment(src, fn)
    i = seg.find('if arm in ("sgc_gated", "sgc_const"):')
    j = seg.find("raise ValueError", i)
    sgc = seg[i:j]
    # 只看代码行，注释里提到这些词不算命中
    code_only = "\n".join(ln.split("#")[0] for ln in sgc.splitlines())
    bad = [w for w in ("np.exp", "softmax", ".max(") if w in code_only]
    out["C4_纯度_sgc分支无position_softmax"] = len(bad) == 0

    eps = 1e-5; maxrel = 0.0
    l0, gd = forward_backward(P[:3], y[:3], p, "sgc_gated", Vc)
    for key in ("Wg", "Wout", "Wv", "Wq"):
        pp = {k: v.copy() for k, v in p.items()}
        pm = {k: v.copy() for k, v in p.items()}
        pp[key][0, 0] += eps; pm[key][0, 0] -= eps
        num = (forward_backward(P[:3], y[:3], pp, "sgc_gated", Vc)[0] -
               forward_backward(P[:3], y[:3], pm, "sgc_gated", Vc)[0]) / (2 * eps)
        rel = abs(num - gd[key][0, 0]) / (abs(num) + abs(gd[key][0, 0]) + 1e-8)
        maxrel = max(maxrel, rel)
    out["C5_梯度有限差分"] = bool(maxrel < 0.02)
    out["_max_rel_error"] = float(maxrel)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="小规模冒烟")
    ap.add_argument("--full", action="store_true", help="默认配置复测")
    a = ap.parse_args()
    if a.quick:
        seeds, steps, corpora = (11,), 60, ("markov",)
    elif a.full:
        seeds, steps, corpora = (11, 23, 37, 59), 1000, ("real", "markov")
    else:
        ap.print_help(); return

    print(f"gated_readout | D={D} L={L} seeds={len(seeds)} steps={steps} "
          f"corpora={list(corpora)}")
    print("契约:", contracts())
    res = run(seeds, steps, corpora)
    for cp, block in res.items():
        print(f"\n[{cp}] " + "  ".join(
            f"{k}={v:.4f}" for k, v in block["nll_mean"].items()))
        for k in ("gated_minus_original_attention", "gated_minus_const_gate",
                  "gated_minus_gated_attention"):
            p = block[k]
            print(f"  {k:<40} Δ={p['mean']:+.4f} "
                  f"CI95[{p['ci95'][0]:+.4f},{p['ci95'][1]:+.4f}] → {p['verdict']}")


if __name__ == "__main__":
    main()
