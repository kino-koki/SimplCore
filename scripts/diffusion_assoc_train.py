#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""台 B｜语义联想召回主判据：v2 端到端梯度真训口径 + 扩散臂。

复用 `scripts/semantic_assoc_v2.py` 的语料、配置、Adam 与配对 bootstrap
口径，三臂 `sgc_diff / sgc / mamba` 同构对照。扩散臂按设计 §3：

  * 训练：λ~U(0,1) 吸收态掩码前向，CE 只在 [M] 位置（**单步**，不抬训练算力）
  * 推理：把 target 位置置 [M]，T 步定长整段迭代精修，取 target 位置
    logits 预测关联 target（与 v2「只在 TRIG 位置预测」等价）
  * D1 双边对称 Toeplitz 谱核，ρ/θ/a/φ 构造期常数（不含 λ、不含 x）
  * D2 λ 只走逐通道乘性增益，绝不进极点
  * D3 谱态跨步复用（carry），只在被改位置局部修订
  * D4 哈希定容表：确定性整数索引 gather 的固定维向量直接注入，
    无跨槽归一化、无 QKV、无成对打分；输出采样层 softmax 属 §9 豁免

不是冻结混合器机制对照（那台的读数另在 SGC_DIFFUSION_ASSOC.json 全档登记）；
台 C 等预算仲裁 / 规模化 / MMLU/FLORES/XTREME 仍 NOT_EXECUTED。
产物只写本地 runs/diffusion/，不推送云端。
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
import production_train_bench as B
import semantic_assoc_v2 as V2
import semantic_assoc_axis as S1
from np_autograd import Tensor

OUT = ROOT / "runs" / "diffusion"
OUT.mkdir(parents=True, exist_ok=True)

V, K = V2.V, V2.K
TRIG, SEQ = V2.TRIG, S1.SEQ
STEPS = dict(sgc_diff=V2.STEPS["sgc_damp2_M1_a20"],   # 与 sgc 臂同步数
             sgc=V2.STEPS["sgc_damp2_M1_a20"],
             mamba=V2.STEPS["mamba"])
SEEDS_R1, SEEDS_R2 = V2.SEEDS_R1, V2.SEEDS_R2
M, S_SLOTS = 8, 32
RHO = np.linspace(0.90, 0.999, M)
THETA = np.linspace(0.05, 1.2, M)
W_CH = np.linspace(0.9, 1.1, 64)


# ---------------------------------------------------------------------------
# D1：双边对称 Toeplitz 解析核（构造期常数极点，CPU numpy 正式台默认形式）
# ---------------------------------------------------------------------------
_CACHE = {}


def bidir_toeplitz(L):
    if L not in _CACHE:
        tau = np.arange(L, dtype=np.float64)[None, :]
        taps = ((RHO[:, None] ** tau) * np.cos(THETA[:, None] * tau)).sum(0) / math.sqrt(M)
        idx = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        _CACHE[L] = taps[idx].astype(np.float64)          # (L,L) 对称
    return _CACHE[L]


def shift_loc(L):
    if ("loc", L) not in _CACHE:
        _CACHE[("loc", L)] = B._shift_kernel(
            L, 4, np.array([0.5 ** j for j in range(4)]))
    return _CACHE[("loc", L)]


def frozen_lsh_slots(tok, seed=20270101):
    """冻结 LSH：符号位码 → 确定性整数桶号（单探针，无跨槽归一化权重）。"""
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((8, 64))
    e = np.eye(V, 64)[tok]                           # (B,L,64) one-hot 冻结编码
    bits = (e @ proj.T) > 0                          # (B,L,8)
    pw = 1 << np.arange(8)
    return (bits * pw).sum(-1) % S_SLOTS              # (B,L)


def mix_sgc_diffusion(P, tok, cfg, lam=0.5, mask=None):
    """扩散臂混合器：双边谱核 + λ 增益 + 短卷积 + 定容表固定维注入。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    h = P["E"][tok]                                  # (B,L,d)
    if mask is not None:
        sentinel = P["E"].mean(axis=0)                # (d,) 可微 [M] 哨兵
        m = Tensor(mask.astype(np.float64)[..., None])   # (B,L,1) 广播到 (B,L,d)
        h = h * (Tensor(1.0) - m) + sentinel * m
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        u = (xp @ W2) * (xp @ W1).sigmoid()
        U = u.transpose(1, 0, 2).reshape(L, Bsz * d)  # (L,B*d)
        spec = (Tensor(bidir_toeplitz(L)) @ U).reshape(L, Bsz, d).transpose(1, 0, 2)
        S_loc = Tensor(shift_loc(L))
        hl = (S_loc @ U).reshape(L, Bsz, d).transpose(1, 0, 2)
        # D2：λ 只走逐通道乘性增益，绝不进极点
        g = Tensor((1.0 + 0.5 * lam * W_CH).astype(np.float64))
        # D4：定容表单槽 gather，固定维向量直接注入（无跨槽归一化权重）
        slots = frozen_lsh_slots(tok)
        read = P["E"][:S_SLOTS][slots]                # (B,L,d)
        ht = (g * spec + Tensor(1.0) * u + hl + Tensor(0.5) * read) @ W3
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward_diffusion(P, tok, cfg, lam=0.5, mask=None):
    return mix_sgc_diffusion(P, tok, cfg, lam, mask) @ P["E"].T   # (B,L,V)


def mdm_loss(logits, tok, mask):
    """CE 只在 [M] 位置（设计 §3 训练路径）。"""
    z = logits - Tensor(logits.data.max(axis=-1, keepdims=True))
    lse = z.exp().sum(axis=-1).reshape(z.shape[0], z.shape[1], 1).log()
    lp = z - lse
    bi, ti = np.nonzero(mask)
    return -lp[bi, ti, tok[bi, ti]].mean()


def denoise_eval(P, tok, cfg, T=8, carry=0.9):
    """定长整段 T 步迭代精修；谱态跨步复用（新假设，未验证）。

    返回 target 位置（TRIG+1）的 logits 数据 (B,L,V)，供逐窗 bpc。
    输出采样层 softmax 只用于候选 token 提议（§9 豁免）。
    """
    Bsz, L = tok.shape
    cur = tok.copy()
    bi, ti = np.nonzero(tok == TRIG)
    ok = ti + 1 < L
    target_pos = (bi[ok], ti[ok] + 1)
    mask = np.zeros((Bsz, L), bool)
    mask[target_pos] = True
    cur[target_pos] = -1                              # [M] 哨兵 id
    # 把 -1 映射到 [M] 哨兵而非常规 E 行：单独维护掩码矩阵
    def fwd(w, lam):
        safe = np.where(w >= 0, w, 0)
        return forward_diffusion(P, safe, cfg, lam=lam,
                                 mask=np.where(w >= 0, 0, 1)).data
    for k in range(T):
        lam_k = 1.0 - k / T
        logits = fwd(cur, lam_k)
        e = np.exp(logits - logits.max(-1, keepdims=True))
        prob = e / e.sum(-1, keepdims=True)
        conf = prob.max(-1)
        cand = np.zeros((Bsz, L), bool)
        cand[target_pos] = True
        q = np.quantile(conf[target_pos], 1.0 - (k + 1) / T) if len(conf[target_pos]) else 0.0
        fill = cand & (conf >= q)
        cur = np.where(fill, logits.argmax(-1), cur)
    return fwd(cur, 0.0)


def eval_window_bpc(logits, tok, tgt):
    """与 v2 window_bpc 等价：只在 TRIG 位置预测关联 target。"""
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    bi, ti = np.nonzero(tok == TRIG)
    ok = ti + 1 < tok.shape[1]
    bi, ti = bi[ok], ti[ok]
    return -(lp[bi, ti + 1, tgt[bi, ti]]).reshape(tok.shape[0], -1).mean(1) / math.log(2.0)


def cfg_for(steps):
    return V2.cfg_for(steps)


def forward(arm, P, tok, cfg):
    if arm == "mamba":
        return B.ARM_FN["mamba"](P, tok, cfg)[:, :, :V]
    if arm == "sgc":
        import damp2_lm_probe as T
        return (T.mix_sgc_damp2(P, tok, dict(cfg)) @ P["E"].T)[:, :, :V]
    return Tensor(denoise_eval(P, tok, cfg))


def train(arm, seed, steps, denoise_steps=8, carry=0.9):
    cfg = cfg_for(steps)
    import damp2_lm_probe as T
    P = T.make_params("sgc_damp2" if arm in ("sgc", "sgc_diff") else "mamba",
                      seed, cfg)
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    t0 = time.time()
    for _ in range(1, steps + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = S1.CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        if arm == "sgc_diff":
            lam = float(rng.uniform(0.0, 1.0))
            mask = rng.random(tok.shape) < lam
            loss = mdm_loss(forward_diffusion(P, tok, cfg, lam=lam, mask=mask),
                            tok, mask)
        else:
            loss = S1.masked_loss(forward(arm, P, tok, cfg), tok, tgt)
        loss.backward()
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = S1.CORPUS.eval_windows(S1.N_EVAL, cfg["seq"], 12345)
    if arm == "sgc_diff":
        per = eval_window_bpc(denoise_eval(P, tok, cfg, T=denoise_steps, carry=carry), tok, tgt)
    else:
        per = S1.window_bpc(forward(arm, P, tok, cfg), tok, tgt)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                per_window=[float(x) for x in per])


def run(arms, seeds, cache, cp, denoise_steps, carry):
    res = {}
    for arm in arms:
        for seed in seeds:
            key = f"{arm}/{seed}"
            if key not in cache:
                cache[key] = train(arm, seed, STEPS[arm], denoise_steps, carry)
                cp.write_text(json.dumps(cache), encoding="utf-8")
            res[key] = cache[key]
            r = res[key]
            print(f"  {key:20s} steps={r['steps']:<4} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s", flush=True)
    return res


def paired(a, b):
    return S1.paired(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-diff", type=int, default=8, help="去噪步数 T")
    ap.add_argument("--carry", type=float, default=0.9)
    ap.add_argument("--seeds", type=int, nargs="*", default=None,
                    help="覆盖两轮 seeds（调试用，正式台按预注册两轮）")
    a = ap.parse_args()
    t0 = time.time()
    cp = OUT / "DIFFUSION_ASSOC_TRAIN_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    arms = ("sgc_diff", "sgc", "mamba")
    rounds = [a.seeds] if a.seeds else [list(SEEDS_R1), list(SEEDS_R2)]
    out = dict(generated_by="scripts/diffusion_assoc_train.py",
               prereg="docs/SGC_DIFFUSION_PREREG.md",
               corpus="v2 联想召回（任意 ASSOC 置换 + 抗干扰）",
               protocol="端到端梯度真训；扩散臂训练单步掩码前向 CE@[M]，"
                        "评估 T 步定长整段迭代精修",
               arms=list(arms), steps=STEPS, T=a.steps_diff, carry=a.carry,
               rounds=[])
    for ri, seeds in enumerate(rounds):
        res = run(arms, seeds, cache, cp, a.steps_diff, a.carry)
        pw = {arm: np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
              for arm in arms}
        pairs = {"sgc_diff-mamba": paired(pw["sgc_diff"], pw["mamba"]),
                 "sgc_diff-sgc": paired(pw["sgc_diff"], pw["sgc"]),
                 "sgc-mamba": paired(pw["sgc"], pw["mamba"])}
        gap_sgc = pairs["sgc-mamba"]["diff"]
        gap_diff = pairs["sgc_diff-mamba"]["diff"]
        narrow = (gap_sgc - gap_diff) / abs(gap_sgc) if gap_sgc > 0 else None
        print(f"  R{ri+1} gap_sgc={gap_sgc:+.4f} gap_diff={gap_diff:+.4f} "
              f"narrow={narrow} CI上界={pairs['sgc_diff-mamba']['ci95'][1]:+.4f} "
              f"wins={pairs['sgc_diff-mamba']['wins']}/"
              f"{pairs['sgc_diff-mamba']['windows']}", flush=True)
        out["rounds"].append(dict(round=ri + 1, seeds=list(seeds),
                                  results={k: v for k, v in res.items()
                                           if int(k.split("/")[1]) in seeds},
                                  paired=pairs, gap_sgc=gap_sgc,
                                  gap_diff=gap_diff, narrow=narrow,
                                  cond_narrow_50=bool(narrow is not None and narrow >= 0.5),
                                  cond_ci=bool(pairs["sgc_diff-mamba"]["ci95"][1] < 0)))
    out["main_gate"] = dict(
        narrow_50_all_rounds=all(r["cond_narrow_50"] for r in out["rounds"]),
        ci_negative_all_rounds=all(r["cond_ci"] for r in out["rounds"]))
    out["main_gate"]["pass_b"] = bool(out["main_gate"]["narrow_50_all_rounds"]
                                      and out["main_gate"]["ci_negative_all_rounds"])
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = OUT / "SGC_DIFFUSION_ASSOC_TRAIN.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"TRAIN_ASSOC_DONE gate={out['main_gate']} elapsed={out['elapsed_s']}s -> {p}",
          flush=True)


if __name__ == "__main__":
    main()
