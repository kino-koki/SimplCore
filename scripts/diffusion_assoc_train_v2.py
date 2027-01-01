#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""台 B 第二轮：接线修复后的扩散臂，v2 端到端梯度真训主判据。

预注册：`docs/SGC_DIFFUSION_V2_PREREG.md`（产物前写死，产出后不改）。
接线验收：`scripts/diffusion_v2_wiring_check.py`（G1~G6，先于判定）。

相对第一轮 `diffusion_assoc_train.py` 修复的断层：
  * D3 谱态跨步复用真正接进 denoise_eval_v2（free_response + iir_increment）；
  * D4 五项接进真训臂：可学习定容表 HT、check_gain 严格逐槽校验门、
    collision_theta 高频碰撞槽选择性淘汰、POLE_BANK 固定实极点基组、
    short_depthwise SGC 原生短程深度因果卷积读出；
  * 掩码位不再携带 token 0 身份：嵌入用 E.mean 哨兵覆盖，哈希槽用
    专用 MASK_SLOT 且 one-hot 在掩码位全零（读出恒零、梯度恒零）；
  * 训练与评估共用同一 forward_diffusion_v2 入口与同一 [M] 哨兵语义。

不改写、不删除第一轮任何读数；sgc/mamba 的 564/405 步读数只读既有
cache（同实现、同配置、同 seeds、同评估窗），不重算、不挑档。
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
import diffusion_sgc_numpy as DN
from np_autograd import Tensor

OUT = ROOT / "runs" / "diffusion"
OUT.mkdir(parents=True, exist_ok=True)
V, K = V2.V, V2.K
TRIG, SEQ = V2.TRIG, S1.SEQ
SEEDS_R1, SEEDS_R2 = V2.SEEDS_R1, V2.SEEDS_R2
STEPS_MAIN = dict(sgc_diff_v2=564, sgc=564, mamba=405)
STEPS_BUDGET = dict(sgc_diff_v2=2256, sgc=2256)
M, S_SLOTS = 8, 32
MASK_SLOT = S_SLOTS - 1                 # 专用 [M] 桶（不接收 cue 身份）
MASK_ID = -1
RHO = np.linspace(0.90, 0.999, M)
THETA = np.linspace(0.05, 1.2, M)
W_CH = np.linspace(0.9, 1.1, 64)
POLE_BANK = (0.0, 0.5, 0.9, 0.99)     # D4 固定实极点基组，构造期常数
CHECK_GAIN = 12.0                      # D4 严格逐槽校验门
COLLISION_THETA = 2.0                  # D4 高频碰撞槽选择性淘汰阈值
TD = 64                                # 冻结 tag 维度
T_DENOISE, CARRY = 8, 0.9

_CACHE: dict = {}


def bidir_toeplitz(L):
    if ("toep", L) not in _CACHE:
        tau = np.arange(L, dtype=np.float64)[None, :]
        taps = ((RHO[:, None] ** tau) * np.cos(THETA[:, None] * tau)).sum(0) / math.sqrt(M)
        idx = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
        _CACHE[("toep", L)] = taps[idx]
    return _CACHE[("toep", L)]


def short_depthwise_kernel(L):
    """D4：SGC 原生短程深度因果卷积读出（常数矩阵，无归一化权重）。"""
    if ("short_depthwise", L) not in _CACHE:
        _CACHE[("short_depthwise", L)] = B._shift_kernel(
            L, 4, np.array([0.5 ** j for j in range(4)]))
    return _CACHE[("short_depthwise", L)]


def pole_bank_kernel(L):
    """D4：POLE_BANK 固定实极点基组的整段解析核；极点不含 λ / x。"""
    if ("pole", L) not in _CACHE:
        i = np.arange(L)[:, None]
        j = np.arange(L)[None, :]
        ks = []
        for p in POLE_BANK:
            if p > 0:
                ks.append(np.where(j <= i, (1.0 - p) * p ** (i - j), 0.0))
            else:
                ks.append((i == j).astype(np.float64))
        _CACHE[("pole", L)] = np.mean(ks, axis=0)
    return _CACHE[("pole", L)]


def frozen_lsh_slots(tok, seed=20270101):
    """冻结 LSH：符号位码 → 确定性整数桶号（单探针，无跨槽归一化权重）。"""
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((8, TD))
    e = np.eye(V, TD)[tok]                       # (B,L,TD) 冻结 one-hot 编码
    bits = (e @ proj.T) > 0
    pw = 1 << np.arange(8)
    return (bits * pw).sum(-1) % S_SLOTS


def hash_features(P, tok, visible):
    """D4：确定性整数索引 gather 的固定维向量直接注入。

    check_gain 严格逐槽校验门 + collision_theta 高频碰撞槽选择性淘汰
    以冻结统计量作逐槽乘性 gate；梯度只流向可学习定容表 HT。
    无跨槽归一化权重、无 Q/K/V 三投影、无成对打分矩阵。
    掩码位 one-hot 全零 ⇒ 读出恒零，绝不携带 cue 身份。
    """
    Bsz, L = tok.shape
    slots = np.where(visible, frozen_lsh_slots(tok), MASK_SLOT)
    b, t = np.nonzero(visible)
    s_flat, t_flat = slots[b, t], np.where(visible, tok, 0)[b, t]
    freq = np.bincount(s_flat, minlength=S_SLOTS).astype(np.float64)
    cnt = np.zeros((S_SLOTS, V), np.float64)
    np.add.at(cnt, (s_flat, t_flat), 1.0)         # 槽 × token 冻结命中统计
    tag = np.eye(V, TD)
    center = (cnt / (cnt.sum(1, keepdims=True) + 1e-9)) @ tag       # (S,TD)
    cs = tag @ center.T / (np.linalg.norm(center, axis=1)[None, :] + 1e-9)
    sim = (cnt * cs.T).sum(1) / (cnt.sum(1) + 1e-9)
    gate = 1.0 / (1.0 + np.exp(-CHECK_GAIN * (sim - 0.5 / math.sqrt(TD))))
    keep = (freq < COLLISION_THETA).astype(np.float64)
    gvec = gate * keep
    gvec[MASK_SLOT] = 0.0
    oh = np.zeros((Bsz, L, S_SLOTS), np.float64)
    oh[b, t, s_flat] = 1.0                        # 掩码位无槽命中
    return Tensor(oh) @ (P["HT"] * Tensor(gvec[:, None]))


def make_params_v2(seed, cfg):
    """G4：可学习定容表 HT 登记进参数账（不改动既有 make_params）。"""
    import damp2_lm_probe as T
    P = T.make_params("sgc_damp2", seed, cfg)
    rng = np.random.default_rng(seed + 990011)
    P["HT"] = Tensor.param(rng.standard_normal((S_SLOTS, cfg["d"])) * 0.02, "HT")
    return P


def mix_sgc_diffusion_v2(P, tok, cfg, lam=0.5, mask=None):
    """扩散臂混合器：双边谱核 + λ 增益 + D4 五项 + D3 就绪的读出结构。"""
    Bsz, L = tok.shape
    d, nl = cfg["d"], cfg["n_layers"]
    visible = np.ones((Bsz, L), bool) if mask is None else ~np.asarray(mask, bool)
    visible = visible & (tok >= 0)
    safe_tok = np.where(visible, tok, 0)          # 仅索引占位
    sent = P["E"].mean(axis=0)                    # G5：[M] 哨兵 = E.mean，不是 E[0]
    m = Tensor((~visible).astype(np.float64)[..., None])
    h = P["E"][safe_tok] * (Tensor(1.0) - m) + sent * m
    hf = hash_features(P, safe_tok, visible)
    for l in range(nl):
        xp = B._ctx_write_inject(P, B._v4_pre(h, cfg), safe_tok, cfg)
        p = f"L{l}."
        W1, W2, W3, W4 = (P[p + f"W{i}"] for i in range(1, 5))
        u = (xp @ W2) * (xp @ W1).sigmoid()
        U = u.transpose(1, 0, 2).reshape(L, Bsz * d)
        spec = (Tensor(bidir_toeplitz(L)) @ U).reshape(L, Bsz, d).transpose(1, 0, 2)
        loc = (Tensor(short_depthwise_kernel(L)) @ U).reshape(L, Bsz, d).transpose(1, 0, 2)
        pole = (Tensor(pole_bank_kernel(L)) @ U).reshape(L, Bsz, d).transpose(1, 0, 2)
        g = Tensor((1.0 + 0.5 * lam * W_CH).astype(np.float64))   # D2：λ 只走增益
        ht = (g * spec + u + loc + Tensor(0.5) * pole + hf) @ W3
        if cfg.get("sgc_gate_skip"):
            ht = ht + float(cfg.get("sgc_skip_gain", 1.0)) * (u @ W4)
        h = h + ht
        h = B._v4_post(h, P, p)
    return B._rms_norm(h)


def forward_diffusion_v2(P, tok, cfg, lam=0.5, mask=None):
    """G5：训练与评估共用唯一入口；tok 允许 MASK_ID=-1。"""
    return mix_sgc_diffusion_v2(P, tok, cfg, lam, mask) @ P["E"].T


def mdm_loss(logits, tok, mask):
    z = logits - Tensor(logits.data.max(axis=-1, keepdims=True))
    lse = z.exp().sum(axis=-1).reshape(z.shape[0], z.shape[1], 1).log()
    lp = z - lse
    bi, ti = np.nonzero(mask)
    return -lp[bi, ti, tok[bi, ti]].mean()


def denoise_eval_v2(P, tok, cfg, T=T_DENOISE, carry=CARRY):
    """T 步定长整段迭代精修 + D3 谱态跨步复用（真实生效，非死构造）。

    每步把上一步衰减态的 free_response 注入读出，并用稀疏
    iir_increment 只修订被改位置；carry 全程参与。
    """
    Bsz, L = tok.shape
    d = cfg["d"]
    cur = tok.copy()
    bi, ti = np.nonzero(tok == TRIG)
    ok = ti + 1 < L
    target_pos = (bi[ok], ti[ok] + 1)
    cur[target_pos] = MASK_ID
    phi = np.zeros(M)
    coef = np.full((M, Bsz * d), 1.0 / math.sqrt(M))
    E = P["E"].data

    def fwd(w, lam):
        return forward_diffusion_v2(P, w, cfg, lam=lam).data

    def input_embed(w):
        vis = w >= 0
        x = E[np.where(vis, w, 0)].copy()
        x[~vis] = E.mean(0)
        return x.transpose(1, 0, 2).reshape(L, Bsz * d)

    # 初始谱态从零扫一次；其后只在被改位置做增量修订（线性可加性）
    xm = input_embed(cur)
    state_f = DN.iir_state(xm, RHO, THETA)
    for k in range(T):
        lam_k = 1.0 - k / T
        logits = fwd(cur, lam_k)
        if k > 0:
            free = DN.free_response(carry * state_f, RHO, THETA, phi, coef, L)
            free3 = free.reshape(L, Bsz, d).transpose(1, 0, 2)
            logits = logits + free3 @ E.T
        e = np.exp(logits - logits.max(-1, keepdims=True))
        prob = e / e.sum(-1, keepdims=True)
        conf = prob.max(-1)
        cand = np.zeros((Bsz, L), bool)
        cand[target_pos] = True
        q = np.quantile(conf[target_pos], 1.0 - (k + 1) / T) if len(conf[target_pos]) else 0.0
        fill = cand & (conf >= q)
        nxt = np.where(fill, logits.argmax(-1), cur)
        delta = input_embed(nxt) - xm
        _, inc = DN.iir_increment(delta, RHO, THETA)
        state_f = carry * state_f + inc[-1]        # D3：态按 carry 衰减传递
        xm = input_embed(nxt)
        cur = nxt
    return fwd(cur, 0.0)


def eval_window_bpc(logits, tok, tgt):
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
    import damp2_lm_probe as T
    return (T.mix_sgc_damp2(P, tok, dict(cfg)) @ P["E"].T)[:, :, :V]


def train(arm, seed, steps, denoise_steps=T_DENOISE, carry=CARRY):
    cfg = cfg_for(steps)
    P = make_params_v2(seed, cfg) if arm == "sgc_diff_v2" else (
        __import__("damp2_lm_probe").make_params(
            "sgc_damp2" if arm == "sgc" else "mamba", seed, cfg))
    opt = B.Adam(P, cfg["lr"], cfg["b1"], cfg["b2"], cfg["eps"],
                 cfg["warmup"], cfg["steps"])
    rng = np.random.default_rng(9000 + seed)
    ht_grad_nonzero = False
    t0 = time.time()
    for _ in range(1, steps + 1):
        for q in P.values():
            q.zero_grad()
        tok, tgt = S1.CORPUS.batch(rng, cfg["seq"], cfg["batch"])
        if arm == "sgc_diff_v2":
            lam = float(rng.uniform(0.0, 1.0))
            mask = rng.random(tok.shape) < lam
            if not mask.any():                     # 数值稳健：λ≈0 时避免空 loss
                bi = int(rng.integers(0, tok.shape[0]))
                ti = int(rng.integers(0, tok.shape[1]))
                mask[bi, ti] = True
            loss = mdm_loss(forward_diffusion_v2(P, tok, cfg, lam=lam, mask=mask),
                            tok, mask)
        else:
            loss = S1.masked_loss(forward(arm, P, tok, cfg), tok, tgt)
        loss.backward()
        if "HT" in P and float(np.abs(P["HT"].grad).sum()) > 0:
            ht_grad_nonzero = True
        opt.step(cfg["grad_clip"])
    wall = time.time() - t0
    tok, tgt = S1.CORPUS.eval_windows(S1.N_EVAL, cfg["seq"], 12345)
    if arm == "sgc_diff_v2":
        per = eval_window_bpc(denoise_eval_v2(P, tok, cfg, T=denoise_steps,
                                              carry=carry), tok, tgt)
    else:
        per = S1.window_bpc(forward(arm, P, tok, cfg), tok, tgt)
    return dict(arm=arm, seed=seed, steps=steps, wall_s=round(wall, 3),
                per_step=round(wall / steps, 6), bpc=float(per.mean()),
                ht_grad_nonzero=bool(ht_grad_nonzero) if arm == "sgc_diff_v2" else None,
                per_window=[float(x) for x in per])


def legacy_cache():
    """只读第一轮 cache 的 sgc/mamba 条目（同实现/配置/seeds/评估窗）。"""
    p = OUT / "DIFFUSION_ASSOC_TRAIN_CACHE.json"
    c = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    return {k: v for k, v in c.items() if k.split("/")[0] in ("sgc", "mamba")}


def run(arms, seeds, steps_map, cache, cp):
    res = {}
    for arm in arms:
        for seed in seeds:
            key = f"{arm}/{seed}"
            mkey = f"{key}@{steps_map[arm]}"
            if mkey not in cache:
                cache[mkey] = train(arm, seed, steps_map[arm])
                cp.write_text(json.dumps(cache), encoding="utf-8")
            res[key] = cache[mkey]
            r = res[key]
            print(f"  {key:16s} steps={r['steps']:<5} bpc={r['bpc']:.4f} "
                  f"wall={r['wall_s']:.1f}s per_step={r['per_step']:.5f}s "
                  f"HTgrad={r.get('ht_grad_nonzero')}", flush=True)
    return res


def paired(a, b):
    return S1.paired(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["main", "budget", "all"], default="all")
    a = ap.parse_args()
    t0 = time.time()
    cp = OUT / "DIFFUSION_V2_CACHE.json"
    cache = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
    for k, v in legacy_cache().items():                 # 只读，不回填、不重算
        cache.setdefault(f"{k}@{v['steps']}", v)

    # ---- 口径一：主判据（两轮独立 seeds） ----
    if a.part in ("main", "all"):
        out = dict(generated_by="scripts/diffusion_assoc_train_v2.py",
                   prereg="docs/SGC_DIFFUSION_V2_PREREG.md",
                   scope="口径一 等步数主判据", arms=list(STEPS_MAIN),
                   steps=STEPS_MAIN, T=T_DENOISE, carry=CARRY,
                   legacy_reuse="sgc/mamba 564/405 步只读第一轮 cache",
                   rounds=[])
        for ri, seeds in enumerate((list(SEEDS_R1), list(SEEDS_R2))):
            res = run(("sgc_diff_v2", "sgc", "mamba"), seeds, STEPS_MAIN, cache, cp)
            pw = {arm: np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
                  for arm in STEPS_MAIN}
            pairs = {"sgc_diff_v2-mamba": paired(pw["sgc_diff_v2"], pw["mamba"]),
                     "sgc_diff_v2-sgc": paired(pw["sgc_diff_v2"], pw["sgc"]),
                     "sgc-mamba": paired(pw["sgc"], pw["mamba"])}
            gap_sgc = pairs["sgc-mamba"]["diff"]
            gap_diff = pairs["sgc_diff_v2-mamba"]["diff"]
            narrow = (gap_sgc - gap_diff) / abs(gap_sgc) if gap_sgc > 0 else None
            print(f"  R{ri+1} gap_sgc={gap_sgc:+.4f} gap_diff={gap_diff:+.4f} "
                  f"narrow={narrow} CI=[{pairs['sgc_diff_v2-mamba']['ci95'][0]:+.4f},"
                  f"{pairs['sgc_diff_v2-mamba']['ci95'][1]:+.4f}] "
                  f"wins={pairs['sgc_diff_v2-mamba']['wins']}/108", flush=True)
            out["rounds"].append(dict(
                round=ri + 1, seeds=seeds,
                results={k: v for k, v in res.items() if int(k.split("/")[1]) in seeds},
                paired=pairs, gap_sgc=gap_sgc, gap_diff=gap_diff, narrow=narrow,
                cond_narrow_50=bool(narrow is not None and narrow >= 0.5),
                cond_ci=bool(pairs["sgc_diff_v2-mamba"]["ci95"][1] < 0)))
        out["main_gate"] = dict(
            narrow_50_all_rounds=all(r["cond_narrow_50"] for r in out["rounds"]),
            ci_negative_all_rounds=all(r["cond_ci"] for r in out["rounds"]))
        p = OUT / "SGC_DIFFUSION_V2_ASSOC.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"V2_ASSOC_DONE gate={out['main_gate']} -> {p}", flush=True)

    # ---- 口径二：算力放大（并列登记，不参与主判据） ----
    if a.part in ("budget", "all"):
        seeds = list(SEEDS_R1)
        res = run(("sgc_diff_v2", "sgc"), seeds, STEPS_BUDGET, cache, cp)
        pw = {arm: np.concatenate([res[f"{arm}/{s}"]["per_window"] for s in seeds])
              for arm in STEPS_BUDGET}
        out = dict(generated_by="scripts/diffusion_assoc_train_v2.py",
                   prereg="docs/SGC_DIFFUSION_V2_PREREG.md",
                   scope="口径二 算力放大 4×，不参与主判据；mamba 此口径 NOT_EXECUTED",
                   steps=STEPS_BUDGET, seeds=seeds,
                   results={k: v for k, v in res.items()},
                   paired={"sgc_diff_v2-sgc": paired(pw["sgc_diff_v2"], pw["sgc"])},
                   mamba="NOT_EXECUTED")
        p = OUT / "SGC_DIFFUSION_V2_BUDGET.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"V2_BUDGET_DONE paired={out['paired']} -> {p}", flush=True)

    print(f"V2_ELAPSED {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
