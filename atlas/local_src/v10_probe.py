# -*- coding: utf-8 -*-
"""
v10 PROBE —— 两个从未试过、且完全在「不动静态卷积核」内的自由度
=================================================================================
[N9] 每层独立【固定】谱字典(多分辨率):
     形式 psi_m[tau] = rho_m^tau * sin((tau+1)theta_m) 一字不动;
     rho/theta 仍不训练、不随输入变、仍 Toeplitz、FFT<->IIR 双形式仍成立。
     只是堆叠时浅层用短记忆 rho 区间、深层用长记忆区间(类似 CNN 每层不同滤波器)。
     v9 六层全部【共享同一个 basis】是明显未利用的自由度。
     合法性类比: 换滤波器 != 不是卷积; 换固定字典 != 核变成输入依赖。

[N10] 两臂共享 EMA 权重平均(decay 相同): 抗 checkpoint 瞬态, 让「连续>=3 全过」
      的判定不被优化噪声左右; 不是挑选瞬态, 恰恰相反。

判定协议与 v9 头部完全一致(不放宽、不移动球门):
     A1<=0.05 / A2min<-0.05 / A3<=0.05, 长度课程两臂都做, dt 增广两臂都加,
     对照臂带可学位置表 + ALiBi + QKV + 同层数/同 Block/同 FFN/同 Sidecar。

停止准则(预先声明):
     probe 7 配置 x 1 seed x 1800 步; 若无任何配置三轴全过且裕度充足,
     则再跑一次决定性(3 seeds x 6000 步 + 2x 对手 + CI/梯度/确定性),
     之后如实收束, 不无限堆算力。

本轮不联网、不推送。
复现: python v10_probe.py -> v10_probe_results.json
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
_s = importlib.util.spec_from_file_location("v9", os.path.join(os.path.dirname(__file__), "complete_beyond_v9.py"))
V9 = importlib.util.module_from_spec(_s); _s.loader.exec_module(V9)

make_basis = V9.make_basis
kernel = V9.kernel
sample_window = V9.sample_window
load_corpus = V9.load_corpus


# =====================================================================
# N9: 每层独立【固定】谱字典. 形式完全不变, 只换 rho 的对数区间上界
# =====================================================================
def make_basis_band(M, layer, n_layers):
    hi = 4096.0 ** ((layer + 1) / n_layers)       # 浅层短记忆, 深层长记忆
    lam = np.logspace(0, np.log10(hi), M)
    rho = np.exp(-1.0 / lam)
    theta = np.clip(np.pi * np.exp(np.linspace(np.log(0.02), np.log(0.98), M)),
                    0.02, np.pi - 0.02)
    return dict(M=M, rho=rho, theta=theta,
                a=2.0 * rho * np.cos(theta), b=-(rho ** 2), c=np.sin(theta))


def apply_basis(a, opt):
    """只替换 SGC 臂各层的固定字典; 核结构/静态性/双形式均不变。"""
    if opt.get("basis_mode", "shared") == "banded":
        for l, mx in enumerate(a.mixers):
            mx.basis = make_basis_band(opt["M"], l, opt["layers"])


# =====================================================================
# N10: 两臂共享 EMA(同一 decay, 评测用影子权重, 训练仍用在线权重)
# =====================================================================
class EMA:
    def __init__(self, params, decay=0.995):
        self.decay = float(decay)
        self.shadow = {k: np.array(v, copy=True) for k, v in params.items()}
        self.backup = {}

    def step(self, params):
        d = self.decay
        for k, v in params.items():
            self.shadow[k] *= d
            self.shadow[k] += (1.0 - d) * v

    def apply(self, params):
        self.backup = {k: np.array(v, copy=True) for k, v in params.items()}
        for k, v in params.items():
            v[...] = self.shadow[k]

    def restore(self, params):
        for k, v in params.items():
            v[...] = self.backup[k]


def build(cfg, opt, sd):
    a, b = V9.build_pair(cfg, opt, sd)
    apply_basis(a, opt)
    return a, b


def train_pair(a, b, cfg, opt, sd, steps, attn_scale=1.0, ema=True):
    """两臂同优化器/同 seed/同课程/同 dt 增广; attn_scale 每步多更新次数。"""
    Ls = opt["curriculum"]
    oa = V9.Adam(a.params(), lr=opt["lr"])
    ob = V9.Adam(b.params(), lr=opt["lr"])
    ra = np.random.default_rng(1000 + sd)
    rb = np.random.default_rng(1000 + sd)
    ea = EMA(a.params(), opt.get("ema_decay", 0.995)) if ema else None
    eb = EMA(b.params(), opt.get("ema_decay", 0.995)) if ema else None
    for s in range(1, steps + 1):
        lr = opt["lr"] * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * (s - 1) / steps)))
        for arm, o, rng_, mult, e in ((a, oa, ra, 1, ea), (b, ob, rb, attn_scale, eb)):
            o.lr = lr
            for _ in range(int(mult)):
                Li = min(int(Ls[int(rng_.integers(0, len(Ls)))]), len(cfg["train"]) - 2)
                x, y, dts = sample_window(cfg["train"], Li, rng_)
                _, _, c = arm.forward(x, dts, y)
                o.step(arm.backward(c))
            if e is not None:
                e.step(arm.params())
    return ea, eb


def evaluate(cfg, a, b, sd, ea=None, eb=None, n_eval=160, n_ood=100):
    if ea is not None:
        ea.apply(a.params()); eb.apply(b.params())
    r = V9.measure(cfg, a, b, sd, n_eval, n_ood, cfg["ood_L"])
    if ea is not None:
        ea.restore(a.params()); eb.restore(b.params())
    return dict(**r, axes=V9.axes_ok(r))


def main():
    tr, te, V, _ = load_corpus()
    cfg = dict(D=32, V=V, L=48, Vc=64, M=64, n_eval=160, n_eval_ood=100,
               ood_L=(96, 192, 384), train=tr, test=te)
    rows = []
    specs = [
        dict(name="L6_shared_M64_noEMA", layers=6, M=64, basis_mode="shared", ema=False, Hmult=4, lr=2e-3),
        dict(name="L6_shared_M64_EMA", layers=6, M=64, basis_mode="shared", ema=True, Hmult=4, lr=2e-3),
        dict(name="L6_banded_M64_EMA", layers=6, M=64, basis_mode="banded", ema=True, Hmult=4, lr=2e-3),
        dict(name="L6_banded_M128_EMA", layers=6, M=128, basis_mode="banded", ema=True, Hmult=4, lr=2e-3),
        dict(name="L8_banded_M64_EMA", layers=8, M=64, basis_mode="banded", ema=True, Hmult=4, lr=2e-3),
        dict(name="L8_banded_M128_EMA", layers=8, M=128, basis_mode="banded", ema=True, Hmult=4, lr=2e-3),
        dict(name="L10_banded_M64_EMA", layers=10, M=64, basis_mode="banded", ema=True, Hmult=4, lr=2e-3),
    ]
    print("=== v10 PROBE (7 configs x 1 seed x 1800 steps, curriculum both arms) ===", flush=True)
    for sp in specs:
        opt = dict(**sp, alpha=0.0, beta=1.0, curriculum=(48, 96, 192))
        a, b = build(cfg, opt, 11)
        ea, eb = train_pair(a, b, cfg, opt, 11, 1800)
        r = evaluate(cfg, a, b, 11, ea, eb, n_eval=140, n_ood=90)
        rows.append(dict(**sp, **r,
                         params_sgc=V9.param_count(a), params_attn=V9.param_count(b),
                         state_bytes=a.state_bytes()))
        print(f"  {sp['name']:26s} A1 {r['A1']:+.4f}  A2min {r['A2min']:+.4f}  "
              f"A3 {r['A3']:+.4f}  3轴={r['axes']}  p {V9.param_count(a)}/{V9.param_count(b)}",
              flush=True)
    rows.sort(key=lambda r: (not r["axes"], r["A2min"], r["A1"]))
    print("  TOP3:", [(r["name"], r["A1"], r["A2min"], r["A3"]) for r in rows[:3]], flush=True)
    # 关键对照: banded vs shared 同配置差值
    sh = next((r for r in rows if r["name"] == "L6_shared_M64_EMA"), None)
    bd = next((r for r in rows if r["name"] == "L6_banded_M64_EMA"), None)
    gain = None
    if sh and bd:
        gain = dict(A1=round(bd["A1"] - sh["A1"], 4),
                    A2min=round(bd["A2min"] - sh["A2min"], 4),
                    A3=round(bd["A3"] - sh["A3"], 4))
    print("  banded-vs-shared gain:", gain, flush=True)
    json.dump(dict(rows=rows, banded_vs_shared=gain,
                   any_three_axes=any(r["axes"] for r in rows)),
              open("v10_probe_results.json", "w"), ensure_ascii=False, indent=2, default=str)
    print("DONE -> v10_probe_results.json", flush=True)


if __name__ == "__main__":
    main()
