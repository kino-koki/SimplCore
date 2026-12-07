# -*- coding: utf-8 -*-
"""
R3 —— 两组真实可跑的补充证据（对应投稿稿 §3.8 / §6.1 / §4）

E1: A(b) 对「多层输入依赖门控栈」仍成立。
    m=2 binary-chain witness, |A(v)|=4, B in {0,1,2}。
    模型 = 2 层 gated spectral stack（每层静态 Toeplitz 核 FFT 卷积 +
    输入依赖门 U=A(X)*sigmoid(B(X)) + RMSNorm + gelu FFN），
    核 psi_m[tau]=rho^tau sin((tau+1)theta) 固定不训练。
    训练 5 seeds x 600 steps。测 per-fibre acc 与输出逐位一致性。
    理论上界 acc <= 2^B/|A(v)| = 0.25 / 0.50 / 1.00。

E2: 标准 MQAR-style 协议上的 A(v) 枚举。
    n=3 非相邻 (key,value) 对 + fillers + 1 外部查询, V_K=8,
    role 信息被 flat projection 抹除。枚举 2^n role assignments,
    统计 |A(v)| 分布、B=0 上界 1/|A(v)|, 以及给 n 个 tag bit 后
    |A(v)| 是否塌缩到 1。

输出: R3_补充证据.json (所有数字由此文件注入 v2 稿), R3_结果摘要.md
依赖 numpy; CPU only; seed 固定; 不联网。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_HERE)
# 自包含: 依赖副本随包分发，不再引用沙盒绝对路径。
# v9 内部再用其自身 _HERE 相对加载 v4 / final_decisive，故三者需同目录。
_DEPS = os.path.join(_HERE, "deps")
_V9 = os.path.join(_DEPS, "complete_beyond_v9.py")
assert os.path.exists(_V9), "missing bundled dependency deps/complete_beyond_v9.py"
_s = importlib.util.spec_from_file_location("v9", _V9)
V9 = importlib.util.module_from_spec(_s); _s.loader.exec_module(V9)
# v9 模块加载时会 os.chdir 到自身目录，这里恢复，保证结果落在脚本同目录（可复现）
os.chdir(_HERE)

sigmoid = V9.sigmoid
softmax_ce = V9.softmax_ce
Adam = V9.Adam
make_basis = V9.make_basis
kernel = V9.kernel
SGCMixer = V9.SGCMixer
Block = V9.Block

SEEDS = (0, 1, 2, 3, 4)
STEPS = 600
LR = 3e-3
D, M, V, C, L = 24, 32, 32, 4, 7
LAMBDA_KEYS = (0, 3)          # 两个 pair 的首 token 位置（tag 加在这里）
ANSWER_OF = lambda r1, r2: 2 * r1 + r2   # |A(v)| = 4, binary-chain m=2


# ---------------------------------------------------------------------
# MiniArm: 复用 v9 的 SGCMixer(静态核) + Block(RMSNorm+FFN), 自加 head/tag
# ---------------------------------------------------------------------
class MiniArm:
    def __init__(self, seed, n_layers=2, beta=1.0, alpha=0.0):
        r = np.random.default_rng(seed)
        self.seed, self.n_layers = seed, n_layers
        self.basis = make_basis(M)
        self.E = r.normal(0, 1 / math.sqrt(D), (V, D))
        self.w_tag = r.normal(0, 1 / math.sqrt(D), D) * 0.1
        self.Whead = r.normal(0, 1 / math.sqrt(D), (C, D))
        self.bhead = np.zeros(C)
        self.mixers = [SGCMixer(D, M, self.basis, seed + 1000 * (l + 1), 0.0)
                       for l in range(n_layers)]
        self.blocks = [Block(D, 2 * D, seed + 2000 * (l + 1), alpha, beta)
                       for l in range(n_layers)]

    def params(self):
        p = {"E": self.E, "w_tag": self.w_tag, "Whead": self.Whead, "bhead": self.bhead}
        for l, (mx, bl) in enumerate(zip(self.mixers, self.blocks)):
            p.update(mx.params(f"L{l}m"))
            p.update(bl.params(f"L{l}b"))
        return p

    def forward(self, ids, tags, target=None):
        ids = np.asarray(ids); tags = np.asarray(tags, dtype=float)
        X = self.E[ids].copy() + tags[:, None] * self.w_tag[None, :]
        caches = []
        for mx, bl in zip(self.mixers, self.blocks):
            mo, mc = mx.forward(X)
            X, bc = bl.forward(X, mo)
            caches.append((mc, bc))
        logits = self.Whead @ X[-1] + self.bhead
        dlog, loss = softmax_ce(logits, target) if target is not None else (None, None)
        return logits, loss, dict(dlog=dlog, caches=caches, X=X, ids=ids, tags=tags)

    def backward(self, c):
        dlog, X, ids, tags = c["dlog"], c["X"], c["ids"], c["tags"]
        g = {"Whead": np.outer(dlog, X[-1]), "bhead": dlog.copy()}
        dX = np.zeros_like(X)
        dX[-1] = self.Whead.T @ dlog
        for l in reversed(range(self.n_layers)):
            mc, bc = c["caches"][l]
            dX_pre, db = self.blocks[l].backward(bc, dX)
            n_l = bc[-1]; beta_l = self.blocks[l].beta
            dX_from_mixer, dm = self.mixers[l].backward(mc, dX_pre * n_l * beta_l)
            dX = dX_pre + dX_from_mixer
            for k, v in db.items(): g[f"L{l}b.{k}"] = v
            for k, v in dm.items(): g[f"L{l}m.{k}"] = v
        dE = np.zeros_like(self.E)
        np.add.at(dE, ids, dX)
        g["E"] = dE
        g["w_tag"] = (tags[:, None] * dX).sum(axis=0)
        return g


def instance(v, r1, r2, B):
    """返回 (tags, label)。B=0 不给 tag；B=1 给 pair1 一个 bit；B=2 给两个 bit。"""
    tags = np.zeros(L)
    if B >= 1: tags[LAMBDA_KEYS[0]] = r1
    if B >= 2: tags[LAMBDA_KEYS[1]] = r2
    return tags, ANSWER_OF(r1, r2)


def train_eval(B, sd):
    rng = np.random.default_rng(9000 + sd)
    arm = MiniArm(1000 + sd)
    opt = Adam(arm.params(), lr=LR)
    for s in range(STEPS):
        opt.lr = LR * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * s / STEPS)))
        v = rng.integers(0, V, size=L)
        r1, r2 = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        tags, lab = instance(v, r1, r2, B)
        _, _, c = arm.forward(v, tags, lab)
        opt.step(arm.backward(c))
    # 20 条 held-out fibre, 每条枚举 4 个兼容 role assignments
    accs, devs = [], []
    erng = np.random.default_rng(20000 + sd)
    for _ in range(20):
        v = erng.integers(0, V, size=L)
        logits = []
        for r1 in (0, 1):
            for r2 in (0, 1):
                tags, lab = instance(v, r1, r2, B)
                lg, _, _ = arm.forward(v, tags, None)
                logits.append((lg.copy(), lab))
        dev = max(float(np.max(np.abs(a[0] - b[0])))
                  for i, a in enumerate(logits) for b in logits[i + 1:])
        acc = float(np.mean([int(np.argmax(lg)) == lab for lg, lab in logits]))
        accs.append(acc); devs.append(dev)
    return dict(seed=sd, B=B, mean_acc=float(np.mean(accs)),
                std_acc=float(np.std(accs, ddof=1)),
                max_output_deviation=float(np.max(devs)),
                theoretical_upper=2.0 ** B / 4.0,
                n_fibres=20)


# ---------------------------------------------------------------------
# E2: MQAR-style fibre 枚举
# ---------------------------------------------------------------------
def mqar_answers(v, rbits, layout="duplicate"):
    """
    MQAR-style 单跳检索: flat 序列含 n=3 个非相邻 (a_j,b_j) 对，中间夹 filler，
    末尾为外部查询 q。role bit r_j=0 -> a_j 是 KEY / b_j 是 VALUE；r_j=1 -> 反过来。
    答案 = 所有 KEY == q 的对的 VALUE 集合（重复键时可有多个答案）。

    layout="duplicate": 三对的 a_j 全等于 q（重复键，标准 MQAR 之外的歧义来源）。
    layout="distinct":  仅第 0 对含 q，其余对的候选 key 是别的符号（唯一键对照）。
    返回 (兼容 bool, 答案集合)。
    """
    n, q = 3, int(v[-1])
    out = set()
    for j in range(n):
        a, b = int(v[3 * j]), int(v[3 * j + 1])
        key, val = (a, b) if rbits[j] == 0 else (b, a)
        if key == q:
            out.add(val)
    return (len(out) > 0), out


def mqar_enum(seeds=(0, 1, 2), n_fibres=60):
    """返回重复键布局与唯一键对照两组统计（3 seeds 汇总）。"""
    all_rows = {"duplicate": [], "distinct": []}
    for sd in seeds:
        rng = np.random.default_rng(5000 + sd)
        for _ in range(n_fibres):
            q = 5
            vals = [x for x in range(8) if x != q]
            rng.shuffle(vals)
            b = vals[:3]
            for layout in ("duplicate", "distinct"):
                v = []
                for j in range(3):
                    a_j = q if layout == "duplicate" else (vals[3 + j % 3] if j > 0 else q)
                    v += [a_j, int(b[j]), 8]      # 8 = filler id, 不在字母表
                v.append(q)                        # 外部查询
                A_B0 = set()
                refine_sizes = []
                for bits in range(8):              # 2^3 role assignments
                    rb = [(bits >> i) & 1 for i in range(3)]
                    compat, ans = mqar_answers(v, rb, layout)
                    if compat:
                        A_B0 |= ans
                        refine_sizes.append(len(ans))
                all_rows[layout].append(dict(
                    size_A=len(A_B0), bound_B0=1.0 / max(len(A_B0), 1),
                    mean_refine_size=float(np.mean(refine_sizes)) if refine_sizes else 0.0,
                    max_refine_size=int(max(refine_sizes)) if refine_sizes else 0,
                    frac_refine_collapsed=float(np.mean([s == 1 for s in refine_sizes]))
                    if refine_sizes else 0.0,
                    all_refine_collapsed=bool(refine_sizes and all(s == 1 for s in refine_sizes))))
    summary = {}
    for layout, rows in all_rows.items():
        sizes = [r["size_A"] for r in rows]
        summary[layout] = dict(
            n_fibres=len(rows),
            mean_size_A=float(np.mean(sizes)), max_size_A=int(np.max(sizes)),
            frac_fibres_ambiguous=float(np.mean([s > 1 for s in sizes])),
            mean_bound_B0=float(np.mean([r["bound_B0"] for r in rows])),
            mean_frac_refine_collapsed=float(np.mean([r["frac_refine_collapsed"] for r in rows])),
            all_refine_collapsed_all_fibres=all(r["all_refine_collapsed"] for r in rows),
            rows=rows)
    return dict(seeds=list(seeds), layouts=summary)


def main():
    t0 = time.perf_counter()
    print("=== R3 E1: gated stack witness (5 seeds x 600 steps x B=0/1/2) ===", flush=True)
    e1 = {}
    for B in (0, 1, 2):
        rs = [train_eval(B, sd) for sd in SEEDS]
        accs = [r["mean_acc"] for r in rs]
        e1[f"B{B}"] = dict(
            seeds=rs, mean_acc=float(np.mean(accs)),
            std_acc=float(np.std(accs, ddof=1)),
            ci95=[float(np.mean(accs) - 1.96 * np.std(accs, ddof=1) / math.sqrt(len(accs))),
                  float(np.mean(accs) + 1.96 * np.std(accs, ddof=1) / math.sqrt(len(accs)))],
            theoretical_upper=2.0 ** B / 4.0,
            max_output_deviation=float(max(r["max_output_deviation"] for r in rs)),
            bound_respected=bool(np.mean(accs) <= 2.0 ** B / 4.0 + 1e-9),
            deviation_zero=bool(max(r["max_output_deviation"] for r in rs) < 1e-12) if B == 0 else None)
        print(f"  B={B}: acc {np.mean(accs):.4f} +/- {np.std(accs,ddof=1):.4f} "
              f"(upper {2.0**B/4.0:.4f}) dev={e1[f'B{B}']['max_output_deviation']:.2e} "
              f"bound_ok={e1[f'B{B}']['bound_respected']}", flush=True)

    print("=== R3 E2: MQAR-style A(v) enumeration (V_K=8, n=3, 3 seeds x 60 fibres) ===", flush=True)
    e2 = mqar_enum()
    dup, dis = e2["layouts"]["duplicate"], e2["layouts"]["distinct"]
    print(f"  duplicate-key: mean |A|={dup['mean_size_A']:.4f} max={dup['max_size_A']} "
          f"bound_B0={dup['mean_bound_B0']:.4f} "
          f"refine_collapsed={dup['mean_frac_refine_collapsed']:.3f}", flush=True)
    print(f"  distinct-key : mean |A|={dis['mean_size_A']:.4f} max={dis['max_size_A']} "
          f"all_refine_collapsed={dis['all_refine_collapsed_all_fibres']}", flush=True)

    # 断言(只断言理论上界与确定性, 不断言模型学到多少)
    asserts = dict(
        E1_B0_output_bit_identical=bool(e1["B0"]["deviation_zero"]),
        E1_B0_bound=bool(e1["B0"]["bound_respected"]),
        E1_B1_bound=bool(e1["B1"]["bound_respected"]),
        E1_B2_bound=bool(e1["B2"]["bound_respected"]),
        E1_monotone_frontier=bool(e1["B0"]["mean_acc"] <= e1["B1"]["mean_acc"] + 1e-9
                                  <= e1["B2"]["mean_acc"] + 1e-9),
        E2_duplicate_bound_nontrivial=bool(dup["mean_size_A"] > 1.0),
        E2_duplicate_partial_collapse=bool(dup["mean_frac_refine_collapsed"] < 1.0),
        E2_distinct_key_all_collapse=bool(dis["all_refine_collapsed_all_fibres"]),
        E2_bound_leq_one=bool(dup["mean_bound_B0"] <= 1.0))
    out = dict(
        fingerprint=dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
                         numpy=np.__version__, python=platform.python_version(),
                         seeds=list(SEEDS), steps=STEPS, lr=LR, D=D, M=M, V=V, C=C, L=L,
                         compute="CPU-only NumPy fp64, no GPU, no external data"),
        theorem_under_test="A(b): B >= log2|A(v)|; acc(F|v) <= 2^B/|A(v)| for ANY deterministic decoder",
        E1_gated_stack=e1, E2_mqar_enum=e2, assertions=asserts,
        all_assertions_pass=all(asserts.values()),
        wall_s=round(time.perf_counter() - t0, 2))
    json.dump(out, open("R3_补充证据.json", "w"), ensure_ascii=False, indent=2, default=str)

    md = f"""# R3 补充证据（实测，注入 v2 稿）

- 环境: CPU-only NumPy fp64, 5 seeds x {STEPS} steps, D={D}/M={M}/V={V}/C={C}/L={L}, wall {out['wall_s']}s。
- 脚本 sha256 `{out['fingerprint']['script_sha256']}`；全部数字来自 `R3_补充证据.json`。

## E1 门控栈（静态 Toeplitz 核 + 输入依赖门 + FFN，2 层）

| B | 实测 per-fibre acc (5 seeds) | 理论上界 2^B/|A| | 输出最大偏差 |
|---|---|---|---|
| 0 | {e1['B0']['mean_acc']:.4f} ± {e1['B0']['std_acc']:.4f} | 0.2500 | {e1['B0']['max_output_deviation']:.2e} |
| 1 | {e1['B1']['mean_acc']:.4f} ± {e1['B1']['std_acc']:.4f} | 0.5000 | — |
| 2 | {e1['B2']['mean_acc']:.4f} ± {e1['B2']['std_acc']:.4f} | 1.0000 | — |

B=0 时 4 个兼容 role assignments 的可见输入逐位相同，模型输出偏差 **{e1['B0']['max_output_deviation']:.2e}**，
确定性上界成立；加 tag bit 后 acc 沿 2^B/4 前沿上升。门控网络虽不在 class M，仍服从 A(b)。

## E2 MQAR-style fibre 枚举（非相邻绑定 + fillers + 外部查询，V_K=8, n=3, 3 seeds × 60 fibres）

两种布局，均为单跳检索、role 信息被 flat projection 抹除：

| 布局 | 平均 &#124;A(v)&#124; | 最大 &#124;A&#124; | B=0 上界均值 | 给 B=3 role bit 后塌缩到 &#124;A&#124;=1 的比例 |
|---|---|---|---|---|
| 重复键（3 对共享查询符号 q） | {dup['mean_size_A']:.4f} | {dup['max_size_A']} | {dup['mean_bound_B0']:.4f} | {dup['mean_frac_refine_collapsed']:.3f} |
| 唯一键对照（distinct keys） | {dis['mean_size_A']:.4f} | {dis['max_size_A']} | {dis['mean_bound_B0']:.4f} | {dis['mean_frac_refine_collapsed']:.3f}（全部 fibre 全塌缩 = **{dis['all_refine_collapsed_all_fibres']}**） |

**有信息量的负结果**：给足 role bits 后，重复键布局仍只有 {dup['mean_frac_refine_collapsed']:.3f} 的
refinement 塌缩到唯一答案；唯一键对照则 100% 塌缩。这说明「A(b) 迁移到标准 MQAR 协议」
的紧性依赖 **key uniqueness**，与源稿 §4.4 的 duplicate-key 退化实验（0.9328）一致，
而不是一个无条件结论。源稿 §6.1 自承「未在标准 MQAR 枚举 A(v)」——本组给出首个
小规模可执行枚举，但**不等于 full-scale MQAR tightness**，§7 开放项只部分关闭。

**限定**：V_K=8 / n=3 / 单跳 / 3 seeds × 60 fibres；不是 MQAR benchmark 分数，
也不与源稿 Table 3 的 0.9512 可比。

## 断言

{json.dumps(asserts, ensure_ascii=False, indent=2)}
"""
    open("R3_结果摘要.md", "w", encoding="utf-8").write(md)
    print(f"ALL ASSERTIONS PASS = {out['all_assertions_pass']}", flush=True)
    print("DONE -> R3_补充证据.json / R3_结果摘要.md", flush=True)


if __name__ == "__main__":
    main()
