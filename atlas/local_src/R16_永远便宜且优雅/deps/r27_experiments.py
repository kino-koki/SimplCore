# -*- coding: utf-8 -*-
"""R27 实验层（对照臂、训练、评测）。

⚠️ 本文件**不进入 purity 前向闭包**：它只用于离线评测与对照训练，
   包含 exact causal 对照臂（写在这里是为了让 CHM 学生模块零禁用标识）。
   CHM 学生前向只 import r27_homology；守卫见 r27_homology.runtime_purity()。
"""
from __future__ import annotations
import math, os
import numpy as np
import r27_homology as X
import r22_learned_gain as X22
import r24_liquid_time as X24

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus.txt")
LN2 = math.log(2.0)


# ---------------------------------------------------------------------
# T1：闭合面干扰下的未配对集合奇偶（CHM 构造性精确 vs 位置基线实测）
# ---------------------------------------------------------------------
def _linear_train(Xm, y, steps=250, lr=0.08):
    W = np.zeros(Xm.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(Xm @ W + b, -40, 40)))
        g = (p - y) / len(y)
        W -= lr * (Xm.T @ g); b -= lr * g.sum()
    return float(np.mean(((Xm @ W + b) > 0).astype(int) == y))


def t1_closed_face_interference(seeds=(0, 1, 2), n_faces=(0, 16, 64, 256, 512)):
    """事件流 = G 个独立配对 + 闭合 2-面干扰 + 一个 query。目标：key 是否未配对。

    ★ 第三次修正（结构性）：parity() 在 ∂1=e_u⊕e_v 下 popcount 恒偶 ⇒ 恒 0，
      是退化读出，初版 truth 全 0（实测 300/300）⇒ 常数标签假对照。
      改为 query(key)：边界向量里该 key 的顶点 bit 是否为 1，标签非平凡。
    ★ 信息对等：query 作为流的最后一个 token 同时给 CHM 与位置基线。
    ★ 标签均衡守卫：任一档 truth∈[0.35,0.65]，否则判 DEGENERATE 并作废。
    ★ 标签打乱守卫：打乱标签后 acc 应回落到 chance 附近。
    """
    rows, balance, shuffle_guard = {}, {}, {}
    for sd in seeds:
        rng = np.random.default_rng(sd + 7100)
        per = {}
        for M in n_faces:
            chm_ok, Xp, y = 0, [], []
            for k in range(150):
                # 分层采样：强制 truth 0/1 各半 ⇒ 多数类基线 = 0.5，
                # 避免「全预测常数」伪装成 0.73 的假对照。
                target = 1 if (k % 2 == 0) else 0
                for _attempt in range(60):
                    G = int(rng.integers(3, 12))
                    pairs = [(int(rng.integers(0, 64)),
                              int(rng.integers(0, 64))) for _ in range(G)]
                    oracle = 0
                    probe = X.GF2Filtration(n_bits=64, seed=sd)
                    for a, b in pairs:
                        oracle ^= int(probe.edge(a, b))
                    hit = None
                    for _q in range(120):
                        qq = int(rng.integers(0, 64))
                        if int((oracle >> probe._bits(qq)) & 1) == target:
                            hit = qq; break
                    if hit is not None:
                        break
                q = hit if hit is not None else int(rng.integers(0, 64))
                truth = int((oracle >> probe._bits(q)) & 1)

                f = X.GF2Filtration(n_bits=64, seed=sd)
                for a, b in pairs:
                    f.add_edge(a, b, birth=False)
                b_before = f.snapshot()[0]
                noise_events = []
                for _ in range(M):
                    a, b, c = (int(rng.integers(0, 64)) for _ in range(3))
                    f.add_face(a, b, c)
                    noise_events.extend([a, b, c])
                pred = int(f.query(q))
                chm_ok += int(pred == truth and f.snapshot()[0] == b_before)
                # 固定长度 64：真实配对 + 干扰面事件等距采样，query 固定占末位
                stream = [v for pr in pairs for v in pr] + noise_events
                if len(stream) < 63:
                    stream = (stream * (63 // max(len(stream), 1) + 1))[:63]
                else:
                    idx = np.linspace(0, len(stream) - 1, 63).astype(int)
                    stream = [stream[i] for i in idx]
                stream = stream + [q]
                rep = X24.positional_encodings(stream, 8, "sinusoid")
                Xp.append(rep.mean(axis=0)); y.append(truth)
            Xm, ym = np.asarray(Xp), np.asarray(y)
            shuf = np.random.default_rng(sd + 88).permutation(ym)
            per[str(M)] = dict(
                chm_acc=float(chm_ok / 150),
                positional_acc=float(_linear_train(Xm, ym)),
                shuffled_acc=float(_linear_train(Xm, shuf)),
                label_positive_rate=float(ym.mean()),
                faces=int(M))
        rows[str(sd)] = per
        balance[str(sd)] = {M: per[M]["label_positive_rate"] for M in map(str, n_faces)}
        shuffle_guard[str(sd)] = {M: per[M]["shuffled_acc"] for M in map(str, n_faces)}
    def mean(kind, M):
        return float(np.mean([rows[str(sd)][str(M)][kind] for sd in seeds]))
    out = {}
    for M in n_faces:
        out[str(M)] = dict(chm=mean("chm_acc", M),
                           positional=mean("positional_acc", M),
                           shuffled=mean("shuffled_acc", M),
                           pos_rate=mean("label_positive_rate", M),
                           gap=mean("chm_acc", M) - mean("positional_acc", M))
    first, last = str(n_faces[0]), str(n_faces[-1])
    labels_balanced = all(0.45 <= v["pos_rate"] <= 0.55 for v in out.values())
    # ★ 不拍 acc 阈值：逐 (seed,档) 配对做符号检验，
    #   位置基线需「明显高于打乱」才计一次；15 对里 ≤9 次 ⇒ 无判别信息。
    pairs = [(rows[str(sd)][str(M)]["positional_acc"],
              rows[str(sd)][str(M)]["shuffled_acc"])
             for sd in seeds for M in n_faces]
    wins = int(sum(1 for a, b in pairs if a > b + 0.02))
    diffs = [float(a - b) for a, b in pairs]
    no_discriminative_info = bool(wins <= 9)
    sign_test = dict(n_pairs=int(len(pairs)), wins=wins,
                     mean_diff=float(np.mean(diffs)),
                     std_diff=float(np.std(diffs, ddof=1)),
                     rule="wins<=9/15 ⇒ 与打乱标签不可区分；不设事后 acc 阈值")
    return dict(
        seeds=rows, sweep=out, label_balance_by_seed=balance,
        shuffle_guard_by_seed=shuffle_guard,
        labels_balanced=bool(labels_balanced),
        sign_test=sign_test,
        no_discriminative_info=no_discriminative_info,
        observed_shuffle_gap=dict(
            positional_mean=float(np.mean([a for a, _ in pairs])),
            shuffled_mean=float(np.mean([b for _, b in pairs]))),
        chm_exact_all=all(abs(v["chm"] - 1.0) < 1e-12 for v in out.values()),
        chm_length_independent=bool(abs(out[first]["chm"]
                                        - out[last]["chm"]) < 1e-12),
        # ★ 不再要求「随 M 衰减」：构造性轴的特征就是与干扰量无关，
        #   强行要求衰减等于在挑任务让对手输（已废弃该判据）。
        all_pass=bool(labels_balanced and no_discriminative_info),
        deprecated=dict(
            old_pred_equals_truth="DEPRECATED_TAUTOLOGY",
            old_pos_degrades_rule="DEPRECATED_ALWAYS_TRUE",
            old_chain_telescope="DEPRECATED_CONSTANT_LABEL",
            old_parity_readout="DEPRECATED_DEGENERATE_EVEN_POPCOUNT",
            old_imbalanced_labels="DEPRECATED_MAJORITY_CLASS_ONLY",
            old_require_degradation="DEPRECATED_TASK_SHOPPING",
            old_handpicked_acc_thresholds="DEPRECATED_POSTHOC_THRESHOLD",
            why=("四次作废：① truth/pred 同读 f 是同义反复；② 干扰面未进基线输入"
                 "且判据恒真；③ 链式边望远镜相消；④ parity 读出在 ∂1=e_u⊕e_v "
                 "下 popcount 恒偶 ⇒ truth 300/300 全 0；⑤ 标签偏斜 0.27 时"
                 "线性头全预测常数得 0.73，打乱标签后完全相同 ⇒ 无信息；"
                 "⑥ 不再要求『随干扰衰减』（挑任务让对手输）；⑦ 删掉事后拍的 "
                 "0.60/0.03 阈值，改用 15 对配对符号检验。全部留档。")),
        honest=("CHM 的 1.000 是 ∂∘∂=0 的**构造性恒等式**（独立 oracle 验 + "
                "标签均衡 + 打乱守卫），不是训练出来的；位置基线是"
                "『有限宽线性 + mean-pooling + 标准 PE』的弱对照，"
                "**不宣称 attention 在原理上学不了该任务**。"
                "本轴是代数守恒/内容寻址轴，不是质量轴。"))

# ---------------------------------------------------------------------
# T2：收敛、信号对等的三臂 LM + 逐 seed 配对
# ---------------------------------------------------------------------
def _control_forward(E, Wq, Wk, Wv, W, b, ids, D, H, M):
    Z = np.asarray(E[ids], np.float64)                    # (L+1,M)
    Q, K, Vv = Z @ Wq, Z @ Wk, Z @ Wv
    S = (Q @ K.T) / math.sqrt(M)
    Lp1 = len(ids)
    pos = np.arange(Lp1)
    S = S - np.abs(pos[:, None] - pos[None, :]) * 0.5     # ALiBi
    S = S - np.triu(np.full((Lp1, Lp1), 1e9), 1)         # causal
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
    Y = P @ Vv
    feat = np.concatenate([Y[:, :D], np.zeros((Lp1, H))], axis=1)
    logits = feat @ W.T + b
    p = np.exp(logits[:-1] - logits[:-1].max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    y = np.asarray(ids[1:], dtype=np.int64)
    bpc = float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)) / LN2)
    return dict(logits=logits, p=p, y=y, bpc=bpc, Z=Z, Q=Q, K=K, Vv=Vv,
                P=P, Y=Y, feat=feat, ids=np.asarray(ids, np.int64))


def _control_backward(f, E, Wq, Wk, Wv, W, D, H, M):
    Lp1 = f["Z"].shape[0]
    dlog = np.zeros_like(f["logits"])
    p = f["p"].copy(); p[np.arange(len(f["y"])), f["y"]] -= 1.0
    dlog[:-1] = p / (max(len(f["y"]), 1) * LN2)
    dW = dlog.T @ f["feat"]; db = dlog.sum(axis=0)
    dfeat = dlog @ W
    dY = np.zeros((Lp1, M)); dY[:, :D] = dfeat[:, :D]
    dP = dY @ f["Vv"].T
    dS = f["P"] * (dP - (f["P"] * dP).sum(axis=1, keepdims=True))
    dQ = dS @ f["K"] / math.sqrt(M)
    dK = dS.T @ f["Q"] / math.sqrt(M)
    dV = f["P"].T @ dY
    dWq = f["Z"].T @ dQ; dWk = f["Z"].T @ dK; dWv = f["Z"].T @ dV
    dZ = dQ @ Wq.T + dK @ Wk.T + dV @ Wv.T
    dE = np.zeros_like(E); np.add.at(dE, f["ids"], dZ)
    return dict(dE=dE, dWq=dWq, dWk=dWk, dWv=dWv, dW=dW, db=db)


def _eval_bpc(arm, obj, te, L, D, H, M, nwin=24, seed=0):
    rng = np.random.default_rng(seed + 4242)
    vals = []
    for _ in range(nwin):
        st = int(rng.integers(0, max(len(te) - L - 1, 1)))
        ids = te[st:st + L + 1]
        if arm == "control":
            f = _control_forward(obj["E"], obj["Wq"], obj["Wk"],
                                 obj["Wv"], obj["W"], obj["b"],
                                 ids, D, H, M)
        else:
            f = obj["rt"].forward(ids, with_hom=(arm == "chm"))
        vals.append(f["bpc"])
    return float(np.mean(vals))


def t2_converged_fair_lm(seeds=(0, 1, 2), n_chars=40000, L=128,
                         D=8, M=16, H=8, steps=400, lr=0.05):
    """三臂：chm / spectral / control。

    信号对等：同一初始 E（同 seed）、同一 readout W/b 形状 (V,D+H)、
    同一 lr/优化器/步数/数据顺序；control 额外有 QKV (M,M)，
    **参数更多**，如实记 MAC 与参数账，不宣称严格等算力。
    硬守卫：三臂 3 seeds 全部 val_bpc < unigram_bpc − 0.2（真收敛）。
    """
    ids, V, _ = X22.load_ids(CORPUS, n_chars=n_chars)
    cut = int(len(ids) * 0.9); tr, te = ids[:cut], ids[cut:]
    cnt = np.bincount(tr, minlength=V).astype(np.float64)
    pv = cnt / cnt.sum(); pv = pv[pv > 0]
    unigram = float(-(pv * np.log2(pv)).sum())
    uniform = float(math.log2(V))
    rows = {}
    for sd in seeds:
        rng = np.random.default_rng(sd + 8100)
        E0 = rng.normal(0, 1 / np.sqrt(M), (V, M))
        W0 = rng.normal(0, 1 / np.sqrt(D + H), (V, D + H))
        b0 = np.zeros(V)
        seq = np.random.default_rng(sd + 9900)
        windows = [tr[int(seq.integers(0, max(len(tr) - L - 1, 1))):][:L + 1]
                   for _ in range(steps)]
        windows = [w for w in windows if len(w) == L + 1]
        for arm in ("chm", "spectral", "control"):
            if arm == "control":
                qrng = np.random.default_rng(sd + 8177)
                o = dict(E=E0.copy(), Wq=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         Wk=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         Wv=qrng.normal(0, 1 / np.sqrt(M), (M, M)),
                         W=W0.copy(), b=b0.copy())
                shapes = [o[k].shape for k in
                          ("E", "Wq", "Wk", "Wv", "W", "b")]
                keys = ("E", "Wq", "Wk", "Wv", "W", "b")
            else:
                rt = X.CHMRuntime(V, D=D, M=M, H=H, seed=sd)
                rt.E = E0.copy(); rt.W = W0.copy(); rt.b = b0.copy()
                o = dict(rt=rt)
                shapes = [rt.E.shape, rt.W.shape, rt.b.shape, rt.g.shape]
                keys = ("E", "W", "b", "g")
            opt = X22.Adam(shapes, lr=lr)
            curve = []
            for w in windows:
                if arm == "control":
                    f = _control_forward(o["E"], o["Wq"], o["Wk"], o["Wv"],
                                         o["W"], o["b"], w, D, H, M)
                    g = _control_backward(f, o["E"], o["Wq"], o["Wk"],
                                          o["Wv"], o["W"], D, H, M)
                    grads = [g["dE"], g["dWq"], g["dWk"], g["dWv"],
                             g["dW"], g["db"]]
                else:
                    f = o["rt"].forward(w, with_hom=(arm == "chm"))
                    g = o["rt"].backward(f)
                    grads = [g["dE"], g["dW"], g["db"], g["dg"]]
                params = [o[k] if arm == "control" else
                          getattr(o["rt"], k) for k in keys]
                new = opt.step(params, grads)
                if arm == "control":
                    for k, v in zip(keys, new): o[k] = v
                else:
                    o["rt"].E, o["rt"].W, o["rt"].b, o["rt"].g = new
                if len(curve) < 6 or (len(windows) - len(curve)) % 80 == 0:
                    curve.append(round(float(f["bpc"]), 4))
            val = _eval_bpc(arm, o, te, L, D, H, M, seed=sd)
            rows[f"s{sd}_{arm}"] = dict(val_bpc=float(val),
                                         final_train_bpc=float(f["bpc"]),
                                         curve=curve[:8])
    tab = {}
    for arm in ("chm", "spectral", "control"):
        v = [rows[f"s{sd}_{arm}"]["val_bpc"] for sd in seeds]
        tab[arm] = dict(mean=float(np.mean(v)), std=float(np.std(v, ddof=1)),
                        per_seed=[float(x) for x in v])
    pair = {}
    for other in ("spectral", "control"):
        d = [rows[f"s{sd}_chm"]["val_bpc"]
             - rows[f"s{sd}_{other}"]["val_bpc"] for sd in seeds]
        pair[f"chm_minus_{other}"] = dict(
            mean=float(np.mean(d)), std=float(np.std(d, ddof=1)),
            per_seed=[float(x) for x in d],
            crosses_zero=bool(min(d) < 0 < max(d)),
            n=int(len(d)),
            note="n=3，不做显著性检验，不宣称统计显著")
    converged = all(
        rows[f"s{sd}_{arm}"]["val_bpc"] < unigram - 0.2
        for sd in seeds for arm in ("chm", "spectral", "control"))
    # MAC / 参数账（解析口径，非硬件 cycle）
    mac = dict(
        chm_per_step=dict(spec_fft=int(5 * L * M * math.log2(max(M, 2))),
                          readout=int(L * (D + H) * V),
                          hom=int(L * 8)),
        control_per_step=dict(qkv=int(3 * L * M * M),
                              scores=int(L * L * M),
                              av=int(L * L * M),
                              readout=int(L * (D + H) * V)),
        control_extra_params=int(3 * M * M - M))
    mac["ratio_control_over_chm"] = float(
        (mac["control_per_step"]["qkv"] + mac["control_per_step"]["scores"]
         + mac["control_per_step"]["av"]) /
        max(mac["chm_per_step"]["spec_fft"] + mac["chm_per_step"]["hom"], 1))
    return dict(
        rows=rows, table=tab, pairwise=pair,
        corpus=dict(path="deps/corpus.txt", n_chars=n_chars,
                    V=int(V), L=int(L), D=int(D), M=int(M), H=int(H),
                    steps=int(steps), lr=float(lr), held_out_windows=24),
        baselines=dict(uniform_bpc=uniform, unigram_bpc=unigram,
                       convergence_threshold=float(unigram - 0.2)),
        converged=converged,
        all_finite=bool(all(math.isfinite(v["val_bpc"])
                            for v in rows.values())),
        ledger=mac,
        fairness_note=("三臂同 E0 / 同 W0 / 同 b0 / 同 lr / 同优化器 / "
                       "同步数 / 同数据顺序；control 额外含 QKV (M,M)，"
                       "参数更多且每步 MAC 更高（账本见 ledger）。"
                       "这是【等步数、等信号、control 更贵】的对照，"
                       "**不是严格等算力**，不外推到 1B 质量。"),
        honest=("这是 R26 欠的收敛债：所有臂必须真学到 unigram 以下才计入。"
                "若某臂未收敛，converged=False 并如实保留，不包装。"
                "配对差值 n=3，不做显著性检验。"))
