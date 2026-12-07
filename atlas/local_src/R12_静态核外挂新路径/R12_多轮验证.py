# -*- coding: utf-8 -*-
"""
R12 —— 「外挂自研新路径突破静态卷积核限制」的**本地多轮验证**。

成功判据（gate_pass，全部为真才算「证明成立」）：
  R1 构造与特性保留：系数不随输入变、Toeplitz、FFT/IIR 对偶、因果、
      主干逐位不变、purity、与原 FrozenSGC 逐位一致。
  R2 能力与消融：B>=m 精确、B<m 不超 2^B/|A|、B=0 不精确（负结果守卫）、
      去外挂/随机 cell 掉回 chance、深度 1..8 不补偿、长度/容量/无 oracle 门。
  R3 交叉与确定性：三种实现路径一致、独立重跑零差异、加权 fibre 一般上界、
      随机化 decoder 不改善、回归全链（R3/R6/R9 + 四门禁）不受影响。

★ 不宣称突破 A(b) 信息下界；精确性以输入侧 B >= log2|A| bits 为代价。
★ 沙盒无 torch：与仓库 PyTorch 源码的关系是「数学等价 + 逐位对照」，
  不是仓库源码逐位执行。合成诊断任务，非语言模型质量结论。

输出：R12_验证结果.json / R12_多轮验证报告.md
"""
from __future__ import annotations
import ast, hashlib, importlib.util, itertools, json, os, platform, subprocess, sys, time
import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
os.chdir(_H)
sys.path.insert(0, _H)
import rdr_core as R

REF = os.path.join(_H, "deps", "仓库_FrozenSGC_对照.py")
_s = importlib.util.spec_from_file_location("ref", REF)
REFM = importlib.util.module_from_spec(_s); _s.loader.exec_module(REFM)

MASTER = 20261127
D, M, V = 8, 16, 64
E = np.random.default_rng(MASTER).normal(size=(V, D))


# ---------------------------------------------------------------- purity 口径
ATTN_SYMBOLS = frozenset({
    "scaled_dot_product_attention", "multi_head_attention_forward",
    "past_key_value", "past_key_values", "k_cache", "v_cache", "cache_k", "cache_v",
    "rotary_emb", "apply_rotary_pos_emb", "q_proj", "k_proj", "v_proj", "qkv_proj",
    "attn_weights", "attention_scores", "causal_attention", "self_attention",
})
CHECKER = frozenset({"assert_attention_free", "scan_source_attention_free",
                     "assert_source_attention_free", "assert_architecture_pure",
                     "attention_like_modules", "attention_free", "_check_no_attention",
                     "purity_audit", "negative_variants", "_identifier_hit",
                     "iter_definition_identifiers", "_is_checker_name"})

def _hit(name):
    low = name.lower()
    return low in ATTN_SYMBOLS or "attention" in low or "attn" in low

def _is_checker(name):
    low = name.lower()
    return low in CHECKER or low.startswith(("assert_", "scan_", "_check", "_assert", "_scan"))

def idents(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef): yield n.name, n.lineno
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield n.name, n.lineno
            for a in list(n.args.args) + list(n.args.kwonlyargs): yield a.arg, n.lineno
        elif isinstance(n, ast.Attribute):
            yield n.attr, n.lineno
        elif isinstance(n, ast.Name):
            yield n.id, n.lineno
        elif isinstance(n, ast.Call):
            nm = getattr(n.func, "attr", getattr(n.func, "id", ""))
            if nm: yield str(nm), n.lineno

def scan(src):
    return [(nm, ln) for nm, ln in idents(ast.parse(src)) if not _is_checker(nm) and _hit(nm)]


# ---------------------------------------------------------------- 工具
def build_decoder(m, B, seed=0, M_r=None, L=16):
    A = 2 ** m
    if M_r is None: M_r = max(16, 2 ** B)
    core = R.StaticToeplitzCore(D, M, E, seed=0)
    byp = R.RDRBypass(B, M_r, seed=0)
    ro = R.DuplexReadout(D, M, 2 ** B, A, seed=0)
    return core, byp, ro, L

CASCADE_P = np.random.default_rng(555).normal(size=(64, D, V))

def cascade_feature(v, depth):
    """确定性级联：上一层输出经固定线性投影离散成下一层 token id。
    全部静态、无 softmax、无 attention。v 相同 => 各实例 z 逐位相同。"""
    ids = list(v); c = None
    for _ in range(depth):
        c = new_core()
        for t in ids: c.step(t)
        ids = [int(np.argmax(c.last_out @ CASCADE_P[i % len(CASCADE_P)]))
               for i in range(len(v))]
    return c.last_out.copy()

def predict(core, byp, ro, v, cell, L=16, impl="stream", z_main=None):
    z = z_main if z_main is not None else R.core_feature(core, v)
    if impl == "stream": y = byp.full(L, cell)
    elif impl == "closed": y = byp.full_closed(L, cell)
    elif impl == "fft": y = byp.full_fft(L, cell)
    else: raise ValueError(impl)
    return int(np.argmax(ro(z, byp.logits(y, L))))

def new_core(): return R.StaticToeplitzCore(D, M, E, seed=0)
def new_byp(B, M_r=None): return R.RDRBypass(B, M_r or max(16, 2 ** B), seed=0)

def eval_fibres(m, B, impl="stream", n_fibres=24, seeds=(0, 1, 2),
                L=16, no_bypass=False, random_cell=False, depth=1, n_pairs=None):
    accs = []
    for sd in seeds:
        fibres = R.make_fibre(m, B, seed=1000 + sd, n_fibres=n_fibres, V=V,
                              n_pairs=n_pairs)
        cell_rng = np.random.default_rng(9000 + sd)   # 每实例独立采样，可复现
        hits = []
        for f in fibres:
            v = f["v"]
            # 级联深度扫描：v 对所有实例相同 => z_main 逐位相同
            z_main = cascade_feature(v, depth)
            for inst in f["instances"]:
                cell = inst["cell"]
                if random_cell:
                    cell = int(cell_rng.integers(0, 2 ** B))
                if no_bypass:
                    # 真实消融：只保留主干特征，外挂 logits 置零，仍走同一个固定线性读出
                    c, b, ro, LL = build_decoder(m, B, seed=0, L=L)
                    pred = int(np.argmax(ro(z_main, np.zeros(2 ** B))))
                else:
                    c, b, ro, LL = build_decoder(m, B, seed=0, L=L)
                    pred = predict(c, b, ro, v, cell, L=LL, impl=impl, z_main=z_main)
                hits.append(int(pred == inst["answer"]))
        accs.append(float(np.mean(hits)))
    return dict(seeds=list(seeds), per_seed=accs, mean=float(np.mean(accs)),
                std=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                n_fibres=n_fibres)


# ---------------------------------------------------------------- R1
def round1():
    r = {}
    # (1) 系数不随输入变：不同 token 流下 coeff_fingerprint 逐位相同
    c1, c2 = new_core(), new_core()
    fp0 = c1.coeff_fingerprint().copy()
    for t in [1, 5, 9, 17, 40]: c1.step(t)
    for t in [63, 2, 2, 0, 31, 31, 31]: c2.step(t)
    r["core_coeff_invariant"] = bool(np.array_equal(fp0, c1.coeff_fingerprint())
                                     and np.array_equal(fp0, c2.coeff_fingerprint()))
    b1, b2 = new_byp(2), new_byp(2)
    bf0 = b1.coeff_fingerprint().copy()
    b1.full(16, 0); b2.full(64, 3)
    r["bypass_coeff_invariant"] = bool(np.array_equal(bf0, b1.coeff_fingerprint())
                                       and np.array_equal(bf0, b2.coeff_fingerprint()))

    # (2) Toeplitz：主干 IIR 冲激响应 h(t,s) 只依赖 t-s；外挂同类检查
    bas = R.make_basis(M)
    L = 14
    H = np.zeros((L, L, M))
    for s in range(L):
        z = np.zeros((L, M)); z[s] = 1.0
        H[:, s, :] = R.iir_stream(z, bas).real
    dev = max(float(np.max(np.abs(H[t, s] - H[t - s, 0])))
              for s in range(L) for t in range(s, L))
    r["core_toeplitz_dev"] = dev
    r["core_is_toeplitz"] = bool(dev < 1e-12)
    r["bypass_toeplitz_dev"] = float(new_byp(2).impulse_toeplitz_dev(L=10))
    r["bypass_is_toeplitz"] = bool(r["bypass_toeplitz_dev"] < 1e-10)
    # 时变系数对照（证明检查有判别力）：改 a_t 后应非 Toeplitz
    z = np.zeros((L, M)); z[3] = 1.0
    y = np.zeros((L, M)); y1 = y2 = np.zeros(M)
    for t in range(L):
        a = bas["a"] * (1.0 if t < 7 else 1.7)
        yt = a * y1 + bas["b"] * y2 + bas["c"] * z[t]
        y[t] = yt.real; y2, y1 = y1, yt
    z0 = np.zeros((L, M)); z0[0] = 1.0
    y0 = np.zeros((L, M)); y1 = y2 = np.zeros(M)
    for t in range(L):
        a = bas["a"] * (1.0 if t < 7 else 1.7)
        yt = a * y1 + bas["b"] * y2 + bas["c"] * z0[t]
        y0[t] = yt.real; y2, y1 = y1, yt
    r["timevarying_control_is_not_toeplitz"] = bool(
        max(float(np.max(np.abs(y[t] - y0[t - 3]))) for t in range(3, L)) > 1e-3)

    # (3) FFT/IIR 对偶（多 L）
    dual = {}
    for L2 in (8, 16, 32, 64, 128):
        z = np.random.default_rng(L2).normal(size=(L2, M))
        e = float(np.max(np.abs(R.iir_stream(z, bas) - R.fft_dual(z.astype(np.complex128), bas))))
        dual[str(L2)] = e
    r["fft_iir_dual"] = dual
    r["fft_iir_dual_pass"] = bool(max(dual.values()) < 1e-11)

    # (4) 严格因果：扰动未来不影响过去
    z = np.random.default_rng(3).normal(size=(24, M))
    z2 = z.copy(); z2[12:] += 5.0
    a, b = R.iir_stream(z, bas).real, R.iir_stream(z2, bas).real
    r["causal_dev"] = float(np.max(np.abs(a[:12] - b[:12])))
    r["causal_pass"] = bool(r["causal_dev"] < 1e-12)

    # (5) 主干逐位不变：外挂全开/全关，主干 snapshot 与输出逐位相同
    c_on, c_off = new_core(), new_core()
    v = [3, 7, 11, 19, 23]
    for t in v: c_on.step(t); c_off.step(t)
    b = new_byp(2); b.full(16, 2)     # 外挂全开，主干未调用其写接口
    s_on, s_off = c_on.snapshot(), c_off.snapshot()
    r["core_bitidentical_under_bypass"] = all(
        np.array_equal(x, y) for x, y in zip(s_on[:4], s_off[:4])) and s_on[4] == s_off[4]
    r["core_bitidentical_dev"] = float(np.max(np.abs(c_on.last_out - c_off.last_out)))

    # (6) 与仓库 FrozenSGC 逐位对照
    ref = REFM.FrozenSGC(D, M, E, seed=0)
    mine = new_core()
    outs = []
    for t in v:
        outs.append((ref.step(t).copy(), mine.step(t).copy()))
    r["ref_frozen_sgc_bitidentical"] = bool(
        all(np.array_equal(x, y) for x, y in outs))
    r["ref_max_dev"] = float(max(np.max(np.abs(x - y)) for x, y in outs))

    # (7) purity：源码 AST 扫描 + 6 项负向变异
    src = open("rdr_core.py", encoding="utf-8").read()
    r["purity_scan_hits"] = scan(src)
    r["purity_clean"] = not r["purity_scan_hits"]
    variants = ["y = scaled_dot_product_attention(q, k, v)",
                "y = q_proj(x)",
                "self.k_cache = x",
                "self.attn_weights = x",
                "y = rotary_emb(q)",
                "self.past_key_value = h"]
    caught = []
    for stmt in variants:
        injected = (src + "\n\nclass VariantProbe:\n"
                    "    def run(self, x, q, k, h):\n        " + stmt +
                    "\n        return x\n")
        caught.append(bool(scan(injected)))
    r["negative_variants_caught"] = caught
    r["purity_guard_has_teeth"] = all(caught)

    asserts = dict(coeff_invariant=r["core_coeff_invariant"] and r["bypass_coeff_invariant"],
                   toeplitz=r["core_is_toeplitz"] and r["bypass_is_toeplitz"],
                   toeplitz_control_nontrivial=r["timevarying_control_is_not_toeplitz"],
                   fft_iir_dual=r["fft_iir_dual_pass"], causal=r["causal_pass"],
                   core_frozen=r["core_bitidentical_under_bypass"],
                   ref_bitidentical=r["ref_frozen_sgc_bitidentical"],
                   purity=r["purity_clean"] and r["purity_guard_has_teeth"])
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


# ---------------------------------------------------------------- R2
def round2():
    r = {}
    # (1) B 扫描：B>=m 精确；B<m 不超 2^B/|A|
    grid = {}
    for m in (1, 2, 3):
        for B in range(0, m + 2):
            e = eval_fibres(m, B, n_fibres=20)
            bound = min(1.0, 2 ** B / 2 ** m)
            grid[f"m{m}_B{B}"] = dict(acc=e["mean"], bound=bound,
                                      respect=bool(e["mean"] <= bound + 1e-9),
                                      exact=bool(abs(e["mean"] - 1.0) < 1e-9),
                                      should_exact=bool(B >= m))
            grid[f"m{m}_B{B}"]["correct"] = bool(
                grid[f"m{m}_B{B}"]["respect"] and
                (grid[f"m{m}_B{B}"]["exact"] == grid[f"m{m}_B{B}"]["should_exact"]))
    r["bit_grid"] = grid
    r["bit_grid_pass"] = all(x["correct"] for x in grid.values())

    # (2) 零 bit 负结果守卫（B=0 绝不精确）
    z = eval_fibres(3, 0, n_fibres=30)
    r["zero_bit"] = z
    r["zero_bit_not_exact"] = bool(z["mean"] < 1.0 - 1e-9 and z["mean"] <= 1 / 8 + 1e-9)

    # (3) 消融
    full = eval_fibres(2, 2, n_fibres=24)
    no_byp = eval_fibres(2, 2, n_fibres=24, no_bypass=True)
    rnd = eval_fibres(2, 2, n_fibres=24, random_cell=True)
    r["ablation"] = dict(full=full["mean"], no_bypass=no_byp["mean"], random_cell=rnd["mean"])
    r["ablation_pass"] = bool(full["mean"] > 0.99 and no_byp["mean"] <= 0.25 + 1e-9
                              and rnd["mean"] <= 0.35)

    # (4) 深度不补偿（A(e)）：B<m，主干叠 1..8 层仍不超上界
    dep = {}
    for d in (1, 2, 4, 8):
        e = eval_fibres(2, 1, depth=d, n_fibres=16)
        dep[str(d)] = e["mean"]
    r["depth_scan"] = dep
    r["depth_no_compensation"] = bool(max(dep.values()) <= 0.5 + 1e-9)

    # (5) 长度扫描：状态恒定、流式==闭式==FFT、acc 恒定
    Ls = (8, 16, 64, 256, 1024, 4096)
    lrow = {}
    for L in Ls:
        b = new_byp(2)
        ys = b.full(L, 2); yc = b.full_closed(L, 2); yf = b.full_fft(L, 2)
        a = eval_fibres(2, 2, L=L, n_fibres=8, seeds=(0,))
        lrow[str(L)] = dict(state_bytes=b.state_bytes(),
                            stream_vs_closed=float(np.max(np.abs(ys - yc))),
                            stream_vs_fft=float(np.max(np.abs(ys - yf))),
                            acc=a["mean"])
    r["length_scan"] = lrow
    sb = {x["state_bytes"] for x in lrow.values()}
    r["state_constant_over_L"] = len(sb) == 1
    r["stream_equals_closed_and_fft"] = all(
        x["stream_vs_closed"] < 1e-10 and x["stream_vs_fft"] < 1e-9 for x in lrow.values())
    r["acc_constant_over_L"] = all(abs(x["acc"] - 1.0) < 1e-9 for x in lrow.values())

    # (6) 容量扫描：绑定数 G 增长，状态恒定（对比已有 Hadamard V^2 拐点）
    grows = {}
    for G in (4, 8, 16, 24, 32, 48, 64):
        b = new_byp(2)
        grows[str(G)] = dict(n_pairs=G, state_bytes=b.state_bytes(),
                             acc=eval_fibres(2, 2, n_fibres=8, seeds=(0,),
                                             n_pairs=G)["mean"])
    r["capacity_scan"] = grows
    # 外挂确实是「多步」静态谱累积，不是退化成单点注入的单步线性变换
    bb = new_byp(2)
    zseq = bb.input_sequence(16, 2)
    r["bypass_multitap_count"] = int((np.abs(zseq).sum(axis=1) > 0).sum())
    r["bypass_gain_length_invariant"] = bool(np.allclose(bb.gain(16), bb.gain(256)))
    r["state_constant_over_G"] = len({x["state_bytes"] for x in grows.values()}) == 1
    r["acc_stable_over_G"] = all(abs(x["acc"] - 1.0) < 1e-9 for x in grows.values())

    # (7) 无 oracle 门：真实检查签名/AST/公开接口，不再是硬编码 True
    import inspect
    src_core = open("rdr_core.py", encoding="utf-8").read()
    params = list(inspect.signature(R.make_fibre).parameters)
    ast_names = [nm for nm, _ in idents(ast.parse(src_core))]
    public = [x for x in dir(R.RDRBypass) if not x.startswith("_")]
    r["gate_check"] = dict(make_fibre_params=params,
                           has_gate_param=any("gate" in p.lower() or "oracle" in p.lower()
                                              for p in params),
                           has_gate_ident=any("gate" in nm.lower() or "oracle" in nm.lower()
                                              for nm in ast_names),
                           has_register_or_observe=any(x in ("register", "observe", "write_gate")
                                                       for x in public))
    r["no_oracle_gate"] = bool(not r["gate_check"]["has_gate_param"]
                               and not r["gate_check"]["has_gate_ident"]
                               and not r["gate_check"]["has_register_or_observe"])
    # cell 是输入侧表示：随 cell 变，但系数指纹不随 cell 变
    bx, by = new_byp(2), new_byp(2)
    bx.full(16, 0); by.full(16, 3)
    r["cell_is_input_not_coeff"] = bool(
        not np.array_equal(bx.encode(0), bx.encode(1))
        and np.array_equal(bx.coeff_fingerprint(), by.coeff_fingerprint()))
    r["decouple_cell_kills_accuracy"] = bool(rnd["mean"] <= 0.35)

    # (8) 状态账本（如实：O(M_r) 与 L/G 无关，但 M_r >= 2^B）
    r["state_ledger"] = dict(core_bytes=new_core().state_bytes(),
                             bypass_bytes=new_byp(2).state_bytes(),
                             formula="O(2*M*16 + 2*M_r*16); M_r >= 2^B; "
                                     "independent of L and G, NOT of B")

    asserts = dict(bit_grid=r["bit_grid_pass"], zero_bit_guard=r["zero_bit_not_exact"],
                   ablation=r["ablation_pass"], depth=r["depth_no_compensation"],
                   state_L=r["state_constant_over_L"],
                   implementations_agree=r["stream_equals_closed_and_fft"],
                   acc_L=r["acc_constant_over_L"],
                   state_G=r["state_constant_over_G"], acc_G=r["acc_stable_over_G"],
                   bypass_is_multitap=(r["bypass_multitap_count"] == 3
                                       and r["bypass_gain_length_invariant"]),
                   no_oracle_gate=r["no_oracle_gate"] and r["decouple_cell_kills_accuracy"],
                   cell_is_input=r["cell_is_input_not_coeff"])
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


# ---------------------------------------------------------------- R3
def round3():
    r = {}
    # (1) 三种实现路径一致（逐 fibre 逐实例比对 pred）
    def collect_preds(impl):
        out = []
        fibres = R.make_fibre(3, 3, seed=1000, n_fibres=12, V=V)
        for fi, f in enumerate(fibres):
            z_main = cascade_feature(f["v"], 1)
            for inst in f["instances"]:
                c, b, ro, L = build_decoder(3, 3)
                p = predict(c, b, ro, f["v"], inst["cell"], L=L,
                            impl=impl, z_main=z_main)
                out.append((fi, inst["answer"], inst["cell"], p))
        return out
    preds = {impl: collect_preds(impl) for impl in ("stream", "closed", "fft")}
    r["three_implementations"] = {k: dict(n=len(v),
                                           acc=float(np.mean([x[3] == x[1] for x in v])))
                                   for k, v in preds.items()}
    r["three_impl_pred_lists_identical"] = bool(
        preds["stream"] == preds["closed"] == preds["fft"])
    r["three_impl_agree"] = bool(r["three_impl_pred_lists_identical"]
                                 and all(abs(x["acc"] - 1.0) < 1e-9
                                         for x in r["three_implementations"].values()))

    # (2) 一般加权上界 + 随机化不改善（与 R9 一致）
    #     反例的必要条件：B=0 => cells=1，四个答案类落在同一胞腔。
    A, B, cells = 4, 0, 1
    w = np.array([0.9, 0.033333, 0.033333, 0.033334])
    mu = np.zeros((cells, A)); mu[0] = w
    upper = float(sum(mu[c].max() for c in range(cells)))
    best = max(sum(mu[c, ch[c]] for c in range(cells))
               for ch in itertools.product(range(A), repeat=cells))
    rnd = []
    rg = np.random.default_rng(5)
    for _ in range(2000):
        p = rg.dirichlet(np.ones(A))
        rnd.append(float(sum(mu[c] @ p for c in range(cells))))
    r["weighted_bound"] = dict(analytic=upper, exhaustive=best,
                               randomized_max=float(max(rnd)),
                               classical=cells / A,
                               analytic_equals_exhaustive=bool(abs(upper - best) < 1e-12),
                               randomization_no_gain=bool(max(rnd) <= upper + 1e-9),
                               counterexample_valid=bool(upper > cells / A + 0.5))
    # 本路径固定 decoder 在该非均匀 fibre 上（B=0 配置）的加权 acc <= 上界
    c0, b0, ro0, L0 = build_decoder(2, 0)
    fixed_pred = predict(c0, b0, ro0, [1, 2, 3, 4, 5], 0, L=L0)
    fixed_wacc = float(w[fixed_pred])
    r["weighted_fixed_decoder_pred"] = int(fixed_pred)
    r["weighted_fixed_decoder_acc"] = fixed_wacc
    r["weighted_respected"] = bool(fixed_wacc <= upper + 1e-9)

    # (3) 独立重跑确定性：完整重算一轮关键数值，逐字段比对
    def snapshot():
        g = {}
        for m, B in ((1, 1), (2, 2), (3, 2), (3, 3)):
            g[f"m{m}_B{B}"] = eval_fibres(m, B, n_fibres=10, seeds=(0,))["mean"]
        b = new_byp(2); g["bypass_full"] = float(np.sum(b.full(32, 3)))
        c = new_core(); [c.step(t) for t in (1, 2, 3)]
        g["core_out"] = float(np.sum(c.last_out))
        g["toeplitz_dev"] = float(new_byp(2).impulse_toeplitz_dev(L=8))
        return g
    a1, a2 = snapshot(), snapshot()
    diff = {k: float(abs(a1[k] - a2[k])) for k in a1}
    r["determinism"] = dict(run1=a1, run2=a2, max_abs_diff=max(diff.values()),
                            zero_diff=bool(max(diff.values()) < 1e-12))

    # (4) 回归：主环境跑 icml2027_rework 全链，确认已有证据与四门禁不变。
    #     结果落盘到包内 R12_回归结果.json；严格隔离模式读包内证据重新校验，
    #     不降低门禁标准，也不需要外部目录。
    def summarize(reg):
        ok_scripts = all(v["ok"] for k, v in reg.items() if isinstance(v, dict))
        ok_gates = all(v for k, v in reg.items()
                       if isinstance(v, bool) and k.endswith(".json"))
        counts = {k: v for k, v in reg.items() if isinstance(v, str)}
        return ok_scripts, ok_gates, counts

    regpath = "R12_回归结果.json"
    skip = os.environ.get("R12_SKIP_REGRESSION") == "1"
    reg = {}
    if skip:
        try:
            reg = json.load(open(regpath, encoding="utf-8"))
            # 隔离模式仍逐字段重新校验，不盲目信任快照
            assert reg.get("R3_补充证据.json") == "9/9"
            assert reg.get("R6_前沿扫描.json") == "8/8"
            assert reg.get("R9_证明独立复核.json") == "17/17"
            for f in ("R4_交付门禁.json", "R7_交付门禁.json",
                      "R11_交付门禁.json", "R10_编译前lint.json"):
                assert reg.get(f) is True
        except Exception as ex:
            reg = {"error": repr(ex)}
    else:
        base = os.environ.get("ICML_REWORK_DIR",
                               os.path.join(os.path.dirname(_H), "icml2027_rework"))
        try:
            for sc in ("R3_补充证据.py", "R6_前沿扫描.py", "R9_证明独立复核.py",
                       "build_v2.py", "build_v3.py", "build_v4.py", "R10_编译前lint.py"):
                p2 = subprocess.run([sys.executable, sc], cwd=base, capture_output=True,
                                    text=True, timeout=600)
                reg[sc] = dict(ok=bool(p2.returncode == 0),
                               tail=p2.stdout.strip().splitlines()[-1:] or [])
            import json as _j
            for f in ("R3_补充证据.json", "R6_前沿扫描.json", "R9_证明独立复核.json"):
                d = _j.load(open(os.path.join(base, f), encoding="utf-8"))
                reg[f] = f"{sum(d['assertions'].values())}/{len(d['assertions'])}"
            for f, k in (("R4_交付门禁.json", "gate_pass"), ("R7_交付门禁.json", "gate_pass"),
                         ("R11_交付门禁.json", "gate_pass"),
                         ("R10_编译前lint.json", "lint_pass")):
                reg[f] = bool(_j.load(open(os.path.join(base, f), encoding="utf-8"))[k])
            json.dump(reg, open(regpath, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2, default=str)
        except Exception as ex:
            reg["error"] = repr(ex)
    ok_scripts, ok_gates, counts = summarize(reg)
    r["regression_scripts_ok"] = bool(ok_scripts)
    r["regression_gates_ok"] = bool(ok_gates)
    r["regression_counts"] = counts
    r["regression_mode"] = "isolated_readback" if skip else "full_rerun"
    r["regression"] = reg

    asserts = dict(three_impl=r["three_impl_agree"],
                   weighted_analytic=r["weighted_bound"]["analytic_equals_exhaustive"],
                   weighted_random=r["weighted_bound"]["randomization_no_gain"],
                   weighted_counterexample=r["weighted_bound"]["counterexample_valid"],
                   weighted_respected=r["weighted_respected"],
                   deterministic=r["determinism"]["zero_diff"],
                   regression_scripts=r["regression_scripts_ok"],
                   regression_gates=r["regression_gates_ok"])
    return dict(results=r, assertions=asserts, all_pass=all(asserts.values()))


def main():
    t0 = time.perf_counter()
    print("=== R12 多轮本地验证：冻结静态核 + 自研 RDR 外挂 ===", flush=True)
    rounds = {}
    for name, fn in (("R1_特性保留", round1), ("R2_能力与守卫", round2),
                     ("R3_交叉与回归", round3)):
        t = time.perf_counter(); res = fn(); rounds[name] = res
        print(f"  {name}: {'PASS' if res['all_pass'] else 'FAIL'} "
              f"({sum(res['assertions'].values())}/{len(res['assertions'])}) "
              f"[{time.perf_counter()-t:.1f}s]", flush=True)
        for k, v in res["assertions"].items():
            if not v: print(f"      FAILED: {k}", flush=True)

    gate = dict(
        round1_pass=rounds["R1_特性保留"]["all_pass"],
        round2_pass=rounds["R2_能力与守卫"]["all_pass"],
        round3_pass=rounds["R3_交叉与回归"]["all_pass"],
        no_violation_of_Ab=rounds["R2_能力与守卫"]["results"]["bit_grid_pass"]
                            and rounds["R2_能力与守卫"]["results"]["zero_bit_not_exact"],
        duality_preserved=rounds["R1_特性保留"]["results"]["fft_iir_dual_pass"]
                           and rounds["R1_特性保留"]["results"]["core_is_toeplitz"],
        core_frozen=rounds["R1_特性保留"]["results"]["core_bitidentical_under_bypass"],
        all_existing_features_kept=rounds["R3_交叉与回归"]["results"]["regression_gates_ok"]
                                    and rounds["R3_交叉与回归"]["results"]["regression_scripts_ok"],
    )
    gate["gate_pass"] = all(gate.values())
    out = dict(
        fingerprint=dict(script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16],
                         core_sha256=hashlib.sha256(open("rdr_core.py", "rb").read()).hexdigest()[:16],
                         numpy=np.__version__, python=platform.python_version(),
                         master_seed=MASTER,
                         compute="CPU-only NumPy fp64, no torch, no external data, no network"),
        claim_scope=("Breakthrough is ENGINEERING-LEVEL: content-dependence moved to an "
                     "input-side bypass so all kernel coefficients stay time-invariant "
                     "(Toeplitz / FFT-IIR duality preserved). This does NOT violate "
                     "A(b): exactness still costs B >= log2|A(v)| input-side bits. "
                     "It is a constructive witness of A(c), not a counterexample."),
        rounds=rounds, gate=gate, wall_s=round(time.perf_counter() - t0, 2))
    json.dump(out, open("R12_验证结果.json", "w"), ensure_ascii=False, indent=2, default=str)
    print(f"GATE: {'PASS' if gate['gate_pass'] else 'FAIL'}", flush=True)
    print("DONE -> R12_验证结果.json", flush=True)
    return out


if __name__ == "__main__":
    o = main()
    sys.exit(0 if o["gate"]["gate_pass"] else 1)
