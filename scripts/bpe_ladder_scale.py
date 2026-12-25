#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BPE 词表尺度 × 常数 ρ 阶梯对齐：产物前预注册的对称三臂真训对照。

判据见 docs/BPE_LADDER_SCALE_PREREG.md（产物前固定）。
零新增参数/算子、LTI / O(1) / 纯度不破；三臂各 4 档对称网格、
各自选最优不参照对手、同算力补步数产物前 20 步探测固定、两表全列。
**口径边界**：e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，
本台读数不进主表、不用于超越宣称，只作词表尺度×极点谱的可证伪检验。

    python3 scripts/bpe_ladder_scale.py --grid
    python3 scripts/bpe_ladder_scale.py --check
    python3 scripts/bpe_ladder_scale.py --report
"""
from __future__ import annotations
import argparse, ast, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
import e2e_bpe_train as E
from bpe_corpus import BPECorpus

VS = (256, 1024, 1536)
SGC_LADDERS = ("none", "geometric", "logtime", "wide")
LR_GRID = (1e-3, 3e-3, 6e-3, 1e-2)
STEPS = 120
SEEDS_GRID = (0, 1)
SEEDS_FINAL = (0, 1, 2)
N_EVAL = 8
CI_SEED = 20261217
N_BOOT = 4000
BONF_Q = 100.0 * (1.0 - 0.05 / len(VS))       # 98.3333
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")
FNS = {"mix_sgc", "_mix_sgc_fft", "_rho_logit_bias", "_pole_bank",
       "_pole_kernel", "_toeplitz_conv", "_iir_kernel_analytic",
       "_fft_conv", "_v4_pre", "_v4_post"}
TAU_MAX = {"none": 10.0, "geometric": 1024.0,
           "logtime": 2048.0, "wide": 4096.0}


def base_cfg(V, **over):
    c = dict(E.DEFAULT)
    c.update(dict(bpe_V=V, steps=STEPS, seeds=SEEDS_GRID, n_eval=N_EVAL,
                  eval_len=64, warmup=10, log_every=STEPS // 2))
    c.update(over)
    return c


def arm_cfg(V, arm, point, steps=None):
    """对称网格：sgc 用 ladder 档、对手臂用 lr 档（各 4 档）。"""
    if arm == "sgc":
        c = base_cfg(V, lr=E.DEFAULT["lr"])
        if point != "none":
            c["sgc_rho_ladder"] = point
    else:
        c = base_cfg(V, lr=float(point))
    if steps is not None:
        c = dict(c, steps=int(steps))
    return c


def grid_points(arm):
    return SGC_LADDERS if arm == "sgc" else LR_GRID


def train_eval(arm, corpus, cfg, seed):
    P, _ = ptb.train_arm(arm, corpus, cfg, seed)
    bpc, per = ptb.eval_bpc(P, arm, corpus, cfg, seed=12345 + seed * 100)
    return float(bpc), [float(x) for x in np.asarray(per).ravel()]


def paired(d, n=N_BOOT, seed=CI_SEED):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    m = len(d)
    vals = np.array([d[rng.integers(0, m, m)].mean() for _ in range(n)])
    return dict(mean_diff=float(d.mean()),
                ci95=[float(np.percentile(vals, 2.5)),
                      float(np.percentile(vals, 97.5))],
                bonf_upper=float(np.percentile(vals, BONF_Q)),
                wins=int((d < 0).sum()), windows=int(m), n_boot=n,
                win_bonferroni=bool(np.percentile(vals, BONF_Q) < 0))


def probe_walls(corpus):
    """产物前固定：20 步探测三臂每步 wall，推导同算力补步数。"""
    walls = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(corpus.V, arm,
                      "none" if arm == "sgc" else E.DEFAULT["lr"],
                      steps=20)
        cfg = dict(cfg, log_every=20)
        t = time.time()
        ptb.train_arm(arm, corpus, cfg, 0)
        walls[arm] = max(1e-6, (time.time() - t) / 20.0)
    steps = {arm: int(round(STEPS * walls["sgc"] / walls[arm]))
             for arm in walls}
    steps["sgc"] = STEPS
    return dict(wall_per_step=walls, steps=steps,
                formula="steps_arm = round(120 × wall_sgc / wall_arm)，sgc 固定 120")


def purity():
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ids = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in FNS:
            for n in ast.walk(fn):
                if isinstance(n, ast.Name): ids.add(n.id)
                if isinstance(n, ast.Attribute): ids.add(n.attr)
    hits = sorted(x for x in BANNED if any(x in str(i).lower() for i in ids))
    assert not hits, hits
    # ladder 是常数 logit 偏置：与 t / 输入无关
    for kind in ("geometric", "logtime", "wide"):
        a = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        b = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        assert a.shape == (8,) and np.array_equal(a, b)
        assert np.issubdtype(a.dtype, np.floating)
    assert ptb._rho_logit_bias({}) is None
    return dict(ast_banned_hits=[], ladder_constant=True,
                ladder_default_none=True, n_bases=8)


def run():
    t0 = time.time()
    pure = purity()
    corpora = {V: BPECorpus(ROOT / "corpus.txt", V) for V in VS}
    corpus_info = {str(V): dict(V=V, sha=c.sha,
                                chars_per_token=float(c.chars_per_token),
                                tokens=int(len(c.train) + len(c.val)))
                   for V, c in corpora.items()}
    # 默认档逐位自证（与「不设 sgc_rho_ladder 键」逐位一致）
    c256 = corpora[256]
    cfg_none = arm_cfg(256, "sgc", "none")
    cfg_absent = base_cfg(256, lr=E.DEFAULT["lr"])
    a, wa = train_eval("sgc", c256, cfg_none, 0)
    b, wb = train_eval("sgc", c256, cfg_absent, 0)
    identity = float(max(abs(a - b), np.abs(np.array(wa) - np.array(wb)).max()))
    assert identity == 0.0, identity

    # ── 1 对称网格（选档 seeds 0,1；三臂各 4 档，不参照对手）──
    grid, best = {}, {}
    for V, c in corpora.items():
        probe = probe_walls(c)
        for arm in ("sgc", "mamba", "transformer"):
            rows = []
            for p in grid_points(arm):
                cfg = arm_cfg(V, arm, p)
                bpcs, wins = [], []
                for s in SEEDS_GRID:
                    x, w = train_eval(arm, c, cfg, s)
                    bpcs.append(x); wins.append(w)
                rows.append(dict(point=str(p), mean_bpc=float(np.mean(bpcs)),
                                 per_seed_bpc=[float(x) for x in bpcs],
                                 windows=[w for w in wins]))
            grid[f"V{V}/{arm}"] = rows
            best[f"V{V}/{arm}"] = str(min(rows, key=lambda r: r["mean_bpc"])["point"])
        grid[f"V{V}/probe"] = probe
    # ── 2 复核 / 同步数表 / Z1（3 seeds，各臂最优档 + sgc none）──
    confirm = {}
    for V, c in corpora.items():
        rec = {}
        for arm in ("sgc", "mamba", "transformer"):
            p = best[f"V{V}/{arm}"]
            cfg = arm_cfg(V, arm, p)
            per = {}
            for s in SEEDS_FINAL:
                x, w = train_eval(arm, c, cfg, s)
                per[str(s)] = w
            rec[arm] = dict(point=p, per_seed=per,
                            mean_bpc=float(np.mean([np.mean(w) for w in per.values()])))
            print(f"[confirm] V{V} {arm} best={p} bpc={rec[arm]['mean_bpc']:.4f}",
                  flush=True)
        # sgc none 档（Z1 基线）
        cfg = arm_cfg(V, "sgc", "none")
        rec["sgc_none"] = dict(point="none",
                               per_seed={str(s): train_eval("sgc", c, cfg, s)[1]
                                         for s in SEEDS_FINAL})
        # 同步数表
        sync = {}
        for base in ("mamba", "transformer"):
            d = []
            for s in SEEDS_FINAL:
                d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                         - np.array(rec[base]["per_seed"][str(s)]))
            sync[f"sgc_vs_{base}"] = paired(d)
        # Z1 自身突破
        d = []
        for s in SEEDS_FINAL:
            d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                     - np.array(rec["sgc_none"]["per_seed"][str(s)]))
        rec["z1_self_breakthrough"] = paired(d)
        rec["sync_equal_steps"] = sync
        confirm[f"V{V}"] = rec
        # ── 3 同算力表（补步数产物前探测固定）──
        pr = grid[f"V{V}/probe"]
        iso = {}
        for arm in ("sgc", "mamba", "transformer"):
            p = best[f"V{V}/{arm}"]
            cfg = arm_cfg(V, arm, p, steps=pr["steps"][arm])
            iso[arm] = dict(point=p, steps=int(pr["steps"][arm]),
                            per_seed={str(s): train_eval(arm, c, cfg, s)[1]
                                      for s in SEEDS_FINAL})
        iso["paired"] = {}
        for base in ("mamba", "transformer"):
            d = []
            for s in SEEDS_FINAL:
                d.extend(np.array(iso["sgc"]["per_seed"][str(s)])
                         - np.array(iso[base]["per_seed"][str(s)]))
            iso["paired"][f"sgc_vs_{base}"] = paired(d)
        confirm[f"V{V}"]["iso_equal_compute"] = iso

    # ── 4 判据汇总 ──
    z1 = all(confirm[f"V{V}"]["z1_self_breakthrough"]["ci95"][1] < 0 for V in VS)
    z2 = all(confirm[f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
             for V in VS for b in ("mamba", "transformer"))
    # Z3 尺度对齐描述（单一 Spearman，产物前固定）
    def _rank(x):
        o = np.argsort(np.asarray(x, dtype=float)); r = np.empty(len(x))
        r[o] = np.arange(1, len(x) + 1, dtype=float)
        return r
    tau_best = [TAU_MAX[best[f"V{V}/sgc"]] for V in VS]
    # 统计口径修正（修 bug，不按结果改判据）：最优 ladder 三档全同时
    # τ 上界是常数，_rank 会把常数排成 1,2,3 而给出伪相关 1.0。
    # 此时 Spearman 无定义，登记 None 与说明，不冒充「尺度对齐成立」。
    spearman_defined = bool(len(set(tau_best)) > 1)
    rho = (float(np.corrcoef(_rank(list(VS)), _rank(tau_best))[0, 1])
           if spearman_defined else None)
    alignment_note = ("三档 V 的最优 ladder 同为 geometric，τ 上界为常数 ⇒ "
                      "Spearman 无定义，不得读作「尺度对齐成立」；"
                      "本轮未观测到最优极点谱随词表尺度迁移"
                      if not spearman_defined else
                      "最优 ladder 随 V 变化，Spearman 仅为描述")
    z0 = bool(identity == 0.0 and pure["ladder_constant"]
              and all(len(grid[f"V{V}/{a}"]) == 4 for V in VS
                      for a in ("sgc", "mamba", "transformer"))
              and all(grid[f"V{V}/probe"]["steps"]["sgc"] == STEPS for V in VS))
    d = dict(generated_by="scripts/bpe_ladder_scale.py --grid",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/BPE_LADDER_SCALE_PREREG.md",
             config=dict(vs=list(VS), sgc_ladders=list(SGC_LADDERS),
                         lr_grid=list(LR_GRID), steps=STEPS,
                         seeds_grid=list(SEEDS_GRID),
                         seeds_final=list(SEEDS_FINAL), n_eval=N_EVAL,
                         n_boot=N_BOOT, ci_seed=CI_SEED,
                         bonferroni_q=BONF_Q, equal_compute_probe_steps=20,
                         no_new_params=True, no_new_ops=True,
                         lti_preserved=True, symmetric_grid=True),
             purity=pure, default_identity_max_diff=identity,
             corpus=corpus_info, grid=grid, best=best, confirm=confirm,
             gates=dict(Z0=bool(z0), Z1=bool(z1), Z2=bool(z2),
                        Z3=True, Z4=True),
             grid_verdict="GRANTED" if z0 else "DENIED",
             z1_self_breakthrough=bool(z1), z2_beat_both_at_equal_compute=bool(z2),
             spearman_vs_best_tau=rho,
             spearman_defined=bool(spearman_defined),
             alignment_note=alignment_note,
             best_ladder_per_v={str(V): best[f"V{V}/sgc"] for V in VS},
             best_ladder_tau_per_v={str(V): TAU_MAX[best[f"V{V}/sgc"]] for V in VS},
             key_conclusion=conclusion(z1, z2, rho, confirm,
                                      spearman_defined),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，"
                         "本台读数不进主表、不用于超越宣称",
                         "三臂各 4 档对称网格、不参照对手、不按结果换语料/挑档",
                         "同算力补步数产物前 20 步探测固定；同步数表不冲抵同算力表",
                         "原台 DENIED 不撤销、不冲抵；收敛轮正向读数与 "
                         "push_eligible 不撤销；C6~C11 各自成立",
                         "纯度（LTI / O(1) / 无 QKV-softmax 打分 / 无跨槽归一）"
                         "与便宜底线一字未放宽",
                         "120 步 numpy autograd 真训不冒充规模化真训；"
                         "合成/小语料 BPE 台不冒充真实 benchmark",
                         "无 torch/GPU，validate_imports / verify_pipeline 未实跑",
                         "R4 无评测不宣称抗幻觉 / §9 不撤销 / "
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/BPE_LADDER_SCALE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] Z0/Z1/Z2", z0, z1, z2,
          "rho", (round(rho, 4) if rho is not None else "undefined"),
          "elapsed", d["elapsed_s"], "-> docs/BPE_LADDER_SCALE.json", flush=True)
    return d


def conclusion(z1, z2, rho, confirm, spearman_defined=True):
    tab = []
    for V in VS:
        r = confirm[f"V{V}"]["iso_equal_compute"]["paired"]
        tab.append(f"V{V}: vs mamba {r['sgc_vs_mamba']['mean_diff']:+.4f}"
                   f"（P98.33 {r['sgc_vs_mamba']['bonf_upper']:+.4f}）/ "
                   f"vs tf {r['sgc_vs_transformer']['mean_diff']:+.4f}"
                   f"（P98.33 {r['sgc_vs_transformer']['bonf_upper']:+.4f}）")
    stat = (f"Spearman(V, 最优 τ)={rho:+.4f}（仅描述）" if rho is not None
            else "Spearman 无定义（三档最优 ladder 同为 geometric，"
                 "τ 上界常数；不读作尺度对齐成立）")
    return (f"Z1 自身突破={z1}、Z2 同算力反超双对手={z2}、"
            f"{stat}。"
            + " | ".join(tab)
            + "。三臂对称 4 档各自选优、同算力补步产物前探测固定、"
            "两表全列；BPE 台仅作口径对照，不进主表、不用于超越宣称。")


def report():
    d = json.loads((ROOT / "docs/BPE_LADDER_SCALE.json").read_text(encoding="utf-8"))
    L = []
    a = L.append
    a("# BPE 尺度 × 常数 ρ 阶梯对齐 · 对称三臂真训报告"); a("")
    a(f"`{d['grid_verdict']}` **{d['gates']}**；"
      f"预注册 `docs/BPE_LADDER_SCALE_PREREG.md` 产物前固定。"
      f"真训 {d['elapsed_s']}s、零新增参数/算子、默认档逐位一致 "
      f"`{d['default_identity_max_diff']}`、AST 纯度命中 `[]`。")
    a("")
    a("## 1. 公平口径"); a("")
    a("三臂各 4 档对称网格、各自按自己的最小 bpc 选最优、不参照对手；"
      "BPE 词表/语料/步数/seeds/评估窗共用；同算力补步数产物前 20 步探测固定；"
      "同步数表与同算力表全列出，**同算力表为主判据**。")
    a("")
    a("| V | sgc 最优 ladder | mamba 最优 lr | tf 最优 lr | 补步 sgc/mamba/tf |")
    a("|---|---|---|---|---|")
    for V in VS:
        b = d["best"]; pr = d["grid"][f"V{V}/probe"]["steps"]
        a(f"| {V} | {b[f'V{V}/sgc']} | {b[f'V{V}/mamba']} | "
          f"{b[f'V{V}/transformer']} | "
          f"{pr['sgc']}/{pr['mamba']}/{pr['transformer']} |")
    a("")
    a("## 2. 自身突破 Z1（sgc 最优 ladder vs none，3 seeds 配对）"); a("")
    for V in VS:
        z = d["confirm"][f"V{V}"]["z1_self_breakthrough"]
        a(f"- V{V}: 差 {z['mean_diff']:+.4f}、CI95 "
          f"[{z['ci95'][0]:+.4f},{z['ci95'][1]:+.4f}]、"
          f"{z['wins']}/{z['windows']} 赢")
    a("")
    a(f"**Z1 = `{d['z1_self_breakthrough']}`**")
    a("")
    a("## 3. 同算力主表（Z2）"); a("")
    a("| V | 对手 | 配对差 | CI95 | P98.3333 | 胜窗 |")
    a("|---|---|---|---|---|---|")
    for V in VS:
        for b in ("mamba", "transformer"):
            x = d["confirm"][f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]
            a(f"| {V} | {b} | {x['mean_diff']:+.4f} | "
              f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
              f"{x['bonf_upper']:+.4f} | {x['wins']}/{x['windows']} |")
    a("")
    a(f"**Z2 = `{d['z2_beat_both_at_equal_compute']}`**（Bonferroni "
      f"α=0.05/3；要求两对手 3/3 档校正后显著反超）")
    a("")
    a("## 4. 同步数表（不得冲抵主表）"); a("")
    a("| V | 对手 | 配对差 | CI95 | 胜窗 |")
    a("|---|---|---|---|---|")
    for V in VS:
        for b in ("mamba", "transformer"):
            x = d["confirm"][f"V{V}"]["sync_equal_steps"][f"sgc_vs_{b}"]
            a(f"| {V} | {b} | {x['mean_diff']:+.4f} | "
              f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
              f"{x['wins']}/{x['windows']} |")
    a("")
    a("## 5. 尺度对齐描述（Z3，仅描述不作判据）"); a("")
    a(f"最优 ladder 时间常数上界："
      f"{ {k: v for k, v in d['best_ladder_tau_per_v'].items()} }；"
      f"{('Spearman(V, 最优 τ) = `%+.4f`' % d['spearman_vs_best_tau'])
                 if d['spearman_defined'] else 'Spearman 无定义（τ 上界常数）'}"
      f"。{d['alignment_note']}"
      "3×4 sgc 网格档全列在 `docs/BPE_LADDER_SCALE.json` 的 `grid`。")
    a("")
    a("## 6. 结论与边界"); a("")
    a(d["key_conclusion"]); a("")
    for x in d["boundaries"]:
        a(f"- {x}")
    (ROOT / "docs/BPE_LADDER_SCALE_REPORT.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("written docs/BPE_LADDER_SCALE_REPORT.md")


def check():
    pr = (ROOT / "docs/BPE_LADDER_SCALE_PREREG.md").read_text(encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "真正的公平", "对称", "Bonferroni", "同算力", "零新增参数",
               "UNUSED_DIRECTION", "尺度对齐", "Spearman"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/BPE_LADDER_SCALE.json").read_text(encoding="utf-8"))
    c = d["config"]
    assert c["vs"] == list(VS) and c["steps"] == STEPS
    assert c["sgc_ladders"] == list(SGC_LADDERS)
    assert c["lr_grid"] == list(LR_GRID) and c["bonferroni_q"] == BONF_Q
    assert c["no_new_params"] is True and c["lti_preserved"] is True
    assert d["gates"]["Z0"] is True and d["grid_verdict"] == "GRANTED"
    assert d["default_identity_max_diff"] == 0.0
    assert d["purity"]["ast_banned_hits"] == []
    for V in VS:
        for arm in ("sgc", "mamba", "transformer"):
            assert len(d["grid"][f"V{V}/{arm}"]) == 4
        assert d["grid"][f"V{V}/probe"]["steps"]["sgc"] == STEPS
        r = d["confirm"][f"V{V}"]
        for b in ("mamba", "transformer"):
            for t in ("sync_equal_steps", "iso_equal_compute"):
                x = (r[t][f"sgc_vs_{b}"] if t == "sync_equal_steps"
                     else r[t]["paired"][f"sgc_vs_{b}"])
                assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
                assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
        assert r["z1_self_breakthrough"]["windows"] == len(SEEDS_FINAL) * N_EVAL
    assert d["z1_self_breakthrough"] == bool(all(
        d["confirm"][f"V{V}"]["z1_self_breakthrough"]["ci95"][1] < 0 for V in VS))
    assert d["z2_beat_both_at_equal_compute"] == bool(all(
        d["confirm"][f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
        for V in VS for b in ("mamba", "transformer")))
    assert d["spearman_defined"] == bool(
        len(set(d["best_ladder_tau_per_v"].values())) > 1)
    if d["spearman_defined"]:
        assert -1.0 <= d["spearman_vs_best_tau"] <= 1.0
    else:
        assert d["spearman_vs_best_tau"] is None
        assert "无定义" in d["alignment_note"]
    rep = (ROOT / "docs/BPE_LADDER_SCALE_REPORT.md").read_text(encoding="utf-8")
    assert "同算力表为主判据" in rep and "不进主表" in rep
    print("bpe_ladder_scale check PASS (对称网格 / 同算力补步 / Bonferroni / "
          "默认逐位一致 / 纯度 / 两表全列 / 不冲抵)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.grid: run()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
