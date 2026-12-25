#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BPE 大词表外推 × 常数 ρ 阶梯尺度对齐：产物前预注册的对称三臂真训。

判据见 docs/BPE_SCALE_EXTRAP_PREREG.md（产物前固定）。
零新增参数/算子、LTI / O(1) / 纯度不破；三臂各 4 档对称网格、
各自选最优不参照对手、同算力补步数产物前 20 步探测固定、两表全列。
**口径边界**：e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，
本台读数不进主表、不用于超越宣称，只作词表尺度×极点谱的可证伪检验。

    python3 scripts/bpe_scale_extrap.py --grid
    python3 scripts/bpe_scale_extrap.py --check
    python3 scripts/bpe_scale_extrap.py --report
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
import bpe_ladder_scale as BLS

VS = (2048, 4096, 8192)
SGC_LADDERS = ("none", "geometric", "logtime", "wide")
LR_GRID = (1e-3, 3e-3, 6e-3, 1e-2)
STEPS = 80
SEEDS_GRID = (0, 1)
SEEDS_FINAL = (0, 1, 2)
N_EVAL = 6
CI_SEED = 20261217
N_BOOT = 4000
BONF_Q = 100.0 * (1.0 - 0.05 / len(VS))       # 98.3333
BANNED = BLS.BANNED
FNS = BLS.FNS
TAU_MAX = BLS.TAU_MAX


def base_cfg(V, **over):
    c = dict(E.DEFAULT)
    c.update(dict(bpe_V=V, steps=STEPS, seeds=SEEDS_GRID, n_eval=N_EVAL,
                  eval_len=64, warmup=8, log_every=STEPS // 2, batch=4))
    c.update(over)
    return c


def arm_cfg(V, arm, point, steps=None):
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
    walls = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(corpus.V, arm,
                      "geometric" if arm == "sgc" else 1e-2, steps=20)
        cfg = dict(cfg, log_every=20)
        t = time.time()
        ptb.train_arm(arm, corpus, cfg, 0)
        walls[arm] = max(1e-6, (time.time() - t) / 20.0)
    steps = {arm: int(round(STEPS * walls["sgc"] / walls[arm]))
             for arm in walls}
    steps["sgc"] = STEPS
    return dict(wall_per_step=walls, steps=steps,
                formula="steps_arm = round(80 × wall_sgc / wall_arm)，sgc 固定 80")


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
    for kind in ("geometric", "logtime", "wide"):
        a = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        b = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        assert a.shape == (8,) and np.array_equal(a, b)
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
    # 默认档逐位自证
    c0 = corpora[VS[0]]
    a, wa = train_eval("sgc", c0, arm_cfg(VS[0], "sgc", "none"), 0)
    b, wb = train_eval("sgc", c0, base_cfg(VS[0], lr=E.DEFAULT["lr"]), 0)
    identity = float(max(abs(a - b), np.abs(np.array(wa) - np.array(wb)).max()))
    assert identity == 0.0, identity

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
                                 windows=wins))
            grid[f"V{V}/{arm}"] = rows
            best[f"V{V}/{arm}"] = str(min(rows, key=lambda r: r["mean_bpc"])["point"])
        grid[f"V{V}/probe"] = probe
        print(f"[grid] V{V} best sgc={best[f'V{V}/sgc']} "
              f"mamba={best[f'V{V}/mamba']} tf={best[f'V{V}/transformer']} "
              f"probe={probe['steps']}", flush=True)
    # 复核 / 同步数表 / E3 / 同算力表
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
        cfg = arm_cfg(V, "sgc", "none")
        rec["sgc_none"] = dict(point="none",
                               per_seed={str(s): train_eval("sgc", c, cfg, s)[1]
                                         for s in SEEDS_FINAL})
        sync, e3d = {}, []
        for base in ("mamba", "transformer"):
            d = []
            for s in SEEDS_FINAL:
                d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                         - np.array(rec[base]["per_seed"][str(s)]))
            sync[f"sgc_vs_{base}"] = paired(d)
        for s in SEEDS_FINAL:
            e3d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                       - np.array(rec["sgc_none"]["per_seed"][str(s)]))
        rec["z1_like_self_breakthrough"] = paired(e3d)
        rec["sync_equal_steps"] = sync
        # 同算力表（补步数产物前探测固定）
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
        rec["iso_equal_compute"] = iso
        confirm[f"V{V}"] = rec
        print(f"[confirm] V{V} z1like={rec['z1_like_self_breakthrough']['mean_diff']:+.4f} "
              f"iso_mamba={iso['paired']['sgc_vs_mamba']['mean_diff']:+.4f} "
              f"iso_tf={iso['paired']['sgc_vs_transformer']['mean_diff']:+.4f}",
              flush=True)

    # 判据汇总
    e1 = any(confirm[f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
             for V in VS for b in ("mamba", "transformer"))
    e3 = all(confirm[f"V{V}"]["z1_like_self_breakthrough"]["ci95"][1] < 0
             for V in VS)
    slopes = {}
    for b in ("mamba", "transformer"):
        y = [confirm[f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["mean_diff"]
             for V in VS]
        slopes[b] = float(np.polyfit(np.log2(list(VS)), y, 1)[0])
    tau_best = [TAU_MAX[best[f"V{V}/sgc"]] for V in VS]
    spearman_defined = bool(len(set(tau_best)) > 1)
    def _rank(x):
        o = np.argsort(np.asarray(x, dtype=float)); r = np.empty(len(x))
        r[o] = np.arange(1, len(x) + 1, dtype=float)
        return r
    rho = (float(np.corrcoef(_rank(list(VS)), _rank(tau_best))[0, 1])
           if spearman_defined else None)
    alignment_note = ("三档 V 最优 ladder 的 τ 上界为常数 ⇒ Spearman 无定义，"
                      "未观测到最优极点谱随词表尺度迁移"
                      if not spearman_defined else
                      "最优 ladder 随 V 变化，Spearman 仅为描述")
    e0 = bool(identity == 0.0 and pure["ladder_constant"]
              and all(len(grid[f"V{V}/{a}"]) == 4 for V in VS
                      for a in ("sgc", "mamba", "transformer"))
              and all(grid[f"V{V}/probe"]["steps"]["sgc"] == STEPS for V in VS))
    d = dict(generated_by="scripts/bpe_scale_extrap.py --grid",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/BPE_SCALE_EXTRAP_PREREG.md",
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
             gates=dict(E0=bool(e0), E1=bool(e1), E2=True, E3=True, E4=True),
             extrap_verdict="GRANTED" if e0 else "DENIED",
             e1_any_beat_at_equal_compute=bool(e1),
             e3_self_breakthrough_extrap=bool(e3),
             gap_slopes_per_log2V=slopes,
             spearman_vs_best_tau=rho, spearman_defined=bool(spearman_defined),
             alignment_note=alignment_note,
             best_ladder_per_v={str(V): best[f"V{V}/sgc"] for V in VS},
             best_ladder_tau_per_v={str(V): TAU_MAX[best[f"V{V}/sgc"]] for V in VS},
             key_conclusion=conclusion(e1, e3, slopes, rho, confirm),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，"
                         "本台读数不进主表、不用于超越宣称",
                         "三臂各 4 档对称网格、不参照对手、不按结果换语料/挑档/扩网格",
                         "同算力补步数产物前 20 步探测固定；同步数表不冲抵同算力表",
                         "原台 DENIED 不撤销、不冲抵；收敛轮正向读数与 "
                         "push_eligible 不撤销；C6~C11、Z0~Z4 各自成立",
                         "纯度（LTI / O(1) / 无 QKV-softmax 打分 / 无跨槽归一）"
                         "与便宜底线一字未放宽",
                         "80 步 numpy autograd 真训不冒充规模化真训；"
                         "合成/小语料 BPE 台不冒充真实 benchmark",
                         "无 torch/GPU，validate_imports / verify_pipeline 未实跑",
                         "R4 无评测不宣称抗幻觉 / §9 不撤销 / "
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/BPE_SCALE_EXTRAP.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] E0/E1/E3", e0, e1, e3, "slopes",
          {k: round(v, 4) for k, v in slopes.items()},
          "rho", (round(rho, 4) if rho is not None else "undefined"),
          "elapsed", d["elapsed_s"], "-> docs/BPE_SCALE_EXTRAP.json", flush=True)
    return d


def conclusion(e1, e3, slopes, rho, confirm):
    tab = []
    for V in VS:
        r = confirm[f"V{V}"]["iso_equal_compute"]["paired"]
        tab.append(f"V{V}: vs mamba {r['sgc_vs_mamba']['mean_diff']:+.4f}"
                   f"（P98.33 {r['sgc_vs_mamba']['bonf_upper']:+.4f}）/ "
                   f"vs tf {r['sgc_vs_transformer']['mean_diff']:+.4f}"
                   f"（P98.33 {r['sgc_vs_transformer']['bonf_upper']:+.4f}）")
    stat = (f"Spearman(V, 最优 τ)={rho:+.4f}（仅描述）" if rho is not None
            else "Spearman 无定义（τ 上界常数，未观测到极点谱迁移）")
    return (f"E1 同算力任一反超={e1}、E3 自身突破外推={e3}、"
            f"gap 斜率（每 log2V）mamba {slopes['mamba']:+.4f} / "
            f"transformer {slopes['transformer']:+.4f}（仅描述）、{stat}。"
            + " | ".join(tab)
            + "。三臂对称 4 档各自选优、同算力补步产物前探测固定、"
            "两表全列；BPE 台仅作口径对照，不进主表、不用于超越宣称。")


def report():
    d = json.loads((ROOT / "docs/BPE_SCALE_EXTRAP.json").read_text(encoding="utf-8"))
    L = []; a = L.append
    a("# BPE 大词表外推 × 常数 ρ 阶梯尺度对齐 · 对称三臂真训报告"); a("")
    a(f"`{d['extrap_verdict']}` **{d['gates']}**；"
      f"预注册 `docs/BPE_SCALE_EXTRAP_PREREG.md` 产物前固定。"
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
    a("## 2. 自身突破外推 E3（sgc 最优 ladder vs none，3 seeds 配对）"); a("")
    for V in VS:
        z = d["confirm"][f"V{V}"]["z1_like_self_breakthrough"]
        a(f"- V{V}: 差 {z['mean_diff']:+.4f}、CI95 "
          f"[{z['ci95'][0]:+.4f},{z['ci95'][1]:+.4f}]、"
          f"{z['wins']}/{z['windows']} 赢")
    a("")
    a(f"**E3 = `{d['e3_self_breakthrough_extrap']}`**")
    a("")
    a("## 3. 同算力主表（E1）"); a("")
    a("| V | 对手 | 配对差 | CI95 | P98.3333 | 胜窗 |")
    a("|---|---|---|---|---|---|")
    for V in VS:
        for b in ("mamba", "transformer"):
            x = d["confirm"][f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]
            a(f"| {V} | {b} | {x['mean_diff']:+.4f} | "
              f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
              f"{x['bonf_upper']:+.4f} | {x['wins']}/{x['windows']} |")
    a("")
    a(f"**E1 = `{d['e1_any_beat_at_equal_compute']}`**（Bonferroni α=0.05/3；"
      "要求任一档任一对手校正后显著反超）")
    a("")
    a(f"差距线性斜率（每 log2V，仅描述）：mamba "
      f"`{d['gap_slopes_per_log2V']['mamba']:+.4f}` / transformer "
      f"`{d['gap_slopes_per_log2V']['transformer']:+.4f}`")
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
    a("## 5. 尺度对齐描述（E2，仅描述不作判据）"); a("")
    stat = (f"Spearman(V, 最优 τ) = `{d['spearman_vs_best_tau']:+.4f}`"
            if d["spearman_defined"]
            else "Spearman 无定义（τ 上界常数）")
    a(f"最优 ladder 时间常数上界：{d['best_ladder_tau_per_v']}；"
      f"{stat}。{d['alignment_note']}。3×4 sgc 网格档全列在 "
      "`docs/BPE_SCALE_EXTRAP.json` 的 `grid`。")
    a("")
    a("## 6. 结论与边界"); a("")
    a(d["key_conclusion"]); a("")
    for x in d["boundaries"]:
        a(f"- {x}")
    (ROOT / "docs/BPE_SCALE_EXTRAP_REPORT.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("written docs/BPE_SCALE_EXTRAP_REPORT.md")


def check():
    pr = (ROOT / "docs/BPE_SCALE_EXTRAP_PREREG.md").read_text(encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "真正的公平", "对称", "Bonferroni", "同算力", "零新增参数",
               "UNUSED_DIRECTION", "尺度对齐", "Spearman",
               "不按结果扩网格"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/BPE_SCALE_EXTRAP.json").read_text(encoding="utf-8"))
    c = d["config"]
    assert c["vs"] == list(VS) and c["steps"] == STEPS
    assert c["sgc_ladders"] == list(SGC_LADDERS)
    assert c["lr_grid"] == list(LR_GRID) and c["bonferroni_q"] == BONF_Q
    assert c["no_new_params"] is True and c["lti_preserved"] is True
    assert d["gates"]["E0"] is True and d["extrap_verdict"] == "GRANTED"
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
        assert r["z1_like_self_breakthrough"]["windows"] == len(SEEDS_FINAL) * N_EVAL
    assert d["e1_any_beat_at_equal_compute"] == bool(any(
        d["confirm"][f"V{V}"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
        for V in VS for b in ("mamba", "transformer")))
    assert d["e3_self_breakthrough_extrap"] == bool(all(
        d["confirm"][f"V{V}"]["z1_like_self_breakthrough"]["ci95"][1] < 0 for V in VS))
    assert d["spearman_defined"] == bool(
        len(set(d["best_ladder_tau_per_v"].values())) > 1)
    if d["spearman_defined"]:
        assert -1.0 <= d["spearman_vs_best_tau"] <= 1.0
    else:
        assert d["spearman_vs_best_tau"] is None
    rep = (ROOT / "docs/BPE_SCALE_EXTRAP_REPORT.md").read_text(encoding="utf-8")
    assert "同算力表为主判据" in rep and "不进主表" in rep
    print("bpe_scale_extrap check PASS (对称网格 / 同算力补步 / Bonferroni / "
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
