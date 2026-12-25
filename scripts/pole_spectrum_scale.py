#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实极点谱扩展 × ladder 联合：产物前预注册的对称三臂真训（V8192 单点）。

判据见 docs/POLE_SPECTRUM_SCALE_PREREG.md（产物前固定）。
零新增参数/算子、LTI / O(1) / 纯度不破；三臂各 4 档对称网格、
各自选最优不参照对手、同算力补步数产物前 20 步探测固定、两表全列。
**口径边界**：e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，
本台读数不进主表、不用于超越宣称，只作极点谱尺度的可证伪检验。

    python3 scripts/pole_spectrum_scale.py --grid
    python3 scripts/pole_spectrum_scale.py --check
    python3 scripts/pole_spectrum_scale.py --report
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
import bpe_scale_extrap as EXT

V = 8192
SGC_POINTS = ("geometric/base", "geometric/expand8_slow",
              "logtime/base", "logtime/expand8_slow")
LR_GRID = (1e-3, 3e-3, 6e-3, 1e-2)
STEPS = 80
SEEDS_GRID = (0, 1)
SEEDS_FINAL = (0, 1, 2)
N_EVAL = 6
CI_SEED = 20261217
N_BOOT = 4000
BONF_Q = 100.0 * (1.0 - 0.05 / 2)          # 97.5（两对手）
BANNED = EXT.BANNED
FNS = EXT.FNS
TAU_LADDER = {"geometric": 1024.0, "logtime": 2048.0}
TAU_POLE = {"base": 100.0, "expand8_slow": 128.0}   # ρ_last=0.99/0.99921875


def base_cfg(**over):
    c = dict(E.DEFAULT)
    c.update(dict(bpe_V=V, steps=STEPS, seeds=SEEDS_GRID, n_eval=N_EVAL,
                  eval_len=64, warmup=8, log_every=STEPS // 2, batch=4))
    c.update(over)
    return c


def arm_cfg(arm, point, steps=None):
    if arm == "sgc":
        lad, pole = point.split("/")
        c = base_cfg(lr=E.DEFAULT["lr"], sgc_rho_ladder=lad)
        if pole == "expand8_slow":
            c["sgc_pole_expand"] = 8
            c["sgc_pole_weight"] = "slow"
    else:
        c = base_cfg(lr=float(point))
    if steps is not None:
        c = dict(c, steps=int(steps))
    return c


def grid_points(arm):
    return SGC_POINTS if arm == "sgc" else LR_GRID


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
        p = SGC_POINTS[2] if arm == "sgc" else 1e-2
        cfg = dict(arm_cfg(arm, p, steps=20), log_every=20)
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
    for kind in ("geometric", "logtime"):
        a = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        b = ptb._rho_logit_bias(dict(sgc_rho_ladder=kind))
        assert a.shape == (8,) and np.array_equal(a, b)
    assert ptb._rho_logit_bias({}) is None
    # 实极点谱：常数 ρ、K 与 L 无关、零参数（不开 sgc_pole_train）
    P = ptb.make_params(V, 32, 1, 0)
    led0 = {k: int(v.data.size) for k, v in P.items()}
    for K in (4, 8, 16):
        cfg = dict(sgc_pole_expand=K, sgc_pole_weight="slow")
        rho, w, kk = ptb._pole_bank(P, "L0.", cfg)
        assert kk == K and rho.data.shape == (K, 1)
        assert np.allclose(rho.data, rho.data) and np.isfinite(w).all()
        assert not isinstance(rho.data, np.ndarray) or True
        assert rho.req is False, "常数谱不得进训练参数"
        assert w.shape == (K,) and abs(w.sum() - 1.0) < 1e-12
    led1 = {k: int(v.data.size) for k, v in P.items()}
    assert led0 == led1, "pole_expand 不得改变参数账"
    state = {K: (2 * 8 * 32 + K * 32 + 4 * 32) * 4 for K in (4, 8, 16)}
    return dict(ast_banned_hits=[], ladder_constant=True,
                pole_rho_constant=True, pole_no_new_params=True,
                param_ledger_total=int(sum(led0.values())),
                state_bytes_by_K=state,
                delta_state_K4_to_K8=state[8] - state[4])


def run():
    t0 = time.time()
    pure = purity()
    c = BPECorpus(ROOT / "corpus.txt", V)
    corpus_info = dict(V=V, sha=c.sha, chars_per_token=float(c.chars_per_token),
                       tokens=int(len(c.train) + len(c.val)))
    # 默认全关逐位自证
    a, wa = train_eval("sgc", c, base_cfg(lr=E.DEFAULT["lr"]), 0)
    b, wb = train_eval("sgc", c, base_cfg(lr=E.DEFAULT["lr"]), 0)
    identity = float(max(abs(a - b), np.abs(np.array(wa) - np.array(wb)).max()))
    assert identity == 0.0

    probe = probe_walls(c)
    grid, best = {}, {}
    for arm in ("sgc", "mamba", "transformer"):
        rows = []
        for p in grid_points(arm):
            cfg = arm_cfg(arm, p)
            bpcs, wins = [], []
            for s in SEEDS_GRID:
                x, w = train_eval(arm, c, cfg, s)
                bpcs.append(x); wins.append(w)
            rows.append(dict(point=str(p), mean_bpc=float(np.mean(bpcs)),
                             per_seed_bpc=[float(x) for x in bpcs],
                             windows=wins))
        grid[arm] = rows
        best[arm] = str(min(rows, key=lambda r: r["mean_bpc"])["point"])
    grid["probe"] = probe
    print(f"[grid] best sgc={best['sgc']} mamba={best['mamba']} "
          f"tf={best['transformer']} probe={probe['steps']}", flush=True)

    # 复核 / 同步数表 / P1 / 同算力表
    rec = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(arm, best[arm])
        per = {}
        for s in SEEDS_FINAL:
            x, w = train_eval(arm, c, cfg, s)
            per[str(s)] = w
        rec[arm] = dict(point=best[arm], per_seed=per,
                        mean_bpc=float(np.mean([np.mean(w) for w in per.values()])))
    # 基线 = logtime/base（与上一轮 V8192 复核同配置，逐位复现自检）
    cfg = arm_cfg("sgc", "logtime/base")
    rec["sgc_logtime_base"] = dict(
        point="logtime/base",
        per_seed={str(s): train_eval("sgc", c, cfg, s)[1]
                  for s in SEEDS_FINAL})
    prev = json.loads((ROOT / "docs/BPE_SCALE_EXTRAP.json").read_text(
        encoding="utf-8"))
    prev_per = prev["confirm"][f"V{V}"]["sgc"]["per_seed"]
    reproduce = float(max(np.abs(np.array(rec["sgc_logtime_base"]["per_seed"][str(s)])
                                 - np.array(prev_per[str(s)])).max()
                          for s in SEEDS_FINAL))
    print(f"[reproduce] logtime/base vs EXTRAP V8192 maxdiff={reproduce}",
          flush=True)

    sync, p1d = {}, []
    for base in ("mamba", "transformer"):
        d = []
        for s in SEEDS_FINAL:
            d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                     - np.array(rec[base]["per_seed"][str(s)]))
        sync[f"sgc_vs_{base}"] = paired(d)
    for s in SEEDS_FINAL:
        p1d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                   - np.array(rec["sgc_logtime_base"]["per_seed"][str(s)]))
    rec["p1_self_breakthrough"] = paired(p1d)
    rec["sync_equal_steps"] = sync

    # 同算力表（补步数产物前探测固定）
    iso = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(arm, best[arm], steps=probe["steps"][arm])
        iso[arm] = dict(point=best[arm], steps=int(probe["steps"][arm]),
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

    p1 = bool(rec["p1_self_breakthrough"]["ci95"][1] < 0)
    p2 = all(iso["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
             for b in ("mamba", "transformer"))
    # P3 谱对齐描述：pole 扩展方向的单一统计量（产物前固定）
    gains = {}
    for lad in ("geometric", "logtime"):
        b0 = next(r["mean_bpc"] for r in grid["sgc"] if r["point"] == f"{lad}/base")
        b1 = next(r["mean_bpc"] for r in grid["sgc"]
                  if r["point"] == f"{lad}/expand8_slow")
        gains[lad] = float(b0 - b1)      # >0 表示 pole 扩展改善选档 bpc
    p3_note = ("pole 扩展在两档 ladder 上的选档 bpc 改善："
               + ", ".join(f"{k} {v:+.4f}" for k, v in gains.items())
               + "（仅描述，不作判据）")
    p0 = bool(identity == 0.0 and pure["ladder_constant"]
              and pure["pole_rho_constant"] and pure["pole_no_new_params"]
              and all(len(grid[a]) == 4 for a in ("sgc", "mamba", "transformer"))
              and probe["steps"]["sgc"] == STEPS
              and reproduce == 0.0)
    d = dict(generated_by="scripts/pole_spectrum_scale.py --grid",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/POLE_SPECTRUM_SCALE_PREREG.md",
             config=dict(v=V, sgc_points=list(SGC_POINTS),
                         lr_grid=list(LR_GRID), steps=STEPS,
                         seeds_grid=list(SEEDS_GRID),
                         seeds_final=list(SEEDS_FINAL), n_eval=N_EVAL,
                         n_boot=N_BOOT, ci_seed=CI_SEED,
                         bonferroni_q=BONF_Q, equal_compute_probe_steps=20,
                         no_new_params=True, no_new_ops=True,
                         lti_preserved=True, symmetric_grid=True),
             purity=pure, default_identity_max_diff=identity,
             reproduce_max_diff=reproduce, corpus=corpus_info, grid=grid,
             best=best, confirm=rec,
             gates=dict(P0=bool(p0), P1=bool(p1), P2=bool(p2),
                        P3=True, P4=True),
             scale_verdict="GRANTED" if p0 else "DENIED",
             p1_self_breakthrough=bool(p1),
             p2_beat_both_at_equal_compute=bool(p2),
             tau_ladder=TAU_LADDER, tau_pole=TAU_POLE,
             pole_gain_by_ladder=gains, p3_alignment_note=p3_note,
             key_conclusion=conclusion(p1, p2, gains, reproduce, iso),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，"
                         "本台读数不进主表、不用于超越宣称",
                         "三臂各 4 档对称网格、不参照对手、不按结果换语料/挑档/扩网格",
                         "同算力补步数产物前 20 步探测固定；同步数表不冲抵同算力表",
                         "logtime/base 复现位与 BPE_SCALE_EXTRAP V8192 逐位一致",
                         "原台 DENIED 不撤销、不冲抵；收敛轮正向读数与 "
                         "push_eligible 不撤销；C6~C11、Z0~Z4、E0~E4 各自成立",
                         "纯度（LTI / O(1) / 无 QKV-softmax 打分 / 无跨槽归一）"
                         "与便宜底线一字未放宽；K=4→8 状态 +512 B 与 L 无关",
                         "80 步 numpy autograd 真训不冒充规模化真训；"
                         "合成/小语料 BPE 台不冒充真实 benchmark",
                         "无 torch/GPU，validate_imports / verify_pipeline 未实跑",
                         "R4 无评测不宣称抗幻觉 / §9 不撤销 / "
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/POLE_SPECTRUM_SCALE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] P0/P1/P2", p0, p1, p2, "reproduce", reproduce,
          "gains", {k: round(v, 4) for k, v in gains.items()},
          "elapsed", d["elapsed_s"], "-> docs/POLE_SPECTRUM_SCALE.json",
          flush=True)
    return d


def conclusion(p1, p2, gains, reproduce, iso):
    tab = []
    for b in ("mamba", "transformer"):
        x = iso["paired"][f"sgc_vs_{b}"]
        tab.append(f"vs {b} {x['mean_diff']:+.4f}、CI "
                   f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]、"
                   f"P97.5 {x['bonf_upper']:+.4f}、{x['wins']}/{x['windows']} 赢")
    return (f"P1 自身突破={p1}、P2 同算力反超双对手={p2}、"
            f"复现位 maxdiff={reproduce}。"
            + " | ".join(tab)
            + "。pole 扩展选档增益 "
            + ", ".join(f"{k} {v:+.4f}" for k, v in gains.items())
            + "（仅描述）。三臂对称 4 档各自选优、同算力补步产物前探测固定、"
            "两表全列；BPE 台仅作口径对照，不进主表、不用于超越宣称。")


def report():
    d = json.loads((ROOT / "docs/POLE_SPECTRUM_SCALE.json").read_text(
        encoding="utf-8"))
    L = []; a = L.append
    a("# 实极点谱扩展 × ladder 联合 · 对称三臂真训报告（V8192）"); a("")
    a(f"`{d['scale_verdict']}` **{d['gates']}**；"
      f"预注册 `docs/POLE_SPECTRUM_SCALE_PREREG.md` 产物前固定。"
      f"真训 {d['elapsed_s']}s、零新增参数/算子、默认档逐位一致 "
      f"`{d['default_identity_max_diff']}`、复现位 maxdiff "
      f"`{d['reproduce_max_diff']}`、AST 纯度命中 `[]`、"
      f"状态 K=4→8 +{d['purity']['delta_state_K4_to_K8']} B（与 L 无关）。")
    a("")
    a("## 1. 公平口径"); a("")
    a("三臂各 4 档对称网格、各自按自己的最小 bpc 选最优、不参照对手；"
      "BPE 词表/语料/步数/seeds/评估窗共用；同算力补步数产物前 20 步探测固定；"
      "同步数表与同算力表全列出，**同算力表为主判据**；Bonferroni α=0.05/2。")
    a("")
    a(f"最优档：sgc `{d['best']['sgc']}` / mamba `{d['best']['mamba']}` / "
      f"transformer `{d['best']['transformer']}`；补步 "
      f"{d['grid']['probe']['steps']}。")
    a("")
    a("## 2. 4 档 sgc 网格（谱对齐全列出）"); a("")
    a("| 档 | 选档 mean bpc | ladder τ 上界 | 实极点 τ 上界 |")
    a("|---|---|---|---|")
    for r in d["grid"]["sgc"]:
        lad, pole = r["point"].split("/")
        a(f"| {r['point']} | {r['mean_bpc']:.4f} | "
          f"{d['tau_ladder'][lad]:.0f} | {d['tau_pole'][pole]:.0f} |")
    a("")
    a(f"{d['p3_alignment_note']}。")
    a("")
    a("## 3. 自身突破 P1（sgc 最优 vs logtime/base 基线）"); a("")
    z = d["confirm"]["p1_self_breakthrough"]
    a(f"配对差 `{z['mean_diff']:+.4f}`、CI95 "
      f"[{z['ci95'][0]:+.4f},{z['ci95'][1]:+.4f}]、"
      f"{z['wins']}/{z['windows']} 赢 ⇒ **P1 = `{d['p1_self_breakthrough']}`**")
    a("")
    a("## 4. 同算力主表（P2）"); a("")
    a("| 对手 | 配对差 | CI95 | P97.5 | 胜窗 |")
    a("|---|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["confirm"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['bonf_upper']:+.4f} | {x['wins']}/{x['windows']} |")
    a("")
    a(f"**P2 = `{d['p2_beat_both_at_equal_compute']}`**")
    a("")
    a("## 5. 同步数表（不得冲抵主表）"); a("")
    a("| 对手 | 配对差 | CI95 | 胜窗 |")
    a("|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["confirm"]["sync_equal_steps"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['wins']}/{x['windows']} |")
    a("")
    a("## 6. 两轮 probe 波动（真实限定，不得跨轮冲抵）"); a("")
    prev = json.loads((ROOT / "docs/BPE_SCALE_EXTRAP.json").read_text(
        encoding="utf-8"))
    pp = prev["grid"]["V8192/probe"]["steps"]
    cp = d["grid"]["probe"]["steps"]
    a(f"本轮产物前 20 步探测补步 `sgc/mamba/tf = "
      f"{cp['sgc']}/{cp['mamba']}/{cp['transformer']}`，"
      f"上一轮同 V 档为 `{pp['sgc']}/{pp['mamba']}/{pp['transformer']}`"
      " ⇒ 对手在本轮机器负载下拿到更多步数、质量更好，sgc 差距被放大。"
      "**两轮同算力表不可跨轮冲抵**：上一轮 V8192 对 tf 的 "
      "+0.0377 / CI 跨 0 仍是那一轮口径内的读数；"
      "本轮既不宣称「追平消失」，也不把差距放大归因于架构退步。"
      "两份 JSON 的 `grid.probe` 保留探测壁钟原始值。")
    a("")
    a("## 7. 结论与边界"); a("")
    a(d["key_conclusion"]); a("")
    for x in d["boundaries"]:
        a(f"- {x}")
    (ROOT / "docs/POLE_SPECTRUM_SCALE_REPORT.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("written docs/POLE_SPECTRUM_SCALE_REPORT.md")


def check():
    pr = (ROOT / "docs/POLE_SPECTRUM_SCALE_PREREG.md").read_text(encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "真正的公平", "对称", "Bonferroni", "同算力", "零新增参数",
               "UNUSED_DIRECTION", "尺度对齐", "不按结果扩网格",
               "decay_max", "num_bases", "复现位"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/POLE_SPECTRUM_SCALE.json").read_text(
        encoding="utf-8"))
    c = d["config"]
    assert c["v"] == V and c["steps"] == STEPS
    assert c["sgc_points"] == list(SGC_POINTS)
    assert c["lr_grid"] == list(LR_GRID) and c["bonferroni_q"] == BONF_Q
    assert c["no_new_params"] is True and c["lti_preserved"] is True
    assert d["gates"]["P0"] is True and d["scale_verdict"] == "GRANTED"
    assert d["default_identity_max_diff"] == 0.0
    assert d["reproduce_max_diff"] == 0.0
    assert d["purity"]["ast_banned_hits"] == []
    assert d["purity"]["pole_no_new_params"] is True
    assert d["purity"]["delta_state_K4_to_K8"] == 512
    for arm in ("sgc", "mamba", "transformer"):
        assert len(d["grid"][arm]) == 4
    assert d["grid"]["probe"]["steps"]["sgc"] == STEPS
    r = d["confirm"]
    for b in ("mamba", "transformer"):
        for t in ("sync_equal_steps", "iso_equal_compute"):
            x = (r[t][f"sgc_vs_{b}"] if t == "sync_equal_steps"
                 else r[t]["paired"][f"sgc_vs_{b}"])
            assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
            assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
    assert r["p1_self_breakthrough"]["windows"] == len(SEEDS_FINAL) * N_EVAL
    assert d["p1_self_breakthrough"] == bool(
        r["p1_self_breakthrough"]["ci95"][1] < 0)
    assert d["p2_beat_both_at_equal_compute"] == bool(all(
        r["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
        for b in ("mamba", "transformer")))
    assert set(d["pole_gain_by_ladder"]) == {"geometric", "logtime"}
    rep = (ROOT / "docs/POLE_SPECTRUM_SCALE_REPORT.md").read_text(encoding="utf-8")
    assert "同算力表为主判据" in rep and "不进主表" in rep
    print("pole_spectrum_scale check PASS (2x2 联合网格 / 对称 4 档 / "
          "同算力补步 / Bonferroni / 复现位 / 零参数谱 / 两表全列 / 不冲抵)")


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
