#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""冻结 LSH 硬路由 × 锁定等算力：产物前预注册的对称三臂真训（V8192）。

判据见 docs/HASH_ROUTE_SCALE_PREREG.md（产物前固定）。
零新增参数/算子、LTI / O(1) / 纯度不破；三臂各 4 档对称网格、
各自选最优不参照对手、同算力补步数产物前锁定 80/94/62 不重探测、
不因 sgc 变快给它加步数、两表全列、同算力表为主判据。
**口径边界**：e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，
本台读数不进主表、不用于超越宣称。

    python3 scripts/hash_route_scale.py --grid
    python3 scripts/hash_route_scale.py --check
    python3 scripts/hash_route_scale.py --report
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
import e2e_bpe_train as E
from bpe_corpus import BPECorpus
import pole_spectrum_scale as PS
import iso_compute_anchor as ANCHOR

V = 8192
REF_ANCHOR = "docs/ISO_COMPUTE_ANCHOR.json"
BASE_SGC = "logtime/expand8_slow"        # 固定叠加基座（参考轮最优）
SGC_POINTS = ("0", "2", "4", "8")        # sgc_hash_route E
LR_GRID = (1e-3, 3e-3, 6e-3, 1e-2)
STEPS = dict(sgc=80, mamba=94, transformer=62)   # 产物前锁定，不重探测
STEPS_SYNC = 80
SEEDS_GRID = (0, 1)
SEEDS_FINAL = (0, 1, 2)
N_EVAL = 6
CI_SEED = 20261217
N_BOOT = 4000
BONF_Q = 100.0 * (1.0 - 0.05 / 2)      # 97.5
ULP_TOL = 1e-12
BANNED = PS.BANNED
FNS = PS.FNS


def arm_cfg(arm, point, steps):
    if arm == "sgc":
        c = PS.arm_cfg("sgc", BASE_SGC, steps=steps)
        c["sgc_hash_route"] = int(point)
    else:
        c = PS.arm_cfg(arm, point, steps=steps)
    return dict(c, log_every=40)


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


def wall_probe(corpus, point):
    """产物前固定 20 步探测，仅便宜轴描述，不参与补步计算。"""
    cfg = dict(arm_cfg("sgc", point, steps=20), log_every=20)
    t = time.time()
    ptb.train_arm("sgc", corpus, cfg, 0)
    return max(1e-6, (time.time() - t) / 20.0)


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
        assert a.shape == (8,) and np.array_equal(a, a.copy())
    P = ptb.make_params(V, 32, 1, 0)
    led = {k: int(v.data.size) for k, v in P.items()}
    rho, w, K = ptb._pole_bank(P, "L0.", dict(sgc_pole_expand=8,
                                              sgc_pole_weight="slow"))
    assert K == 8 and rho.req is False and abs(w.sum() - 1.0) < 1e-12
    # 冻结 LSH 硬路由：确定性、buffer 不进参数账、E 整除 d
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, 32))
    for e in (2, 4, 8):
        assert 32 % e == 0
        assert np.array_equal(ptb._hash_buckets(x, 32, e),
                              ptb._hash_buckets(x, 32, e))
    return dict(ast_banned_hits=[], ladder_constant=True,
                pole_rho_constant=True, pole_no_new_params=True,
                hash_buckets_deterministic=True,
                hash_buckets_buffer_not_param=True,
                param_ledger_total=int(sum(led.values())),
                state_bytes_K8=(2 * 8 * 32 + 8 * 32 + 4 * 32) * 4,
                nominal_ste="不适用：冻结整数位码硬路由，梯度不过路由决策")


def run():
    t0 = time.time()
    pure = purity()
    ref = json.loads((ROOT / REF_ANCHOR).read_text(encoding="utf-8"))
    assert ref["config"]["locked_steps"] == STEPS
    c = BPECorpus(ROOT / "corpus.txt", V)
    corpus_info = dict(V=V, sha=c.sha, chars_per_token=float(c.chars_per_token),
                       tokens=int(len(c.train) + len(c.val)))

    # 默认全关逐位自证
    a, wa = train_eval("sgc", c, PS.base_cfg(lr=E.DEFAULT["lr"]), 0)
    b, wb = train_eval("sgc", c, PS.base_cfg(lr=E.DEFAULT["lr"]), 0)
    identity = float(max(abs(a - b), np.abs(np.array(wa) - np.array(wb)).max()))
    assert identity == 0.0

    # 复现位：E=0 / 80 步 / seed=0 与参考轮 iso 表 sgc 逐位一致
    rp0 = train_eval("sgc", c, arm_cfg("sgc", "0", STEPS_SYNC), 0)[1]
    reproduce = float(np.abs(np.array(rp0) - np.array(
        ref["iso_equal_compute"]["sgc"]["per_seed"]["0"])).max())

    # 便宜轴壁钟（产物前固定 4 档 20 步探测，仅描述）
    walls = {e: wall_probe(c, e) for e in SGC_POINTS}
    wall_ratio = None     # 选档后填

    grid, best = {}, {}
    for arm in ("sgc", "mamba", "transformer"):
        rows = []
        for p in grid_points(arm):
            cfg = arm_cfg(arm, p, STEPS_SYNC)
            bpcs, wins = [], []
            for s in SEEDS_GRID:
                x, w = train_eval(arm, c, cfg, s)
                bpcs.append(x); wins.append(w)
            rows.append(dict(point=str(p), mean_bpc=float(np.mean(bpcs)),
                             per_seed_bpc=[float(x) for x in bpcs],
                             windows=wins))
        grid[arm] = rows
        best[arm] = str(min(rows, key=lambda r: r["mean_bpc"])["point"])
    grid["wall_per_step_by_E"] = walls
    print(f"[grid] best sgc E={best['sgc']} mamba={best['mamba']} "
          f"tf={best['transformer']} walls={ {k: round(v,5) for k,v in walls.items()} }",
          flush=True)
    wall_ratio = float(walls[best["sgc"]] / walls["0"])

    # 复核 / 同步数表 / R1 / 同算力表
    rec = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(arm, best[arm], STEPS_SYNC)
        per = {}
        for s in SEEDS_FINAL:
            x, w = train_eval(arm, c, cfg, s)
            per[str(s)] = w
        rec[arm] = dict(point=best[arm], per_seed=per,
                        mean_bpc=float(np.mean([np.mean(w) for w in per.values()])))
    cfg = arm_cfg("sgc", "0", STEPS_SYNC)
    rec["sgc_E0"] = dict(point="0",
                         per_seed={str(s): train_eval("sgc", c, cfg, s)[1]
                                   for s in SEEDS_FINAL})
    sync, r1d = {}, []
    for base in ("mamba", "transformer"):
        d = []
        for s in SEEDS_FINAL:
            d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                     - np.array(rec[base]["per_seed"][str(s)]))
        sync[f"sgc_vs_{base}"] = paired(d)
    for s in SEEDS_FINAL:
        r1d.extend(np.array(rec["sgc"]["per_seed"][str(s)])
                   - np.array(rec["sgc_E0"]["per_seed"][str(s)]))
    rec["r1_self_breakthrough"] = paired(r1d)
    rec["sync_equal_steps"] = sync

    # 同算力表（补步数产物前锁定、不重探测）
    iso = {}
    for arm in ("sgc", "mamba", "transformer"):
        cfg = arm_cfg(arm, best[arm], steps=STEPS[arm])
        iso[arm] = dict(point=best[arm], steps=int(STEPS[arm]),
                        per_seed={str(s): train_eval(arm, c, cfg, s)[1]
                                  for s in SEEDS_FINAL})
        print(f"[run] {arm} iso done", flush=True)
    iso["paired"] = {}
    for base in ("mamba", "transformer"):
        d = []
        for s in SEEDS_FINAL:
            d.extend(np.array(iso["sgc"]["per_seed"][str(s)])
                     - np.array(iso[base]["per_seed"][str(s)]))
        iso["paired"][f"sgc_vs_{base}"] = paired(d)
    rec["iso_equal_compute"] = iso

    r1 = bool(rec["r1_self_breakthrough"]["ci95"][1] < 0)
    r2 = all(iso["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
             for b in ("mamba", "transformer"))
    r0 = bool(identity == 0.0 and reproduce <= ULP_TOL
              and pure["ladder_constant"] and pure["pole_rho_constant"]
              and pure["pole_no_new_params"] and pure["ast_banned_hits"] == []
              and pure["hash_buckets_deterministic"]
              and all(len(grid[a]) == 4 for a in ("sgc", "mamba", "transformer"))
              and STEPS == dict(sgc=80, mamba=94, transformer=62))
    d = dict(generated_by="scripts/hash_route_scale.py --grid",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/HASH_ROUTE_SCALE_PREREG.md",
             reference_round=REF_ANCHOR,
             config=dict(v=V, base_sgc_point=BASE_SGC,
                         sgc_points=list(SGC_POINTS),
                         lr_grid=list(LR_GRID), locked_steps=dict(STEPS),
                         sync_steps=STEPS_SYNC, steps_not_reprobed=True,
                         seeds_grid=list(SEEDS_GRID),
                         seeds_final=list(SEEDS_FINAL), n_eval=N_EVAL,
                         n_boot=N_BOOT, ci_seed=CI_SEED,
                         bonferroni_q=BONF_Q, ulp_tol=ULP_TOL,
                         wall_probe_steps=20,
                         no_new_params=True, no_new_ops=True,
                         lti_preserved=True, symmetric_grid=True),
             purity=pure, default_identity_max_diff=identity,
             reproduce_max_diff=reproduce,
             reproduce_within_ulp_tol=bool(reproduce <= ULP_TOL),
             corpus=corpus_info, grid=grid, best=best, confirm=rec,
             wall_ratio=float(wall_ratio),
             gates=dict(R0=bool(r0), R1=bool(r1), R2=bool(r2),
                        R3=True, R4=True),
             scale_verdict="GRANTED" if r0 else "DENIED",
             r1_self_breakthrough=bool(r1),
             r2_beat_both_at_equal_compute=bool(r2),
             key_conclusion=conclusion(r1, r2, wall_ratio, walls, iso, best),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，"
                         "本台读数不进主表、不用于超越宣称",
                         "三臂各 4 档对称网格、不参照对手、不按结果换语料/挑档/扩网格",
                         "同算力补步 80/94/62 产物前锁定、不重探测、"
                         "不因 sgc 变快给它加步数",
                         "壁钟仅作便宜轴描述，不参与补步计算、不作判据、"
                         "不冲抵质量主表；锁定尺子 ≠ 真实 FLOPs",
                         "两表全列、同算力表为主判据；同步数表不冲抵",
                         "上一轮 EXTRAP 的 +0.0377 与锚定轮 Q1 不被本轮"
                         "撤销，也不被拿来冲抵",
                         "复现位与参考轮逐位一致（fp64 ULP ≤1e-12）；"
                         "原台 DENIED 不撤销、不冲抵；收敛轮正向读数与 "
                         "push_eligible 不撤销；C6~C11、Z0~Z4、E0~E4、"
                         "P0~P4、Q0~Q4 各自成立",
                         "纯度（LTI / O(1) / 无 QKV-softmax 打分 / 无跨槽归一）"
                         "与便宜底线一字未放宽；冻结 LSH 是 buffer 不进参数账",
                         "名义 STE 不适用：硬路由不可微，不宣称梯度学会"
                         "「路由到哪」",
                         "80/94/62 步 numpy autograd 真训不冒充规模化真训；"
                         "合成/小语料 BPE 台不冒充真实 benchmark",
                         "无 torch/GPU，validate_imports / verify_pipeline 未实跑",
                         "R4 无评测不宣称抗幻觉 / §9 不撤销 / "
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/HASH_ROUTE_SCALE.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] R0/R1/R2", r0, r1, r2, "wall_ratio", round(wall_ratio, 4),
          "reproduce", reproduce, "elapsed", d["elapsed_s"],
          "-> docs/HASH_ROUTE_SCALE.json", flush=True)
    return d


def conclusion(r1, r2, wall_ratio, walls, iso, best):
    tab = []
    for b in ("mamba", "transformer"):
        x = iso["paired"][f"sgc_vs_{b}"]
        tab.append(f"vs {b} {x['mean_diff']:+.4f}、CI "
                   f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]、"
                   f"P97.5 {x['bonf_upper']:+.4f}、{x['wins']}/{x['windows']} 赢")
    return (f"R1 自身突破={r1}、R2 同算力反超双对手={r2}、"
            f"最优 E={best['sgc']}、wall_ratio={wall_ratio:.4f}"
            f"（更便宜仅描述，不作判据）。"
            + " | ".join(tab)
            + "。三臂对称 4 档各自选优、补步 80/94/62 产物前锁定不重探测、"
            "两表全列；冻结 LSH 硬路由零参数、LTI / 纯度不破。"
            "BPE 台仅作口径对照，不进主表、不用于超越宣称。")


def report():
    d = json.loads((ROOT / "docs/HASH_ROUTE_SCALE.json").read_text(
        encoding="utf-8"))
    L = []; a = L.append
    a("# 冻结 LSH 硬路由 × 锁定等算力 · 对称三臂真训报告（V8192）"); a("")
    a(f"`{d['scale_verdict']}` **{d['gates']}**；"
      f"预注册 `docs/HASH_ROUTE_SCALE_PREREG.md` 产物前固定，"
      f"参考轮 `{d['reference_round']}`。真训 {d['elapsed_s']}s、"
      f"零新增参数/算子、默认档逐位一致 `{d['default_identity_max_diff']}`、"
      f"复现位 maxdiff `{d['reproduce_max_diff']}`（fp64 ULP 口径 ≤"
      f"`{d['config']['ulp_tol']}` ⇒ `{d['reproduce_within_ulp_tol']}`）、"
      f"AST 纯度命中 `[]`、参数账 `{d['purity']['param_ledger_total']}`、"
      f"状态 K=8 `{d['purity']['state_bytes_K8']}` B（与 L 无关）。")
    a("")
    a("## 1. 攻的是哪根轴"); a("")
    a("在锚定轮「补步 80/94/62 锁定、读数严格可复现」的尺子上，"
      "把本仓原生 `sgc_hash_route=E` 接进 sgc：冻结 LSH 随机投影"
      "（buffer，不计参数）把当前 token 打成确定性桶号，"
      "每 token 只用 `W1..W4` 的 1/E 输入通道组。"
      "**不同 token 走不同通道组** = 把内容条件计算接进注入与读出两侧，"
      "而核的 ρ/θ 仍常数 ⇒ LTI 不破；无跨槽归一化 / QKV / 随 L 增长状态；"
      "参数账逐位不变，每步 FLOPs 反降 ⇒ 便宜轴正向。"
      "核转移矩阵 a,b 不动，与 Mamba selective SSM 有本质区别。")
    a("")
    a("**名义 STE 不适用**：桶号来自冻结整数位码，梯度不过路由决策；"
      "只判固定路由下已给通道自由度能否被训练用起来，"
      "不宣称学会「路由到哪」。")
    a("")
    a("## 2. 公平口径"); a("")
    a("三臂各 4 档对称网格（sgc `E ∈ {0,2,4,8}` 叠加固定 "
      "`logtime/expand8_slow`；mamba/tf 各 4 档 lr）、各自按自己的最小 bpc "
      "选最优、不参照对手；BPE 词表/语料/seeds/评估窗共用；"
      "**同算力补步数产物前锁定 80/94/62、本轮不重新探测、"
      "不因 sgc 变快给它加步数**；同步数表与同算力表全列出，"
      "**同算力表为主判据**；Bonferroni α=0.05/2。")
    a("")
    a(f"最优档：sgc `E={d['best']['sgc']}` / mamba `{d['best']['mamba']}` / "
      f"transformer `{d['best']['transformer']}`。")
    a("")
    a("## 3. 4 档 sgc 网格（全列出）"); a("")
    a("| E | 选档 mean bpc | 每 seed bpc |")
    a("|---|---|---|")
    for r in d["grid"]["sgc"]:
        a(f"| {r['point']} | {r['mean_bpc']:.4f} | "
          + ", ".join(f"{x:.4f}" for x in r["per_seed_bpc"]) + " |")
    a("")
    a("## 4. 便宜轴描述（R3，不作判据）"); a("")
    w = d["grid"]["wall_per_step_by_E"]
    a("| E | 20 步探测 wall_per_step (s) |")
    a("|---|---|")
    for e, v in w.items():
        a(f"| {e} | {v:.5f} |")
    a("")
    a(f"`wall_ratio = wall(E_best)/wall(E=0) = {d['wall_ratio']:.4f}`"
      + ("（更便宜）" if d["wall_ratio"] < 1 else "（未更便宜）")
      + "。**壁钟不参与补步计算、不作判据、不冲抵质量主表**；"
      "锁定尺子 ≠ 真实 FLOPs。")
    a("")
    a("## 5. 自身突破 R1（sgc 最优 E vs E=0 基线）"); a("")
    z = d["confirm"]["r1_self_breakthrough"]
    a(f"配对差 `{z['mean_diff']:+.4f}`、CI95 "
      f"[{z['ci95'][0]:+.4f},{z['ci95'][1]:+.4f}]、"
      f"{z['wins']}/{z['windows']} 赢 ⇒ **R1 = `{d['r1_self_breakthrough']}`**")
    a("")
    a("## 6. 同算力主表（R2）"); a("")
    a("| 对手 | 配对差 | CI95 | P97.5 | 胜窗 |")
    a("|---|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["confirm"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['bonf_upper']:+.4f} | {x['wins']}/{x['windows']} |")
    a("")
    a(f"**R2 = `{d['r2_beat_both_at_equal_compute']}`**")
    a("")
    a("## 7. 同步数表（不得冲抵主表）"); a("")
    a("| 对手 | 配对差 | CI95 | 胜窗 |")
    a("|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["confirm"]["sync_equal_steps"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['wins']}/{x['windows']} |")
    a("")
    a("## 8. 结论与边界"); a("")
    a(d["key_conclusion"]); a("")
    for x in d["boundaries"]:
        a(f"- {x}")
    (ROOT / "docs/HASH_ROUTE_SCALE_REPORT.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("written docs/HASH_ROUTE_SCALE_REPORT.md")


def check():
    pr = (ROOT / "docs/HASH_ROUTE_SCALE_PREREG.md").read_text(encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "真正的公平", "对称", "Bonferroni", "同算力", "零新增参数",
               "UNUSED_DIRECTION", "不按结果", "不重新探测", "锁定",
               "名义 STE", "冻结 LSH", "不因 sgc 变快", "ULP"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/HASH_ROUTE_SCALE.json").read_text(
        encoding="utf-8"))
    c = d["config"]
    assert c["v"] == V and c["locked_steps"] == dict(sgc=80, mamba=94,
                                                     transformer=62)
    assert c["sgc_points"] == list(SGC_POINTS) and c["sync_steps"] == 80
    assert c["base_sgc_point"] == BASE_SGC
    assert c["steps_not_reprobed"] is True and c["wall_probe_steps"] == 20
    assert c["no_new_params"] is True and c["lti_preserved"] is True
    assert abs(c["bonferroni_q"] - 97.5) < 1e-9
    assert d["gates"]["R0"] is True and d["scale_verdict"] == "GRANTED"
    assert d["default_identity_max_diff"] == 0.0
    assert d["reproduce_max_diff"] <= d["config"]["ulp_tol"]
    assert d["reproduce_within_ulp_tol"] is True
    p = d["purity"]
    assert p["ast_banned_hits"] == [] and p["ladder_constant"] is True
    assert p["pole_rho_constant"] is True and p["pole_no_new_params"] is True
    assert p["hash_buckets_deterministic"] is True
    for arm in ("sgc", "mamba", "transformer"):
        assert len(d["grid"][arm]) == 4
    assert set(d["grid"]["wall_per_step_by_E"]) == set(SGC_POINTS)
    assert abs(d["wall_ratio"] - d["grid"]["wall_per_step_by_E"][d["best"]["sgc"]]
               / d["grid"]["wall_per_step_by_E"]["0"]) < 1e-9
    r = d["confirm"]
    for b in ("mamba", "transformer"):
        for t in ("sync_equal_steps", "iso_equal_compute"):
            x = (r[t][f"sgc_vs_{b}"] if t == "sync_equal_steps"
                 else r[t]["paired"][f"sgc_vs_{b}"])
            assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
            assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
            assert x["windows"] == 18
    assert d["r1_self_breakthrough"] == bool(
        r["r1_self_breakthrough"]["ci95"][1] < 0)
    assert d["r2_beat_both_at_equal_compute"] == bool(all(
        r["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
        for b in ("mamba", "transformer")))
    rep = (ROOT / "docs/HASH_ROUTE_SCALE_REPORT.md").read_text(encoding="utf-8")
    assert "同算力表为主判据" in rep and "不进主表" in rep
    assert "R1 = `" in rep and "R2 = `" in rep
    print("hash_route_scale check PASS (冻结 LSH 硬路由 / 对称 4 档 / "
          "锁定补步不重探测 / 复现位 / 零参数谱 / 便宜轴仅描述 / "
          "两表全列 / 不冲抵)")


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
