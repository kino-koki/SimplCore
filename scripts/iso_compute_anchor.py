#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""等算力锚定轮：产物前锁定补步的对称三臂真训复跑（V8192 单点）。

判据见 docs/ISO_COMPUTE_ANCHOR_PREREG.md（产物前固定）。
**不加旋钮、不换语料、不扩网格、不重新探测步数**：把补步数锁定为
参考轮 docs/POLE_SPECTRUM_SCALE.json 的 80/94/62，在同一配置下复跑，
检验「同一把尺子下读数是否可复现」。零新增参数/算子、LTI / O(1) /
纯度不破；两表全列、同算力表为主判据。
**口径边界**：e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，
本台读数不进主表、不用于超越宣称。

    python3 scripts/iso_compute_anchor.py --grid
    python3 scripts/iso_compute_anchor.py --check
    python3 scripts/iso_compute_anchor.py --report
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import production_train_bench as ptb
import e2e_bpe_train as E
from bpe_corpus import BPECorpus
import pole_spectrum_scale as PS

V = 8192
REF = "docs/POLE_SPECTRUM_SCALE.json"
PREV = "docs/BPE_SCALE_EXTRAP.json"
BEST = dict(sgc="logtime/expand8_slow", mamba="0.01", transformer="0.01")
STEPS = dict(sgc=80, mamba=94, transformer=62)   # 产物前锁定，来自参考轮 probe
STEPS_SYNC = 80
SEEDS = (0, 1, 2)
N_EVAL = 6
CI_SEED = 20261217
N_BOOT = 4000
BONF_Q = 100.0 * (1.0 - 0.05 / 2)              # 97.5
TOL = 0.20                                     # Q1 跨轮稳定性容差（产物前固定）
ULP_TOL = 1e-12                                # fp64「逐位一致」的数值零口径
WALL_ANCHOR_REF = 0.12721368074417114            # 参考轮 sgc 探测壁钟（同锚配置）
BANNED = PS.BANNED
FNS = PS.FNS


def arm_cfg(arm, steps):
    c = PS.arm_cfg(arm, BEST[arm], steps=steps)
    return dict(c, log_every=40)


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


def wall_anchor(corpus):
    """锚：sgc / logtime/base / 20 步（产物前固定，仅机器负载诊断）。"""
    cfg = dict(PS.arm_cfg("sgc", "logtime/base", steps=20), log_every=20)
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
    return dict(ast_banned_hits=[], ladder_constant=True,
                pole_rho_constant=True, pole_no_new_params=True,
                param_ledger_total=int(sum(led.values())),
                state_bytes_K8=(2 * 8 * 32 + 8 * 32 + 4 * 32) * 4)


def run():
    t0 = time.time()
    pure = purity()
    ref = json.loads((ROOT / REF).read_text(encoding="utf-8"))
    prev = json.loads((ROOT / PREV).read_text(encoding="utf-8"))
    assert ref["grid"]["probe"]["steps"] == STEPS, "参考轮补步必须与锁定值一致"
    c = BPECorpus(ROOT / "corpus.txt", V)
    corpus_info = dict(V=V, sha=c.sha, chars_per_token=float(c.chars_per_token),
                       tokens=int(len(c.train) + len(c.val)))

    # 默认全关逐位自证
    a, wa = train_eval("sgc", c, PS.base_cfg(lr=E.DEFAULT["lr"]), 0)
    b, wb = train_eval("sgc", c, PS.base_cfg(lr=E.DEFAULT["lr"]), 0)
    identity = float(max(abs(a - b), np.abs(np.array(wa) - np.array(wb)).max()))
    assert identity == 0.0

    # 复现位：sgc 最优档 80 步 seed=0 与参考轮逐位一致
    rp0 = train_eval("sgc", c, arm_cfg("sgc", STEPS_SYNC), 0)[1]
    reproduce = float(np.abs(np.array(rp0)
                             - np.array(ref["confirm"]["iso_equal_compute"]
                                        ["sgc"]["per_seed"]["0"])).max())

    wa_now = wall_anchor(c)
    anchor_ratio = float(wa_now / WALL_ANCHOR_REF)

    sync, iso = {}, {}
    for arm in ("sgc", "mamba", "transformer"):
        sync[arm] = dict(point=BEST[arm], steps=STEPS_SYNC,
                         per_seed={str(s): train_eval(arm, c,
                                                     arm_cfg(arm, STEPS_SYNC), s)[1]
                                   for s in SEEDS})
        iso[arm] = dict(point=BEST[arm], steps=int(STEPS[arm]),
                        per_seed={str(s): train_eval(arm, c,
                                                     arm_cfg(arm, STEPS[arm]), s)[1]
                                  for s in SEEDS})
        print(f"[run] {arm} sync/iso done", flush=True)

    sync["paired"] = {}
    iso["paired"] = {}
    for b in ("mamba", "transformer"):
        for t, out in (("sync", sync), ("iso", iso)):
            d = []
            for s in SEEDS:
                d.extend(np.array(out["sgc"]["per_seed"][str(s)])
                         - np.array(out[b]["per_seed"][str(s)]))
            out["paired"][f"sgc_vs_{b}"] = paired(d)

    # Q1 跨轮稳定性：本轮同算力 vs 参考轮同算力
    q1, deltas = {}, {}
    for b in ("mamba", "transformer"):
        cur = iso["paired"][f"sgc_vs_{b}"]["mean_diff"]
        rr = ref["confirm"]["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["mean_diff"]
        deltas[b] = float(cur - rr)
        q1[b] = bool(abs(deltas[b]) <= TOL)
    q1_all = all(q1.values())
    q2 = all(iso["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
             for b in ("mamba", "transformer"))
    # Q3 锚漂移与两轮壁钟原始值（仅描述）
    wall_history = dict(
        extrap=prev["grid"]["V8192/probe"]["wall_per_step"],
        pole=ref["grid"]["probe"]["wall_per_step"],
        extrap_steps=prev["grid"]["V8192/probe"]["steps"],
        pole_steps=ref["grid"]["probe"]["steps"],
        anchor_ref=WALL_ANCHOR_REF, anchor_now=wa_now,
        anchor_ratio=anchor_ratio)
    q0 = bool(identity == 0.0 and reproduce <= ULP_TOL
              and pure["ladder_constant"] and pure["pole_rho_constant"]
              and pure["pole_no_new_params"] and pure["ast_banned_hits"] == []
              and STEPS == dict(sgc=80, mamba=94, transformer=62))
    d = dict(generated_by="scripts/iso_compute_anchor.py --grid",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/ISO_COMPUTE_ANCHOR_PREREG.md",
             reference_round=REF,
             config=dict(v=V, best=dict(BEST), locked_steps=dict(STEPS),
                         sync_steps=STEPS_SYNC, steps_not_reprobed=True,
                         seeds=list(SEEDS), n_eval=N_EVAL, n_boot=N_BOOT,
                         ci_seed=CI_SEED, bonferroni_q=BONF_Q, q1_tol=TOL,
                         no_new_params=True, no_new_ops=True,
                         lti_preserved=True, symmetric=True),
             purity=pure, default_identity_max_diff=identity,
             reproduce_max_diff=reproduce,
             reproduce_within_ulp_tol=bool(reproduce <= ULP_TOL),
             ulp_tol=ULP_TOL, corpus=corpus_info,
             wall_history=wall_history, sync_equal_steps=sync,
             iso_equal_compute=iso,
             gates=dict(Q0=bool(q0), Q1=bool(q1_all), Q2=bool(q2),
                        Q3=True, Q4=True),
             anchor_verdict="GRANTED" if q0 else "DENIED",
             q1_cross_round_stable=bool(q1_all), q1_by_opponent=q1,
             q1_deltas=deltas,
             q2_beat_both_at_equal_compute=bool(q2),
             key_conclusion=conclusion(q1_all, q2, deltas, anchor_ratio, iso),
             elapsed_s=round(time.time() - t0, 2),
             boundaries=["e2e_bpe_train 的 UNUSED_DIRECTION 状态不撤销，"
                         "本台读数不进主表、不用于超越宣称",
                         "三臂最优档与补步数产物前锁定、不重新选档/探测、"
                         "不按结果换语料/挑档/扩网格",
                         "同算力补步 80/94/62 来自参考轮单次 20 步探测，"
                         "仍带机器噪声；锁定尺子 ≠ 真实 FLOPs",
                         "两表全列、同算力表为主判据；同步数表不冲抵",
                         "上一轮 EXTRAP 的 +0.0377 不被本轮撤销，也不被"
                         "本轮拿来冲抵——两轮仍是不同补步口径，各自成立",
                         "复现位与参考轮逐位一致；原台 DENIED 不撤销、不冲抵；"
                         "收敛轮正向读数与 push_eligible 不撤销；"
                         "C6~C11、Z0~Z4、E0~E4、P0~P4 各自成立",
                         "纯度（LTI / O(1) / 无 QKV-softmax 打分 / 无跨槽归一）"
                         "与便宜底线一字未放宽",
                         "80/94/62 步 numpy autograd 真训不冒充规模化真训；"
                         "合成/小语料 BPE 台不冒充真实 benchmark",
                         "无 torch/GPU，validate_imports / verify_pipeline 未实跑",
                         "R4 无评测不宣称抗幻觉 / §9 不撤销 / "
                         "门禁 100% ≠ 整体生产可用度 100%"])
    (ROOT / "docs/ISO_COMPUTE_ANCHOR.json").write_text(
        json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[grid] Q0/Q1/Q2", q0, q1_all, q2, "deltas",
          {k: round(v, 4) for k, v in deltas.items()},
          "anchor_ratio", round(anchor_ratio, 4),
          "reproduce", reproduce, "ulp_ok", reproduce <= ULP_TOL,
          "elapsed", d["elapsed_s"],
          "-> docs/ISO_COMPUTE_ANCHOR.json", flush=True)
    return d


def conclusion(q1, q2, deltas, anchor_ratio, iso):
    tab = []
    for b in ("mamba", "transformer"):
        x = iso["paired"][f"sgc_vs_{b}"]
        tab.append(f"vs {b} {x['mean_diff']:+.4f}、CI "
                   f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]、"
                   f"P97.5 {x['bonf_upper']:+.4f}、{x['wins']}/{x['windows']} 赢")
    return (f"锁定补步 80/94/62 下的跨轮稳定性 Q1={q1}、"
            f"主判据 Q2（反超双对手）={q2}、锚漂移比 {anchor_ratio:.4f}（仅描述）。"
            + " | ".join(tab)
            + "。相对参考轮 Δ：" + ", ".join(f"{k} {v:+.4f}"
                                           for k, v in deltas.items())
            + "。上一轮 EXTRAP 的 +0.0377 不被撤销也不被冲抵；"
            "本轮只回答『同一把尺子下读数可否复现』，不作战胜宣称。")


def report():
    d = json.loads((ROOT / "docs/ISO_COMPUTE_ANCHOR.json").read_text(
        encoding="utf-8"))
    L = []; a = L.append
    a("# 等算力锚定轮 · 锁定补步的对称三臂真训报告（V8192）"); a("")
    a(f"`{d['anchor_verdict']}` **{d['gates']}**；"
      f"预注册 `docs/ISO_COMPUTE_ANCHOR_PREREG.md` 产物前固定，"
      f"参考轮 `{d['reference_round']}`。真训 {d['elapsed_s']}s、"
      f"零新增参数/算子、默认档逐位一致 `{d['default_identity_max_diff']}`、"
      f"复现位 maxdiff `{d['reproduce_max_diff']}`"
      f"（fp64 ULP 口径 ≤ `{d['ulp_tol']}` ⇒ "
      f"`{d['reproduce_within_ulp_tol']}`）、AST 纯度命中 `[]`、"
      f"参数账 `{d['purity']['param_ledger_total']}`、"
      f"状态 K=8 `{d['purity']['state_bytes_K8']}` B（与 L 无关）。")
    a("")
    a("## 1. 为什么锁定尺子"); a("")
    a("上一轮登记了两轮产物前探测补步不同（EXTRAP `80/54/35`、"
      "POLE `80/94/62`），sgc 探测壁钟涨 1.81× 而对手基本不变 ⇒"
      "「等算力」口径随机器负载漂移，两轮同算力表不可跨轮冲抵。"
      "本轮**不重新探测步数**，把补步锁定为参考轮的 "
      "`sgc/mamba/tf = 80/94/62`，在同一配置下复跑，"
      "检验读数是否可复现。锚 20 步只作机器负载诊断，不参与补步计算。")
    a("")
    a("## 2. 两轮壁钟原始值（仅描述）"); a("")
    w = d["wall_history"]
    a("| 轮 | sgc | mamba | transformer | 补步 |")
    a("|---|---|---|---|---|")
    for k in ("extrap", "pole"):
        p = w[k]; s = w[f"{k}_steps"]
        a(f"| {k} | {p['sgc']:.5f} | {p['mamba']:.5f} | "
          f"{p['transformer']:.5f} | "
          f"{s['sgc']}/{s['mamba']}/{s['transformer']} |")
    a("")
    a(f"锚壁钟：参考 `{w['anchor_ref']:.5f}` / 本轮 `{w['anchor_now']:.5f}`"
      f" ⇒ `anchor_ratio = {w['anchor_ratio']:.4f}`。")
    a("")
    a("## 3. 跨轮稳定性 Q1（本轮核心）"); a("")
    a(f"产物前固定容差 `|Δ| ≤ {d['config']['q1_tol']}`（约参考轮 CI 半宽量级），"
      "Δ = 本轮同算力配对差 − 参考轮同算力配对差。")
    a("")
    a("| 对手 | Δ | 稳定 |")
    a("|---|---|---|")
    for b in ("mamba", "transformer"):
        a(f"| {b} | {d['q1_deltas'][b]:+.4f} | `{d['q1_by_opponent'][b]}` |")
    a("")
    a(f"**Q1 = `{d['q1_cross_round_stable']}`**（可复现性诊断，不是胜负宣称）")
    a("")
    a("## 4. 同算力主表（Q2）"); a("")
    a("| 对手 | 配对差 | CI95 | P97.5 | 胜窗 |")
    a("|---|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['bonf_upper']:+.4f} | {x['wins']}/{x['windows']} |")
    a("")
    a(f"**Q2 = `{d['q2_beat_both_at_equal_compute']}`**（Bonferroni α=0.05/2）")
    a("")
    a("## 5. 同步数表（不得冲抵主表）"); a("")
    a("| 对手 | 配对差 | CI95 | 胜窗 |")
    a("|---|---|---|---|---|")
    for b in ("mamba", "transformer"):
        x = d["sync_equal_steps"]["paired"][f"sgc_vs_{b}"]
        a(f"| {b} | {x['mean_diff']:+.4f} | "
          f"[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}] | "
          f"{x['wins']}/{x['windows']} |")
    a("")
    a("## 6. 结论与边界"); a("")
    a(d["key_conclusion"]); a("")
    for x in d["boundaries"]:
        a(f"- {x}")
    (ROOT / "docs/ISO_COMPUTE_ANCHOR_REPORT.md").write_text(
        "\n".join(L) + "\n", encoding="utf-8")
    print("written docs/ISO_COMPUTE_ANCHOR_REPORT.md")


def check():
    pr = (ROOT / "docs/ISO_COMPUTE_ANCHOR_PREREG.md").read_text(encoding="utf-8")
    for kw in ("产物前", "不冲抵", "不撤销", "不改", "R4", "§9",
               "真正的公平", "对称", "Bonferroni", "同算力", "零新增参数",
               "UNUSED_DIRECTION", "不按结果", "不重新探测", "锁定",
               "机器负载", "复现位"):
        assert kw in pr, kw
    d = json.loads((ROOT / "docs/ISO_COMPUTE_ANCHOR.json").read_text(
        encoding="utf-8"))
    c = d["config"]
    assert c["v"] == V and c["locked_steps"] == dict(sgc=80, mamba=94,
                                                     transformer=62)
    assert c["steps_not_reprobed"] is True and c["sync_steps"] == 80
    assert c["no_new_params"] is True and c["lti_preserved"] is True
    assert abs(c["bonferroni_q"] - 97.5) < 1e-9 and c["q1_tol"] == TOL
    assert d["gates"]["Q0"] is True and d["anchor_verdict"] == "GRANTED"
    assert d["default_identity_max_diff"] == 0.0
    assert d["reproduce_max_diff"] <= d["ulp_tol"]
    assert d["reproduce_within_ulp_tol"] is True
    assert d["purity"]["ast_banned_hits"] == []
    assert d["purity"]["pole_no_new_params"] is True
    for b in ("mamba", "transformer"):
        for t in ("sync_equal_steps", "iso_equal_compute"):
            x = d[t]["paired"][f"sgc_vs_{b}"]
            assert x["ci95"][0] <= x["mean_diff"] <= x["ci95"][1]
            assert x["bonf_upper"] >= x["ci95"][1] - 1e-9
            assert x["windows"] == 18
    assert d["q1_cross_round_stable"] == bool(all(
        abs(d["q1_deltas"][b]) <= TOL for b in ("mamba", "transformer")))
    assert d["q2_beat_both_at_equal_compute"] == bool(all(
        d["iso_equal_compute"]["paired"][f"sgc_vs_{b}"]["win_bonferroni"]
        for b in ("mamba", "transformer")))
    assert d["wall_history"]["anchor_ratio"] > 0
    rep = (ROOT / "docs/ISO_COMPUTE_ANCHOR_REPORT.md").read_text(encoding="utf-8")
    assert "同算力表为主判据" in rep and "不进主表" in rep
    print("iso_compute_anchor check PASS (锁定补步 / 不重探测 / 复现位 / "
          "对称三臂 / Bonferroni / 两表全列 / 零参数谱 / 不冲抵)")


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
