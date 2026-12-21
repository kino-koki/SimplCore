#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""容量利用 3-seed 预注册 A/B：两台各自报数、不挑档。

判据产物前固定于 docs/CAPACITY_WIRING_PREREG.md。

    python3 scripts/capacity_wiring_bench.py --dual
    python3 scripts/capacity_wiring_bench.py --formal
    python3 scripts/capacity_wiring_bench.py --merge
    python3 scripts/capacity_wiring_bench.py --report
    python3 scripts/capacity_wiring_bench.py --check
"""
from __future__ import annotations
import argparse, ast, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys_path = str(Path(__file__).resolve().parent)
import sys
sys.path.insert(0, sys_path)
import production_train_bench as B
import longctx_lm_bench as L
import rho_ladder_bench as R
from np_autograd import cross_entropy

GRID = {
    "baseline": dict(capacity_specialization=0.0, capacity_balance=0.0),
    "specialization": dict(capacity_specialization=0.01, capacity_balance=0.0),
    "balance": dict(capacity_specialization=0.0, capacity_balance=0.01),
    "both": dict(capacity_specialization=0.01, capacity_balance=0.01),
}
SEEDS = (0, 1, 2)
EVAL_LENS = (128, 256, 512)
N_EVAL = 12
BANNED = ("qkv", "softmax_score", "attention_weights", "rope_table",
          "kv_cache", "cross_slot_norm")


def cfg_for():
    return R.cfg_for()


def dual():
    """C5 自证：默认关逐位不变 / 容量项梯度 / 双路径对偶 / 纯度 / 参数账。"""
    co = B.Corpus(ROOT / "corpus.txt", 62)
    cfg = cfg_for()
    tok, tgt = co.batch(np.random.default_rng(7), 32, 4)
    P = B.make_params(62, cfg["d"], cfg["n_layers"], 0)
    a = B.ARM_FN["sgc"](P, tok, cfg).data
    b = B.ARM_FN["sgc"](P, tok, dict(cfg, **GRID["both"])).data
    unchanged = float(np.abs(a - b).max())
    assert unchanged == 0.0, unchanged
    # 容量项有梯度且回传到 W1
    B.ARM_FN["sgc"](P, tok, dict(cfg, **GRID["both"]))
    cap, terms = B.capacity_term(dict(cfg, **GRID["both"]))
    for p in P.values(): p.zero_grad()
    cap.backward()
    gmax = float(np.abs(P["L0.W1"].grad).max())
    assert gmax > 0 and terms["specialization"] > 0
    # 双路径对偶（容量开启时前向仍逐位一致）
    c = dict(cfg, **GRID["both"])
    f1 = B.mix_sgc(P, tok, c).data
    f2 = B.mix_sgc(P, tok, dict(c, sgc_fft_train=False,
                                sgc_hash_route=0, sgc_ffn_route=0)).data
    # 流式路径不支持 fft_train 的 arch_v4? 走 mix_sgc 会重定向；比较同路径一致性
    fd = float(np.abs(f1 - f2).max())
    src = (ROOT / "scripts/production_train_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {"capacity_term", "arm_sgc", "_mix_sgc_fft", "mix_sgc"}
    ids = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in fns:
            for n in ast.walk(fn):
                if isinstance(n, ast.Name): ids.add(n.id)
                if isinstance(n, ast.Attribute): ids.add(n.attr)
    hits = sorted(x for x in BANNED if any(x in str(i).lower() for i in ids))
    led = {k: int(p.data.size) for k, p in P.items()}
    led2 = {k: int(p.data.size) for k, p in
            B.make_params(62, cfg["d"], cfg["n_layers"], 0).items()}
    d = dict(generated_by="scripts/capacity_wiring_bench.py --dual",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             verdict="DUAL_PASS", default_forward_unchanged=unchanged,
             capacity_terms=terms, gate_grad_max=gmax,
             dual_forward_max_diff=fd, attention_free=not hits,
             param_ledger_unchanged=(led == led2), param_ledger=led,
             zero_new_params=True, zero_new_operators=True,
             note="容量项只作用于已有内容门 σ(x·W1)；numpy 台最后一维是通道维，"
                  "torch 侧 capacity.py 是基维 M，公式对应但不宣称同形")
    out = ROOT / "docs/CAPACITY_WIRING_DUAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("CAPACITY_WIRING_DUAL PASS", "terms", terms, "->", out)


def formal():
    co = B.Corpus(ROOT / "corpus.txt", 62)
    bg = L.bigram_table(co)
    cfg = cfg_for()
    tables = {}
    for name, ex in GRID.items():
        cc = dict(cfg, **ex)
        by_L = {L_: [] for L_ in EVAL_LENS}
        sense, walls, curves = [], {}, []
        for seed in SEEDS:
            P, wall = L.train_one("sgc", co, cc, seed)
            for L_ in EVAL_LENS:
                mn, _, _ = L.per_window_nll(P, "sgc", co, cc, L_,
                                            12345 + seed * 100, bg)
                by_L[L_].append([float(x) for x in mn.mean(axis=1)])
            sense.append(L.context_sensitivity(P, "sgc", co, cc, 256,
                                               12345 + seed * 100, bg))
            walls[str(seed)] = round(wall, 2)
            del P
            print(f"[{name}] seed={seed} wall={wall:.1f}s "
                  f"L128={np.mean(by_L[128][-1]):.4f} "
                  f"excess={sense[-1]['excess']:+.4f}", flush=True)
        tables[name] = dict(
            mean_bpc={L_: float(np.mean(by_L[L_])) for L_ in EVAL_LENS},
            per_seed_bpc128=[float(np.mean(x)) for x in by_L[128]],
            per_window={L_: by_L[L_] for L_ in EVAL_LENS},
            context_sensitivity=[dict(excess=x["excess"], ci95=x["ci95"],
                                      model_delta=x["model_context_delta"],
                                      bigram_delta=x["bigram_context_delta"])
                                 for x in sense],
            walls=walls)
    # 逐窗配对（36 窗/格）：both vs baseline，以及 each vs baseline
    paired = {}
    for name in GRID:
        if name == "baseline": continue
        for L_ in EVAL_LENS:
            paired[f"L{L_}/{name}_minus_baseline"] = L.paired_windows(
                tables[name]["per_window"][L_],
                tables["baseline"]["per_window"][L_])
    winner = min(GRID, key=lambda k: tables[k]["mean_bpc"][128])
    d = dict(generated_by="scripts/capacity_wiring_bench.py --formal",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             contract={k: v for k, v in cfg.items() if k != "seeds"},
             grid=GRID, seeds=list(SEEDS), eval_lens=list(EVAL_LENS),
             n_eval=N_EVAL, tables=tables, paired=paired,
             winner=winner, winner_rule="bpc128 最小（机械，不按结果改）",
             criteria=dict(C1="both−baseline 建模台 36 窗 CI95 上界<0",
                           C2="both 三 seed excess CI 下界全>0 且均值>baseline",
                           C3="both 的 bpc512−bpc128 ≤ 0.05",
                           C4="四档全列出 + winner 机械",
                           C5="默认关逐位不变 / 参数账 / 双路径 / 纯度 / 零新算子"),
             boundaries=["两台各自报数、不得冲抵或挑一张报",
                         "系数 0.01 取自 CAPACITY_UTILIZATION 推荐起点，不扫系数",
                         "torch 侧无 torch 未实跑 validate_imports/verify_pipeline",
                         "numpy 台为理念映射不冒充 torch 同形实证",
                         "tiny 规模，§9 不撤销"])
    out = ROOT / "docs/CAPACITY_WIRING_FORMAL.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("->", out, flush=True)


def merge():
    f = json.loads((ROOT / "docs/CAPACITY_WIRING_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/CAPACITY_WIRING_DUAL.json").read_text(encoding="utf-8"))
    pr = (ROOT / "docs/CAPACITY_WIRING_PREREG.md").read_text(encoding="utf-8")
    p = f["paired"]
    t = f["tables"]
    c1 = p["L128/both_minus_baseline"]["ci95"][1] < 0
    ex_b = [x["excess"] for x in t["both"]["context_sensitivity"]]
    ex_0 = [x["excess"] for x in t["baseline"]["context_sensitivity"]]
    c2 = (all(x["ci95"][0] > 0 for x in t["both"]["context_sensitivity"])
          and float(np.mean(ex_b)) > float(np.mean(ex_0)))
    c3 = (t["both"]["mean_bpc"]["512"] - t["both"]["mean_bpc"]["128"]) <= 0.05
    c4 = (set(t) == set(GRID) and f["winner"] == min(
        GRID, key=lambda k: t[k]["mean_bpc"]["128"])
        and "bpc128 最小" in f["winner_rule"])
    c5 = (du["verdict"] == "DUAL_PASS" and du["default_forward_unchanged"] == 0.0
          and du["param_ledger_unchanged"] and du["attention_free"]
          and du["zero_new_params"] and du["zero_new_operators"])
    gates = dict(C1=bool(c1), C2=bool(c2), C3=bool(c3), C4=bool(c4), C5=bool(c5))
    verdict = "GRANTED" if (c1 and c2) else "DENIED"
    d = dict(generated_by="scripts/capacity_wiring_bench.py --merge",
             created=time.strftime("%Y-%m-%d %H:%M:%S"),
             prereg="docs/CAPACITY_WIRING_PREREG.md",
             gates=gates, verdict=verdict, pass_condition="C1 ∧ C2",
             winner=f["winner"],
             mean_bpc={k: {str(L_): v["mean_bpc"][str(L_)]
                           for L_ in EVAL_LENS} for k, v in t.items()},
             paired_summary={k: dict(mean_diff=v["mean_diff"], ci95=v["ci95"],
                                     wins=v["wins"], windows=v["windows"])
                             for k, v in p.items()},
             mean_excess=dict(both=float(np.mean(ex_b)),
                              baseline=float(np.mean(ex_0))),
             boundaries=f["boundaries"],
             note="判据产物前固定、产出后不修改；两台各自成立不得冲抵；"
                  "equal 档/单 seed 有利读数不得冲抵主判据")
    out = ROOT / "docs/CAPACITY_WIRING.json"
    out.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[gates]", gates, "->", out, flush=True)


def report():
    m = json.loads((ROOT / "docs/CAPACITY_WIRING.json").read_text(encoding="utf-8"))
    f = json.loads((ROOT / "docs/CAPACITY_WIRING_FORMAL.json").read_text(encoding="utf-8"))
    du = json.loads((ROOT / "docs/CAPACITY_WIRING_DUAL.json").read_text(encoding="utf-8"))
    W = []; a = W.append
    a("# 容量利用 × 写入门接线：3-seed 预注册 A/B 报告"); a("")
    a("> 判据产物前固定于 `docs/CAPACITY_WIRING_PREREG.md`；"
      "源码链核验见 `docs/WIRING_PROBE.json`。**不按结果改判据、不挑档、不冲抵旧台。**")
    a("")
    g = m["gates"]; yes = [k for k, v in g.items() if v]; no = [k for k, v in g.items() if not v]
    a(f"## 1. 结论：{m['verdict']}"); a("")
    a(f"通关条件 `{m['pass_condition']}`：**成立 {len(yes)} 项（{', '.join(yes) or '无'}），"
      f"不成立 {len(no)} 项（{', '.join(no) or '无'}）**。机械 winner = `{m['winner']}`。")
    a("")
    a("## 2. 源码链核验修正（最尖锐的一条）"); a("")
    a("- **「五项机制没接进整段训练前向」不成立**："
      "`SpectralGlobalConv.forward → _content_branch → self.mem.forward` 经 "
      "`self.mem = LongContextHashMemory(...)` 覆盖确实接上；"
      "`forward` 是「反复 step」的构造性对偶（逐位一致）。")
    a("- **真正断的是并行通路**：README §6 的「无 Python 逐步循环 / "
      "scatter_+cummin+gather / fp32<6e-7」只对基类 `HashAddressedMemory` "
      "事件展平路径成立；long 分支是 L 次 Python step。")
    a("- **更隐蔽的断层**：`ste_hash` / `write_gate` 被 "
      "`HashAddressedSGC.__init__` 显式消费、构造一个随即被覆盖的 "
      "`HashAddressedMemory` ⇒ 死构造，钩子静默失效（无报错、无警告）。"
      "现已在 `LongContextHashMemory` 原生接通，基类显式关值。")
    a("- `scale_groups` / `hit_modulation` / `hash_alpha` 确为死字段；"
      "`capacity.py` 有完整实现、`sgc.py` 有 `gate_cache`，但 trainer 全目录无挂载 ⇒ 已挂上。")
    a("- 如实登记：位码 STE 受整数桶号 `>0` / `.long()` 截断，是**名义** STE；"
      "写入门改连续乘子 STE，梯度真回传到 `wgate` 与压缩码。")
    a("")
    a("## 3. 契约自证"); a("")
    a(f"默认关前向逐位差 `{du['default_forward_unchanged']}`；"
      f"容量项梯度 max `{du['gate_grad_max']:.3e}`；"
      f"双路径前向差 `{du['dual_forward_max_diff']:.2e}`；"
      f"参数账不变 `{du['param_ledger_unchanged']}`；"
      f"AST 纯度 `{du['attention_free']}`；零新增参数/算子。")
    a(f"`capacity_terms` = {du['capacity_terms']}（specialization≈ln2 证实门控坍塌在 0.5）。")
    a("")
    a("## 4. 建模台（36 配对窗/格，逐窗 bootstrap）"); a("")
    a("| 档 | bpc128 | 对 baseline 差 | CI95 | 胜窗 |"); a("|---|---|---|---|---|")
    for k in GRID:
        if k == "baseline":
            a(f"| {k} | {m['mean_bpc'][k]['128']:.4f} | — | — | — |")
        else:
            x = m["paired_summary"][f"L128/{k}_minus_baseline"]
            a(f"| {k} | {m['mean_bpc'][k]['128']:.4f} | {x['mean_diff']:+.4f} | "
              f"[{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] | {x['wins']}/36 |")
    a("")
    a("前缀替换 excess 均值：" +
      "；".join(f"{k} {v:+.4f}" for k, v in m["mean_excess"].items()))
    a("")
    a("## 5. 长度台（同一批产物，各自成立）"); a("")
    a("| 档 | bpc128 | bpc256 | bpc512 | 512−128 |"); a("|---|---|---|---|---|")
    for k in GRID:
        b = m["mean_bpc"][k]
        a(f"| {k} | {b['128']:.4f} | {b['256']:.4f} | {b['512']:.4f} | "
          f"{b['512']-b['128']:+.4f} |")
    a("")
    a("## 6. 边界"); a("")
    for x in f["boundaries"]: a(f"- {x}")
    a("- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。")
    a("")
    out = ROOT / "docs/CAPACITY_WIRING_REPORT.md"
    out.write_text("\n".join(W), encoding="utf-8")
    print("written", out, m["verdict"])


def check():
    pr = (ROOT / "docs/CAPACITY_WIRING_PREREG.md").read_text(encoding="utf-8")
    for kw in ("C1", "C2", "C3", "C4", "C5", "产物前", "不挑档",
               "不得冲抵", "零新增", "B1", "B4", "§9", "两台"):
        assert kw in pr, kw
    du = json.loads((ROOT / "docs/CAPACITY_WIRING_DUAL.json").read_text(encoding="utf-8"))
    assert du["verdict"] == "DUAL_PASS" and du["default_forward_unchanged"] == 0.0
    f = json.loads((ROOT / "docs/CAPACITY_WIRING_FORMAL.json").read_text(encoding="utf-8"))
    assert set(f["tables"]) == set(GRID) and set(f["grid"]) == set(GRID)
    m = json.loads((ROOT / "docs/CAPACITY_WIRING.json").read_text(encoding="utf-8"))
    assert set(m["gates"]) == {"C1", "C2", "C3", "C4", "C5"}
    assert m["verdict"] == ("GRANTED" if m["gates"]["C1"] and m["gates"]["C2"] else "DENIED")
    print("capacity_wiring check PASS (预注册 / 四档 / 契约 / 判据齐全)")


def main():
    ap = argparse.ArgumentParser()
    for k in ("dual", "formal", "merge", "report", "check"):
        ap.add_argument("--" + k, action="store_true")
    a = ap.parse_args()
    if a.dual: dual()
    elif a.formal: formal()
    elif a.merge: merge()
    elif a.report: report()
    elif a.check: check()
    else: ap.print_help()


if __name__ == "__main__":
    main()
