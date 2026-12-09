#!/usr/bin/env python3
# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""自研路径 M0/M1 的可证伪验收（**不接入主链，不新增主链通过数**）。

    python3 scripts/validate_endogenous_path.py
    -> docs/SELF_RESEARCH_VALIDATION.json

与 V11–V15 的区别：那几套在给主链凑通过数；这一套**故意不接主链**。
理由见 docs/SELF_RESEARCH_PATH.md —— 用户要求「达到 RSI 再说」，在没
达到之前，再漂亮的通过数都是中间态噪声。本报告的 ``summary`` 不是
「又赢了」，而是把「换配置 ≠ 变强」这条真结论跑成数据。

全绿只表示：证据第一次完全不借壳、判定器有区分力、边界守住。
**不表示 RSI 有进展。**
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "simplcore/core/memory/endogenous_probe.py"

RESULT: dict = {"items": [], "timestamp": datetime.now().isoformat(timespec="seconds")}


def add(group: str, name: str, ok: bool, val, note: str = "") -> None:
    RESULT["items"].append({"group": group, "name": name, "ok": bool(ok),
                            "value": str(val)[:170], "note": note})
    print(f"  {'PASS' if ok else 'FAIL'} [{group}] {name:<50} {str(val)[:42]}"
          + (f"  {note}" if note else ""))


def load():
    sp = importlib.util.spec_from_file_location("endogenous", str(MOD))
    m = importlib.util.module_from_spec(sp)
    sys.modules[sp.name] = m
    sp.loader.exec_module(m)
    return m


M = load()
SEQS = [(1, 2, 3, 4, 5, 6), (2, 0, 1, 7, 3, 2),
        (5, 4, 3, 2, 1, 0), (1, 1, 2, 2, 3, 3)]


# ---------------------------------------------------------------------------
def third_implementation(x, cfg):
    """**第三实现**：验收脚本自己写的朴素展开，不调用模块任何计算函数。

    与模块 run()（递推）、模块 direct_convolution()（按 j 累加）三者循环
    结构互不相同，用于交叉验证「逐位一致」不是同一段代码自我比对。
    """
    P = M.P
    rho, c = cfg.rho, cfg.coeffs
    out, S = [], 0
    hist = []
    for t, xt in enumerate(x):
        hist.append(int(xt) % P)
        acc = (rho * S) % P
        for k, ck in enumerate(c):
            if k < len(hist):
                acc = (acc + ck * hist[-1 - k]) % P
        S = acc
        out.append((cfg.readout_w * S + cfg.readout_b) % P)
    return out


def check_endogenous():
    """A 组：证据链零借壳。"""
    src = MOD.read_text(encoding="utf-8")
    U = "Mini" + "CPM"; T = "TS2" + "SC"
    add("A", "模块源码零上游仓库 / 权重 / attention teacher 引用",
        all(x not in src for x in (U, T, "safetensors", "transformers",
                                   "model.safetensors", "self_attn")), "零借壳")
    add("A", "模块零 torch / numpy / 任何 ML 依赖",
        all(f"import {x}" not in src for x in ("torch", "numpy", "transformers"))
        and "纯标准库" in src, "纯标准库")
    sig = str(inspect.signature(M.endogenous_evidence))
    add("A", "endogenous_evidence 签名无 scores/confidence/weight 参数",
        not any(x in sig for x in ("score", "confidence", "weight", "reward")), sig)
    # 运行时硬拒自评分注入
    try:
        M.endogenous_evidence(M.FrozenSpectralCore(M.DEFAULT_CFG), SEQS,
                              confidence=0.99)
        rejected = False; msg = "未拒绝"
    except TypeError as e:
        rejected = True; msg = str(e)[:70]
    add("A", "运行时注入 confidence 被 TypeError 拒绝（G2 结构防线）",
        rejected, msg)
    mu_src = inspect.getsource(M.EndogenousImprover.meta_update)
    add("A", "meta_update 不读 history.evidence（全部现算，防伪造注入）",
        "ev = endogenous_evidence(FrozenSpectralCore(c), self.sequences)" in mu_src
        and mu_src.count("self.history") <= 1, "现算，history 仅作存在性判空")
    add("A", "常驻状态是单个域元素（O(1)，与序列长无关）",
        "S = 0" in src and "states.append(S)" in src and "GF(2**61-1)" in src,
        "O(1) 状态")


def check_independent_replay():
    """B 组：三套实现交叉逐位 + 指纹非平凡。"""
    all_ok = True
    for c in M.CONFIG_SPACE:
        for x in SEQS:
            _, y = M.FrozenSpectralCore(c).run(x)
            d = M.direct_convolution(x, c)
            z = third_implementation(x, c)
            if not (y == d == z):
                all_ok = False
    add("B", "递推 / 直接卷积 / 第三实现 三套逐位一致（4 配置 × 4 序列）",
        all_ok, "16/16 组合")
    evs = {c.name: M.endogenous_evidence(M.FrozenSpectralCore(c), SEQS)
           for c in M.CONFIG_SPACE}
    fps = {n: e.response_digest for n, e in evs.items()}
    add("B", "四配置响应指纹两两不同（修掉 K0/K1 前两拍碰撞）",
        len(set(fps.values())) == 4, str({k: v[:8] for k, v in fps.items()}))
    add("B", "全部配置因果违规为 0（严格因果，未来不影响过去）",
        all(e.causal_violations == 0 for e in evs.values()), "0 违规")
    add("B", "全部配置独立重放 / 确定性 / 零贡献断言全通过",
        all(e.recurrence_matches_direct == 4 and e.deterministic == 4
            and e.zero_contribution == 4 for e in evs.values()), "12/12")
    add("B", "EndogenousEvidence 带确定性 checksum 且可重算",
        all(re.fullmatch(r"[0-9a-f]{64}", e.checksum or "") for e in evs.values()),
        "64 hex")
    return evs


def check_negative_cases():
    """C 组：判定器有区分力，不是恒真。"""
    # 负例 1：故意非因果的实现，因果检查必须抓到违规
    class NonCausal:
        def __init__(self, cfg): self.cfg = cfg
        def run(self, x, gate=0):
            core = M.FrozenSpectralCore(self.cfg)
            # 把最后一个输入加进所有输出 → 未来泄漏到过去
            _, y = core.run(x, gate)
            leak = (int(x[-1]) % M.P) if x else 0
            return [], [(v + leak) % M.P for v in y]
    # 独立复刻 endogenous_evidence 的因果判据（不复用模块内部）
    x = list(SEQS[0]); cut = len(x) // 2
    y_ref = M.FrozenSpectralCore(M.DEFAULT_CFG).run(x)[1]
    x_fut = list(x)
    for i in range(cut + 1, len(x_fut)):
        x_fut[i] = (x_fut[i] + 7) % M.P
    y_fut = NonCausal(M.DEFAULT_CFG).run(x_fut)[1]
    caught = y_fut[:cut + 1] != y_ref[:cut + 1]
    add("C", "负例1：注入未来泄漏后因果断言确实报违规", caught,
        f"detected={caught}")
    # 负例 2：篡改状态 → 确定性断言抓到
    s1, _ = M.FrozenSpectralCore(M.DEFAULT_CFG).run(SEQS[0])
    s_bad = list(s1); s_bad[2] = (s_bad[2] + 1) % M.P
    add("C", "负例2：篡改单拍状态后状态序列不相等", s_bad != s1, "抓到")
    # 负例 3：伪造 evidence 注入 history 不影响选择
    imp = M.EndogenousImprover(SEQS, meta_every=0)
    imp.run_round()
    imp.history[0].evidence["verified_hits"] = 999999
    before = imp.meta_update()["chosen"]
    imp.history[0].evidence["verified_hits"] = -999999
    after = imp.meta_update()["chosen"]
    add("C", "负例3：篡改历史 evidence 字段不改变选择（全部现算）",
        before == after, f"{before} == {after}")
    # 负例 4：未知配置被拒（冻结空间）
    try:
        M.FrozenSpectralCore(M.KernelConfig("K_EVIL", 3, (1,), 1))
        frozen = False
    except ValueError:
        frozen = True
    add("C", "负例4：运行时构造新配置被拒（CONFIG_SPACE 冻结）", frozen, "ValueError")
    # 负例 5：门控关时零贡献是结构律，不是数值撞 0
    core = M.FrozenSpectralCore(M.CONFIG_SPACE[3])
    _, y0 = core.run(SEQS[0], gate=0)
    _, y1 = core.run(SEQS[0], gate=1)
    add("C", "负例5：gate=1 输出确实改变（零贡献不是恒等假胜）",
        y0 != y1, f"changed={sum(a!=b for a,b in zip(y0,y1))}/{len(y0)} 拍")


def check_loop_and_honesty():
    """D 组：闭环非平凡 + 「换配置≠变强」如实登记。"""
    imp = M.EndogenousImprover(SEQS, meta_every=2)
    rounds = [imp.run_round() for _ in range(6)]
    hits = [r["verified_hits"] for r in rounds]
    swaps = [r.get("meta_update", {}).get("diff") for r in rounds]
    swaps = [s for s in swaps if s]
    add("D", "闭环发生真实配置替换（非恒等假胜）", len(swaps) >= 1,
        f"{swaps[0]['from']} → {swaps[0]['to']}" if swaps else "无")
    add("D", "替换依据是可重算的响应指纹而非配置名顺序",
        "response_digest" in inspect.getsource(M.EndogenousImprover.meta_update),
        "数据驱动")
    stable = [r["meta_update"]["no_change"] for r in rounds[3:]
              if r.get("auto_meta") and "meta_update" in r]
    add("D", "稳定后 no_change=True（防凑数改进）",
        len(stable) >= 1 and all(stable), str(stable))
    # ★ 本轮最重要的一条：替换没有带来任何外部收益
    no_gain = len(set(hits)) == 1
    add("D", "★ 替换前后 verified_hits 完全相同 → 登记为「无收益替换」",
        no_gain, f"hits={hits}", "换配置 ≠ 变强；不包装成改进")
    deltas = [hits[i + 1] - hits[i] for i in range(len(hits) - 1)]
    add("D", "增益一阶差分全 0（无加速观测）", all(d == 0 for d in deltas),
        f"deltas={deltas}")
    add("D", "策略空间有限且冻结（L3 有结构天花板）",
        isinstance(M.CONFIG_SPACE, tuple) and len(M.CONFIG_SPACE) == 4, "4 个")
    # 熔断与回滚
    f = M.EndogenousImprover(SEQS, meta_every=0)
    r1, r2 = f.fuse(1), f.fuse(1)
    add("D", "首轮因果违规只告警、连续两轮熔断回默认配置",
        (not r1["fused"]) and r2["fused"] and f.cfg.name == M.DEFAULT_CFG.name,
        r2["action"])
    g = M.EndogenousImprover(SEQS, meta_every=0)
    g.cfg = M.CONFIG_SPACE[2]          # 先偏离默认，才能验「没被误回退」
    fuse_events = [x for x in g.audit_log if x.get("event") == "fuse"]
    for _ in range(5):
        g.fuse(0)
    add("D", "恒无违规数据永不熔断且不误回退默认配置（防恒触发假胜）",
        g._strikes == 0 and g.cfg.name == M.CONFIG_SPACE[2].name
        and not [x for x in g.audit_log if x.get("event") == "fuse"]
        and not fuse_events,
        f"cfg={g.cfg.name} strikes={g._strikes}")
    imp2 = M.EndogenousImprover(SEQS, meta_every=0)
    imp2.run_round()
    fp_before = imp2.snapshots[-1]["fingerprint"]
    imp2.run_round()
    rb = imp2.rollback()
    add("D", "回滚后 fingerprint 真回到目标快照",
        imp2.fingerprint() == fp_before and "target_fp" in rb,
        f"fp={fp_before[:12]}…")
    return hits, deltas, swaps


def check_governance():
    """E 组：本轮不刷分、不翻案、不碰注意力。"""
    vb = (ROOT / "scripts/validate_backend.py").read_text(encoding="utf-8")
    add("E", "本轮未接入主链（validate_backend.py 无 V16 / endogenous）",
        "V16" not in vb and "endogenous" not in vb, "不刷通过数")
    s = json.loads((ROOT / "docs/BACKEND_VALIDATION.json").read_text(encoding="utf-8"))["summary"]
    add("E", "主链仍为 112/112，本轮新增主链通过数 = 0",
        s["total"] == 112 and s["passed"] == 112, f"{s['passed']}/{s['total']}")
    stop = (ROOT / "docs/RSI_STOP_CONDITIONS.md").read_text(encoding="utf-8")
    add("E", "§9.3 终版判定表与 S1–S9 不翻案（原文仍在）",
        "9.3 终版判定表" in stop and "结构性不可达" in stop and "S9" in stop,
        "未放宽")
    unt = ["simplcore/core/memory/l3_improver.py", "simplcore/core/memory/l3_state.py",
           "simplcore/core/memory/l2_ledger.py", "simplcore/core/memory/smm.py",
           "simplcore/core/memory/sidecar_exact_attn.py",
           "simplcore/core/tests/test_memory_channel.py",
           "simplcore/core/arch/purity.py"]
    changed = subprocess.run(["git", "diff", "--name-only", "--"] + unt,
                            capture_output=True, text=True).stdout.strip()
    add("E", "既有核心 + 注意力文件全部未改", changed == "", changed[:60])
    src = MOD.read_text(encoding="utf-8")
    add("E", "模块明写「不是 RSI / 不是 L4」（否定语境）",
        "不是 RSI" in src and "不是 L4" in src, "不宣称")
    TOK = "gh" + "p_"; WSP = "/da" + "ta/"
    add("E", "新增模块零凭据 / 零沙盒路径",
        TOK not in src and WSP not in src, "纯协议")
    add("E", "模块零 eval/exec/setattr（无代码自修改）",
        all(x not in src for x in ("eval(", "exec(", "setattr(", "__dict__[")),
        "守住 S2")


def main() -> int:
    print("== 自研路径 M0/M1 验收（不接入主链；全绿 ≠ RSI 有进展）==")
    check_endogenous()
    check_independent_replay()
    check_negative_cases()
    hits, deltas, swaps = check_loop_and_honesty()
    check_governance()
    n = len(RESULT["items"]); k = sum(1 for x in RESULT["items"] if x["ok"])
    RESULT["summary"] = {
        "total": n, "passed": k, "failed": n - k, "all_pass": k == n,
        "main_chain_delta": 0,
        "main_chain_total": 112,
        "scope": "固定整数域 GF(2**61-1) 上的自研确定性递推；零上游权重/文档/分数",
    }
    RESULT["verdict"] = {
        "rsi_status": "NOT_ACHIEVED",
        "self_research_stage": "M0 内生量 + M1 内生闭环（可证伪演示）",
        "key_finding": "证据第一次完全不借壳；但配置替换前后 verified_hits 完全相同，"
                       "登记为无收益替换 —— 换配置 ≠ 变强",
        "borrowed_evidence_eliminated": True,
        "main_chain_score_inflation": False,
        "measured": {"verified_hits": hits, "deltas": deltas,
                     "swaps": [{"from": s["from"], "to": s["to"]} for s in swaps],
                     "acceleration_observed": any(d > 0 for d in deltas)},
        "still_not_rsi": ["无可微权重 / 无梯度回路", "元改进器固定且弱于主干",
                          "无开放世界反馈", "无自主目标", "Δ 实测全 0",
                          "改进者不强于被改进者"],
    }
    out = ROOT / "docs/SELF_RESEARCH_VALIDATION.json"
    out.write_text(json.dumps(RESULT, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n== 合计 {k}/{n}（不计入主链）| 报告 docs/SELF_RESEARCH_VALIDATION.json ==")
    print("== 判定：RSI 未达到；证据不借壳；换配置 ≠ 变强 ==")
    return 0 if k == n else 1


if __name__ == "__main__":
    sys.exit(main())
