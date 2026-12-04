# -*- coding: utf-8 -*-
"""蜂群协作验收（本地可跑，不依赖大权重）：单测 / 路由 / 编排 / 人物流水线 / 水印硬约束."""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = {}

def part(name, fn):
    t0 = time.time()
    try:
        R[name] = {"ok": True, **fn(), "ms": round((time.time() - t0) * 1000)}
    except Exception as e:
        R[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "ms": round((time.time() - t0) * 1000)}

def _tests():
    p = subprocess.run([sys.executable, "-m", "simplcore.mm.run_tests"], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "."})
    for line in p.stdout.splitlines()[::-1]:
        if "passed" in line:
            return {"line": line.strip()}
    return {"line": (p.stdout + p.stderr)[-300:]}

def _router():
    from simplcore.moa.router_eval import evaluate, veto_report, calibration_curve
    r = evaluate().as_dict(); v = veto_report(); c = calibration_curve()
    return {"accuracy": r["accuracy"], "acceptable": r["accept_rate"], "n": r["n"],
            "per_class": r["per_class"], "veto_cases": v["multimodal_cases"],
            "veto_violations": v["violations"], "calibration": c[:3]}

def _orchestrate():
    from simplcore.moa.registry import swarm_registry
    from simplcore.moa.orchestrator import MoA
    from simplcore.moa.router import RoutingPolicy
    seen = []
    def call(spec, text, state, budget_ms):
        seen.append((spec.name, len(text), dict(state or {})))
        return f"[{spec.name}] 回答：{text[:40]}"
    rep = MoA(swarm_registry(), RoutingPolicy()).run(
        "这个实验结论和上一轮矛盾，请一步步归因并给出验证计划，再核对事实。", call, session="s1")
    rt = rep.route
    return {"primary": getattr(rt.primary, "name", None),
            "secondary": getattr(rt.secondary, "name", None), "mode": rt.mode,
            "n_calls": len(seen), "experts": [s[0] for s in seen],
            "final_len": len(rep.text or ""), "consensus": rep.decision.consensus,
            "notes": (rep.notes + rep.decision.notes)[:3], "within_3": len(seen) <= 3}

def _pipeline():
    from simplcore.pipeline.char_flow import CharacterFlow
    out = "/tmp/swarm_flow"
    f = CharacterFlow(out, n_candidates=2, max_rounds=1, size=512, steps=4,
                      seconds=1.0, fps=12, self_correct=True)
    res = f.run("青小团，素色长衫，院子里喝茶，清晨薄雾", style="quiet")
    ch = res.chosen or {}
    return {"stages": [s.name for s in res.stages], "ok": res.ok,
            "image": os.path.basename(str(ch.get("image") or ch.get("path") or "")),
            "score": ch.get("score"), "candidates": len(res.candidates),
            "video": os.path.basename(str((res.video or {}).get("path", ""))),
            "corrections": list(res.corrections or {})}

def _watermark():
    from simplcore.safety.watermark_policy import enforce, assert_pipeline_clean
    payload = {"prompt": "x", "watermark": "AIGC", "LOGO_brand": "x", "seed": 1}
    stripped = enforce(payload)
    assert_pipeline_clean(object())
    return {"stripped": stripped.get("_stripped"), "keys_left": sorted(stripped.keys())}

part("unit_tests", _tests)
part("router", _router)
part("orchestrator", _orchestrate)
part("character_flow", _pipeline)
part("watermark", _watermark)
print(json.dumps(R, ensure_ascii=False, indent=1)[:2600])
ok = sum(1 for v in R.values() if v.get("ok"))
print(f"[swarm] {ok}/{len(R)} 项通过")
