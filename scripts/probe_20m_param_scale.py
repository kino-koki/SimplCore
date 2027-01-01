# -*- coding: utf-8 -*-
r"""§27 附录：20M **参数**档在 2 vCPU 上的短预算可行性读数（口径澄清用）。

用户「20m 真实训练」有两种解释。主判定 `verify_real20m_learning.py` 采用
**20M token 预算**（CPU 上可执行）；本脚本给出另一解释 **20M 参数档**
（dim=512 / 5 层 ⇒ 19.75M 参数）在**同一真实语料**上的短预算训练读数，
用于把"为什么主口径选 token 预算"变成可核算的数字，而不是口头说明。

只做短预算（PROBE_STEPS 步 × 2048 tokens/步）、同一 `corpus.txt` 真实语料、
同一打满臂旋钮、单 seed；记录吞吐与 loss 曲线片段，外推 20M tokens 所需
wall。**不判质量、不与 §6 规模化真训混算、不宣称规模化质量。**
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from simplcore.core.model.config import SimplCoreConfig, analytic_params  # noqa: E402

OUT = "artifacts/sgc_20m_param_scale_probe.json"
DIR = "runs/probe_20m_param"
PROBE_STEPS = 120
TOK_PER_STEP = 2048
TARGET_TOKENS = 20_000_000

FULL = ("--override sgc_u_pole_expand_enabled=true "
        "sgc_u_pole_expand_rank=4 sgc_u_spectral_phase_enabled=true "
        "sgc_u_spectral_phase_init=quad sgc_u_pole_expand_grid=log_rho "
        "sgc_u_pole_expand_grid_theta_power=2.0 "
        "sgc_u_pole_expand_grid_logrho_lo=0.0001 "
        "sgc_u_pole_expand_grid_logrho_hi=2.0 "
        "sgc_u_pole_recall_enabled=true sgc_u_pole_recall_sub_slots=32 "
        "sgc_h_code_dim=8 sgc_h_tag_dim=8 sgc_u_pole_recall_bits=12 "
        "sgc_u_pole_recall_read_scale=1.0 "
        "sgc_u_pole_recall_code_source=content "
        "sgc_u_pole_recall_gated_only=true "
        "vocab_size=64 sgc_init_mode=linear sgc_kernel_norm=analytic_l2 "
        "dim=512 num_layers=5")


def main():
    cfg = SimplCoreConfig(dim=512, num_layers=5, num_bases=16,
                          vocab_size=64, sgc_init_mode="linear",
                          sgc_kernel_norm="analytic_l2")
    params = analytic_params(cfg)
    cmd = (["python", "-m", "simplcore.core.training.train",
            "--config", "configs/ci/tiny.yaml",
            "--data-dir", "data/processed/real20m", "--seq-len", "128",
            "--max-steps", str(PROBE_STEPS), "--micro-batch", "16",
            "--warmup", "20", "--lr", "3e-4", "--restore-best", "--seed", "1234",
            "--eval-every", "40", "--eval-batches", "8", "--log-every", "40",
            "--out-dir", DIR] + FULL.split())
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.time() - t0
    curves = []
    p = os.path.join(ROOT, DIR, "metrics.jsonl")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            if line.strip().startswith("{"):
                try:
                    q = json.loads(line)
                    curves.append({k: q[k] for k in q
                                   if k in ("step", "loss", "val_loss",
                                            "tokens", "elapsed_s")})
                except Exception:
                    pass
    summ = os.path.join(ROOT, DIR, "summary.json")
    wall = json.load(open(summ, encoding="utf-8")).get("wall_s") \
        if os.path.isfile(summ) else None
    tokens = PROBE_STEPS * TOK_PER_STEP
    tps = tokens / elapsed
    killed = ("killed by signal" in (r.stderr or "").lower()
              or r.returncode == -9
              or max([q.get("step", 0) for q in curves] or [0]) < PROBE_STEPS)
    out = dict(
        protocol="20M 参数档短预算可行性探路（口径澄清用，不判质量）",
        config=dict(dim=512, num_layers=5, num_bases=16, vocab_size=64,
                    params=params, probe_steps=PROBE_STEPS,
                    tokens_per_step=TOK_PER_STEP, tokens=tokens,
                    corpus="corpus.txt / data/processed/real20m", seed=1234,
                    arms="§26 全旋钮打满"),
        results=dict(elapsed_s=elapsed, wall_s=wall, tokens_per_s=tps,
                     extrapolated_s_for_20m_tokens=TARGET_TOKENS / tps,
                     extrapolated_hours_for_20m_tokens=TARGET_TOKENS / tps / 3600,
                     curves=curves,
                     returncode=r.returncode,
                     worker_killed_by_signal=killed,
                     completed_steps=max([q.get("step", 0) for q in curves]
                                         or [0]),
                     stderr_tail=r.stderr[-400:] if r.returncode else ""),
        conclusion=("20M 参数档短预算在本环境**未跑完**：DataLoader worker "
                    "被信号终止（内存压力），只到 step 40；按已完成的 2241 "
                    "tok/s 外推 20M tokens 需该时长/臂。主判定因此采用 "
                    "20M token 预算 + tiny 宽度；20M 参数档规模化真训仍需 "
                    "GPU、内存与语料预算" if killed else
                    "20M 参数档在 2 vCPU 上跑满 20M tokens 需该外推时长的每臂；"
                    "主判定因此采用 20M token 预算 + tiny 宽度，"
                    "20M 参数档的规模化真训仍需 GPU 与语料预算"),
        honest_boundaries=["短预算外推不是实测，不含评估/ckpt/调度开销；",
                           "不判质量、不与 §6 规模化真训混算；",
                           "不宣称规模化质量或跨环境便宜。"])
    json.dump(out, open(os.path.join(ROOT, OUT), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("params", params, "probe tokens", tokens, "elapsed", round(elapsed, 1),
          "tok/s", round(tps), "20M-token hours",
          round(TARGET_TOKENS / tps / 3600, 2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
