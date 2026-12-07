

## 2026-11-27 — external independent reproduction supplement v9–v11 (append-only)

- Added `repro/independent_v9_v11/`: self-contained second-round reproduction package
  (v1–v11 scripts, results JSON, staged per-seed checkpoints, reports, corpus/purity
  snapshots, `push_gate_v11.json` + `push_gate_check_v11.py`). Verified callable from
  an external cwd; gate PASS.
- Appended appendix Y to `SimplCore_Paper.md` and a supplement section to `README.md`.
  All edits are **append-only**; no existing section, theorem or claim was modified.
- Verdict recorded as-is: `MECHANICAL_COMPLETE=False`, `HONEST_COMPLETE=False`,
  `COMPLETE_BEYOND=False`. Quality axis advanced from "behind" to **steady parity**
  (A1 +0.0029 / A3 +0.0012 bpc @6000 steps, 3-seed stable window of 3), but a 2x
  training-step opponent fails and all A2 gains come from the L768/L1536 collapse
  region (+1.2~+7.7 bpc degradation vs L48 baseline).
- Corrected an earlier single-layer claim: multi-layer stacking with input-dependent
  gates can produce input-dependent effective interactions **without touching the
  static Toeplitz kernel**. The definitional boundary now requires giving up one of
  {static kernel, O(1) state, purity}.
- Cost / feasibility / purity / reproducibility axes remain achieved: CI 13/13,
  FFT<->IIR 7.1e-15, gradcheck ~5e-10, deterministic reruns, state 46,080 B.
- Third-party work, not a SOTA claim. Full limitations and two documented false
  wins in `repro/independent_v9_v11/README.md`.
