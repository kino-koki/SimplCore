

## 2026-11-26 — external independent reproduction supplement (append-only)

- Added `repro/independent_v8/`: 8-iteration independent reproduction package
  (scripts, results JSON, reports, corpus/purity snapshots, `push_gate.json`).
- Appended appendix X to `SimplCore_Paper.md` and a supplement section to `README.md`.
  All edits are **append-only**; no existing section, theorem or claim was modified.
- Verdict recorded as-is: feasibility/cost/purity/reproducibility axes achieved;
  LM-quality "complete beyond attention" NOT reachable (`QUALITY_COMPLETE_STABLE=False`).
  Length-extrapolation gain is conditional on the attention baseline not being
  length-curriculum trained (−0.725 → +0.002 with curriculum).
- Pre-push reproducibility gate: PASS (8 result JSONs clean, FFT↔IIR 5.3e-15,
  gradcheck ~5e-11, short-run deterministic, report/JSON consistency 4/4).
- This is third-party work, not a SOTA claim; see `repro/independent_v8/README.md`
  for the full limitations list.
