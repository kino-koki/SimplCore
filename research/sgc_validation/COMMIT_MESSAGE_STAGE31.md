research(sgc): per-item necessity, delivery integrity, single index

"Continue optimizing, tidy up" - no new mechanism, three mechanically
falsifiable tidiness optimizations, historical readings untouched.

- E139 cloud inventory: 1 head (main), 0 tags, head fe3e963 unchanged,
  127 files in research/sgc_validation/, zero namespace conflict.
- E140 per-item necessity (P38 PASS): classified all 10 BEST_RECIPE items by
  whether a same-regime counterfactual arm exists -> 4 structural
  (mixer/state_transition/pole_config/stream_path), 2 tunable (L_ref,
  L_train), 1 boundary (M=32 "ties but does not beat"), 1 condition
  (theta>=32 duality condition), 1 derived (state_bytes), 1 tool (judge).
  Only the 2 tunable items admit "remove/change value" counterfactuals.
  Within same (noise,L,mem) groups: lref 31 rows / 5 groups / 5 recipe /
  10 other, L_train 64 rows / 12 groups / 28 recipe / 36 other,
  NONDOMINATED COUNTEREXAMPLES = 0 for both. Consistent with E84
  best_lref_by_noise all 2048 and E74 train-horizon saturation law.
  The recipe is not 10 knobs: 4 structural premises + 2 verified optimal
  calibrations + 4 boundary/derived/condition/tool entries.
- E141 delivery integrity (P39 PASS): SHA-256 compared every remote blob
  with its local file. First run: defects=[D1,D2], identical=125/127,
  P39=False. D1 = MANIFEST.sha256.local hashed itself (self-reference,
  always stale after writing). D2 = manifest glob covered only .py/.md/
  results*.json/MANIFEST*, omitting push_safe.sh (.sh) and
  MANIFEST.626ad02.ref (.ref), so remote files lacked local endorsement.
  Dual-track fix: manifest excludes itself but covers .py/.md/.json/.sh/.ref;
  DELIVERY_CHECK.json independently endorses the manifest's own sha and the
  remote comparison. Two criteria fixes: the .ref base file must be endorsed
  (only the manifest itself excluded), and the manifest itself is a pending-M
  file (remote old / local new is expected), registered separately and
  excluded from the identical denominator (same fix as E111/E130).
  Result: 126/126 stable files byte-identical, diff=[], 1 pending_M.
  D1 resolved in the first run so it no longer triggers on rerun - registered
  as a self-repairing checker, not a missed detection.
- E142 INDEX.md single entry point (P40 PASS): 23 stage reports, reads,
  sources, evidence ledger, delivery summary, boundaries; 48 backticked
  file references all resolve, missing=[].
- Evidence map v22: 59 claims, C8 (real-train reproduction) remains only OPEN.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test.

Identity: kino-koki <1736306360@qq.com> (author and committer).
Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Cloud external lines not content-verified.