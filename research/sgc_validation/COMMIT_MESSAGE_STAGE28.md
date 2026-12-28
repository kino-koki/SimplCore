research(sgc): full-page numeric audit v2, judge CLI e2e, push-pending bundle

- E114 full-page numeric audit v2: mechanical check of precise CIs / window
  wins / us-per-token series / self-check counts / recall-bench numbers that
  v1-v3 never reconciled. New items: recall bench EM 0.620 vs 0.593
  (+0.0272, CI95 [+0.0081,+0.0486], 24/24 wins); attention us/token
  2.4@128 -> 21.4@2048 -> 85.3@8192 quantitatively pins the O(L^2) reading
  (4x length -> 3.986x per-token, 16x -> 8.917x) while SGC stays 1.011x;
  both full CI intervals contain their point estimates; self-check counts
  8 / 14=5+5+4 / quick 5+2; section-7 command-field contract.
  FIRST_FULL_GATE_TABLE body STILL truncated -> SKIP, not FAIL.
- E115 judge CLI end-to-end: first run of judge_realtrain.py main() with
  --a/--b/--out/--json (prior stages only tested run() and self_test()).
  Six cases PASS/STAT/FAIL/MISSING/NAN/RAGGED; verifies report verdict,
  JSON verdict, P5 section and checks table in generated JUDGEMENT.md.
  Simulated JSON validates plumbing only, never a real-train result.
- F7 judge fix found by E115: extract had two ragged paths; the paired_per_window_bits
  branch only checked len(wa)==len(wb) (group count), not per-group window length,
  so a CLI run crashed on broadcasting (128,) vs (100,). run() now checks every
  pair and tags ragged -> SKIP. Contract audit still 13/13, self_test unchanged.
- E111 criteria fix: base manifest is 626ad02, so files created after that
  reference (results28.json) must not enter the "identical to reference"
  denominator; only IDENTICAL/CHANGED do. Re-audit: 31/31 identical,
  changed=[], 5 failure snapshots retained, P28 v1 FAIL preserved.
- E116 push-pending bundle: this stage performs NO remote write, per user
  instruction to supply token later. Commit message and push command draft
  contain no credential literals.
- Evidence map v18: 46 claims, C8 (real-train reproduction) remains only OPEN.

Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Real-machine A/B with P1-P5 judgement still required.