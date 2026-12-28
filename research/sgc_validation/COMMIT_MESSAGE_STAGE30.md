research(sgc): global optimality audit - BEST_RECIPE is the known-best one

Four self-corrections, all criteria/extractor fixes, no historical reading changed.
This stage proves (rather than asserts) that BEST_RECIPE is the best among ALL
registered known configurations.

- E130 global enumeration: mechanically scanned the 37 pre-stage-30
  results*.json files (the known universe), extracting 199 config-result rows
  (127 pass / 72 fail / 0 unlabelled), mean range [0.0020, 0.3061], win_frac
  [0.43, 1.0], constant state-byte set. No cherry-picking of stage/seed/L.
  P35 PASS. E132 completeness: all 37 traceable, orphan=0, C8 only OPEN.
- E131 v1 global Pareto FAIL PRESERVED: front=1, recipe not on front, 1 strict
  dominator (results22 E84 rows[12], noise=0.9, lref=2048, mean=0.3061 vs
  recipe 0.2866). results30_v1.json keeps the original snapshot.
- Diagnosis (not a recipe change): E83 proved advantage amplifies monotonically
  with noise (noise = task difficulty axis, not recipe axis); E84 P24 proved
  best_lref_by_noise is 2048=4*CHAPTER at ALL 5 bands. The dominator is the
  SAME recipe at the hardest band. Treating it as a better recipe is a
  cross-regime cherry-pick, barred by P5 and section-1.1 knob governance.
- Two extractor/denominator fixes: collect() omitted the `lref` field (E84 rows
  carry lref, not L_ref), mis-matching recipe rows; and the auditor's own
  results30*.json were globbed into the denominator (199->597 rows, 3 false
  orphans). Audit products excluded from the known universe, same fix as E111.
- E135 same-noise dominance test P36' PASS: across all 5 noise bands the recipe
  is on the Pareto front with 0 same-band dominators; best lref=2048 at all 5
  bands (P24 PASS); same-recipe mean 0.0487/0.0656/0.0952/0.1923/0.3061
  monotone amplifying. Stronger than "no dominator": the 4*CHAPTER calibration
  is never improved by ANY registered configuration at ANY difficulty band.
- BEST_RECIPE v2/v2b: audit endorsement appended, all 10 items UNCHANGED.
  v1 P36 FAIL kept in results30.json, no offsetting.
- Evidence map v21: 56 claims, C8 (real-train reproduction) remains only OPEN.

Concurrent cloud push 6acda2e9 (semantic association axis) landed during this
audit: all 16 files outside research/sgc_validation/, namespace disjoint, zero
conflict; registered as EXTERNAL_EVIDENCE C56, not content-verified. BEST_RECIPE
optimality is scoped to the local comparable known universe and does NOT claim
coverage of that new axis.

Identity: kino-koki <1736306360@qq.com> (author and committer).
Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. "Best" is strictly within the registered known universe,
not extrapolated to unrun configs or real-train quality.