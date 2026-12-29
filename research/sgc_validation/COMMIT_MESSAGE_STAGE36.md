research(sgc): section-31 reconciliation, std robustness, concurrency contract, long-range equivalence

"Continue" - four previously untouched, mechanically falsifiable gaps.
Zero mechanism change: kernel, judge_realtrain.py, PREREG_REALTRAIN.md,
BEST_RECIPE.* and all historical readings byte-untouched. The ONLY source
change is a C++ backend empty-sequence boundary contract fix.

- E171 latest cloud inventory + section-31 dose-response reconciliation
  (P57 PASS): 1 head (main), 0 tags; head advanced 207fc1e -> d436e6d
  ("section 31 dose-response: continuously parameterize LTV freedom, price
  the +0.02 gap"), 155 files in research/sgc_validation/ intact. All 9 diffs
  of d436e6d are OUTSIDE the validation directory (docs/LTV_DOSE_*.md/.json,
  scripts/ltv_dose_*.py, CHANGELOG.md, MANIFEST.sha256): zero overlap.
  The 5-point dose table (lambda=0/0.25/0.5/0.75/1.0) is checked only for
  arithmetic self-consistency: three CIs contain their point values;
  endpoint swing 0.0236-(-0.0732)=0.0968 is self-consistent with section 30.
  docs/LTV_DOSE_*.json bodies NOT retrieved => content not verified,
  registered as C75 EXTERNAL_EVIDENCE, no offsetting against axes T-Z,
  sections 28/29/30 or our synthetic regime.
- E172 language-standard robustness (P58 PASS): extended E166's
  optimization-level sweep to -std=c++11/14/17/20 (all with -O3
  -ffp-contract=off -fPIC -shared), each checked with 3 equivalence configs
  (gate/s0/two pole modes): state bitwise identical, energy bitwise
  identical, output diff < 4e-5 in all 4 levels. CLEAN CONTROL OBSERVATION:
  all four produce the SAME .so sha256 (80f3a2be...), whereas E166's five
  optimization levels produced 5 distinct shas => the source uses no
  post-C++11 features; language standard does not change machine code,
  optimization level does. Capability equivalence is robust to both.
  clang++ absent => SKIP (not FAIL) per governance rule, no claim of
  cross-compiler verification. Original .so restored byte-identically.
- E173 concurrency safety + error-path contract (P59 PASS), found one REAL
  bug: static audit shows only 3 static function/inline declarations, NO
  mutable global state (initial regex ^\s* mis-classified 14 indented local
  declarations as globals - criteria dimension error, fixed to top-level
  only). ThreadPool 8 workers x 24 tasks: state bitwise identical 24/24;
  concurrent_vs_serial_bitwise=True (same tasks run serially give byte-
  identical C++ output AND state - stronger than "small error", concurrency
  changed not a single bit). Output abs diff 3.81e-6, rel diff 3.53e-7.
  10 boundary input classes (L=0, gate/s0 shape errors, float64 input,
  non-contiguous, NaN, Inf, s0 nonzero + L=0, all-zero, tiny values):
  both arms either both raise or both return with state bitwise identical
  and output diff bounded; incoherent=[].
  DEFECT + FIX: initial C++ iir_stepwise/kernel_recursive used `L <= 0`,
  rejecting L=0 with ValueError, while the numpy arm returns an (0,D) empty
  output plus zero/given initial state. Changed to `L < 0` (L==0 legal,
  M/D<=0 still illegal since make_poles guarantees M>=1). before/after is
  an EXPERIMENTAL control: restoring both guards to the old contract and
  compiling a temporary .so gives L0_rc=-1 (rejects), while the current .so
  is bitwise identical to the numpy arm on both "L=0 empty" and
  "s0_nonzero_L=0". Only the boundary contract changed - operator, state,
  parameters and normal-path readings untouched.
  Two criteria fixes (no readings changed): (1) normal path must not demand
  output array_equal - E154 already registered ~1e-6 last-bit differences
  from numpy SIMD pairwise summation (tiny_x out_max_diff=3.18e-12); use the
  registered criterion "state bitwise + output diff <= duality threshold";
  (2) concurrency initially used unnormalized a=ones (amplitude ~326) so
  abs diff 1.2e-4 exceeded 4e-5 while rel diff was only ~2e-7 - an absolute
  threshold applied to a different amplitude; switched to E174's normalized
  readout, reported relative diff and added the determinism criterion.
- E174 long-range accumulation robustness (P60 PASS): promoted equivalence
  from E154's L<=2048 to L=32768 (16x), with rho~0.999 slow poles through
  30k FMA accumulation steps. All three lengths (2048/8192/32768): state
  bitwise identical, implementation diff CONSTANT 7.63e-6 (does not grow
  with L), <= the same operator's own FFT/IIR duality error (1.91e-5 ->
  2.67e-5 -> 3.34e-5, saturating rather than linear, consistent with E23's
  min(L,tau)*u bound), C++ duality < 4e-5, state constant 2048 B =
  2*64*4*4 independent of L. No extrapolation beyond L=32768.
- Evidence map v28: 78 claims, C8 (real-train reproduction) remains only
  OPEN. INDEX.md idempotently synced.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5 contract.
Cloud section-31 and all page conclusions stay in the external-evidence
layer, report bodies not content-verified.