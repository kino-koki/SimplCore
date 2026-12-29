research(sgc): fresh-rebuild reproducibility, task-level equivalence, cloud reconciliation

"Continue" - three previously untouched, mechanically falsifiable gaps.
Zero mechanism change: kernel, judge_realtrain.py, PREREG_REALTRAIN.md,
BEST_RECIPE.* and all historical readings are byte-untouched.

- E160 latest cloud inventory + section-30 page reconciliation (P52 PASS):
  1 head (main), 0 tags; head advanced 628710e -> 95ca077 (section 30
  counterfactual intervention: Mamba LTV ablated into LTI, +0.02 gap
  attribution confirmed under control). All 145 files in
  research/sgc_validation/ intact. The 7-file diff of 95ca077 is entirely
  OUTSIDE the validation directory (CHANGELOG.md, MANIFEST.sha256,
  docs/LTV_ABLATION_*.md/.json, scripts/ltv_ablation_*.py): zero namespace
  conflict, no deletion, no force. The 10 claims in the full repository-page
  abstract were machine-classified: 8 REGISTERED_EXTERNAL, 1 ISOLATED_BY_P5,
  1 VERIFIED_METADATA; all content_verified=false, offset_allowed=false
  (page contains README only, report bodies not retrieved). Section 30's own
  "no surpass claim, no offsetting against axes T-Z / sections 28-29" is
  aligned with our P5.
- E161 clean-checkout reproducible build (P50 PASS): moved the local
  libsgc_fast.so away, rebuilt using ONLY sgc_fast.cpp + build_fast.sh from
  the repo; rebuilt .so sha is BITWISE IDENTICAL to the original (g++ 11.4,
  same -O3 -ffp-contract=off -fPIC -shared flags). .so is in neither the
  manifest nor the git tree. Post-rebuild equivalence recheck: 3 configs
  (layered_i2 / random, gate+s0 covered) - state bitwise identical, energy
  bitwise identical, output diff <= 1.9e-6. Delivery is self-contained;
  the platform artifact is endorsed via the git tree's source files (E146).
- E162 task-level equivalence + task-level speedup (P51 PASS): promoted
  "identical capability" from operator level (C65) to task level. Reused the
  registered long-chapter task (run_lab11 make_task / common_features /
  fit_head), spectral features via the IIR view; ONE frozen closed-form ridge
  head fitted on the numpy arm at L=512 and shared by both arms (not fitted
  per arm, so implementation differences cannot be hidden). 3 lengths
  (512/4096/16384) x 3 seeds = 9 cells: EM bitwise identical 9/9,
  correctness vectors identical 9/9, frozen-head logits max diff 2.38e-7,
  paired diff (cpp-numpy) = 0.0 with CI95 [0,0], win frac 0.0.
  Feature-generation speedup 2.8x-3.9x per cell, ~3.1x overall (>= 2x).
  Honest dilution note: pure-operator speedup is 3.1x-20x (E155) but the
  task-level number is ~3.1x because common_features (fft_pole_bank via
  pocketfft / local_conv) are outside the C++ backend and should NOT be
  rewritten. "Free" still holds at task level, but operator multiples must
  not be quoted as end-to-end multiples.
  Criteria fix: L11.win_frac hardcodes a 64-window block (sized for the
  262144-length 64 eval windows) and reshape-fails on 9 cells; replaced by
  an adaptive block (same as judge_realtrain). This criterion only requires
  paired diff == 0, not a win threshold. No reading changed.
  No rerun of the E11 128k+ advantage result, no new quality claim (P5).
- Evidence map v25: 70 claims, C8 (real-train reproduction) remains only
  OPEN. INDEX.md synced to 27 reports; manifest .cpp suffix rule unchanged.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local numpy
mechanism study; it does not change the real-machine P1-P5 contract.