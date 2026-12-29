research(sgc): six-round iteration - section-32 reconciliation, C ABI contract, compile matrix, true concurrency, reference integrity, hotspot profile

"Continue iterating, maximum calls per round" - six consecutive sub-rounds,
each a previously untouched falsifiable dimension. E206 PASS.
sgc_fast.cpp and sgc_fast.py are BYTE-UNCHANGED this round (pure probe);
no delivery file overwritten; no change to kernel, judge_realtrain.py,
PREREG_REALTRAIN.md, BEST_RECIPE.* or any historical reading.

- E198 cloud section 32 (P78 PASS): cloud pushed 69cede9 ("LTV dose moved
  back to the SGC side - parity / extrapolatable / stable reproduction,
  true-equal-compute negative result registered honestly": +0.0703
  CI [+0.0508,+0.0899], 21/108, wall_ratio 0.9946, DENIED not revoked).
  All 12 diffs OUTSIDE research/sgc_validation/ (docs/SGC_DOSE_*,
  scripts/*_dose_*, CHANGELOG, MANIFEST); 179 validation files intact,
  1 head / 0 tags. 8 arithmetic checks from the commit message are
  self-consistent (all isolated): 1172/944-1=24.2% extra compute, main
  lambda=0.75 CI width 0.0405 crossing 0, diagnostic round 1 width
  0.0377 crossing 0, round 2 CI lower bound >0, two-round win windows
  71/108, length 128->512 drop 0.0291, steps 400->1172 narrowing
  0.3421, self-check + guard tests total 129 items. Registered as C92
  EXTERNAL_EVIDENCE; docs/SGC_DOSE_*.json bodies not retrieved => no
  content verification, no offsetting against sections 28-31, the
  turnaround-condition closure, or our synthetic regime.
- E199 C-layer error contract (P79 PASS), one real ABI boundary found:
  First DIRECT ctypes calls to the C exports (bypassing the wrapper).
  normal (L=8,D=1,M=8) rc=0 and writes output; L=0 rc=0 no write;
  D=0 / M=0 / L=-1 / D=-1 / M=-1 all rc=-1 no write; 12 NULL-input
  probes across 5 exports all rc=-1 no write; L=INT_MAX with an
  8-float output buffer SEGFAULTS (exit -11).
  New finding C_ABI_TRUSTS_CALLER_BUFFER: the C++ exports validate only
  L>=0 / D>0 / M>0 and non-NULL pointers; they cannot know the caller's
  buffer size, so a legal dimension plus an undersized buffer writes out
  of bounds. This is NOT a wrapper defect - sgc_fast.py:iir_stepwise
  always allocates (L,D) output and (M,D) state from x.shape, so the
  normal path can never trigger it. Decision BOUNDARY_REGISTERED: no
  C++ source change, no wrapper change; every potentially-overflowing
  probe runs in an isolated child process abi40_child.py (the first
  in-process probe did crash once, then full isolation).
  Criteria fix: initial rule demanded normal AND L=0 both "do not write
  output" - a criterion-dimension error causing false FAIL; normal calls
  should write output. Criterion changed, readings unchanged.
- E200 20-cell compile matrix (P80 PASS): 5 optimization levels
  (-O0/-O1/-O2/-O3/-Os) x 4 standards (c++11/14/17/20). 20/20 all
  green on kernel_recursive duality, kernel_analytic bitwise,
  local_conv bitwise and IIR state bitwise. Exactly 5 distinct .so
  shas: 1 per optimization level, 5 per standard => machine code is
  decided entirely by optimization level, C++ standard changes no byte
  (source uses no post-C++11 features). Original .so restored bitwise.
  Generalizes stage-36/37 single-axis robustness into a full matrix.
- E201 true concurrency (P81 PASS): 8 workers x 32 tasks simultaneously
  calling 5 different exports with 32 distinct shapes (L in
  {32,64,128,256} x D in {1,2,4,8}): concurrent-vs-serial BITWISE
  IDENTICAL (mismatches=[]), capability checks against numpy 32/32,
  5-round deterministic. Small tasks: concurrent 0.030s > serial
  0.017s (thread overhead) registered honestly; the value of concurrency
  here is zero crosstalk, not small-task speedup.
- E202 delivery-wide reference integrity (P82 PASS): 41 INDEX links,
  zero dead links; 32 reports with 146 distinct file references (130
  local, 16 absent). All 16 absent references have a legitimate
  classification: 15 external (cloud / repo-root / real-machine paths,
  including MANIFEST.sha256 cloud-root manifest, P5 no verification)
  and 1 self-describing false reference (MANIFEST.sh, stage-35
  registered regex-truncation example) => zero real dead links.
  Evidence map v31: 91 claims, unique ids, all fields present, 37
  evidence refs all exist, C8 only OPEN, 10 statuses in the historical
  whitelist. MANIFEST: 181 entries, self-excluded, all exist, hashes
  consistent.
  Regex fix: putting the long suffix sha256 first makes MANIFEST.sha256
  (real external ref) and MANIFEST.sh (self-describing false ref) match
  separately instead of truncating each other.
  Criteria fix (same as stage-35 "manifest excludes itself from the
  identity"): the active round script run_lab40.py is edited between
  runs, so its manifest hash is the previous round's snapshot; E202 hash
  verification excludes it, with final consistency backed by the
  pre-push recompute + post-push full audit.
- E203 cProfile remaining hotspots (P83 PASS): L=16384,D=8, 6 repeats.
  numpy arm 886,871 function calls / 2.099s (iir_stepwise 1.977s,
  98,304 np.sum calls); fully-adopted arm 877 calls / 0.238s
  (fft_pole_bank 0.108s, _raw_fft 0.076s, C++ iir_stepwise wrapper
  0.120s). Call count drops 1011x. All remaining time is in pocketfft
  and ctypes wrapper overhead; "no FFT rewrite (pocketfft already
  optimal)" is a stage-33 registered counterexample => mechanical
  decision NO_NEW_FREE_HOTSPOT. Profiled seconds are NOT quoted as
  wall-clock speedups.
- E204 regression P84: 4 compile configs green, original .so bitwise
  restored, concurrent-vs-serial bitwise, purity_guard 11/11, E38,
  judge self-test, py_compile.
  Evidence map v32: 97 claims, C8 (real-train reproduction) remains
  only OPEN. INDEX.md synced.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5
contract. Wall-clock and profile readings are local CPU measurements,
not asymptotic-complexity or GPU-benefit claims.