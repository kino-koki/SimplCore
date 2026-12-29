research(sgc): full-repo naming audit, POLE_BANK IIR operator optimization, single best-variant closeout

"Continue low-level operator optimization; check the whole repo for any
obvious letter+number iteration combos, fix them if present, pick the
genuinely best version." E213 PASS. All NEW files this round use semantic
names (zero iteration numbers); existing numbered assets stay read-only per
NAMING_POLICY.md section 3.3.

- E207 full-repo naming audit (P85 PASS): 2376 files, 323 distinct
  letter+number combos, classified against NAMING_POLICY section 1
  criterion ("an increasing serial AND removing it still points to the
  same duty") plus section 3.3 exemption:
    26 DOMAIN_SEMANTIC (parameter counts / versions / operator order:
    general-1b.yaml, tuan-2b.yaml, mamba2, qwen3 ...),
    157 HISTORICAL_READONLY (atlas/, docs/, paper/, artifacts/, repro/:
    R16-R84, V7-V72, v3-v11, round15-round26 ...),
    140 ACTIVE_OR_MIXED (needs per-group section-1 ruling; NOT a
    violation by itself).
  Machine approximation of "same directory + same duty after removing
  serial" gives 6 active parallel groups: 3 config parameter-scale
  families (domain semantic, legal), 2 verifier-entry / contract pairs
  with distinct duties, and EXACTLY ONE strict section-1 case:
    scripts/variable_delay_learnability.py vs _v2.py
  Fix without archaeology: v2 is the genuinely best version (W1-W5
  pass, README item 8 and docs/VARDELAY_LEARNABILITY_AUDIT.md cite its
  +0.3648 / 0.621x readings; v2 docstring states it repairs v1's Naive
  softmax().log() NaN and unequal kernel-count issues). v1 stays
  SUPERSEDED_EVIDENCE read-only per section 3.3 and "failed configs are
  not deleted or hidden". Selection is recorded in BEST_VARIANT.json
  (semantic name, single closeout), no deletion, no rename, no API
  change. Policy section 1 / 3 / 3.3 clauses verbatim-verified present.
  Verdict NO_NEW_VIOLATION, and this round's own 9 new files carry zero
  serials.
- E208 low-level operator optimization (P86 PASS): added the 6th C++
  export sgc_pole_bank_iir, IN PLACE in sgc_fast.cpp / sgc_fast.py
  (section 3.2 "improve the same file", not sgc_fast_v2.cpp).
  fft_pole_bank used 4x rfft + 4x irfft + (2L,D) complex128 temporaries
  to implement fixed real-pole bank POLE_BANK=(0,0.5,0.9,0.99).
  README section 1.1 already registers the same LTI operator's O(1)
  streaming view y[t]=r*y[t-1]+(1-r)*x[t], state 4*D independent of L.
  This is NOT a C++ DFT rewrite (the stage-37 E187 DO_NOT_REWRITE
  counterexample); it swaps in the operator's own IIR view, so E187 and
  this result do not offset each other.
  6 configs (L=512..262144, incl D=32): duality diff 4.77e-7..9.54e-7
  (registered FFT==IIR threshold 4e-5), rho=0 branch bitwise identical,
  diff does not grow linearly with L (saturating). ABI: C++ decl 6 args
  == ctypes argtypes 6, restype c_int, 6 exports total.
- E209 independent clean-child wall clock (P87 PASS, ABBA x5):
  7.99x..24.71x, median 12.42x, full-range >=2x. Gain comes from
  removing 4 rfft + 4 irfft and the large temporaries; asymptotic
  O(L*P*D) unchanged, only constant and memory. D=32 cell (8-9x)
  registered as counterexample cell; single-cell multiples not quoted
  as end-to-end speedups.
- E210 task-level capability (P88 PASS): all three call sites PLUS
  POLE_BANK on the C++/IIR path; frozen ridge head fitted once on the
  numpy reference arm and shared. 15 cells (5 lengths x 3 seeds): EM
  BITWISE IDENTICAL, correctness vectors identical, max logits diff
  7.15e-7, max feature diff 5.96e-7. Features are not bitwise identical
  (registered duality last-bit diff), no threshold relaxed.
- E211 best-variant closeout (P89 PASS): BEST_VARIANT.json/.md picks one
  best per group (mixer main name sgc; condition-2 diagnostic v2;
  pole_bank_iir; sgc_fast.cpp 6 exports; semantic names for new files),
  each with registered evidence, no deletion / rename / API change.
- E212 regression P90: 4 compile configs green (pole_bank/kr/loc all
  checked), original .so bitwise restored, concurrent-vs-serial bitwise,
  purity_guard 11/11, E38, judge self-test, py_compile.
  Evidence map v33: 100 claims, C8 (real-train reproduction) remains
  only OPEN. INDEX.md synced with a semantic-name navigation section.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5
contract. Wall-clock readings are local CPU measurements, not
asymptotic-complexity or GPU-benefit claims.