research(sgc): C++ rewrite of two more hot modules - kernel cache and selective scan, measured faster

"Keep optimizing; rewrite more modules that urgently need a performance
fix in C/C++, and measure to confirm it is genuinely stronger than before."
E220 PASS. All NEW files this round use semantic names (zero letter+number
iteration serials); sgc_fast.cpp / sgc_fast.py are edited IN PLACE
(NAMING_POLICY.md section 3.2), no v2 copies.

Candidate selection came from measurement, not guesswork (cProfile +
per-module wall clock, D=32, M=64):
  run_lab11.sgc_kernels       6.07 s/call (Lmax=262144 Python loops,
                              complex64 small-array ops) => largest
                              remaining single hotspot
  run_lab11.selective_forward 0.0034 s @L=1000 (numba njit fastmath,
                              Mamba comparison arm LTV recurrence)
  fft_cached                  0.0023 s (pocketfft, stage-37 E187
                              DO_NOT_REWRITE registered)
  fit_head                    BLAS solve (stage-37 "do not rewrite BLAS")
  make_task                   numpy Generator RNG sequence cannot be
                              reproduced bitwise across languages
=> two new C++ exports (8 total), both implementation-layer translations
   of the SAME operators, no new operator/state/parameter/gate/routing.

- E214 compliance + ABI (P91 PASS): 6 new files, zero serials; all 8
  exports have C++ decl arity == ctypes argtypes and restype c_int;
  NAMING_POLICY section 1/3/3.3 clauses verbatim-verified present;
  no sgc_fast_v2.cpp/.py copies.
- E215 equivalence (P92 PASS):
  * sgc_kernel_cache: 3 configs (L=4096/65536/262144) three-group
    duality diff <=2.98e-7 (registered FFT==IIR duality threshold 4e-5),
    'all' group BITWISE IDENTICAL to the single-group export.
  * sgc_selective_scan: 4 configs (L=512..65536) max diff 7.45e-9 vs
    the numba fastmath version.
  * Extracted the shared helper kernel_into so the single-group export
    and the three-group cache share exactly the same float path
    (make_p / cmul / pairwise_real); single-group readings unchanged.
  Not-rewritten list registered honestly (pocketfft / BLAS / RNG task
  generation); this round does not touch any DFT.
- E216 independent clean-child wall clock (P93 PASS, ABBA x5):
  kernel_cache 4.13x..6.12x, median 5.44x, all >=2x and median >=3x;
  selective_scan 1.11x..1.21x, median 1.18x, all >=1x (conservative
  comparison-arm criterion). negative_cells=[], but the very
  conservative cross ratio worst_case_ratio=min(A)/max(B) has 2 cells
  <1 (0.92, 0.82), registered as thin-speedup counterexample cells.
  Max duality diff 2.98e-7 / 7.45e-9, zero out-of-threshold cells.
  Gain comes from eliminating 262144 Python loops + per-iteration
  complex64 small-array allocations (kernel_cache), and from a direct
  C++ double-state recurrence replacing numba dispatch (selective_scan).
  Asymptotic complexity unchanged, only constant and memory; single-cell
  multiples are NOT quoted as end-to-end speedups.
- E217 task-level capability (P94 PASS): the two comparison arms have
  different feature widths (SGC 3D spectral kernels vs Mamba 1D
  readout), so each fits ONE frozen closed-form ridge head on the
  numpy/numba reference arm and shares it across both versions.
  3 lengths x 3 seeds = 9 cells x 2 modules: EM and correctness vectors
  BITWISE IDENTICAL on both arms, max logits diff 4.77e-7 (<4e-5).
  Features are not bitwise identical (registered duality last-bit diff),
  no threshold relaxed.
- E218 best-variant closeout (P95 PASS): BEST_VARIANT.json edited IN
  PLACE with 2 new picks (7 groups total), each backed by this round's
  measured readings; idempotent (repeat runs refresh evidence rather
  than appending duplicates); no deletion, no rename, no API change.
- E219 regression P96: 4 compile configs green (pole_bank / kr / kc /
  loc all checked), original .so bitwise restored, concurrent-vs-serial
  bitwise, purity_guard 11/11, E38, judge self-test, py_compile.
  Evidence map v34: 103 claims, C8 (real-train reproduction) remains
  only OPEN. INDEX.md synced with a semantic-name navigation section.

Parallel cloud commits during this round: 6eca8b4 (section 33 scaling
law), ed99b6e (axis AF), b2bf16b (fused IIR decoder patch), c364ea4
(unified SGC streaming core), cabcafa (concurrent streaming serving
loop). Their diffs are ALL outside research/sgc_validation/, validation
dir stays 193 files, zero conflict.
scripts/sgc_stream_core.py and scripts/sgc_concurrent_serving.py concern
the same low-level operator theme but are registered as
EXTERNAL_EVIDENCE: content not retrieved, no offsetting against our
synthetic regime/readings. Push based on latest head cabcafa, no force,
no overwrite.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5
contract. Wall-clock readings are local CPU measurements, not
asymptotic-complexity or GPU-benefit claims; main verdict DENIED is
not revoked.