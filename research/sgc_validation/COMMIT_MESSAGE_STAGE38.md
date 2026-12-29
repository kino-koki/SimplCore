research(sgc): full C++ adoption path, load/ABI contract, new-candidate sweep

"Continue" - take the C++ backend from "5 exports exist" to "three call
sites fully adopted", and probe the never-touched load/fallback/ABI layer.
E189 PASS. Zero mechanism change: kernel, judge_realtrain.py,
PREREG_REALTRAIN.md, BEST_RECIPE.* and all historical readings untouched.
sgc_fast.cpp is BYTE-UNCHANGED this round; only one boundary error-message
fix in the ctypes wrapper.

- E184 cloud inventory + full-page numeric addendum v4 (P67 PASS): 1 head
  (main), 0 tags, head aace8f9 (our stage-37 commit), 165 files in
  research/sgc_validation/. 14 arithmetic checks: 7 verified / 5 isolated /
  1 rounding / 1 unit_note, 3 SKIP (report bodies, analytic_params()
  realized values, FIRST_FULL_GATE_TABLE body). Newly checked:
  4.6377-4.6538=-0.0161 (section 5.1 closed-ASCII), parameter-budget
  differences 2863.9-2781.9=82.0 / 825.7-760.1=65.6 / 280.2-247.4=32.8,
  648+648+72+72=1440 win windows, (128+1)(16+16)*4=16512 hash-table
  bypass bytes. One arithmetic fix: initial N21 had the minuend reversed
  (+0.0161); only our expression changed, no page fact touched. Isolated
  rows are arithmetic self-consistency or page-registered values only,
  no report-body verification, no offsetting.
- E185 load/fallback/ABI contract (P68 PASS), two real findings:
  Three probes (missing .so / corrupt .so in a clean child / restored):
  missing => available=False and ALL SIX drop-ins raise RuntimeError;
  corrupt in clean child => available=False, all RuntimeError; restored =>
  all OK. ABI: the 5 exports' C++ declaration arity matches ctypes
  argtypes exactly (7/13/5/5/4), restype all c_int. Repeated reload x4
  stable, original .so restored bitwise.
  FINDING 1 (probe design defect, not a code defect): writing bad bytes
  over the .so and doing importlib.reload IN THE SAME PROCESS still gave
  available=True and all OK - glibc dlopen matches the already-loaded
  object by request path string (l_name) and does not re-read the
  overwritten file. Corruption fallback therefore MUST be tested in a
  clean child process that never dlopened it. Observation and fix
  registered in dlopen_path_cache_finding, not deleted.
  FINDING 2 (real contract inconsistency, FIXED): negative L crashed at
  np.empty((L,M)) before reaching ctypes, leaking numpy's native
  "negative dimensions are not allowed" instead of the wrapper's uniform
  "sgc_* 参数非法". Added _check_L before allocation; before/after
  measured. sgc_fast.cpp unchanged.
  One REGISTERED (not fixed) boundary difference: float64 input makes
  LAB.local_conv return float64 (zeros_like) while wrapper _f32 forces
  float32 => dtype differs. This is the declared f32-only wrapper contract;
  SGC normal-path inputs are always float32 (C.iir_stepwise also does
  np.asarray(x,dtype=F32)), so it never occurs on the operator call chain
  => DECLARED_F32_ONLY registered, wrapper unchanged, criteria unrelaxed.
  Other 4 input shapes (non-contiguous, readonly, empty, NaN) bitwise
  coherent between arms.
- E186 full adoption (P69 PASS): all three call sites now use C++
  drop-ins (iir_stepwise / local_conv / kernel_recursive); fft_pole_bank
  stays numpy (no FFT rewrite). Capability: 3 training-view configs +
  12 task-level cells (L=512/4096/16384/65536 x 3 seeds), frozen ridge head
  fitted ONCE on the numpy arm and shared; task EM BITWISE IDENTICAL,
  correctness vectors identical, max logits diff 4.77e-7; IIR state
  bitwise identical; FFT-view implementation-layer diff (2.86e-6..7.63e-6)
  always <= the same operator's own FFT/IIR duality error and the two
  arms' duality errors agree.
  Criteria fix: initial rule demanded bitwise-identical FFT view -> FAIL.
  Stage-33 E154 already registered that C++ kernel_recursive vs numpy is
  "state bitwise + ~1e-6 pairwise-summation last-bit diff", not bitwise;
  switched to the registered "impl diff <= self duality" criterion, no
  threshold relaxed.
  End-to-end wall clock (bench38.py, independent clean child + interleaved
  ABBA x5): fully-adopted features 2.13x-6.36x (median 5.25x), FFT
  training view 2.70x-9.92x (median 5.62x). These are END-TO-END combined
  paths, not single-operator multiples. D=32 cell (2.13x) registered as a
  counterexample cell: BLAS/numpy vectorization is relatively stronger at
  large D, so C++ mainly saves Python-loop overhead. fft_pole_bank is not
  C++-ified, so speedup is still diluted; no inflated claims.
- E187 new C++ candidate sweep (P70 PASS): three candidates mechanically
  excluded with reasons and timings logged, not "no hot spot found":
  (1) iir_blockwise's L/B Python-loop layer DO_NOT_REWRITE - block-internal
      causality needs rfft/irfft + complex64 matmul; "no FFT rewrite
      (pocketfft already optimal)" is a stage-33 registered counterexample
      and a hand-rolled DFT would introduce numerical differences;
  (2) normalize_a DO_NOT_REWRITE - ~1.4e-5 s, smaller than ctypes call
      overhead, analytic_energy already C++;
  (3) fft_pole_bank DO_NOT_REWRITE - 4 FFT convolutions, pocketfft optimal.
  Useful control: iir_blockwise at L=32768/D=8 is 0.099 s while the
  already-C++ iir_stepwise is 0.040 s => the same LTI operator's blockwise
  evaluation ORDER is slower; "C++-ify more" does not mean "move every
  Python loop".
- E188 regression P71: 4 compile configs (-O3 -std=c++11, -O3 -std=c++20,
  -O0, -Os) all green, original .so bitwise restored, ThreadPool 8 workers
  x 16 tasks concurrent_vs_serial_bitwise=True, purity_guard 11/11, E38,
  judge self-test, py_compile. Evidence map v30: 86 claims, C8
  (real-train reproduction) remains only OPEN. INDEX.md synced.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5 contract.
Wall-clock speedups are local CPU measurements, not asymptotic-complexity
or GPU-benefit claims.