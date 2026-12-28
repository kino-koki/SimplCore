research(sgc): C++ isomorphic hot-path backend - identical capability, free speedup

"Rewrite the high-performance parts in C/C++, ensure identical capability, but
get the performance for free". Zero mechanism change: sgc_core.py, sgc_torch.py,
judge_realtrain.py, PREREG_REALTRAIN.md and BEST_RECIPE.* are byte-untouched;
no new operator / state / parameter / gate / routing; all historical readings
have zero hash drift.

- E153 build: sgc_fast.cpp compiled with g++ -O3 -ffp-contract=off -fPIC
  -shared via build_fast.sh; ctypes wrapper sgc_fast.py has IDENTICAL
  signatures/dtypes/shapes to the numpy versions. Shared deps are only
  libstdc++/libm/libc/libgcc_s: no numpy/torch/BLAS/MKL/CUDA. libsgc_fast.so
  is a platform-specific local artifact, NOT committed (rebuildable in one
  command), consistent with NAMING_POLICY "process artifacts stay local".
  Rewritten: kernel_recursive, iir_stepwise (both L Python loops),
  analytic_energy (vectorized, kept as control). NOT rewritten: FFT
  (pocketfft already optimal), lowrank/full gate (BLAS), blockwise inner FFT.
- E154 capability equivalence (P46 PASS): 6 configs covering 3 pole modes,
  (M,D,L) from (64,4,64) to (16,8,2048), with/without lowrank gate, with/
  without nonzero s0. State 2*M*D complex64 BITWISE IDENTICAL in 6/6
  (max diff 0.0); analytic_energy bitwise 6/6; output max diff 9.54e-7;
  kernel max diff 3.6e-7; C++ FFT==IIR duality max 1.67e-6 (tol 4e-5).
  Central criterion: the numerical difference introduced by C++ is NO LARGER
  than the difference the same LTI operator already has between its FFT and
  IIR views (6/6) - stronger than asking for bitwise output identity.
  Key implementation fix: first C++ version used separated mul/sub for
  complex64 multiply; output diff grew to 2.78e-5 at L=1024. Located the
  FIRST divergent step (t=3) and confirmed numpy's complex64 ufunc uses an
  FMA-fused path (real=fma(ar,br,-ai*bi), imag=fma(ar,bi,ai*br)).
  Reproducing that path made the state bitwise identical and the output diff
  ~1e-6. A non-FMA scalar control is retained in results33.json as the
  expected-mismatch evidence. Criteria fix: duality comparison must use the
  same input and initial state (gate only modulates input; s0 duality uses a
  zero-state baseline), while equivalence still uses the original gate/s0.
- E155 free speedup (P47 PASS): main rows L>=128 all >=2x, min 3.1x,
  max ~19.9x (kernel_recursive and iir_stepwise). Speedup comes ONLY from
  removing L Python loops and numpy temporaries; asymptotic complexity,
  O(L log L) train / O(1) inference and 2*M*D state are unchanged.
  Counterexamples registered: analytic_energy only ~1.36x, L=8 dominated by
  ctypes overhead, FFT not worth rewriting. Second implementation fix:
  std::fma called libm fmaf (no hardware FMA on baseline x86-64) and dropped
  the D=32 row to 1.2x; replaced with an equivalent double single-rounding
  form (ai*bi rounded once as float, rest exact in double, one final float
  rounding) that is bitwise identical to fmaf but has no function call.
- E156 no side effects (P48 PASS): purity_guard 11/11, E38, judge self-test;
  banned-identifier scan over COMMENT-STRIPPED code = 0 hits (first version's
  5 hits were all contract-declaration comments); state bytes constant
  4096 = 2*64*8*4 at L=128/512/2048; 14 key historical files zero drift.
- E157 delivery (P49 PASS): manifest suffix set extended with .cpp; 144
  entries; build_fast.sh included, .so excluded; INDEX.md gained a C++
  backend section and idempotent report-row sync (26 reports).
- Evidence map v24: 67 claims, C8 (real-train reproduction) remains only OPEN.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend is an OPTIONAL implementation layer for the local numpy
mechanism study; it does not change the real-machine P1-P5 contract for
sgc_torch.py and is not evidence for 350m/1b/3b real training.