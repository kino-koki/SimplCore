research(sgc): more C++ hot paths - capability bitwise-identical, free speedup, new-problem sweep

"Continue testing, C++-ify more code, raise performance without lowering
capability, surface any new problems" - E183 PASS. Zero mechanism change:
kernel, judge_realtrain.py, PREREG_REALTRAIN.md, BEST_RECIPE.* and all
historical readings untouched. Delivered backend grows 3 -> 5 exports;
all six are implementation-layer translations of the SAME operators.

- E177 cloud inventory + adopt/reject list (P62 PASS): 1 head (main),
  0 tags, head a597930 (our stage-36 commit), 159 files in
  research/sgc_validation/. Delivered cpp exports:
  sgc_kernel_recursive / sgc_iir_stepwise / sgc_analytic_energy (stage 33)
  + sgc_kernel_weights / sgc_local_conv (stage 37). Two new exports,
  three rejected candidates removed from source and wrapper.
- New export 1, sgc_kernel_weights: C++-ifies ONLY the weight-generation
  layer of sgc_core.kernel (analytic closed-form kernel, contrast arm).
  w[l,m] = (float32)(exp(l*log(rho_m)) * cos(l*theta_m)), with double
  exp/log/cos and a single cast matching numpy's astype. k = w @ a is
  STILL done by BLAS. numpy allocates two (L,M) float64 temporaries, a
  float64 multiply and an astype copy to build w - measured at 62%-100%
  of kernel time. C++ writes float32 w in one pass. Because w is bitwise
  identical and sgemm is the same, kernel_analytic is BITWISE IDENTICAL
  to the numpy version (not "near bitwise").
- New export 2, sgc_local_conv: C++-ifies run_lab.local_conv's k=4 fixed
  short causal convolution, fusing 4 Python loops + 4 (L,D) temporaries
  into one traversal. Weights w[j]=0.5^j/sum and the accumulation order
  copy the numpy ufunc exactly => BITWISE IDENTICAL.
- E178 capability (P63 PASS): 5 configs (M=32/64, L=128..32768, three
  pole modes) + 9 task-level cells: kernel max diff 0.0, local_conv /
  common_features / analytic FFT view / task-level frozen-ridge EM all
  bitwise identical (EM 9/9, correctness vectors identical). The frozen
  head is fitted once on the numpy arm and shared, not refitted per arm.
  Criteria fix: initial rule demanded analytic-FFT vs IIR duality < 4e-5;
  measured 1e-4..4.6e-4 -> false FAIL. The analytic CLOSED-FORM kernel
  vs IIR recurrence gap is intrinsic to the operator (stage 1 already
  registered "kernel representation misalignment"), not introduced by C++.
  Correct rule: two arms' analytic view bitwise identical AND their
  duality errors to IIR identical. No reading changed.
- E179 three REJECTED candidates, fully logged, NOT delivered (P64 PASS):
  (1) sgc_block_matrices (_block_matrices complex128 exp/log): bitwise
      identical but 0.8-0.9x - ctypes + 6 plane allocations exceed gain;
  (2) sgc_sigmoid / gate fusion: numpy SIMD expf faster, libm expf differs
      in last bits from numpy ufunc => non-bitwise and 0.32-0.71x;
  (3) FIRST version of kernel_analytic also moved BLAS matmul into a C++
      triple loop: small-D gains but D=32 gave 0.53x (sgemm SIMD/cache
      blocking beats naive loop) and non-bitwise => replaced by the
      weight-layer-only design above.
  Source excerpts, measured readings, and mechanical residual_symbols=[]
  check are in results37.json E179 (failed configs not deleted).
- E180 performance (P65 PASS), measured in an INDEPENDENT clean child
  process bench37.py with interleaved ABBA x5 rounds, readings landed in
  results37_bench.json:
    L=2048/8192/32768 x D=8/32, kernel 2.02x-2.17x (median 2.10x),
    local_conv 1.08x-1.84x, analytic FFT path 1.20x-1.87x,
    common_features 1.02x-1.06x. All kernel cells >=1.5x and median
    >=2x; local_conv all cells >=1.0x; combined paths >=0.95x.
  NEW PROBLEM FOUND AND FIXED: inside the complete run, E180 followed
  E178's heavy computation and shared-CPU load / allocator / cache
  contamination made the same config read 0.83x (false negative); a clean
  process with identical protocol gives 2.02x. Performance readings were
  moved to an independent child process and the contamination observation
  is registered in E180 (not deleted). Operator multiples are NOT quoted
  as end-to-end multiples: common_features is only ~1.02x because
  fft_pole_bank (pocketfft) dominates.
- E181 new-problem sweep (P66 PASS): 9 boundary input classes (L=0,
  k=1/8, non-contiguous, NaN, Inf, rho=0 theta=0, large L) - both arms
  coherent, incoherent=[]. Two criteria fixes: rho=0 makes log(0)=-inf
  so w contains NaN and np.abs(u-v).max() propagates NaN into a false
  mismatch (NaN positions are in fact bitwise identical); empty arrays
  have no max identity. Both now use array_equal(equal_nan=True) first
  with nanmax fallback. ThreadPool 8 workers x 24 tasks:
  concurrent_vs_serial_bitwise=True. Four compile configs
  (-O3 -std=c++11, -O3 -std=c++20, -O0, -Os) all green, original .so
  restored bitwise. Long range L=32768: kernel and local_conv bitwise
  identical. Regression: py_compile, purity_guard 11/11, E38, judge
  self-test.
- Evidence map v29: 82 claims, C8 (real-train reproduction) remains
  only OPEN. INDEX.md idempotently synced.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5 contract.
Wall-clock speedups are local CPU measurements, not asymptotic-complexity
or GPU-benefit claims.