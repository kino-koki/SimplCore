research(sgc): multi-round iteration - extreme boundaries, 128k+ adoption, multiprocess, peak memory

"Continue iterating, use the maximum number of calls each round before
stopping" - five consecutive sub-rounds, each a previously untouched
falsifiable dimension. E197 PASS. sgc_fast.cpp and sgc_fast.py are
BYTE-UNCHANGED this round (pure probe). No change to kernel,
judge_realtrain.py, PREREG_REALTRAIN.md, BEST_RECIPE.* or any
historical reading.

- E190 cloud concurrency (P72 PASS): during the run the cloud pushed
  9be738a ("turnaround condition closure - stable turnaround needs
  >=0.0484 bpc, 2.36x above observed ceiling, DENIED not revoked").
  All 21 diffs are OUTSIDE research/sgc_validation/ (docs/TURNAROUND_*,
  scripts/*_probe.py, CHANGELOG, MANIFEST, README, deploy/ci/ci.yml):
  1 head / 0 tags, 171 validation files intact, zero overlap.
  Registered as C91 EXTERNAL_EVIDENCE; docs/TURNAROUND_*.json bodies
  not retrieved => content not verified, no offsetting against axes
  T-Z, sections 28-31 or our synthetic regime.
  Criteria fix: initial rule demanded head diff all INSIDE the
  validation dir (copied from "head is our own commit"), a false FAIL;
  changed to commit-line classification by diff landing + unchanged
  validation file count + zero namespace intersection.
- E191 sub-round A, extreme numeric/dimension boundaries (P73 PASS):
  25 classes, incoherent=[]. rho = 0 / 0.5 / 0.999 / 0.999999 /
  1-1e-7; theta = 0 / 1e-8 / pi / 3.1415926 / +-1e6; minimal M,D
  (1,1)(2,1)(1,4)(3,2) for both closed-form and recursive kernels;
  NaN/Inf inputs to local_conv; NaN injected into rho / theta / readout
  a. rho=0 makes log(0)=-inf so weights contain NaN and both arms'
  NaN positions are bitwise identical; theta=+-1e6 cos large-argument
  and rho->1 slow poles all bitwise aligned. No hidden capability crack.
- E192 sub-rounds B/C, 128k+ full adoption (P74 PASS): promoted stage-38
  full-adoption equivalence from L<=65536 to L=131072/262144.
  kernel_weights int64 byte accounting (nbytes == L*64*4) holds on
  both; IIR state bitwise identical with output diff 1.14e-5 (registered
  pairwise-summation last-bit diff); feature-path speedup 4.89x/3.95x,
  IIR alone 8.74x/8.89x. Task level 6 cells (3 seeds): EM BITWISE
  IDENTICAL, correctness vectors identical, max logits diff 4.77e-7,
  impl-layer diff <= same operator's own FFT/IIR duality error 6/6.
  Criteria fix: initial low-level probe built D=8 x while using a_i2
  (64,32), a broadcast error; switched to a's actual column count,
  matching L11.make_task.
  Registered honestly: full_fast_features is NOT bitwise identical to
  the numpy arm (IIR last-bit diff propagates through pack), but impl
  diff <= self duality and EM bitwise identical - stage-33 E154's
  registered criterion, no threshold relaxed. No extrapolation past
  L=262144.
- E193 sub-round D, multiprocess + performance repeatability (P75
  PASS): 6 independent processes that never dlopened the .so all green
  on available / kernel_recursive / local_conv / kernel_weights.
  bench38 repeated 3 times: fully-adopted features min 2.086-2.195x,
  median 5.070-5.291x, relative spread 5.1% / 4.3%; FFT-view median
  5.86-6.56x => performance readings reproducible, not one-off luck.
- E194 sub-rounds E/Eprime/E2/E3/E4/E5, peak memory and no-leak (P76
  PASS): cpp_kernel peak memory is 3.04x (L=4096) / 4.08x (L=32768)
  LOWER than numpy_kernel - exactly the gain from removing two (L,M)
  float64 temporaries + astype copy. "Free performance" also comes with
  "free memory". cpp_iir / cpp_loc peak delta 0, numpy loc has 92-116K
  temporaries.
  4000-round segmented saturation test: 500->1000->2000->4000 segment
  deltas 1536K -> 128K -> 0 -> 0, total +1664K one-time allocator arena
  expansion then saturated => no leak. Criterion changed from a single
  "delta <1024K" hard threshold to "segment deltas saturate", because
  allocator arena growth is not a leak - a criterion-dimension fix, not
  a relaxation.
  THIRD MEASUREMENT CONTAMINATION (most valuable methodology finding
  of this round): the in-lab -c child first produced base_K=609684
  with all delta_K=0 => false FAIL; routing through a bash middle layer
  still gave base_K=135492, delta=0. Diagnosis: after the lab finished
  the L=262144 heavy computation, ANY child it forks has its ru_maxrss
  baseline lifted so subsequent allocations cannot exceed the high
  water mark. Final fix: move the memory bench completely OUT of the
  lab process chain - bench39_mem.py is launched directly by bash,
  lands results39_mem.json, and the lab only reads it. base returns to
  ~17MB, numpy_kernel delta ~63.6MB, consistent across bash-direct,
  heavy-parent-via-bash, and standalone bench39_mem.py. Failed readings
  registered under "do not delete or hide".
  Same series, third instance: stage-37 CPU load contamination ->
  stage-38 dlopen path cache -> stage-39 ru_maxrss baseline. None were
  code defects, all were measurement-protocol defects; each time the
  protocol changed, not the conclusion.
- E195 regression P77: 4 compile configs (-O3 -std=c++11,
  -O3 -std=c++20, -O0, -Os) all green, original .so bitwise restored,
  ThreadPool 8 workers x 16 tasks concurrent_vs_serial_bitwise=True,
  purity_guard 11/11, E38, judge self-test, py_compile.
  Evidence map v31: 91 claims, C8 (real-train reproduction) remains
  only OPEN. INDEX.md synced.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5
contract. Wall-clock and memory readings are local CPU measurements,
not asymptotic-complexity or GPU-benefit claims.