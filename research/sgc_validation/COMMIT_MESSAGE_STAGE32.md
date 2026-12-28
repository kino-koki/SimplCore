research(sgc): trust root, contract coverage, reverse refs, realtrain checklist

"Continue refining" - four previously untouched, mechanically falsifiable
gaps. Zero mechanism change: judge_realtrain.py, PREREG_REALTRAIN.md and
BEST_RECIPE are all byte-unchanged; no historical reading touched.

- E145 cloud inventory: 1 head (main), 0 tags, head 64c78df unchanged,
  133 files in research/sgc_validation/, zero namespace conflict.
- E146 trust-root formalization (P41 PASS): defined the remote head's git
  commit tree as the single trust root (platform object layer, not a
  self-declaration inside any file). One `git cat-file --batch` reads all 133
  blobs (~3s instead of 133 subprocesses); 133/133 byte-identical, diff=[].
  Endorsement graph: MANIFEST endorses every delivery file except itself,
  DELIVERY_CHECK endorses the manifest's own sha, INDEX only navigates, tree
  endorses all. Criteria fix: initial version treated ANY directed cycle as
  circular reasoning -> cycles=1, P41 FAIL. The only cycle is the intentional
  MANIFEST <-> DELIVERY_CHECK mutual endorsement, and both nodes are directly
  endorsed by the external root, so it is NOT "A proves A". Correct rule:
  no self-reference + root reaches all files + every cycle node root-endorsed.
  Self-reference (D1) does not recur.
- E147 PREREG P1-P5 <-> judge machine-check coverage (P42 PASS):
  CONTRACT_COVERAGE.md generated from the REAL check_p1_p4() output.
  7 machine checks: P1_A/B_state_recorded, P2_A/B_loss_descent,
  P4_state_fp32, P4_step_forward_duality, P4_no_freq_eviction; P3 via
  judge_p3()/paired_bootstrap()/window_wins(); P5 via build_report() text.
  Criteria fix: "contract 13/13" from run_lab27 is 13 BOUNDARY INPUT CASES,
  not 13 check names; mixing them gave a false P42 FAIL.
  Text-only items explicitly listed as a real-machine TODO (purity_guard
  C1-C6, init_state full state dict, step covers forward, 3 seeds finished,
  grad_clip=1.0, L=512/2048 dual-length error, bf16 state degradation, P5
  anti-offsetting). The judge does NOT pretend to cover them.
- E148 reverse reference integrity (P43 PASS): 25 stage reports scanned for
  results*.json / E-id / C-id references; known E-ids harvested mechanically
  from results*.json keys, C-ids from evidence map v22. Orphans all 0.
  Complements E132 (which only checked readings -> traceability).
- E149 BEST_RECIPE realtrain coverage tags (P44 PASS): 4 STATIC,
  3 SYNTHETIC_ONLY (M / L_ref / L_train - never tested in real-train regime),
  1 CONDITION (theta>=32), 2 MACHINE; plus 7 real-machine fields to record
  (purity_guard rerun, init_state/step duality, theta and collision counts,
  dual-length state_dtype/error, grad_clip and 3-seed evidence,
  analytic_params/param-align, A/B JSON into the judge). Recipe unchanged.
- E150 index coverage (P45 PASS): all 133 remote files locatable via
  MANIFEST / DELIVERY_CHECK / INDEX; roles = 48 source, 44 readout/config,
  38 docs/reports, 2 manifests, 1 script. INDEX gained a role-distribution
  section and an idempotent sync that keeps the report count (now 25) and
  references accurate, so the single entry point stays honest.
- Evidence map v23: 64 claims, C8 (real-train reproduction) remains only OPEN.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test,
  contract 13/13 boundary-case audit.

Identity: kino-koki <1736306360@qq.com> (author and committer).
Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Cloud external lines not content-verified.