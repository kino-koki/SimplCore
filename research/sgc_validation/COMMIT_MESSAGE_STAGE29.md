research(sgc): branch/zero-conflict inventory, ledger audit, judge gate, best recipe

Four refinement rounds before this single consolidated push, per the request to
"refine several more times then push", "inventory all cloud branches",
"ensure zero conflict", and "only the best/strongest one".

- E119 branch inventory + zero-conflict: cloud has exactly 1 head (main),
  0 tags, HEAD=main. Classification criteria fixed: by diff footprint, NOT by
  "research(sgc):" prefix (which misclassified cloud's own section-28/29
  Chinese commits as ours -> 75 false violations). Result: our 10 commits
  touch only research/sgc_validation/, 9 cloud-parallel commits touch
  CHANGELOG/MANIFEST/artifacts/docs/scripts, mixed=[], namespace_overlap=[],
  MANIFEST.sha256 vs MANIFEST.sha256.local independently named. P31 PASS.
- E120 evidence ledger: 46 claims, ids unique, C8 only OPEN, external
  evidence items not content-verified. P32 PASS.
- E121 judge total-verdict hard-FAIL gate: first end-to-end test of
  build_report's "P3 PASS but conditional FAIL" branch; inject P2 loss
  non-descent, P3 still PASS but report must NOT say "can upgrade to viable
  backbone". P33 PASS.
- E122 BEST_RECIPE single consolidation: 10 already-validated zero-side-effect
  items (mixer=sgc, LTI IIR untouched, M=64, layered_i2+analytic_l2,
  L_ref=4*CHAPTER, L_train=2*CHAPTER, theta>=32, constant state, stream path,
  F1-F7 hardened judge), each with source stage + evidence id. No new
  operator/state/params, no mixer suffix proliferation; follows
  NAMING_POLICY.md sections 3/4 "push only the existing best version". P34 PASS.
- E125 final zero-conflict recheck against the latest remote head; A files
  absent from remote tree, M files present, deletions=0, no --force.
- Evidence map v19: 50 claims, C8 (real-train reproduction) remains only OPEN.

Identity: kino-koki <1736306360@qq.com> for both author and committer.
Mechanism-only: synthetic frozen-mixer + closed-form ridge, isolated from
section 7 gates by P5. Real-machine A/B with P1-P5 judgement still required.