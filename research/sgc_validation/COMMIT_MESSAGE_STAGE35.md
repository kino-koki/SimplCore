research(sgc): page numeric audit, compile robustness, ledger closure, snapshot freshness

"Continue refining" - four previously untouched, mechanically falsifiable
gaps. Zero mechanism change: kernel, judge_realtrain.py,
PREREG_REALTRAIN.md, BEST_RECIPE.* and all historical readings are
byte-untouched.

- E165 latest cloud inventory + full-page abstract numeric audit v3
  (P53 PASS): 1 head (main), 0 tags, head 2238662 unchanged, 149 files in
  research/sgc_validation/. 20 arithmetic checks over the full page abstract
  in this turn: 14 verified, 2 rounding (-0.0335 vs -0.0336, 0.027 vs
  +0.0272), 1 unit_note (2*64*1024*4=524288 B = 512 KiB; the page's
  "approx 524 KiB" is a decimal number with a binary unit name), 3 isolated
  (section-30 ablation / axis-Z CI contains point value, ablation diff
  self-consistency). Highlights: 1-0.0931/0.6565=0.8582 (85.8% narrowing),
  1-0.0215/0.6565=0.9672 (96.7%), 1-1.08/2.13=0.4930, 85.3/21.4=3.986
  (=> per-token ~O(L), total O(L^2)), 109.9/108.7=1.011, 14=5+5+4.
  3 SKIP: FIRST_FULL_GATE_TABLE body, docs/LTV_ABLATION_*.json bodies
  (page contains README only), 224/224 and 345/345 underlying lists.
  Criteria fix: initial version reused E160's "all diff outside validation
  dir", but the current head is OUR stage-34 commit whose 7 diffs are
  inside by design -> false FAIL. Correct rule: each line has a single
  landing zone (our head all inside, cloud 95ca077 all outside). All 20
  arithmetic rows and 3 SKIPs unchanged. Isolated rows are arithmetic
  self-consistency only, no report-body verification, no offsetting.
- E166 compile robustness (P54 PASS): compiled -O0/-O1/-O2/-O3/-Os (all
  with -ffp-contract=off -fPIC -shared), each checked with 3 equivalence
  configs (gate/s0/two pole modes): state bitwise identical, energy bitwise
  identical, output diff < 4e-5 in all 5 levels. The 5 levels produce 5
  DISTINCT .so sha256 values. So E161's "bitwise reproducible build" is
  scoped to SAME compiler + SAME flags: what reproduces is CAPABILITY, not
  binary bytes across optimization levels. Registered as C72
  BOUNDARY_REGISTERED; no claim of cross-platform/cross-compiler identity.
  Original .so restored byte-identically and module reloaded.
- E167 evidence-ledger closure (P55 PASS): found 7 historical claims
  (C1-C7) MISSING the status field - a field-completeness defect, not a
  wrong conclusion. Added only the machine-readable status (and provenance),
  leaving claim text / evidence / regime / seeds / ci untouched; emitted
  EVIDENCE_MAP_V26.json. All 70 claims: id unique, 11 status values all in
  the historical whitelist (no silent normalization of legacy values), C8
  only OPEN, 4 EXTERNAL_EVIDENCE entries not content-verified, no
  "real-train-regime surpass" overclaims. Two criteria fixes: regex
  alternation leftmost-first truncated MANIFEST.sha256 into a fake
  MANIFEST.sh (long suffixes first now); evidence references split into
  local delivery files vs cloud docs/ external documents (5 of them, e.g.
  ALL_GATES_UNIFIED.md, SEMANTIC_ASSOC_AUDIT.md), the latter isolated by P5
  as external_ref SKIP rather than counted as missing. Local missing = 0.
- E168 delivery snapshot freshness (P56 PASS): DELIVERY_CHECK.json's
  remote_head/as_of_head are stale (fe3e963 / 64c78df) and
  manifest_entries_final is 144; marked historical_snapshot=true with an
  explicit note that P39 / 126-126 belong to that historical regime, and
  old fields are NOT backfilled (avoids the write loop). Added
  HEAD_SNAPSHOT.json generated mechanically from the current git tree:
  head, file counts, dual-track endorsement chain, identical count.
  Classification fix + accounting identity precision: DELIVERY_CHECK /
  INDEX / MANIFEST are pending-M files changed during this run (remote old,
  local new is expected), and the manifest contains 4 new-A files not yet
  in the remote tree; mixing them into a "149/149" denominator gave a false
  FAIL. Same mechanical split as E141/E146: 146 stable files all identical,
  3 pending_M, 4 new_A, manifest excludes itself in the identity. Full
  re-verification happens after push.
- Evidence map v27: 74 claims, C8 (real-train reproduction) remains only
  OPEN. INDEX.md idempotently synced to 28 reports.
- Regression: py_compile, purity_guard 11/11, E38, judge self-test.

Identity: kino-koki <1736306360@qq.com> (author and committer).
The C++ backend remains an OPTIONAL implementation layer for the local
numpy mechanism study; it does not change the real-machine P1-P5 contract.
Cloud section-30 and all page conclusions stay in the external-evidence
layer, report bodies not content-verified.