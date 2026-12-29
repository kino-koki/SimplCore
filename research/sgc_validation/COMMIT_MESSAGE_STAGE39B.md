research(sgc): restore overwritten results38_bench.json reading and sync manifest

Stage-39 sub-round D ran bench38.py 3 times for repeatability; the last run
overwrote the local results38_bench.json while the remote still held the
version referenced by the stage-38 report, so the post-push full audit
found exactly 1 hash mismatch. Restored the original bytes from the remote
git tree and recomputed the manifest. The 3 repeat readings are fully
registered in results39.json E193 (do not delete or hide); no capability
reading changed, no report rewritten. This is the 4th measurement-protocol
fix in the series (CPU load / dlopen path cache / ru_maxrss baseline /
local artifact overwrite). DELIVERY_CHECK.json carries the full note.
