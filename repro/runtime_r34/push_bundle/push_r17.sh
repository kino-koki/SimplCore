#!/usr/bin/env bash
# R17 推送脚本 —— 需要 short-lived fine-grained GH_TOKEN（仅该仓 Contents 写）。
# 严禁复用聊天里出现过的任何 PAT。推完立即在 GitHub Settings 撤销。
set -euo pipefail
: "${GH_TOKEN:?需要 short-lived fine-grained token（Contents: write, 短过期）}"
REPO="${REPO:-kino-koki/SimplCore}"
BRANCH="${BRANCH:-main}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

git clone --depth 1 --branch "$BRANCH" \
  "https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git" "$WORK/repo"
cd "$WORK/repo"

# ---- append-only 防重复（每个文档用自己的唯一 marker）----
for pair in "README.md:R17 独立复现" "SimplCore_Paper.md:附录 AA（R17 独立复现）" \
            "CHANGELOG.md:R17 独立复现"; do
  f="${pair%%:*}"; mk="${pair#*:}"
  if grep -qF "$mk" "$f"; then
    echo "ABORT: $f already has R17 marker (refuse duplicate append)"; exit 1
  fi
done
cat "$SRC/push_bundle/README_R17_追加节.md" >> README.md
cat "$SRC/push_bundle/SimplCore_Paper_R17_附录AA.md" >> SimplCore_Paper.md
cat "$SRC/push_bundle/CHANGELOG_R17_追加.md" >> CHANGELOG.md

# ---- 新增独立复现包（append-only，不动原有文件）----
mkdir -p repro/independent_r16/push_bundle
cp -r "$SRC/deps" repro/independent_r16/
cp "$SRC"/*.py "$SRC"/*.md "$SRC"/*.json repro/independent_r16/ 2>/dev/null || true
cp "$SRC"/push_bundle/* repro/independent_r16/push_bundle/
find repro/independent_r16 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

# ---- 推送前二次门禁（更严格：全清单哈希，含 push_bundle）----
python3 - <<'PY'
import os, json, hashlib
root = "repro/independent_r16"
m = json.load(open(os.path.join(root, "push_bundle/R17_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R17 manifest mismatch: " + repr(bad[:3])
markers = {"README.md": "R17 独立复现",
           "SimplCore_Paper.md": "附录 AA（R17 独立复现）",
           "CHANGELOG.md": "R17 独立复现"}
for f, mk in markers.items():
    s = open(f, encoding="utf-8").read()
    assert s.count(mk) == 1, f + ": append count != 1"
raw = b"".join(open(os.path.join(root, x["path"]), "rb").read() for x in m)
for needle in (b"g" + b"hp_", b"/" + b"data" + b"/" + b"workspace"):
    assert needle not in raw, "credential / sandbox path leak"
print("PUSH_GATE_R17: PASS", len(m), "files")
PY

# 从 clone 出来的包里实跑（隔离读回模式）
(cd repro/independent_r16 && R17_SKIP_REGRESSION=1 R16_SKIP_REGRESSION=1 \
   python3 R17_多轮验证.py | tail -9)

git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R17): single-instance continuous fused lifecycle, append-only"
git push origin "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
