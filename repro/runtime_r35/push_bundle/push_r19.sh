#!/usr/bin/env bash
# R19 推送脚本 —— 需要 **新的** short-lived fine-grained GH_TOKEN。
# 旧 PAT 已两次出现在对话文本，按已泄露处理，本脚本绝不内嵌任何 token。
set -euo pipefail
: "${GH_TOKEN:?需要新的短过期 fine-grained token（仅该仓 Contents: write）}"
REPO="${REPO:-kino-koki/SimplCore}"
BRANCH="${BRANCH:-main}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

AUTH_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
CLEAN_URL="https://github.com/${REPO}.git"

echo "[1/8] ls-remote 复核远端 HEAD"
git ls-remote "$AUTH_URL" "refs/heads/${BRANCH}" | head -1

echo "[2/8] clone"
git clone --depth 1 --branch "$BRANCH" "$AUTH_URL" "$WORK/repo"
cd "$WORK/repo"
git remote set-url origin "$CLEAN_URL"       # 立刻清掉 config 里的凭据
echo "local HEAD: $(git rev-parse --short HEAD)"

echo "[3/8] 删除现行 4090D 优化（幂等；历史记录保留）"
python3 "$SRC/deps/r19_remove_4090d.py" .

echo "[4/8] append-only 防重复"
if grep -qF "R19 独立复现" README.md; then
  echo "ABORT: README.md already has R19 marker (refuse duplicate append)"; exit 1
fi
cat "$SRC/push_bundle/README_R19_追加节.md" >> README.md
if ! grep -qF "附录 AC（R19 独立复现）" SimplCore_Paper.md; then
  cat "$SRC/push_bundle/SimplCore_Paper_R19_附录AC.md" >> SimplCore_Paper.md
fi
cat "$SRC/push_bundle/CHANGELOG_R19_追加.md" >> CHANGELOG.md
# 若云端还没 R16/R17/R18，补合并节（撤回 sidecar / 深度循环）
if ! grep -qF "R18 独立复现" README.md; then
  cat > "$WORK/merge_r16_r18.md" <<'EOF'
## R16–R18 独立复现：撤回 O(N) sidecar、单实例连续融合、深度循环（append-only）

R16 撤回 `memory/sidecar.py` 三层旁路，回到「记忆与计算同一个 d×d 代数对象」，
8M 上下文检索总存储恒 68,424 B、零训练、零档案；R17 做到同一实例 `id(S)` 恒定；
R18 把同一份静态 `(a,b,c)` 算子搬到深度轴循环，R=∞ 有解析闭式、零额外参数/状态。
逐字复述第 k 个原文仍不可达（香农）。详见 repro/depth_recurrent_r19/。
EOF
  cat "$WORK/merge_r16_r18.md" >> README.md
fi

echo "[5/8] 新增 repro/depth_recurrent_r19/（不动其它原有文件）"
mkdir -p repro/depth_recurrent_r19/push_bundle
cp -r "$SRC/deps" repro/depth_recurrent_r19/
cp "$SRC"/*.py "$SRC"/*.md "$SRC"/*.json repro/depth_recurrent_r19/ 2>/dev/null || true
cp "$SRC"/push_bundle/* repro/depth_recurrent_r19/push_bundle/
find repro/depth_recurrent_r19 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

echo "[6/8] 推送前门禁（全清单哈希 + 全仓凭据扫描）"
python3 - <<'PY'
import os, json, hashlib
root = "repro/depth_recurrent_r19"
m = json.load(open(os.path.join(root, "push_bundle/R19_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R19 manifest mismatch: " + repr(bad[:3])
for f in ("README.md", "SimplCore_Paper.md", "CHANGELOG.md"):
    s = open(f, encoding="utf-8").read()
    assert s.count("R19 独立复现") == 1, f + ": append count != 1"
# 删后复核：现行 4090D 产物必须不存在，历史 CHANGELOG 仍在
for rel in ("artifacts/4090d/measurement_template.json",
            "docs/RTX4090D_TRAINING.md", "scripts/train_tuan_1b_4090d.sh"):
    assert not os.path.exists(rel), "current 4090D artifact still present: " + rel
assert "4090" in open("CHANGELOG.md", encoding="utf-8").read(), "history was erased"
raw = b"".join(open(os.path.join(root, x["path"]), "rb").read() for x in m)
for needle in (b"g" + b"hp_", b"/" + b"data" + b"/" + b"workspace"):
    assert needle not in raw, "credential / sandbox path leak"
allb = b"".join(open(os.path.join(dp, fn), "rb").read()
               for dp, dn, fns in os.walk(".")
               for fn in fns
               if ".git/" not in (dp + "/") and not fn.endswith(".pyc"))
assert b"g" + b"hp_" not in allb, "credential leaked into tracked files"
print("PUSH_GATE_R19: PASS", len(m), "files")
PY

echo "[7/8] clone 包内实跑复现（隔离读回）"
(cd repro/depth_recurrent_r19 && R19_SKIP_REGRESSION=1 python3 R19_多轮验证.py | tail -8)

echo "[8/8] commit + push"
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R19): depth-loop 1B x 64 ledger, CAPABILITY_3B_NOT_VERIFIED, remove 4090D artifacts"
git push "$AUTH_URL" "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
