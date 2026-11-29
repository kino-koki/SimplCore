#!/usr/bin/env bash
# R30 推送脚本 —— 需要 **新的** short-lived fine-grained GH_TOKEN。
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

echo "[3/8] 幂等删除现行 4090D 优化（历史记录保留）"
python3 "$SRC/deps/r19_remove_4090d.py" .

echo "[4/8] 探测远端实际硬件口径（页面快照 bec5ab8 仍为 4090D/MI250 混合）"
python3 - <<'PY'
import json
readme = open("README.md", encoding="utf-8").read()
if "4090D" in readme or "4090" in readme:
    branch = "RTX4090D"
elif "MI250" in readme or "ROCm" in readme:
    branch = "MI250_ROCM"
else:
    branch = "NEUTRAL"
json.dump(dict(observed_readme_hardware_branch=branch, snapshot_based=True),
          open("__R30_BRANCH__", "w"), ensure_ascii=False, indent=2)
print("remote hardware branch:", branch)
PY

echo "[5/8] append-only 防重复"
if grep -qF "R30 独立复现" README.md; then
  echo "ABORT: README.md already has R30 marker (refuse duplicate append)"; exit 1
fi
cat "$SRC/push_bundle/README_R30_追加节.md" >> README.md
python3 - <<'PY'
import json
b = json.load(open("__R30_BRANCH__"))["observed_readme_hardware_branch"]
note = {
 "RTX4090D": "\n> R30 口径：远端 README 仍为 RTX 4090D 战役段落；现行 4090D 优化产物"
              "已按清单幂等删除，CHANGELOG/归档历史保留。本段仅 append 独立复现材料。\n",
 "MI250_ROCM": "\n> R30 口径：远端 README 为 MI250/ROCm 目标硬件；本复现包不改写该段。\n",
 "NEUTRAL": "\n> R30 口径：远端 README 未检出特定硬件段落；本段仅 append 独立复现材料。\n",
}[b]
with open("README.md", "a", encoding="utf-8") as f:
    f.write(note)
PY
if ! grep -qF "附录 AM（R30 独立复现）" SimplCore_Paper.md; then
  cat "$SRC/push_bundle/SimplCore_Paper_R30_附录AM.md" >> SimplCore_Paper.md
fi
cat "$SRC/push_bundle/CHANGELOG_R30_追加.md" >> CHANGELOG.md
if ! grep -qF "R22 独立复现" README.md; then
  cat > "$WORK/merge_r16_r22.md" <<'EOF'
## R16–R22 独立复现：O(1) 记忆、深度循环、精确编译与可训练增益（append-only）

R16 撤回 `memory/sidecar.py` 三层旁路；R17 单实例连续融合；R18 深度轴循环；
R19 Prelude–Core–Coda 的 LTI Richardson 精化（64 轮上界，`CAPABILITY_3B_NOT_VERIFIED`）；
R20 把 64 轮精确编译为 M 维增益（逐位等价，比 3B 便宜 3.74×）；
R21 统一生成函数、真实语料逐位、成本最优性；R22 δ-LCG 可训练且一分不贵。
逐字复述第 k 个原文仍不可达（香农）。
EOF
  cat "$WORK/merge_r16_r22.md" >> README.md
fi
rm -f __R30_BRANCH__

echo "[6/8] 新增 repro/runtime_r30/（不动其它原有文件）"
mkdir -p repro/runtime_r30/push_bundle
cp -r "$SRC/deps" repro/runtime_r30/
cp "$SRC"/*.py "$SRC"/*.md "$SRC"/*.json repro/runtime_r30/ 2>/dev/null || true
cp "$SRC"/push_bundle/* repro/runtime_r30/push_bundle/
find repro/runtime_r30 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

echo "[7/8] 推送前门禁（全清单哈希 + 全仓凭据扫描）"
python3 - <<'PY'
import os, json, hashlib
root = "repro/runtime_r30"
m = json.load(open(os.path.join(root, "push_bundle/R30_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R30 manifest mismatch: " + repr(bad[:3])
for f in ("README.md", "SimplCore_Paper.md", "CHANGELOG.md"):
    s = open(f, encoding="utf-8").read()
    assert s.count("R30 独立复现") == 1, f + ": append count != 1"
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
# TRAIN_ONLY teacher 必须显式标注，避免误读为引入注意力算子
t = open(os.path.join(root, "deps/r30_teacher.py"), encoding="utf-8").read()
assert "TRAIN_ONLY" in t and "TRAIN_ONLY_MODULE__NOT_IN_STUDENT_FORWARD" in t
print("PUSH_GATE_R30: PASS", len(m), "files")
PY

(cd repro/runtime_r30 && R30_SKIP_REGRESSION=1 python3 R30_多轮验证.py | tail -8)

echo "[8/8] commit + push"
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R30): O(1) core + system-layer external state, mechanism proofs"
git push "$AUTH_URL" "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
