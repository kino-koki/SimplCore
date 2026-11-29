#!/usr/bin/env bash
# R21 推送脚本 —— 需要 **新的** short-lived fine-grained GH_TOKEN。
# 旧 PAT 已两次出现在对话文本，按已泄露处理，本脚本绝不内嵌任何 token。
set -euo pipefail
: "${GH_TOKEN:?需要新的短过期 fine-grained token（仅该仓 Contents: write）}"
REPO="${REPO:-kino-koki/SimplCore}"
BRANCH="${BRANCH:-main}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

AUTH_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
CLEAN_URL="https://github.com/${REPO}.git"

echo "[1/9] ls-remote 复核远端 HEAD"
git ls-remote "$AUTH_URL" "refs/heads/${BRANCH}" | head -1

echo "[2/9] clone"
git clone --depth 1 --branch "$BRANCH" "$AUTH_URL" "$WORK/repo"
cd "$WORK/repo"
git remote set-url origin "$CLEAN_URL"       # 立刻清掉 config 里的凭据
echo "local HEAD: $(git rev-parse --short HEAD)"

echo "[3/9] 幂等删除现行 4090D 优化（历史记录保留）"
python3 "$SRC/deps/r19_remove_4090d.py" .

echo "[4/9] 按远端**实际**硬件口径分支 append（不臆造路径）"
python3 - <<'PY'
import json, os
readme = open("README.md", encoding="utf-8").read()
if "MI250" in readme or "ROCm" in readme:
    branch = "MI250_ROCM"
elif "4090D" in readme or "4090" in readme:
    branch = "RTX4090D"
else:
    branch = "NEUTRAL"
json.dump(dict(observed_readme_hardware_branch=branch,
               snapshot_based=True, remote_head_at_clone=os.popen(
                   "git rev-parse --short HEAD").read().strip()),
          open("__R21_BRANCH__", "w"), ensure_ascii=False, indent=2)
print("remote hardware branch:", branch)
PY

echo "[5/9] append-only 防重复"
if grep -qF "R21 独立复现" README.md; then
  echo "ABORT: README.md already has R21 marker (refuse duplicate append)"; exit 1
fi
cat "$SRC/push_bundle/README_R21_追加节.md" >> README.md
python3 - <<'PY'
import json
b = json.load(open("__R21_BRANCH__"))["observed_readme_hardware_branch"]
note = {
 "MI250_ROCM": "\n> R21 口径：远端 README 仍为 MI250/ROCm 目标硬件；本复现包不改写该段，"
               "仅 append 独立复现材料。现行 4090D 优化产物已按清单幂等删除，历史记录保留。\n",
 "RTX4090D": "\n> R21 口径：远端 README 为 RTX 4090D 战役口径；现行 4090D 优化产物已按清单"
              "幂等删除，CHANGELOG/归档历史保留，本段仅 append 独立复现材料。\n",
 "NEUTRAL": "\n> R21 口径：远端 README 未检出特定硬件段落；本段仅 append 独立复现材料。\n",
}[b]
with open("README.md", "a", encoding="utf-8") as f:
    f.write(note)
PY
if ! grep -qF "附录 AE（R21 独立复现）" SimplCore_Paper.md; then
  cat "$SRC/push_bundle/SimplCore_Paper_R21_附录AE.md" >> SimplCore_Paper.md
fi
cat "$SRC/push_bundle/CHANGELOG_R21_追加.md" >> CHANGELOG.md
# 若云端还没有 R16–R20，补合并节
if ! grep -qF "R20 独立复现" README.md; then
  cat > "$WORK/merge_r16_r20.md" <<'EOF'
## R16–R20 独立复现：O(1) 记忆、单实例连续融合、深度循环与精确编译（append-only）

R16 撤回 `memory/sidecar.py` 三层旁路，回到「记忆与计算同一个 d×d 代数对象」；
R17 做到同一实例 `id(S)` 恒定；R18 把同一份静态 `(a,b,c)` 搬到深度轴循环；
R19 升级为 Prelude–Core–Coda 的 LTI Richardson 精化（64 轮上界，ρ(A)<1），
但 `CAPABILITY_3B_NOT_VERIFIED`；R20 把 64 轮精确编译为 M 维增益，
逐位等价且比 3B 便宜 3.74×。逐字复述第 k 个原文仍不可达（香农）。
EOF
  cat "$WORK/merge_r16_r20.md" >> README.md
fi
rm -f __R21_BRANCH__

echo "[6/9] 新增 repro/depth_recurrent_r21/（不动其它原有文件）"
mkdir -p repro/depth_recurrent_r21/push_bundle
cp -r "$SRC/deps" repro/depth_recurrent_r21/
cp "$SRC"/*.py "$SRC"/*.md "$SRC"/*.json repro/depth_recurrent_r21/ 2>/dev/null || true
cp "$SRC"/push_bundle/* repro/depth_recurrent_r21/push_bundle/
find repro/depth_recurrent_r21 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

echo "[7/9] 推送前门禁（全清单哈希 + 全仓凭据扫描）"
python3 - <<'PY'
import os, json, hashlib
root = "repro/depth_recurrent_r21"
m = json.load(open(os.path.join(root, "push_bundle/R21_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R21 manifest mismatch: " + repr(bad[:3])
for f in ("README.md", "SimplCore_Paper.md", "CHANGELOG.md"):
    s = open(f, encoding="utf-8").read()
    assert s.count("R21 独立复现") == 1, f + ": append count != 1"
for rel in ("artifacts/4090d/measurement_template.json",
            "docs/RTX4090D_TRAINING.md", "scripts/train_tuan_1b_4090d.sh"):
    assert not os.path.exists(rel), "current 4090D artifact still present: " + rel
assert "4090" in open("CHANGELOG.md", encoding="utf-8").read(), "history was erased"
# 远端一致性清单必须随包存在
assert os.path.exists(os.path.join(root, "R21_远端一致性清单.json"))
raw = b"".join(open(os.path.join(root, x["path"]), "rb").read() for x in m)
for needle in (b"g" + b"hp_", b"/" + b"data" + b"/" + b"workspace"):
    assert needle not in raw, "credential / sandbox path leak"
allb = b"".join(open(os.path.join(dp, fn), "rb").read()
               for dp, dn, fns in os.walk(".")
               for fn in fns
               if ".git/" not in (dp + "/") and not fn.endswith(".pyc"))
assert b"g" + b"hp_" not in allb, "credential leaked into tracked files"
print("PUSH_GATE_R21: PASS", len(m), "files")
PY

echo "[8/9] clone 包内实跑复现（隔离读回 + 单文件异地协议）"
(cd repro/depth_recurrent_r21 && R21_SKIP_REGRESSION=1 python3 R21_多轮验证.py | tail -8)
(cd repro/depth_recurrent_r21/deps && python3 r21_onefile.py | tail -3)

echo "[9/9] commit + push"
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R21): unified gain, real-corpus equivalence, cost optimality, closure"
git push "$AUTH_URL" "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
