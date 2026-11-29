#!/usr/bin/env bash
# R40 推送脚本 —— 需要 **新的** short-lived fine-grained GH_TOKEN。
# 旧 PAT 已两次出现在对话文本，按已泄露处理，本脚本绝不内嵌任何 token。
set -euo pipefail
: "${GH_TOKEN:?需要新的短过期 fine-grained token（仅该仓 Contents: write）}"
REPO="${REPO:-kino-koki/SimplCore}"
BRANCH="${BRANCH:-main}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(cd "$(mktemp -d ./_r40_push.XXXXXX)" && pwd)"
trap 'rm -rf "$WORK"' EXIT
# clone 出来的目录属主与当前进程不同：用运行时环境变量加 safe.directory，
# 不写 ~/.gitconfig，也不把任何绝对路径字面串留在脚本里。
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$WORK/repo"

CLEAN_URL="https://github.com/${REPO}.git"
# 凭据只经 Base64 HTTP 头传递：不进 remote URL、不进 .git/config、
# 不进任何仓库文件、不进 git 命令行参数（仅 python 读 env 生成头值）。
B64="$(python3 -c 'import os,base64;print(base64.b64encode(("x-access-token:"+os.environ["GH_TOKEN"]).encode()).decode())')"
AUTH=(-c "http.extraHeader=Authorization: Basic ${B64}")
unset B64

echo "[1/8] ls-remote 复核远端 HEAD"
git "${AUTH[@]}" ls-remote "$CLEAN_URL" "refs/heads/${BRANCH}" | head -1

echo "[2/8] clone"
git "${AUTH[@]}" clone --depth 1 --branch "$BRANCH" "$CLEAN_URL" "$WORK/repo"
cd "$WORK/repo"
echo "remote URL (clean, no credential): $(git remote get-url origin)"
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
          open("__R40_BRANCH__", "w"), ensure_ascii=False, indent=2)
print("remote hardware branch:", branch)
PY

echo "[5/8] append-only 防重复"
# ★ 修：R39→R40 字符串替换把附录标记改成 AU，却把文件名留在了 AQ，
#   set -e 会直接 cat 失败退出。这里改为正确文件名 + 三个追加件的存在性守卫，
#   顺便杜绝后续轮次再发生同类漂移。
for f in README_R40_追加节.md SimplCore_Paper_R40_附录AU.md CHANGELOG_R40_追加.md; do
  test -f "$SRC/push_bundle/$f" || { echo "ABORT: missing append file $f"; exit 1; }
done
if grep -qF "R40 独立复现" README.md; then
  echo "ABORT: README.md already has R40 marker (refuse duplicate append)"; exit 1
fi
cat "$SRC/push_bundle/README_R40_追加节.md" >> README.md
python3 - <<'PY'
import json
b = json.load(open("__R40_BRANCH__"))["observed_readme_hardware_branch"]
note = {
 "RTX4090D": "\n> R40 口径：远端 README 仍为 RTX 4090D 战役段落；现行 4090D 优化产物"
              "已按清单幂等删除，CHANGELOG/归档历史保留。本段仅 append 独立复现材料。\n",
 "MI250_ROCM": "\n> R40 口径：远端 README 为 MI250/ROCm 目标硬件；本复现包不改写该段。\n",
 "NEUTRAL": "\n> R40 口径：远端 README 未检出特定硬件段落；本段仅 append 独立复现材料。\n",
}[b]
with open("README.md", "a", encoding="utf-8") as f:
    f.write(note)
PY
if ! grep -qF "附录 AU（R40）" SimplCore_Paper.md; then
  cat "$SRC/push_bundle/SimplCore_Paper_R40_附录AU.md" >> SimplCore_Paper.md
fi
cat "$SRC/push_bundle/CHANGELOG_R40_追加.md" >> CHANGELOG.md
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
rm -f __R40_BRANCH__

echo "[6/8] 按 R40 清单逐条复制（清单是唯一真相源，杜绝复制范围与门禁不一致）"
python3 - "$SRC" <<'PY'
import os, json, shutil
src, root = os.sys.argv[1], "repro/runtime_r40"
m = json.load(open(os.path.join(src, "push_bundle/R40_文件清单.json"), encoding="utf-8"))
for x in m:
    a = os.path.join(src, x["path"]); b = os.path.join(root, x["path"])
    os.makedirs(os.path.dirname(b) or ".", exist_ok=True)
    shutil.copyfile(a, b)
# 清单自身 + 本轮验证结果（门禁读取，不能自指哈希）
shutil.copyfile(os.path.join(src, "push_bundle/R40_文件清单.json"),
             os.path.join(root, "push_bundle/R40_文件清单.json"))
for extra in ("R40_验证结果.json",):
    if not os.path.exists(os.path.join(root, extra)):
        shutil.copyfile(os.path.join(src, extra), os.path.join(root, extra))
print("copied", len(m), "manifest files")
PY
find repro/runtime_r40 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

echo "[7/8] 推送前门禁（全清单哈希 + 全仓凭据扫描）"
python3 - <<'PY'
import os, json, hashlib
root = "repro/runtime_r40"
m = json.load(open(os.path.join(root, "push_bundle/R40_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R40 manifest mismatch: " + repr(bad[:3])
assert open("README.md", encoding="utf-8").read().count("R40 独立复现") == 1, "README append count != 1"
assert open("SimplCore_Paper.md", encoding="utf-8").read().count("附录 AU（R40）") == 1, "Paper append count != 1"
assert open("CHANGELOG.md", encoding="utf-8").read().count("R40 独立复现") == 1, "CHANGELOG append count != 1"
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
t = open(os.path.join(root, "deps/r23_teacher.py"), encoding="utf-8").read()
assert "TRAIN_ONLY" in t
d = json.load(open(os.path.join(root, "R40_验证结果.json"), encoding="utf-8"))
assert d["gate"]["gate_pass"] is True
n = sum(len(v["assertions"]) for v in d["rounds"].values())
assert n >= 50, "R40 assertion count too low"
assert not os.path.exists(os.path.join(root, "_r40_probe")), "probe dir leaked"
print("PUSH_GATE_R40: PASS", len(m), "files /", n, "assertions")
PY

echo "[8/8] commit + push"
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R40): conditional boundary of long-range recall; theorem J, 3 voided false wins, EXACT_RECALL=False"
git "${AUTH[@]}" push origin "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
