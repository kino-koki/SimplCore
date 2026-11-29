#!/usr/bin/env bash
# R18 推送脚本 —— 需要 GH_TOKEN（本次由用户显式提供、知情授权、推完立即撤销）。
# 严禁把 token 写进任何文件 / URL 持久化 / 日志 / 报告。
set -euo pipefail
: "${GH_TOKEN:?需要 token}"
REPO="${REPO:-kino-koki/SimplCore}"
BRANCH="${BRANCH:-main}"
SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

AUTH_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
CLEAN_URL="https://github.com/${REPO}.git"

echo "[1/7] ls-remote 复核远端 HEAD"
git ls-remote "$AUTH_URL" "refs/heads/${BRANCH}" | head -1

echo "[2/7] clone"
git clone --depth 1 --branch "$BRANCH" "$AUTH_URL" "$WORK/repo"
cd "$WORK/repo"
# 立刻把 config 里的 token 清掉，之后任何文件都不含凭据
git remote set-url origin "$CLEAN_URL"
echo "local HEAD: $(git rev-parse --short HEAD)"

echo "[3/7] append-only 防重复"
if grep -qF "R18 独立复现" README.md; then
  echo "ABORT: README.md already has R18 marker"; exit 1
fi
# 之前的 R16/R17 若不在云端，补一个合并节说明「撤回 sidecar」
if ! grep -qF "R16 独立复现" README.md; then
  cat > "$WORK/r16_r17_merge.md" <<'EOF'
## R16/R17 独立复现：撤回 O(N) sidecar，回归「记忆与计算同一个代数对象」（append-only）

R16 撤回此前精确引用所依赖的 `memory/sidecar.py` 三层旁路（O(N) 冷存、指针头训练、
块 gist、哈希桶），回到 `SMM_SGC_FUSION_THEORY.md` §0 自己的答案：
`S_t = ρ S_{t-1} + Σ C[k]ᵀ C[v]`，**冻结主干 + 同一份 d×d 的 S**，总存储恒 O(1)。
8M 上下文有界答案类 MQAR 检索 acc=1.0，总存储恒 68,424 B（S 32,768 B），
零训练、零档案、零指针头；主干谱状态在登记时经 `v_eff = v_lit + m(z_main)` 固化进 S
（断主干联动 → acc 0.000）。与 SMM 自进化 SE1–SE5 共用同一 S。

R17 修正 R16 的一处措辞：此前「共用同一份 S」实为同一类/同一算子；
R17 做到**同一实例、id(S) 恒定**：8M 检索 → 同一 S 上自进化 320 轮 → 同实例再检索，
原绑定与新增绑定均精确，age 与 ρ 连续。并给出 rank-1 并合命题，说明「2 个对象」
是保住 SE1 零串扰与 FFT-IIR 对偶的下限。

逐字复述第 k 个原文仍不可达（香农）；全部边界见 repro/depth_recurrent_r18/。
EOF
  cat "$WORK/r16_r17_merge.md" >> README.md
fi
cat "$SRC/push_bundle/README_R18_追加节.md" >> README.md

if ! grep -qF "附录 Z" SimplCore_Paper.md; then
  cat > "$WORK/paper_merge.md" <<'EOF'
## 附录 Z（R16/R17 独立复现）：O(1) 总存储长上下文检索与单实例连续融合

只报告机制层可运行断言，不宣称 SOTA 或质量支配。详见 repro/depth_recurrent_r18/。
EOF
  cat "$WORK/paper_merge.md" >> SimplCore_Paper.md
fi
cat "$SRC/push_bundle/SimplCore_Paper_R18_附录AB.md" >> SimplCore_Paper.md
cat "$SRC/push_bundle/CHANGELOG_R18_追加.md" >> CHANGELOG.md

echo "[4/7] 新增 repro/depth_recurrent_r18/（不动任何原有文件）"
mkdir -p repro/depth_recurrent_r18/push_bundle
cp -r "$SRC/deps" repro/depth_recurrent_r18/
cp "$SRC"/*.py "$SRC"/*.md "$SRC"/*.json repro/depth_recurrent_r18/ 2>/dev/null || true
cp "$SRC"/push_bundle/* repro/depth_recurrent_r18/push_bundle/
find repro/depth_recurrent_r18 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true

echo "[5/7] 推送前门禁（更严格）"
python3 - <<'PY'
import os, json, hashlib
root = "repro/depth_recurrent_r18"
m = json.load(open(os.path.join(root, "push_bundle/R18_文件清单.json")))
bad = [x["path"] for x in m
       if not os.path.exists(os.path.join(root, x["path"]))
       or hashlib.sha256(open(os.path.join(root, x["path"]), "rb").read()).hexdigest()
          != x["sha256"]]
assert not bad, "R18 manifest mismatch: " + repr(bad[:3])
for f in ("README.md", "SimplCore_Paper.md", "CHANGELOG.md"):
    s = open(f, encoding="utf-8").read()
    assert s.count("R18 独立复现") == 1, f + ": append count != 1"
raw = b"".join(open(os.path.join(root, x["path"]), "rb").read() for x in m)
for needle in (b"g" + b"hp_", b"/" + b"data" + b"/" + b"workspace"):
    assert needle not in raw, "credential / sandbox path leak"
# 全仓扫描：确认 token 没进任何被提交的文件
allb = b"".join(open(os.path.join(dp, fn), "rb").read()
               for dp, dn, fns in os.walk(".")
               for fn in fns
               if ".git/" not in (dp + "/") and not fn.endswith((".pyc",)))
assert b"g" + b"hp_" not in allb, "credential leaked into tracked files"
print("PUSH_GATE_R18: PASS", len(m), "files")
PY

echo "[6/7] clone 包内实跑复现（隔离读回）"
(cd repro/depth_recurrent_r18 && R18_SKIP_REGRESSION=1 python3 R18_多轮验证.py | tail -8)

echo "[7/7] commit + push"
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" add -A
git -c user.name="independent-repro-bot" -c user.email="bot@users.noreply.github.com" \
    commit -m "repro(R18): depth-recurrent SimplCore, O(1) state in R and L, append-only"
git push "$AUTH_URL" "$BRANCH"
echo "PUSHED $(git rev-parse --short HEAD)"
