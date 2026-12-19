#!/usr/bin/env bash
# 一次性启用 GitHub Actions：把已交付的工作流资产安装到 .github/workflows/
# 需要带 `workflow` scope 的 token 才能推送该路径（classic PAT 仅有 repo scope 会被拒）。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
src="$root/deploy/ci/ci.yml"
dst="$root/.github/workflows/ci.yml"

# 1) 源资产存在且是合法 YAML（坏资产不得装进 .github/）
test -f "$src" || { echo "missing source: $src" >&2; exit 1; }
python3 - "$src" <<'PY'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
assert isinstance(d, dict) and "jobs" in d and set(d["jobs"]) >= {"core", "package", "full"}
print("source yaml OK:", sorted(d["jobs"]))
PY

mkdir -p "$root/.github/workflows"

# 2) 幂等：已存在且逐位一致则 no-op，绝不静默覆盖成不同内容
if test -f "$dst" && cmp -s "$src" "$dst"; then
  echo "already installed and identical: .github/workflows/ci.yml"
  echo "next: git add .github/workflows/ci.yml && git commit -m 'ci: enable workflow' && git push (token needs workflow scope)"
  exit 0
fi

cp "$src" "$dst"
# 3) 拷贝后逐位一致断言（安装动作本身必须可判）
cmp -s "$src" "$dst" || { echo "install mismatch" >&2; exit 1; }
echo "installed: .github/workflows/ci.yml (sha-verified by cmp)"
echo "next: git add .github/workflows/ci.yml && git commit -m 'ci: enable workflow' && git push (token needs workflow scope)"
