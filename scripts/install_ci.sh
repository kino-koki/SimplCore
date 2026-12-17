#!/usr/bin/env bash
# 一次性启用 GitHub Actions：把已交付的工作流资产安装到 .github/workflows/
# 需要带 `workflow` scope 的 token 才能推送该路径（classic PAT 仅有 repo scope 会被拒）。
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$root/.github/workflows"
cp "$root/deploy/ci/ci.yml" "$root/.github/workflows/ci.yml"
echo "installed: .github/workflows/ci.yml"
echo "next: git add .github/workflows/ci.yml && git commit -m 'ci: enable workflow' && git push (token needs workflow scope)"
