#!/usr/bin/env bash
# push_safe.sh —— 不含任何凭据的推送脚手架（由你在本地执行）
#
# 用法:
#   ./push_safe.sh <remote-url> <branch> [src-dir]
# 例:
#   ./push_safe.sh https://github.com/<your-account>/<your-repo>.git main
#
# 前置: 本机已通过正规通道完成认证（gh auth login / git credential helper / SSH key）。
# 本脚本不读取、不接受、不写入任何 PAT 或 token；URL 里带凭据会被直接拒绝。
set -euo pipefail

REMOTE="${1:?用法: push_safe.sh <remote-url> <branch> [src-dir]}"
BRANCH="${2:?需要目标分支}"
SRC="${3:-/data/workspace/sgc_lab}"

if [[ "$REMOTE" == *"@"* || "$REMOTE" =~ ^https?://[^/]*: ]]; then
  echo "拒绝：remote URL 里含凭据。请用纯 https://github.com/<owner>/<repo>.git 或 SSH 形式。" >&2
  exit 2
fi

echo "== 1) 先用 ls-remote 确认远程归属与权限，避免盲推 =="
git ls-remote --heads "$REMOTE" | head -20 || { echo "无法访问远程，先检查认证"; exit 3; }

echo "== 2) 组装提交（只放十阶段产物，不含日志/缓存）=="
WORK="$(mktemp -d)"
cp -r "$SRC" "$WORK/sgc_lab"
rm -rf "$WORK/sgc_lab/__pycache__" "$WORK/sgc_lab"/*.log
cd "$WORK"
git init -q -b "$BRANCH"
git add sgc_lab
echo "将提交 $(git diff --cached --name-only | wc -l) 个文件"
git -c user.name="${GIT_AUTHOR_NAME:-$(git config user.name || echo unknown)}" \
    -c user.email="${GIT_AUTHOR_EMAIL:-$(git config user.email || echo unknown@example.com)}" \
    commit -q -F "$SRC/COMMIT_MESSAGE.md"

echo "== 3) 推送（首次推送请自行加 --set-upstream；不加 --force）=="
git remote add origin "$REMOTE"
git push origin "$BRANCH"

echo "完成。提交内容可用 git show --stat HEAD 复核。"
