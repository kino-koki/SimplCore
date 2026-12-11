# 本分支改动范围、提交链与凭证处置

## 提交链

| 提交 | 父提交 | 内容 |
|---|---|---|
| `0ff6e90` | `0df6be6`（当时的 main） | 第十三轮门控主干 + 第十四轮规模复测，新增 16 个文件 |
| 第十五轮提交 | `0ff6e90` | 第十五轮冲破两条边界，增改 `research/gated_readout/` 内文件 |

**云端 main 在两次之间前进了**：`0df6be6` → `445061c` → `149f174`
（`research(compat): R62 G9 影子门/router 训练对照`，改动集中在
`docs/` 与 `scripts/`）。本分支**只增改 `research/gated_readout/`**，
与这些新提交**零路径重叠**，`git merge main` 不会有冲突。
如需把分支基线更新到最新 main，做一次 merge/rebase 即可，无需改任何文件。

## 改动范围

- 用 `git read-tree <父提交>` + `git add research/gated_readout` 构造提交，
  故**目录外文件的 blob 完全不变**（可用
  `git diff --stat <父提交>..HEAD` 核验，输出应只含 `research/gated_readout/`）
- 不改 `simplcore/`、不改任何预设、不改默认训练路径、不改主 README
- 模块默认关闭，纯 NumPy，无新依赖
- `__pycache__` 等运行缓存不纳入提交

## 凭证处置

- 推送使用一次性 `GIT_ASKPASS` 回调；**凭证不写入 `.git/config`、不写入
  remote URL、不出现在命令行参数里**。
- 仓库内及本目录下**不含任何凭证**；每次交付前做 token 形态扫描。
- 推送完成后回调脚本即删除。
- ⚠️ **该 PAT 此前已在对话中明文出现，无论推送是否成功都应立即于
  GitHub → Settings → Developer settings → Personal access tokens
  撤销并重新生成，按「已泄露」处理。**

## 核验命令

```bash
git fetch origin research/gated-readout-round14
git diff --stat 0df6be6..FETCH_HEAD          # 应只有 research/gated_readout/
git log --oneline --max-count=3 FETCH_HEAD   # 可见两轮提交链
```
