# 本分支改动范围与凭证处置

## 改动范围

- 从 `main@0df6be6` 新建分支 `research/gated-readout-round14`
- **只新增** `research/gated_readout/`；用 `git read-tree <base>` + `git add <新目录>`
  构造提交，故原有 1854 个文件的 blob 完全不变（可用
  `git diff --stat 0df6be6..HEAD` 核验，输出应只有新增目录）
- 不改 `simplcore/`、不改任何预设、不改默认训练路径、不改主 README
- 模块默认关闭，纯 NumPy，无新依赖

## 凭证处置

- 推送使用一次性 `GIT_ASKPASS` 回调；**凭证不写入 `.git/config`、不写入
  remote URL、不出现在命令行参数里**。
- 仓库内及本目录下**不含任何凭证**；交付前已做 token 形态扫描。
- 推送完成后回调脚本已删除。
- **该 PAT 此前已在对话中明文出现，请在使用后立即于
  GitHub → Settings → Developer settings → Personal access tokens 撤销并重新生成。**
  无论推送是否成功，都应按「已泄露」处理。

## 核验命令

```bash
git fetch origin research/gated-readout-round14
git diff --stat 0df6be6..FETCH_HEAD          # 应只有 research/gated_readout/ 新增
git log -1 --format='%h %p %s' FETCH_HEAD    # 父提交应为 0df6be6
```
