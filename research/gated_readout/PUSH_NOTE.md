# 改动范围、提交链与凭证处置

## 两条分支，各有用处

| 分支 | 基底 | 用途 |
|---|---|---|
| `research/gated-readout-round18` | **云端最新 `main@722af41c`** | 本次交付主产物：最新 main 全量 + 本目录叠加，是「本次开发 × 云端最新版本」的融合最佳产物 |
| `research/gated-readout-round14` | `0df6be6`（历史） | 原链条原样保留，另追加第十六～十八轮产物，便于对照与追溯 |

两条分支都**只增改 `research/gated_readout/`**，不与 `simplcore/`、
预设、默认训练路径、主 README 冲突。

## 提交链

`research/gated-readout-round14`（历史链，追加而非覆盖）：

| 提交 | 父提交 | 内容 |
|---|---|---|
| `0ff6e90` | `0df6be6` | 第十三轮门控主干 + 第十四轮规模复测，新增 16 个文件 |
| `ce4138f` | `0ff6e90` | 第十五轮冲破两条边界，增改 8 个条目 |
| 本次追加 | `ce4138f` | 第十六轮两轴分离 + 四轴审计、第十七轮逐件归因、第十八轮主干内容寻址、接口规范与总报告 |

`research/gated-readout-round18` 是**单提交**：父提交直接是 `main@722af41c`，
树 = 最新 main 全量 + 本目录全部文件（含十三～十八轮全部产物）。
用 `git read-tree <main>` + `git add research/gated_readout` 构造，
**目录外文件的 blob 一个没动**。

核验：

```bash
# 新分支：相对最新 main 应只显示本目录
git diff --stat 722af41c..research/gated-readout-round18
# 历史分支：相对初始 main 也应只显示本目录
git diff --stat 0df6be6..research/gated-readout-round14
```

## 语义重叠未核实（如实登记）

云端 main 在推送之间多次前进（`0df6be6 → 445061c → 149f174 → … → 722af41c`），
含 `research(compat): R62 G9 影子门/router 训练对照` 等提交，改动集中在
`docs/` 与 `scripts/`，与本目录**零路径重叠**，合并无文件冲突。
但 R62 G9 的「影子门 / router」契约文档在本环境读取超时，
**语义是否重叠未核实**，见 `INTEGRATION_SPEC.md` §6。

## 改动范围

- 用 `git read-tree <父提交>` + `git add research/gated_readout` 构造提交，
  故**目录外文件的 blob 完全不变**
- 不改 `simplcore/`、不改任何预设、不改默认训练路径、不改主 README
- 模块默认关闭，纯 NumPy，无新依赖
- `__pycache__` 等运行缓存不纳入提交

## 第十九～二十六轮：R26 分支已推送（见 `PUSH_README.md`）

上表是**第十八轮**的推送结果。第十九轮（读出端吸收进主干、φ_q 门、
learned hash 验证，15 项核验）、第二十轮（三道结构性硬墙原文核对、
解析复核、口径登记，8 项核验）、第二十一轮（两道墙的可证伪预测实证，
13 项核验）、第二十二轮（合并前语义冲突核对，20/20 断言）与
第二十三轮（GATE-2 逐深度最差桶解析先验，15/15 断言）、
第二十四轮（R23 漏项复算，18/18 断言）与
第二十五轮（习得证据 / 指纹容量墙，27/27 断言，两次运行逐位一致）
全部产物已在本地完成，且 `PUSH_MANIFEST.json` 已生成
（逐条 sha256 / 与 main 零路径重叠，文件数以清单为准），但**没有推送**：
一次性回调已删除、全工作区无凭证残留，本轮不复用此前明文出现过的 PAT。
云端 `main` 此后又前进到 `79cc6e78`（改动内容本环境未核对）。
本机推送步骤、核验命令与未做事项清单见 `PUSH_README.md`。

## 凭证处置

- 推送使用一次性 `GIT_ASKPASS` 回调；**凭证不写入 `.git/config`、不写入
  remote URL、不出现在命令行参数里**。
- 仓库内及本目录下**不含任何凭证**；每次交付前做 token 形态扫描。
- 推送完成后回调脚本即删除，全工作区扫描应为空。
- ⚠️ **该 PAT 此前已在对话中明文出现，无论推送是否成功都必须立即于
  GitHub → Settings → Developer settings → Personal access tokens
  撤销并重新生成，按「已泄露」处理。**
