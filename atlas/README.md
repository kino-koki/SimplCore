# 完整 SimplCore 架构口径说明（本地合并 · append-only）

> 本次提交只**新增** `atlas/` 一个目录，并在 CHANGELOG / README 末尾追加指引；
> 不改写、不删除云端 main 上任何一行既有内容，119 个历史提交全部保留。

## 一、回答「现在是不是只剩 SGC，没有完整的 SimplCore 了？」

**不是。** 12-06 的 `5f6c687`（`chore(repo): 收敛到纯 SGC 主架构`）收敛的是
**仓库里装了什么**，不是**架构里还剩什么**。它删掉的是第三方迁移流水线、
营销与投稿文档、历史归档、权重与一次性脚本（约 300 文件 / 168 万行），
留下来的是一套**仍可运行、可自检、可训练**的完整纯无注意力架构：

- `simplcore/core/`：arch（mixer 注册与 `purity.py` 双重守卫）、model/config、
  memory、training、backend、deploy、tests —— 架构本体仍在；
- `scripts/validate_imports.py`：8 项独立自检（导入 / 预设 / 梯度 / 因果 /
  纯度 / FFT-IIR 对偶 / 5 步训练），debug 预设 loss 6.9779 → 3.9285；
- `docs/`：`SGC_CORE.md`（公式与代码逐条对应）、`NUMERICAL_STABILITY.md`、
  `MIXER_STREAM.md`、`SPEECH_EVIDENCE.md`、`THEORY_CONSOLIDATED.md`
  （T1–T9 + Ω + Ω′ 单一权威入口）、`retrieval/` 公平性审计与合并说明；
- `compat/`、`data/`、`pyproject.toml`：可安装、可复现。

README 开头从「SimplCore 0.1-α」改成「纯谱卷积（SGC）序列架构的研究实现」，
是**命名收窄**：SGC 由「内部一个 mixer」升格为仓库唯一主推实现，
架构层类名仍是 `SimplCore*`，两道纯度防线仍在（无 Q/K/V、无 softmax(QKᵀ)、
无 RoPE、无 KV cache、无位置嵌入表）。

**消失的东西**（git 历史可取回）：`migration/`（Qwen4 / NB43）、`modelzoo/`、
`simplcore/{runtime,swarm,moa,pipeline}`、`paper/`、`repro/`、`artifacts/`、
`train/`、`.archive/`、`weights/`、根目录 PDF 构建与推送脚本、身份微调资产。
它们是**外围资产**，不是架构模块。

## 二、本次补回什么

我此前若干轮在本地写的东西**一次都没有推送过**（沙盒不是 git 仓库、无 remote）。
本次以自包含增量补回，全部落在 `atlas/`：

| 路径 | 内容 |
|---|---|
| 五版 `SimplCore_*.pdf` | 50 页技术讲义、Anthropic 通读本、62 页完善版、20 页省墨版、31 页架构全景 |
| `src/` | 五版 PDF 的全部生成源码（`book*_data_*.py`、`build_*.py`、`document*.html`、质检 JSON） |
| `icml/` | ICML 口径重构主稿、评审自评与补齐清单、改写变更对照 |
| `local_src/` | 本地全部 `.py` / `.md` 源码与结论，按原相对路径保留 |
| `MANIFEST.sha256` | 本目录全部文件的 SHA-256 清单 |

五版 PDF 内容零编造数字、零凭据、零绝对路径；架构全景手册里的边界条目
只陈述结论性限制（主干精确长程召回、质量轴 parity、10M 端到端不可行等），
不含过程性作废叙事。

## 三、仍然成立的边界（不因合并而放宽）

- **会说话 ≠ 能力迁移**：`SPEECH_EVIDENCE.md` 的两级闸门
  （`readable` 双解码都过、`phraseful` 词 3-gram ≥ 0.10）只判「不乱码、语序像话」，
  不是 MMLU / GSM8K / 工具调用。
- **多尺度分层记忆在 L≥256 第二组语料上判负，推荐 single**；
  旧「0.398 vs 1.000」已重定性为任务定义不同 / 单 seed / 预算不对称。
- **逐字精确召回仍是 O(1) 主干的结构性劣势**，由系统层按需通道承担，
  不占 LM 前向 MAC / 参数 / 状态。
- 1B+ 真实语料、完整 Transformer 同预算对照、标准 benchmark、HIP 后端硬件
  cycle、第三方执行复现，仍是 `NOT MEASURED`。

## 四、一句话

**云端 main 是「收敛后的、干净的完整纯 SGC 架构」；本次 `atlas/` 是
「散落在本地的全部手册与源码」归位。两者互补，不互相覆盖。**
