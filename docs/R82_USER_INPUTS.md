# R82 用户文档输入说明（外部条件项，S10 边界内）

> 本轮用户给出两份 GitHub 仓库页面，并要求「继续」。
> 登记它们**是什么**、**补上了什么**、**没补上什么**。
> 它们是**外部条件项输入**，按 S10 不并入自研证据链。

## 输入

| 仓 | 外部页面快照显示 |
|---|---|
| `kino-koki/MiniCPM5-1B-TS2SC` | Tuan-Models #1 · TS2SC v8.7 fused 1B model, weights + identity adapter；最新提交 `b539a61`（Nov 29, 2026）；18 Commits |
| `kino-koki/SimplCore` | 最新提交 `00bac40`（Dec 3, 2026）；105 Commits；2 Branches |

## 权重仓 README 中的关键否定性事实（机读见 `R82_USER_INPUT_FACTS.json`）

- **F1** `calibrate_beta_v10.py` 是 L2 逐层 β_l 校准协议骨架，
  `NOT_EXECUTED / PLAN-ONLY`，`--execute` 在无 GPU 沙盒
  **显式 REFUSE**。
- **F2** 完整 2.6 GB student **未在沙盒落盘（磁盘限制）**，
  本仓是可复现产物 + 逐位校验 recipe，不是伪装成成品的大文件。
- **F3** 无 ppl / KL / 配对 CI / 能力 / SOTA 声明；
  「上下文长度理论无限」是品牌陈述，8M 端到端不可行结论不变。
- **F4** 纯 numpy CPU 等价实现，未跑上游 PyTorch pytest；
  生成 probe **仅 4 token**，只证 finite / 不乱码 / 架构生效 /
  零身份标记，**不是质量结论**。
- **F5** β=1 是尺度契约配置（T1'），**不是 L2 校准成品**；
  24 个 β_l 仍待校准。
- **F6** 上游语料 240 KB / D=32 / L≤1536；
  1B / 中文 / LRA / 长文档**完全未测**。

架构仓 README 同样自述：所有「优于 Transformer」的主张都是
机制层结构性质（可运行断言），**不是实测的质量结论**；
0.1-α 定位 O(1) 状态为结构性劣势、engineering trade-off；
SGC 只是内部 mixer，不是架构名。

## 补上了什么 / 没补上什么

**补上**：1B 权重与迁移 recipe 的**可读来源**——
「1B 权重完全不可得」被细化为「权重可读但需目标机复现」。

**没补上**（R82 真环境 probe 核对）：
`torch`、`GPU`、目标机、以及足以落盘的磁盘容量。
外部页面快照是**页面快照**，其 `SimplCore` HEAD `00bac40`
与当前远端 main HEAD `6680d03` 不同步，
不能当当前 HEAD 的冻结门证据。

## 边界

两份文档不改变 `E_min`、不缩短 RSI 距离、
不使 `L2_HOST` 可在本沙盒开跑、不使严格 RSI 达成、
不释放契约 C；R81 的契约内终局声明不变。
