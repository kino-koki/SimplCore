# 分支收口总账：`exp/depth-bus-open-sgc`

> 用户命题：把「放弃一定纯度」与「深度轴端口化」合并，直到真正验证
> **仍然便宜、且性能更高的全新架构更好**，再将它视为 SGC
> （SGC 是开放性主干，纯度执念只是实验阶段的边界）。
> 本文件是四轮迭代后的**收口索引**，不产生新证据、不改写任何既有结论。

## 一句话结论

**没有验证到"更好"，因此不视为 SGC。** 便宜与状态契约在每一轮都守住了，
性能/召回只在"放开纯度直接加可寻址层"那一步真正兑现；所有后续
接口级尝试（深度轴总线、端口化、MNorm、解析校准）在**冻结特征 +
闭式 ridge 机制对照**口径下都拿不到叠加收益。规模化真训是唯一未关的判定场，
`NOT_EXECUTED`。

## 四轮链（并列登记、互不冲抵）

| 轮 | 预注册 → 读数 → 复算 → 报告 | 判据 | 结论 |
|---|---|---|---|
| 1 | `PREREG.md` → `RESULTS.json` → `check.py`/`CHECK.json` → `REPORT.md` | G1–G7 | 5 PASS / 2 FAIL：便宜兑现、性能未兑现 |
| 2 | `WIRING_RANK_PREREG.md` → `WIRING_RANK_RESULTS.json` → `wiring_rank_check.py`/`WIRING_RANK_CHECK.json` → `WIRING_RANK_REPORT.md` | TRIGGER | 36/36 r90=1，关闭标量旋钮路线，`docs/CLAIMS.md` 增 1 条判负 |
| 3 | `PORT_PREREG.md` → `PORT_RESULTS.json` → `port_check.py`/`PORT_CHECK.json` → `PORT_REPORT.md` | H1–H6 | 4 PASS / 2 FAIL：定位稀疏表 RMS 放大与门统计偏离 |
| 4 | `FINAL_PREREG.md` → `FINAL_RESULTS.json` → `final_port_check.py`/`FINAL_CHECK.json` → `FINAL_REPORT.md` | I0–I8 | 6 PASS / 3 FAIL：M/C 各自生效但不叠加 |

辅助登记：`BACKGROUND_CORRECTION.md`（Loom 算力倍率口径与开源状态校订）、
`CI_ORDER_AUDIT.md`（编排断裂实证链，core/package 已全绿）。

## 关键读数（各台口径独立，不得互相冲抵）

- 纯度预算台：`p0-sgc` EM 0.0324 / 8192 B；`p1-addr` EM **0.2747** /
  19552 B（2.387×）、us 1.515× ⇒ **放开纯度确实拿回召回且仍便宜**。
- 深度轴合并臂 `sgc-depth-open`：EM 0.2670（略低于 `p1-addr`）、
  us 2.83× ≤ 3× ⇒ 无叠加收益，G4/G6 判负。
- P0 诊断：r90 均值 **1.0**、跨 token port 余弦距离 0.0063、
  非平凡门控 1.9% ⇒ 门向量张成空间 1 维。
- P1→最终端口化：cv 0.3895 → 0.1621（修法 M），
  EM 差 −0.1759 → −0.1358（修法 C），合并 −0.1698（**无叠加**）；
  κ=1.5√TD 复现原门 0.893/0.107 边界但判别输入不同族。

## 纪律清单（四轮一致）

- 每轮判据**产物前写定**；产物前修订均有代次说明且发生在正式读数之前。
- 复算实现修正（H2/H3、I8）只改复算口径，**不改判据、不改读数**，
  并如实登记。
- 不按结果改判据、不挑档、不删失败 run；五臂/多档全列出。
- 署名恒为 `kino-koki`；`main` 分支、mixer 白名单、注册表、
  `EXPECTED_GATES`、`.gitignore`、torch 算子、README §9、
  `CLAIMS.md` 原表行均未改动（仅按 I0 触发条件追加一行判负）。
- 全部结论限定在 **冻结混合器 + 闭式 ridge 机制对照**、
  2 vCPU / 无 torch / 无 GPU、L ≤ 8192 的口径内；
  Loom 3.19–3.25× 是等价算力、吞吐只有基线 85–95%，不宣称倍率。

## 出口（未关的判定场）

`WIRING_RANK_REPORT` 与 `FINAL_REPORT` 共同指向：
判别输入必须与 LSH tag 同族，或上文档第 1 步的规模化真训
（30–100M / 1B token、官方基线内核、预注册五闸门）。
本环境做不到 ⇒ `NOT_EXECUTED`，不猜测、不包装成确定结论。

**收口后补登（纯测量诊断，不是第五轮架构迭代）**：
`GAP_DIAGNOSIS_REPORT.md` 把上述定性出口量化并判 **SUPPORTED**——
端口门类间误放行率 **0.5302** vs 原 tag 门 **0.0988**（5.37×）、
判别间隙 0.2270 vs 0.5049、静态项占 port 范数 **0.7553**、
`cos(direction, tag)` = **+0.0278**（近正交）。
三条推论全成立，与 I7 归因数字自洽；**不改写任何既有结论/读数/判据，
不改变"不视为 SGC"的收口结论**。详见 `README.md` 索引。
