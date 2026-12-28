# 语义联想轴：未超越，且暴露出比 LM 台大两个数量级的机制缺口

> 证据：`docs/SEMANTIC_ASSOC_EVIDENCE.json`、`docs/SEMANTIC_ASSOC_CHECK.json`（8/8）；
> 复现 `scripts/semantic_assoc_axis.py`、`semantic_assoc_v2.py`、
> `semantic_assoc_check.py`。

---

## 0. 结论

**未超越，且暴露出比 LM 台大两个数量级的机制缺口**：v1 天花板无
分辨力；v2 有分辨力后两轮独立 seeds 一致显示
`sgc−mamba` **+1.1736 / +1.2829 bpc、wins 6/108**，
**Mamba 在任意联想召回上显著更强**。

| 门（v2） | 结果 |
|---|---|
| R1 语料诊断 | True |
| R2 离开天花板 | True |
| **R3 主判据（两轮）** | **False** |
| R4 确定性复现 | True（两代 `dmax=0.0`） |
| R5 成本如实登记 | `wall_ratio=1.1051`、`per_step_ratio=0.7936` |

主判据 `DENIED` 不变，不新增质量宣称。

## 1. 为什么有这条轴（代码审查）

既有轴 T~Z 全部只测 `corpus.txt` 字符级 LM 的 bpc128，
**从不测语义联想**；条件② / `variable_delay_learnability` 是
`value=9+key` 恒等映射的可变延迟召回，`research/sgc_validation/`
的 MQAR 是键值召回，均非**任意联想映射**。

本轴要求学写死的任意 `cue→关联概念置换`（`ASSOC=rng.permutation(K)`），
并在**干扰 cue**（≠真 cue、其关联 target 也在词表）存在时召回
正确关联项；只在 TRIG 位置预测 ⇒ 需要「按 cue 语义联想 + 抗干扰
召回」。delay 固定，不混入可变时间尺度轴口径。

## 2. v1：天花板效应，台子无分辨力（读数全保留）

V=40、K=12、GROUP=10、delay=4、3 个干扰 cue；
`mamba=809`、`sgc=1170` 步（用轴 Z 入库比值产物前固定）。

`S1/S2/S4` 过、`S3` 两轮 False、`S5=False`：两臂把联想召回到
bpc **0.0001~0.014**（均匀基线 5.322），差值 +0.0014/+0.0043
只是数值残差，**不是架构差异**。`S5` 不过因 `wall_ratio=1.0387`、
`per_step_ratio=0.7182` 与入库比值漂移，如实登记。
⇒ v1 **既不是超越也不是判负，是台子无分辨力**，全部读数并列保留、
不删、不冲抵。

## 3. v2：新预注册产生分辨力（非按结果改判据）

`v2 是新预注册不是按结果改判据`，目的仅让两臂离开天花板：
K 12→18（联想映射 `rng(20261229).permutation(18)`，非恒等 17/18）、
干扰 cue 3→5、delay 4→6、预算减半（`mamba=405`、`sgc=564`，
用 v1 入库 `per_step_ratio=0.7182` 推导）、V 40→62
（均匀基线 5.954）。`R1=True`（干扰≠真 cue 1.0、
`max|p−1/K|=0.0025`）、`R2=True`（seed=3 两臂 4.1617 / 1.2200，
均落在 (0.5,4.5)）。

### 全档（两轮独立 seeds，各 108 配对窗）

| 轮 | `sgc−mamba` | CI95 | wins |
|---|---|---|---|
| R1（3/4/5） | **+1.1736** | [+0.9349,+1.4274] | **6/108** |
| R2（6/7/8） | **+1.2829** | [+1.0183,+1.5482] | **6/108** |

机制臂 **6 个 seeds 全部卡在 4.1380~4.1703**（方差极小）：
只学到 target 集合/位置先验（均匀基线 5.954），
**学不会任意 cue→assoc 置换**。
Mamba 有 **3/6 seeds 突破到 0.9421~1.2200**（学会联想），
其余 3 个也在 3.73~3.99 略优 ⇒ LTV 输入依赖状态转移能做
**内容寻址的选择性写入/召回**，输入依赖阻尼极点族不能。

Mamba 并非全赢（6 seeds 中 3 个学会、3 个未学会，0.94~3.99 方差大）；
但两轮配对差 CI 下界 +0.93/+1.02 且机制臂只赢 6/108
⇒ **负向结论稳定**。

## 4. 全轴意义：第三种机制缺口

| 轴 | 缺口 | 量级 |
|---|---|---|
| 条件② / 轴 N | 可变时间尺度（LTI 不能切换 ρ） | 可学性 +0.3648 准确率差 |
| LM 台（轴 Z） | +0.02 稳定真实差距 | 0.0236 / 0.0351 bpc |
| **语义联想（本轴）** | **任意内容映射（不能内容寻址）** | **1.1736 / 1.2829 bpc** |

三者并列、不冲抵、不互相解释。语义联想缺口比 LM 台大**两个数量级**：
说明"全轴"评估不是把 LM 差距再磨小一点，而是暴露出此前根本没测
到的能力维度。这也解释了为什么单看 bpc128 会高估机制臂的通用性。

## 5. 交付与状态

新增 `docs/SEMANTIC_ASSOC_AUDIT.md`、`docs/SEMANTIC_ASSOC_EVIDENCE.json`、
`docs/SEMANTIC_ASSOC_CHECK.json`、两个真训台脚本与
`scripts/semantic_assoc_check.py`；`semantic_assoc_check` 8 门接入
CI core（72 → **73** 步），`check_ci_equiv` 加认领断言、
`ci_entrypoint_check` W4 按新代次更新；同步
`README.md` / `docs/CLAIMS.md` / `CHANGELOG.md` / `MANIFEST.sha256`。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（73/3/4）、`semantic_assoc_check` 8/8、
`strict_equal_check` 8/8、其余自证全 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 5b. 推送基线漂移与三方合并（如实登记）

推送时远端 HEAD 由 `5846d14c` 连续漂移 3 次到 `aa7ef62d`，其中
`e0ea0e58f1`（9 文件）与本轮 `CHANGELOG.md` / `MANIFEST.sha256`
**两文件重叠** ⇒ 三方合并：CHANGELOG 保留远端 §29 全部章节再追加
本轮语义联想轴章节（704752 B + 3972 B = 708725 B）；MANIFEST 以
远端 345 条为基底，仅重算本轮 4 个改动文件的 sha，条目集合完全
一致。未覆盖、未 force。对方为云端结论独立重放与双线一致性审计，
与本台**语义联想端到端梯度真训**口径不同 ⇒ 不冲抵、不作质量宣称。
详见 `SEMANTIC_ASSOC_EVIDENCE.json` 的 `push_base_drift`。

## 6. 边界

- **不作质量宣称**：tiny 合成语义联想探针 / 固定步数端到端梯度真训；
  不进 ICML 200M 主表、不与既有各台及 v1/v2 互相冲抵。
- **不改 LM 主表 DENIED**；失败配置全登记不删、不挑档、不按结果改判据；
  v1 天花板与 v2 有分辨力两代并列保留。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计；
  **README §9 不撤销**；门禁 100% ≠ 整体生产可用度 100%。
- 未达成：语义联想轴超越 Mamba；LM 主表超越 Mamba；
  20M 参数量级端到端 CPU 训练（3vCPU / 4.4GB / 无 torch 不可达）。
- 剩余只在设备侧：200M/10h 真机 `--execute`、
  需 torch/GPU 的 fastpath 预注册臂、带 `workflow` scope 的 CI 启用。
