# 全仓「字母+数字」迭代化组合审计与真实最优版本收口

> 第四十一阶段。读数：`results_naming_audit.json`、`results_pole_bank_iir.json`。
> **本轮新增产物一律语义名**；既有带编号资产按 `NAMING_POLICY.md` §3.3 只读保留。

## 1. 结论先说

全仓 **2376 个文件**、**323 个字母+数字组合**，确实存在大量编号化命名；但按 `NAMING_POLICY.md` §1 判断口径（"名字里出现递增序号**且去掉序号后仍指向同一职责**"）与 §3.3（"既有历史资产只读保留、规范约束的是**新增与推送**，不是考古"）逐类核验后，**没有「应修未修」的新增违规**。

| 类别 | 组合数 | 判定 |
|---|---|---|
| `DOMAIN_SEMANTIC` | 26 | 合法：数字是参数量/版本/算子阶数领域语义（`general-1b.yaml`、`tuan-2b.yaml`、`mamba2`、`qwen3`…），去掉后不再指向同一职责 |
| `HISTORICAL_READONLY` | 157 | 豁免：`atlas/` `docs/` `paper/` `artifacts/` `repro/` 等历史归档（`R16`~`R84`、`V7`~`V72`、`v3`~`v11`、`round15`~`round26`…），§3.3 明确只读保留 |
| `ACTIVE_OR_MIXED` | 140 | 需按 §1 逐组判定，**不等于违规**；含根目录既有治理文档、我方 40 轮验证产物、云端活跃脚本 |

`ACTIVE_OR_MIXED` 里再按"同目录去掉编号后同职责"做机器近似，得 **6 个活跃并行组**：3 个是 configs 参数量档（合法领域语义）、2 个是 G8b/G8c 验证器入口与 `validate_r56_l1`/`r57_l3`（不同契约、不同职责）、**仅 1 个**严格满足 §1 判断口径：

```
scripts/variable_delay_learnability.py
scripts/variable_delay_learnability_v2.py
```

## 2. 这唯一一处怎么「修好」

不删、不改名、不改 API —— 因为 §3.3 与仓库"失败配置不删不藏"口径要求 v1 只读保留（v2 自述"与 v1 不冲抵"，README ⑧ 与 `docs/VARDELAY_LEARNABILITY_AUDIT.md` 并列登记两轮读数）。修法是**选取真实最优版本并做语义名单一收口**：

- **最优 = `variable_delay_learnability_v2.py`**：v2 预注册 W1–W5 通关，修掉 v1 两处已登记问题（`masked_loss` 用 `softmax().log()` 致 `log(0)=-inf` NaN；`damp` 单实极点 vs `lti/phase` M=2 复极点 ⇒ 核数不等），并给出等核数 `damp2−lti +0.3648`、每步 `0.621×`；README ⑧ 引用的正是它。
- v1 标注 `SUPERSEDED_EVIDENCE`，只读保留。
- 五组选优结论机读化到 **`BEST_VARIANT.json`**，不做考古式改名。

这正是 §3「同一职责只能有一份实现」与 §3.3「历史只读保留」的平衡：**实现指向唯一，证据链并列保留**。

## 3. 本轮自身的合规动作

- 新增 9 个文件**零编号**（`audit_naming.py`、`pole_bank_iir_bench.py`、`NAMING_AUDIT.md`、`BEST_VARIANT.json/.md`、`POLE_BANK_IIR.md`、`results_*.json`、`COMMIT_MESSAGE_POLE_BANK_IIR.md`）；
- C++ 导出从 5 个扩到 6 个是**原地改 `sgc_fast.cpp` / `sgc_fast.py` 这一份**（§3.2），没有 `sgc_fast_v2.cpp`；
- 既有 40 轮编号产物与 INDEX / 清单 / 快照全部按原语义名**原地更新**，不新增同类副本。

政策三条关键句原文核验在位：§1 禁止条款、§3 单一最优条款、§3.3 历史只读条款。

## 4. 顺带完成的底层算子优化

把 `fft_pole_bank` 从 4 次 `rfft`+4 次 `irfft` 换成同一 LTI 算子的 **O(1) IIR 流式递推**（README §1.1 已登记的 POLE_BANK 实极点基组），详见 `POLE_BANK_IIR.md`。这不是"用 C++ 重绘 DFT"（阶段三十七 E187 判负的那条），两条结论不冲抵。

| 量 | 结果 |
|---|---|
| 能力 | 6 档对偶差 ≤ **9.54e-7**（阈值 4e-5），ρ=0 逐位一致，不随 L 增长 |
| 性能 | 独立进程全档 **7.99~24.71×**，中位 **12.42×** |
| 任务级 | 15 格 EM **逐位一致**、logits 差 7.15e-7 |
| 回归 | 4 档编译、并发逐位、purity 11/11、E38、判定器自检 |

`E213 PASS`；图谱 v33 共 **100 条，C8 仍唯一 OPEN**。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；墙钟是本台 CPU 测量，不是渐近复杂度或 GPU 收益宣称；C++ 后端是可选实现层，不改真机 P1–P5 判据。
