# 真实最优版本（语义名单一收口）

> 一句话：**实现指向唯一最优，证据链并列保留，历史资产只读不动。**
> 机读版：`BEST_VARIANT.json`；审计依据：`NAMING_AUDIT.md`、`results_naming_audit.json`。

| 职责组 | 唯一最优 | 依据 |
|---|---|---|
| mixer 主名 | `sgc` | README §1.1 三分支归一，其余为兼容别名 |
| 条件② 可学性诊断台 | `scripts/variable_delay_learnability_v2.py` | W1–W5 通关、README ⑧ 引用；v1 标 `SUPERSEDED_EVIDENCE` 只读保留 |
| POLE_BANK 实极点基组读出 | `sgc_fast.pole_bank_iir` | 6 档对偶差 ≤9.54e-7，全档 ≥7.99× |
| C++ 同构后端 | `sgc_fast.cpp`（6 导出） | §3.2 原地改这一份，未另存 v2 |
| 本轮新增交付 | 语义名 | 9 个新文件零编号 |

不删除、不改名、不改公共 API；`NAMING_POLICY.md` §3.3 与 §4 完整保留。
