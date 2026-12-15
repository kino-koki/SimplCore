# 第 3 轮命名检查：完善与简化

> 分支 `exp/naming-semantic`（本轮追加提交），基于前两轮命名清理。
> 口径：再检查全部模块名，去掉**包内冗余后缀**、统一内部字符串、
> 修文档层名实脱离；`sgc` 简写一律不动。

## 1. 检查方法

对当前树 361 个 `simplcore/**/*.py` 统计文件名长度、下划线数、后缀频次、
包内冗余（包名或其语义已由包路径表达，文件名却重复一遍）；再对改名文件的
**内部字符串**（docstring / 默认产物名 / 环境变量 / 协议串）做残留扫描；
最后活跃代码与活跃文档同步、全套回归。

- 长名（stem ≥ 20 字符）47 个，多数是 `test_*` 与机制描述名，属语义需要；
- 后缀频次：`eval` 13、`probe` 8、`ledger` 6、`budget` 6、`stream` 6；
- **明确冗余**：`eval/` 包里的 `*_eval.py`、`model/` 包里的 `*_model.py`、
  `training/` 包里的 `*_train.py`、`theory/` 包里的 `theorem_*`、
  `dialogue/` 包里的 `dialogue_*`（本轮只动前三类，理由见 §4）。

## 2. 模块名简化（13 个文件整体改名）

| 原名 | 新名 | 理由 |
|---|---|---|
| `training/curriculum_train.py` | `training/curriculum.py` | `training` 包内 `_train` 冗余 |
| `tests/test_curriculum_train.py` | `tests/test_curriculum.py` | 对应守护测试 |
| `eval/code_passk_eval.py` | `eval/code_passk.py` | `eval` 包内 `_eval` 冗余 |
| `tests/test_code_passk_eval.py` | `tests/test_code_passk.py` | 对应 |
| `eval/longctx_eval.py` | `eval/longctx.py` | 同上 |
| `tests/test_longctx_eval.py` | `tests/test_longctx.py` | 对应 |
| `eval/throughput_eval.py` | `eval/throughput.py` | 同上 |
| `tests/test_throughput_eval.py` | `tests/test_throughput.py` | 对应 |
| `model/adapter_model.py` | `model/adapter.py` | `model` 包内 `_model` 冗余 |
| `tests/test_adapter_model.py` | `tests/test_adapter.py` | 对应 |
| `theory/theorem_proofs_first.py` | `theory/proofs_first.py` | `theory` 包内 `theorem_` 冗余 |
| `theory/theorem_proofs_second.py` | `theory/proofs_second.py` | 同上 |
| `theory/audit_ledger.py` | `theory/audit.py` | 短且与该包 `verify.py` 并列 |

同步面：`core/__init__.py` 的 5 处 re-export、`_compat_aliases.py` 的
`_OLD_TO_NEW` 值、6 个守护测试 import（其中 4 个从旧平铺路径改为正式子包
路径，符合"新代码用新路径"）、3 份命名台账、`theory/__init__.py` 与
`audit.py` 内的动态 import、`scripts/` 与 `theory_work/` 引用。

**兼容垫片处理**：`_OLD_TO_NEW` 的**键保留旧平铺名**（`adapter_model` /
`code_passk_eval` / `longctx_eval` / `throughput_eval` / `phase1_train`），
只把值指向简化后的真实模块 —— 历史脚本 `simplcore.core.adapter_model`
等路径继续可用，没有因改名破坏兼容。

## 3. 内部字符串与文档层完善（名实脱离的残留）

上一轮只改了文件名，文件**内部**还留着旧编号，本轮一并收敛：

| 位置 | 原 | 新 |
|---|---|---|
| `theory/audit.py` | `theorem49_results.json` / `T49_OUT` | `audit_results.json` / `AUDIT_OUT` |
| `theory/verify_first_echelon.py` | `theorem15_new_results.json` / `NT15_OUT` | `proofs_check_results.json` / `PROOFS_CHECK_OUT` |
| `training/curriculum.py` | `phase1_ckpt.pt`、`phase1-train-run`、`runs/phase1_report.json`、`simplcore_phase1_` | `curriculum_ckpt.pt`、`curriculum-train-run`、`runs/curriculum_report.json`、`simplcore_curriculum_` |
| `tests/test_curriculum.py` | 断言 `phase1-train-run` | `curriculum-train-run` |
| `theory/proofs_second.py` | "49-item ledger" | "unified ledger" |
| `theory/ledger.py` | "Unified 65-item ledger (v5)" | 去版本尾标 |

`theory/__init__.py` 的 `CURRENT SUBMISSION STATE (v4)` 还写着
"30 theorems / 49-item audit ledger"，与实际的 **46 定理 / 65 项**脱离；
已改为 `CURRENT LEDGER STATE` 并按 `ledger.py` 的真实分类重写。

历史产物 `simplcore/core/theory/theorem49_results.json` 与
`atlas/RESTORE_HASH_COMPARE.tsv`、`MANUSCRIPT_INDEX.md`、
`docs/THEOREM_30_AUDIT_49.md`、`CHANGELOG` 里的旧名属 append-only 证据链，
**保留不动**（代码新默认产出用新名，历史读数仍可按原路径核验）。

## 4. 检查过但明确保留的（附理由）

- **所有含 `sgc` 的文件名 / 注册名 / 类名**：按用户口径不动。
- `configuration_simplcore.py`：`config.py` 的 HF `auto_map` 字符串直接指向
  它，且 `configuration_<model_type>.py` 是 HuggingFace 约定名 —— 名实一致，
  不是冗余。
- `GatedSpectralConv2`（类名带数字 2）：94 处引用跨活跃代码与归档，
  且属"叫顺了"的既有类名；改名收益低、风险高，登记备案不动。
- `dialogue/dialogue_*` 三个模块：引用面广（29 处）且 `dialogue/data.py`
  会与 `training/data/` 语义撞车，本轮不动。
- `gate2.py` / GATE-2：协议代号，88 处引用，名实一致。
- `*_probe.py` / `*_spec.py`：上一轮已登记为**正式模块**（有产品链引用），
  不是迭代脚步。
- 归档层 `atlas/`、`repro/`、`paper/`、`Simpl-Cloud/` 副本、`R*_CHECK.json`、
  `CHANGELOG.md` 叙述性引用：历史快照，留在 git 里躺着。
- 两份历史台账 `docs/MODULE_NAMING.md` / `docs/NAMING_SEMANTIC_AUDIT.md`
  中**记录当时落盘名**的表格已恢复原值，另加指向本轮的指针，避免
  "历史记录被后续改名倒改"。

## 5. 回归验证

```
validate_imports.py --quick                        # 8/8
verify_pipeline.py --quick                         # 5/5 + 2 SKIP
(cd core/theory && python3 audit.py)               # 65/65 PASS
(cd core/theory && python3 verify_first_echelon.py)# 15/15 PASS
python -m simplcore.core.eval.equal_budget --dry-run  # 账本冒烟正常
pytest 8 个关键守护文件                              # 107 项全绿
`_OLD_TO_NEW` 5 个旧键 -> 新值；`mixer_kinds()` 8 个不变；
`run_phase1 is run_curriculum` 兼容别名有效；
`import simplcore.core.theory` 仍为真实包（THEOREMS15=15 / THEOREMS30=46 / ITEMS=65）
```

O(1)、纯度 100/100、二元三层守卫、三形式对偶、严格因果均未改动。
