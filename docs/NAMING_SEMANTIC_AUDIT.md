# 名实脱离审计与语义改名（第 2 轮命名清理）

> 分支 `exp/naming-semantic`，基于 `exp/naming-cleanup`（`3a107ee`）。
> 用户口径：再优化命名，检查**已有所有模块**的命名与其**真正实际实现**
> 是否脱离，脱离就整个模块改名；`sgc` 简写不许改；同时查云端新版本、
> 有则拉下来合并。

## 0. 云端状态

`git fetch origin` 无新对象：5 个分支（`main` `d785e77`、
`exp/naming-cleanup` `3a107ee` 等）与本地引用逐一一致，4 个归档 tag 不变，
`pushed_at` 对应本会话最后一次推送。**没有新版本，无需合并**；
本轮改动基于本地最新的 `exp/naming-cleanup` 直接推进。

## 1. 审计方法

对清理后树的 **387 个 `simplcore/**/*.py`** 逐一抽取：
文件名 stem ↔ docstring 首行 ↔ 顶层主类/主函数 ↔ 实际职责；
再对候选做全仓引用扫描（活跃代码/活跃文档 vs 历史证据），
只有「名字指向 A、实现是 B」或「编号已过时」才判脱离并整个改名。

## 2. 真正名实脱离（已修，共 9 个文件 + 1 处别名机制）

### 2.1 最严重：`core/theory` 被兼容别名静默抢占

`simplcore/core/_compat_aliases.py` 的 `_OLD_TO_NEW` 有
`"theory": "simplcore.core.eval.claims_audit"`。0.1-α 平铺拆分时
`theory` 是 `claims_audit` 的旧名；后来出现了**真实子包**
`simplcore/core/theory/`，而 `install()` 用 `sys.modules.setdefault`
在 `import simplcore.core.theory` 之前把别名写进 sys.modules ⇒
**`import simplcore.core.theory` 一直拿到 `claims_audit`**，
连 `validate_imports.py` 的「子包导入」自检都被蒙在鼓里。
同时 `_alias_package_submodules` 还会把 claims_audit 的子模块
挂到 `simplcore.core.theory.*` 命名空间下。

修复：删除该别名条目并写明理由；`claims_audit` 一律走正确路径
`simplcore.core.eval.claims_audit`（活跃代码本来就用这个路径，
零回归风险）。修复后 `import simplcore.core.theory` 得到真实包，
`THEOREMS15=15 / THEOREMS30=46 / ITEMS=65` 全部可读。

### 2.2 theory 层：编号过时 + 数字迭代命名

| 原名 | 实际实现 | 新名 |
|---|---|---|
| `ledger49.py` | **65 项**统一账本（49 是旧路线图编号） | `ledger.py` |
| `verify49.py` | **65/65 项**审计（46 定理 + 19 非定理） | `audit_ledger.py` |
| `verify15.py` | NT01..NT15 第一梯队一致性检查 | `verify_first_echelon.py` |
| `new_theorems15.py` | 15 个定理的陈述+解析证明 | `theorem_proofs_first.py` |
| `new_theorems30.py` | NT16..NT30 第二梯队证明 | `theorem_proofs_second.py` |

同步：`theory/__init__.py` 的 import、`audit_ledger.py` 内
`import verify_first_echelon as V15` / `import theorem_proofs_second as M`、
`verify_first_echelon.py` 内 `import theorem_proofs_first as M`、
`ledger.py` 内 `from theorem_proofs_second import`、
`theorem_proofs_second.py` 内 `from theorem_proofs_first import`、
三个 `verify_*` 的 docstring 引用、`theory_work/paper_tail_v3.py` 引用。
历史文档（`MANUSCRIPT_INDEX.md`、`REVISION_LOG.md`、`docs/THEOREM_30_AUDIT_49.md`、
`atlas/`、`paper/`）里的旧名是**历史叙述**，按 append-only 证据链保留。

### 2.3 training 层：`phase1` 阶段编号

`phase1_train.py` 实际是「packed 语料 → 课程窗口流 → StreamingTrainer」的
**课程执行器**（docstring 自称"Phase 1 训练执行器"，但代码与阶段无关）。
→ `curriculum_train.py`；函数名 `run_phase1` → `run_curriculum`
（文件末尾保留 `run_phase1 = run_curriculum` 兼容旧 checkpoint/脚本）；
`test_phase1_train.py` → `test_curriculum_train.py`。
同步 `core/__init__.py` 的 re-export、`_compat_aliases.py` 的
`"phase1_train": "simplcore.core.training.curriculum"`（**键保留**作
旧路径兼容，值指向新名）、`docs/MODULES.md`、`simplcore/lab/pilot.py` 叙述。

### 2.4 arch 层：缩写误导与 `registry` 误导

| 原名 | 实际实现 | 新名 |
|---|---|---|
| `cad.py` | `ContentAddressedSGC`（`sgc-d` 完整 mixer，delta 规则内容寻址） | `content_addressed.py` |
| `self_rewrite_registry_spec.py` | BoundedSelfRewrite 的**接线规范验证**（docstring 明确「NOT a mixer registration」，名带 registry 反成误导） | `self_rewrite_wiring.py` |

同步 `registry.py` 的 `from .content_addressed import` 与
`_MIXER_CLASS_PATHS` 的 `"sgc-d": ("content_addressed", ...)`、
`sgc.py` docstring 的类路径、`test_sgcd.py` 的 import、
`docs/BRANCH_MERGE_DECISION.md` 叙述。
**类名 `ContentAddressedSGC` 含 sgc 简写，按用户口径不改。**

## 3. 明确保留（不脱离 / 协议名 / 兼容层）

- **所有含 `sgc` 简写的文件名与注册名不动**：`sgc.py`、`sgc_u.py`、
  `snn_sgc.py`、`smm_sgc.py`、`verify_smm_sgc.py`、`sgc-d` 等一律原样。
- `gate2.py`：GATE-2 是**协议代号**（长上下文课程过半的 needle 召回测量门），
  名实一致、不是迭代脚步；`train/cli.py` / `main.py` / `test_gate2.py` /
  `docs/GATE2_NEEDLE.md` 共 88 处引用 ⇒ 保留。
- `GatedSpectralConv2` 类名带版本数字：属实现细节、与 checkpoint/测试广泛
  绑定，本轮不动，登记备案。
- 两个 `SimplCoreConfig`（`simplcore/config.py` 迁移契约配置、
  `simplcore/core/model/config.py` 主配置 + `configuration_simplcore.py` HF
  包装）：名字泛但各自名实未脱离，保留。
- `_compat_aliases.py` 的 `"phase1_train"` 键、`run_phase1` 别名：
  旧路径兼容，不是模块名，保留。
- 归档层（`atlas/`、`repro/`、`paper/` 含 `Simpl-Cloud` 副本、
  `CHANGELOG.md` 叙述性引用、`R*_CHECK.json`）：append-only 历史证据，
  旧名一律留在 git 里躺着。

## 4. 回归验证（改名后干净导出树）

```
python scripts/validate_imports.py --quick                 # 8/8
python scripts/verify_pipeline.py --quick                  # 5/5 + 2 SKIP
(cd simplcore/core/theory && python3 audit_ledger.py)     # 65/65 PASS
(cd simplcore/core/theory && python3 verify_first_echelon.py)  # 15/15 PASS
pytest 5 个关键守护文件                                    # 74 项全绿
`import simplcore.core.theory` → 真实包（此前被别名遮蔽）
`mixer_kinds()` 8 个不变；`run_phase1 is run_curriculum` 兼容别名有效
```

O(1)、纯度 100/100、二元三层守卫、三形式对偶、严格因果均未改动。

## 5. 入口

- 本台账：`docs/NAMING_SEMANTIC_AUDIT.md`
- 上一轮命名规范：`docs/MODULE_NAMING.md`
- 裁决/删除清单：`experiments/naming_cleanup/`

## 6. 后续：第 3 轮简化

本台账记录的是该轮（语义改名）**当时的落盘名**。随后又做了一轮包内冗余
后缀简化（`audit_ledger.py` → `audit.py`、`theorem_proofs_*` → `proofs_*`、
`curriculum_train.py` → `curriculum.py`、eval/model 包冗余 `_eval`/`_model`
后缀等），见 `docs/NAMING_SIMPLIFIED.md`。历史记录按 append-only 保留。
