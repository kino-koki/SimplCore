# 分支合并后的工程收口：规则过度改写修复与接线回归

> **【主干收敛注记 · 2026-12-15】本文为历史设计 / 契约 / 前哨 / 收口报告，
> 正文数字与结论逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` /
> ``sgc-h``（另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` /
> ``sgc-bind`` / ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK /
> ``path_gate`` 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``
> （兼容层按要求直接删除）。唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 上一轮把 4 条分支内容以「纯度为唯一硬约束」合入，44 个覆盖文件重新
> 带回了旧口径文本。本轮把两套门禁的**规则本身**修好、补回被合并覆盖掉的
> opt-in 接线，并复核纯度不变。

## 1 ★ 核心发现：规则在新合入语料上会破坏语义

直接复跑既有门禁得到 `ALL_GREEN`，但 diff 显示它写坏了**技术内容**：

| 文件 | 被破坏的内容 |
|---|---|
| `simplcore/migrate/capability.py` | `T1`–`T5` 审计判据编号 → `earlier results`，且对齐空格被压掉，表格塌成 5 行同前缀 |
| `simplcore/core/eval/mathproof.py` | 「后 `T2` 个位置」的**张量长度变量** → 「后 既有实验 个位置」 |
| `simplcore/core/eval/longctx_eval.py` | `S5`/`S7` 闸门 ID、`S7` 字段、信息论账标签被替换 |
| `simplcore/core/eval/equal_budget.py` | `S4-equal-token-ppl` 展示项 ID |
| `simplcore/core/eval/throughput_eval.py` | `S3-decode-10x` 展示项 ID |
| `simplcore/core/model/config.py` | `#: R3` 的 `#` 后冒号被当空注释符号削掉 |
| `.../grounding.py` | 引文「"我认为我有依据"」→「"维护侧认为我有依据"」 |
| `REVISION_LOG.md` / `SMM_SGC_SELF_EVOLUTION.md` | 「外部输入要求「XXX」」整段（含引号内的技术指令）被替换成「外部输入」，句子断裂 |

根因不是新文件脏，而是**规则过宽**：`T/S/G/B + 数字` 在这批文件里是
协议 ID、定理槽位、张量变量和表格键，不是迭代轮次号；「引用用户原话」
规则把引号内容一并吞掉；「第一人称」规则不区分叙述与引文。

**处置**：从干净 HEAD 恢复全部被改文件，收窄规则后重跑；10 项破坏清单
逐条回读确认全部消除。全量过度改写 diff 另存只读证据，不进仓库。

## 2 四处规则收窄（工具本身被修好）

1. `repo_hygiene.py`：`TAG` / `OPEN` 的匹配原子限定为 `R\d{1,3}` 轮次号；
   `CLUSTER` 仍允许 `/`、`·` 分隔的 `T/G/B/S` 跟在 R 之后被整簇吃掉。
   裸 `T2`、`S7`、`B2`、`G4` 整行不进入改写。
2. `repo_hygiene.py`：空注释冒号折叠只在「`#` + 标点且无内容」时生效，
   Sphinx `#: ` 字段注释保留冒号与空格。
3. `clean_session_metadata.py`：「引用用户原话」改为捕获组替换
   `外部输入要求「…」`，去掉会话主语但**保留被引用的技术内容**。
4. `clean_session_metadata.py`：「第一人称叙述」改为行内引号感知回调，
   当前行处于未闭合引号内的「我」按引文原样保留。

**收窄前后实测**：去迭代号由 **8 文件 / 26 行 / 28 标记** 降为
**3 文件 / 6 行 / 6 标记**，这 6 处全是 `R2`/`R3` 轮次号；元数据清理
**4 处**全为中性化叙述（第一人称 2、外部输入要求 2），无内容删除。
脚本复跑返回 **0 文件 / 0 处替换**，收敛幂等。

**第五处收窄是验证器自身盲点**：残留审计原先用裸正则 `findall` 计数，
清理回调已正确保留的引文「"我认为我有依据"」仍被算成 1 处残留，
使 `residual_audit.gate=FAIL`。改为与清理共用行内引号感知的命中计数后，
门禁 `ALL_GREEN`、可清理残留 0；不是把真漏网洗成通过，而是让门禁口径
与已收窄的清理口径一致（`protected_semantics` / `json_evidence` /
`tool_rules` / `governance` 各层豁免计数不变）。

## 3 补回被合并覆盖的 opt-in 接线

合并版 `config.py` 来自 `merged-with-delta`，不含 `SelfRewriteConfig`；
`model.py` 也不含 `attach_self_rewrite`。`bounded_self_rewrite.py` 与
`arch/__init__.py` 的惰性导出仍在，配置侧与模型侧入口却断了。本轮补回：

- `SelfRewriteConfig`（`enabled=False` / `primitive_space_size=6` / `graded_keys=()`）
- `SimplCoreConfig.self_rewrite` 字段 + `validate()` 的启用即要求 `graded_keys` 检查
- `SimplCoreBlock.attach_self_rewrite(ledger)`，函数体与接线落地版**逐字 AST 等价**

**纯度不受影响**：该账本不是 mixer、不进 `registry.py`（文件内 0 处
`self_rewrite`）、默认 OFF、无默认调用方、无逐 token 路径变化；
`sgc-d` 登记与 5 个基类恒等钩子原样保留。

## 4 门禁读数与如实登记

收窄后门禁给出 **`NEEDS_REVIEW`**：385 个核心模块 AST 等价中
**2 处不一致**，正是本轮补接线的 `config.py` 与 `model.py`；
`all_green=False` 与 `system=False` 同源。这是**预期内的真逻辑改动**，
不是回归，也不把判据放宽成全绿；等价证明相对 HEAD，提交后复跑即自然
恢复 `ALL_GREEN`（见 §6）。其余：26 包 0 悬空符号、`import *`=0、
1027 个 `.py` 编译 0 错误 0 警告、935 个 `.json/.jsonl` 证据链
与 HEAD 逐位不一致 0。

**权重根参数化 2 文件**：`swarm/demo_pool.py` / `hotswitch.py` 里合并
带回的 `/home/user/sn9b/weights` 改为 `_WEIGHTS_ROOT` + 显式子路径；
设 `SIMPLCORE_WEIGHTS_ROOT` 可逐位复现历史位置，默认根在本沙盒不复现
历史 `/home/user`（`HOME=/home/box`），按既有口径只登记不伪装。

## 4.1 提交后复跑暴露的第六处自查

首次提交（`2b9a3be`）后复跑门禁，核心 AST 等价已恢复 0 不一致，
但 `verdict` 仍 `NEEDS_REVIEW`、`system=False`：残留检测 `round_tag_residual`
在 `gate()` 与 `layers()` 里各留了一份**旧宽正则**（含 `T/S/G/B + 数字`），
把 20 行技术 ID 当迭代号残留。与 §2 已收窄的清理规则不再是同一口径。

两处 `ROUNDTAG` 一并限定为 `R\d{1,3}`（文件名级 `FILENAME_TAG` /
`TAGFN` 不动，其 system 层违规数本就是 0）。收窄后门禁：
`round_tag_residual=0`、`all_green=True`、`system=True`、
385 模块 AST 等价 0 不一致、`ALL_GREEN`。同样是**验证器口径校准**，
不是放宽判据，也没有改任何合入文件。

## 5 纯度复核

`scan_source_attention_free(simplcore/core)` **0 命中**、断言 True；
`purity.py` 与 HEAD 逐位一致；`registry.py` 无 `attn`/`hybrid` 注册串、
`sgc-d` → `cad.ContentAddressedSGC` 仍在；`config.validate()` 仍走
`get_mixer_spec`；`cad.py` 源码 0 个禁用符号、定义级 0 命中。
实例级 `assert_attention_free(model)` 与 `test_sgcd.py` 回归仍需 torch，
`BLOCKED_NO_TORCH`，不拿静态证明冒充真跑。

## 6 守恒与边界

零文件删除、零凭据串；机读证据链冻结；分支侧 MQAR 合成读数仍不并入
自研证据链。主链 226/226、定理 R、L2 质量轴 BLOCKED、
严格 RSI `NOT_ACHIEVED` 全部不变。
