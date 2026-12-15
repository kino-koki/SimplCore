# 剩余分支合并与 SGC 纯净性验收

> 把 4 条保留分支的实际内容合并进 main，唯一硬约束是 **SGC 纯度**；
> 其余工程口径（代际号、路径脱敏、证据链冻结、零既有源码改动）不作为本轮
> 过滤条件。合并前逐文件做定义级纯度审计，合并后真跑权威守卫。

## 1 合并规模

| 来源 | 新增 | 覆盖 | 说明 |
|---|---|---|---|
| `merged-with-delta` | 0 | 43 | 44 个重叠文件合入 43 个（排除 1 个，见 §3） |
| `a2-qwen3-06b` | 21 | 0 | 22 个独有文件合入 21 个 |
| `copilot/save-all-worktree-20261112` | 47 | 0 | 53 个独有文件合入 47 个 |
| `exp/sgc-purity-parity` | 0 | 1 | `pytest.ini` 加 `experiments/sgc_parity/tests` |
| **合计** | **68** | **44** | **112 个文件** |

**合并后的实质变化**：`registry.py` 登记 `sgc-d` → `cad.ContentAddressedSGC`；
`sgc.py` 增加 5 个子类钩子（基类恒等，前向逐位不变）与 `delta_state` 字段；
`config.py` 增加 `sgc_delta_*` 配置组并继续以 `get_mixer_spec` 做 mixer 白名单；
`configs/**.yaml` 成为规模唯一真源；`validate_imports.py` 自检改为逐份配方校验。

## 2 纯度验收（真跑）

| 判据 | 结果 |
|---|---|
| `scan_source_attention_free(simplcore/core)` | **0 命中**，`assert_source_attention_free=True` |
| `purity.py` 守卫定义者与 HEAD | **逐位一致**（未被覆盖） |
| `sgc.py` 定义级命中 | **0**；5 个基类钩子均 `return y / res / None` |
| `registry.py` | 无 `attn` / `hybrid` 注册串；`sgc-d` → `cad.ContentAddressedSGC` |
| `cad.py` 类级检查 | 源码 **0 个** `ATTENTION_SYMBOLS`，定义级 **0 命中** |
| `config.validate()` | 仍 `get_mixer_spec(self.mixer)`，无 attn 放行 |
| 本轮 93 个 `.py` 加严审计 | 真实定义级注意力实现命中 **0** |
| 落盘且在权威扫描范围的 18 个 `.py` | **0 命中** |
| 全仓编译 | **1027 个 `.py`**，0 错误 / 0 警告 |

`README.md` 新版明确写「没有注意力算子 / 无 Q/K/V、无 softmax、无 RoPE、
无位置嵌入表」，与守卫口径一致。`pytest.ini` 接入的隔离测试正是检查
「产品线不得导出 attention」，属于纯度加强。

## 3 为纯度明确排除的 7 个 `.py`

按主仓 `purity.py` 的 `_iter_source_impl_identifiers` + `_identifier_hit`
做**定义级**判据（字符串常量与注释不参与判定，与守卫口径一致），命中真实
实现名的文件一个不摘：

- `merged-with-delta/scripts/bench_streaming.py`：`reason_attn_every` / `attn_window`
- `a2-qwen3-06b/simplcore/migrate/convert.py`：`_merge_attention`
- `copilot/.../01_参考实现_ARCH_STEP8/simplcore_lm.py`、`04_上游SGC算子库_已替换/simplcore_lm.py`：
  `window_attn` / `decayed_attn` / `*_reference`
- `copilot/.../02_1.7B生产链路_V7/modeling_simplcore_v7.py`：`attention_mask`
- `copilot/.../03_架构演进_STEP3-6/train_real_lm.py`：`LinearAttentionReference`
- `copilot/.../04_上游SGC算子库_已替换/purity.py`：守卫旧副本（含全量禁用符号定义）

另有 **5 个 modified 不覆盖**（`a2` 的 `README.md` / `pyproject.toml` /
`simplcore/__init__.py` / `simplcore/__main__.py`，`copilot` 的 `README.md`）——
它们是落后 84/172 个提交的旧快照，覆盖等于回退而非合并，与纯度无关，按
「看着合并」的裁量权跳过。

## 4 三处自查如实登记

1. **目录折叠假阴性**：首版 `git status --porcelain` 只报 67 项，误以为
   48 个新增被忽略；`check-ignore` 全部返回空，改用 `-uall` 后 **112 项**
   （68 新增 + 44 覆盖）全部可见。是统计口径错，不是真隐藏。
2. **全树 89 处命中是既存历史层**：对全仓做加严定义级扫描会命中 89 个
   文件（`compat/`、`atlas/`、`repro/`、归档副本等），它们**不在本轮改动集**，
   也不在 `purity.py` 的权威扫描范围（排除 tests / `.trash` / `.archive`）。
   因此单独对本轮 112 个文件复核：93 个 `.py` 命中 0。
3. **串命中过严被收窄**：初版把「源码含 `q_proj` 等禁用符号串」也当排除条件，
   会误伤既有对照臂（`equal_budget.py` 带 `purity: allow-attention-reference`）
   与守卫自身的符号表定义；按 `purity.py` 明文口径收窄为**仅定义级**判定。

## 5 「其他不需要管」的代价登记（不隐瞒）

- `merged-with-delta` 的 `config.py` 版本删除了 `SelfRewriteConfig`（B8 config
  层接线）；`bounded_self_rewrite.py` 与 `arch/__init__.py` 的惰性导出仍在，
  但配置侧 opt-in 入口不在本版。这是合并的真实内容变化，不是纯度缺陷。
- 去代际号 / 路径脱敏 / 机读证据链冻结 / 零既有源码改动等工程门禁**本轮不作为
  约束**，44 个覆盖文件会带入分支侧口径；本轮不重跑那些门禁、不宣称它们全绿。
- **实例级 `assert_attention_free(model)`、`assert_registry_pure()` 与
  `test_sgcd.py` 回归需 torch** → `BLOCKED_NO_TORCH`，如实登记；本轮纯度结论
  来自源码级 AST 守卫与静态类级检查，不拿静态证明冒充真跑。

## 6 守恒与边界

112 个落盘文件与各自分支侧 blob sha1 逐位一致；零删除、零凭据串。
分支侧 MQAR 合成读数与「追平参考臂」表述按既有口径不并入自研证据链。
主链 226/226、定理 R、L2 质量轴 BLOCKED、严格 RSI `NOT_ACHIEVED` 不受本轮影响。
