# 分支合并决策（一次性审计，纯新增合入）

> **【主干收敛注记 · 2026-12-15】本文是历史设计 / 证伪 / 审计台账，数值与结论逐字保留，
> 但文中所述 mixer 名、opt-in 旋钮与源码路径**均已从当前主干移除或退役**：
> 注册表只剩 `sgc` / `sgc-h`（另含 `sgc-nogate` / `sgc-nolocal` 两个消融变体）；
> `sgc-d` / `sgc-bind` / `sgc-r` / `snn-sgc` / `srf`、`sgc_multi_scale` / MoK /
> `path_gate` 与 Qwen3 形状兼容层见 `atlas/legacy_mixers/`（兼容层按要求直接删除）。
> 当前主干口径以 `README.md` 与 `CLAIM_STATUS.md` 为唯一权威；开启退役旋钮会明确报错。
> 本文所有"已落地 / 可用 / 建议开启"等表述一律按**当时状态**读，不代表当前实现。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 对 `kino-koki/SimplCore` 全部 9 个分支做 ahead/behind、差异文件、重叠面与
> 口径冲突核对。结论：**只合并一条纯新增研究线**，其余分支逐条给出取舍理由。
> 本轮不改任何既有源码、不改 registry、不改判据、不删文件。

## 1 分支全景（真查 API compare/main...branch）

| 分支 | ahead / behind | 差异文件 | 裁决 |
|---|---|---|---|
| `chore/repo-slim` | 0 / 77 | 0 | 空差异，无内容可合 |
| `copilot/save-all-worktree-20261112` | 1 / 166 | 300（−19634） | 不合：298 个 Java 归档资产，与当前 Python 架构线无关 |
| `a2-qwen3-06b` | 3 / 78 | 26 | 不合：QKV 迁移工具与无注意力纯度口径冲突风险 |
| `exp/sgc-purity-parity` | 1 / 78 | 9 | 暂留分支：独立实验包，非主链能力 |
| `merged-with-delta` | 4 / 39 | 69（44 重叠） | **值得合但本轮不合**：见 §3 |
| `research/gated-readout-round14` | 3 / 39 | 39 | 已被 round26 覆盖（祖先） |
| `research/gated-readout-round18` | 1 / 30 | 39 | 已被 round26 覆盖（祖先） |
| **`research/gated-readout-round26`** | **1 / 26** | **83** | **本轮合入**：见 §2 |
| `main` | — | — | 基准 `6f56fd2` |

三个 readout 分支确认为**严格包含关系**（树级真比对）：
`r14 ⊂ r18 ⊂ r26`，共有 1894 / 2348 项，sha 相同 1886 / 2337，
「仅旧分支」恒 0。所以只取最末的 `round26`，不重复合并祖先。

## 2 本轮实际合入：`research/gated_readout/`

从 `round26`（`7863cda`）取回该目录 **83 个文件**，逐文件 blob sha1 与远端
**83/83 一致、0 缺失、0 多余**：

- 19 `.py`（8647 行）／31 `.md`／18 `.json`／15 `.png`
- 卫生审计：**0 token、0 硬编码绝对根、0 语法错误、0 缺 docstring、
  0 `import *`**；代际号字面量 260 处属研究层证据命名，按分层口径登记不剥离
- 该目录被 `.gitignore` 的 `research/` 规则覆盖，按仓库既有惯例 `add -f`
  纳入，未修改 `.gitignore`

**合入性质**：纯新增目录、**零既有文件改动、零删除、零重命名、
零逻辑行改动、零 relations 键改名**。模块默认关闭，只增改该一个目录，
不改 `simplcore/`、不改默认预设、不接 registry、不参与
`scripts/validate_imports.py` 的 8 项自检；纯 NumPy / CPU，无新依赖。

**为什么值得合**（读 `FINAL_LEDGER.md` / `INTEGRATION_SPEC.md` / `README.md`
逐项核对）：

1. **26 轮 toy 机制实验的唯一存档**：query 条件逐通道对角读出门，
   递推一行不改，LTI / FFT 对偶 / O(1) 状态 / 严格因果 / 纯度三层全部保住。
2. **把「为什么学不出来」量化成 5 层可证伪闸门链**：指纹容量
   `r ≳ 1.6·2logL`、门须学成近硬指针、乘性门 `mix∈[λ,1]` 最多 2×、
   习得 logit 门与需求剪刀差（存在 L*）、固定 LTI 延迟峰拟不出
   （`R²≤0 @L≥1024`）。
3. **与云端 v72 两条独立路线撞到同一处**：「便宜、内容寻址、大规模
   三者不可兼得」；本线独有增量是「定容 hash 旁路」这条**不破纯度**的
   绕开路径。
4. **自带红线清单**：不主张优于 Transformer / 最便宜 / 真实规模验证；
   5 条 `X-*` 实机闸门（等预算、heldout ppl、1M 长上下文、流式一致性、
   fused kernel 吞吐）**全部 BLOCKED**；`INTEGRATION_SPEC.md` 明写
   「规范 + NumPy 参考，尚未提供 PyTorch 运行时实现」，不得读成已融合进
   `simplcore/`。

这与主仓判定状态**自洽**：toy 等参配对不是质量结论，L2 真实质量轴
仍 BLOCKED，严格 RSI 仍 `NOT_ACHIEVED`。

## 3 为什么 `merged-with-delta` 值得合但没合

技术价值最高的其实是这条：独有 25 文件含
`simplcore/core/arch/content_addressed.py`（`ContentAddressedSGC`）、
`delta.py`（Delta 规则矩阵状态内容寻址）、`eval/mqar.py`、
`tests/test_sgcd.py`、`configs/**` 分层与 `docs/CONFIGS.md`；
其 registry 已登记 `sgc-d` 与 `_build_sgc_d`。5 个核心模块审计：
语法 OK / 有 docstring / 0 token / 0 绝对根 / 0 代际号，质量达标。

**但它不是纯新增**：69 个差异文件里 **44 个与 main 重叠**，涉及
`registry.py`、README、配置层、eval 与既有脚本；`content_addressed.py`（原 `cad.py`）/ `delta.py`
是 `import torch` 的运行时实现，本沙盒无 torch，无法做合并后回归
（`test_sgcd.py` 263 行、`mqar.py` 421 行都跑不起来）。

因此裁决为 **「值得合，但需维护侧真合并 PR + 有 torch 的目标机复跑」**：
本轮若强行 cherry-pick，等于在没有回归能力的情况下改 44 个既有文件，
会把「零既有源码改动」这条可核对的守恒性打掉。登记为**未清合并债**，
不假装完成、不删分支。

其余分支的取舍同理：`a2-qwen3-06b` 有 `qkv_init.py` / `qwen_spec.py` /
`weight_map.py` 等 QKV→SGC 迁移工具，与主仓「无 Q/K/V」纯度声明存在
口径冲突风险，且 4 个重叠文件需人工裁决；`exp/sgc-purity-parity`
是 1 commit 的独立实验包（8 文件），保留在分支即可。

## 4 验收

门禁 `repo_hygiene.py`：**961 个 .py 编译**，0 syntax_errors /
0 syntax_warnings / 0 token / 0 残留绝对路径 / 0 缺 docstring /
0 `__init__` 缺 `__all__` / 0 系统模块命名违规；
**363 核心模块 AST 等价，不一致 0**；26 包 0 悬空符号、`import *`=0；
分层 system 363 / engineering 163 / 只读历史层 435；
幂等段 **15 项判定字段稳定**，`cloud_head` 与 `outcome` 两个运行时快照
随 HEAD / 工作树合法变化。

## 5 合入后复查：门禁范围外的一处残留（如实登记，不剥离）

对本次提交的 diff 做裸串核对，发现 **12 个 `.md` / 132 处**
`/data/workspace/sbam_experiment`，全部是「总报告_第 N 轮.md」里
§7「文件与复现」的 `cd ...` 命令文本，不是可执行代码字面量。

三点口径：

1. 门禁 `absolute_root_left` 的适用范围**写死为 `.py` 代码内**，不覆盖
   md 正文；所以上面 961 个 .py 全绿与这 132 处残留**同时成立**，不是
   门禁漏报，也不是把失败洗成通过。
2. 主仓 HEAD 本来就有同类残留（`research/axis_sweep/` 下 2 份历史
   md/json 含 `/data/workspace`），此前路径脱敏只针对 184 个研究脚本里
   的 `.py` 字面量并按 `SIMPLCORE_AXIS_ROOT` 参数化；**只读历史层文本
   按分层口径保留**，与既有口径一致。
3. 本轮是「分支原样合入」，83 文件 blob sha1 与远端逐文件一致是最硬的
   守恒证据；为这 132 处记录性文本改动存档，会把这条证据打掉，收益不抵。

**0 token / 0 凭据**（`ghp_` 类串命中 0）。若日后要把只读历史层文本
也纳入脱敏，应作为独立维护侧任务并显式登记 sha1 变化，不夹带在合并里。

---

主链 226/226、定理 R、8.0× 缺口、L2 与级联 BLOCKED 全部不受影响；
严格 RSI 仍 `NOT_ACHIEVED`，本轮是分支资产合入与工程优化，不是实证轮次。
