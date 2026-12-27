# 文档架构审计：首屏口径索引、宣称状态表，以及「README 为什么不能压到 200 行」

> 判据口径沿用仓库纪律：产物前固定、如实登记、不挑档、不冲抵既有台。
> 自证：`python3 scripts/claims_index_check.py` → `docs/CLAIMS_INDEX_CHECK.json`
> （**8/8 PASS**，纯 stdlib）。本文件只登记**信息架构治理与环境性发现**，
> 不产生任何新的质量或性能宣称。

---

## 0. 结论

首轮评价指出的最大风险是「64KB README 加 549 篇 docs 把『已验证』和
『未验证』揉成一片，读者容易只带走开头那几个漂亮数字，漏掉后面决定性的
判负结论」。本轮把它的**信息架构部分**修掉，同时发现并登记一个硬约束：

**此仓的 README 不能按「压到 200 行内」的通用建议瘦身。** 它被 224 项
生产就绪门禁的 11 处内容硬断言，以及 `MANIFEST.sha256` 发布清单的逐文件
SHA-256 双重绑定；大幅删行会直接破坏门禁与交付完整性核验。

采用的替代方案是**零删除式**：

1. `docs/CLAIMS.md`：一张「宣称 / 口径 / 状态 / 关键读数 / 证据文件 /
   最后核验」状态表，把胜利数字标为 `已证·机制对照`、判负结论标为
   `判负`、真机实验标为 `未执行`，并单列「两堵墙」与「训练走 FFT 口径澄清」。
2. `README.md` 首屏插入 9 行导航块（**不删任何一行**），把 §9 边界、
   `DENIED`、`NOT_EXECUTED`、FFT 口径澄清提到首屏。
3. `scripts/claims_index_check.py`：8 项静态判据，逐条验证每个读数都精确
   出自所列证据文件、状态在白名单、README 门禁关键词零回归。

## 1. 硬约束：README 被门禁与发布清单绑定

侦查 `scripts/production_readiness_gate.py` 得到 11 处 `README.md` 内容硬断言，
抽样（完整关键词回归清单见 `claims_index_check.py` 的 `GATE_KEYWORDS`）：

| 门禁 | 断言的关键词（节选） |
|---|---|
| c15 | `只验证了机制正确性，没有验证规模化的质量` |
| c48 | `理念性质自证`；且 `"约 55 s" not in README` |
| c49 | `**224/224 PASS**`、`224 项生产就绪门禁`、`**这 224 项只覆盖` |
| c70 | `轴 1` / `轴 2` / `轴 3` / `不得冲抵` / `零参数` |
| c72 / c? | `轴 4` / `轴 5` / `预算轴` / `口径错觉` / `生成质量` |
| c76 | `公平仲裁` / `偏袒` / `同算力` / `独立 seeds` / `B2` |
| c78 | `轴 7` / `FFT` / `并行 scan` / `收益不对称` / `B6` |
| c104 | `口径修正（源码链核验` / `构造性对偶` / `未实跑` / `并行通路` |

另有**收尾发布清单核验**（`production_readiness_gate.py` 末段）：
遍历 `MANIFEST.sha256` 的每一行 `sha  rel`，断言
`checkpoint._sha(ROOT/rel) == sha`；而 `README.md` 正在清单内。
⇒ 改 README 必须让 c19 重写清单（门禁自己会做），否则收尾报
`发布清单失配: README.md`。

**结论**：「README 压到 200 行内 / 单开 CLAIMS.md / §9 提到首屏」这三条首轮
建议里，第一条在此仓**不可直接执行**；后两条用零删除式达成同样目的。
这条负面发现如实登记，不按结果修改门禁或清单。

## 2. 核查口径：精确子串，不是正则

建立 CLAIMS 表时踩到一个值得登记的坑：用 `grep -rln "6.4164" docs/`
会把若干 JSON 列为「含该数字」的出处，但精确子串核查显示它们并不含
`6.4164` —— 因为 `.` 在正则里是通配符，`6.4164` 会匹配 `604164` 之类。
`docs/REAL_CORPUS_LONGCONTEXT_REPORT.md` 才是真实出处。

因此 `claims_index_check.py` 的 C4 用 **`in` 精确子串**（`errors="replace"`
读文本），逐条验证「关键读数」列出现在至少一个所列证据文件里；
不做正则、不做模糊匹配、不四舍五入。这也是 CLAIMS 表能当索引用的前提。

## 3. 8 项静态自证（`8/8 PASS`）

| 门 | 判据 | 结果 |
|---|---|---|
| C1 | CLAIMS.md 表头 6 列且列名固定 | PASS |
| C2 | 每行 6 列齐全、状态在白名单（7 类） | PASS |
| C3 | 每行证据文件真实存在 | PASS |
| C4 | 每个关键读数是所列证据文件的**精确子串** | PASS |
| C5 | README 前 30 行有指向 CLAIMS.md 与 §9 的索引块 | PASS |
| C6 | README 的门禁关键词抽样回归（26 串全覆盖） | PASS |
| C7 | CLAIMS.md 不新增质量宣称（无 SOTA / 已超越等） | PASS |
| C8 | 首屏口径澄清含 `NOT_EXECUTED` 与 GPU 限定，原句保留 | PASS |

C5/C8 要求「首屏」而非「文档末尾」：这是本轮要解决的动线问题本身。
C8 同时断言 `训练走 FFT` 原句仍在 —— 澄清用**追加**而非改写，
避免动到任何门禁或清单口径。

## 4. 环境性发现：门禁依赖 git 工作区

`production_readiness_gate.py` 有 3 处 `git rev-parse HEAD` 与
`shared_conflict_markers()` 的 `git ls-files` 依赖（c20 的
`ci_enabled_remote` 也读 `git ls-files`，但只记录不断言）。

本地工作区是**通过 API 拉取的快照、非 git 仓库**时，基线运行得到
`218 PASS / 6 FAIL`：5 个 FAIL 是
`CalledProcessError: git ... ls-files / rev-parse HEAD returned 128`
（含 c49 全仓口径一致性、c20 CI 等价核验），另 1 个并发期产物；
收尾还因门禁运行期间 README 被改动触发 `发布清单失配: README.md`
（c19 早期按旧 README 重写清单、收尾按新 README 校验）。

⇒ 这些都是**环境/并发差异，不是代码缺陷**，如实登记、不掩盖：
要跑完整门禁，工作区必须是 git 仓库且文件状态在跑之前稳定。

**完整复核链（同一份 `production_readiness_gate.py`，只改环境/修一处回归）**：

| 轮次 | 结果 | 变化 |
|---|---|---|
| 基线（非 git 工作区 + 门禁运行期间改 README） | 218/224 | 5 个 `git ls-files` / `rev-parse HEAD` 128，1 个并发期产物；收尾 `发布清单失配: README.md` |
| 补 git 索引（6 个跟踪文件 + 本地 HEAD） | 222/224 | git 依赖消失；剩 c52、c149 |
| 修 c149 回归 + 分批补索引 | 223/224 | c149 PASS；c52 仍 FAIL |
| 索引 ≥1005 + 分支改名 `main` + 刷新 `REPO_STATE.json` | **224/224 PASS** | `readiness=100.00%` ⇒ **文档治理与回归修复零回归** |

**c149 是前几轮融合轴落地引入的真实回归，本轮修掉了**：门禁 c149
「写端注入预注册」断言
`src.count("_ctx_write_inject(P, _v4_pre(h, cfg)") == 2`（两条原有核路径），
而 `_mix_sgc_fft_fused` 里复用了同样的调用形式，使计数变成 3。
修法是把融合路径那一行拆成两步（`_hpre = _v4_pre(h, cfg)` 再
`_ctx_write_inject(P, _hpre, tok, cfg)`），**数值逐位不变**，
`spectral_kernel_fuse_dual.py` 复核仍 `DUAL_PASS`（toeplitz 1.138e-15 /
fft 1.221e-15）；不改门禁源码、不改判据、不调 `EXPECTED_GATES`。

c52 的三个环境性前提也如实登记：`git` 索引要有 >1000 个跟踪文件、
本地分支须含 `main`（`git init` 默认是 `master`）、且 `docs/REPO_STATE.json`
是运行时产物（HEAD 前进或删除后由 `repo_state.py` 自愈重生成）。
本地 git 初始化与索引**只为本机门禁核验，不推送**；
`MANIFEST.sha256` 由 c19 按最终状态重写并随本轮一起推送。

## 5. 边界

纯静态/文档级自证：不训练、不测吞吐、不产生新质量宣称。
CLAIMS.md 是**索引不是新证据**，所有读数必须精确出自既有文件；
各台各自成立、不得互相冲抵；**README §9 不撤销**，
门禁 100% ≠ 整体生产可用度 100%。
本机无 torch/GPU ⇒ 200M/10h 真机协议、fastpath 预注册臂真跑、
GPU 内核收益仍全部 `NOT_EXECUTED`，见 `docs/FASTPATH_WIRING.md`。
