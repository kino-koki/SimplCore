# 第九阶段：流式视图完整性、结构性张力与仓库元数据对账

> 数字来自 `results9.json`，由 `run_lab9.py` 复现（约 3 秒）。本阶段**仍未执行 torch**；E43/E44 是 numpy 影子公式对拍，E45 以用户提供的 GitHub 仓库页为唯一真源做文本对账。

---

## 0. 又抓到两处真缺口，而且是最要命的那类

上一阶段说"交接包能表达 P3 判的对象"——其实只说对了一半。把 `sgc_torch.py` 的 `step()` 与 `forward()` 逐项排一遍：

| 项 | `forward` | 修复前 `step` |
|---|---|---|
| 谱核 IIR / FFT | ✅ | ✅ |
| 短程深度因果卷积 `loc` | ✅ | ❌ |
| 逐通道瞬时项 `inst_scale` | ✅ | ❌ |
| LayerNorm | ✅ | ❌ |
| 定容表**写入** | ❌（`write_batch` 从未调用） | ❌ |
| 定容表读出注入 | ✅（但 bank 恒空 ⇒ 恒为 0） | ❌ |
| `local_read_*` | ✅ | ❌ |
| `POLE_BANK` | ✅（FFT 卷积） | ❌ |

**两个结论**：其一，`step()` 连**关闭融入时**都不等于 `forward()`，此前 E29 报的 2.2e-8 只是"谱核部分"的对拍，剥离了其余项；其二，`forward()` 从不写入定容表，bank 永远是空的，融入路径在训练时**等于没生效**——E38 的 11/11 检查验的是"公式写对了"，没验"这条路径会不会真的跑起来"。这两条都不会被 py_compile、AST 纯度或静态融入审计发现。

README 的核心卖点是「训练走 FFT、推理走 O(1) IIR 流式」，所以这两处不是小修补，是**卖点是否成立**的问题。

---

## 1. E43：补齐完整流式视图，五档对拍全过

### 修复

- `init_state()` 从单个谱态扩展为**完整 O(1) 状态 dict**：`spectral (B,M,D) complex64`、`local_hist (B,D,3)`、`read_hist (B,D,k-1)`、`pole_bank (B,4,D)`；全部只由 `(M,D,K,4)` 决定，与 L 无关。定容表本身是模块 buffer，不入 state。
- 新增 `_causal_tap()`，与 `F.conv1d(F.pad(...), w, groups=D)` 同构的 O(1) 递推。
- `step()` 逐项补 6 个分支；`POLE_BANK` 用 4 个常数 ρ 的一阶递推，等价于 forward 中 4 次 FFT 卷积求和。
- `forward()` 在 `enabled` 时先 `bank.write_batch(c, x)`（§6 scatter_/cummin 语义）再 `read(c)`。

### 对拍（numpy 影子按源码逐行翻译，固定 seed）

| enabled | blend | gain | pbg | 相对误差 | bank 占用槽 |
|---|---|---|---|---|---|
| False | 0 | 0 | 0 | 8.00e-8 | 0 |
| True | 0.1 | 0 | 0 | 7.69e-8 | 41 |
| True | 0.1 | 4 | 0 | 8.89e-8 | 42 |
| **True** | **0.1** | **4** | **24** | **9.97e-8** | 46 |
| True | 0 | 0 | 0 | 8.09e-8 | 40 |

**五档全部 < 2e-5，全旋钮开满时仍是 1e-7 量级。** 完整 mixer 的整段 forward 与逐步 step 现在确实逐项对应，且状态 O(1)。

途中修了一次自己的影子实现：POLE_BANK 的 FFT 输入误加了长度 L 的零前缀，导致该档误差 1.518；改成 `rfft(u, n=2L)`（与 torch 版 `xl` 一致）后降到 9.97e-8。**是影子写错，不是交接包写错**，登记在案。

---

## 2. E44：一个此前没人提过的结构性张力（定量钉死）

把 §1.1 与 §6 放一起读，有个此前所有阶段都绕过去的矛盾：

- §1.1「高频碰撞槽选择性淘汰」：每槽 `freq` 计数，**累计碰撞到 θ 才替换** → 顺序依赖，哪次碰撞先到 θ 决定谁被替；
- §6「算子为 `scatter_ + cummin + gather`，整段训练与流式递推逐位一致」→ `cummin` 只表达**每桶最早写入胜出**，无法向量化表达"累计碰撞后的替换"。

用同一组权重扫 θ，比"向量化胜者"与"逐步 freq 淘汰胜者"：

| θ | 占用槽 | 最大碰撞 | 实际替换次数 | 胜者不一致 | 向量化等价 |
|---|---|---|---|---|---|
| 2 | 37 | 6 | **17** | **10** | ❌ |
| 4 | 41 | 5 | **1** | **1** | ❌ |
| 8 | 42 | 3 | 0 | 0 | ✅ |
| 256 | 46 | 3 | 0 | 0 | ✅ |

**替换次数与不一致数严格同向**：只要淘汰触发，§6 的逐位一致就不成立；θ≥8 或负载低时两者重合。这解释了为什么 E35（向量化写入 vs 逐步 insert-if-absent）与 E43（完整 forward vs step）都能对拍成功——**它们都在"不触发 freq 淘汰"的条件下**。

所以 §6 那句 `fp32 实测 <6e-7` 有隐含成立条件。已写进 `PREREG_REALTRAIN.md` 的 P4 与失败预期第 5 条：真机上需显式记录 θ 与每桶碰撞计数；一旦淘汰触发，训练整段视图与流式逐步视图按 P5 隔离，**不得报"逐位一致"**。

这不是宣称 README 有错，而是登记两套机制的设计张力：实现上要么流式禁用淘汰（削弱 §1.1）、要么训练改逐步（违反 §6 无循环），二选一各有代价，需项目方定夺。

---

## 3. E45：GitHub 仓库页面元数据 / 文件树对账

以用户提供的仓库页为唯一真源，6 项元数据全 PASS：

| 项 | 结果 |
|---|---|
| 0 stars / 0 forks / 12 commits / 1 branch | ✅ 与前几阶段陈述一致 |
| 最新提交 `c7c8c56`、Dec 17 2026、Fusion Bot | ✅ |
| Apache-2.0 license | ✅ |
| Topics 含 `language-model` / `attention-free` / `spectral-convolution` / `streaming-inference` | ✅ 支撑"是文本模型架构""无注意力"两条定位 |
| About 描述含「训练走 FFT」「O(1) IIR 流式」 | ✅ 与 §1 架构一句话一致 |
| `github.com/kino-koki/SimplCore-Phase` 外部引用 | ✅ 对应 README「历史产物已移出，可从 git 历史取回」 |

**29 条 README 引用路径的顶层目录/文件在页面树中全部可见**（`docs/`、`scripts/`、`configs/`、`atlas/`、`experiments/`、`simplcore/`、`MANIFEST.sha256`、`COLDCHECK.json`、`CLAIM_STATUS.md` 等），`not_in_tree = []`。治理文件在树中的 6 个：`CHANGELOG.md`、`CLAIM_STATUS.md`、`COLDCHECK.json`、`MANIFEST.json`、`MANIFEST.sha256`、`REVISION_LOG.md`。

**但页面只给文件名，不给内容**：所有治理文件与子目录内容一律记 **SKIP 不记 FAIL**，沿用 README §2「SKIP 说明本机没备料」的口径；`-Phase` 外部仓库未取回，同样记 SKIP。`NOT_IN_PAGE_TREE` 若出现也只表示 GitHub 折叠树未展开，不等于文件不存在——本轮恰好没有。

---

## 4. E46：全量回归

| 项 | 结果 |
|---|---|
| `py_compile`（sgc_torch / train_real / run_lab9） | PASS |
| `purity_guard` | **11/11**，`SGC (LTI 谱卷积, 无 KV cache)` |
| E38 融入路径审计重跑 | 全 PASS |
| E27 五条（禁用标识符 / softmax / 状态不含 L） | PASS |
| **`step` 六项完整性静态检查** | PASS（`local_hist` / `inst_scale` / `bank.write` / `bank.read` / `pole_bank` / `self.norm`） |
| **`forward_writes_bank`** | PASS |
| `MANIFEST.sha256.local` | 33 文件重算 |

---

## 5. 九阶段收口

| 维度 | 状态 |
|---|---|
| 内核 | C1–C6 未动；purity_guard 11/11（E46 回归） |
| 交接包 | 语法 / AST 纯度 / 数学等价 / 融入路径 / **完整流式视图** 五层全过 |
| 流式对偶 | 完整 mixer 五档配置 **8.0e-8 ~ 1.0e-7**，状态 O(1) |
| 结构性张力 | **E44 新发现**：freq 淘汰顺序依赖 vs 向量化 cummin，定量钉死并写进 P4/P5 |
| README 对账 | 32 条 + 仓库页元数据 6 条 + 引用路径 29 条 |
| 契约 | 预注册 A/B/C 命令与 README §7 逐字对齐，P1/P4/失败预期按 E43/E44 更新 |
| 证据图谱 | v2：C8 OPEN（收口后复现）+ C9 EXTERNAL_EVIDENCE（云端闸门已过） |
| 可复现 | canonical 清单 + 核心 JSON 逐位一致 |

九轮九次自我修正（命中率解析式、freq 斜率噪声、初版纯度审计、核误差上界、闸门归因、数值秩容差、结论骨架、退役 token 判据、影子 POLE_BANK 输入），没有一次靠放水。

**本环境能做的确实做完了**：交接包不仅公式对、融入路径通、命令对齐，连**推理侧的每一项都有 O(1) 流式对应**，并且把这个对偶的成立条件（不触发 freq 淘汰）也标了出来。剩下唯一动作仍在真机：

1. 跑 `PREREG_REALTRAIN.md` 的 A（云端基准）与 B（收口后实现），填 P1–P5 判定表；
2. P3 判定 `sgc_h_long_enabled` 原地融入后统一档真训口径结论是否仍成立；
3. E44 的张力需项目方定夺（流式禁用淘汰 or 训练改逐步）；
4. 128k 预算档、独立 paper 语料档、350m/1b/3b 与标准评测集，仍是 README 自己登记的空白。

定位保持：**一份把假设、反例、失败配置、口径边界与容量上限全部留痕的架构研究实现**。

---

## 6. 复现

```bash
cd /data/workspace/sgc_lab
python purity_guard.py                # 11/11
python run_lab8.py                    # 第八阶段
python run_lab9.py                    # 第九阶段 ~3s -> results9.json
```

新增：`run_lab9.py`、`results9.json`、本报告；`sgc_torch.py` 补齐完整流式视图与训练写入，`PREREG_REALTRAIN.md` 按 E43/E44 修订 P1/P4/失败预期。
