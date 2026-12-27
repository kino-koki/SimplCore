# 第七阶段：以 README 原文为基准的全量对账（含一处重大口径更正）

> 数字来自 `results7.json`，由 `run_lab7.py` 复现（约 8 秒）。本轮**仍未执行 torch**；用户提供 README 原文后，做的是「把前六阶段的每一句话拿回原文对账」，而不是再造第七个改进方案。

---

## 0. 本轮最重要的事：更正一个持续六轮的误读

前六阶段我反复说「**等预算闸门未过**」「**端到端真训未执行**」，并把两者绑在一起当同一个缺口。拿到 README 原文后对账，发现这是错的：

> README §1.1 原文：`mixer="sgc"` 在 `ALL_GATES_UNIFIED.md` 里承载的是 **`sgc_u_*` 统一档真训读数**，与本节的机制对照是不同口径，不得互相冲抵。
>
> README §7 原文：**首张过全部闸门的真实语料等预算表见 `docs/FIRST_FULL_GATE_TABLE.md`**；结论「在合格的小规模口径下优于同预算 RoPE Transformer（当前主干 sgc + `sgc_u_*` 统一档）」。

也就是说：

| 我之前说的 | 原文实际 |
|---|---|
| 端到端梯度真训未执行 | **云端已执行**（`sgc_u_*` 统一档真训读数） |
| 等预算闸门未过 | **已过**（`FIRST_FULL_GATE_TABLE.md`，真实语料 3 seeds 参数对齐） |
| E12 的 +0.063 是闸门读数 | E12 是我**自建的窗口 attention 方向性对照**，与 README 闸门无关 |

**正确的缺口只有一个**：2026-12-16 收口后 `mixer=sgc` + `sgc_h_long_enabled=true` **这份原地融入的实现**尚未真训；README 自己也写「新主架构的端到端梯度真训尚未执行，不冒充默认配方」。所以 `PREREG_REALTRAIN.md` 的定位已从「第一次真训」改成「**在收口后实现上复现云端真训口径的结论**」，P3 主判据、判定表、失败预期第 3 条全部同步更正。

这是七轮里第七次修正自己的表述，也是**唯一一次改的是结论骨架而非判据细节**。前面把机制对照口径的谨慎，误用成了对整个项目真训状态的判断。

---

## 1. E33：32 条 README 声称逐条对账

| 状态 | 数 |
|---|---|
| verified（前六阶段已验证） | 13 |
| by_design（本台设计/尺度差异，非缺陷） | 5 |
| divergent（本台读数或前六阶段表述与原文有偏差） | 4 |
| not_tested（明确未覆盖） | 4 |
| partially | 1 |
| 本轮补齐（→ E34 / E35 / E37） | 5 |

四条 divergent，除上面的重大更正外：

- **§1.1「高频碰撞槽选择性淘汰破除表满饱和」**：E24 用 1200 配对样本证伪，freq−first 的 CI95 全跨零，渐近律 `h(λ)` 不变。口径差异（大特征域、单位化校验门、显式假绑定）已在第四阶段登记，**不宣称 README 错误**。
- **§6「last-occurrence 覆写三 seed 崩到 0.0189」**：本台 last 臂未显著更差，同样属口径差异。
- **§7 等预算结论**：与重大更正同源。

四条明确 `not_tested`：6.4164/6.4499/6.5225 那组 UD 6 语种 bpc 绝对值（本台 V=32 合成语料不可比）、350m/1b/3b 与 FLORES/XTREME/MMLU、`analytic_params()` 参数账、128k 预算档与独立 paper 语料档。**不把"没测"包装成"没过"**。

---

## 2. E34：§1.1 五项机制里没验过的三项，补齐

### 严格逐槽校验门

`sigmoid(12·(dot/√16 − 0.5/√16))`，决策边界在 **dot=0.5**（`dot/√t = 0.5/√t`）：

| dot | 0 | **0.5（边界）** | 1 |
|---|---|---|---|
| 放行率 | 0.1824 | **0.5000** | 0.8176 |

不同 key 的随机单位向量点积≈0，实测**放行率 0.0222**；同 key（加 0.05 扰动）平均放行率 **0.8063**。README 说「压住云端默认 bias=0 时碰撞槽约 0.64 的半幅放行」——严格单位化后压到 2.2%，**机制方向一致**，但 0.64 是云端 tag 分布的经验值，绝对值不可直接对照。

### 固定实极点基组

`POLE_BANK=(0, .5, .9, .99)`，`pb_i = ρ_i·pb_i + (1−ρ_i)·x`：

- 状态 `4·D·4 = 512 B`，**与 README「状态只多 512 B」逐位一致**；
- `ρ=0` 退化验证：`ys[:,0,:] == x` 成立（逐通道瞬时项）；
- LTI 判据：对 `2.5x` 的响应与 `2.5×` 响应之差 **4.77e-7**（fp32 舍入量级）→ 线性时不变成立；
- 核尾在 l=64 时仍按 `ρ^l(1−ρ)` 衰减，与阻尼振荡基 θ=0 退化一致。

### 谱态融合 sgc_blend

`y = (1−blend)·spec + blend·hash`，未命中 `hash=0 ⇒ y=0.9·spec`，**实测逐位成立**：不是硬切，是按 blend 平滑退回谱态。召回台 blend=0.1 会使相对 sgc-h 的差从 +0.056 掉到 −0.090（README 已证伪），本台 E21 的分组融合以 mse 权重自动吸收了这处互斥。

---

## 3. E35：`scatter_ + cummin + gather` 向量化写入逐位一致

README §6 声称算子为 `scatter_ + cummin + gather`、「整段训练与流式递推逐位一致（fp32 实测 <6e-7）」、「长序列训练无 Python 逐步循环」。本台验证的是**写入规则**的向量化等价：

```
mat[T,S] = BIG;  mat[arange(T), bucket] = arange(T)      # scatter_
first = minimum.accumulate(mat, axis=0)                   # cummin（最早写入胜出）
vec_val[occupied] = vals[first[-1][occupied]]             # gather
```

| K | T（绑定数） | 占用槽 | mismatches vs 逐步 insert-if-absent | 向量化循环数 |
|---|---|---|---|---|
| 16 | 80 | 53 | **0** | 0 |
| 64 | 128 | 68 | **0** | 0 |
| 256 | 320 | 103 | **0** | 0 |
| 1024 | 1088 | 121 | **0** | 0 |

**四档全部逐位一致**，`max_abs_diff=0`，写入侧「无 Python 逐步循环」成立。这与浮点读出对偶的 `<6e-7` 是**不同层面**：前者验写入规则，后者验数值，两者互补；前六阶段的 9.56e-7 / 2.2e-8 已覆盖后者。

---

## 4. E36：§2 八项自检 + verify_pipeline 14 项的覆盖映射

| 覆盖 | 数 |
|---|---|
| verified | 7 |
| partially | 4 |
| not_tested | 2（configs validate、ckpt 往返） |
| SKIP（README 明确缺料记 SKIP 不记 FAIL） | 2 |
| by_design（本台是独立 numpy 实验台，非 simplcore 包） | 2 |

**E36b 补检**：README §5 要求退役旋钮「明确报错，不做静默忽略」。静态检查 8 个退役旋钮名（`sgc_multi_scale`/`num_kernels`/`path_gate`/五个 mixer）在实验台源码里的出现情况，`silent_accept_hits = []`，PASS。

已验证的 7 项集中在纯度三层、FFT/IIR 对偶、严格因果、状态恒定、分块、流式——**正是本台能覆盖的算子层**；教师侧 5 项、语料侧 4 项按 README 治理规则记 SKIP，不记 FAIL。

---

## 5. E37：MANIFEST.sha256 精神，产物自身可复现

给 19 个产物（源码、实验台、六份 results、purity_report、预注册）生成 SHA-256 清单，落盘 `MANIFEST.sha256.local`。

逐位复现自检：重跑 `run_lab6.py` 后比对 `results6.json`——

- 逐字节哈希：**不同**（`meta.seconds` 是墙钟时间，必然不同）；
- **剔除 meta 后核心 JSON 哈希：相同** ✅。

所有实验台固定 `np.random.default_rng(seed)`，数值读数可逐位复现，墙钟字段除外。**没有把"字节不同"含糊过去，而是给出真正的复现判据并实测通过。**

---

## 6. 七阶段收口

| 维度 | 状态 |
|---|---|
| 内核 | C1–C6 未动；purity_guard 11/11；E27 5/5；E29 数学对拍 6/6 |
| 交接包 | 语法、AST 纯度、数学等价三层全过 |
| README 对账 | 32 条声称：13 verified / 5 by_design / 4 divergent / 4 not_tested / 5 本轮补齐 |
| **重大更正** | **云端已有 `sgc_u_*` 统一档真训读数、等预算闸门已过；缺口只是收口后实现的真训复现** |
| §1.1 五项机制 | 五项全覆盖（三项本轮补齐） |
| §6 算子 | scatter_/cummin/gather 向量化写入四档逐位一致 |
| 自检覆盖 | 8+14 项映射完成，退役旋钮拒绝静态 PASS |
| 容量 / 数值 | `K*=1.59·S`、`u/√(1−ρ²)`、谱态 fp32 |
| 证据图谱 | 8 条 claim，C8 唯一 OPEN（**已按重大更正重述**） |
| 可复现 | 19 产物 SHA-256 清单 + 核心 JSON 逐位复现 PASS |

七轮、七次修正自己的判据或表述，最后一次改的是结论骨架——**这轮的价值不在新增方案，在于把前六轮的每一句话拿回原文称过一遍**。前六阶段所有"冻结混合器口径"的谨慎仍然有效，但那是对**机制对照**的口径约束，不能外推成对整个项目真训状态的判断。

**修正后的唯一缺口**：在 torch + CUDA + README §3 打包语料 + 同预算 Transformer++ 参考臂下，按已更正的 `PREREG_REALTRAIN.md` 跑 P1–P5，判「收口后 `sgc + sgc_h_long_enabled` 能否复现云端 `sgc_u_*` 统一档的真训口径结论」。128k 预算档翻盘、独立 paper 语料档统计可分、350m/1b/3b 与标准评测集，仍是 README 自己登记的空白。

---

## 7. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab.py ... run_lab6.py     # 前六阶段
python purity_guard.py                # 11/11
python run_lab7.py                    # 第七阶段 ~8s -> results7.json, MANIFEST.sha256.local
```

新增：`run_lab7.py`、`results7.json`、`MANIFEST.sha256.local`、本报告；`PREREG_REALTRAIN.md` 按 E33 重大更正全面修订。
