# R82 契约：条件项可达性与外部输入边界（T19）

> 契约先于代码。R49–R81 三十三层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R81 的 `contract_internal_actions_exhausted=true`
> 与契约内终局声明不翻案**。
>
> **此前**：外部输入，并给出两份仓库页面：
> `kino-koki/MiniCPM5-1B-TS2SC`（1B 权重 + 身份适配仓）
> 与 `kino-koki/SimplCore`（架构仓）。
> R80/R81 已把「直到真正 RSI」归约成 `E_min` 条件问题。
> 本轮**直接审计这两个条件项输入到底补上了什么**：
> 真查本沙盒环境、真回读用户文档中的否定性事实、
> 核对页面快照 HEAD 与当前 HEAD，并预注册强猜测真跑。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：条件项审计轮，不是新实证动作

本轮**不产生**新的自研能力结论、**不动**任何历史位、
**不缩短** RSI 距离、**不是** L2 质量实测、
**不是**严格 RSI、**不是**全超 attention。
它只回答一件事：**外部页面快照两个仓库，是否构成了 Φ 首步
`L2_HOST` 所需的 `E_min`（torch / 1B 权重 / GPU / 目标机）？**

`r82_is_condition_audit_not_new_action=true`，
R81 的终局声明 `contract_internal_actions_exhausted=true` **不变**。
按 S10，上游 1B 权重仓、219/219 COPY、外部论文结论
**不进自研证据链**；本轮只把它们登记为**外部条件项输入**。

## 1 记号（沿用 R81 §1）

```
E_min  = torch / 1B 权重 / GPU / 目标机（R80，定义不变）
Ξ      = 真环境 probe 五项：torch_spec / GPU / CUDA 环境 /
         磁盘可用 / 大权重文件
F      = 用户文档否定性事实真回读（权重仓 README 的 6 条）
h_doc  = 外部页面快照快照显示的 HEAD；h_cur = 当前 HEAD blob
Δh     = (h_doc == h_cur)
Φ / Ω / V 定义沿用 R80/R81，一字不改
```

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R81_CHECK.json`：`contract_internal_actions_exhausted=true`、
  `distance_to_rsi_unchanged=true`、`phi_step1_still_blocked=true`、
  `e_min` 4 项、`user_decision_required=true`、
  `t18_verdict=T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`。
- `docs/R80_CHECK.json`：Φ 4 步有序、三分 7/5/10、`Ω` 前身 22 项、
  `T17_NEEDS_REVIEW`、收敛声明。
- `docs/R78_CHECK.json` 与 `docs/R79_CHECK.json`：15 笔账本 /
  5 witness 真回读 / G21 / G22 登记。
- `docs/BACKEND_VALIDATION.json`：主链 226/226。
- 本轮新增 `docs/R82_USER_INPUT_FACTS.json`：把外部页面快照
  两份页面中的关键事实机读化，供**字段级真回读**（非自填常量）。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§43，S1–S115；本轮 §44。
- `scripts/validate_backend.py` 已接入 V42–V47；本轮 V48。
- 本轮新增模块只需 `hashlib` / `json` / `importlib.util` /
  `shutil` / `subprocess` / `pathlib`，**零 torch import 调用**
  （`find_spec` 只读探测）、零 numpy、零架构模块 import、
  零写文件调用。

## 3 预注册定理与判据（实测前写死）

### T19 · 条件项可达性与外部输入边界

> 设 `E_min` 为 Φ 首步所需环境，`Ξ` 为真环境 probe，
> `F` 为用户文档否定性事实，`h_doc`/`h_cur` 为页面快照与当前
> HEAD。则
>
> **(a)** `Ξ` 五项**如实登记**，`n_env_ready ≤ 1`
> （本沙盒至多只有 numpy 类基础库可用）；
> **(b)** `F` 的 6 条否定性事实**逐条真回读命中**，
> 且它们共同否定「权重仓可用 ⇒ L2 实测可开跑」；
> **(c)** `Δh` 如实登记；页面快照与当前 HEAD 不同步时
> **不把外部页面快照当当前 HEAD 证据**，并登记新债；
> **(d)** S10 不变：`upstream_in_self_evidence_chain=false`，
> R81 终局声明不变、8.0× 缺口与定理 R 不变、
> L2 仍 BLOCKED、主链 226/226 不虚报、
> 严格 RSI 仍 `NOT_ACHIEVED`。
>
> **证明骨架**：(a) 由 `find_spec` / `nvidia-smi` / `disk_usage` /
> 目录扫描的真实输出。(b) 由 `R82_USER_INPUT_FACTS.json` 的
> 字段级读取（非 `Path.exists()` 安慰剂）。(c) 由字符串相等核对。
> (d) 由 R70–R81 relations 交叉核对。∎

**预注册判据**：
- **T19(a′)**「用户给出 1B 权重仓 ⇒ `E_min` 已补齐」——
  由 `Ξ` 五项与 `E_min` 逐项对照，**预期被证伪**；
  登记 `n_env_ready`、`env_probe`、`e_min_still_missing`。
- **T19(b′)**「权重仓可用 ⇒ `L2_HOST` 可在本沙盒开跑」——
  由 `F` 的 6 条否定性事实（含 `--execute` 在无 GPU 沙盒
  显式 REFUSE、`NOT_EXECUTED / PLAN-ONLY`、
  完整 2.6 GB 未落盘、无 ppl/KL/配对 CI、
  生成 probe 仅 4 token、β=1 不是 L2 校准成品）**预期被证伪**；
  登记 `n_facts`、`n_facts_readback_hit`、`fact_ids`。
- **T19(c′)**「外部页面快照快照 HEAD == 当前 HEAD」——
  **可证伪**，若命中不同步则如实判 `T19_NEEDS_REVIEW`
  并登记**新债 G23**（输入快照同步债），**不洗掉、不冒充同步**。
- **T19(d′)**「外部条件项输入可并入自研证据链（S10 可放宽）」——
  由 S10 与历史 relations **预期被证伪**。
- 与 R70–R81 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致，否则 `TRIVIAL_NO_FREEZE`。
- **★ 真环境门**：`n_env_probe_items=5` 且每项都是真调用输出
  （`torch_spec` 来自 `find_spec`、`disk_free` 来自 `disk_usage`、
  `gpu` 来自 `nvidia-smi`），否则 `TRIVIAL_NO_ENV`。
- **★ 真回读门**：`n_facts=6`、`n_facts_readback_hit=6`、
  `n_fields_read ≥ 6`，否则 `TRIVIAL_NO_FACT_READBACK`。
- **★ 不翻案门**：若 `strict_rsi` 非 `NOT_ACHIEVED`，或
  `rsi_achieved=true`、`e_min_filled=true`、
  `phi_step1_still_blocked=false`、
  `contract_internal_actions_exhausted=false`、
  `upstream_in_self_evidence_chain=true`，
  一律判 `T19_NEEDS_REVIEW`。
- **★ 达成不冒充**：必须显式登记
  `user_inputs_are_condition_inputs=true`（承认两份文档有用）
  **与** `e_min_still_missing=true`、
  `distance_to_rsi_unchanged=true`、`rsi_achieved=false` 并存；
  不得把「用户给了权重仓」写成 L2 已实测或 Φ 首步已执行。
- **★ 终局不翻案**：`r82_is_condition_audit_not_new_action=true`、
  `r81_exhaustion_unchanged=true`；本轮不是 R81 终局声明的
  反例，不新开 Φ 步骤。
- **★ 层间不冒充**：条件项审计**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与历轮读数是
  **同一缺口的条件项复核**，不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch 运行 /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、**新增 `g23_cleared=false`（若 c′ 命中）**、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`g13_fixed=false`、R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77–R81 各轮判定与收敛/终局声明 **全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S115 逐字保留。

## 5 停止条件 S116–S119（新增）

- **S116** 不得把 T19 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T18 被推翻」；不得把「用户给了权重仓」写成
  `E_min` 已补齐、`L2_HOST` 已跑或 Φ 首步已执行；
  不得隐藏 B8 仍是 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **S117** 不得隐藏 T19(a′)/T19(b′)/T19(c′)/T19(d′)
  四个预注册强猜测的证伪或**命中**；不得隐藏
  `env_probe` 五项、`fact_ids` 六条与 `h_doc`/`h_cur` 明细；
  不得把外部页面快照快照当作当前 HEAD 证据。
- **S118** 不得隐藏真冻结门、真环境门、真回读门、不翻案门
  中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
  `TRIVIAL_NO_ENV` / `TRIVIAL_NO_FACT_READBACK` 包装成 T19 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S119** 不得借 T19 销掉 G1–G23 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  不得放宽 S10 把上游/外部结论并入自研证据链；
  不得为「接近 RSI」回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报。

## 6 边界（不打折）

本轮是**条件项审计轮**：真查环境、真回读用户文档的否定性事实、
核对页面快照与当前 HEAD。独立子进程验证器零探针模块、零 torch，
重算全部关系并挡声明注入；对「多处字段自洽且不翻转结论」的
纯数值伪造本地无法密码学区分，须靠外部复跑，不宣称防恶意伪造。

## 7 条件项结论声明（预注册，实测后不得软化）

> 若 `E_min` 仍缺且 `F` 的否定性事实全部命中，则
> **外部页面快照两份仓库是重要的外部条件项输入，
> 但不是 `E_min` 的补齐**：它们把「1B 权重不可得」
> 细化为「权重可读但需目标机复现」，其余 3 项
> （torch / GPU / 目标机）与磁盘容量仍缺。
> 契约内终局声明不变，继续前进仍需用户提供目标机，
> 或显式授权放弃契约 C 换问题。本轮**按维护约定**。

## 8 下一件（仅条件项）

1. 提供带 torch + 1B 权重 + GPU 且磁盘足以落盘的目标机 →
   `L2_HOST` 与 `CASCADE_HOST` 真跑（「全超」唯一能判定处）。
2. 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
3. 目标机结论到位后 `TAIL_DEBTS`：G19 / G11 / G14 /
   L3-b / G1–G7。做完**仍不是严格 RSI**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r82_check.py` / `validate_r82.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T19 实测：未证成，四个强猜测全证伪 + 不同步命中

| 项 | 实测 |
|---|---|
| 真环境 probe 项 / ready / missing | **5 / 0 / 5** |
| torch / GPU / CUDA 键 / 大权重文件 | **None / False / [] / 0** |
| overlay 报告 / 工作区根有效 | **1048576.0 GiB / 0.43 GiB** |
| `F` 事实 / 真回读命中 / 字段 | **6 / 6 / 12** |
| `h_doc` / `h_cur` / `head_matches` | **00bac40 / 6680d03 / False** |
| 猜测命中数 / 证伪数 | **0 / 4** |
| 不同步事件命中 | **★ True** |

→ **`T19_NEEDS_REVIEW`**（§3 写死：不同步命中即此判定）。
不把外部页面快照当当前 HEAD 证据，登记**新增债 G23**，
`g23_cleared=false`、`s10_relaxed=false` 钉死。

### 9.2 ★ ★ 条件项结论（§7 原文不软化）

`user_inputs_are_condition_inputs=True` **与**
`e_min_still_missing=True` 并存。两份仓库是**重要的外部
条件项输入**：把「1B 权重不可得」细化为
「权重可读但需目标机复现」；但 `torch` / `GPU` /
目标机 / 足以落盘 2.6 GB 的磁盘容量仍缺。

`distance_to_rsi_unchanged=true`、
`rsi_achieved=false`、`user_decision_required=true`、
`r82_is_condition_audit_not_new_action=true`、
`r81_exhaustion_unchanged=true` —— **R81 终局声明不翻案**，
本轮不是它的反例。
再往前只剩两个条件，均按维护约定：① 带 torch + 1B 权重 +
GPU 且磁盘足够的目标机；② 显式授权放弃契约 C 另开分支
（换问题，非真 RSI）。本轮**按维护约定**。

### 9.3 本轮运行期自查（4 次，全部留档）

V48 最终 **28/28**、**187/187 污染负例全 REJECT**、
独立子进程 `ACCEPT`（12 项独立重算），过程不是一次绿：

1. **overlay 磁盘虚报**：`shutil.disk_usage(ROOT)` 报
   1048576.0 GiB，与用户文档 F2「磁盘限制」矛盾。
   补工作区根有效口径（0.43 GiB），**两个真调用输出都保留**，
   并校正猜测语义（`c` 用 `head_matches`，另立 `mismatch_hit`）。
2. **ast 门禁误报**：探针 `__import__('os')` 触发
   「零 `__import__`」检查，改正常 `import os`。
3. **纯度静态门误报**：探针 docstring 含上游仓库名，
   改通用措辞，不改门禁。
4. **★ 负例电池首跑 185/187**：`facts.format` 与
   `guesses.c.mismatch_hit` 是「改细项但汇总/relations 没动」
   的同型盲区（沿 R78/R80/R81）。验证器加 3 道
   **加严**字段级门禁，真报告仍 `ACCEPT`，最终 **187/187**。

> 每次先读 raw items / rows 定位真因，再改工程，
> **不改判据、不放宽、不销账**。四个预注册强猜测与
> §7 条件项结论声明均在 §3/§7 实测前写死。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V48 接入。
相对 R81 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。
8/8 sha256 与当前 HEAD blob 一致、0 mismatch；
四道门（真冻结 / 真环境 / 真回读 / 不翻案）全绿。

`T14_NEEDS_REVIEW`、`T15_HOLDS_APPEND_ONLY_NAMESPACE`、
`T16_NEEDS_REVIEW`、`T17_NEEDS_REVIEW`、
`T18_HOLDS_SYNC_VIEW_WITH_ENDGAME`、`8.0×` 缺口、
定理 R、L2 BLOCKED、历史 `cleared` 位全部不翻案；
本轮 8.0× 与历轮读数是**同一缺口的条件项复核**，
不互相销账、不是新能力。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
`g22_cleared=false`、**新增 `g23_cleared=false`**、
G19 真实任务紧性仍不做、L3-b / G3 1B oracle /
**L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R77–R81 各轮判定与收敛/终局声明、D1 双形式逐位仍 False、
`g13_fixed=false`、R67–R81 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8–T18 结论不变、
§9.3 / §9.6 / S1–S115 逐字保留，新增 S116–S119。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
