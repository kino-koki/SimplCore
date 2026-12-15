# R78 契约：append-only 命名空间不变式（T15）、G20 收口与债务机读账本

> 契约先于代码。R49–R77 二十九层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R77 的 `T14_NEEDS_REVIEW` 不翻案**。
>
> **本轮回答的问题**：R77 登记了 G20（跨轮同名元数据键
> `probe_row_count` 复用），并把它留成「下一件」。
> 能否在**一字不改历史报告**的前提下把这个命名卫生债收口？
> 收口之后，T14 能不能顺势升级成 `T14_HOLDS`？
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：是维护侧规范层，不是 L2，不是 RSI

L2 真实质量轴（1B LM / 标准 benchmark / ppl / 配对 CI / 目标机）
需要 torch + 权重 + GPU，本沙盒**仍 BLOCKED**（R75 如实登记）。
本轮做的是**纯只读的命名规范层 + 债务账本机读化**：
给跨轮键一个 canonical 命名空间，验证历史字节零改动，
并把 `G1–G20` / `L2` / `R75 级联` 等债务做成可机读清单。
**不冒充 L2 实测、不冒充自进化已运行、不释放契约 C。**

## 1 记号（沿用 R77 §1）

```
G      = R70–R77 八份 CHECK.json 的 relations 字段并集
        （R77 已核对其中 7 份；本轮纳入 R77 自身）
G77    = R77 登记的 1 个冲突：probe_row_count 18/189/270
κ      = canonical 命名映射：k -> r{round}_{k}（仅作用于影子视图）
Vκ(G)  = G 在 κ 下的影子视图（只读派生，不改任何历史文件）
B      = 历史 8 份 CHECK.json 的 sha256 冻结基线
D      = 债务机读账本（G1–G20 + L3-b + G3 oracle + L2 + R75 级联）
T14    = R77 的联合一致性定理，判定 NEEDS_REVIEW
```

## 2 与真实落地实现的接口事实（实测前核对）

- 8 份 `docs/R7x_CHECK.json` 均为 flat `relations` dict，
  可直接读、直接逐键比对，无需 import 任何架构模块。
- R77 的 `t14a_conflicts` 明确登记了
  `[{"key":"probe_row_count","values":["18","189","270"]}]`。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38 / §39，
  停止条件累计 S1–S99；本轮新增 §40。
- `docs/SELF_RESEARCH_PATH.md` 已 append 到 R77。
- `scripts/validate_backend.py` 已接入 V42 / V43；本轮接入 V44。
- 本轮新增模块只需 `hashlib` / `json` / `pathlib`，
  **零 torch、零 numpy 依赖、零架构模块 import**。

## 3 预注册定理与判据（实测前写死）

### T15 · append-only 命名空间不变式（Append-Only Namespace Invariance）

> 设 `G` 为 R70–R77 八份 relations 的字段并集，`κ` 为
> `k ↦ r{round}_{k}` 的 canonical 映射，`Vκ(G)` 为只读影子视图，
> `B` 为历史字节的 sha256 冻结基线。则
>
> **(a)** 构造 `Vκ(G)` **不改任何历史文件**：`B` 逐份逐字节一致；
> **(b)** `Vκ(G)` 中**同名键零冲突**，且原 `G` 的冲突明细
> 与 R77 登记**逐项一致**（一个不少、一个不多）；
> **(c)** `κ` 是**单射且可逆**的：任意 `(round, key)` 可唯一定位回
> 原始轮次与键名，影子视图不丢字段、不新增字段；
> **(d)** **G20 收口不翻案**：规范层落地后 `T14` 仍为
> `NEEDS_REVIEW`，`G77` 冲突仍登记，`D` 中 `g20_cleared` 的
> 语义为「命名规范层已交付」而非「历史冲突被抹掉」；
> 定理 R 不变、8.0× 缺口仍在、L2 仍 BLOCKED。
>
> **证明骨架**：(a) κ 只在内存中构造派生 dict，
> 无任何写文件调用（ast 可判定）。(b) 轮次前缀使跨轮同名键
> 变成不同键；原冲突仍按 R77 的原始键名逐项回读。
> (c) 前缀含轮次号且用可逆分隔，`decode(κ(round,k))=(round,k)`。
> (d) 由 append-only 口径：历史报告的 `relations` 是**当时状态**，
> 规范层是**新层**，后者不能改写前者，故 T14 的原始判据
> 仍在原 `G` 上命中。∎

**预注册判据**：
- **T15(a)** 逐份计算 8 份 CHECK.json 的 sha256 并与冻结基线 `B`
  比对；登记 `n_frozen_files`、`n_hash_mismatches`；
  强猜测 **T15(a′)**「构造影子视图会改动历史文件」**预期被证伪**。
- **T15(b)** 在 `Vκ(G)` 上逐键比对，登记
  `n_shadow_keys`、`n_shadow_conflicts`；同时从
  `R77_CHECK.json` 回读 `t14a_conflicts` 并逐项比对；
  强猜测 **T15(b′)**「影子视图仍存在同名键冲突」
  **预期被证伪**。
- **T15(c)** 对全部 `(round,key)` 做 `encode→decode` 往返，
  登记 `n_pairs`、`n_roundtrip_failures`、字段数守恒；
  强猜测 **T15(c′)**「κ 不可逆或丢字段」**预期被证伪**。
- **T15(d)** 交付 `D`（机读债务账本），逐项核对
  `g20_namespace_layer_delivered=true`、
  `t14_verdict="T14_NEEDS_REVIEW"` 不变、
  `r77_conflict_still_registered=true`、
  `g20_historical_conflict_erased=false`、
  `t13_gap_factor=8.0`、`l2_real_quality_blocked=true`。
- 与 R70–R77 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：`n_frozen_files = 8` 且 `n_hash_mismatches = 0`
  且基线来自**当前 HEAD 的 git show**（不是自填常量），
  否则判 `TRIVIAL_NO_FREEZE`。
- **★ 真影子门**：`n_shadow_keys ≥ 300` 且 `n_pairs ≥ 300`，
  否则判 `TRIVIAL_NO_SHADOW`。
- **★ 不翻案门**：若 `t14_verdict` 被写成
  `T14_HOLDS_CHAIN_CONSISTENT`，或 `r77_conflict_still_registered`
  为 False，或 `g20_historical_conflict_erased` 为 True，
  一律判 `T15_NEEDS_REVIEW`，不因「规范层已交付」而放行。
- **★ 层间不冒充**：命名规范层**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与 R69/R74/R76/R77 的
  读数是**同一缺口的账本复核**，不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/g11/g12/g13/g14/g16/g17/g18/g19/g20_cleared=false`、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`g13_fixed=false`、`r69_g13_landed=false`、
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20
**全部不变**；定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S99 逐字保留。

## 5 停止条件 S100–S103（新增）

- **S100** 不得把 T15 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T14 被推翻」；不得把 G20 收口写成
  T14 已证成；不得隐藏 B8 仍是 opt-in default-OFF、
  NOT_A_MIXER、registry 未污染。
- **S101** 不得隐藏 T15(a′)/T15(b′)/T15(c′) 三个预注册强猜测的
  证伪或命中；不得隐藏 `G77` 原始冲突明细；不得把
  「影子视图零冲突」写成「历史冲突已消除」。
- **S102** 不得隐藏真冻结门、真影子门、不翻案门中的任何一项；
  不得把 `TRIVIAL_NO_FREEZE` / `TRIVIAL_NO_SHADOW`
  包装成 T15 成立；`all_axes_dominant` / `complete_beyond` 恒 false。
- **S103** 不得借 T15 销掉 G1–G20 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  主链报告保留 226/226，不虚报；
  上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**命名规范层的纯只读核对 + 债务账本机读化**，
不是新质量实测、不是严格 RSI。独立子进程验证器零探针模块、
零 torch，重算全部关系并挡声明注入；对「多处字段自洽且不翻转
结论」的纯数值伪造本地无法密码学区分，须靠外部复跑，
不宣称防恶意伪造。

## 7 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI /
   目标机 —— 「全超」唯一能判定的地方，本轮仍 BLOCKED。
2. 有 torch 的目标机重跑 V22–V26 级联，把 R75 的
   `BLOCKED_MISSING_TORCH` 升级为真实结论。
3. G19 真实任务紧性、G11 设备侧 chunked scan、G14 训练 λ/α
   投影、L3-b / G1–G7。做完**仍不是严格 RSI**。

若要严格 RSI，需显式授权放弃契约 C 另开分支 —— 会作废 I0、
§9.3、S1–S103 与全部复现性保证，本轮**默认不启用、按维护约定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r78_check.py` / `validate_r78.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T15 实测：成立，三个预注册强猜测全部被证伪

| 项 | 实测 |
|---|---|
| `T15(a′)` 构造影子视图会改历史文件 | **0 命中，证伪** |
| 冻结文件 / mismatch | **8/8，0** |
| 基线来源 | `git show HEAD:docs/<file>` 当前 HEAD blob |
| `T15(b′)` 影子视图仍冲突 | **0 命中，证伪** |
| 影子键 / pair / 键并集 / 共享键 | **620 / 620 / 362 / 75** |
| `Vκ(G)` 同名冲突 / 原 `G` 冲突 | **0 / 1** |
| 与 R77 登记逐项一致 | **True**（一个不少一个不多） |
| `T15(c′)` κ 不可逆或丢字段 | **0 命中，证伪** |
| 往返失败 / 单射 / 可逆 / 字段守恒 | **0 / True / True / True** |

→ **`T15_HOLDS_APPEND_ONLY_NAMESPACE`**。
规范层是纯只读派生：ast 零写文件调用、零架构模块 import、
冻结基线与当前 HEAD blob 逐字节一致。

### 9.2 ★ ★ (d) 不翻案：G20 收口 ≠ T14 翻案

| 项 | 值 |
|---|---|
| `g20_namespace_layer_delivered` | **True** |
| `t15d_t14_verdict` | **`T14_NEEDS_REVIEW`**（不变） |
| `conflict_still_registered` | **True** |
| `g20_historical_conflict_erased` | **False** |
| `t14_upgraded_to_holds` | **False** |
| `g20_cleared` | **False** |
| `t13_gap_factor` | **8.0** |
| `l2_real_quality_blocked` | **True** |

规范层是**新层**，不能改写历史 `relations`。
把 T14 顺势写成 `HOLDS` 或去 R72/R73/R74 报告里改名删键，
就是用「结论仍 NOT_ACHIEVED」洗掉一个真实命名卫生问题 ——
§3「★ 不翻案门」与验证器 S100 明确禁止。

**债务机读账本 D**：**15 笔、0 笔清**
（`G1 / G3 / G8 / G11 / G12 / G13 / G14 / G16 / G17 / G18 /
G19 / G20 / L2 / L3-b / R75-cascade`）。
G20 语义为「命名规范层已交付；历史冲突仍如实登记，
**不是被抹掉**」—— 它仍是**未清**的债。

本轮 8.0× 与 R69/R74/R76/R77 的读数是
**同一缺口的账本复核**，不互相销账、不是新能力。

### 9.3 本轮运行期自查（3 次，全部留档）

V44 最终 **28/28**、**120/120 污染负例全 REJECT**、独立子进程
`ACCEPT`（15 项独立重算），过程不是一次绿：

1. **探针残句清理**：`kappa_decode` 首版含一行无效条件残句，
   `validate_r78` 静态门禁前先 `py_compile` 定位并删除。
2. **★ 负例电池首跑 119/120**：唯一漏网是「把
   `shadow.itemwise_equal` 改成 False，但汇总/relations 没动」——
   而首版 `_shadow` 甚至没派生这个字段，负例本身是**无效注入**。
   修法不是在验收里删掉这条，而是**把派生字段补进探针**
   （由 `original_conflicts == R77 登记` 计算），
   再给验证器加 3 道**加严**字段级门禁
   （shadow 值 / 与 r77 一致 / 与 relation 一致）。
   真报告仍 `ACCEPT`，最终 **120/120 全 REJECT**。
3. **验证器冗余条件清理**：`_recompute` 首版有
   `rep["r77"] if False else rep["r78"]` 的残留写法，
   改为直接 `rep["r78"]`，行为不变、语义更清。

> 连续第十二轮：证据链会被自己的数据否掉。
> 每次先读 raw items / rows 定位真因，再改工程，
> 不改判据、不放宽、不销账。三个预注册强猜测均在 §3 实测前写死。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V44 接入。
相对 R77 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。
`g8/.../g20_cleared=false`、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20、
D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R77 各轮证伪登记全部不变；
P3–P6 一项未动、定理 R 不变、T1/T8/T9/T10/T11/T12/T13/T14
结论不变、§9.3 / §9.6 / S1–S99 逐字保留，新增 S100–S103。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
