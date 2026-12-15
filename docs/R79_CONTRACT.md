# R79 契约：债务可判定性分层（T16）、证据—状态同步性与 G21

> 契约先于代码。R49–R78 三十层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R77 的 `T14_NEEDS_REVIEW` 与
> R78 的「G20 收口 ≠ T14 翻案」均不翻案**。
>
> **本轮回答的问题**：R78 把 15 笔债务机读化了，但从未检查
> ①每笔债**需要什么环境才能判定**、②**闭合所需的最小充分条件**
> 是否机读完整、③账本的 `cleared` 状态与**已落盘的真证据**
> 是否同步。第三点尤其危险：append-only 的保守状态位会把
> 已经真闭合的证据也锁成「未清」，而反过来偷偷把某笔改成
> `true` 就是翻案。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：账本元数据层，不是 L2，不是 RSI

L2 真实质量轴（1B LM / 标准 benchmark / ppl / 配对 CI / 目标机）
需要 torch + 权重 + GPU，本沙盒**仍 BLOCKED**（R75 如实登记）。
本轮做的是**纯只读的账本分层 + 证据真回读 + 闭合条件机读化**：
不改任何一笔历史 `cleared` 位，不改任何历史 relations。
**不冒充 L2 实测、不冒充自进化已运行、不释放契约 C。**

## 1 记号（沿用 R78 §1）

```
D      = R78 债务账本（15 笔，n_cleared=0）
λ      = 判定层映射：D -> {L0_LOCAL, L1_HOST}
          L0_LOCAL  纯只读 / 标准库，本沙盒可判定
          L1_HOST   需 torch + 权重 + GPU / 目标机
B      = 账本外的定义性不可闭合边界集合
          （定理 R、P3–P6、严格 RSI、全超 attention）
C(d)   = 债务 d 的机读闭合条件（非空、格式门禁）
W(d)   = 债务 d 的现存证据真回读（文件 + 字段 + 期望值）
E(d)   = evidence_present；S(d) = ledger_cleared
syn(d) = (E(d) == S(d))，证据—状态同步谓词
```

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R78_CHECK.json` 的 `r78.probe.debt_ledger.entries`
  是 15 笔 `{id, kind, cleared}` 的只读数组，`n_cleared=0`。
- 现存证据文件可直接 JSON 回读：
  `docs/R66_G13_CHAIN_REPRO.json`（G13）、
  `docs/R70_CHECK.json`（G16/G18）、
  `docs/R74_CHECK.json`（G17）、
  `docs/R78_CHECK.json`（G20）。
- `docs/R77_CHECK.json` 的 `relations.t14_verdict` 仍
  `T14_NEEDS_REVIEW`；`docs/R75_COLDSTART.json` 仍登记
  `BLOCKED_MISSING_TORCH` 口径；`docs/BACKEND_VALIDATION.json`
  仍 226/226。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§40，
  停止条件累计 S1–S103；本轮新增 §41。
- `scripts/validate_backend.py` 已接入 V42 / V43 / V44；本轮 V45。
- 本轮新增模块只需 `hashlib` / `json` / `pathlib`，
  **零 torch、零 numpy、零架构模块 import、零写文件调用**。

## 3 预注册定理与判据（实测前写死）

### T16 · 债务可判定性分层与证据—状态同步性

> 设 `D` 为 R78 的 15 笔债务，`λ` 为判定层映射，`B` 为账本外的
> 定义性不可闭合边界，`C(d)` 为机读闭合条件，`W(d)` 为现存证据
> 的真回读，`E(d)/S(d)` 为证据存在位与历史账本状态位。则
>
> **(a)** `λ` 在 `D` 上**完备且互斥**：15 笔各有唯一层，
> `B` 中任一项**不在** `D` 内；
> **(b)** 对全部 `E(d)=True` 的债务，`syn(d)` 为真
> （证据与账本状态同步），且 `S(d)` 恒 False
> （append-only：不回头改历史 `cleared` 位）；
> **(c)** 每笔债务的 `C(d)` **非空且格式合规**，
> `L1_HOST` 层的 `C(d)` 显式含目标机/权重/torch 类条件；
> **(d)** 守恒：T14 仍 `NEEDS_REVIEW`、T15 不翻案、
> `n_cleared=0`、8.0× 缺口仍在、定理 R 不变、L2 仍 BLOCKED、
> 主链 226/226 不虚报。
>
> **证明骨架**：(a) λ 是显式定义的全函数，`B` 与 `D` 的 id 集合
> 由集合运算直接核对。(b) 前半是**可证伪的经验断言** —— 由
> `W(d)` 真回读现存证据再与 `S(d)` 比对；后半由 append-only 口径。
> (c) 由闭合条件表的格式门禁。(d) 由 R70–R78 的 relations 交叉核对。∎

**预注册判据**：
- **T16(a)** 登记 `n_debts`、`n_l0`、`n_l1`、
  `n_unclassified`、`n_multilayer`、`n_barriers_in_ledger`；
  强猜测 **T16(a′)**「存在债务无分层/多层，或定义性边界混进账本」
  **预期被证伪**。
- **T16(b)** 对配了 `W(d)` 的债务**真读文件与字段**，登记
  `n_witness_checks`、`n_evidence_present`、`n_unsynced`、
  `unsynced_ids`、`n_cleared_in_history`；
  强猜测 **T16(b′)**「所有有现存证据的债务，账本状态都与之同步」
  **预期被命中**（保守位锁住已落盘证据）—— 若命中则
  **判 `T16_NEEDS_REVIEW` 并登记新债 G21**，不得回头改 R78 的
  `cleared` 位来「修」同步性。
- **T16(c)** 逐笔核对 `C(d)` 非空且格式合规，登记
  `n_missing_closure`、`n_format_violations`、
  `n_l1_without_host_condition`；
  强猜测 **T16(c′)**「存在债务缺机读闭合条件」**预期被证伪**。
- **T16(d)** 与 R70–R78 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致（沿用 R78 口径），否则判 `TRIVIAL_NO_FREEZE`。
- **★ 真回读门**：`n_witness_checks ≥ 4` 且每个 witness
  必须**读出指定字段并等于期望值**才计 `evidence_present`，
  仅 `Path.exists()` 不算；否则 `TRIVIAL_NO_WITNESS`。
- **★ 分层不空门**：`n_l0 ≥ 5` 且 `n_l1 ≥ 3` 且
  `n_debts = 15`，否则 `TRIVIAL_NO_STRATA`。
- **★ 不翻案门**：若 `n_cleared_in_history ≠ 0`，或为修同步性
  改动了任何历史 `cleared` 位，或 `t14_verdict` 被写成
  `T14_HOLDS_CHAIN_CONSISTENT`，一律判 `T16_NEEDS_REVIEW`。
- **★ 层间不冒充**：账本分层**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与 R69/R74/R76/R77/R78
  的读数是**同一缺口的账本复核**，不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/.../g20_cleared=false`、**新增 `g21_cleared=false`**、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`g13_fixed=false`、`r69_g13_landed=false`、
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」**全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S103 逐字保留。

## 5 停止条件 S104–S107（新增）

- **S104** 不得把 T16 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T15 被推翻」；不得把 G21 登记写成 T14 或
  T15 翻案；不得隐藏 B8 仍是 opt-in default-OFF、
  NOT_A_MIXER、registry 未污染。
- **S105** 不得隐藏 T16(a′)/T16(b′)/T16(c′) 三个预注册强猜测的
  证伪或**命中**；不得隐藏 `unsynced_ids` 明细；不得把
  「证据已落盘」写成「债务已闭合」。
- **S106** 不得隐藏真冻结门、真回读门、分层不空门、不翻案门
  中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
  `TRIVIAL_NO_WITNESS` / `TRIVIAL_NO_STRATA` 包装成 T16 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S107** 不得借 T16 销掉 G1–G21 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  不得为修同步性回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报；
  上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**账本元数据的纯只读分层 + 证据真回读**，
不是新质量实测、不是严格 RSI。独立子进程验证器零探针模块、
零 torch，重算全部关系并挡声明注入；对「多处字段自洽且不翻转
结论」的纯数值伪造本地无法密码学区分，须靠外部复跑，
不宣称防恶意伪造。

## 7 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI /
   目标机 —— 「全超」唯一能判定的地方，本轮仍 BLOCKED。
2. 有 torch 的目标机重跑 V22–V26 级联，把 R75 的
   `BLOCKED_MISSING_TORCH` 升级为真实结论。
3. **G21 证据—状态同步**：维护侧在新层登记 witness → status
   的同步视图，不改历史 `cleared` 位。
4. G19 真实任务紧性、G11 设备侧 chunked scan、G14 训练 λ/α
   投影、L3-b / G1–G7。做完**仍不是严格 RSI**。

若要严格 RSI，需显式授权放弃契约 C 另开分支 —— 会作废 I0、
§9.3、S1–S107 与全部复现性保证，本轮**默认不启用、按维护约定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r79_check.py` / `validate_r79.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T16 实测：未证成，两个证伪 + 一个命中

| 项 | 实测 |
|---|---|
| `T16(a′)` 无分层/多层/边界混入 | **0 命中，证伪** |
| 债务 / L0 / L1 | **15 / 10 / 5** |
| 未分层 / 多层 / 越界 / 边界混入 | **0 / 0 / 0 / 0** |
| `T16(b′)` 证据—状态同步 | **★ 5 命中，未证伪** |
| witness / 真回读字段 / 证据落盘 | **5 / 9 / 5** |
| 不同步 / 明细 | **5** / `G13,G16,G17,G18,G20` |
| 历史 `cleared` 已置位 | **0** |
| `T16(c′)` 缺闭合条件 | **0 命中，证伪** |
| 缺失 / 格式违规 / L1 缺主机条件 | **0 / 0 / 0** |

→ **`T16_NEEDS_REVIEW`**（§3 写死：`b′` 命中即此判定）。
不事后把判据改成「只看 λ 与 C(d)」，不假称同步性成立，
登记**新增债 G21**，明细一条不藏。

### 9.2 ★ ★ 为什么不顺手把 5 个位改成 `true`

那会**改写历史报告的 relations**，正是 R78
「G20 收口 ≠ T14 翻案」与 §3「★ 不翻案门」禁止的事。
append-only 契约下新层只能**登记同步视图**，不能回头修旧账。
**保守位锁住已落盘证据，是一个真实的账本元数据缺陷**，
不是可以抹掉的小瑕疵。

`g21_cleared=false`、`sync_fixed_by_editing_history=false`、
`historical_cleared_bit_modified=false` 三项如实钉死。

### 9.3 验收：一次绿，无漏网负例（如实记录，不编造自查）

V45 **首跑即 27/27**、**144/144 污染负例全 REJECT**，
独立子进程 `ACCEPT`（16 项独立重算）。
**本轮没有像 R77/R78 那样的负例电池漏网，也没有中途改判据**，
故不虚构「三次自查」：如实记录为一次绿。
四道门全部实测：真冻结门 8/8 sha256 与当前 HEAD blob 一致、
真回读门 5 witness / 9 字段（非 `Path.exists()` 安慰剂）、
分层不空门、不翻案门。

### 9.4 ★ 覆盖局限（不打折登记）

- **witness 只覆盖 5/15 笔债务**：其余 10 笔无现存证据文件，
  `E(d)=False` 且不参与 `syn(d)` 判定。本轮是**证据真回读的
  分层核对**，**不是**全账本 15 笔的证据审计，不冒充。
- 对「多处字段自洽且不翻转结论」的纯数值伪造，本地无法
  密码学区分，须靠外部复跑，不宣称防恶意伪造。
- 固定基线 / 纯只读派生；零真实 LM / 零标准 benchmark /
  零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
  零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token。

### 9.5 守恒与最终验收

主链报告保留 **226/226**，不虚报；V45 接入。
相对 R78 HEAD **零既有源码改动**。
`T14_NEEDS_REVIEW`、`T15_HOLDS_APPEND_ONLY_NAMESPACE`、
`8.0×` 缺口、定理 R、L2 BLOCKED 全部不翻案；
本轮 8.0× 与 R69/R74/R76/R77/R78 的读数是
**同一缺口的账本复核**，不互相销账、不是新能力。

`g8/.../g20_cleared=false`、**新增 `g21_cleared=false`**、
G19 真实任务紧性仍不做、L3-b / G3 1B oracle /
**L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、D1 双形式逐位仍 False、
`g13_fixed=false`、R67–R78 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8/T9/T10/T11/T12/T13/T14/T15 结论不变、
§9.3 / §9.6 / S1–S103 逐字保留，新增 S104–S107。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
