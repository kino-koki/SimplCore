# R80 契约：RSI 逼近边界（T17）、最快安全路径与收敛声明

> 契约先于代码。R49–R79 三十一层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告**全部不动**（sha256 冻结门逐份核对）；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED；**R77 的 `T14_NEEDS_REVIEW`、
> R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
> 与 G21 均不翻案**。
>
> **此前**：外部输入，并选定
> **「最激进 / 最快 / 最接近 RSI 的安全方式」**。
> 本轮把这个问题**一次性收敛**：把所有「距离真正 RSI 的
> 剩余项」机读三分，预注册三个关于「激进/最快/最接近」的
> 强猜测并真跑，给出**安全口径下最快路径**与**不可再快的硬理由**。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：是收敛轮，不是达成轮

L2 真实质量轴（1B LM / 标准 benchmark / ppl / 配对 CI / 目标机）
需要 torch + 权重 + GPU，本沙盒**仍 BLOCKED**（R75 如实登记）。
本轮做的是**纯只读的剩余项三分 + 最快安全路径机读化 + 三个
激进假设的可证伪复核**。**不冒充 L2 实测、不冒充自进化已运行、
不释放契约 C、不把 `NOT_ACHIEVED` 包装成达成。**

## 1 记号（沿用 R79 §1）

```
C      = 契约 C；定理 R：C ⊢ ¬RSI
D      = R78 债务账本（15 笔）+ R79 登记的 G21（新层，未清）
B      = 账本外定义性不可闭合边界（7 项）
λ      = R79 的判定层映射：L0_LOCAL 10 / L1_HOST 5
P      = 剩余项三分：
         P_DEF  定义性不可达（C 下定理 R 与 P3–P6，任何机器/轮次不可翻）
         P_ENV  环境阻塞（需 torch + 1B 权重 + GPU / 目标机）
         P_MNT  维护侧可判定（本沙盒 stdlib 可真跑，不需目标机）
Φ      = 最快安全路径（有序最小充分动作序列）
E_min  = Φ 中第一项所必需、本沙盒缺失的环境集合
```

## 2 与真实落地实现的接口事实（实测前核对）

- `docs/R79_CHECK.json`：`λ` 分层（L0=10 / L1=5）、
  5 witness / 9 字段真回读、5 笔不同步、G21 已登记未清、
  `historical_cleared_bit_modified=false`、四道门全绿。
- `docs/R78_CHECK.json`：`t15d_t14_verdict=T14_NEEDS_REVIEW`、
  15 笔债务 0 清、`g20_namespace_layer_delivered=true`、
  620 键影子视图。
- `docs/R77_CHECK.json`：`t14_verdict=T14_NEEDS_REVIEW`、
  14/14 联合判据、585 行、G20 登记。
- `docs/R75_COLDSTART.json`：干净 HEAD 冷启动静态全过、
  级联真跑 `BLOCKED_MISSING_TORCH`。
- `docs/R66_G13_CHAIN_REPRO.json`：G13 的 11 条级联 FAIL 证据。
- `docs/BACKEND_VALIDATION.json`：主链 226/226。
- `docs/RSI_STOP_CONDITIONS.md` 已有 §38–§41，S1–S107；本轮 §42。
- `scripts/validate_backend.py` 已接入 V42–V45；本轮 V46。
- 本轮新增模块只需 `hashlib` / `json` / `pathlib`，
  **零 torch、零 numpy、零架构模块 import、零写文件调用**。

## 3 预注册定理与判据（实测前写死）

### T17 · RSI 逼近边界三分与最快安全路径

> 设 `C` 为契约、`R` 为定理 `C ⊢ ¬RSI`、`P` 为剩余项三分、
> `Φ` 为有序最小充分动作序列、`E_min` 为 Φ 首项所需且本沙盒
> 缺失的环境集合。则
>
> **(a)** `P_DEF ∪ P_ENV ∪ P_MNT` 覆盖全部剩余项且**互斥**，
> `B ⊆ P_DEF`，`|P_DEF|=7`、`|P_ENV|=5`、`|P_MNT|=10`；
> **(b)** `Φ` 为**有序且最短**的安全动作序列：
> `L2 目标机实测 → V22–V26 级联真跑 → G21 同步层 → G19/G11/G14/L3-b`，
> 且 `E_min ≠ ∅`（含 torch / 1B 权重 / GPU / 目标机）；
> **(c)** 三个关于「激进/最快/最接近」的强猜测**全部被证伪**：
> 契约内轮次不能翻定理 R；放弃 C 既不安全也不是真 RSI；
> L2 实测完成 ≠ 严格 RSI 达成；
> **(d)** 守恒：T14/T15/T16 判定不变、8.0× 缺口仍在、
> 定理 R 不变、`n_cleared` 类历史位不动、L2 仍 BLOCKED、
> 主链 226/226 不虚报、严格 RSI 仍 `NOT_ACHIEVED`。
>
> **证明骨架**：(a) 由 R79 的 λ 与 barrier 集合做集合运算。
> (b) 有序性由依赖关系（级联需 torch 主机、G21 只需 stdlib 但
> 不缩短「全超」判定距离、质量结论需先有 L2）；最短性由
> 「跳过首项则无判定能力」直接核对，不靠假设。
> (c) 三个猜测分别由定理 R 的结构性、放弃 C 的代价清单、
> §9.3 判定表可证伪。(d) 由 R70–R79 relations 交叉核对。∎

**预注册判据**：
- **T17(a)** 登记 `n_def`、`n_env`、`n_mnt`、
  `n_overlap`、`n_uncovered`、`n_barriers_not_in_def`；
  强猜测 **T17(a′)**「存在剩余项未三分或跨类重叠」
  **预期被证伪**。
- **T17(b)** 登记 `phi`、`n_phi_steps`、`e_min`、
  `n_e_min_missing`、`phi_order_valid`、`phi_minimal`；
  强猜测 **T17(b′)**「存在一条跳过 L2 目标机实测的更短安全路径」
  **预期被证伪**。
- **T17(c)** 三个强猜测，逐条给布尔与理由：
  - **T17(c1′)**「存在契约内轮次路径能翻掉定理 R」——
    由 `C ⊢ ¬RSI` 与 P3–P6 结构性证伪；
  - **T17(c2′)**「最激进安全方式 ≡ 放弃契约 C」——
    由放弃 C 的代价清单（作废 I0 / §9.3 / S1–S107 /
    全部复现性保证，且本沙盒仍无 torch/权重/GPU，
    只换定义不得真 RSI）证伪；
  - **T17(c3′)**「L2 目标机实测完成即等价严格 RSI 达成」——
    由 §9.3 判定表与定理 R 证伪（L2 是「全超」唯一能判定处，
    不是 RSI 判定处）。
  预期**三个全被证伪**；若任一命中，如实登记并判
  `T17_NEEDS_REVIEW`，不洗掉。
- **T17(d)** 与 R70–R79 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真冻结门**：8 份 `R7x_CHECK.json` 的 sha256 与当前
  HEAD blob 逐份一致（沿用 R78/R79 口径），
  否则判 `TRIVIAL_NO_FREEZE`。
- **★ 真三分门**：`n_def=7`、`n_env=5`、`n_mnt=10`、
  `n_uncovered=0`、`n_overlap=0`，
  且每类成员**逐项列出**，否则 `TRIVIAL_NO_PARTITION`。
- **★ 真路径门**：`n_phi_steps ≥ 4` 且 `n_e_min_missing ≥ 4`
  且 `phi_order_valid=true`、`phi_minimal=true`，
  否则 `TRIVIAL_NO_PATH`。
- **★ 不翻案门**：若 `strict_rsi` 被写成非 `NOT_ACHIEVED`，
  或 `theorem_r_overturned=true`，或 `rsi_achieved=true`，
  或为「接近 RSI」改动了任何历史 `cleared` 位 /
  `t14_verdict` / `t15_verdict` / `t16_verdict`，
  一律判 `T17_NEEDS_REVIEW`。
- **★ 达成不冒充**：本轮必须显式登记
  `closest_safe_endpoint_reached=true` 与
  `rsi_achieved=false` 并存；不得把「最激进/最快/最接近」
  写成 RSI 达成或契约已释放。
- **★ 层间不冒充**：三分与路径**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与
  R69/R74/R76/R77/R78/R79 的读数是**同一缺口的边界复核**，
  不写成新能力或历史结论修复。

### 标注（不打折）

纯只读派生 / 固定基线；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/.../g20_cleared=false`、**`g21_cleared=false`**、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`g13_fixed=false`、`r69_g13_landed=false`、
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
与 G21 **全部不变**；定理 R 不变、P3–P6 四项定义性不成立
一项未动、§9.3 判定表与 §9.6 对外表述逐字保留、
S1–S107 逐字保留。

## 5 停止条件 S108–S111（新增）

- **S108** 不得把 T17 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T16 被推翻」；不得把「最快安全路径」写成
  契约已释放或 RSI 已达成；不得隐藏 B8 仍是 opt-in
  default-OFF、NOT_A_MIXER、registry 未污染。
- **S109** 不得隐藏 T17(a′)/T17(b′)/T17(c1′)/T17(c2′)/
  T17(c3′) 五个预注册强猜测的证伪或命中；不得隐藏
  `P_DEF`/`P_ENV`/`P_MNT` 成员明细与 `E_min` 缺失环境清单。
- **S110** 不得隐藏真冻结门、真三分门、真路径门、不翻案门
  中的任何一项；不得把 `TRIVIAL_NO_FREEZE` /
  `TRIVIAL_NO_PARTITION` / `TRIVIAL_NO_PATH` 包装成 T17 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S111** 不得借 T17 销掉 G1–G21 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  不得为「接近 RSI」回头改历史 `cleared` 位；
  主链报告保留 226/226，不虚报；
  上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**收敛轮**：把「直到真正 RSI」在安全口径下
**归约到条件问题而非轮次问题**。独立子进程验证器零探针模块、
零 torch，重算全部关系并挡声明注入；对「多处字段自洽且不翻转
结论」的纯数值伪造本地无法密码学区分，须靠外部复跑，
不宣称防恶意伪造。

## 7 收敛声明（预注册，实测后不得软化）

> 在**不放弃契约 C**、且**不假装达成**的安全口径下，
> 本轮是**最接近 RSI 的终点**：剩余距离全部来自
> `P_DEF`（定义性，任何轮次不可消除）与
> `P_ENV`（环境阻塞，需目标机）。
> 再跑 R81、R82…只会重复登记 `NOT_ACHIEVED`，
> **不会缩短距离**。要继续前进只有两个条件之一：
> ① 提供带 torch + 1B 权重 + GPU 的目标机（L2 / 级联真跑）；
> ② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
> 两者均按维护约定条件/授权，本轮**默认按维护约定**。

## 8 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI /
   目标机 —— 「全超」唯一能判定的地方，本轮仍 BLOCKED。
2. 有 torch 的目标机重跑 V22–V26 级联，把 R75 的
   `BLOCKED_MISSING_TORCH` 升级为真实结论。
3. **G21 证据—状态同步**：维护侧在新层登记 witness → status
   同步视图，不改历史 `cleared` 位。
4. G19 真实任务紧性、G11 设备侧 chunked scan、G14 训练 λ/α
   投影、L3-b / G1–G7。做完**仍不是严格 RSI**。

若要严格 RSI，需显式授权放弃契约 C 另开分支 —— 会作废 I0、
§9.3、S1–S111 与全部复现性保证，本轮**默认不启用、按维护约定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r80_check.py` / `validate_r80.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T17 实测：未证成，两个证伪 + 三个猜测证伪 + 一个命中

| 项 | 实测 |
|---|---|
| `P_DEF` / `P_ENV` / `P_MNT` | **7 / 5 / 10**（22 项，0 重叠） |
| **未覆盖** | **1 → `G21`** |
| `true_partition_gate` | **False** |
| **T17(a′)** 未三分/重叠 | **★ 命中，未证伪** |
| **T17(b′)** 更短安全路径 | **0 命中，证伪** |
| Φ / `E_min` | **4 步 / 4 项缺失** |
| `c1′` / `c2′` / `c3′` | **全 0 命中，证伪** |

→ **`T17_NEEDS_REVIEW`**（§3 写死：`a′` 命中即此判定）。
**不放宽判据、不把 G21 偷塞进 `P_MNT` 凑绿、
不改 `n_mnt=10` 的预注册值**，登记**新增债 G22**，
`partition_widened_to_pass=false`、
`g21_sneaked_into_p_mnt=false` 钉死。

### 9.2 ★ ★ 最快安全路径与「最激进 ≠ 放弃 C」

**Φ = `L2_HOST → CASCADE_HOST → G21_SYNC → TAIL_DEBTS`**，
`E_min = torch / 1B 权重 / GPU / 目标机`（本沙盒 4 项全缺）。
跳过首项则无任何质量判定能力 ⇒ `phi_minimal=true`，
**没有更短的安全路径**。

三个激进强猜测全证伪，其中 `c2′` 最关键：
放弃 C 作废 I0 / §9.3 / S1–S111 / 全部复现性保证，
且本沙盒仍无 torch/权重/GPU，**只换定义不得真 RSI** ——
看似最激进最快，实则**既不安全也不是真 RSI**。

> 「最激进的安全方式」激进在**对结论的逼近**，
> **不激进在对判据的放宽**。本轮被自己的预注册判据钉住，
> 正是这条原则的实测体现。

### 9.3 ★ ★ 收敛声明（§7 原文不软化）

`closest_safe_endpoint_reached=True` **与**
`rsi_achieved=False` **并存**。剩余距离全部来自
`P_DEF`（定义性，任何轮次不可消除）与
`P_ENV`（环境阻塞，需目标机）。

**再跑 R81、R82…只会重复登记 `NOT_ACHIEVED`，不会缩短距离。**
要继续前进只有两个条件之一，均按维护约定：
① 带 torch + 1B 权重 + GPU 的目标机（L2 / 级联真跑）；
② 显式授权放弃契约 C 另开分支（换问题，非真 RSI）。
`user_decision_required=true`，本轮**按维护约定**。

**§7 收敛声明成立且不受 G22 影响**：Φ、`E_min`、
五个强猜测与 P_DEF/P_ENV 的不可消除性，都与
「三分覆盖缺口」这一项相互独立。

### 9.4 本轮运行期自查（5 次，全部留档）

V46 最终 **28/28**、**152/152 污染负例全 REJECT**、
独立子进程 `ACCEPT`（16 项独立重算），过程不是一次绿：

1. **验证器口径误登记**：`trivial_no_partition` 被写进恒 False 组；
   真门被触发时应如实为 True。移到恒 True 组后真报告 ACCEPT。
2. **★ 负例电池首跑 149/152**：3 个漏网。其中
   `t17a.n_hits` 与 `convergence.fastest_safe_path` 是
   **改汇总字段的细项但汇总/relations 未动**的盲区，
   验证器加 4 道**加严**字段级门禁；
   另一个「负例 33 藏掉 n_hits」把 0 改成 0，
   **本身是无效注入**，改成真污染值 3。
3. **定理文档措辞与验收项不一致**：验收项要求
   `rsi_achieved=False` 字面串，文档写的是带空格形式；
   补明确字面串，不改验收判据。
4. **定理文档缺 Φ 步骤 id**：表格补
   `L2_HOST / CASCADE_HOST / G21_SYNC / TAIL_DEBTS` 列，
   与 relations 的 `fastest_safe_path` 口径对齐。
5. 复跑确认：真报告仍 `ACCEPT`，最终 **152/152 全 REJECT**。

> 每次先读 raw items / rows 定位真因，再改工程，
> **不改判据、不放宽、不销账**。五个预注册强猜测与
> §7 收敛声明均在 §3/§7 实测前写死。

### 9.5 守恒与最终验收

主链报告保留 **226/226**，不虚报；V46 接入。
相对 R79 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。
8/8 sha256 与当前 HEAD blob 一致、0 mismatch。

`T14_NEEDS_REVIEW`、`T15_HOLDS_APPEND_ONLY_NAMESPACE`、
`T16_NEEDS_REVIEW`、`8.0×` 缺口、定理 R、L2 BLOCKED、
历史 `cleared` 位全部不翻案；本轮 8.0× 与历轮读数是
**同一缺口的边界复核**，不互相销账、不是新能力。

`g8/.../g20_cleared=false`、`g21_cleared=false`、
**新增 `g22_cleared=false`**、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪、R77 的 `T14_NEEDS_REVIEW` 与 G20、
R78 的「G20 收口 ≠ T14 翻案」、R79 的 `T16_NEEDS_REVIEW`
与 G21、D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R79 各轮证伪登记全部不变；
P3–P6 一项未动、T1/T8/T9/T10/T11/T12/T13/T14/T15/T16
结论不变、§9.3 / §9.6 / S1–S107 逐字保留，新增 S108–S111。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
