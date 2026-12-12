# R77 契约：定理链联合一致性（T14）与同一 σ* 上的共同见证

> 契约先于代码。R49–R76 二十八层报告结论**一份不改**；
> 既有核心源码、R75 落地的 4 个白名单文件、注意力文件、
> `registry.py`、历史报告全部不动；严格 RSI 仍 `NOT_ACHIEVED`；
> 「全超 attention」按 T10 仍未达成；L2 真实质量轴仍 BLOCKED。
>
> **本轮回答的问题**：R68–R76 九层定理（T1/T2/T3/T8/T9/T10/T11/T12/T13）
> 各自在**自己的探针、自己的 σ、自己的参数网格**上证成。
> 一个从未被显式检查过的隐含前提是：**它们的判据能否在同一组参数、
> 同一 σ* 上同时为真，且跨轮登记的结论互不矛盾**？
> 若某一轮的紧界与另一轮的恒定量互相冲突，整条证据链就有裂缝。
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：不是 L2，不是 RSI，不是新能力

L2 真实质量轴（1B LM / 标准 benchmark / ppl / 配对 CI / 目标机）
需要 torch + 权重 + GPU，本沙盒**仍 BLOCKED**（R75 如实登记）。
本轮做的是**纯 NumPy 可判定的证据链闭包核对**：
把 9 层定理的判据放到同一个参数系里同时求值，
**不冒充 L2 实测、不冒充自进化已运行、不释放契约 C**。

## 1 记号（沿用 R68 §2 / … / R76 §1）

```
σ = (θ,V,P,F,B)；C(σ) 五谓词；定理 R：C ⊢ ¬RSI
arch_status=(m,b)；cap=2^(m·b)；N_max=m·b（Q=2）
T1 Ψ-不变式；T2 单调收敛；T3 绑定秩界；T8 容量恒定；
T9 训练动态；T10 不可全超；T11 碰撞率紧界；
T12 自诊断分辨率紧性；T13 接线启用不变式
G = 历轮 7 份 CHECK.json 的 relations 字段集合（R70–R76）
σ* = 单参数共同见证点：(m,b,Q,N,seed)=(2,3,2,n_max_int,固定 seed)
J  = 联合判据向量：每一层定理在 σ* 上的核心布尔/数值
```

## 2 与真实落地实现的接口事实（实测前核对）

- 七个理论探针模块均为**纯 NumPy**，各自暴露 `run_grid()` 或
  `evaluate` / `inject` / `readout` / `write_states`：
  `nonlinear_readout_probe`（R70/G18）、
  `readout_training_dynamics`（R71/T9）、
  `dominance_scorecard`（R72/T10）、
  `collision_theory`（R73/T11）、
  `diagnostic_resolution`（R74/T12）、
  `bounded_self_rewrite`（R68/T1–T3）、
  `wiring_enabled_probe`（R76/T13）。
- 各模块共用 `StateSpec(m,b,Q)` / `cap=1<<bits` /
  `n_max_int` 的**同一参数约定**，因此 σ* 可逐模块求值。
- R75 落地的 `arch/__init__.py` lazy 导出分支仍可无 torch 取到
  `BoundedSelfRewrite`（R76 已真跑）。
- 7 份 `docs/R7x_CHECK.json` 的 `relations` 均为 flat dict，
  含大量跨轮重复的冻结布尔键（`g19_cleared`、`strict_rsi`、
  `all_axes_dominant`、`l2_real_quality_blocked` 等）。

## 3 预注册定理与判据（实测前写死）

### T14 · 定理链联合一致性（Theorem-Chain Joint Consistency）

> 设 `Λ = {T1,T2,T3,T8,T9,T10,T11,T12,T13}` 为 R68–R76 的定理集，
> `G` 为 R70–R76 七份 relations 的字段并集，`σ*` 为共同参数点。则
>
> **(a)** `G` 中**同名键跨轮取值零冲突**；所有冻结的
> `false` / `true` / `NOT_ACHIEVED` 登记构成一个一致赋值；
> **(b)** `Λ` 的每一层核心判据在 `σ*` 上**同时为真**，
> 联合判据向量 `J` 无矛盾项；
> **(c)** 七个真实探针在同一参数系下**全网格重算**不产生
> 越界 / 非确定性 / 像门违反；容量类量仍只依赖 `(m,b)`；
> **(d)** 与 T10/T11/T12/T13 合取：`¬Dom` 不变、碰撞率紧界不变、
> `D_res ≤ m·b` 不变、8.0× 缺口仍在、定理 R 不变。
>
> **证明骨架**：(a) 逐键比对 7 份 relations，冲突只可能来自
> 某轮事后改写历史登记 —— 而 S1–S95 与 append-only 口径禁止这类改写，
> 故一致性是**结构性**的，靠实测核对而非假设。
> (b) 各层定理的判据要么是结构谓词（T1/T8/T13），
> 要么是同一 `StateSpec` 上的计数恒等式（T10/T11/T12），
> 其成立条件共享 `(m,b,Q)`，无互相排斥的约束。
> (c) 由各探针自身的 determinism / image / bound 门。
> (d) 由 T10–T13 与 (b)。∎

**预注册判据**：
- **T14(a)** 逐键比对 R70–R76 七份 relations：
  登记 `n_shared_keys`、`n_conflicting_keys`、冲突明细（若有）；
  核对 `strict_rsi` 全为 `"NOT_ACHIEVED"`、
  `g19_cleared` 全 False、`all_axes_dominant` 全 False、
  `l2_real_quality_blocked` 全 True（仅在该键存在的轮次）。
  强猜测 **T14(a′)**「存在跨轮同名布尔键取值冲突（证据链裂缝）」
  **预期被证伪**，证伪如实登记。
- **T14(b)** 在 **σ\*** 上逐模块算联合向量 `J`：
  `T1` C 五谓词、`T8` cap/N_max/theta_bytes 恒定、
  `T10`  analytic bound 与 `¬Dom`、`T11` collision_rate ≥
  analytic lower bound、`T12` k_res ≤ min(K,cap) 且
  readout 不扩张像、`T13` 接线启用 4 轮不变式；
  强猜测 **T14(b′)**「T11 紧界与 T12 上界在同一 σ* 不可同时满足」
  **预期被证伪**。
- **T14(c)** 七个真实探针各跑一次 `run_grid()`（或等价入口），
  汇总每轮 `row_count` 与三类门（确定性 / 像门 / 越界）的违反数；
  强猜测 **T14(c′)**「某探针在联合参数系下产生门违反」
  **预期被证伪**。
- **T14(d)** 与 R70–R76 的 relations 交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 真重算门**：`n_modules_loaded ≥ 7` 且 `n_grids_run ≥ 5`，
  且每轮 row_count > 0；否则判 `TRIVIAL_NO_RECOMPUTE`。
- **★ 共同点门**：必须存在**同一个 σ\*** 被 ≥5 层判据求值，
  否则判 `TRIVIAL_NO_COMMON_WITNESS`。
- **★ 冲突不隐藏门**：若 `n_conflicting_keys > 0`，必须如实登记
  全部冲突明细并判 `T14_NEEDS_REVIEW`，**不得**因"结论仍 NOT_ACHIEVED"
  而把冲突洗掉。
- **★ 层间不冒充**：联合一致性**不是**新定理能力、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  B8 仍 opt-in default-OFF、NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮若重现 8.0× 缺口，与 R69/R74/R76 的读数
  是**同一缺口的联合见证复核**，不写成新能力或历史结论修复。

### 标注（不打折）

固定 seed 合成整数打包；**零真实 LM / 零标准 benchmark /
零 ppl / 零配对 CI / 零设备二进制 / 零 torch /
零注意力文件触碰 / 零既有源码改动 / 零删除 / 零 token**。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/g11/g12/g13/g14/g16/g17/g18/g19_cleared=false`、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`g13_fixed=false`、`r69_g13_landed=false`、
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`、
R76 的三个预注册证伪登记**全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S95 逐字保留。

## 5 停止条件 S96–S99（新增）

- **S96** 不得把 T14 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T13 被推翻」；不得隐藏 B8 仍是 opt-in
  default-OFF、NOT_A_MIXER、registry 未污染；
  不得把联合一致性写成「自进化已在运行」或 L2 质量结论。
- **S97** 不得隐藏 T14(a′)/T14(b′)/T14(c′) 三个预注册强猜测的
  证伪或命中；不得把「上界紧」改写成「C 兼容臂能取到上界」；
  不得隐藏跨轮冲突明细（若有）。
- **S98** 不得隐藏真重算门、共同点门、冲突不隐藏门中的任何一项；
  不得把 `TRIVIAL_NO_RECOMPUTE` / `TRIVIAL_NO_COMMON_WITNESS`
  包装成 T14 成立；`all_axes_dominant` / `complete_beyond` 恒 false。
- **S99** 不得借 T14 销掉 L1–L7 / G1–G7 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  主链报告保留 226/226，不虚报；
  `g19_cleared` 恒 false；上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**证据链的纯 NumPy 闭包核对**，不是新质量实测、不是严格 RSI。
独立子进程验证器零探针模块、零 torch，重算全部关系并挡声明注入；
对「多处字段自洽且不翻转结论」的纯数值伪造本地无法密码学区分，
须靠外部复跑，不宣称防恶意伪造。

## 7 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI /
   目标机 —— 「全超」唯一能判定的地方，本轮仍 BLOCKED。
2. 有 torch 的目标机重跑 V22–V26 级联，把 R75 的
   `BLOCKED_MISSING_TORCH` 升级为真实结论。
3. G19 真实任务紧性、G11 设备侧 chunked scan、G14 训练 λ/α
   投影、L3-b / G1–G7。做完**仍不是严格 RSI**。

若要严格 RSI，需显式授权放弃契约 C 另开分支 —— 会作废 I0、
§9.3、S1–S99 与全部复现性保证，本轮**默认不启用、不替用户决定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r77_check.py` / `validate_r77.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 ★ ★ 本轮想证的定理未被证成：T14_NEEDS_REVIEW

7 份 relations 共 **316** 键、**65** 个跨轮共享键，逐键比对：

| 项 | 实测 |
|---|---|
| 同名键取值冲突 | **1** |
| 冲突明细 | `probe_row_count`：`18` / `189` / `270` |
| 布尔结论型冲突 | **0** |
| 非元数据结论型冲突 | **0** |
| `strict_rsi` | **7/7** `NOT_ACHIEVED` |
| `g19_cleared` | **7/7** `false` |
| `all_axes_dominant` | **5/5** `false` |
| `l2_real_quality_blocked` | **5/5** `true` |

`probe_row_count` 在 R72/R73/R74 分别表示各自探针的网格规模
（18 / 270 / 189），是**同名元数据键复用**，不是布尔结论矛盾。
但 §3「★ 冲突不隐藏门」写死
`n_conflicting_keys > 0 ⇒ T14_NEEDS_REVIEW`，
不得因「结论仍 NOT_ACHIEVED」而把冲突洗掉。

→ **预注册强猜测 T14(a′) 被命中而非证伪**，
判定 **`T14_NEEDS_REVIEW`**。不事后把判据改成「只看布尔键」、
不假称零冲突、不销账；登记**新增债 G20**
（跨轮同名元数据键复用 / 命名卫生债），
建议维护侧统一加轮次前缀或改名，本轮**不擅改历史报告**。

> 连续第十一轮「证据链会被自己的数据否掉」，但这次否掉的
> 是**本轮想证的定理本身**，不是某一轮的过强猜测。
> 这正是预注册的价值：它不让「结论仍 NOT_ACHIEVED」成为
> 洗掉一个真实命名卫生问题的理由。

### 9.2 ★ ★ 两个预注册强猜测被证伪

**T14(b′) 0 命中**：`σ*=(m=2,b=3,Q=2,bits=6,cap=64,N=6)` 上
`collision_rate=0.0 ≥ analytic_lower_bound=0.0`（T11 紧界可达）
与 `k_res=8 ≤ min(K,cap)=64`（T12 像门不违反、
`D_res=3.0 ≤ 6.0`）**同时成立**；
联合判据向量 `J` **14/14 全真、0 假**、6 层见证。

**T14(c′) 0 命中**：7 个真实探针加载、5 个网格
（36 / 72 / 18 / 270 / 189 = **585 行**）全量重算，
确定性 / 像门 / 上界三类**真违反 0**。

**(d) 守恒**：`8.0×` 缺口仍在、`T12(a′)` 仍 0 命中、
定理 R 不变、`D_res ≤ m·b` 闭包不变式不变，
T1/T8/T9/T10/T11/T12/T13 结论逐项不翻案。
本轮 8.0× 与 R69/R74/R76 的读数是**同一缺口的联合见证复核**，
不互相销账、不是新能力。

### 9.3 本轮运行期自查（3 次，全部留档）

V43 最终 **28/28**、**132/132 污染负例全 REJECT**、独立子进程
`ACCEPT`（34 项独立重算），过程不是一次绿：

1. **grid audit 口径自查**：首版把 `within_t5_bound=False`
   （T10 预期对照臂）与 `at_or_above_upper_bound=False`
   （正常情形）也算作违反，制造假负数（135/189/9 等）。
   改为**只数显式真违反键**后归零。改工程不改判据。
2. **CHANGELOG 用词语自查**：验收项要求「不洗掉」明确字样，
   而 CHANGELOG 只写了「把冲突洗掉」。补为
   「**不洗掉**冲突、不事后改判据、不假称零冲突」。
3. **★ 负例电池首跑 130/132**：2 个漏网都是「改汇总字段的
   细项但汇总标志未动」——`star_joint.t12.readout_
   never_expands_image` 与 `new_debt.cleared`。
   验证器新增 4 道**加严**字段级门禁（t12 像门、
   `J.T12_image_gate`、G20 cleared/id），
   真报告仍 `ACCEPT`，最终 **132/132 全 REJECT**。

> 每次先读 raw rows / items 定位真因，再改工程，
> 不改判据、不放宽、不销账。三个预注册强猜测均在 §3 实测前写死。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V43 接入。
相对 R76 HEAD **零既有源码改动**；零删除 / 零 token /
零沙盒绝对路径 / 零注意力文件触碰。
`g8/.../g19_cleared=false`、**新增 `g20_cleared=false`**、
G19 真实任务紧性仍不做、L3-b / G3 1B oracle /
**L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
R76 三个预注册证伪登记、D1 双形式逐位仍 False、
`g13_fixed=false`、R67–R76 各轮证伪登记全部不变；
P3–P6 一项未动、定理 R 不变、§9.3 / §9.6 /
S1–S95 逐字保留，新增 S96–S99。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
