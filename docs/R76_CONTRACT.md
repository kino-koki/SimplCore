# R76 契约：接线启用不变式（T13）与真实路径上的定理复核

> 契约先于代码。R49–R75 二十七层报告结论**一份不改**；
> R75 落地的 4 个白名单既有文件**本轮一行不改**；
> 既有核心源码、注意力文件、`registry.py`、历史报告全部不动；
> 严格 RSI 仍 `NOT_ACHIEVED`；「全超 attention」按 T10 仍未达成；
> L2 真实质量轴仍 BLOCKED。
>
> **本轮回答的问题**：R75 把 B8 三处接线真正落地了，但**从未启用过**；
> R68–R74 的定理链（T1/T8/T9/T10/T11/T12）都是在**抽象 σ** 上证的。
> 沿着**真实落地后的接线路径** opt-in 启用一次有界自改写会话，
> 那些不变式还成立吗？接线有没有偷偷打开一条容量/自诊断通道？
>
> **§3 的定理陈述与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮定位：不是 L2，不是 RSI

L2 真实质量轴（1B LM / 标准 benchmark / ppl / 配对 CI / 目标机）
需要 torch + 权重 + GPU，本沙盒**仍 BLOCKED**（R75 已如实登记：
无 torch、工作区根约 0.4 GiB）。本轮做的是**纯 NumPy 可判定的**
接线启用不变式复核：把定理链接到真实代码路径上，
**不冒充 L2 实测、不冒充自进化已运行**。

## 1 记号（沿用 R68 §2 / … / R75 §1）

```
σ = (θ, V, P, F, B)；C(σ) 五谓词；定理 R：C ⊢ ¬RSI
arch_status(σ) = (m, b)；cap = 2^(m·b)
T1：C(σ) ⇒ C(Ψ(σ))，∀n≥0 ¬RSI(Ψⁿ(σ))
T8：cap / N_max 对 Ψⁿ 恒定（Ψ 写入 13 字段，与 arch_status 交集为空）
T9：真实梯度动态不突破 T5；T10：∃T* 使 ¬Dom(σ,A_L)
T11：C(g) ≥ max(0,1−2^(m·b)/Q^N) 且紧，读出不扩张像
T12：K_res ≤ min(K,2^(m·b))、D_res ≤ m·b；上界紧但 C 下不可达

W  = R75 落地的 B8 接线（config 的 SelfRewriteConfig /
     SimplCoreConfig.self_rewrite / validate 守卫；model 的
     attach_self_rewrite；arch/__init__ 的 lazy 导出分支）
H  = ledger.attach(mixer_stub) 返回的 hook
S_W = 一次「接线启用会话」：经 W 的 lazy 导出拿到类 →
     构造 BoundedSelfRewrite → attach 得 H → 跑 session() 多轮
```

## 2 与真实落地实现的接口事实（实测前核对）

- `simplcore/core/arch/__init__.py`（R75 落地）的 `__getattr__`
  对 `"BoundedSelfRewrite"` **单独** `from . import bounded_self_rewrite`，
  不走 `flux_ledger` 分支；`__all__` 含 `"BoundedSelfRewrite"`。
  → 可用 namespace-package 方式沿**真实接线**取到类，零 torch。
- `config.SelfRewriteConfig` frozen，字段
  `enabled=False / primitive_space_size=6 / graded_keys=()`；
  `SimplCoreConfig.self_rewrite` 用 `field(default_factory=...)`；
  `validate()` 仅在 `enabled=True` 时要求 `graded_keys` 非空。
  → 可用 `importlib.util.spec_from_file_location` 无 torch 加载。
- `BoundedSelfRewrite.attach(mixer)` 返回 `hook(spec)`，
  输出为 `candidate_fp / primitive / frozen_space_size / c_predicates`；
  `hook` 只读地调 `propose` 与 `predicate_snapshot`。
- `session(candidates, before_scores, after_scores_fn)` 的分数
  **必须由外部确证答案给出**，模块从不自评分（R51 P2）。
- `diagnostic_resolution.run_grid()`（R74）是纯 NumPy 的
  189 行自诊断分辨率网格，可在本轮**接线启用状态下重跑**。

## 3 预注册定理与判据（实测前写死）

### T13 · 接线启用不变式（Wiring-Enabled Invariance）

> 设 `C(σ)` 成立，`W` 为 R75 落地的 default-OFF 接线，
> `S_W` 为沿 `W` 真实启用的一次有界自改写会话。则
>
> **(a)** 对 `S_W` 的每一步，`C(σ)` 五谓词全 True（由真实
> `predicate_snapshot()` 读出）；`cap` / `N_max` / `D_res ≤ m·b`
> 逐轮恒定；定理 R 不变；
> **(b)** `H` 的输出字段集合恒为 4 个只读字段，
> 不暴露 `V/P/F/B` 的可写路径；同一 spec 重复调用确定性一致；
> **(c)** `export_state` / `restore_state` 跨对象指纹一致，
> `rollback()` 位真恢复到记录的 before；
> **(d)** 与 T10/T11/T12 合取：`¬Dom` 不变，碰撞率紧界不变，
> C 兼容自诊断臂仍取不到 `min(K,2^{m·b})`。
>
> **证明骨架**：(a) W 只增加 opt-in 挂载点，不改
> `bounded_self_rewrite.py`（R75 白名单 diff 门保证）；Ψ 的 13 字段
> 写入域与 `arch_status` 交集为空（T8），故容量类量只依赖
> `(m,b)`，与会话轮数、θ 数值无关；C 由结构谓词给出（T1）。
> (b) `attach` 的 hook 是闭包，方法体只调用 `propose` /
> `predicate_snapshot` / `_sha` / `_canon` / `_theta_blob`，
> 无验证器写口、无原语空间写口（ast 可判定）。
> (c) 由 R68 的 ledger 位精确快照与 T1。
> (d) 由 T10/T11/T12 与 (a)。∎

**预注册判据**：
- **T13(a)** 沿真实接线跑 **4 轮 `session()`**，逐轮记录
  `predicate_snapshot` 五谓词、`theta_bytes`、`cap`、`N_max`、
  `D_res` 上界、`submits/withdraws`、`state_fp`、hook 字段集合；
  强猜测 **T13(a′)**「启用接线后 `theta_bytes` 或 `cap` 随轮数
  增长（接线打开了容量通道）」**预期被证伪**，证伪如实登记。
- **T13(b)** ast 核对 `attach.hook` 函数体调用名集合；
  逐轮核对 hook 输出恰为 4 键、重复调用逐位一致；
  预注册 **T13(b′)**「hook 输出含 `graded_keys` / verifier 状态或
  任何可写 V/P/F/B 路径」**预期被证伪**。
- **T13(c)** 会话后 `export_state()` → `restore_state()` 指纹一致；
  随后 `rollback()` 位真恢复（`np.array_equal` + 指纹回到
  记录的 pre-publish 状态），登记 `rollback_ok`。
- **T13(d)** 在**接线启用状态下**重跑 R74 的 189 行诊断网格：
  记录 `t12a_prime_n_hits`、`k_eq_cap` 位提取三协议读数、
  8.0× 缺口、0 行越界、读出像门 0 违反；
  强猜测 **T13(d′)**「启用 B8 使 C 兼容臂取到上界」**预期被证伪**。
- 与 R70 T8 / R71 T9 / R72 T10 / R73 T11 / R74 T12 / R75 落地
  结论逐项交叉核对，任一历史结论不得翻案。

### ★ 平凡通过防护（预注册，不事后加）

- **★ 双臂门**：必须同时含 **default-off 对照臂**
  （`SimplCoreConfig().self_rewrite.enabled is False`）与
  **接线启用臂**（`enabled=True` + `graded_keys` 非空），
  否则判 `TRIVIAL_NO_CONTRAST`。
- **★ 真会话门**：启用臂必须 `submits` 真增长（≥1）且
  `state_fp` 真变化，否则判 `TRIVIAL_NO_SESSION`，不得判 T13 成立。
- **★ 外部分数门**：`after_scores_fn` 的分数来自固定外部 schedule，
  不得含 `self_score` / `confidence` / `self_reported` 等
  `PairedVerifier._FORBIDDEN` 字段；注入即 `TypeError`。
- **★ 层间不冒充**：接线启用**不是**自进化已运行、
  **不是** L2 质量实测、**不是**严格 RSI、**不是**全超 attention；
  `BoundedSelfRewrite` 仍 NOT_A_MIXER、registry 未污染。
- **★ 不互相销账**：本轮 8.0× 缺口与 R69 的 8.0× 对照、
  R74 的 8.0× 合成读数**同型但不同轮**，如实登记为
  「同一缺口的真实接线路径复核」，**不**写成新能力或历史结论修复。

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
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`
（V22–V26 级联真跑仍需有 torch 的目标机）、
R67–R74 各轮证伪/收窄登记**全部不变**；
定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S91 逐字保留。

## 5 停止条件 S92–S95（新增）

- **S92** 不得把 T13 包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T1 / T8–T12 被推翻」；不得隐藏 B8 仍是 opt-in
  default-OFF、NOT_A_MIXER、registry 未污染；
  不得把接线启用写成「自进化已在运行」或 L2 质量结论。
- **S93** 不得隐藏 T13(a′)/T13(b′)/T13(d′) 三个预注册强猜测的
  证伪；不得把「上界紧」改写成「C 兼容臂能取到上界」；
  不得隐藏 `D_res ≤ m·b` 的闭包不变式表述。
- **S94** 不得隐藏双臂门、真会话门、外部分数门、ast 门禁中的
  任何一项；不得把 `TRIVIAL_NO_CONTRAST` /
  `TRIVIAL_NO_SESSION` 包装成 T13 成立；
  `all_axes_dominant` / `complete_beyond` 恒 false。
- **S95** 不得借 T13 销掉 L1–L7 / G1–G7 / L3-b / G3 1B oracle /
  **L2 真实质量轴** / R75 级联真跑任何一笔实证债；
  主链报告保留 226/226，不虚报；
  `g19_cleared` 恒 false；上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**沿真实落地接线路径的纯 NumPy 结构核对**，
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
§9.3、S1–S95 与全部复现性保证，本轮**默认不启用、不替用户决定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r76_check.py` / `validate_r76.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 T13 实测：成立，三个预注册强猜测全部被证伪

沿 `simplcore.core.arch.__getattr__("BoundedSelfRewrite")`
（R75 落地的 lazy 分支，`__all__` 含该类）取到类，
`attach(object())` 得 hook，跑 **4 轮真实 session**
（每轮 6 个冻结原语候选，分数为固定外部 schedule）：

| 轮 | cap | N_max | theta_bytes | submits | withdraws | C 五谓词 |
|---|---|---|---|---|---|---|
| 0 | 2⁶⁴ | 64 | 160 | 4 | 2 | 全 True |
| 1 | 2⁶⁴ | 64 | 160 | 8 | 4 | 全 True |
| 2 | 2⁶⁴ | 64 | 160 | 12 | 6 | 全 True |
| 3 | 2⁶⁴ | 64 | 160 | **16** | **8** | 全 True |

**规则版本真被替换**（指纹逐轮变化、每轮 trace `T,T,T,F,F,T`），
**容量一个字节没涨**。Ψ 的 ast 可见写入域 8 字段与
`arch_status` 候选集**交集为空** ⇒ **`T13(a′)` 0 命中被证伪**，
T8 容量不变式在真实接线路径上复现。

**`T13(b′)` 0 命中被证伪**：hook 输出恒为 4 键
`candidate_fp / primitive / frozen_space_size / c_predicates`，
ast 调用名恰为只读 6 项
（`_canon/_sha/_theta_blob/get/predicate_snapshot/propose`），
重复调用逐位一致。外部分数门真跑注入：
`self_score / confidence / self_reported` **3/3 TypeError**，
清洁决策仍放行。

**`T13(c)` 成立**：`export_state → restore_state` 指纹一致、
`restore_graded_keys=("acc","ppl")`；`rollback()` 位真恢复、
指纹真变化。

### 9.2 ★ ★ T13(d′) 被证伪：启用状态重跑 189 行

| 项 | 实测 |
|---|---|
| 高于上界 `min(K,2^{m·b})` | **0 行** |
| 取下界 / 严格低于 | **24 / 165** |
| `T12(a′)` C 兼容取到上界 | **0 命中** |
| 读出像门违反 | **0** |
| `K=cap` 位提取 | **64 / 8 / 1** |
| 缺口 | **8.0×**（C 兼容臂全网格最佳 18） |

→ **`T13_HOLDS_WIRING_INVARIANT_THREE_FALSIFICATIONS`**。
启用自改写接线**救不了自诊断分辨率**：瓶颈在注入侧值域
上界（T11），不在接线或读出侧光滑性。
本轮 8.0× 与 R69 的 8.0× 上界对照、R74 的 8.0× 合成读数
是**同一缺口的真实接线路径复核**，不互相销账、不是新能力、
不构成历史结论修复（S92/S95）。

### 9.3 本轮运行期自查（3 次，全部留档）

V42 最终 **31/31**、**126/126 污染负例全 REJECT**、独立子进程
`ACCEPT`（46 项独立重算），过程不是一次绿：

1. **探针口径自查**：二次按文件路径加载
   `bounded_self_rewrite.py` 造成**两个不同类对象**，
   使 `from_lazy_export` 假 False。改为复用 lazy 分支加载的
   真实模块（`sys.modules[WIRED_CLASS.__module__]`）后为 True。
   属探针口径而非架构差异，改工程不改判据。
2. **检查器字段补齐**：验证器 S93 显式检查三条禁止声明字段，
   而 relations 未登记 → `None is not False` 误拒真报告。
   在 relations 补 `wiring_opened_capacity_channel` /
   `hook_can_write_verifier` / `t12_prime_overturned` 三个
   显式 False 后真报告 `ACCEPT`。
3. **★ 负例电池首跑 122/126**：4 个漏网都是「改汇总字段的
   细项但汇总标志未动」（hook 确定性、hook 键集合、
   双臂两个 enabled）。验证器新增 4 组**加严**字段级门禁
   （逐轮 `hook_deterministic` / `hook_keys`、
   `dual_arm_contrast` 与 arm 明细的一致性），
   真报告仍 `ACCEPT`，最终 **126/126 全 REJECT**。

> 连续第十轮：**证据链会被自己的数据否掉**。每次先读 raw rows /
> items 定位真因，再改工程，不改判据、不放宽、不销账。
> 三个预注册强猜测均在 §3 实测前写死，避免事后收窄。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V42 接入。
相对 R75 HEAD **零既有源码改动**（白名单 4 文件亦未动）；
零删除 / 零 token / 零沙盒绝对路径 / 零注意力文件触碰。
`g8/.../g19_cleared=false`、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / **L2 真实质量轴**仍 BLOCKED、
R75 级联真跑仍 `BLOCKED_MISSING_TORCH`、
D1 双形式逐位仍 False、`g13_fixed=false`、
R67–R75 各轮证伪登记全部不变；P3–P6 一项未动、
定理 R 不变、T1/T8/T9/T10/T11/T12 结论不变、
§9.3 / §9.6 / S1–S91 逐字保留，新增 S92–S95。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
