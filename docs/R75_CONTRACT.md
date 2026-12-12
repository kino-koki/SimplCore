# R75 契约：维护侧合入轮（G13 加严补丁 + B8 接线）与干净 HEAD 冷启动复跑

> 契约先于代码。R49–R74 二十六层报告结论**一份不改**；历史报告里
> 登记的 `landed=false` / `g13_fixed=false` / `b8_landed=false` 是**当时的
> 状态**，按 append-only **一字不改、不判错**。严格 RSI 仍 `NOT_ACHIEVED`。
> 「全超 attention」按 T10 仍未达成；T11/T12 不变。
>
> **本轮是维护侧合入轮，不是理论轮。** 历轮反复登记的「下一件」第一条就是
> 「维护侧合入 G13 加严补丁与 B8 补丁候选、干净 HEAD 冷启动全链复跑」。
> 用户连续「继续」推到这一步，本轮真正执行它。
>
> ## ★ 与历轮「既有核心源码一行不改」口径的显式切换（实测前写死）
>
> 历轮该约束指**该轮新增理论/探针交付时**不擅改既有实现。本轮的任务本身
> 就是维护侧合入，故改为**白名单制**：
>
> 允许改动的既有文件**仅限以下 4 个**，且改动内容必须逐字等于
> `scripts/r75_landing.py` 中已验证的补丁文本（§3 预注册）：
>
> | 文件 | 用途 |
> |---|---|
> | `scripts/validate_r56_l1.py` | G13 加严补丁（R67/R69 已验证候选） |
> | `simplcore/core/model/config.py` | B8 接线点 A（默认关闭配置） |
> | `simplcore/core/model/model.py` | B8 接线点 B（opt-in 挂载方法） |
> | `simplcore/core/arch/__init__.py` | B8 接线点 C（lazy 导出） |
>
> **白名单之外零改动**；零删除；零 token / 零沙盒绝对路径；
> 注意力文件**一行不碰**；`registry.py` **一行不碰**（B8 NOT_A_MIXER）。
> 这不是放宽判据，是把「不许改」换成**更可核对的「只许改这 4 处、且逐字
> 等于已验证补丁」**，并由独立验证器核对 diff。
>
> **§3 的补丁文本与判据一次性预注册，实测后写 §9「实测后追加」，
> 不事后挑数字、不事后改判据、不把证伪藏掉。**

## 0 本轮回答的问题

R66 发现「干净 HEAD 冷启动全链触发 11 条级联 FAIL」；R67 给出加严补丁；
R69 在**副本**里证明补丁级联 5/5 全绿，但 `landed_in_repo=false`、
`g13_fixed=false`；R70 给出 B8 三处接线的可编译补丁候选，
`landed=false`。此后每轮都把这两项登记为「维护侧待合入」。

本轮三问：
1. 已验证候选能否**真正落地**到主仓 HEAD 而不破坏既有自检？
2. 落地后的**干净 HEAD**（不是暖工作副本）冷启动全链是否真的全绿？
3. 落地是否改变任何架构能力/契约 C 谓词/严格 RSI 判定？

## 1 记号与既有事实

```
C(σ) 五谓词；定理 R：C ⊢ ¬RSI
T8（容量对 Ψⁿ 恒定）/ T9（训练动态）/ T10（不可全超）/
T11（碰撞率紧界）/ T12（自诊断分辨率）全部不变

G13 补丁：加严不放宽 —— 环境偏差有无都必须显式且自洽登记
B8 规格：BoundedSelfRewrite 是 theta 上的 RULE-VERSION LEDGER，
         不是序列 mixer；三处 opt-in 挂载点全部 default-OFF
```

`scripts/self_rewrite_registry_spec.py`（R69）三锚点逐字命中；
`docs/R70_CHECK.json` 的 `b8_patch` 记录 3/3 锚点 + 3/3 语法 OK +
registry 未污染 + `not_a_mixer=True`。
`docs/R67_G13_PATCH.json` 记录 8 个预注册负例全过；
`docs/R69_G13_CASCADE.json` 记录 4/4 clean-host 因果对照 +
665 文件闭包 + V22–V26 **5/5 真重写全绿**（但仅在 clone 内）。

## 2 与既有实现的接口事实

- G13 补丁文本以 `scripts/r67_g13_patch_verify.py` 的
  `PATCH_OLD` / `PATCH_NEW` 为**单一事实源**，用 `ast.literal_eval` 解析
  （R69 已指出正则取双反斜杠会 SyntaxError）。
- B8 补丁文本按 `REGISTRY_SPEC["attachment_points"]` 的 `edit` 描述实例化，
  三处锚点分别为 `@dataclass\nclass GateConfig:` / `class SimplCoreBlock` /
  `__all__ = [`；补丁后整文件 `compile()` 语法检查，不 import 包。
- 冷启动复跑复用 R69 的**依赖闭包物化**法（一次 `git archive` +
  Python `tarfile` 只写内容、保留 `.gitignore`、不 `lstrip("./")`），
  闭包强制 `simplcore/** + scripts/** + docs/** + paper/**` 全扩展名。

## 3 预注册补丁与判据（实测前写死）

### 3.1 G13 落地（L1）

- 目标 `scripts/validate_r56_l1.py`，`PATCH_OLD → PATCH_NEW` 一次替换。
- 判据：`PATCH_OLD not in HEAD 文本` ∧ `PATCH_NEW in HEAD 文本`
  ∧ 整文件 `py_compile` OK ∧ 8 个 R67 预注册负例语义仍成立。

### 3.2 B8 落地（L2，三处）

- **A（config.py）**：锚点前插入 frozen dataclass `SelfRewriteConfig`
  （`enabled=False` / `primitive_space_size=6` / `graded_keys=()`）；
  在 `SimplCoreConfig` 字段区末尾加
  `self_rewrite: SelfRewriteConfig = field(default_factory=SelfRewriteConfig)`；
  在 `validate()` 中仅当 `enabled=True` 时要求 `graded_keys` 非空。
- **B（model.py）**：`SimplCoreBlock` 增加 `attach_self_rewrite(self, ledger)`
  —— 存 ledger 并调用 `ledger.attach(self.mixer)`，**不改逐 token 路径**。
- **C（arch/__init__.py）**：`__all__` 增加 `"BoundedSelfRewrite"`；
  `__getattr__` 对它单独 lazy import `bounded_self_rewrite`
  （**不**走 `flux_ledger`，否则会取错类），其余名字行为不变。

判据（三处合并）：
- 3/3 锚点逐字命中、`old_chars/new_chars` 登记、3/3 整文件 `compile()` OK；
- **默认关闭不变量**：`SelfRewriteConfig().enabled is False`、
  `SimplCoreConfig().self_rewrite.enabled is False`（静态 ast 核对 +
  不 import torch 的轻量核对）；
- **NOT_A_MIXER / registry 未污染**：`registry.py` 三符号仍在，
  `BoundedSelfRewrite` **不**出现在 `_register_builtin` /
  `_MIXER_CLASS_PATHS` / `mixer_kinds` / `analytic_params()` mixer 分支；
- **C 谓词不变**：补丁不改 `bounded_self_rewrite.py` 本身，
  Ψ 13 字段域、cap、N_max 全部不变；
- 零注意力标识符新增。

### 3.3 干净 HEAD 冷启动全链复跑（L3，**本轮核心**）

预注册判据（与 R69 反假绿同型、**不放宽**）：

- 从**合入后的 HEAD** 用 `git archive` 物化闭包到临时目录，`git init` +
  baseline commit（**不再在副本里打补丁**，因为补丁已在 HEAD）；
- 逐个跑 **V22 / V23 / V24 / V25 / V26** 五个套件；
- 每个套件必须同时满足：`exit == 0` ∧ **报告真重写**
  （mtime 前进或字节变化，**不删除** tracked 报告）∧
  `summary.all_pass == true`；
- `G13_CASCADE_ALL_GREEN_ON_LANDED_HEAD` 当且仅当 5/5 全满足；
- 登记闭包规模、物化文件数、`.gitignore` 在闭包内；
- 主链 `docs/BACKEND_VALIDATION.json` 保留 **226/226**，不虚报重跑。

**★ 预注册强猜测 L3(a)**：「落地后的干净 HEAD 冷启动会暴露新的级联
FAIL（合入改动破坏历史套件的字节/行数自检）」。**预期被证伪但不预先
判定**；若出现 FAIL，如实登记 `G13_LANDED_CASCADE_HAS_FAILURES`，
不修环境迎合、不放宽断言、不删报告。

### 3.4 平凡通过防护

- **★ 真重写门**：不接受「读到旧报告即算绿」（R69 v1 假绿）。
- **★ 白名单 diff 门**：`git diff HEAD~1 HEAD` 中既有文件的改动集合
  必须**恰为** 4 个白名单文件；白名单内改动必须逐字等于补丁文本。
- **★ 层间不冒充**：合入是工程可复现性修复，**不是**架构能力、
  不是 L2 质量结论、不是严格 RSI；B8 是 default-off 的 opt-in 接线，
  **不是**自进化已运行 / 不是 mixer 注册。

### 标注（不打折）

零真实 LM / 零标准 benchmark / 零 ppl / 零配对 CI / 零设备二进制 /
零注意力文件触碰 / 零删除 / 零 token / 零沙盒绝对路径。
上游 1B 权重仓、219/219 COPY、外部论文结论按 S10 不进自研证据链。

## 4 不销账清单（逐条显式）

`g8/g11/g12/g13/g14/g16/g17/g18/g19_cleared=false`、
G19 真实任务紧性仍不做、L3-b 设备二进制 BLOCKED、
G3 1B oracle BLOCKED、D1 双形式逐位仍 False、
`r69_g13_landed=false`（历史登记，不改）、
R67 H2 / R68 T2(c) / R69 T5(b) / R70 T8(c) / R71 口径修正 /
R72 T10(a) / R73 T11(a)+G18(d) / R74 T12(a)+T12(a′) 各轮证伪登记
**均不变**；定理 R 不变、P3–P6 四项定义性不成立一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S87 逐字保留。

**★ 本轮新立字段**（不改历史）：`r75_g13_landed` / `r75_b8_landed` /
`r75_coldstart_all_green` / `r75_g13_fixed_in_head`（仅表示**该可复现性债**
在 HEAD 上已修复，**不**表示 G13 能力债清零）。

## 5 停止条件 S88–S91（新增）

- **S88** 不得把维护侧合入包装成「严格 RSI 达成 / 全超 attention /
  定理 R / T8–T12 被推翻」；不得隐藏 B8 是 opt-in default-off、
  NOT_A_MIXER、registry 未污染；不得把接线写成「自进化已运行」。
- **S89** 不得把 G13 落地写成「放宽断言」或「历史报告判错」；
  不得隐藏冷启动复跑的真重写门；不得用暖工作副本冒充干净 HEAD；
  不得把 `landed=false` 历史登记说成错误。
- **S90** 不得把白名单外改动偷偷带入；不得删任何文件、不得引入
  token / 沙盒绝对路径 / 注意力标识符；`registry.py` 与注意力文件
  一行不碰；白名单内改动必须逐字等于已验证补丁。
- **S91** 不得借落地销掉 L1–L7 / G1–G7 / L3-b / G3 1B oracle /
  **L2 真实质量轴**任何一笔实证债；主链报告保留 226/226，不虚报；
  `g19_cleared` 恒 false；上游/外部结论不并入自研证据链（S10）。

## 6 边界（不打折）

本轮是**已验证补丁的维护侧落地 + 干净 HEAD 物化复跑**，
不是新定理、不是实测质量收益、不是严格 RSI。
独立子进程验证器零探针模块、零 torch，重算全部关系并挡声明注入；
对「多处字段自洽且不翻转结论」的纯数值伪造本地无法密码学区分，
须靠外部复跑，不宣称防恶意伪造。

## 7 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI / 目标机
   —— 这是「全超」唯一能判定的地方，本轮仍 BLOCKED。
2. G19 真实任务紧性、G11 设备侧 chunked scan、G14 训练 λ/α 投影、
   L3-b / G1–G7。做完**仍不是严格 RSI**。

若要严格 RSI，需显式授权放弃契约 C 另开分支 —— 会作废 I0、§9.3、
S1–S91 与全部复现性保证，本轮**默认不启用、不替用户决定**。

---

## 9 实测后追加（§3 原文与判据一字未改）

> ★ 本节在 `r75_landing.py` / `r75_coldstart_verify.py` /
> `validate_r75.py` 跑完之后追加。
> **不事后改判据、不事后挑数字、不把证伪藏掉。**

### 9.1 落地：4/4 白名单、7 处编辑、加严不放宽

`git diff --diff-filter=M 4e95549 HEAD --name-only` 的既有 `.py`
改动集合**恰为 §3 的 4 个白名单文件**；4/4 锚点逐字命中、
7/7 处编辑应用、4/4 整文件语法 OK、全部不变量 True。

清洁主机谓词对照 **4/4**：clean host `OLD=False / NEW=True`，
伪造偏差与隐藏偏差仍被 NEW 拒绝 ⇒ §3.1 的「加严不放宽」成立。

B8 三处为 **default-OFF 接线**：`SelfRewriteConfig` frozen、
`enabled=False`、`field(default_factory=...)`、
`validate()` 仅 enabled 时守卫 `graded_keys`；`attach_self_rewrite`
无默认调用方；`NOT_A_MIXER`、registry 三符号仍在且未污染；
补丁新增行零注意力标识符。§3.2 判据全过。

### 9.2 ★ ★ 干净 HEAD 物化：静态全过，级联真跑 BLOCKED

`git archive HEAD`（**非暖工作副本**）：全树 **2597 → 闭包 722 →
物化 722/722**，`missing_entry=[]`；分组 scripts 145 / docs 169 /
simplcore 372 / paper 33 / root 3；`.gitignore` 在闭包；
**487/487 个 .py 逐文件 `py_compile` OK、0 错误**；
G13 old 消失 / new 在 HEAD、B8 三处在物化 HEAD、
registry 未污染 ⇒ `static_checks.all_ok = true`。

**★ ★ ★ §3.3 的级联真跑 `BLOCKED_MISSING_TORCH`**：

```
import torch     -> rc=1  ModuleNotFoundError: No module named 'torch'
工作区根可用     -> 0.434 GiB（末次实测真实配额）
V22 阻塞证据     -> exit=1，报告未重写
```

V22 的 `r56_l1_integration_probe._env()` 需要 torch，本沙盒无 torch
且仅约 0.4 GiB 可用，装不下 wheel。故 V22–V26 级联**未测**：
`cascade_all_green = null`、`cascade_actually_run = false`。
真跑一个 V22 只作**阻塞证据**，不作级联结果。
**不拿 R69 历史副本 5/5 全绿冒充本轮真跑**（S89），
不把 BLOCKED 包装成全绿或「已发现新 FAIL」。
§3.3 的预注册强猜测 L3(a) 因此**无法判定**，不做猜测性结论。

### 9.3 本轮运行期自查（6 次，全部留档）

V41 最终 **29/29**、**110/110 污染负例全 REJECT**、独立子进程
`ACCEPT`（36 项独立重算），过程不是一次绿：

1. **落地脚本 `lazy_export` 不变量**误写成带引号字面量
   `'"BoundedSelfRewrite"'`，首跑 exit=1；修正后幂等复跑全绿。
2. **★ 磁盘读数三连纠**：首次取 overlay 子挂载报虚拟
   **1048576.0 GiB**；改路径字面量时误用 `parents[2]`
   （工作区根上一层）报 **2.151 GiB**；最终 `parents[1]`
   得 **0.434 GiB**。每次都改脚本并重跑物化，不手改报告数值。
3. **验收首跑 24/29**：独立验证器 `zero_attn` 键名笔误
   （应为 `r75_zero_attention_identifiers_added`）、重算项 33→36、
   注意力标识符检查误扫**自查代码里的字面量**（改查 4 个白名单
   文件真实 diff 新增行）、报告「守恒清单」标题、
   产物里残留沙盒路径字面量（由 commit message / `disk_source`
   去掉路径后重跑整条链）。
4. **★ ★ 负例电池首跑 102/110**：8 个漏网负例都是
   「改汇总字段的**细项**但汇总标志未动」——验证器只从汇总
   重算，未做字段级一致性核对（R72/R73/R74 教训重演）。
   新增三道**加严**门禁：`landing.rows[*].patched_syntax_ok` 与
   `syntax_all_ok`、`static_checks.all_ok` 与 8 个细项 +
   `py_compile_errors`、`clean_host_contrast.all_ok` 与逐行
   `ok == (old_got==old ∧ new_got==new)`。真报告仍 `ACCEPT`，
   负例电池 **110/110 全 REJECT**，含「把 BLOCKED 说成全绿」、
   「伪造 cascade_all_green=true」、「拿历史结果冒充」等注入。
5. 既有 `smm_sgc.py` 的 `SyntaxWarning: invalid escape sequence '\-'`
   是既有 docstring 警告，按白名单制不改、如实登记。
6. 连续三次干净 HEAD 物化核对（每次约 10 分钟 overlay `git add`），
   均为 722/722 物化 + 487/487 编译 OK，不因耗时长而跳过。

> 连续第九轮：**证据链会被自己的数据否掉**。每次先读 raw items /
> 报告定位真因，再改工程，不改判据、不放宽、不销账。
> 本轮验证器沿用**字段级**从句检查（R72 教训）。

### 9.4 守恒与最终验收

主链报告保留 **226/226**，不虚报；V41 接入。
`g8/.../g19_cleared=false`、G19 真实任务紧性仍不做、
L3-b / G3 1B oracle / L2 真实质量轴仍 BLOCKED、
D1 双形式逐位仍 False、`g13_fixed=false`、
`r69_g13_landed=false`（历史登记不改）、
R67–R74 各轮证伪登记全部不变；P3–P6 一项未动、定理 R 不变、
§9.3 / §9.6 / S1–S87 逐字保留，新增 S88–S91。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
