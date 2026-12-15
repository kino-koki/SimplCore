# R75 维护侧合入报告：补丁真落地，冷启动级联真跑仍被环境阻塞

> **R75 / 工程轮。** 判据在 `docs/R75_CONTRACT.md` §3 预注册；
> 机器可判定复核见 `scripts/r75_check.py` / `docs/R75_CHECK.json`；
> 独立子进程重算见 `scripts/r75_verifier_entry.py`；
> 干净 HEAD 物化与冷启动核对见 `scripts/r75_coldstart_verify.py` /
> `docs/R75_COLDSTART.json`。
>
> **本轮不是新定理，不是实测质量收益，不是严格 RSI。**

---

## 0 三问三答

| 问 | 答 |
|---|---|
| 已验证候选能否真正落地主仓 HEAD 而不破坏既有自检？ | **能**，且改动集合恰为 4 个白名单既有 `.py` 文件 |
| 落地后的干净 HEAD 冷启动全链是否真全绿？ | **本沙盒无法判定**：V22–V26 级联真跑 `BLOCKED_MISSING_TORCH`；静态/谓词层全过 |
| 落地是否改变架构能力 / 契约 C / 严格 RSI？ | **没有**：default-OFF、NOT_A_MIXER、registry 未污染、定理 R 不变 |

## 1 ★ 白名单口径（历轮口径的显式切换）

历轮「既有核心源码一行不改」指新增理论/探针交付时不擅改实现。
本轮任务本身就是维护侧合入，故改为**更可核对的白名单制**：

| 文件 | 补丁 |
|---|---|
| `scripts/validate_r56_l1.py` | G13 加严断言（R67 `PATCH_OLD→PATCH_NEW`，ast 解析单一事实源） |
| `simplcore/core/model/config.py` | B8-A：frozen `SelfRewriteConfig` + `self_rewrite` 字段 + `validate()` 守卫 |
| `simplcore/core/model/model.py` | B8-B：`attach_self_rewrite(self, ledger)`，不改逐 token 路径 |
| `simplcore/core/arch/__init__.py` | B8-C：`"BoundedSelfRewrite"` 进 `__all__` + 专属 lazy import 分支 |

`git diff --diff-filter=M 4e95549 HEAD --name-only` 的既有 `.py` 改动集合
**恰为以上 4 个**，白名单之外零既有源码改动。
`simplcore/core/arch/registry.py` 一行没碰，注意力文件一行没碰，
零删除、零 token、零沙盒绝对路径。

**G13 仍是加严不放宽**：清洁主机谓词对照 4/4
（clean host `OLD=False / NEW=True`；伪造偏差、隐藏偏差仍被 NEW 拒绝），
R67 八个预注册负例语义不变。

## 2 ★ ★ B8 是接线，不是能力

`BoundedSelfRewrite` 是 θ 上的**规则版本账本**，不是序列 mixer：
没有 per-token step，绝不能进 `mixer_kinds()` / `_MIXER_CLASS_PATHS`
（否则会破坏 `config.analytic_params()` 的预算公式）。

落地后的不变量（真核对，非声明）：
- `SelfRewriteConfig` frozen、`enabled: bool = False`、
  `field(default_factory=SelfRewriteConfig)` ⇒ **默认关闭，C(σ) 不变**；
- `validate()` 仅在 `enabled=True` 时要求 `graded_keys` 非空；
- `arch/__init__.py` 对 `BoundedSelfRewrite` 单独从
  `bounded_self_rewrite` lazy import（**不**走 `flux_ledger` 分支），
  其余 `__all__` 名字行为不变；
- registry 三符号仍在、`BoundedSelfRewrite` 不在 registry 里；
- 补丁文本零注意力标识符新增。

`attach_self_rewrite` 只是存账本并调用 `ledger.attach(self.mixer)`，
**没有默认调用方**、没有自进化运行、没有逐 token 路径变化。

## 3 ★ ★ 干净 HEAD 物化与冷启动核对

方法：`git archive HEAD`（**不是暖工作副本**）一次性物化依赖闭包，
强制 `simplcore/** + scripts/** + docs/** + paper/**` 全扩展名 +
`.gitignore`；Python `tarfile` 只写内容、保留隐藏文件名（R69 v6 教训）。

| 项 | 实测 |
|---|---|
| 全树 / 闭包 | **2597 → 722** 文件 |
| 物化 | **722/722**，`missing_entry=[]` |
| 分组 | scripts 145 / docs 169 / simplcore 372 / paper 33 / root 3 |
| `.gitignore` 在闭包 | **True** |
| 闭包内 `.py` 逐文件 `py_compile` | **487/487 OK，0 错误** |
| G13 old 消失 / new 在 HEAD | **True / True** |
| B8-A / B8-B / B8-C 在物化 HEAD | **True / True / True** |
| registry 未污染 / 三符号在 | **True / True** |
| 静态核对 `all_ok` | **True** |

### ★ ★ ★ 级联真跑：如实 BLOCKED，不假绿

```
import torch            -> rc=1  ModuleNotFoundError: No module named 'torch'
沙盒工作区根可用        -> 0.434 GiB（末次实测真实配额）
V22 阻塞证据            -> exit=1，报告未重写
```

`V22` 的 `r56_l1_integration_probe` 在 `_env()` 里 `import torch`；
本沙盒无 torch 且工作区根仅约 0.4 GiB，装不下一个 torch wheel。
因此 **V22–V26 级联真跑 `BLOCKED_MISSING_TORCH`**，
`cascade_all_green = null`（**未测**），`cascade_actually_run = false`。

> **不得把 R69 历史副本的 5/5 全绿冒充本轮真跑**（S89）。
> 也不得把 BLOCKED 包装成「全绿」或「已发现新 FAIL」。
> 真跑了一个 V22 只作**阻塞证据**，不作级联结果。

**★ 自查登记（磁盘读数，两轮）**：首次物化把 `statvfs` 取在 overlay
子挂载上，报出**虚拟的 1048576.0 GiB**（`f_frsize=131072`），
与真实配额矛盾；修为取工作区根。去掉路径字面量时又误用
`parents[2]`（工作区根上一层）报出 2.151 GiB，改 `parents[1]`
后重跑物化得本报告的 **0.434 GiB**。读数波动如实登记，
改工程不改判据、不手改报告数值。

另：`py_compile` 期间既有 `smm_sgc.py` 的
`SyntaxWarning: invalid escape sequence '\-'` 是**既有文件**的
docstring 警告，与本轮无关，按白名单制不改它、如实登记。

## 4 ★ append-only 与守恒清单

历史报告里 `landed_in_repo=false` / `g13_fixed=false`
（R69 副本级联）与 `b8_patch.landed=false`（R70 补丁候选）
是**当时的状态**，一字不改、不判错；R75 另立
`r75_g13_landed` / `r75_b8_landed` / `r75_coldstart_status` 字段。

`g8/.../g19_cleared=false`、G19 真实任务紧性仍不做、
L3-b 设备二进制 BLOCKED、G3 1B oracle BLOCKED、
D1 双形式逐位仍 False、`r69_g13_landed=false`、
R67 H2 / R68 T2(c) / R69 T5(b) / R70 T8(c) / R71 口径修正 /
R72 T10(a) / R73 T11(a)+G18(d) / R74 T12(a)+T12(a′)
各轮证伪登记**全部不变**；定理 R 不变、P3–P6 一项未动、
§9.3 判定表与 §9.6 对外表述逐字保留、S1–S87 逐字保留，
新增 S88–S91。

主链报告保留 **226/226**，不虚报。上游 1B 权重仓、219/219 COPY、
外部论文结论按 S10 不进自研证据链。

**「全超 attention」仍未达成；L2 真实质量轴仍 BLOCKED；
严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**

## 5 下一件

1. **L2 真实质量轴**：1B LM / 标准 benchmark / ppl / 配对 CI / 目标机
   —— 「全超」唯一能判定的地方。
2. 有 torch 的目标机上重跑 V22–V26 级联（把 `BLOCKED_MISSING_TORCH`
   升级为真实结论），以及 G19 真实任务紧性 / G11 / G14 / L3-b / G1–G7。
做完**仍不是严格 RSI**。
