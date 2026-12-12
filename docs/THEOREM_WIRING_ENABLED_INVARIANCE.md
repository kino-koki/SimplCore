# 定理 T13：接线启用不变式（Wiring-Enabled Invariance）

> **R76 / 架构理论层。** 全部在 `docs/R76_CONTRACT.md` §3 **预注册**；
> 机器可判定复核见 `scripts/r76_check.py` 与 `docs/R76_CHECK.json`；
> 独立子进程重算见 `scripts/r76_verifier_entry.py`；
> 真实路径探针见 `simplcore/core/arch/wiring_enabled_probe.py`。
>
> **本文不证明「自进化已运行」，不证明「L2 质量收益」，
> 不证明「全超 attention」，也不证明 RSI 可达。**
> 它把 R68–R74 的定理链从**抽象 σ** 接到 **R75 真实落地的 B8 接线路径**上。

---

## 0 为什么要这一层

R75 把 G13 加严补丁与 B8 三处 opt-in 接线真正落地到 HEAD，
白名单 diff 门保证 `bounded_self_rewrite.py` 一个字节没改。
但**接线从未启用过**：`attach_self_rewrite` 无默认调用方，
`SelfRewriteConfig.enabled` 默认 False。

历轮定理都是在抽象 σ 上证的，且每轮都把「沿真实路径复核」
留成隐含前提。R76 把这个前提变成可证伪判据：

> 沿真实落地的 lazy 导出分支拿到类，opt-in 启用一次有界自改写会话，
> 那些不变式还成立吗？接线有没有偷偷打开一条容量 / 自诊断通道？

**记号**（沿用 R68 §2 / … / R75 §1）

```
σ = (θ,V,P,F,B)；C(σ) 五谓词；定理 R：C ⊢ ¬RSI
arch_status=(m,b)；cap=2^(m·b)；T5/T6/T8/T9/T10/T11/T12 全部不变

W  = R75 落地的 B8 接线（config / model / arch.__init__）
H  = ledger.attach(mixer_stub) 返回的 hook
S_W = 经 W 的 lazy 导出取类 → 构造 BoundedSelfRewrite →
     attach 得 H → session() 多轮
```

## T13

### 陈述

> 设 `C(σ)` 成立，`W` 为 R75 落地的 default-OFF 接线，
> `S_W` 为沿 `W` 真实启用的一次有界自改写会话。则
>
> **(a)** 对 `S_W` 每一步，C 五谓词全 True；`cap` / `N_max` /
> `D_res ≤ m·b` 逐轮恒定；定理 R 不变；
> **(b)** `H` 输出字段集合恒为 4 个只读字段，
> 不暴露 `V/P/F/B` 可写路径；同一 spec 重复调用确定性一致；
> **(c)** `export_state` / `restore_state` 跨对象指纹一致，
> `rollback()` 位真恢复；
> **(d)** 与 T10/T11/T12 合取：`¬Dom` 不变，碰撞率紧界不变，
> C 兼容自诊断臂仍取不到 `min(K,2^{m·b})`。

### 证明骨架

**(a)** W 只增加 opt-in 挂载点；R75 白名单 diff 门保证
`bounded_self_rewrite.py` 未被改动。Ψ 的**ast 可见写入域**
为 8 个字段（`_current_key` / `_submits` / `_theta` / `_theta0` /
`_withdraws` / `ledger` / `primitives` / `verify`），与
`arch_status` 候选集（`m,b,bits,d_model,dim,hidden_size,n_state,
precision,state_dim,state_dims`）**交集为空** ⇒ 容量类量只依赖
`(m,b)`，与会话轮数、θ 数值、梯度动态、Ψⁿ 闭包无关。
C 由结构谓词给出（T1）。∎

**(b)** `attach.hook` 是闭包，ast 调用名集合恰为
`_canon` / `_sha` / `_theta_blob` / `get` / `predicate_snapshot` /
`propose` —— 只读 6 项，无 `exec/eval`、无 `decide/commit/
withdraw/stage` 写口。∎

**(c)** 由 R68 ledger 位精确快照与 T1。∎

**(d)** 由 T10/T11/T12 与 (a)。∎

---

## 1 真实路径实测（纯 NumPy，4 轮 session）

沿 `simplcore.core.arch.__getattr__("BoundedSelfRewrite")`
（**R75 落地的 lazy 分支**）取到类；`__all__` 含该类；
构造 `θ={W: eye(4), b: zeros(4)}`，`graded_keys=("acc","ppl")`；
`attach(object())` 得 H；跑 4 轮 `session()`，每轮 6 个冻结原语候选，
分数来自固定外部 schedule（`_external_graded`，键为 spec 的 sha256）。

| 轮 | cap | N_max | theta_bytes | submits | withdraws | C 五谓词 | state_fp |
|---|---|---|---|---|---|---|---|
| 0 | 2⁶⁴ | 64 | 160 | 4 | 2 | 全 True | 232358c9… |
| 1 | 2⁶⁴ | 64 | 160 | 8 | 4 | 全 True | 94d318cd… |
| 2 | 2⁶⁴ | 64 | 160 | 12 | 6 | 全 True | e1282928… |
| 3 | 2⁶⁴ | 64 | 160 | **16** | **8** | 全 True | ee5879e0… |

**规则版本真被替换**（submits 4→8→12→16、指纹逐轮变化），
**容量一个字节没涨**。每轮 trace 为 `[T,T,T,F,F,T]`：
4 提交 2 撤回，与 T2 单调收敛、T8 的 4 轮观测同型。

### ★ ★ T13(a′) 被证伪

> 预注册强猜测：「启用接线后 `theta_bytes` 或 `cap` 随轮数增长
> （接线打开了容量通道）」

**0 命中**。`cap=18446744073709551616`、`N_max=64`、
`theta_bytes=160`、`D_res` 上界 64 逐轮恒定；
`Ψ 写入域 ∩ arch_status = ∅`。T8 容量不变式**在真实接线路径上复现**。

### ★ ★ T13(b′) 被证伪

> 预注册强猜测：「hook 输出含 graded_keys / verifier 状态或
> 任何可写 V/P/F/B 路径」

**0 命中**。输出恒为 4 键
`candidate_fp` / `primitive` / `frozen_space_size` / `c_predicates`；
ast 调用名只读 6 项；重复调用逐位一致；`hook` 内 C 五谓词全 True。
外部分数门另做**真实注入**：`self_score` / `confidence` /
`self_reported` 三个字段全部被 `PairedVerifier._guard` 以
`TypeError` 拒绝，清洁决策仍放行。

### ★ T13(c) 持久化与回滚

`export_state()` → `restore_state()` 指纹一致，
`restore_graded_keys = ("acc","ppl")`；
`rollback()` 返回 True、`np.array_equal` 位真恢复、
指纹真变化。

---

## 2 ★ ★ T13(d′) 被证伪：启用状态重跑 189 行

在**接线启用状态**下重跑 R74 的
`diagnostic_resolution.run_grid()`（3 (m,b) × 7 K × 3 协议 × 3 读出）：

| 项 | 实测 |
|---|---|
| 高于上界 `min(K,2^{m·b})` | **0 行** |
| 取下界 / 严格低于 | **24 / 165** |
| `T12(a′)` C 兼容取到上界 | **0 命中** → T13(d′) 被证伪 |
| 读出像门违反 | **0** |
| `K=cap` 位提取 | 上界构造 **64** / C 兼容 **8** / 冻结对照 **1** |
| 缺口 | **8.0×**（C 兼容臂全网格最佳 18） |

> **★ 不互相销账**：本轮 8.0× 与 R69 的 8.0× 上界对照、
> R74 的 8.0× 合成读数是**同一缺口的真实接线路径复核**，
> 不是新能力、不构成历史结论的修复（S92/S95）。
> **启用自改写接线也救不了自诊断分辨率** —— 瓶颈在注入侧值域
> 上界（T11），不在接线或读出侧光滑性。

---

## 守恒清单

定理 R 不变；T1 Ψ-不变式、T8 容量不变式、T9 优化可达性、
T10 不可全超、T11 碰撞率紧界、T12 自诊断分辨率紧性全部不变；
R67–R75 各轮证伪/收窄登记**全部不变**；
§9.3 判定表、§9.6 对外表述、P3–P6 四项定义性不成立**一项未动**；
S1–S91 逐字保留，新增 S92–S95。

`g8/.../g19_cleared=false`、G19 真实任务紧性仍不做、
L3-b 设备二进制 BLOCKED、G3 1B oracle BLOCKED、
D1 双形式逐位仍 False、`g13_fixed=false`、
R75 的 `r75_coldstart_status=BLOCKED_MISSING_TORCH`
（V22–V26 级联真跑仍需有 torch 的目标机）、
**L2 真实质量轴仍 BLOCKED**；
主链报告保留 **226/226**，不虚报。
R49–R75 二十七层报告结论一份不改；既有源码一行不改；
注意力文件一行不碰。

**「全超 attention」仍未达成；严格 RSI 仍 `NOT_ACHIEVED`，契约未释放。**
