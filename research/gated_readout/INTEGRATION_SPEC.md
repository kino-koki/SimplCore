# INTEGRATION_SPEC — 把 gated_readout 接回主架构的接口规范

> **状态：规范 + NumPy 参考，尚未提供 PyTorch 运行时实现。**
> 沙盒环境无 `torch`（`ModuleNotFoundError`），无法对主仓库代码做运行时验证。
> 本文件只定义**接口契约、参数/状态账、开关语义与必须补的测试**，
> 供主仓库侧实现时逐条对照。**不要把它读成「已经融合进 simplcore/」。**

---

## 1. 对齐的云端基线

| 项 | 值 |
|---|---|
| 分支初切 | `main@0df6be6`（`audit(attention): v48 ...`） |
| 本次合并目标 | `main@149f174`（`research(compat): R62 G9 影子门/router 训练对照`） |
| 主架构接口来源 | `simplcore/core/arch/registry.py`、`purity.py` |

从 `registry.py` 读到的约定（**逐字依据，未改**）：

- 每个 mixer 需提供 `init_state` / `step`（O(1) 流式）；
- `MixerSpec` 收敛 `build(cfg)` / `family` / `respects_content_gate` /
  `respects_local_conv`；
- 新增 mixer 只需「实现类 + 在 `_register_builtin()` 登记 `MixerSpec`」两处。

从 `purity.py` 读到的约定：

- `assert_pure_config`（建模前挡配置开关）、
  `assert_attention_free`（建模后遍历 `named_modules()`）、
  `assert_registry_pure`（注册表内类不含注意力）三层断言；
- `SimplCoreConfig.validate()` 的 mixer 白名单来自 `registry.mixer_kinds`。

---

## 2. 关键设计判断：**不新增 mixer**

第十五/十六轮的改动全部发生在 **block 级读出端**，不在序列混合递推内部：

```
递推（不变）  c = Σ_s k_s(ρ,θ,φ,β) · v_s       ← mixer 负责，LTI，O(1) 状态
读出（新）    h = s · (c/rms(c)) ⊙ [0.5 + α ⊙ (σ(Wg q) − 0.5)]
logits        = h · Wout + b
```

因此：

| 是否 | 项 | 理由 |
|---|---|---|
| ❌ | 登记新 `MixerSpec` | 递推没变，不是新 mixer |
| ❌ | 改 `validate()` 白名单 | 不新增 mixer kind |
| ❌ | 触发 `assert_registry_pure` 变更 | 注册表不动 |
| ❌ | 改 `init_state` / `step` | 流式状态一个字节不变 |
| ✅ | 新增 **block 级横切开关** | 类似 `gate_ab` 的处理方式（registry 注释里说 `gate_ab` 是横切开关，由 `SimplCoreBlock` 在查表前处理） |

> `purity.assert_attention_free` 遍历 `named_modules()` 时，新模块名不得含
> `Attention` / `attn`；建议命名 `RmsGatedReadout`，且不含任何
> `(L,L)` 打分、`softmax`、Q/K/V 投影。第十六轮 C5 契约已对 NumPy 参考
> 做过 AST 扫描（sgc 分支 `np.exp` / `softmax` / `.max(` 零命中）。

---

## 3. 建议开关与默认值

| 开关 | 默认 | 语义 |
|---|---|---|
| `readout_rms_gated` | **`False`** | 总开关；关闭时**逐位等价**于现有路径 |
| `readout_alpha_init` | `1.0` | 门强度初值；`0` ⇒ 门不携带 query 信息 |
| `readout_kernel_learnable` | `False` | 是否让 `ρ,θ,φ,β` 参与训练 |
| `readout_kernel_beta_init` | `0.0` | `β=0` ⇒ 核逐位等价于第十三/十四轮固定阻尼振荡核 |

**关闭路径必须逐位回退**：`α=0, β=0, s=1, b=0` 时 readout 退化为
`h = 0.5·c`；配合 `ks` 吸收常数后与现有输出逐位一致（第十五轮 C1、
第十六轮 C1 已验证 `mix_variation=0`）。

---

## 4. 参数账与状态账（必须随实现一起报）

| 类别 | 增量 | 是否常驻状态 |
|---|---|---|
| `Wg` | `D²` | ❌ 参数 |
| `alpha` | `D` | ❌ 参数 |
| `s` | `1` | ❌ 参数 |
| 核 `ρ,θ,φ,β` | `4` | ❌ 参数 |
| `b` | `V` | ❌ 参数 |
| **常驻状态** | **`0`** | 仍 `2·M·D` 累加器 |

> 若主仓库 `gates.py` 已有可复用的 content-gate 投影，`Wg` 可不新增 ——
> 需实现时确认，不能凭本规范假定。

**状态与 L 无关**这条不变（第十六轮 C4：`L∈{16,64,256,1024}` 恒 32 elem）。
**训练侧 FFT / 推理侧 IIR 对偶**不变：核不随输入/时间变，仍是同一卷积算子
（第十五轮 C6、第十六轮 C4）。

---

## 5. 必须补的测试（主仓库侧，本沙盒无法执行）

1. **零回归**：`readout_rms_gated=False` 时，整段前向与流式递推
   与基线逐位一致（fp32 容差沿用 `docs/NUMERICAL_STABILITY.md`）。
2. **三形式一致**：整段 / 分块 / 流式 `Δ=0`（NumPy 参考第十五轮 C3：
   `1.1e-16`；第十六轮 `round16.py` 同构）。
3. **纯度三层**：`assert_pure_config` / `assert_attention_free` /
   `assert_registry_pure` 全 PASS，且不新增白名单项。
4. **梯度**：`Wg/alpha/s/ρ/θ/φ/β/b/Wout` 有限差分
   （NumPy 参考第十五轮 `2.3e-7`、第十六轮 `8.6e-11`）。
5. **状态账**：`L∈{64,512,2048,8192}` 常驻字节恒定，不随 L 增长。
6. **参数账**：`config.analytic_params()` 需加 `D² + D + 5 + V` 项，
   与实测参数量一致（registry.py 注释指出参数公式曾四处漂移，务必同步）。
7. **两轴区分回归测试**（第十六轮新增）：LM 质量轴可赢、
   **内容寻址轴主干仍近 chance**；防止日后把两者混写成
   「主干全面优于 attention」。

---

## 6. 与云端 R62 G9「影子门 / router」的关系

`main@149f174` 新增 `docs/R62_G9_GATE_AND_ROUTER_CONTRACT.md` 与
`scripts/r62_g9_gate_probe.py`，提交说明含「影子门/router 训练对照 +
累计损害 + 路由行随机性；严格 RSI 仍 NOT_ACHIEVED」。

⚠️ **该契约文档在本环境未能读取**（raw 与 API 请求均超时），因此本规范
**不与之比较、不假定互补或冲突**。合并前请主仓库侧确认：

- 「影子门」是作用在递推内部还是读出端；
- 命名是否与我们建议的 `readout_rms_gated` 撞车；
- 若它同样在读出端，是否需要合并成一个开关而非并列两个。

两侧改动**零路径重叠**（本目录只在 `research/gated_readout/`；
R62 只动 `docs/` 与 `scripts/`），因此 merge 不会有文件冲突，
但**语义重叠与否未核实**，这一条如实登记。

---

## 7. 本轮明确没做的事

- ❌ 没有写 `simplcore/core/arch/` 下的 PyTorch 类（沙盒无 torch）；
- ❌ 没有修改 `registry.py` / `purity.py` / `config.py` / 任何预设；
- ❌ 没有跑 `scripts/validate_imports.py` 的 8 项自检；
- ❌ 没有 GPU / bf16 / `torch.compile` / CUDA Graph 下的吞吐实测；
- ❌ 没有 1B 规模、真实语料 `equal_budget` 验证。

NumPy 参考实现：`round15.py`（机制 + 18 项核验）、
`round16.py`（两轴复核 + 四轴审计）。两者都不 import `simplcore`，
纯 CPU，可直接作为数值 oracle 的对照来源。
