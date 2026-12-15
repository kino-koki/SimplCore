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

✅ **第二十二轮已核实（`合并前语义冲突核对_二十二轮.md` / `results_round22.json`
20/20 PASS）**：契约文档、`R62_G9_VALIDATION.json` 与 `scripts/r62_g9_gate_probe.py`
均已读到。结论是**零语义重叠、命名不撞车、无需合并成一个开关**：

- 「影子门」是 **MoE 专家发布门**（`G_orig` / `G_shadow_base` / `G_shadow_current`，
  比较 `cand_ce` / `post_publish_ce` / `base_ce` / `current_ce`），
  **不是递推内部也不是读出端门控**；
- `router.proj` 是 `UnityModel.forward` 里专家散射
  `h2 = h + Σ_e w_e·expert_e(h)` 的路由投影，作用层级在 `simplcore/unity/`
  迁移栈 / MoE 自进化工程债副本，且只在探针临时副本上训练（治理⑪）；
- 契约全文「读出 / 递推 / mixer / SGC」**0 命中**；两套命名
  （R62：`router.proj` / `publish_expert` / `UnityModel` / `experts`
  vs 我们：`readout_rms_gated` / `φ_q` / `Wgp` / `assoc_phi_gate`）**交集为空**；
- ⇒ **保留两个独立开关，不改名、不合并、不需要重跑 R62 探针**。

两处易误读已澄清：探针 `_make_state` 里的
`blocks.0.attn.q_proj.weight` / `rope.freqs` 是**合成 GPT-2 风格 state_dict 的
上游迁移键名**，不是 SimplCore 含 attention（`zero_attention_module: true`）；
「影子门 0/8 全拒」与「8/8 全接」是同一判据换基线，不是矛盾实验。
R62 自身仍是 `strict_rsi=NOT_ACHIEVED` / `g9_fully_fixed=false` /
`contract_released=false` / `real_task_gain=false` 的降级态。

两侧改动**零路径重叠**（本目录只在 `research/gated_readout/`；
R62 只动 `docs/` 与 `scripts/`），merge 不会有文件冲突；
第二十一轮另核 `722af41c...79cc6e78` 的 84 个文件也零重叠。
合并前主仓库侧只剩一个一句话检查：确认 `unity/` 命名空间下无同名
`readout_rms_gated` 开关。

> 未纳入本轮比较：`docs/R64_G9_JOINT_ABLATION_CONTRACT.md`（已下载）。
> 它是 R62 的后续联合消融，不改变「层级在 unity/MoE」这一判定。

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

---

## 8. 第二十轮硬墙登记追加的移植前置条件（P0）

三道结构性硬墙核对（见 `三道结构性硬墙_对齐登记.md` / 总报告 §40）后，
**在把本目录的 `φ_q` 门 / 谱指纹桶移植进 `simplcore/core/arch/` 之前**，
必须先满足下列条件，否则实现建立在有缺陷的默认配置上：

1. **先修默认字典，再叠门**（`docs/frequency_grid_fix.md` §6）：
   默认 `logfreq` 在 `M=32` 时数值秩 **24/32**、cond≈**1e16**（本环境复算
   `1.854e17`），低频端基近乎共线。推荐配置必须显式指定：

   ```
   single + init_mode="linear" + kernel_norm="analytic_l2" + num_bases=32
   ```

   `sgc_multi_scale` 保持 opt-in —— `docs/MULTISCALE_MEMORY.md` §3 实测
   等参数下**净负 0.9%**（读门把慢段关掉，只剩半套基）。
   在塌缩字典上加 readout 路由 = 「在错误的层修」。

   ★ 本目录 toy 用单个标量核 `ks=ρ^u`（等价 `M=1`），**不触发**该缺陷；
   但 §1 已声明 `M=1,D=32` 是研究性压缩配置，主架构默认 `M=64`，
   **toy 结论不可外推**。

   ★★ **第二十一轮已把本条从「建议」升级为有 toy 证据的硬约束**
   （`round21.py` / `复测结论_二十一轮.md` / 总报告 §41）：
   2×2 等参数析因（字典 `logfreq`/`linear` × 内容门 off/on，四臂参数集合
   严格相等均 64 个，闭式 ridge、8 seeds）——

   | 字典 | 门 | held-out MSE | `cond(F=U@Ψ)` |
   |---|---|---:|---:|
   | `logfreq` 塌缩 | off | 6.285e+01 | 2.65e19 |
   | `logfreq` 塌缩 | **on** | **6.434e+01** | 2.65e19 |
   | `linear` 修好 | off | 3.248e+01 | 4.11e10 |
   | `linear` 修好 | **on** | **1.109e-06** | 4.11e10 |

   修好网格上叠门 MSE 掉到 `1.1e-06`（R² 1.0000）；塌缩网格上叠**同一个门**
   不仅无效，反而**显著净负 1.498**（CI `[−2.336,−0.657]`，p=0.001）；
   交互项 **+33.978** CI `[32.337, 35.644]`。
   ⇒ 顺序反过来就是 `docs/frequency_grid_fix.md` §6 说的「在错误的层修」，
   且代价是可测的负增益，不只是没收益。

2. **1M needle 不在本模块申报范围内**：`docs/RETRIEVAL_BOUND.md` 给 tuan-1b
   全 15 层 SNR≈2.8、单层 <1，容量 6.1× 够但固定维线性读出无法按 key 定位槽位。
   本模块 toy MQAR（n=32/r=16，joint EM 0.958）是「改读出结构」的路线验证，
   **不是 1M 实测**；GATE-2 分档与 `at_chance` 口径由主仓库侧负责。

3. **质量证据不可引用**：等参数 ±5%、≥1B token、多 seed、真实语料、
   ppl 不劣于 Transformer、实测吞吐闸门（G3/G4/G5、L0–L4）**一项未过**。
   本模块全部 ΔNLL 只可写「toy 等参配对下打平 / 赢」。
   ★ 报告里的 `0.617×` 是**状态元素比** `(2D+960)/(4D)`，不是 ppl 比。

4. §5 的测试清单需补一项：**字典数值质量门**（构造期 `_assert_numerical_rank`
   对 `logfreq` 目前仅 RuntimeWarning 放行），移植后不得以警告态上线。

**§6 挂账已清**：R62 G9 语义重叠第二十二轮核实为「零重叠、无需合并」；
R64 联合消融第二十三轮复核，层级词 0 命中、判定不变；
剩余仅「`unity/` 下无同名 `readout_rms_gated`」的一句话确认与推凭证。

## 9. 第二十三轮追加：1M 上的两道闸门（解析先验，不是实测）

`docs/RETRIEVAL_BOUND.md` §3 的「若实测显著高于 SNR 预测 ⇒ 学到非线性
内容寻址，本框架必须修」，在 1M 尺度上要过**两道**闸门：

| | 闸门 | 证据 | 状态 |
|---|---|---|---|
| (i) | 门须被真正学成**近硬指针** | R21 Part B：闭式弱门触发 0 次、构造硬指针上界触发 18 次 | toy |
| (ii) | **递推衰减先把离末尾最远的 needle 桶指数级抹掉** | R23：`ρ_max=0.9999`、L=1M，depth 0.25/0.50/0.75 残余 `1e−32.6 / 1e−21.7 / 1e−10.9`，比 ≈e⁻⁵⁰ | 解析先验 |

层累积还有一个量化拐点：`SNR(d)` 在 **d\*=2** 才跨过 1、**d=8** 才到 2，
d=15 为 2.821（与仓库 ≈2.8 一致）。

⇒ **移植后上 1M，不能只验「门学会了没有」，必须同时按
`docs/GATE2_NEEDLE.md` 的 `worst_depth_recall` 分桶**。
R23 的三档（`chance=0.125` / `2×=0.25` / below·at·pass）**全部留空待 GPU 实测**——
`RETRIEVAL_BOUND.md` §4 明写 SNR 不预测具体成功率，本目录不把 2.8 映射成
任何 recall 数字。

### §9 修正（第二十四轮，append-only）

上表 (ii) 的表述**只在当前 R19 乘性门实现下成立**。
R23 只算了 `ks_s=ρ^s`，漏了 `round19.py:221–222` 的
`w_s = ks_s · [λ+(1−λ)·sim_s]`。复算（`round24.py`，18/18 PASS）：

- sign-hash 指纹 `sim∈[−1,1]` ⇒ `mix∈[λ,1]` 是**结构硬上界**，
  乘性门最多 `1/λ=2×` 增益 / `0.693 nat`，**与训练无关**；
- 1M / depth 0.25：纯 SGC `2.669e−37` → 乘性门 oracle `5.337e−37`；
  抵消衰减需 `84.21 nat`，差 **121.5×**（L=1024 toy 已差约 10×）；
- 两条已知绕开路径：**log-space 加性 softmax-over-positions 门**（能抬回，
  但 = attention 族、破 `purity.py`）/ **定容 hash 旁路**（不受 `ρ^n` 影响，
  但放弃单 O(1) 状态，R8 总账 ≈1.007×）。

⇒ 第二道闸门不是无条件物理上限，而是
**「LTI/FFT 对偶 + attention-free 纯度 + 单 O(1) 状态」三者不可兼得**的取舍。

**移植硬判据**：保持三者时，1M / depth 0.25 最差桶目标权重占比上界
≈ `ks_target/λ = 5.34e−37`；GATE-2 实测若显著高于它，**必然引入了
softmax-over-positions 或定容旁路之一 ⇒ 直接判定架构越界**。
若产品要求 1M needle 达标，必须显式选一条绕开路径并接受对应代价，
**不能靠调 `Wgp` / 调 ρ 蒙过去**。

### §9 再修正（第二十五轮，append-only）

R25 把「构造上界」变成**习得证据**后，闸门链收成 5 层（27/27 PASS）：

| 层 | 闸门 | 移植含义 |
|---|---|---|
| 0 | **指纹容量** `r ≳ 1.6·2logL`；1M 需 r≈44，`round19` 用 8/16 | 上 1M 前先扩指纹维，否则连目标都认不出 |
| 1 | 门须学成**近硬指针** | R21 |
| 2 | 乘性门 `mix∈[λ,1]` 最多 2× | R24 |
| 3 | 习得 logit 门与需求**剪刀差**，L\* 在 toy 64~256 之间 | R25（手写 Adam 实测） |
| 4 | 固定 LTI 延迟峰**拟不出来**（R²≤0） | R25，第四条路封死 |

**两条必须写进移植说明的口径**：

1. **双口径**：`Δg = −n·logρ + log Z`。R24 的 **84.21 nat 是固定 ρ=0.9999 口径**；
   按 `ρ^L=e^{−α}` 归一口径 1M 只需 **15.41 nat**（差 5.5×）。固定口径
   crossover ≈ `L=1.24e5`，此前由 `log Z`（选择难题）主导、此后才由衰减主导。
   **不要把 84 nat 当普适常数**。
2. **sign() 不是缺陷**：二值指纹在可分率（r=16,L=16384：0.73 vs 0.29）与
   习得 Δg（L=1024：5.03 vs 1.69 vs 0.09）上都**优于**连续投影；
   它锁死的是 `mix` **幅度**（R24），不是**可辨识性**（R25）。两个轴分开设计。

⇒ 保持 LTI + 纯度 + 单 O(1) 状态并在 1M 达标，**没有任何已知门形式做得到**；
`5.34e−37` 越界判据不变，但「为什么学不出来」现在有机制解释：
(0) 指纹认不出 + (3) 习得动态范围随 L 反向缩放。

**清单**：`PUSH_MANIFEST.json` 为动态生成（逐文件 sha256、与 `main@79cc6e78`
零路径重叠、排除自身、零凭证），具体文件数与字节数**以清单为准**，
不在本规范里写死。给凭证后按此表逐文件校验即可。

**X-* 五闸门代理表**（`习得证据与容量墙_二十五轮.md` §5）：五条实机状态
**全部 BLOCKED**，`X-throughput` 标 `LEDGER ONLY`；
**代理 PASS ≠ 闸门通过**，不得用 toy 等参配对冒充 `X-equal-budget` 实机验收。


## 10. 第二十六轮：云端基线重定位（本节优先于以上所有 base 口径）

**认证 API 实证（2026-12-12）**：`/git/ref/heads/main` 权威值
`d8d688d3b0636d54c9c8959ba7fe180817bb21c9`；`/branches` 缓存给
`70d7c73c99ea`（**以 ref 为准**）；真实 **8 分支 / main tree 2691 条目**，
`CLAIM_STATUS.md` 已是 **v72 版**。外部页面快照 `00bac40 / 2 Branches / 0.1-α README`
是旧快照。本目录前 25 轮文档里的 `0df6be6` / `722af41c` / `79cc6e78` /
tree 2570 全部按 append-only 登记为**历史快照**，不静默改写。
`round14@a7020e2` / `round18@0ccc89c` 在远端且 main 中 `gated_readout` 命中 0
⇒ 分支隔离成立。

### 与 v72 的两处必须对齐（移植前先改口径）

1. **「最便宜」不得再主张**。云端 v72 同场 `16,384 B vs 4,096 B` 判
   「最便宜 ❌ 证伪（贵 4×）」；我们的 `0.617×` 只是 toy 状态**元素比**
   `(2D+960)/(4D)`，不是同场字节。R12 该结论降级为「toy 元素比，非质量/成本证据」。
   且 R26 扩 r 扫描显示 r=28/44（R25 给的 1M 指纹需求）对应
   `7.25× / 11.25×` RWKV-4 ⇒ 一扩容这个优势自己就破了。
2. **对外定位与 v72 同族**：「**同等便宜预算下的 O(1) 内容寻址检索协处理器**」。
   不要写「通用 LM 架构替代」「优于 Transformer」「最便宜」。

★ **本目录相对 v72 的真实增量**：云端写明「要全部达到只有两条路且都破当前设定」
（① 全矩阵 fast-weight + Wo 破纯度；② 扩预算上 340M 不再便宜）。
我们的**定容 hash 旁路**是它没有列的第三条 —— 不破 attention-free 纯度、
状态与 L/V 无关、总账 ≈1.007× 主干，代价明确为放弃单一 O(1) 状态。
移植说明里应把它单列，不要混进「两条路」。

### 权威对外文件

`FINAL_LEDGER.md`：可引用 / 不可引用数字、五层闸门链、X-* 五闸门最小实机清单
（五条实机全部 `BLOCKED`）、对外一句话。**对外沟通只读这一页。**
