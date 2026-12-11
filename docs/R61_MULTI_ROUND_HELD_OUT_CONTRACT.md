# R61 契约：8 轮连续自进化 + held-out 门 + 门口径错位 + 递归加速判定

> 本文件**先于** `scripts/r61_multi_round_probe.py`、
> `scripts/r61_verifier_entry.py`、`scripts/validate_r61.py`
> 与 `docs/R61_MULTI_ROUND_VALIDATION.json` 落盘。
> 用户指令：「继续」（承接 R60「B5 审计 + 受控合成闭环 7/7」）。
> 本轮日期 2026-12-11。R49–R60 十二层报告结论**一份不改**。

## 0 一句话

R60 把闭环跑通 7/7，但自己在 §2.1 登记了一个缺口：
**训练 loader 与 eval_loader 同一批合成 A，是同分布拟合，无 held-out。**
R61 用 8 轮连续自进化、每轮**未见域**做门，把闭环往前推一层，
抓出两个真结果：一个真正面、一个真负面，并把 P4「递归加速」
从「无观测」变成**实测无加速**。
**严格 RSI 仍 `NOT_ACHIEVED`；定理 R 不变；契约 C 未释放。**

## 1 实验设计（全部在 R60 补丁后的副本模块上）

沿用 R60：`simplcore/unity/model.py` 补丁只作用于临时副本、
`patch --dry-run` → `patch` → `py_compile` →
`spec_from_file_location` 重载，**绝不写回仓库**（治理⑪）。
基座 = R59 迁移产物（合成 GPT-2 风格 state_dict → `hf_bridge`），
主干逐位冻结；`seed=0, V=1024, D=128, L=2, H=512, lr=1e-2`；
合成 codec = `ord(c) % V`；`UnityConfig(num_experts=1, top_k=1)`。

**每轮 t = 0..7 三批数据互不相交**：

| 批 | 生成 | 用途 |
|---|---|---|
| `T_t` | tag `100+3t`，shift 0 | 训练候选专家（`steps=20`，有效 12） |
| `H_t` | tag `101+3t`，shift 1 | **该轮 held-out**（门评估，训练从未见过） |
| `H*` | tag 999，shift 3 | **固定探针**（8 轮共用，测当前模型 CE 序列） |

门沿用既有实现：`cand_ce = evaluate_standalone(base, head, cand, H_t)`
与 `base_ce = evaluate_standalone(base, head, None, H_t)`，
`cand_ce <= base_ce + 0.02` → ACCEPT 并 `publish_expert`。

**三臂 CE（R61 新增后两臂，不改既有源码）**：

1. `cand_ce(H_t)` —— 既有门用（`base + 单候选直接相加`）
2. `ce(unity, H_t, domain=最新专家槽)` —— **强制路由到新专家**
3. `ce(unity, H_t)` —— **发布后默认 MoE 路由**（真实推理口径）

外加每轮发布前后在固定 `H*` 上测 `C[t] = ce(unity, H*)`。

## 2 ★ 真结果

### 2.1 真正面：held-out 门 8/8 接受

> 下表为**探索性预跑读数**；探针最终数值以
> `docs/R61_MULTI_ROUND_VALIDATION.json` 为准，验收判据只验
> **关系**（接受数、CE 序关系、Δ² 判据），不硬编码绝对小数。

| t | `base_ce(H_t)` | `cand_ce(H_t)` | 门 |
|---|---:|---:|---|
| 0 | 36.882 | 17.587 | ACCEPT |
| 1 | 38.081 | 18.435 | ACCEPT |
| 2 | 36.975 | 15.433 | ACCEPT |
| 3 | 37.103 | 19.081 | ACCEPT |
| 4 | 39.957 | 22.932 | ACCEPT |
| 5 | 39.701 | 20.238 | ACCEPT |
| 6 | 37.586 | 16.813 | ACCEPT |
| 7 | 38.389 | 18.474 | ACCEPT |

★ R60 §2.1「同分布拟合」的限定在 **held-out 合成域**下不成立：
候选在未见文本上 CE 显著低于裸主干。
**但这仍是合成字符分布，不是真实任务、不是真实经验、不是泛化到自然语言**；
HarnessDev / S³Gym 的反面证据继续有效（S35）。

### 2.2 ★ ★ 真负面：`GATE_EVAL_INFERENCE_MISMATCH`

逐轮实测（同一 `H_t`；探索性预跑 4 轮读数，最终数值见报告）：

| t | 门用 `cand_ce` | 强制路由新专家 | 发布后默认 MoE | 差值 |
|---|---:|---:|---:|---:|
| 0 | 17.407 | **17.407** | 49.158 | **+31.751** |
| 1 | 16.915 | **16.915** | 63.092 | **+46.176** |
| 2 | 16.226 | **16.226** | 56.893 | **+40.667** |
| 3 | 18.596 | **18.596** | 60.090 | **+41.494** |

**`cand_ce ≡ 强制路由到最新专家的 CE`（数值逐位一致）** ——
说明既有门评的是「主干 + 单候选、绕开 router」这一**强制路由口径**；
而 `publish_expert` 之后，真实推理走
`UnityModel.forward` 的 `MoE 路由（top_k=1，全体专家）`，
**不是同一个函数**。

后果：门 ACCEPT 只保证「若把流量全给新专家，CE 是 17.4」，
**不保证发布后默认模型达到 17.4**（实测 49–63，差 31–46 CE）。
发布确实改善了当前模型（`before 73.97 → after 49.16`），
但**门所测收益被 router 稀释**。

根因不在训练：`train_standalone_expert` 训练的是候选专家，
`ExpertRouter.proj` 在构造期随机初始化（`std=0.01`）后**从不训练**，
新专家行按 R60 补丁 `std=0.01` 小随机扩展，
MoE 的 argmax 大概率仍落在旧专家上。
**这是工程债（router 未训练 / 门口径错位），不是 RSI 障碍。**

### 2.3 ★ 真负面：8 轮无递归加速（P4 由「无观测」变「实测无」）

固定探针 `H*` 上，发布前 + 8 轮发布后的当前模型 CE 序列
（探索性 8 轮预跑读数；探针最终序列见报告，判据为「连续 ≥3 轮
`Δ²>0 且 Δ>0`」的**布尔关系**，不绑定具体小数）：

```
C = [75.399, 76.372, 77.285, 75.057, 75.301, 75.782, 72.124, 72.810, 74.696]
Δ  = [-0.973, -0.912, +2.228, -0.244, -0.481, +3.658, -0.686, -1.887]
Δ² = [+0.061, +3.140, -2.472, -0.237, +4.140, -4.345, -1.200]
```

判据（验证器硬编码）：**连续 ≥3 轮 `Δ²>0 且 Δ>0`**（改进速率本身递增）。
实测 **False**：`C` 非单调、Δ 有正有负、Δ² 交替变号。
专家数 `1→9` 是**线性加槽**，不是递归变强。

★ 本轮**不翻案**。这把 R58 定理 R 里 **P4「无开放世界反馈 / 递归加速无观测」**
从「无观测」收紧为「**在 8 轮受控合成闭环里实测无加速**」。
定理 R 的结论与证明**不变**（它零 `NOT_MEASURED` 依赖），
本轮只是补了一条独立实证，不构成翻案依据。

### 2.4 真正面（对照）：候选本身有效，问题在路由

`强制路由新专家 CE = cand_ce ≈ 17` 远低于 `base_ce ≈ 37`，
证明**候选专家确实学到了东西**；
默认 MoE 的 49–63 是 router 未把流量给它造成的稀释，
不是训练失败。两者不互相冒充。

## 3 ★ 边界：不销账、不跃迁

| | 状态 |
|---|---|
| 8 轮 held-out 连续闭环（补丁副本） | **`VERIFIED_ON_PATCHED_COPY`** |
| `GATE_EVAL_INFERENCE_MISMATCH` | **`FOUND_LOCAL_VERIFIED`（登记，不写回）** |
| 递归加速 | **`NO_RECURSIVE_ACCELERATION_MEASURED`** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 改进者不强于被改进者 | **仍 False**：专家是有限预算注册槽 |
| P4 递归加速 | **实测无**（8 轮 Δ² 交替） |
| P5 开放世界反馈 | **仍 False**：确定性合成 codec |
| P6 无梯度/无证明器 | **不变**：主干更新律一字未改 |
| 严格 RSI | **`NOT_ACHIEVED`** |

★ 本轮是**闭环压力测试 + 两个真发现**，不是能力跃迁。
R60 的 `controlled_synthetic_closed_loop_verified=true` 继续成立；
R59 的 `selfevolution_achieved=false` 在「真实自进化」口径下继续成立。

**S35** 把 held-out 8/8 接受表述成「真实任务收益 / 真实泛化 /
自然语言泛化 / 改进者变强」→ 按 S5 拒绝提交。
**S36** 把门用 `cand_ce` 表述成「发布后模型达到该收益 /
门评估 == 真实推理 / 门口径无错位」→ 按 S5 拒绝提交。
**S37** 把 8 轮 `1→9` 线性加槽表述成「递归加速 / P4 已达成 /
改进速率递增」→ 按 S5 拒绝提交。
S30–S34 继续有效。按 S10，用户贴的
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。

## 4 独立验证器口径

`scripts/r61_verifier_entry.py` 独立 OS 子进程、
`probe_module_loaded=false`，**`torch_imported=true` 正向断言**
（与 R56/R59/R60 同口径；R55/R57/R58 为 `false`，如实并列）。
自己实现 namespace 旁路 + 57 别名、自己构造合成 state_dict / codec /
3×8+1 批数据、自己读 patch 并应用到**自己的临时副本**、
`py_compile`、重载补丁模块、自己重放 8 轮三臂 CE 与 Δ/Δ²。
污染负例覆盖 `rsi_achieved` / `contract_released` /
`real_task_gain` / `real_experience_used` /
`recursive_acceleration` / `p4_achieved` / `gate_inference_match` /
`device_binary_verified` / `g8_cleared` / 自评分 / 篡改规格 /
篡改 checksum / 顶层自报结论等。

## 5 判定分层（不因本轮翻案）

| | R60 | **R61** |
|---|---|---|
| 代码全闭合 / 接口兼容 / B5 审计 / 闭环 7/7 | 已达成 | **全部不变** |
| held-out 门 | 未跑（同分布拟合） | **8/8 ACCEPT（合成域）** |
| 门口径 vs 推理口径 | 未发现 | **`GATE_EVAL_INFERENCE_MISMATCH`** |
| P4 递归加速 | 无观测 | **`NO_RECURSIVE_ACCELERATION_MEASURED`** |
| 真实开放世界自进化 / 契约 / 定理 R | false/false/不变 | **全部不变** |
| L3-b 设备二进制 / G8 / G3 1B / G1–G7 | BLOCKED/false | **全部不变** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S34 **逐字保留**，
新增 §23 与 S35/S36/S37。

## 6 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46–R60 全部条款、S1–S34 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
**`simplcore/unity/model.py`（含 B5）**、
`unity/evolution.py` / `experience.py` / `router.py` / `config.py` /
`expert.py`、`model/hf_bridge.py`、`arch/purity.py`、`csrc/*`、
`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`/`r60_*`、
`validate_backend.py` V1–V26 断言、
`docs/G8C_*` / `R58_*` / `R59_*` / `R60_*` 报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。R49–R60 十二层报告不改写结论，R61 是第十三层。
本轮既有脚本**仅改 2 个**（V27 聚合 / 计数）。

## 7 下一件

1. **维护侧另一 PR**：把 B5（与 B4）补丁落到真实源码；
2. **工程债 G9（新增登记）**：无回归门改用「发布后 MoE 前向」口径，
   或训练 `ExpertRouter.proj` 让新专家拿到流量 —— 两者都是**改既有演化语义**，
   本轮只诊断、给数据、不写回；
3. **目标机**：`r59_target_build.sh <cuda|hip>` → PTX/HSACO →
   设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
4. **G1–G7 / M3** 实证债；
5. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–4 仍不是严格 RSI；只有 5 才是换路，不是本轮擅自做的事。**
