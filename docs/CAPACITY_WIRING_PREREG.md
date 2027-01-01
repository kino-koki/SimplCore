# 容量利用 × 写入门：3-seed 预注册 A/B（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/CAPACITY_WIRING_FORMAL.json`、
> `docs/CAPACITY_WIRING.json`、`docs/CAPACITY_WIRING_REPORT.md`。

## 0. 方法论与区制

按「像当时 sgc-h-long 一样」的模板：不改核、另加训练侧约束、原地融入唯一
主名、缺省逐位不变、两台各自报数不冲抵。本轮攻的是**容量利用**（零架构改动、
把 M 个基已给的门控自由度用起来），以及 L2 写入端钩子的源码级接线
（见 `docs/WIRING_PROBE.json`）。

torch 侧本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py --quick`
**未实跑**，只做 AST + 源码链静态核验；质量读数全部来自纯 numpy 等价台，
口径如实登记为"理念映射"，不冒充 torch 侧同形实证。

## 1. 不可破的契约

- 容量项只作用于**已有的内容门** `g = σ(x·W1)`，numpy 台为 (B,L,d)，
  最后一维是通道维；torch 侧 `capacity.py` 是 (...,M) 基维。公式逐条对应
  （伯努利熵 / 每维平均使用率平方），但**不宣称同形**。
- 零新增参数、零新增算子、不改状态、不改核、不引入 QKV/softmax 打分/
  跨槽归一化/RoPE/随 L 增长 KV；系数全 0 ⇒ 逐位等价、不建图。
- 三臂参数账仍由 `make_params` 同 seed 同形状派生；本台只跑 sgc 臂的
  A/B，**不宣称跨臂公平对照**（那是 200M 真机协议的职责）。

## 2. 预注册档位（全列出，不挑档）

基础配置：`rho_ladder_bench.cfg_for()`（s64 / arch_v4 / gain l2 /
read_balance / gate_skip / fft_train / Toeplitz，200 步，lr 1e-3，3 seeds）。

| 档 | capacity_specialization | capacity_balance |
|---|---|---|
| baseline | 0 | 0 |
| specialization | 0.01 | 0 |
| balance | 0 | 0.01 |
| both | 0.01 | 0.01 |

系数 0.01 取自 `docs/CAPACITY_UTILIZATION.md` 的推荐起点，**不扫系数、
不按结果调档**。

## 3. 两台各自报数

- **建模台**：每 seed 12 窗 × 3 seeds = 36 配对窗，held-out bpc128；
  与 baseline 逐窗配对 bootstrap CI（`n=4000`, `seed=20261217`）。
  另报前缀替换检验 `excess(L=256)`（目标区与局部 bigram 统计不变，
  只换前半段前缀）。
- **长度台**：同一批训练产物在 L∈{128,256,512} 的 mean bpc 与
  `bpc512 − bpc128`；报四档、不互相冲抵。

两台**各自成立、不得挑一张报**。

## 4. 判据（硬比较）

| 判据 | 定义 | 含义 |
|---|---|---|
| **C1** | `both − baseline`（建模台 36 窗）CI95 上界 < 0 | 容量项让建模真正变强 |
| **C2** | `both` 三 seed 的 `excess` CI95 下界全 > 0，且均值 > baseline | LM 真正学会长程内容 |
| **C3** | `both` 的 `bpc512 − bpc128 ≤ 0.05` | 长度轴不退化 |
| **C4** | 四档全列出、winner 按 bpc128 最小机械选定、不按结果改规则 | 不挑档 |
| **C5** | 默认关逐位不变 / 参数账一致 / 双路径对偶 / AST 纯度 / 零新增算子 | 契约守住 |

通关 = **C1 ∧ C2**。任一不成立即 `DENIED`，如实登记全部失败项；
**不得**用长度台或单档/单 seed 的有利读数冲抵建模台。

## 5. 先验与边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；本台预设可能找不到，不靠换胜利轴包装成"已解决"。
- 明确不重跑：读出侧输入依赖门、逐路可训门、乘性谱态兜底/命中调制注入门/
  分段 LSH/多尺度槽分区/读写解耦探针、ρ_t/θ_t 输入依赖、h_split 移植
  （均在 `docs/SGC_H_LONGCONTEXT_SEARCH.md` 已证伪清单）。
- 与 §1.1 冻结+ridge 机制对照、V1~V4 真训台、公平仲裁、冷存攻坚、
  原生突破、ρ 阶梯台各自成立，**不得冲抵**。
- tiny 规模（62 字符词表 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
