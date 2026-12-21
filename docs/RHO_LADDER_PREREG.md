# ρ 多速率阶梯：预注册判据与口径（产物前固定）

> 本文件在**任何探路/正式档产物产出之前**写定。产出后不得修改判据、
> 不得挑档、不得把不成立的判据改写成"趋势向好"。
> 机器产物：`docs/RHO_LADDER_DUAL.json`、`docs/RHO_LADDER_PROBE.json`、
> `docs/RHO_LADDER_FORMAL.json`、`docs/RHO_LADDER.json`、
> `docs/RHO_LADDER_REPORT.md`。

## 0. 换区制的依据（诊断，不是结论）

`production_train_bench.make_params` 把 8 个阻尼振荡基的 `logit_rho`
全初始化为 2.2 ⇒ ρ=0.9002、时间常数 τ=1/(1−ρ)≈10 步。实测 200 步
端到端真训后 ρ 仍是 0.895~0.905（τ≈9.5~10.8），**优化器没有把它推向长程**。
二阶 IIR 冲激 `h[n]=ρⁿ sin((n+1)θ)/sin θ` 在 n=64 的幅度只有 5.5e-3，
而前缀替换检验的前缀/目标分界正是 L/2=64 ⇒ **O(1) 状态在结构上够不着前缀**，
这解释了此前各台 `excess≈0`、`model_context_delta≈0.005`。
BPTT 下 ∂h/∂ρ ∝ n·ρ^(n−1) 在 n=64 处也小，形成"优化起点陷阱"。

本轮换的**区制**：不改算子、不加参数、不引入 LTV/softmax，只把已有的
8 个时不变极点**解析预置**成 τ 几何阶梯（τ=2…1024 等），让 LTI 谱核一开始
就覆盖长程时间常数。这是架构内部杠杆，不是对 mamba/transformer 的偏袒对照。

## 1. 不可破的契约

- ρ/θ/a/b 与 t 无关 ⇒ **LTI**；状态 O(M·d) 与 L 无关 ⇒ **O(1)**。
- 8 个 `logit_rho` 仍是可学标量，阶梯只是**常数 logit 偏置** ⇒
  参数账与三臂逐位一致、零新增参数、零额外算子、FLOPs 不变。
- 缺省 `sgc_rho_ladder=None` 逐位回到 ρ=0.9002 基线；
  FFT/Toeplitz 并行 ≡ 逐步 IIR 流式双形式、前向与梯度双对偶。
- 无 Q/K/V 三投影、无 softmax 成对打分、无跨槽归一化、无 RoPE/位置表、
  无随 L 增长的 KV cache、无输入依赖状态转移（与 Mamba LTV 严格可分）。

## 2. 探路（1 seed / 200 步 / s64）

**预注册 6 档，全列出，不搜索 winner 的超参自由度**（阶梯由解析公式给定）：

| 档 | 配置 |
|---|---|
| baseline | 无阶梯（ρ=0.9002 全同） |
| geometric | `sgc_rho_ladder=geometric`，τ=2…1024 |
| logtime | `sgc_rho_ladder=logtime`，τ=4…2048 |
| wide | `sgc_rho_ladder=wide`，τ=2…4096 |
| half | `sgc_rho_ladder=half`，τ=2…256 |
| geometric_pole | geometric + `sgc_pole_expand=8` + `sgc_pole_weight=slow` |

每档报 `bpc128`（12 窗）、前缀替换 `excess(L=256)` 与 CI95、
`model_context_delta`、训练 wall。

**Winner 规则（机械、产物前固定）**：
A = 满足 `excess` CI95 下界 > 0 的档；若 A 非空取 A 中 `bpc128` 最小者，
否则取全体中 `bpc128` 最小者。若 winner=baseline，则本区制**判负**并登记，
不改规则重选。

## 3. 正式档（3 seeds / 两表 / 三长度 / 三臂对称）

- 四臂串联：`sgc_ladder`（winner 阶梯）→ `sgc_baseline` → `mamba` → `transformer`。
- 步数由**产物前 20 步 wall 探测**固定：`equal_compute` 以 ladder 200 步为基准，
  其余臂按 `200 * probe[ladder]/probe[arm]` 补齐；`equal_steps` 四臂均 200 步。
- 3 个独立 seeds、每格 12 窗 × 3 = 36 配对窗、L∈{128,256,512}、
  配对 bootstrap CI（`n=4000`, `seed=20261217`）。
- 对手臂对称给最快实现（`mamba_parallel_scan=True`）；两表全列出，
  **不同表/不同台/不同长度不得互相冲抵**。
- 前缀替换检验保持目标区与局部 bigram 统计不变，只换前半段前缀；
  `excess = model_delta − bigram_delta`。

## 4. 判据（产物前固定，硬比较）

| 判据 | 定义 | 含义 |
|---|---|---|
| **R1** | 三 seeds 的 ladder `excess` CI95 下界全 > 0，且均值 > baseline | LM 真正学会长程内容 |
| **R2** | `equal_compute` 三长度 `ladder_minus_baseline` CI95 上界全 < 0 | 自身突破 |
| **R3** | `equal_compute` 三长度 `ladder_vs_mamba` CI95 上界全 < 0 | 同算力真正反超 mamba |
| **R4** | `bpc512 − bpc128 ≤ 0.05` 且 L512 `ladder_vs_transformer` 上界 < 0 | 长度轴不退化 |
| **R5** | dual 自证：双路径前向/梯度 <1e-12、参数账不变、LTI、O(1)、纯度 | O(1) 兑现（结构） |
| **F** | 参数账逐位一致 / 步数探测固定 / 对手臂对称 / 两表全列出 / 独立 seeds | 公平 |

**"真正的好"通关 = R1 ∧ R2 ∧ R3 ∧ F**（R4/R5 辅助登记）。
任一不成立即如实登记 `DENIED`，**不得**用 `equal_steps` 表或单档/单 seed
的有利读数冲抵 `equal_compute` 表。

## 5. 如实登记的不对称点

ρ 阶梯是 **sgc 专属的初始化先验**（解析预置、非搜索），mamba/transformer
没有对应极点参数，无法给等价的一维。因此本台**不宣称消除该不对称**；
公平性只由 F 的五条（预算、步数、实现、两表、seeds）保证，
并把这一点写进边界。这与档案 §7.4「至少两档规模 + 强基线对称调参才重开」
的关系：本台先给一档**可证伪的机制诊断**，若 R1∧R2∧R3 成立再重开 isoFLOP 两档。

## 6. 边界

- tiny 规模（62 字符词表 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- 与两轴攻坚、公平仲裁、冷存攻坚、原生突破台、§1.1 冻结+ridge 机制对照、
  档案 13 档矩阵各自成立，**不得冲抵**。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
- 判据产出后不修改；`gates` 逐条 true/false 如实登记。
