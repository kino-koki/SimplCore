# 全轴公平总仲裁：原生并行实现下的同参 / 同算力 / 可复现总表（产物前固定）

> 本文件在任何探路/正式档产物产出之前写定。产出后**不得修改判据、不得挑档、
> 不得把不成立写成"趋势向好"**。机器产物：`docs/TOTAL_FAIR_PREREG.md`（本文件）、
> `docs/TOTAL_FAIR_DUAL.json`、`docs/TOTAL_FAIR_BUDGET.json`、
> `docs/TOTAL_FAIR_FORMAL.json`、`docs/TOTAL_FAIR.json`、
> `docs/TOTAL_FAIR_REPORT.md`。

## 0. 区制：为什么这是"基于 sgc 自身框架且仍然便宜"的一台

`docs/DIFF_KEYED.json` 的四台合并诊断已把 tiny 原生杠杆系统性走完：
**改表写入 / 改读出匹配 / 让槽内容带梯度，没有一个能补齐 2/3→3/3 的
长程信号 excess，原样注入 cold_both 仍是本批最佳**；并给出下一台合规边界
「让路由真可微会越 §1.1 纯度线，三约束下表达力缺口可能不存在解」。

本台**不破纯度、不加参数、不加算子、不引入跨槽归一化权重**。
攻的是被历次公平仲裁遗漏的一根**原生工程轴**：
`FAIR_ARBITRATION`（`docs/FAIR_ARBITRATION.json`）与 `b5e7c09` 的
`base_cfg` 都把 `sgc_fft_train` / `mamba_parallel_scan` 留在缺省 `False`
⇒ 所谓 SGC 臂实际跑的是**逐步 IIR 循环**，Mamba 臂跑的是串行 scan，
**两者都没用各自的原生并行实现**。README §1 的核心主张「训练走 FFT」
从未在公平仲裁里被兑现。

本台把三臂**对称地**切到各自原生实现（不偏袒任何一方）：

| 臂 | 原生实现开关 | 数值契约 |
|---|---|---|
| sgc | `sgc_fft_train=True, sgc_kernel_path="toeplitz"` | 与逐步 IIR 前向/梯度逐位对偶 |
| mamba | `mamba_parallel_scan=True` | 与串行 scan 前向/梯度逐位对偶 |
| transformer | 原生批量 attention（无开关） | 不变 |

这就是「**仍然便宜且基于 sgc 自身框架**」：SGC 的 FFT/解析核并行训练是
它自己的框架，不是新算子；实测每步 0.2061s → 0.1301s（1.58×），
且与 Mamba 的每步比从 2.85× 降到 2.45× ⇒ 同算力预算下 SGC 拿到更多
有效步数。这不是换预算口径偏袒 SGC，是**真实工程加速**。

## 1. 不可破的契约

- **同参**：三臂 `make_params(62, 64, 2, seed)` 同形状同初值派生，
  参数账逐位一致；B2 的 sgc 专属 32 个可训标量**如实登记、不宣称消除**。
- **同算力**：产物前 `--budget` 探测三臂各 200 步 1 seed 实测 `wall_s`，
  以 sgc 的 200 步 wall 为预算，按 `round(200 * w_sgc / w_arm)` 固定各臂
  步数；**探测在正式档产物之前完成并写盘**，之后不改。
- **同搜索预算**：三臂各 2 档 lr（1e-3 / 3e-3），各自按同一机械规则
  选 bpc128 最小者（不参照对手读数）；筛选用 seeds (0,1,2)，
  最终独立 seeds (3,4,5) 全臂真训复算。
- **全臂真训**：不复用任何旧对手臂读数，36 次训练全部现跑。
- **两表全列**：同步数 200/200/200 与同算力表各全列出，
  同步数表不得冲抵同算力表。
- **零新增参数、零新增算子、零新增架构改动**：本台只启用仓库已有的
  原生开关，不改 `mix_sgc` / `mix_mamba` / `mix_transformer` 任一实现。
- **真实可复现**：固定语料 sha、配置指纹、seed 列表、步数预算、
  CI/`--check`/清单/bundle/二次重跑逐位一致，全部机器可复算。

## 2. 判据（硬比较，产物前固定）

| 判据 | 定义 | 含义 |
|---|---|---|
| **T1** | 同算力表：sgc−mamba 逐窗配对 CI95 **上界 < 0** 且胜窗 > 50% | 全打败 mamba |
| **T2** | 同算力表：sgc−transformer 逐窗配对 CI95 **上界 < 0** 且胜窗 > 50% | 全打败 transformer |
| **T3** | L512 长度外推：sgc 对两臂逐窗配对 CI95 上界 < 0 | 长上下文轴全赢 |
| **T4** | 参数账一致 / 状态字节与 L 无关 / 每步 wall 增长曲线 / 并行-逐步对偶 / AST 纯度 | 便宜硬证据 |
| **T5** | 两表全列 / 独立 seeds / winner 机械 / 指纹固定 / `--check` / 清单 / bundle | 真实可复现 |
| **T6** | 原生并行实现相对缺省实现 sgc 每步 wall 严格下降 | 加速真实成立 |

通关 = **T1 ∧ T2 ∧ T3**。任一不成立即如实登记 `DENIED`，全部失败项列出；
**不得**用同步数表、单 lr、单 seed、长度轴、加速轴、既有任何台的有利读数
冲抵主判据。T4/T5/T6 是契约与证据，不替代 T1~T3。

## 3. 边界

- 已接受的先验：B1 可加分离 ⇒ 内容寻址不可达；B1.1 需成对匹配项；
  B4 保对偶 ⟺ 核静态；TC^0 边界；固定状态容量上界。在「常数状态 +
  LTI 核 + 无跨槽归一化权重」三约束下，通用 LM 质量的表达力缺口
  **可能不存在解**；预设可能找不到，不靠换胜利轴包装成"已解决"。
- 与 `FAIR_ARBITRATION` / `COLD_KEYED` / `EVICT_KEYED` / `SOFT_KEYED` /
  `DIFF_KEYED` / `RHO_LADDER` / `NATIVE_BREAKTHROUGH` / `CAPACITY_WIRING` /
  §1.1 召回台 / V1~V4 真训台 / 200M 协议 **各自成立、不得冲抵**。
- tiny 规模（62 符号 / d64 / 2 层 / 128 训练窗 / 200 步）；
  350m/1b/3b 未真训、标准 benchmark 空白、GPU/DCU 实机跑分空白；
  本环境无 torch ⇒ `validate_imports.py` / `verify_pipeline.py` 未实跑，
  torch 侧只做 AST + 源码链静态核验，numpy 台不冒充 GPU 实机实证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
