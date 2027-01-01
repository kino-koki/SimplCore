# 扩散-SGC 第二轮预注册（接线修复后重检；产物前写死，产出后不改）

> 本地迭代分支 `exp/diffusion-sgc`，**只在本地开发，不推送云端**，
> git 署名恒为 `kino-koki`。
> 起因：`docs/SGC_DIFFUSION_REPORT.md` §8 自查发现第一轮主判据真训臂
> **未接** D3 `carry` 与 D4 哈希定容表五项机制、评估掩码位置泄漏
> token id 0 身份、训练/评估口径错位 ⇒ 第一轮 `DENIED` 不构成对
> 「过程级内容寻址」动机的有效检验。
> 本轮**不改写、不删除、不挑档**第一轮任何读数与判定；两轮并列保留。

## 0. 边界（先说清不能做什么）

- 本环境**无 torch / 无 GPU**；torch 侧构造与运行时对偶、
  `validate_imports.py` / 全量 pytest / `verify_pipeline.py` 仍 `NOT_EXECUTED`。
- 台 C 端到端真训**严格逐位等成本**仲裁（轴 Z `wall_ratio≈1.0020`）、
  规模化、`MMLU / FLORES / XTREME` 全部 `NOT_EXECUTED`。
- 本轮只答一个问题：**接线修复后，v2 语义联想缺口是否收窄**。
  即便 PASS 也只是 tiny 端到端梯度真训的机制级结论，不是质量宣称。
- 不撤销 README §9；不修改 `EXPECTED_GATES`；主名 `sgc` 不变。

## 1. 前置门：接线验收（**先于判定**）

产物前写死，用 `scripts/diffusion_v2_wiring_check.py` 做纯 AST / 静态复算：

| 门 | 判据 |
|---|---|
| G1 | `denoise_eval` 函数体里 `carry` 出现 ≥2 次，且调用 `free_response` 与 `iir_increment`（或 `iir_state`）⇒ D3 不是死构造 |
| G2 | 扩散臂源码含 D4 五项：`check_gain`、`collision_theta`、`POLE_BANK`、`short_depthwise`、可学习定容表 `HT` |
| G3 | 无掩码身份泄漏：不含 `np.where(w >= 0, w, 0)` 类把 `[M]` 映射成 token 0 的写法；掩码位哈希槽被专用 `MASK_SLOT` 覆盖 |
| G4 | `P["HT"]` 由 `make_params_v2` 登记为可学习参数；运行时抽验至少一个训练 step 后 `HT.grad` 非零 |
| G5 | 训练与评估共用同一 `forward_diffusion_v2` 与同一 `[M]` 哨兵语义（`E.mean`，不是 `E[0]`） |
| G6 | 纯度守卫：ρ/θ/POLE_BANK 为构造期常数（不含 λ 与 x），λ 只出现在逐通道乘性增益 |

**任一 Gi=False ⇒ `INVALID`（实验无效）**，既不判 PASS 也不判架构判负，
不得用读数翻案、不得按结果改门。这是第一轮自查直接补上的前置条件。

## 2. 口径（写死）

**语料与评估**：沿用 `scripts/semantic_assoc_v2.py` 的
`V=62, K=18, GROUP=12, DELAY=6, ASSOC=rng(20261229).permutation(18)`，
`S1.N_EVAL=36` 评估窗、每轮 3 seeds × 36 窗 = 108 配对窗，
`S1.paired` 配对 bootstrap CI95；只在 `TRIG+1` 位置取 logits 预测关联 target。
均匀基线 `log2(62)=5.954`。

**臂**：`sgc_diff_v2`（修复后的扩散臂）、`sgc`、`mamba`。
`sgc` / `mamba` 与第一轮**同一实现、同一配置、同一 seeds、同一评估窗**，
其 564/405 步读数只读取 `runs/diffusion/DIFFUSION_ASSOC_TRAIN_CACHE.json`
中已有条目，不重算、不回填、不挑档。

**扩散臂训练**（λ~U(0,1) 吸收态掩码前向，CE 只在 `[M]` 位置）：
- 掩码位嵌入 = `P["E"].mean(axis=0)` 哨兵，`slots = MASK_SLOT`
  （专用桶，初始零向量，**冻结不接收 cue 身份**）；
- 非掩码位 = 冻结 LSH 确定性整数桶号 → 可学习定容表 `P["HT"]` 单槽 gather
  （以 one-hot 常量 `@ HT` 表达，避免 `__getitem__` 重复索引梯度低估）；
- `check_gain` 严格逐槽校验门与 `collision_theta` 高频碰撞槽选择性淘汰
  以**冻结统计量**作乘性 gate 进入前向，梯度流向 `HT`，无跨槽归一化、
  无 QKV、无成对打分；
- `POLE_BANK=(0, 0.5, 0.9, 0.99)` 常数极点基组读出 +
  `short_depthwise` SGC 原生短程深度因果卷积读出，均为常数矩阵乘。

**扩散臂评估**：只挖空 `TRIG+1` target 位置，`T=8` 步定长整段迭代精修，
`carry=0.9`（谱态跨步复用新假设，未验证）；每步按 D3 用上一步衰减态
`free_response` 注入读出，并以稀疏 `iir_increment` 更新谱态。

**两个并列预算口径**（都全档登记，不挑好看的档）：
- **口径一（主判据）**：等步数 `sgc_diff_v2=564`、`sgc=564`、`mamba=405`，
  两轮独立 seeds `(3,4,5)` / `(6,7,8)`。
- **口径二（算力放大，不参与主判据）**：`sgc_diff_v2=2256`（4×）、
  `sgc=2256`，仅第一轮 seeds，用于检验「预算不足」嫌疑；
  `mamba` 在此口径 `NOT_EXECUTED`（预算），如实登记。
- 等步数 ≠ 等成本：单步算子 FLOPs 不同，严格等成本仲裁仍 `NOT_EXECUTED`。

## 3. 判定门槛（预注册，先写死再跑）

记 `gap_sgc = mean(bpc_sgc − bpc_mamba)`，
`gap_diff = mean(bpc_sgc_diff_v2 − bpc_mamba)`，
`narrow = (gap_sgc − gap_diff) / |gap_sgc|`；

| 结论 | 条件 |
|---|---|
| `INVALID` | G1~G6 任一 False（实验无效，不判架构） |
| `PASS`（架构动机级） | 两轮 `narrow ≥ 0.50` **且** 两轮 `sgc_diff_v2 − mamba` 配对 CI95 上界 `< 0` |
| `PARTIAL` | 两轮 `narrow > 0` 但未同时满足上述 |
| `DENIED` | 任一轮 `narrow ≤ 0`，或任一轮 `sgc_diff_v2 − mamba` CI95 下界 `> 0` |

- 另**必报**（不挑档）：`sgc_diff_v2 − sgc` 配对差 / CI95 / 赢窗数、
  两轮全部逐 seed bpc、口径二全部读数、接线门逐条结果。
- `PARTIAL` / `DENIED` 只成立于**本轮接线后的实现 + 等步数口径**，
  不外推为架构范式的最终定论；等成本台 C 仍待真机。
- **不得**用口径二、第一轮读数、台 A、`−0.5260 bpc`、108/108 全赢
  或任何历史读数冲抵主判据算术。

## 4. 记录纪律

- 第一轮 `DENIED`、两轮读数、纯度 9/9、对偶 DUAL_PASS、
  `docs/SGC_DIFFUSION_SEARCH.md` 失败全档，一概不改写、不删除。
- 本轮失败配置（含口径二若塌缩）同样全档登记，不按结果挑档、不改判据。
- 产物：`runs/diffusion/SGC_DIFFUSION_V2_WIRING.json`、
  `runs/diffusion/SGC_DIFFUSION_V2_ASSOC.json`、
  `runs/diffusion/SGC_DIFFUSION_V2_BUDGET.json`、
  `docs/SGC_DIFFUSION_V2_REPORT.md`。
- 复现：`python3 scripts/diffusion_v2_wiring_check.py`、
  `python3 scripts/diffusion_assoc_train_v2.py`。
