# 长程信号可判定语料：预注册判据与口径（产物前固定）

> 本文件在**任何探路/正式档产物产出之前**写定。产出后不得修改判据、
> 不得挑档、不得把不成立的判据改写成"趋势向好"。
> 机器产物：`docs/KEYED_LM_DUAL.json`、`docs/KEYED_LM_PROBE.json`、
> `docs/KEYED_LM_FORMAL.json`、`docs/KEYED_LM.json`、
> `docs/KEYED_LM_REPORT.md`。

## 0. 为什么换到这个区制

前几轮的「前缀替换检验」在 UD 树库 char 语料上 `excess≈0`、
`model_context_delta≈0.005`，始终判 `DENIED`。但存在一个**未排除的借口**：
自然 char 语料的局部 bigram 统计主导，窗口前半段对后半段可能本就没有
可学的长程依赖 ⇒ excess≈0 是**正确行为**，不是架构缺陷。

要真正回答「LM 建模看似 loss 降了但根本学不会」，必须给一个
**ground truth 已知、长程依赖确实存在**的语料：若判据在此语料上仍测不到
sgc 的前缀敏感性，而对手臂测得到，就确证是 **O(1) 状态信息通路的架构级
瓶颈**，而不是语料、优化或口径的借口。这比继续调旋钮硬得多。

**本轮不改架构、不加参数、不加算子、不调 lr**：只换语料区制，
保持三臂同参数 / 同预算 / 同优化器 / 同 seeds 的公平契约。

## 1. 语料构造（确定性、可复算、严格因果）

`KeyedCorpus`，`V=62`（与既有 cfg 逐位一致），接口与 `production_train_bench.Corpus`
兼容（`V` / `sha` / `train` / `val` / `batch` / `eval_windows`）：

- key 符号集 `0..K-1`（K=8）；`trigger = K`（保留符号）；
  `value(key) = K+1+key`；filler 从 `K+2..V-1` 均匀取。
- 每个**段**恰好长 `L+1`，段内 key 固定且只在前缀区出现：
  - 前缀 `t < L//2`：前 4 位重复 key，其余 filler；
  - 目标 `t >= L//2`：每 4 位一个 `trigger`，紧随其后的位置放 `value(key)`，
    其余 filler。
- `batch(rng,L,B)` 生成 B 个独立段；`eval_windows(n,L,seed)` 按 seed
  确定性生成 n 个独立段；返回 `(tok,tgt)` 为自回归后移一位。
- `train` 是固定种子拼接的大批段，仅供 `bigram_table` 统计局部基线；
  `sha` 由构造参数与固定种子导出，可复算。

**为什么 bigram 解释不了**：跨 key 均匀时 `P(value|trigger)` 在每个 value 上
均分（8 个值各 1/8），局部统计无法预测 value；只有把前缀里的 key 存进
状态/上下文并在 trigger 后取出的模型，才能降低目标区 NLL。
`context_sensitivity` 把 `tok[:, :half]` 换成另一窗口的前缀（⇒ 换 key），
目标区 token 序列完全不变 ⇒ `bigram_context_delta≈0`，而真正用到前缀的
模型 NLL 会上升 ⇒ `excess` 显著 > 0。这是 inductive-head 式可判定检验。

**语料不是自然语言**：本台只判定「能否学到已知长程依赖」这一机制问题，
**不构成自然语言建模质量证据**，不进 ICML 主表。

## 2. 探路（1 seed / 200 步）

预注册 2 档 sgc 内部配置，全列出、不按结果挑档：
`native`（默认 ρ=0.9002 全同，无任何阶梯/冷存）、
`ladder`（上一轮机械 winner `geometric_pole`：ρ τ 几何阶梯 + 慢极点扩谱，
仍是零新增参数 / LTI / O(1)）。
每档报 `bpc128`、`excess(L=256)` 与 CI95、`model_context_delta`、wall。
另跑 mamba / transformer 各 1 seed 作**语料可判定性先验**（不计入正式判据）。

## 3. 正式档（3 seeds / 两表 / 三长度 / 四臂对称）

- 四臂串联：`sgc_native` → `sgc_ladder` → `mamba` → `transformer`。
- 步数由**产物前 20 步 wall 探测**固定：`equal_compute` 以 `sgc_ladder`
  200 步为基准，其余臂按 `200 * probe[ladder]/probe[arm]` 补齐；
  `equal_steps` 四臂均 200 步。
- 3 个独立 seeds、每格 12 窗 × 3 = 36 配对窗、L∈{128,256,512}、
  配对 bootstrap CI（`n=4000`, `seed=20261217`）。
- 对手臂对称给最快实现（`mamba_parallel_scan=True`）；两表全列出，
  **不同表/不同台/不同长度不得互相冲抵**。

## 4. 判据（产物前固定，硬比较）

| 判据 | 定义 | 含义 |
|---|---|---|
| **G0** | 三 seeds 中 `sgc_native`/`sgc_ladder`/`mamba`/`transformer` 至少一臂 `excess` CI95 下界 > 0 | 语料确实可判定、判据测得到信号 |
| **G1** | `sgc_ladder` 三 seed `excess` CI95 下界全 > 0 | sgc 真的学会长程内容 |
| **G2** | `equal_compute` 三长度 `ladder_vs_mamba` CI95 上界全 < 0 | 同算力真正反超 mamba |
| **G3** | L512 `ladder_vs_transformer` 上界 < 0 且 L512 `excess` > 0 | 长度轴兑现 |
| **G4** | 参数账逐位一致 / 步数探测固定 / 对手臂对称 / 两表全列出 / 独立 seeds | 公平 |

**"真正的好"通关 = G0 ∧ G1 ∧ G2 ∧ G3 ∧ G4**（R5 类结构自证由 dual 承担）。
任一不成立即如实登记 `DENIED`，**不得**用 `equal_steps` 表、单档/单 seed
的有利读数或既有自然语料台冲抵 `equal_compute` 主表。

**关键诊断分支（产物前写死）**：若 G0=True 且 G1=False ⇒
**确证 O(1) 常驻状态的信息通路是架构级瓶颈**，而非语料/优化借口；
此时必须把该结论写进报告与 CLAIM，不得软化成"tiny 规模限制"。

## 5. 边界

- tiny 规模（62 符号 / d64 / 2 层 / 200 步 / 128 训练窗）；
  350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白、GPU/DCU 实机跑分空白。
- 合成语料只判定机制，不与自然语料 bpc、两轴攻坚、公平仲裁、冷存攻坚、
  原生突破、ρ 阶梯台、§1.1 冻结+ridge 机制对照互相冲抵。
- `sgc_ladder` 是 sgc 专属的初始化先验（解析预置、非搜索），
  mamba/transformer 无对应极点参数 ⇒ **不宣称消除该不对称**；
  公平性只由 G4 五条保证。
- **README §9 不撤销**；**门禁 100% ≠ 整体生产可用度 100%**。
