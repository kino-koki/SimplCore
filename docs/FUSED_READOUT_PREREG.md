# 常数项杠杆：读分支折叠使时间侧 U5a 可达（产物前预注册）

> 承接用户「继续」与上一轮遗留：状态侧 U5a 已在新族内可达
> （930 B，0.807× mamba3），但时间侧 `1.1598× mamba3`、Q5 判 FAIL，
> 且已定位「剩余开销集中在与 N 无关的常数项（哈希定容表读/写、
> 冻结校验门 gather、val_proj matmul）」。
> **显式重开一轮**。在跑实测**之前**写定判据 R1~R7，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T/I/G/K/M/N/P/Q 各轮、
> T6/T9 下界、V7 信息论下界、V8 10M 同口径结论、V9~V12 恒等杠杆、
> V13 结构性不可达定理、V14 递推族紧下界、换族定理 6/7、§9 边界、
> 224 项门禁口径、`NAMING_POLICY.md` §6）。

## 1. 本轮要回答什么

由换族定理 6，每步时间可分解为 $T=\alpha N+\beta$：
$\alpha N$ 是谱递推算术量，$\beta$ 是与 McMillan 度无关的常数项
（哈希定容表读/写、冻结校验门 gather、`val_proj` matmul、位图
unpack/pack、多探针副本）。上一轮把 $N$ 从 608 降到 160，只压了
$\alpha N$，得到 $1.1598×$ mamba3；**本轮压缩 $\beta$**，问时间侧
「不劣于 mamba3」是否可达。

自找的常数项杠杆（全列出、全核验，不挑档）：

- **L1 读分支整支折叠**：P=1 ⇒ `den ≡ 1`；由线性性
  `r = chk * (Zt[v] @ val_proj)`，而 `G[v] = Zt[v] @ val_proj` 只依赖
  表索引 `v` ⇒ 构造期表。搬走 `outs` zeros、`hits` list、`np.stack`、
  `(h>0.5)`、`/den`、`@val_proj`、`Zt[...]` 的 CD 维 gather。
- **L2 展开方阵 + 单槽原位写 + 位图单点操作**：把
  `CompactSymmetricTable` 的对称索引运算搬空、P=1 时四份状态副本、
  全 128 位 unpack/pack 改为单点 bget/bset。
- **L3 pb 分支权重拆分**：避免每步 `concatenate([xf, pb])`。

**能力口径沿用上一轮显式变更后的任务级口径**（不是 readout ε-等价）：
建模 bpc 不劣、召回 EM 逐位相同、O(1)、常驻状态 ≤1152 B、
10M 同口径台时间不劣于 mamba3。

## 2. 判据（产物前固定）

| 编号 | 判据 |
|---|---|
| R1 | 严格推导给出 P=1 ⇒ den≡1 的引理、`G[v]` 构造期表的线性性引理与浮点重排误差界；给出 $T=\alpha N+\beta$ 的正交分解定理，说明谱降维只压 $\alpha N$ |
| R2 | 构造档常驻状态 ≤1152 B、O(1) 形状不变、账目 declared=real、diff=0；冻结表字节逐项如实登记（含新增 G 表与判负档的 C_full） |
| R3 | 12 档对偶（3 seeds × L=64/512/2048/4096）：readout 与共有状态 max\|Δ\| ≤ 2e−5（沿用既有 tol，不放宽）；L2 档须与 L1 档逐位相同 |
| R4 | 建模台 bpc（3 seeds，同 ridge 预算）不劣于新族基线 6.41187；召回台 4 格 EM 逐位相同；质量差如实登记 |
| R5 | 10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout）：新档 `us_per_token` ≤ `mamba3`，流式 bpc 不劣于 V12 档与 reduced-spectrum 档；`state_constant` / `all_finite` 为真 |
| R6 | 三类常数项杠杆**全列出**且各自给出时间与冻结表字节；判负档（L2）如实登记 REJECTED 并说明原因，不挑档、不回填、不冲抵既有结论 |
| R7 | 独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为；命名遵守 `NAMING_POLICY.md` §6（语义名、无后缀与轮次标识）；不删文件 |

## 3. 台架

- 10M 同口径台复用 `scripts/reduced_spectrum_10m.py`（与
  `omni_unified_sgc_bench.py` 同 batch/step/readout 逻辑），臂集合：
  `mamba3` / `sgc-omni` / `omni-unified-zp` / `reduced-spectrum` /
  `fused-readout`；同批 token、同 readout 拟合；
- 12 档对偶、建模台 `O.run_cell`、召回台 `L.evaluate`、状态账目
  `SA.account`：沿用既有口径，不放宽；
- 单路/批量逐式一致性核验。

## 4. 不冲抵条款（关键）

- 本轮是**新族内的常数项压缩**，不撤销 V13 定理 2（旧族 ε-等价不可达）、
  V14 递推紧下界、换族定理 6/7；结论与之**并列登记**。
- 能力口径是任务级（上一轮已显式变更），不是 readout ε-等价；
  浮点线性重排误差界内不声称逐位质量相同。
- 新增冻结表（G 12,288 B；判负档 C_full 37,636 B）属构造期参数，
  不计常驻状态；按总内存足迹口径是**真实代价**，不与状态节省或
  时间收益冲抵。
- 冻结表、状态、时间、建模台 bpc / 10M 流式台 bpc / us/tok
  各口径不冲抵、不挑档呈现。
- 10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料），
  与既有各轮同口径；规模化真训 / torch 三形式 / GPU 内核仍
  `NOT_EXECUTED`，静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
