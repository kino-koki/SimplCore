# 修正轮：线性检查门（真正达标，不改判据）产物前预注册

> 承接用户「改正（真正正）后立即推上去」。
>
> 上一轮 `gram-linearized` 把冻结表从 O(V²) 降到 O(V·TD)
> （31,510 → 15,808 B），质量与状态不变，但 10M 同口径台
> **2.028 vs mamba3 1.860 us/tok = 1.0903×**，S6
> `time_not_worse_than_mamba3 = false`、`verdict = FAIL`。
> 根因经剖析定位为**实现层的三处冗余**，不是判据过严、
> 不是机器负载、不是 Gram 分解本身有理论代价。
>
> 本轮**真正改正实现**：判据沿用 S1~S8 的全部口径、不放宽、
> 不改任何阈值、不挑机器负载、不回填或改写判负档；
> 用三条新恒等式消去冗余后**在同一 10M 同口径台重跑**，
> 目标让 `time_not_worse_than_mamba3 = true` 且冻结表仍 O(V·TD)。
>
> 在跑实测**之前**写定判据 T1~T8，不放宽、不按结果改口径。
> 不改写、不撤销、不冲抵任何既有结论（U/W/B/S/Z/F/T/I/G/K/M/N/P/Q/R/S
> 各轮、T6/T9 下界、V7 信息论下界、V8 10M 同口径结论、
> V9~V12 恒等杠杆、V13 结构性不可达定理、V14 递推族紧下界、
> 换族定理 6/7、常数项折叠定理 8/9、Gram 分解引理 11/定理 10/11、
> §9 边界、224 项门禁口径、`NAMING_POLICY.md` §6）。

## 1. 三处冗余与三条新恒等式

1. **引理 12（σ 判定化简）**：$\sigma$ 严格单调、$\sigma(0)=1/2$ ⇒
   $\sigma(g(\mathrm{sim}-\mathrm{bias}))>0.5 \iff \mathrm{sim}>\mathrm{bias}$。
   写路径的 `same` 判定**不需要 exp**；上一轮两处各算一次 σ
   （共 2×(B,P) 次 exp/step），可省掉其中一半。
2. **引理 13（Gram 因子常量折叠）**：令
   $G:=\text{Text}\cdot\sqrt{g/\sqrt{TD}}$，则
   $\langle G[a],G[b]\rangle=g\cdot\mathrm{sim}$，故
   $u=g(\mathrm{sim}-\mathrm{bias})=\langle G[a],G[b]\rangle-g\cdot\mathrm{bias}$，
   写判定化为 $\langle G[a],G[b]\rangle>g\cdot\mathrm{bias}$。
   只需**一张** (V+1,TD) 因子表（与 Text 同字节），
   消去每步 (B,P) 的标量缩放乘。
3. **引理 14（常量包缓存）**：step 内全部冻结量（X / ZV / J / G /
   LUT / K / 各标量）只依赖 codec，可由**一次**按 codec 键控的
   常量包取得；上一轮每步重建 `np.asarray(Text)`、重复调用
   `_tables` / `_jtable` / `_const` / `_zproj` / `_gram` /
   `sentinel_lut` 共 6 次，属纯实现冗余，消去后数值逐式不变。

**补充（同一修正轮内，不放宽判据）**：首次干净 10M 台仍为
1.0432× mamba3，故在同一预注册轮内继续消去三处 **P=1 专用**
纯恒等冗余（引理 15 P=1 单次化与写路径原地化、引理 16 读出
权重构造期折叠、引理 17 零字节视图表），全部精确逐位、
不改状态键/字节/冻结表/判据/batch/tokens/能力口径、
不引入编译或 BLAS 快路径等 mamba3 一侧没有的加速技术。
这属于**实现恒等式的追加**，不是新增一轮、不是改判据、不是挑负载。

**定理 12**（修正律）：上述恒等式同时应用不改变算子、状态键、
McMillan 度、下界链、能力口径与冻结表的 O(V·TD) 阶；只消去每步
exp、标量缩放、Python 层重建与 numpy 调用次数 ⇒ 时间真实回落，
完整 U5a 保持。

## 2. 判据（产物前固定，与 S1~S8 同口径）

| 编号 | 判据 |
|---|---|
| T1 | 引理 12/13/14 与定理 12 逐条给出陈述与证明，不跳步、不以数值实验代替证明；明确每条改变哪些浮点累加顺序 |
| T2 | 12 档对偶（3 seeds × L=64/512/2048/4096，批量口径）：相对 `folded-readout` 基线 readout max\|Δ\| ≤ 2e−5、共有状态 max\|Δ\| ≤ 2e−5、失配 0；声明新族内 ε-等价而非逐位相同 |
| T3 | 常驻状态 ≤1152 B、O(1) 形状与长度无关、账目 declared=real、diff=0；状态键集合不变、McMillan 度仍 5 阶/维 |
| T4 | 建模台 bpc（3 seeds、同 ridge 预算）不劣于 `folded-readout` 的 6.41187 与旧族基线 6.41447 |
| T5 | 召回台 4 格 EM 逐位相同或不劣；给出解析理由 |
| T6 | **同一 10M 同口径台重跑**（10,000,000 token / 64 路 / 同 corpus / codec / ridge readout / 同批 token）：`time_not_worse_than_mamba3 = true`、`state_within_u5a = true`、流式 bpc 不劣于 `omni-unified-zp` 与 `folded-readout`、`state_constant` / `all_finite` 为真；并给出相对 `gram-linearized` 判负档的同轮时间比 |
| T7 | 冻结表逐项登记，总字节仍为 O(V·TD) 且与判负档一致（15,808 B）；按总足迹口径如实报告，不与 930 B 常驻状态或时间/质量收益冲抵；V=32768 外推仅作解析账目并标注非实测 |
| T8 | 独立可选研究实现，不改写任何既有算子、证据、判据与缺省行为；命名遵守 `NAMING_POLICY.md` §6（语义名、无后缀与轮次标识）；不删文件 |

## 3. 台架

- 10M 同口径台复用 `gram_linearized_10m.py` 的 batch/step/readout
  逻辑，臂集合新增 `linear-gate`，保留 `mamba3` / `sgc-omni` /
  `omni-unified-zp` / `reduced-spectrum` / `folded-readout` /
  `gram-linearized` 作**同轮对照**（判负档原样保留、不删不改写）；
- 12 档对偶、建模台 `O.run_cell`、召回台 `L.evaluate`、
  状态账目 `SA.account`：沿用既有口径，不放宽；
- 单路/批量逐式一致性核验。

## 4. 不冲抵条款（关键）

- 本轮是**同一新族内的实现修正**，不是第三次换族、不是再降 N、
  不改能力口径、不改任何判据阈值。
- **`docs/GRAM_LINEARIZATION_10M.json` 的 S6=FAIL 与
  `verdict=FAIL` 原样保留**，不回填、不改写、不删除；
  本轮结论作为并列登记，不冲抵该判负档。
- 时间达标必须来自**真实实现优化**（引理 12/13/14），
  不得靠挑机器负载、挑批次、改 batch/tokens、调阈值或改判据。
  T6 要求同轮含全部对照臂，判负档与新档在同一负载下可比。
- Gram 重建与 σ-free 判定改变浮点累加顺序/表达式 ⇒ 只声称
  **新族内 ε-等价**（相对 `folded-readout`）；相对 V12 旧族的
  readout ε-等价仍不成立（换族差 1.45839）。
- 完整 U5a 的成立**仅在换族后的新族内**；V8
  `U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13
  `U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 在 19 阶旧族内
  **不撤销**，并列登记、不冲抵。
- 冻结表属构造期参数，不计常驻状态；按总内存足迹口径是真实代价，
  不与状态节省冲抵。
- 建模台 bpc / 10M 流式台 bpc / us/tok / step 中位耗时口径不冲抵；
  10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`；
  静态自证不得代替。
- 既有证据文件、`docs/CLAIMS.md` 原句、`README.md` §9 不改写；
  本轮结论与之并列登记。
