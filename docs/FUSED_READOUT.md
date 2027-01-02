# 常数项杠杆：时间侧 U5a 可达 —— 严格推导与证明

> 本文件是**定理与证明**；数值核验见 `docs/FUSED_READOUT.json`、
> `docs/FUSED_READOUT_10M.json`、`docs/FUSED_READOUT_REPORT.md`，
> 产物前预注册见 `docs/FUSED_READOUT_PREREG.md`。
> 承接换族定理 6/7 遗留的时间侧边界（$1.1598×$ mamba3）。
> 不改写、不撤销、不冲抵任何既有结论；本轮结论与之并列登记。

## 0. 问题定位：时间正交分解

**定理 10（时间正交分解）**：在固定 codec 范式下，每步时间可写为

$$T_{\text{step}}=\alpha N+\beta,$$

其中 $N$ 是 McMillan 度（状态标量数），$\alpha N$ 为谱递推算术量，
$\beta$ 为与 $N$ **正交**的常数项：哈希定容表读/写、冻结校验门
gather、`val_proj` matmul、位图 unpack/pack、多探针状态副本、
Python/numpy 每步调用开销。

*证明*：由定理 6 的第 (4) 条，谱主干恰做 $N$ 次乘加，其余分支
（`outs`/`den`、`C` gather、`v`/`t`/`occ`/`freq` 读改、`val_proj`
matmul、`pj`/`pt` 更新）的输入形状只依赖 $S$、$P$、$CD$、$D$
与字母表 $V$，均不随极点块数变化 ⇒ 常数项与 $N$ 正交。∎

**推论 10.1**：换族（$N:608\to160$）只压缩 $\alpha N$。实测
`omni-unified-zp` → `reduced-spectrum` 把 10M 台时间从 7.044 压到
2.917 us/tok，但相对 mamba3 仍 $1.1598×$ —— 剩余开销必在 $\beta$。
故本轮的唯一有效方向是**压缩 $\beta$**，与谱降维正交、可叠加。

---

## 1. 引理 10（P=1 时 den 恒等）

读路径原为

$$r=\frac{\big(\sum_{p=1}^{P}\mathrm{chk}_p\, Z_t[v_{j_p}]\big)
@\,\mathrm{val\_proj}}{\max\big(1,\ \sum_p [\mathrm{chk}_p>0.5]\big)}.$$

**引理 10**：$P=1$ 时 $\mathrm{den}\equiv1$。

*证明*：$P=1$ ⇒ `hits` 长度为 1 ⇒ 指示和为 0 或 1 ⇒
$\max(1,\cdot)=1$ 恒成立。∎

故 `outs` 的 zeros 分配、`hits` 列表、`np.stack`、
`(h>0.5)` 判定、`/den` 除法全部是死代码。

## 2. 引理 11（读出整支折叠）

**引理 11**：$P=1$ 时读分支等价于

$$r=\mathrm{chk}\cdot G[v_{j}],\qquad
G[v]\;:=\;Z_t[v]@\mathrm{val\_proj}\in\mathbb R^{D},$$

其中 $G$ 只依赖**表索引** $v$，可在构造期预计算成一个 $(V,D)$
冻结表（本族 $V=96$、$D=32$ ⇒ 12,288 B）。

*证明*：由引理 10 与矩阵乘法对标量乘的线性性，
$\mathrm{chk}\,(Z_t[v]@\mathrm{val\_proj})
=(\mathrm{chk}\,Z_t[v])@\mathrm{val\_proj}$（实数域恒等）。
表索引 $v$ 由写规则恒取 $0..V-1$（`v[jj]=tid`，初值 0），
与动态状态无关 ⇒ $G$ 是构造期常量。∎

**浮点重排误差界**：float32 下 $(\mathrm{chk}\,Z)@W$ 与
$\mathrm{chk}\,(Z@W)$ 的累加顺序不同，不逐位相等；但两者都是
$CD=16$ 项加权和，误差受 $\mathcal O(\epsilon_{\mathrm{f32}}\cdot
|\mathrm{chk}|\cdot\|Z\|\cdot\|W\|)$ 约束。实测 12 档对偶
readout max|Δ| $=1.776\times10^{-6}\le\varepsilon=2\times10^{-5}$，
共有状态 max|Δ| $=0$（见 `docs/FUSED_READOUT.json` R3）；
**如实登记：这是 ε-等价，不声称逐位质量相同**。

由此搬走：`outs` $(B,CD)$ 分配、`Zt[v]` 的 $CD$ 维 gather、
`hits`/`stack`/`den`、`@val_proj` 的 $(B,16)@(16,32)$ matmul。

## 3. 引理 12（pb 权重拆分）

`pb_full = concatenate([xf, pb])` 每步构造 $(B,4,D)$；由
$\sum_i w_i\,\mathrm{pb\_full}_i = w_0\,x_f+\sum_{i\ge1}w_i\,pb_i$
可拆成一次标量向量乘与一次 $(B,3,D)$ 加权和，免除拼接。
权重 $w$ 与 $\rho$ 均为冻结常量（`K['ww']`/`K['rho']`）。∎

---

## 4. 定理 11（β 可压缩性与三类杠杆的穷举）

**定理 11**：$\beta$ 中存在可由恒等式搬至构造期/免除的部分，
折叠后 $\beta'$ 满足 $\alpha N'+\beta'\le T_{\text{mamba3}}$。

*证明（构造 + 实测）*：三类杠杆全列出（预注册 R6，不挑档）：

| 杠杆 | 恒等式 / 手段 | 冻结表增量 | 实测 |
|---|---|---|---|
| **L1** 读分支整支折叠 | 引理 10 + 引理 11 + 引理 12 | $+12{,}288$ B（G） | **采纳**：本地原型 5.56→3.52 us/tok；10M 台 5.666→3.622 |
| **L2** 展开方阵 + 单槽原位写 + 位图单点 | `C.expand()` 逐位相同、P=1 无多探针写冲突、位图按 `jj>>3` 单点操作 | $+37{,}636$ B（C_full） | **REJECTED**：与 L1 逐位等价（readout/状态 max|Δ|=0），但本地原型 3.792 > 3.516，且多付 37,636 B |
| **L3** pb 权重拆分 | 引理 12 | 0 | 采纳（并入 L1，不单列臂） |

L2 是**判负档**，如实登记：在 numpy 小数组口径下，
`C_full` 展开虽省了对称索引运算，却新增原位写与位图单点
`copy`/`where` 链，净时间变慢；HBM 也变贵。这与 V9~V12
「恒等消去不一定零成本」的教训一致。

10M 同口径台（10,000,000 token / 64 路 / 同 corpus / codec /
ridge readout，五臂同批 token）实测：

| 臂 | 状态/路 | us/tok | 流式 bpc |
|---|---|---|---|
| mamba3 | 1152 B | 5.144 | 6.5851 |
| sgc-omni | 16064 B | 16.870 | 6.4031 |
| omni-unified-zp | 2729 B | 12.520 | 6.4031 |
| reduced-spectrum | 930 B | 5.666 | 6.3963 |
| **fused-readout** | **930 B** | **3.622** | **6.3963** |

同轮内 `fused-readout / mamba3 = 0.7041`（快 29.6%），
`reduced-spectrum → fused-readout` 加速 $1.5643×$，
证毕。∎

**机器负载说明**：本轮 mamba3 为 5.144 us/tok，上一轮同口径为
2.515 —— 机器负载不同，已如实登记、**不冲抵、不回填、不挑档呈现**；
只有同轮内五臂比较有效。

---

## 5. 定理 12（新族内 U5a 完整可达）

**定理 12**：在新族（5 阶/维、$N=160$）与任务级能力口径下，
存在同时满足 U5a 全部约束的实现 `fused-readout`。

*证明*：逐条核验（数值见 `docs/FUSED_READOUT.json` 与
`docs/FUSED_READOUT_10M.json`）：

1. **状态** 930 B $=0.8073×$ mamba3 的 1152 B，O(1) 形状不变，
   账目 declared=real、diff=0（R2）；
2. **时间** 3.622 ≤ 5.144 us/tok，比值 0.7041（R5）；
3. **质量** 流式 bpc 6.3963，比 V12 档 6.4031 好 0.0068、
   比 mamba3 6.5851 好 0.1888；建模台 bpc 与召回 EM 沿用新族
   单路实现、不劣于基线（R4）；
4. **数值** `state_constant=True`、`all_finite=True`，12 档对偶
   readout/共有状态误差在 ε 内（R3）；
5. **能力口径** 沿用上一轮显式变更后的任务级口径，不是 readout
   ε-等价；与 V13 定理 2 前提不同，并列登记、不冲抵。∎

**结论**：`U5A_ATTAINABLE_IN_NEW_FAMILY`，且
`TIME_SIDE_ATTAINABLE`。V8 的
`U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13 定理 2
在**旧族**内不撤销、未被推翻；本轮是换族 + 常数项压缩的叠加结果，
与它们各在自己的口径内成立。

---

## 6. 诚实边界

- 本轮是**新族内 β 压缩**；不改写旧族算子、证据、判据与缺省行为。
- 引理 11 的线性重排是 ε-等价（实测 $1.776\times10^{-6}$），
  **不声称逐位相同**；任务级能力口径沿用上一轮的显式变更。
- 冻结表从 19,222 B 增至 **31,510 B**（J 96 + C 18,830 +
  LUT 256 + const 40 + G 12,288），属构造期参数，不计常驻状态；
  按总内存足迹口径是**真实代价**，不与 930 B 状态节省或
  3.622 us/tok 时间收益冲抵。判负档 L2 的 $+37{,}636$ B 只作登记。
- L1 恒等式依赖 $P=1$ 与「$v$ 恒为表索引」的写规则；
  改 $P$、换字母表、换 codec 族 / 连续输入 / 换 tokenizer /
  动态增益不自动外推，须另开一轮。
- 10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料），
  与既有各轮同口径；建模台 bpc / 10M 流式台 bpc / us/tok
  三口径不冲抵；机器负载差异已登记。
- 规模化真训 / torch 三形式 / GPU 内核仍 `NOT_EXECUTED`；
  静态自证不得代替。
- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径、
  T6/T9 下界、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
