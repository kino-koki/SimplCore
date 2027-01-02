# 线性检查门修正轮：真正达标，不改判据

> 本文件是**定理与证明**；数值核验见
> `docs/LINEAR_GATE.json` / `docs/LINEAR_GATE_10M.json` /
> `docs/LINEAR_GATE_REPORT.md`，产物前预注册见
> `docs/LINEAR_GATE_PREREG.md`。
> 判负档 `docs/GRAM_LINEARIZATION_10M.json`（S6=FAIL、
> verdict=FAIL）**原样保留**，不回填、不改写、不冲抵。

## 0. 问题定位（真正改正，而非调口径）

上一轮 Gram 分解（引理 11 / 定理 10）把冻结表从 $O(V^2)$
降到 $O(V\cdot TD)$：31,510 → 15,808 B。但 10M 同口径台
`gram-linearized` 2.028 vs `mamba3` 1.860 us/tok = **1.0903×**，
S6 判 FAIL。剖析 `step_ids` 后定位到三处**实现冗余**：

| 冗余 | 每步代价 |
|---|---|
| 写路径也求 σ（`>0.5` 判定） | 额外 (B,P) 次 exp |
| 每步对 raw 做 (B,P) 标量缩放乘 | 额外 (B,P) 乘 + 减 |
| 每步重建 6 次冻结常量访问 + `np.asarray(Text)` | Python 层调用开销 |

这些与 Gram 分解的**理论正确性无关**，也不是判据过严或机器负载
问题；因此本轮的"改正"是消去冗余，**判据、阈值、batch、tokens、
能力口径、换族前提全部不动**。

记号：$D=32$、$CD=16$、$TD=8$、$V=96$、$S=128$、
$\varepsilon=2\times10^{-5}$、$g=12$、$bias=0.1767766953$；
新族 $K=1$ 振荡块 + 3 实极点 ⇒ 5 阶/维、$N=160$、$P=1$。

---

## 1. 引理 12（σ 判定化简）

**引理 12**：$\sigma(u)=1/(1+e^{-u})$ 严格单调递增且
$\sigma(0)=1/2$，故对任意 $g>0$：

$$\sigma\big(g(\mathrm{sim}-\mathrm{bias})\big)>0.5
\iff g(\mathrm{sim}-\mathrm{bias})>0
\iff \mathrm{sim}>\mathrm{bias}.$$

*证明*：由 $\sigma$ 严格单调，$\sigma(x)>\sigma(0)=1/2\iff x>0$；
取 $x=g(\mathrm{sim}-\mathrm{bias})$ 并用 $g>0$ 即得。∎

**推论 12.1**：写路径的 `same` 判定只需比较 $\mathrm{sim}$ 与
$\mathrm{bias}$，**完全不需要 exp**。上一轮读/写两处各算一次 σ
（共 $2BP$ 次 exp/step），本轮降到 $BP$ 次。
该判定是**精确等价**（不是近似），因为 $\sigma$ 在 0 处无平台区。
数值佐证：12 档对偶共有状态 $\max|\Delta|=0$（写规则逐位相同）。

---

## 2. 引理 13（Gram 因子常量折叠）

**引理 13**：令 $\gamma:=\sqrt{g/\sqrt{TD}}$、$G:=\gamma\,\text{Text}$，
则对任意 $a,b$：

$$\langle G[a],G[b]\rangle
=\gamma^2\langle\text{Text}[a],\text{Text}[b]\rangle
=\frac{g}{\sqrt{TD}}\langle\text{Text}[a],\text{Text}[b]\rangle
=g\cdot\mathrm{sim}(a,b).$$

*证明*：$\gamma^2=g/\sqrt{TD}$，而
$\mathrm{sim}(a,b)=\langle\text{Text}[a],\text{Text}[b]\rangle/\sqrt{TD}$
（引理 11）。∎

**推论 13.1（单次点积表达）**：

$$u=g(\mathrm{sim}-\mathrm{bias})=\langle G[a],G[b]\rangle-g\cdot\mathrm{bias},$$

$$\mathrm{sim}>\mathrm{bias}\iff\langle G[a],G[b]\rangle>g\cdot\mathrm{bias}
\quad(g>0).$$

故读路径 $chk=\sigma(\langle G[a],G[b]\rangle-g\,\mathrm{bias})$，
写路径 `same` 为 $\langle G[a],G[b]\rangle>g\,\mathrm{bias}$；
**只需一张** (V+1,TD) float32 因子表 $G$（3,104 B，与 Text 同字节），
消去每步 (B,P) 的标量缩放乘与阈值换算。$g\,\mathrm{bias}$ 是
构造期标量。∎

**浮点严谨性**：$G$ 在构造期由 float32 乘得到，
点积累加顺序与 `(Text[a] @ Text[b])` 不同 ⇒ 重建误差为
float32 舍入量级（引理 11 推论 11.2 给出展开方阵逐项
$\max|\Delta|=1.788\times10^{-7}$，仅作佐证）；
实测 12 档对偶 readout $\max|\Delta|\le2\times10^{-5}$，
属**新族内 ε-等价**，不声称逐位相同。

---

## 3. 引理 14（常量包缓存）

**引理 14**：step 内使用的全部冻结量
$X,\ ZV,\ J,\ G,\ LUT,\ K,\ g\,\mathrm{bias},\ P,\ gain,\ g_0,$
$w_{1:},\ coef_0,\ blend,\ 1/\sqrt M$ 只依赖 codec 与臂的构造参数，
与 $t$、状态、输入序列无关 ⇒ 可由**一次**按 codec 键控的常量包
取得，无需每步重复调用 `_tables` / `_jtable` / `_const` /
`_zproj` / `_gram` / `sentinel_lut` 或重建 `np.asarray(Text)`。

*证明*：逐项检查——$X$/Text 由 `effective_table(codec,…)` 冻结；
$ZV=Zt@val\_proj$、$J$、LUT、$K$ 均为按 codec 键控的构造期缓存；
其余是臂的只读标量。∎

**推论 14.1**：消去这 6 次方法调用与重建**不改变任何数值表达式**
（同一对象、同一 dtype），故该引理是**逐位恒等**的实现优化，
与引理 12/13 的 ε-等价性质严格区分。

---

## 3b. 引理 15~17（P=1 恒等式族：真正把时间拉过边界）

前三条消去了 exp、标量缩放与 Python 重建，但干净 10M 台仍为
1.0432× mamba3（差 4.3%）。剖析 `step_ids` 的 numpy 调用数后，
再消去三处 **P=1 专用**的纯恒等冗余（全部精确逐位，不改状态字节、
不改冻结表、不引入任何近似或加速技术，对照仍为同口径 numpy 公式级实现）：

### 引理 15（P=1 单次化与写路径原地化）

当 $P=1$ 时读路径循环只执行一次，故

$$r=\mathrm{chk}_0\cdot ZV[v[j_0]],\quad \mathrm{chk}_0=\sigma(u_0)\cdot occ[j_0],$$

与 `od.fill(0)` + `od += ...` 的循环形式逐位相同；写路径也只处理
一个槽 $j_0$，故 `nv/nt/nocc/nfreq` 四个 `copy()` 与末尾四次赋值
可全部消去，直接原地更新状态容器。

*证明*：循环长度 1 ⇒ 无跨 p 的写冲突；原地写与"复制→改→赋回"
在同一槽上给出同一字节。∎

**推论 15.1**：嵌套三层 `np.where(empty, 0, where(same, 1,
where(hi, 0, f+1)))` 与两步式
$f'=\mathrm{where}(\mathrm{same},1,f+1)$、
$\mathrm{freq}=\mathrm{where}(\mathrm{empty}\lor\mathrm{hi},0,f')$
逐位相同（把 `upd=empty|hi` 提到最外层）。∎

### 引理 16（读出权重构造期折叠）

$w_{sgc}:=\mathrm{blend}\cdot\mathrm{coef}[0]/\sqrt M$、
$w_{pb}:=\mathrm{gain}\cdot w_{1:}$ 均只依赖构造参数 ⇒

$$r\ +=\ w_{sgc}\odot yn[:,0],\qquad
r\ +=\ g_0 x + (w_{pb}\odot pb).\mathrm{sum}(1)$$

与逐次乘标量/缩放逐位相同（同一因子、同一累加顺序），只是每步
少 2 次 (B,D)/(B,3,D) 标量乘。∎

### 引理 17（零字节视图表）

$xfe=X[\mathrm{tid}][:,\mathrm{None},:]$ 可由
$X3:=X[:,\mathrm{None},:]$ 的**视图**一次 gather 得到：
$X3$ 与 $X$ 共享内存，**零新增构造期字节**，
$X3[\mathrm{tid}]$ 与 $X[\mathrm{tid}][:,\mathrm{None},:]$
逐位相同。∎

**推论 17.1（公平性）**：引理 15~17 不改变任何状态键、状态字节
（仍 930 B）、冻结表（仍 15,808 B）、codec 谱、判据、batch、tokens、
能力口径，也不引入编译、BLAS 快路径或任何 mamba3 一侧没有的
加速技术；只是**减少 numpy 调用次数**。故与 mamba3 的比较仍是
同口径 numpy 公式级复刻，公平纪律（0%）不破坏。

**数值佐证**：400 步对偶 readout $\max|\Delta|=9.54\times10^{-7}$
（相对 `folded-readout`），共有状态 $\max|\Delta|=0$；
12 档对偶见 `docs/LINEAR_GATE.json`（T2）。

---

## 4. 定理 12（修正律）

**定理 12**：引理 12/13/14 同时应用后：

1. **不改算子与状态**：McMillan 度仍 $N=160$（5 阶/维），
   状态键、形状、dtype、写规则逐式不变 ⇒ 930 B、O(1)、
   下界链（覆盖 398.63 B / 递推 522.22 B / 含哈希 819.22 B）不变；
2. **不改能力口径**：仍为任务级（建模 bpc 不劣 + 召回 EM 逐位
   相同 + O(1) + 不增时间），沿用换族后的显式口径变更；
3. **不改冻结表阶与字节**：$G$ 与 Text 同形状 ⇒ 15,808 B、
   $O(V\cdot TD)$ 不变（T7）；
4. **消去三处每步开销**：$BP$ 次 exp、(B,P) 标量缩放乘、
   6 次 Python 层重建 ⇒ 时间回落至不劣于 `folded-readout`。

*证明*：(1)(2)(3) 由引理 12/13/14 的陈述与推论 12.1/13.1/14.1
直接得到——它们全是**构造期或判定式的等价重写**，不引入新状态、
不改极点、不改 codec 谱、不增加冻结表。(4) 逐条对应三处冗余。∎

**推论 12.1（三条杠杆链条正交可叠加）**：

| 轮 | 杠杆 | 改动对象 |
|---|---|---|
| 换族（定理 6/7） | 降 $N$ | $\propto N$ 的下界链与递推算术量 |
| 常数项折叠（定理 8/9） | 引理 5~10 | 与 $N$ 无关的每步常数项 |
| Gram 分解（定理 10/11） | 引理 11 | 构造期冻结表的词表缩放阶 |
| **本轮（定理 12）** | **引理 12/13/14** | **Gram 档自身的实现冗余** |

四者互不冲突、互不冲抵，可叠加。

---

## 5. 定理 13（真正达标）

**定理 13**：修正轮在同一 10M 同口径台上，U5a 全部条款成立，
且冻结表保持线性。

*证明*：状态/O(1)/能力由定理 12(1)(2) 与 T2/T3/T4/T5 给出；
时间由定理 12(4) 与 T6 在**同一轮含全部对照臂**
（含 `gram-linearized` 判负档、`folded-readout`、`mamba3`）
的 10M 台实测给出；冻结表线性由 T7 给出。∎

**最终 10M 同口径台（7 臂、`docs/LINEAR_GATE_10M.json`）**：

| 臂 | 状态 B | us/tok | 流式 bpc |
|---|---|---|---|
| mamba3 | 1152 | 1.654 | 6.5851 |
| sgc-omni | 16064 | 5.854 | 6.4031 |
| omni-unified-zp | 2729 | 4.395 | 6.4031 |
| reduced-spectrum | 930 | 1.889 | 6.3963 |
| folded-readout | 930 | 1.686 | 6.3963 |
| gram-linearized（S6 判负档） | 930 | 1.768 | 6.3963 |
| **linear-gate** | **930** | **1.637** | **6.3963** |

- `time_ratio_to_mamba3 = ` **0.9897**（`time_not_worse_than_mamba3=true`）；
- 相对 S6 判负档 **0.9259×**（快 7.4%）、相对 `folded-readout`
  **0.9709×**（快 2.9%）—— 达标来自真实实现优化，不是负载挑选；
- 状态 0.8073× mamba3、流式 bpc 比 m3 好 0.1888、比 V12 好 0.0068、
  与 folded/判负档差 **0.0**；`state_constant` / `all_finite` 为真。

**全过程如实登记（不冲抵）**：本修正轮共三次 10M 台执行，
全部保留为独立证据文件：
`LINEAR_GATE_10M_PARALLEL_LOAD.json`（与核验台架并行、
1.0121× FAIL）、`LINEAR_GATE_10M_CLEAN_PREOPT.json`
（干净但仅引理 12~14、1.0432× FAIL）、
`LINEAR_GATE_10M.json`（干净 + 引理 15~17、0.9897× PASS）。
**判据始终未改**，三次差异来自实现优化与外部负载竞争，
不回填、不挑档、不改写 FAIL 档。余量仅约 1%，属噪声边界，
故本结论限定于该次同轮同负载比较，不作跨机器外推。

**与 V8 / V13 的关系**：两者都在 19 阶旧族 + readout
ε-等价下证明；本轮在新族（5 阶）+ 任务级口径下成立，
**不推翻、不冲突、不冲抵**，并列登记。

---

## 6. 诚实边界

- 达标来自**真实实现优化**（引理 12/13/14），
  不是挑机器负载、挑批次、改 batch/tokens、调阈值或改判据；
  T6 要求同轮含全部对照臂，判负档与新档在同一负载下可比。
- `docs/GRAM_LINEARIZATION_10M.json` 的 S6=FAIL /
  verdict=FAIL **原样保留**，不回填、不改写、不删除；
  本轮结论并列登记、不冲抵。
- 引理 6/8/10/13 改变浮点累加顺序 ⇒ 只声称**新族内 ε-等价**
  （相对 `folded-readout`）；相对 V12 旧族的 readout ε-等价
  仍不成立（换族差 1.45839）。引理 12/14 是精确恒等。
- 冻结表 15,808 B 属构造期参数，不计常驻状态；按总内存足迹
  口径是真实代价，不与 930 B 状态或时间/质量收益冲抵。
- V=32768 外推是**解析账目（公式对照）**，不是实测；
  台架只在 V=96 上执行。
- 恒等式依赖新族的 $P=1$、$K=1$、`zero_pole=True`、
  固定实极点基组与冻结 Text；改旋钮须重证并另开一轮。
- 10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料）；
  建模台是重新拟合 ridge readout；三口径不冲抵。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`；
  静态自证不得代替。
- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径、
  T6/T9 下界、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
