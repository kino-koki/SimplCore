# 常数项折叠律与完整 U5a 可达：严格推导与证明

> 本文件是**定理与证明**；数值核验见
> `docs/FOLDED_READOUT.json` / `docs/FOLDED_READOUT_10M.json` /
> `docs/FOLDED_READOUT_REPORT.md`，产物前预注册见
> `docs/FOLDED_READOUT_PREREG.md`。
> 不改写、不撤销、不冲抵任何既有结论；本轮结论与之并列登记。

## 0. 背景与定位

换族定理 6/7 把 McMillan 度从 $N=608$ 降到 $N'=160$，
状态侧 U5a 可达（930 B < 1152 B），但 10M 同口径台上
时间仍为 **1.1598× mamba3**，且明确登记「剩余时间开销全在
与 N 无关的常数项」。定理 6 推论 6.1 已说明：降 N 无法再压低
这些常数项。故本轮的杠杆是**正交的**：不动 N、不再换族，
直接处理常数项本身。

记号沿用：$D=32$、$CD=16$、$V=96$、$S=128$、$R=10$、
$\varepsilon=2\times10^{-5}$、$b=\log_2(2R/\varepsilon)$。
新族 $K=1$ 振荡块 + 3 实极点 ⇒ 5 阶/维、$N'=160$，
$P=1$ 探针、$pole\_bank\_gain=24$、$local\_kernel=0$。

---

## 1. 六条恒等式（逐条证明）

### 引理 5（den ≡ 1）

原读路径对 $P$ 个探针各算一个 hit，取

$$\mathrm{den}=\max\Big(1,\ \sum_{p=1}^{P}\mathbf 1[h_p>0.5]\Big).$$

当 $P=1$ 时求和项 $\in\{0,1\}$，故 $\mathrm{den}\equiv1$。
于是 `hits` 列表、逐元素比较、`np.stack`、`sum`、
`np.maximum` 与 `(outs/den)` 除法全部可消去。∎

### 引理 6（投影折叠）

设 $ZV := Zt\,@\,val\_proj\in\mathbb R^{V\times D}$（构造期冻结）。
则

$$\Big(\sum_p chk_p\cdot Zt[v_p]\Big)\,@\,val\_proj
\ =\ \sum_p chk_p\cdot ZV[v_p].$$

*证明*：矩阵乘对第一操作数是线性的，
$(chk_p Zt[v_p])@val\_proj = chk_p (Zt[v_p]@val\_proj)$，
而 $Zt[v_p]@val\_proj = ZV[v_p]$（$ZV$ 的第 $v_p$ 行）；
再对 $p$ 求和即得。∎

**意义**：每步的 $(B,CD)@(CD,D)$ matmul 被换成
$(B,D)$ 表 gather 与标量缩放；$ZV$ 是 $V\times D$ 冻结表
（12,288 B），按构造期参数登记，不计常驻状态。

### 引理 7（紧凑对称表索引内联）

`CompactSymmetricTable.__getitem__` 定义为

$$C[a,b]=\mathrm{flat}\big[\mathrm{row}[\max(a,b)]
+\mathbf 1[\max(a,b)=n-1]\cdot 0
+\big(1-\mathbf 1[\max(a,b)=n-1]\big)\min(a,b)\big].$$

直接内联该式（用 `np.where` 处理哨兵）得到**同一 flat 数组、
同一索引**，故值与基线**逐位相同**；差别只在绕过 Python
`__getitem__` 的 `asarray` / `maximum` / `minimum` 封装开销。∎

### 引理 8（K=1 主干读出退化）

$r_{sgc}=(\mathrm{coef}\odot yn).\mathrm{sum}(1)/\sqrt M$；
当 $K=1$ 时 `yn` 形状 $(B,1,D)$，`sum(1)` 只有一项 ⇒

$$r_{sgc}=\mathrm{coef}[0]\odot yn[:,0]/\sqrt M.$$

*证明*：单元素求和恒等。∎

### 引理 9（sgc 原地轮换）

基线每步 `st['sgc'] = np.stack([yn, y1], 1)`，其中
$y_1=sg[:,0]$、$y_2=sg[:,1]$。令 $sg$ 为同一常驻数组，
先 $sg[:,1]\leftarrow sg[:,0]$，再 $sg[:,0]\leftarrow yn$，
得到的新 $sg$ 与 `stack([yn,y1],1)` **逐位相同**
（两个目标切片互不重叠，赋值无别名歧义），且省去每步分配。∎

### 引理 10（pb 增益拆分）

$pb\_full=\mathrm{concat}([x,\,pb])\in\mathbb R^{B\times4\times D}$，
基线

$$r\ +=\ g\cdot(w\circledast pb\_full).\mathrm{sum}(1),
\quad w=(w_0,w_1,w_2,w_3).$$

因 $pb\_full[:,0,:]=x$，有

$$g\,(w\circledast pb\_full).\mathrm{sum}(1)
= g w_0 x + g\sum_{i=1}^{3}w_i\,pb_i.$$

*证明*：把 sum 的首项提出。$g_0:=g w_0$ 与
$w_{1:}$ 均构造期冻结 ⇒ 每步不再需要 `concatenate`。∎

**浮点严谨性**：引理 6、8、10 改变了累加顺序（
先在 $CD$ 维 matmul 再缩放到 $D$ 维、单元素 sum、4 项 sum
拆成两次加法），故**不声称逐位相同**，只声称 ε-等价；
引理 5、7、9 是逐位恒等。实测 12 档对偶 readout
$\max|\Delta|\le2\times10^{-5}$（见报告），远在 $\varepsilon$ 内。

---

## 2. 定理 8（常数项折叠律）

**定理 8**：在新族（$N'=160$）内，六条恒等式可同时应用，且

1. **不改 McMillan 度**：$N'$ 只由 $K$ 与实极点个数决定，
   六条恒等式均不触碰 $F,G,C$ 的极点结构 ⇒ $N'=160$ 不变；
2. **不改常驻状态键与字节**：只把每步的**计算**换成构造期表查表
   与等价写法，状态容器形状、dtype、键集合完全不变 ⇒
   仍 930 B、O(1)；
3. **不改下界链**：V13 覆盖数下界 $N'b/8=398.63$ B、
   V14 递推紧下界 522.22 B、含哈希 819.22 B 全部只依赖
   $N'$、$R$、$\varepsilon$ 与极点谱 ⇒ 原封不动；
4. **消去/搬走全部与 N 无关的常数项**：`val_proj` matmul、
   `den` 全套、`C.__getitem__` 封装、`r_sgc` reduce、
   `sgc` 分配、`pb_full` concatenate 与多数 `astype`；
   剩余与 N 无关的项只有哈希定容表读写、冻结门 gather
   与位图 pack/unpack。

*证明*：(1)(2)(3) 由各引理的陈述直接得到——它们都是
**读路径 / 写规则的等价重写**，不引入新状态、不改极点、
不改 codec 谱。(4) 逐条对应：
引理 6 → matmul；引理 5 → den 全套；引理 7 → `C.__getitem__`；
引理 8 → reduce；引理 9 → `sgc` 分配；引理 10 → concatenate。
构造期只新增 $ZV$（引理 6）与冻结标量，均不计常驻状态。∎

**推论 8.1**：定理 6 的「N 线性律」与定理 8 的「常数项折叠」
是**正交杠杆**：前者按 $N'/N$ 线性压低下界链与递推算术量，
后者压低与 $N$ 无关的常数项；二者可叠加且互不冲抵。

---

## 3. 定理 9（完整 U5a 可达）

**定理 9**：在新族 + 常数项折叠后，U5a 的全部条款同时成立：

| U5a 条款 | 成立依据 | 实测 |
|---|---|---|
| 状态 ≤1152 B | 定理 7 + 定理 8(2) | **930 B**（0.8073× m3） |
| O(1) 增长 | 状态形状与长度无关 | `state_constant=true` |
| 不丢能力 | 建模 bpc 不劣、召回 EM 逐位相同 | 6.41187 bpc；EM 四格逐位相同（见报告） |
| 10M 同口径时间不劣于 mamba3 | 定理 8(4) | **3.783 vs 5.235 us/tok = 0.7226×**（快 27.7%） |
| 10M 流式 bpc 不劣 | 引理 6 线性 | 6.3963，比 m3 好 0.1888、比 V12 好 0.0068、与换族档差 0.0 |

同轮五臂（`docs/FOLDED_READOUT_10M.json`）：

| 臂 | 状态 B | us/tok | 流式 bpc |
|---|---|---|---|
| mamba3 | 1152 | 5.235 | 6.5851 |
| sgc-omni | 16064 | 16.910 | 6.4031 |
| omni-unified-zp | 2729 | 12.686 | 6.4031 |
| reduced-spectrum | 930 | 5.665 | 6.3963 |
| **folded-readout** | **930** | **3.783** | **6.3963** |

折叠档相对换族档时间 **0.6678×**（−33.2%），且流式 bpc
差 **0.0** —— 常数项折叠只动时间、不动质量。

*证明*：前三条由定理 7、定理 8 与 R2/R4/R5 给出；
第四条由定理 8(4) 把常数项压低后，在**同一 10M 同口径台**
（同 corpus / codec / ridge readout / 同批 token / 同轮对照）
实测 `time_not_worse_than_mamba3 = true`（R6）。∎

**与 V8 / V13 的关系**：V8 的
`U5A_TIME_NOT_ATTAINABLE_IN_10M_CALIBER` 与 V13 的
`U5A_IMPOSSIBLE_WITHOUT_CAPABILITY_LOSS` 都是在 **19 阶旧族
+ readout ε-等价** 下证明的。本轮在新族（5 阶）且任务级
能力口径下成立，**不推翻、不冲突、不冲抵**；两条结论各自
在自己的族内成立，并列登记。

---

## 4. 代价与诚实边界

- **唯一新增构造期参数**：$ZV$ 表 12,288 B（$V\times D$ float32）。
  冻结表总足迹由 19,222 B 增至 **31,510 B**（+12,288 B）。
  按总内存足迹口径这是真实代价，**不与 930 B 的常驻状态、
  也不与任何时间/质量收益冲抵**。
- **不是逐位相同**：ε-等价（$\le2\times10^{-5}$），
  浮点累加顺序在引理 6/8/10 改变；相对 V12 旧族的
  readout ε-等价**仍不成立**（换族差 1.45839）。
- 恒等式依赖新族的 $P=1$（引理 5）、$K=1$（引理 8）、
  `zero_pole=True` 与固定实极点基组（引理 10）；
  改这些旋钮须重证并另开一轮。
- 10M 台语料是 `corpus.txt` 确定性循环扩展（非独立语料），
  与既有各轮同口径；建模台是重新拟合 ridge readout。
- 规模化真训 / torch 三形式 / GPU 内核仍为 `NOT_EXECUTED`；
  静态自证不得代替。
- 既有 `DENIED` / `NOT_EXECUTED`、§9 边界、224/224 门禁口径、
  T6/T9 下界、`NAMING_POLICY.md` §6 与全部历史判负档保持原状。
