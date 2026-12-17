# SMM × SGC：长上下文自进化路径、硬定理与定理收束

> **【主干收敛注记 · 2026-12-15】本文为历史交付 / 设计 / 审计台账，正文数字与结论
> 逐字保留，不作当前主干口径使用。当前注册表只剩 ``sgc`` / ``sgc-h``
> （另含 ``sgc-nogate`` / ``sgc-nolocal`` 两个消融变体）；``sgc-d`` / ``sgc-bind`` /
> ``sgc-r`` / ``snn-sgc`` / ``srf``、``sgc_multi_scale`` / MoK / ``path_gate``
> 与 Qwen3 形状兼容层均已下线，见 ``atlas/legacy_mixers/``（兼容层按要求直接删除）。
> 唯一权威口径为 ``README.md`` 与 ``CLAIM_STATUS.md``；本文"已落地 / 建议 /
> 本轮"等表述一律按**当时状态**读。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> **本轮状态**：训练/实验全部停止（已确认无训练进程）。本轮只做理论 +
> 只读规格，不新增任何实验数据、不做梯度更新、不改现有源码逻辑。
> 唯一投稿稿仍是 `simplcore.pdf`；本文是架构内部理论文档，**T7–T16 /
> CT1–CT7 尚未并入投稿稿**，见 §7。

---

## 0 先回应那四条审稿意见

### ① 「定理通胀」——接受，并做了减法

批评成立：上一轮 10 个定理里，有几个是标准结论换皮（几何级数 BIBO、
Sylvester 正交、量程偏序、标量单调归纳）。**本轮主动撤销 1 个、降级 7 个**，
把核心收束为 **7 条**：

| 处置 | 数量 | 名单 |
|---|---:|---|
| **核心定理 CT1–CT7** | **7** | 见 §3 |
| 降为引理/附录（不再占定理位） | 7 | T7, T8, T9, T12, T13, T14, T15 |
| **撤销** | **1** | **T16**（见 §0.4） |
| 证伪归档 | 3 | P11, P12, P13 |

> 用户原话「不要太过普通的定理，那样还不如直接在论文中不写这个东西」——
> 这条我按字面执行了：宁可少写，不写平庸定理。

### ② 实验完备性——不辩解，不编造

批评完全成立，且不因本轮理论工作而改善：

- 仍**只有合成单跳任务**（V=64, L=9）的 parity 结果；
- 基线仍是**历史记录文件**（0.9987），不是同场运行的 attention；
- **≥10M token 同算力语言建模主实验、Mamba-2 / GLA / DeltaNet / Hyena / TS 对标，全部未跑**；
- 没有 val ppl、生成质量、≥5 seed 全主实验配对 CI。

本轮**没有**把任何定理包装成实验证据，也**没有**用数值验证冒充证明（见 §0.4）。
定理能证明的是结构、边界、必要条件、安全保证；「实证说服力」只能靠实验补，
那是另一笔债，见 §8。

### ③ 定位——保持「边界刻画 + 逃逸构造」，不改成「能打的新架构」

本文全部结论都是**「什么不可能 / 什么必然 / 上界是多少」**，没有一条是
「SimplCore 更强」。CT6 是最强的一条，而它恰恰是个**不可兼得定理**。
若宣传口径改成「SOTA 架构」，审稿人会按 SOTA 标准要证据，目前远远不够。
**本轮明确保持边界刻画定位。**

### ④ 撤回登记是加分项，但新定理不能再犯两类错

本轮针对两处风险做了显式防护：

- **前提过窄导致空定理** → `verify_smm_sgc.py::NONVAC` 为每条新定理给出
  **满足前提的具体实例**（C=4096, k=4, L=10⁶、非默认 verifier、w=8/b=32、
  V=151936→R=262144），7/7 PASS。
- **数值验证冒充证明** → 所有证明是**解析的**（鸽巢、秩-零化度、CI 覆盖不等式、
  数据处理不等式）。验证器只做「陈述是否写对 / 前提是否非空」的一致性检查；
  唯一的蒙特卡洛项在输出里标为 `ILLUSTRATION ONLY`，**明确不参与证明**。

并**追加一条撤回**：T16。上一轮把它写成「SMM 分数序列单调 ⇒ 自进化单调」，
这是 (a) 平凡归纳，(b) **与源码口径不符**——上游 `regression_gate` 用的是
**多指标配对 bootstrap CI 下界**，docstring 还明写「证明的是不退步，
不是越用越好」。留着它就是审稿人说的「同类问题再犯」。已由 CT7 替换。

---

## 1 先核实：SMM 其实**已经**接在 SGC 上了

外部输入要求「将 SMM 接入 SGC」。逐行核对上游源码后的诚实回答是：
**接线已存在**，缺的不是代码而是理论。

| 源码位置 | 事实 |
|---|---|
| `core/memory/smm.py:__init__` | `SimplModelMemory(model=SimplCoreModel, ...)`，SGC 模型就是**工作层** |
| `smm.py:answer()` | `@torch.no_grad()` + `model.init_stream(memory=...)`，把检索向量注入 SGC 流 |
| `smm.py:experience()` | 一次交互同时落经验池与情景库 |
| `smm.py:recall()` | `bank.aggregate(top_k, temperature)` |
| `memory.py:73-74` | `scores.topk(k)` **硬索引** + `softmax(top_scores/τ)` 连续权重 |
| `memory.py:48` | `self_match_scores` = 归一化余弦（内容相关，但**在递推核之外**） |
| `dream/evaluation.py:146` | `regression_gate` 多指标 + 配对 bootstrap CI 下界，任一失守即拒 |
| `dream/loop.py:335` | verifier 为默认常量时**拒绝写回权重** |
| `hooks.py:431` | `default_verifier` 恒返回 0.0 |
| `evaluation.py` docstring | 「证明的是**不退步**，是写回权重的**必要条件**，**不是**越用越好的证据」 |

所以本轮新增的是一个**只读的形式化接线规格**
`core/theory/bridge.py`（`CouplingSpec` + `ZeroOrderBridge`），把四通道写成
可检查的类型化对象，并给出零阶算子的纯函数。**默认关闭、不注册进运行时、
不含任何权重写入或梯度更新**——避免为了「接一下」而破坏现有逻辑。

四通道的关键不对称（这是后面所有定理的起点）：

| 通道 | 覆盖 | 精度 | 可微性 |
|---|---|---|---|
| SGC 工作态 $s_L$ | 全历史 $L$ | **有损**谱压缩 | **可微**（LTI） |
| SMM 情景库 | 仅 top-$k$ | **精确副本** | 索引**不可微** |

> 一句话：**可微的那条是有损的，精确的那条是不可微的。**
> CT6 证明这不是巧合，也不是可以调好的工程缺陷。

---

## 2 记号与前提（全部来自源码默认值）

$d$ 值维，$D$ 常数状态维，$C$ 情景库容量（默认 4096），
$k=\text{top\_k}$（默认 4），$w$ 每轮最多提交洞见数，$b$ 每条洞见比特数，
$L$ 上下文长度（**定理中无界**），$\tau$ 退化容差，$\alpha$ 单侧 CI 显著性水平
（默认 0.05），$m$ verifier 指标数。

硬检索：
$$S_k(q)=\operatorname{argtopk}_{j}\langle\phi(q),k_j\rangle,\quad
\alpha(q)=\operatorname{softmax}\big(\mathrm{top\_scores}/\tau_{\rm temp}\big),\quad
m(q)=\sum_{j\in S_k(q)}\alpha_j(q)\,v_j .$$

---

## 3 收束后的核心定理集（CT1–CT7）

| ID | 名称 | 来源 | 非平凡性 |
|---|---|---|---|
| CT1 | 实数域 FFT/IIR 精确对偶 | 原 Thm1 | Z 变换；删除无条件逐位口径 |
| CT2 | 严格因果 + O(1) 常驻状态 | 原 Thm2+3 合并 | 结构性，非实验 |
| CT3 | **Toeplitz ⇔ 系数时不变（任意阶 P）** | Thm4 + T11 | 逐延迟归纳，等价刻画 |
| CT4 | **任意 read-out 的内容寻址不可能（定量）** | Thm5 + T10 | $\dim\ker L\ge nd-d$，$n{=}1$ 例外 |
| CT5 | **TSC 构造性反例：内容寻址 ∧ 对偶可共存** | §4 + T7/8/9 + CT5-L2 | 审稿人点名的有分量结果；现覆盖任意 V |
| **CT6** | **信息–梯度对偶** | **新** | **本轮最硬定理，§4** |
| **CT7** | **零阶自进化：门控有效性 + 速率上界** | **新，替换 T16** | **§5** |

**降为引理（仍保留，不占定理位）**：L1 通道 Toeplitz、L2 Sylvester 正交、
L3 几何级数 BIBO、L4 量程偏序、L5 缩并闭式、L6 量化可分辨半径（条件定理）、
L7 一跳/两跳阶分离（CT6 推论）。理由逐条写在
`core/theory/smm_sgc.py::DEMOTED_TO_LEMMA`。

---

## 4 CT6：信息–梯度对偶（完整证明）

> **定理**：在「常数大小可微在线状态 + 常数容量硬检索精确库 + 无 $N\times N$ /
> 无常驻 KV cache」的架构中，**不存在单一通道同时具备**
> (I) 可微、(II) 覆盖全部 $L$ 个历史、(III) 无损取回任意一条。
> 且三种修复路线互斥。

**前提非空实例**：$C=4096,\ k=4,\ L=10^6,\ D=2048$，状态 56,320 B，
$V=64$。此时 $|X|^L \gg 2^{8B}$，鸽巢前提成立（`NONVAC` 已验）。

### (i) 可微 + 覆盖 ⇒ 不无损

$F:\mathcal{X}^L\to\mathbb{R}^D$，$D$ 与 $L$ 无关，实现在 $B$ 字节中最多
$2^{8B}$ 个不同构型。精确取回任意一条要求 $F$ 在 $\mathcal{X}^L$ 上单射。
当 $L>8B/\log_2|X|$ 时 $|\mathcal{X}^L|>2^{8B}$，鸽巢矛盾。$\square$
（这是定理 6(a) 的一个角，不是定理全部。）

### (ii) 硬 top-k 精确但**不覆盖、且选择不可微**

在「所有分数两两不等」的开集 $\mathcal{O}$ 上，$S_k(q)$ **局部常数**：
足够小的参数扰动不改变分数排序，故 $\mathrm{top\_idx}$ 不变，于是

$$\frac{\partial\,\mathbb{1}[j\in S_k(q)]}{\partial\theta}=0\quad \text{a.e. on }\mathcal{O}.$$

雅可比分解为

$$\frac{\partial m}{\partial\theta}
=\underbrace{\sum_{j\in S_k}\frac{\partial\alpha_j}{\partial\theta}v_j}_{\text{权重重分配}}
+\underbrace{\sum_{j\in S_k}\alpha_j\frac{\partial v_j}{\partial\theta}}_{\text{值}}
+\underbrace{\sum_{j\in S_k}\alpha_j v_j\frac{\partial\mathbb{1}[j\in S_k]}{\partial\theta}}_{=\,0\ \text{a.e.}}$$

故 $\operatorname{supp}(\partial m/\partial\theta)\subseteq S_k(q)$，
$|S_k|=k=O(1)$。**库里 $C-k$ 条未选中的经验，对任何基于梯度的更新贡献
恰好为 0**，无论存了多久、多精确。又 $|S_k|=k<L$，覆盖不成立。$\square$

*一致性检查*：扰动 query 后 top-k 集合不变；改动一个**未选中** value 输出变化 0，
改动一个**选中** value 输出显著变化 —— 判别性成立。

### (iii) ★ 非平凡的一步：软化检索会**重新触发 CT4**

最自然的修复是把硬 top-k 换成覆盖全部 $C$ 条的可微软聚合
$$m_{\rm soft}(q)=\sum_{j=1}^{C}\alpha_j(q)v_j,\qquad \alpha\ \text{连续}.$$

此时可微、覆盖、看似无损。但**固定 $q$** 时，
$V=(v_1..v_C)\in\mathbb{R}^{Cd}\mapsto m_{\rm soft}\in\mathbb{R}^d$ 是**线性映射**，
秩 $\le d$。由秩-零化度，$\dim\ker\ge Cd-d\ge(C-1)d>0$（$C\ge2$）。
取非零 $\Delta V\in\ker$ 且支撑在目标条目的坐标上，则 $m_{\rm soft}$ 不变、
$q$ 不变，而目标值改变（value 可独立赋值、至少两个可区分目标，CT4/T10）。
于是两组不同赋值给出**相同的 $m_{\rm soft}$ 和相同的 $q$**，任意 read-out
$f(m_{\rm soft},q)$（线性或非线性）输出相同，却要求不同答案 —— 矛盾。$\square$

> **这才是定理的分量所在**：它不是「梯度断了」这种普通观察，而是证明
> **「把硬指针软化以恢复可微性」这条最自然的修复路线，会把架构直接送回 CT4
> 的不可能性**。三个角互相锁死，没有第四条路——除非换范式（§5 的零阶路径，
> 而那已经不是「可微通道」了）。

*一致性检查*：$C=12,d=8$ 实测秩 8、零空间 88、碰撞残差 $6\times10^{-17}$，
任意非线性 read-out 在碰撞对上输出相同。

### 结论与边界

CT6 **不**说「架构不能检索」：硬 top-k 精确取回 $k$ 条（就是 L2 指针旁路）。
它说的是**没有单一通道三者兼得**。它**不**禁止零阶路径（CT7），
也**不**断言任何经验性的语言建模质量。

---

## 5 CT7：零阶自进化路径（完整证明）

### 推论：自进化**必须**零阶（CT6 的必然，不是设计妥协）

- `answer()` 带 `@torch.no_grad()`（F4）→ 在线路径无计算图；
- CT6(ii) → 选择雅可比 a.e. 为零，未选中长上下文条目无法进入梯度更新；
- CT6(iii) → 让检索可微会毁掉精确性。

⇒ **把长上下文经验写回权重、且不破坏纯粹性的唯一通道，是不依赖检索梯度的
零阶接受检验**（verifier 分数 / CI + gate）。上游 `regression_gate` 正是这个。
这就把「依托长上下文机制的自进化路径」从一句口号变成**有结构理由的对象**。

### (a) 门控的统计有效性（条件定理）

**前提**：配对 i.i.d. 样本、bootstrap 一致、单侧 CI 下界 $\ell_\alpha$ 满足覆盖
$P(\ell_\alpha\le\Delta_{\rm true})\ge1-\alpha$；提供**非默认** held-out verifier
（否则 F6 拒写，gate 不激活）；gate 规则「任一指标失守即拒」，接受条件
$\ell_\alpha\ge-|\tau|$。

**命题**：$P(\text{误提交}\mid\text{真实退化})\le\alpha$（单指标）；
$m$ 指标 $\le m\alpha$，Bonferroni 分配 $\alpha/m$ 后 $\le\alpha$。

**证明**：真实退化即 $\Delta_{\rm true}<-|\tau|$。该指标被接受要求
$\ell_\alpha\ge-|\tau|>\Delta_{\rm true}$，即 $\ell_\alpha>\Delta_{\rm true}$，
恰是下界**覆盖失败**事件，概率 $\le\alpha$。整轮接受需全部指标通过，
故整轮误提交要求至少一个指标覆盖失败，union bound 给 $\le m\alpha$。$\square$

> 这是**解析证明**，不从蒙特卡洛来。`verify_smm_sgc.py` 里的 400 次
> bootstrap 模拟标为 `ILLUSTRATION ONLY`，**不参与证明**。

**口径**：gate 证明的是**不退步**（写回权重的必要条件），与上游 docstring
完全一致。**接受分数不下降 ⇒ 真实能力单调** 这个推理被明确撤回（即 T16 的错误）。
泛化提升由 `heldout_eval` 单独记账。

### (b) 信息速率上界（与 L、C 无关）

**命题**：$T$ 轮闭环注入权重、关于 $L$-token 历史的信息量
$$I(H;\Delta\theta_{1..T})\;\le\;T\cdot w\cdot b\ \text{bits},$$
**与 $L$ 和 $C$ 都无关**；瞬时带宽 $\le k\cdot b$ bit/轮（上游 $k=4$）。

**证明**：巩固算子 $\mathcal{U}_t:(\mathcal{I}_t,\ \text{verifier}_t)\mapsto\Delta\theta_t$。
由数据处理不等式
$$I(H;\Delta\theta_t)\le H(\mathcal{I}_t,\text{verifier}_t)\le O(w\cdot b).$$
$\mathcal{I}_t$ 至多 $w$ 条 $b$ bit 洞见，verifier 输出是有限样本 + CI 标量，
同为 $O(wb)$。求和得 $T\cdot O(wb)$。关键：$L$ 与 $C$ **不出现** ——
由 CT6(ii)，只有被选中的 $k$ 条能影响一次读取，其余（正是让上下文「长」的
那部分）对更新零贡献。$\square$

**含义（对「依托长上下文」的诚实回答）**：长上下文买到的是**推理时的精确检索**，
**不是**更快的学习速率。经验进入权重的带宽被 $k$ 卡死，与上下文多长无关。
这是一条真正的上界，不是观察值。

*一致性检查*：$w=8,b=32,k=4$，20 轮只读模拟累计 1344 bit ≤ 上界 5120 bit，
最大瞬时带宽 128 bit $=k\cdot b$。

---

## 6 CT5-L2：任意词表的确定性正交码（把 P15a 从猜想升格为定理）

**定理**：对任意 $V\ge1$，令 $R=2^{\lceil\log_2 V\rceil}$，取 Sylvester
Hadamard $H_R$ 的**前 $V$ 行**作 $\mathrm{Code}_V$，则

$$\mathrm{Code}_V\mathrm{Code}_V^{\top}=R\,I_V\quad\text{（非对角精确为 0）},\qquad R<2V .$$

**证明**：归纳得 $H_RH_R^\top=RI_R$；取 $V\times V$ 主子矩阵即得。
$R=2^{\lceil\log_2 V\rceil}<2^{\log_2V+1}=2V$（$V>1$）。于是
$\langle\mathrm{Code}[q],\mathrm{Code}[k]\rangle=R\delta_{q,k}$，
TSC 缩并的零串扰对**任意** $V$ 精确成立，无需学习、无需随机、无需 $V=2^k$。$\square$

**实例**：$V=65\to R=128$；$V=151936$（真实词表量级）$\to R=262144$（1.725×）。
*边界*：只证存在与显式构造，**不**证部署核便宜、**不**证下游 LM 训练可扩。

> 这条本身不普通：通常认为 Hadamard 只覆盖 2 的幂；取主子矩阵就把
> 「V≫64 怎么办」从猜想变成一行证明，且给出 $R<2V$ 的干净上界。

---

## 7 所有猜想与命题的逐个判定

| 项 | 最终判定 | 已证 / 剩余 |
|---|---|---|
| P01–P09 | 9 定理（历史编号 T7–T15），其中 7 个降为引理并入 CT1–CT6 | 见 §3 收束表 |
| P10 / T16 | **撤销** | 由 CT7 替换（§0.4） |
| P11 / P12 / P13 | **证伪** | 显式反例，归档不再投入 |
| **P14 RSI** | **部分解析** | ✅ 现在**有了对象**：零阶巩固算子 $\mathcal{U}$+gate。CT6 证它必须零阶，CT7(a) 给统计有效性，CT7(b) 给速率上界。❌ 「达到 SOTA / 超越」是**经验声明，定理不能证**，保留猜想并写明证伪实验 |
| **P15a V≫64 码** | **已证（CT5-L2）** | 任意 V 确定性构造，$R<2V$ |
| **P15b 深层多跳** | **部分解析** | ✅ CT6/L7 给必要条件（提升张量阶）；❌ 充分构造未证，堆叠/recurrence 未测 |
| **P15c ≥10M token LM 追平** | **猜想** | 经验声明，**不可证**；对应实验未跑（§8） |

附录 B 的 C1–C8 同步归并：C2 由 CT5-L2 关闭；C1/C3 并入 P15b 的
「必要条件已证、充分构造未证」；其余保持猜想并注明所需实验。
**没有一条被包装成已证。**

---

## 8 与投稿稿的关系、以及仍未补的债

| 项 | 状态 |
|---|---|
| `simplcore.pdf` 定理 1–6 | **本轮未改动**，仍是唯一投稿稿 |
| CT1–CT7 | 架构内部收束集，**尚未并入投稿稿** |
| 附录 F 撤回登记 | 需**追加 T16 一条**（本轮新增撤回） |
| 定理编号 | 过渡期两套并存：投稿稿 1–6 / 架构 CT1–CT7；下一版合并重编号 |

**下一版投稿稿建议**：正文只放 CT1–CT7 七条，CT6/CT7 给完整证明，
引理进附录；附录 F 补 T16 撤回；附录 B 猜测按 §7 收敛。

**仍未补、且不能用定理绕过的硬门槛**（审稿意见②）：

1. ≥10M token 同算力语言建模主实验（val ppl + 生成可读性双主指标）
2. Mamba-2 / GLA / DeltaNet / Hyena / TS 等**同场运行**基线（替换历史记录文件 0.9987）
3. 全部主实验 ≥5 seed + 配对 CI
4. 多跳充分构造、$V\gg64$ 码的部署实测
5. equal-compute 吞吐对标

> **本轮没有补其中任何一项，也不宣称补了。**

---

## 9 为什么这 7 条「不普通」

- **CT6 不是任何已有结果的推论**：它把「O(1) 状态有损」「硬 top-k 不可微」
  「线性聚合有零空间」三件分散的事，绑成一个**三选一不可兼得**的等价结构，
  并证明最自然的修复（软化）**会重新触发自己的 CT4**。这是闭环论证，
  不是把三个已知结论并排列出来。
- **CT7 把工程护栏升级成有统计保证 + 有速率上界的算子**：
  误提交概率 $\le\alpha$、$T\cdot w\cdot b$ bit 上界、与 $L,C$ 无关，
  且解释「长上下文买到的是检索、不是学习速率」。这是对**自进化路径**
  的第一个可判定刻画，而不是「我们加了个记忆模块」。
- **CT5-L2 一行证明关掉一个长期开放的构造问题**（任意 V 正交码）。
- **主动撤销 T16、降级 7 条**：把「定理通胀」这个批评当成硬约束执行，
  而不是继续往上堆编号。

> 如果只保留一条，保留 CT6；如果保留两条，加 CT5 的构造性反例。
> 其余都可以进附录——这正是审稿意见①要的「6–8 项前提精确、证明完整、
> 边界清晰」。

---

## 10 落盘与复现

```
simplcore/core/theory/
  __init__.py              导出全部命题、CT 集与接线规格
  statements.py            15 个历史命题（含 T16 撤销标注）
  smm_sgc.py               CT6/CT7/CT5-L2 完整证明 + 收束表 + 猜想判定
  bridge.py                SMM×SGC 只读接线规格 + 零阶算子（默认关闭）
  verify.py                15 命题一致性检查（9 定理/3 证伪/2 猜想/1 撤销）
  verify_smm_sgc.py        CT6/CT7/CT5-L2 + 前提非空检查，7/7 PASS
artifacts/
  theorem15_results.json
  smm_sgc_results.json
docs/
  SMM_SGC_SELF_EVOLUTION.md   （本文）
```

```bash
python -m simplcore.core.theory.verify            # 无训练
python -m simplcore.core.theory.verify_smm_sgc   # 无训练
python -m simplcore.core.theory.bridge           # 只读自检，无权重写入
python -c "from simplcore.core.theory import core_summary; print(core_summary())"
```

> ⚠️ 全部为**纯 numpy 闭式/有限恒等式 + 解析证明**，
> **零训练、零梯度下降、零 GPU、零新实验数据**。
> 数值项只检验陈述正确性与前提非空；**没有一个测量值被升格为定理**。


---

## 附：自进化治理环接线（只追加，不改写以上结论）

> 本节只登记接线事实，不新增定理、不声称 P14 已完全解决。
> 以上 CT1–CT7、CONJECTURE_DISPOSITION 与「零训练」口径**一字未改**。

`core/memory/self_evolution.py` 是 SMM 内部的**唯一**自进化实现，
由 `SimplModelMemory` 在 `SMMConfig.evolution` 非 None 时惰性构造。
它把巩固闭环向前补一段有界候选改进环：17 项不变量一票否决、
隐藏集与公开轴分离、严格更优才合并、hash 链谱系留痕、熵坍缩硬停。

与本文定理的关系：

- **CT6**（信息-梯度对偶）仍成立且未被绕过：可微的 SGC 工作态有损，
  精确的 SMM 情景库是不可微硬 top-k。本环不把检索塞进 mixer，
  也不试图给硬索引造梯度，进化的只是脚手架层策略参数。
- **CT7 / regression_gate**：`evolve()` 与 `sleep()` 分工明确——
  权重巩固仍只由 Dreaming 链按配对 bootstrap CI 下界判定，
  `default_verifier` 恒返回 0.0 的拒绝写回行为未改。
- **P14** 仍是 PARTIALLY RESOLVED：本环提供「净正改进 + 可验证回滚」，
  但没有证明改进后的系统更擅长改进本身；递归增益的独立验证、
  经验写入模型参数、无界开放式增益三项仍在 `attainment()` 的
  `not_achieved` 里，五个外部阻塞项全部 open。

命名与推送纪律见根目录 `NAMING_POLICY.md`（必读）。
