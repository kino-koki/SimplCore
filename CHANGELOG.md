# SimplCore 更新日志

> 本文件记录项目各阶段的**实际进展与实测结论**，不是论文正文。
> 唯一投稿稿为仓库根目录的 `simplcore.pdf`。
> 论文口径变更、撤回记录与定理重标见 `REVISION_LOG.md`。
> 稿件与证据链索引见 `MANUSCRIPT_INDEX.md`。

记录口径：每条只写「已运行且留有原始结果」的事项；未验证事项统一标注为
`[猜想]` 或 `[待补]`，不写成结论。所有数字来自仓库内原始 JSON / 报告。

---

## v7：一次性重构投稿稿（最新）

- **`simplcore.pdf` 替换为 v7**：10 页，主文 7 页（8 页上限内）；
  新生成器 `build_simplcore_pdf_v7.py` 是**唯一当前稿源**，旧 v5 生成器降为历史。
- **七类硬伤全部修完**：B 重定义为字母表相对 flat 参考的超出位数（分区的 1 bit 正式计入 B）、
  A(c) 降级为类内设计选择、A(a) 改为 per-fibre 条件界并定义两种统计量、
  统一「not bit-free, it is annotation-free」措辞、编号收束为 **4 条核心结果**
  （Theorem A / Theorem B / Construction C / Empirical E，其余 P1–P8 / L1–L3）、
  P2 换成显式三情形构造、H6 层接口唯一化并分离两个核家族、
  一张统一数字表 + Table 10 数字溯源审计。
- **呈现/合规**：删掉首页 meta 话术与全部审稿人喊话；References 14 条统一 venue
  （Zoology 修回 ICLR 2024）、删自证句；Broader Impact 在 References 之前；
  **旧附录 ledger 整包删除**（25 页 → 10 页）。
- **P1 收尾**：新增 `fibre_probe.py` 枚举原任务 |A|（flat/H=4：max 5，
  log₂|A| ≤ 2.3219；分区提供 8 bits，充分但不紧），桥接 tight witness 与主任务；
  P5 状态阶下界升为带完整证明的**条件**定理并写出分支因子 2 时的退化。
- **新增硬核内容**：状态记账推导、P1–P8 完整陈述、线性注意力精确关系、
  bit/depth/order 前沿、完整 5×5 网格、carrier 守恒、深度不变性、
  5-seed 全统计、消融账本、逐条前提—边界—非空洞实例总表、逐条可证伪条件、复现协议。
- **自动化预演 `desk_check_v7.py`：45/45 PASS**（不是真人评审，只验证陈述自洽与口径）。
- W12 撤回不变；六类硬实验（≥10M token LM、同算力强基线、真实 MQAR、
  可学习码本、收敛的公平对照、TS2SC 端到端迁移）仍 `[待补]`。
- 训练/迁移任务继续冻结，零私有权重字节。




## v6.3：公平性自审、W13 撤回、解析等价 witness（最新）

- **自查发现 v6.2 对照有两处输入不对称**：`Xp`（前驱）只给 TSC 分支；
  d=24 < V=64 使可学线性嵌入有零空间，而 TSC 保留硬编码配对偏置。
- **修正**：八臂统一 (U, Up, q, mask)，固定满宽正交 Hadamard（d=V=64，E 不学）。
- **W13 正式撤回** v6.2 §4.13「训练版层数下界」：修正后
  H=2 `tsc_h2` 0.3625 vs `attn_x2` 0.9543，
  配对差 -0.5918，95% CI [-0.6500, -0.5012]；
  v6.2 的 0.9512 / +0.8457 来自不公平设置。**Theorem B 本身不撤回**
  （解析构造性存在命题），撤回的是端到端训练的旁证。
- **新证据（正面）**：零训练解析 witness，H=1 三机制
  [1.0, 1.0, 1.0]，
  H=2 两机制 [1.0, 1.0]，全部 1.0000。
  ⇒ 该任务上**函数类等价**，训练差距是优化 / 归纳偏置，**不是表达力**。
  写成观察 + 显式 witness，**不新增定理**。
- **W12 保留但理由收窄**：历史 0.9987 仍无同场复现；v6.2 的低基线数字
  是不公平实现的结果，不是关于已发表模型的结论。
- 定位再收紧：全文**不作任何相对 attention 的表达力优势主张**；
  T6 的 rho=1 同构从「开放态度」升级为显式 witness。
- 论文主文仍 8 页；§4.13 整段重写，摘要 / §5 / §8 / 附录 F / Broader Impact 同步。
- 判定 7/7；无 LM 训练、无 ppl、无生成样本、无私有权重字节。
## v6.2：同场训练证据 + 撤回 parity 声明（最新）

- **§4.13（主文）**：七机制统一 autograd / Adam / 400 步 / 5 seeds 同场重跑；
  训练版层数下界（H=1 单层 0.9996、双层 0.3805；
  H=2 单层 0.1055、双层 0.9512，
  配对差 +0.8457，95% CI [+0.8281, +0.8598]）。
- **退化曲线（5 seeds）**：tag 噪声 1.0000 → 0.3625 单调；
  重复 key 0.9328；秩塌陷 r=16 0.5652 /
  r=4 0.0781；非正交 Gram offdiag ≤0.476 仍 1.0000。
- **结论：掉点机制是秩亏损，不是失去正交性**；写成观察 + Gram 诊断，不新增定理。
- **W12 撤回**：历史 0.9987 attention 基线在同场重跑中未复现
  （400/1200/3000 步 × lr 0.02/0.10 均停留 0.0332–0.3125 ≈ 四对 chance）；
  整条 parity / 等价性声明撤回，全文不作优越性主张。
- 基线是独立评测目录下的极简机制参考实现，**不进入 SimplCore 架构**；
  明确标注不是 GLA / DeltaNet / Mamba-2 / Transformer 的复现。
- 附录 F 补 W10/W11/W12；§4.8 压缩以维持主文 8 页。
- 未跑 LM 训练、无 ppl、无生成样本、无私有权重字节。
## v6.1：Theorem B 三维守恒 + 完结上一轮中断项（最新）

- **Theorem B**（主文 §4.12，自含完整证明）：输入侧 bit 只能把 H 次内容匹配
  从「层栈」搬到「读出链」，不能消除；把串行深度压到 1 需要 (H+1) 阶状态
  （d^(H+1) 元素，指数爆炸）。(B, 串行深度, 状态阶) 前沿是离散阶跃。
  判别性 witness 127/127，5 seeds、H=1..4、四种 regime，纯 NumPy 合成链。
- 主文扩到 **8 页**（无注水：定理 B 的前提/断言/证明/表格/witness/边界全进正文）。
- 修掉中断轮留下的真实硬伤：§3.7 与 §4.8 **重复编号**、附录仍写
  「exactly one bit, necessary and sufficient」与 Theorem A(b) 冲突、
  Theorem A(b) 显式族证明表述含糊（改为二叉链构造）、PDF metadata 旧标题。
- References 15 条补 **arXiv 官方页面核验过的真实作者**，格式规范；
  双盲不要求省略被引用作者。
- Theorem A 验证器 18/18 重跑通过；未新增任何实验数据、未跑 LM 训练。
## 2026-11-04 · 上游基线

- `kino-koki/SimplCore` main @ `e00b550`，Apache-2.0，860 条目。
- 技术报告与本地白盒材料逐字节一致。
- 静态核对列出 P0 四项（config 白名单漏 `linear`、θ 钳制卫兵仅覆盖小配置、
  logfreq 被秩守护豁免、闸门默认值双口径）与 P1/P2 口径问题，交上游修复。

## 白盒复现阶段（本地，未推上游）

| 实验 | 结论 |
|---|---|
| ρ_max 从 0.99 → 0.9999（记忆窗口 99→9999 tokens） | MQAR 不升反降（0.1797→0.1426），排除「加长记忆」 |
| selective 输入门控 | 多 9,408 参数反而更差（0.2871 vs SGC 0.3066） |
| 频率基 Gram 条件数 | 默认网格 1.35e36，基间余弦 0.9965~0.9999，不可作地址 |
| 线性 θ 网格 | cond 降到 3.97e3；osc 轴 1500 步 0.9844 vs TS 3000 步 0.8535 |
| 随机基消融 | osc0 300 步 1.0000（振荡基 0.8418），反超归因修正为**正交性**而非振荡先验 |

## 引用与证据分级

- 46 项引用逐条核对：**35 PASS / 11 FAIL**，11 项全在报告侧（归因转述、伪吻合、
  漏项口径），已修订。同时查出原稿自身 3 处问题（§7.2 悬空引用、§5.12 配置缺失、
  定理 3 的 `+1` 与 4,829,184 B 口径差 48 B）。
- 证据分级台账 **43 项 = 29 已验证 + 14 猜想 + 0 FAIL**（14 : 29 是比值，不是分数）。
  29 项中 R/A 类 15 项为本轮从代码或解析式重算，S 类 14 项为原始 held-out 记录
  的独立统计重算，**不是重新训练模型**。
- 三道自动检查全绿：引用核对 35/46、证据分级 0 FAIL、学术一致性 18/18。

## 判别性前哨：`952e1a7`

- SFSC（状态反馈调制 ρ_t/θ_t）：**FFT 对偶被证伪**。LTV 非 Toeplitz，
  `toeplitz_mean_abs_deviation=17.67`，平均核 FFT 代理相对误差 0.972。
- FD-CAO：bind1 上 0.4160 → **0.8672**，但等参数 `attn_lr`（5,152 参数）为 1.0000，
  FD-CAO 用 5,217 参数。**内容寻址可进 O(1) 状态，等参数仍不敌 attention。**
- 六臂 fp64 有限差分梯度检验 6/6 通过。

## 论文定位重构：`2638092` / `0e80fab`

- `SimplCore_Paper.md` 由「替代注意力」改为「常数状态非注意力模型的表达力边界」，
  原稿逐字节归档为 `docs/SimplCore_Paper_v0.1alpha.md`。
- osc 反超降级：本仓 `osc_probe` 7 网格 0.1094~0.1354 全低于 `copy_last` 0.1575，
  配对 CI 跨 0；「脚本到位 ≠ 结论到位」写进正文。
- B1 / B4 升级为严格证明、15 条相关工作逐条核实 arXiv ID，novelty 明确收窄为
  「形式化收紧 / 两条边界绑定 / 落地证据链」，禁用「首次发现」表述。

## 自研一般二阶 IIR 字典：`6efcfb7` → `4630406e`

- 删除架构层 hybrid 与网格层 hybrid；活跃 `.py` 只剩 5 个，零 N×N / 零 KV cache /
  零对照模型实现。
- 放开「复共轭极点」初始化约束，改用两个独立实极点的一般二阶 LTI 字典：
  等参数 0.5273 → **0.7174**（+0.1901，配对 CI [+0.1582, +0.2220]，3 seeds 全正）。
- 归因修正：`mixed` 0.6693 低于纯双实 0.7174，说明阻尼振荡基本身对内容寻址有害。
- 守恒全绿：Toeplitz、FFT 3e−16、IIR 3e−15、过去扰动逐位 0、状态与 L 无关。

## 追平与超越：`06bda8a`

- **张量谱卷积（TSC）**：输入从向量升为外积张量、读出改为 query 缩并；
  递推核仍静态 LTI、仍 Toeplitz、状态仍 O(1)。
- 固定正交谱字典（Sylvester Hadamard，确定性不学）使 `q·k` 零串扰：
  `W1` 1536/1536 = **1.0000** vs 历史带窗口 softmax 标尺 **0.9987**，
  Fisher exact **p = 0.4998**（统计不可区分，即追平）。
- `W4_half` 4,920 参数（48.0%）达 1.0000；`M5` 2,792 参数（3.67×）达 1.0000。
- 训练于 L=17，不更新参数外推到 **L=1025 仍 1.0000**（10 个长度）。
- 判别性：value 置换对照 1.0000；`T7_noK` 去掉前驱 key 编码掉到 0.2331。
- 两跳 `H4_multihop` 0.0322 ≈ chance，单层缩并只支持一跳。
- 一致性自检 20/20；gradcheck 8/8 + 10/10 + 28/28 + 30/30。

## 物理世界边界：`8ccb66d`

- 每步把状态寄存器压进目标精度（fp64/fp32/bf16/fp16/int8）再统计，
  token-id 解析式递推支撑 L=16,385。
- 首个真掉点：bf16/int8 在 **L=2049**（0.5313），fp16 在 **L=4097**（0.6250）；
  fp32 到 L=16,385 仍 1.0000。
- 香农容量不是瓶颈：128 对所需 ≥1,280 bit，状态 225,280 bit（176× 余量）；
  输入噪声 ≤0.20 仍满分。
- ρ 是唯一有效杠杆；fp32 + ρ=0.999（BIBO 稳定）到 L=16,385 满分。
- 从头冻结 ρ=0.999 重训 **5 seeds 全 1.0000、seed 间标准差 0**，
  held-out 四种精度全 1.0000。
- 同一样本前缀 + 固定量程校准修掉两处错误归因：fp16 非单调是真实数值行为；
  动态量化 scale 是有效自适应而非缺陷（固定量程 L=1025 就掉到 0.19）。
- 实测 35.25 µs/token、状态恒 56,320 B，与 L 无关；守恒断言全绿；
  一致性核验 **43/43 PASS**。

## 移除最后一个外部 side-channel：码本内生角色分离 + Corollary R2 + 论文 v5.2（最新）

### 1) v5.1 剩下的软肋
W9 把 parity 换成「输入符号自带 1-bit KEY/VALUE tag」，但 tag 仍是**运行时外部标注**。
本轮让角色区分变成 **SGC 自己码本的内生属性**：

```
C = Sylvester Hadamard(V), V=2 V_K, C C^T = I
key 符号 k -> id k -> C[k]          value 符号 k -> id V_K+k -> C[V_K+k]
filler -> 零码
```
Hadamard 行正交 ⇒ query `C[k]` 与所有 value 半区码正交 ⇒ 双峰歧义
**无需任何 mask 自动消失**。层间接口是码本内固定正交换基
`q_(h+1)=(z_h @ C_val^T) @ C_key`，无可学权重；核仍静态 Toeplitz。

### 2) 七组攻击 13/13 全过
- 4 布局 x 4 编码（零训练）：**codebook / 无 gate 四种布局全 1.0000**，
  与 v5.1 的 flat+tag 逐位相同；flat+none 在 alternating 0.8691
- 5x5 层数 x 跳数 grid：对角 1.0000，非对角 <=0.10，过冲仍失败
- 5-seed 配对：codebook - flat/none（**alternating** 最干净）**+0.1379**
  CI [0.1324,0.1473] 5/5 正；gapped 仅 +0.0266（基线已被 filler 隐式修到 0.9609）
  —— **报告写的是小的那个，没挑大的报**
- 重复 key 0.9414；fp64/fp32/fp16/bf16/int8 x L<=128 全 1.0000
- 实测 H_L=1..4、L=9..4097：~4.8-11.9 us/tok、状态 1024*H_L B，均与 L 无关
- 守恒：Toeplitz 0.0、FFT/IIR **2.89e-16**、严格因果、
  **无外部 tag / 无位置 gate / 无 N x N / 无 KV cache**
- **FWHT 真实词表规模**：V=262144（Qwen3 R=2^18）显式矩阵要 549.8 GB，
  快速 Walsh-Hadamard **0.010 s**，对合误差 3.27e-16；V=64..1024 与显式矩阵逐位校验

### 3) 最反直觉：把 gate 加回来反而**有害**
`codebook + parity` 在 gapped 掉到 **0.2969**。R2(d) 解析证明：码本分区后
m_h 只有一个非零峰，任何位置门只能**删掉**它；删到 key 后继位置则 z_h=0 ⇒ chance。
所以额外 role gate 不是「无害」，是严格更差。

### 4) 理论处置：不新增头条定理、不新增台账条目
- **NT31 H5 再次放宽**（前提弱化、结论不变 ⇒ 定理变强）：
  「输入编码提供 key/value 角色区分」，三种充分实现按前提强弱排序：
  (i) 码本正交分区（最弱，无 side-channel）(ii) 外部 1-bit tag (iii) 绝对位置奇偶
- **Corollary R2（附录 A.33，NT31 的构造性推论）**：(a) 无 gate 唯一峰 /
  (b) 归纳 / (c) 紧性保持 / (d) 额外 gate 严格有害 / (e) 守恒 / (f) 前提排序；
  6 处 QED + 非空洞实例 + 8 条 SCOPE；**17/17**
- **Lemma R1 不被推翻**：R2 改的是 P1 输入编码而非 P3 层间接口，
  正是 R1 SCOPE (iii) 预留的逃逸；已在 boundary/source 标注
- **台账保持 51 项、主文核心定理仍 6 条**；附录 G 新增「Why R2 does not add a 52nd item」
- 验证器重跑：NT31 **17/17**、R1 **12/12**、R2 **17/17**

### 5) 三级前提收敛（本轮真正叙事）
`v5.0 parity(格式先验,W9撤回) -> v5.1 external tag(外部标注) -> v5.2 codebook(内生)`
**单调弱化，不是反复横跳**；结论始终是「H 跳恰需 H 层、零训练 1.0、O(1)、静态 Toeplitz」。

### 6) 论文 v5.2
- `simplcore.pdf` **20 页，主文 4 页**（+1 页是 §4.5 有效证据，8 页上限内）
- 摘要 / §3.2 H5 / **§4.5 新节** / §5 / Appendix A.33 / F(W9 收敛说明) /
  G(保持 51 项) 全部同步；缩短 §4.4/4.5 标题与表头消除贴边
- 校验：实体 / TeX 碎片 / 旧口径 / 49-Item / 50-Item 全 0，非 ASCII 仅 `·`
- 主报告：`V52_CODEBOOK_REPORT.md`

### 7) 诚实边界与未补
- **编码层归纳偏置仍在**：KEY/VALUE 是不同 id。主张「无运行时标注、无位置规则、
  无格式先验」，**不是**「无任何结构约定」；R2 SCOPE (iii) + §4.5 Honest residual 明写
- R2 只证明 Q1-Q5 下充分，不证明唯一；distinct keys / 相邻发射 / 外部 query /
  末层读出仍是前提；精度只到 L=128；吞吐是未优化参考实现
- 四类硬实验仍缺；TS2SC 端到端迁移仍未跑；合成任务不是语言能力结论

## 主动证伪格式先验 + W9 撤回 + Lemma R1 + 论文 v5.1（最新）

### 1) 打了自己最致命的一枪：parity 是隐藏格式先验
- `r[t]=1[(t-1) even]` 偷偷假设「key 恒在偶数位」。给 pair 前后插随机零 filler
  只破坏绝对奇偶、不泄漏答案后：**parity 1.0000 -> 0.2969**
  （5-seed **0.3438 +/- 0.0314**, CI [0.3176, 0.3668]）
- 换成**输入符号自带 1-bit role 标记**：alternating / gapped / dense / padded
  四种布局全部 **1.0000**（零训练），配对差 **+0.6562**, CI [0.6332, 0.6824], 5/5 正
- 4 布局 x 4 掩码全表见 `stress_format_prior.json`

### 2) 补的实证（补上一版只跑单次 512 的缺口）
- 5-seed 配对 CI：explicit 各配置 1.0000 +/- 0；none/tight 0.8621 +/- 0.0104
- 重复 key（NT31 的 distinctness 前提）量化：**0.9316**
- 有限精度 fp64/fp32/fp16/bf16/int8 x n_pairs=4..64（V 自适应 2 的幂），
  L<=128 **全 1.0000**；口径注明「秩-1 稀疏方向，不推翻此前 L~2049 掉点」
- 实测吞吐 H_L=1..4、L=9..4097：**~5-11 us/token 与 L 无关**，状态恒 1024*H_L B；
  未优化 NumPy，只有标度有意义

### 3) 两个「以为更优雅」的方案都被打掉
- **双子空间 + 固定线性层间投影（无 role）= 0.8691**，与 no-role 基线完全相同
  ⇒ 码空间划分什么也没加；Lemma R1(c) 给出解析证明
  ⚠️ 第一版实现误用 `A_prev @ Ck.T @ Ck`（投影而非 key 码）得 0.0215，
  **维度 bug 被发现并修正**，未拿错误数字论证失败
- **「role 信息无条件必要」不成立**：none 在 tight 0.8691、gapped 0.9609
  （filler 隐式零化伪峰）⇒ 必要性是**布局条件**的，不写成无条件定理

### 4) 理论处置：不新增头条定理
- **NT31 修订 H5** 为 1-bit role tag；parity 降为严格交替格式下的特例；
  归纳结论不变，boundary 加 SCOPE CORRECTION (W9)；验证器重跑 **17/17**
- **新增 Lemma R1（附录 A.32，辅助引理，不升格第 32 条头条定理）**：
  (a) 位置门的期望上界 1/2+1/(2V_K) / (b) 1 bit 充分 / (c) 双子空间不可替代 /
  (d) 必要性布局条件 / (e) Toeplitz 保持；5 处 QED + 7 条 SCOPE；**12/12**
- **撤回 W9**：「绝对位置奇偶是架构无关的通用角色基」
- 台账 50 -> **51 项**（31 定理 + 1 辅助引理 + 19 非定理）；**主文核心定理仍 6 条**

### 5) 论文 v5.1
- `simplcore.pdf` **18 页，主文仍 3 页**：摘要补 W9、§3.2 H5 修订、新增 §4.4
  对抗压力测试、§5 新增 layout-conditional 边界、Appendix A.32 / F(W9) / G(51 项)
- 校验：实体 / TeX 碎片 / 旧口径 / 49-Item / 50-Item 全 0，非 ASCII 仅 `·`
- 主报告：`V51_STRESS_REPORT.md`

### 6) 未补（照实）
- >=10M token LM、同场强基线 + 实测吞吐对比、真实 MQAR 多层、O1-O4 全配对 CI
- TS2SC 端到端迁移（无 0.6B 权重本体、无 torch、403）
- R1(a) 是期望界非最坏界；R1 不排除其他架构逃逸；精度只到 L=128；
  吞吐是未优化参考实现；合成任务不是语言能力结论

## 多层架构突破 + NT31 紧性定理 + 论文 v5 单一叙事重构（最新）

### 1) 架构：0.5918 -> 精确 1.0000（零训练解析构造）
- 第一版统一码空间构造只有 **0.6016**，且所有消融完全相同 ⇒ 诊断出真实架构问题：
  **同一 token 既是上一跳 value 又是下一跳 key**，m_2 出现两个单位峰、两个正交码叠加
- 修法：`r[t]=1[(t-1) even]` 角色分离基，等价于一般二阶实极点字典
  `(r1,r2)=(rho,-rho)` 的 theta->pi 交替列；**作用于输入信号、不作用于核**
- 5x5 层数 x 跳数矩阵（零训练）：对角全 **1.0000**，非对角 <= 0.10（多数 0.0），
  chance=0.0313；**H+1 层过冲也失败**
- 消融：去掉角色基 0.6016（唯一破坏项）；Hadamard/随机正交/单位码/**高斯非正交码**、
  各种 rho/w、去归一化、V=64..512 / L=17..129 零训练外推全部 1.0000
- 守恒全绿：Toeplitz 偏差 0.0、FFT/IIR **2.27e-16**、末时刻 vs forward 1.14e-16、
  严格因果、状态 O(H_L P R) 与 L 无关、无 N x N / KV cache
- 5-seed 端到端可学性 H=2/H=3 均 **1.0000 +/- 0**
- 口径修正：正交码是**充分非必要**（argmax 只需自内积占优）

### 2) 新定理 NT31（非平凡、可证、有用）
- (a) H_L<H 下界 / (b) H_L=H 零训练构造 / (c) H_L>H 过冲 / (d) 联合紧性 /
  (e) 角色基必要；完整归纳证明 + 非空洞实例 + SCOPE 边界
- 与线性注意力边界明写：rho=1 单极点同构，rho<1 多极点是衰减谱加权；不宣称新范式
- **撤回 W8**：「内容寻址需要输入相关系数 / 与 FFT 对偶互斥」第二次证伪
- `theory_work/nt31.py` 验证器 **17/17 PASS**（只验陈述与 witness，证明解析）

### 3) 论文 v5 重构（60% 过稿率方案）
- 标题改为《Exact Retrieval Needs Order-2 States and Exactly H Static-LTI Layers》
- **五句式摘要**；主文 **30 -> 6 条核心定理**；8 条标准事实降为 P1-P8；
  31 条全证明保留在附录 A 作为证据链，明写「不是 31 项独立发现」
- 首页 **Table 1 精确差异表**（跨整页宽，已知结果带 arXiv 号 vs 精确增量）
- **Figure 1** 边界与紧性示意图（对角 / 过冲 / 角色基柱状）
- §4 重定位为「定理的工程可证伪性检验」而非性能对比；parity 改「未检测到显著差异」
- T5 四前提 + B1.1 非定理地位在摘要/§3.1/§5 三处醒目标注
- Limitations 预埋 **NT24 速率上界**的可证伪预测，邀请社区证伪
- 符号统一 t/d/tau/H/H_L/n；Appendix G 台账 49 -> **50 项**（31 定理 + 19 非定理）
- 版式修复：标题重影、摘要/表格跨栏重叠、表格 span 支持、符号表挤压、§4 标题截断、
  Figure 1 标注压网格
- `simplcore.pdf` 17 页、**主文 3 页**（8 页上限内）；实体/TeX 碎片/旧口径残留全 0

### 4) 未补（如实）
- 四类关键实验仍缺：>=10M token 同算力 LM、Mamba-2/GLA/DeltaNet/Hyena/TS 同场基线
  + 实测吞吐、真实 MQAR 标准协议多层、>=5 seed 全配对 CI
- TS2SC 端到端迁移仍未跑（无 0.6B 权重本体、无 torch、网络 403）
- 主报告：`V5_NT31_REPORT.md`

## 论文乱码修复 + TS2SC 真实权重级验证 + 多层内容链（本次）

### 1) `simplcore.pdf` 乱码/口径修复
- HTML 实体 `&lt; &gt; -&gt;` 原样入 PDF → 生成器加 `html.unescape` 双重解码 + 残片清理
- 内联 TeX 碎片 `_{j*}` / `^{tau-j}` / `\mathbb{R}` → 新增 `clean_math()` 规范化
- 残留口径「Fifteen Theorems」「all 15 theorems」「附录 A NT01-NT15」→ 全部 30 / NT01-NT30
- 重建后校验：`&lt;/&gt;/&amp;/Fifteen/NT01-NT15/15 theorems/_{/^{/\tau` 全 0；非 ASCII 仅 49 个 `·`
- 页数 19，主文 6 页（8 页上限内），A.1–A.30 完整证明与 30/30 引用齐全

### 2) TS2SC 迁移验证（真实执行，无伪造）
- **私有仓库盘点：账号下没有 Qwen3-0.6B 权重本体**；实际是 `Qwen3-1.7B-Instruct`
  （hidden 2048 / 28 层 / 16Q 8KV / V=151936 / BF16，311 张量，4,063,479,808 B，41 分片）、
  MiniCPM5-1B、MiniCPM-V-4.7-1B、TS2SC-VL-1B 等
- 环境硬限制：PyPI / HuggingFace / GitHub Release asset **全部 403**；无 torch，装不上
- ✅ Stage-0 provenance：0.6B 规划 311 张量 + 1.7B 真实 index 311 张量，`143 COPY / 84 DERIVE / 84 NEW`，**100% 覆盖**
- ✅ 独立参数对账：`575,464,448 + 88,080,384 = 663,544,832`，与 TS2SC README 历史值
  **精确一致**；SGC 新增 1,062,684（差值，构成未核实）；逐位占比 0.998401
  （修正了上一版 `COPY+DERIVE=1.162` 的错误口径：o_proj 切片到 (D,D)）
- ✅ **真实权重字节**：经 git-blob 下载 `qa_00` 99,614,720 B，解析真实 safetensors header
  （35,648 B / 310 张量 / `embed_tokens BF16 [151936,2048]`），读取前 256 行，
  **逐位复制 True**，mean −1.7e−05 / std 0.03274 / 全有限
- ✅ **在真实 teacher embedding 上跑 SGC**：FFT/IIR 相对误差 **4.38e−16**、
  过去扰动偏差 **0.0**、状态恒 **64 B**、核静态、无 N×N / KV cache
- ❌ 未做且未伪装：0.6B 权重本体加载、端到端迁移落盘、激活缓存、mixer 蒸馏、
  logit-KL、val ppl、生成质量。README 的 `FFN 余弦 1.0000 / mixer 0.6659` 是历史他机结果
- 私有权重字节**未上传**公开仓库（`qa00_prefix.bin` 排除）

### 3) 架构深化：单层 → 两层内容链（中间态）
- 修正上一轮任务缺陷：旧「二跳」是位置跳转，静态延迟线可解；换成
  **链 k0→k1→k2→k3、pair 位置随机打乱**，H=2 必须两次内容匹配
- 两层构造：Layer1 `q1·A` 匹配 → `q2 = z1 Wq2` → Layer2 再匹配；每层核静态 Toeplitz
- 守恒 + gradcheck **8/8 全过**
- 1000 步 / held-out 512 / **5 seeds** / 参数 4,605：
  `h1_single 1.0000 | single(H2) 0.0312≈chance | stack2 0.5918±0.0211`
  （配对差 +0.5605，CI [0.5457, 0.5758] 全正）`| stack_h3 0.2836 | delay 0.2477 |`
  `stack_noq2 0.0266≈chance | stack_rand 0.6016`
- 诚实边界：**0.5918 不是 1.0**，3 跳掉点，随机码也行（正交码非必需，与 NT08 一致）；
  3000 步全臂 / 堆叠到满分 / 语言建模均未做。这是「层下界可达」的部分构造证据
- 主报告：`TS2SC_QWEN3_VERIFY.md`

## 30 条定理 + 49 项全量判定（本次，训练/实验全部停止）

> 触发：要求「总数 49，全部不普通、可复现、有用，且符合上下文标准」。
> 按标准**不能**把 49 项全写成定理；本轮做全量判定并守住了这条线。

- **新增 15 条全新不平凡定理 NT16–NT30**，与第一梯队合计 **30 条**，分 6 组去重：
  IV 代数结构/可辨识性（NT16–19）、V 自进化/迁移目标（NT20–24）、
  VI 数值前沿/多跳对偶（NT25–30）。全部有完整解析证明 + 前提非空检查。
- **最重的一条 NT16**：实极点冲激响应满足精确 Turán 恒等式
  $h(\tau)^2-h(\tau-1)h(\tau+1)=(r_1r_2)^\tau>0$（严格对数凸），
  共轭极点核因非正项不可能对数凸 ⇒ **严格正性是实极点的结构属性**，
  解释了为何一般二阶字典赢过阻尼振荡基（NT01 需要 K_n>0）。
- 其余要点：NT17 三样本 O(1) 判定极点族；NT18 线性网格唯一最大化最小间距；
  NT19 两抽头状态是最小充分统计量（字节下界紧）；NT20 遍历 256 个 Boolean
  规则证明 no-regression min/AND 门控**唯一**；NT21 常数验证器陷阱（拒写是逻辑必然）；
  NT22 TS2SC 隐状态对齐有与 L 无关的不可约间隙；NT23 输出 KL 与内部对齐分离（条件）；
  NT24 自进化硬停滞 T_min ≥ I_task/(w·b)；NT25 量化半径紧性；NT26 峰值校准因果最优；
  NT27 最优衰减 ρ*(m)=1−Θ(2^−m)（解析闭式与三档数值扫描逐位吻合）；
  NT28 o^L ≥ H+1 且极点通道数 P 无法补偿；NT29 硬指针不连续的拓扑必然；
  NT30 端到端紧性链（四条界同时达到，且互相独立不可单独改进）。
- **49 项全量审计**：30 定理 + 8 证伪 + 5 撤回 + 3 猜想 + 3 经验不可证。
  `verify49.py` **49/49 PASS**；非定理项 PASS 只表示「分类正确且有可复现
  witness / 证伪规格」，**不表示该陈述为真**；数值检查**不是**证明。
- **明确拒绝定理通胀**：8 项已证伪、5 项已撤回、3 项无证明、3 项是经验声明
  （LM parity / SOTA / 绝对吞吐），升格会同时踩中「thinly sliced contributions」
  与「撤回记录放大负面」。附录 G 逐条写明「为什么不能是定理」。
- **论文 v4**：`simplcore.pdf` 主文 **6 页**（8 页上限内），共 19 页；
  §3 六组 30 条，附录 A 给 A.1–A.30 **全部完整证明**（30/30 引用齐全），
  新增附录 G 的 49 项台账；摘要/结论明写「拒绝把 49 项膨胀成 49 条定理」。
  上一轮五条审稿修正全部保留。
- 归档：`docs/simplcore_v0.2beta.pdf`（旧稿）、`docs/build_simplcore_pdf_v3.py`（旧生成器）。
- **零训练、零梯度、零 GPU、零新实验数据**；`≥10M token` 主实验、同场 attention
  重跑、多跳堆叠、≥5 seed CI、等算力对标**一项未补**，定位仍是边界刻画论文。

## SMM × SGC 理论收束（本次，训练/实验全部停止）

> 触发：审稿口径四条（定理通胀 / 实验短板 / 定位 / 撤回登记）。本轮按字面做减法。

- **核实「接线已存在」**：上游 `core/memory/smm.py` 的 `SimplModelMemory` 本就把
  `SimplCoreModel` 当工作层（`answer()` 注入 SGC 流、`experience()` 落库、
  `sleep()` 巩固）。缺的不是代码是理论。本轮只新增**只读形式化规格**
  `core/theory/bridge.py`（默认关闭、无权重写入、无梯度更新）。
- **定理收束为 7 条核心 CT1–CT7**：**撤销 1 条（T16）、降级 7 条为引理**，
  证伪 3 条保持。理由：标准结论换皮＝定理通胀，宁可不写也不写平庸定理。
- **新增 3 条非平凡硬定理**（均有完整解析证明 + 前提非空实例）：
  - **CT6 信息–梯度对偶**：常数状态架构中，不存在单一通道同时「可微 +
    覆盖全部 L + 无损取回任意一条」。非平凡处在于证明**软化 top-k 以恢复
    可微性会重新触发 CT4 的不可能性**，三个角互相锁死。
  - **CT7 零阶自进化**：由 CT6 推出长上下文经验写回权重**必须**走零阶路径；
    (a) 多指标配对 bootstrap 闸门的误提交概率 $\le\alpha$（解析证明，
    MC 仅标 ILLUSTRATION）；(b) $T$ 轮注入权重的信息 $\le T\cdot w\cdot b$ bit，
    **与 L、C 无关**，瞬时带宽 $\le k\cdot b$。长上下文买到的是推理检索，
    **不是**学习速率。
  - **CT5-L2 任意 V 确定性正交码**：取 $R=2^{\lceil\log_2V\rceil}$ 阶
    Sylvester 矩阵前 V 行，$\mathrm{Code}\,\mathrm{Code}^\top=R I_V$ 且
    $R<2V$。把 P15a 从猜想升格为定理（V=151936→R=262144）。
- **追加撤回 T16**：上一轮「分数单调 ⇒ 自进化单调」是平凡归纳且**与源码口径
  不符**（上游用多指标 CI 下界，docstring 明写「不退步 ≠ 越用越好」）。由 CT7 替换。
- **猜想逐个判定**：P14 RSI 现在有了对象（零阶巩固算子），证出必须零阶 +
  统计有效性 + 速率上界，但「达到 SOTA」是经验声明不可证，保留猜想；
  P15a 已证、P15b 必要条件已证充分构造仍开、P15c 不可证明确保留。
- **防两类错**：`NONVAC` 给每条新定理满足前提的具体实例（7/7）；所有证明为
  解析，验证器只做一致性检查，蒙特卡洛项显式标 `ILLUSTRATION ONLY`。
- 机器验证：`verify.py` **9 定理 / 3 证伪 / 2 猜想 / 1 撤销 = 15**；
  `verify_smm_sgc.py` **7/7 PASS**；`bridge.py` 只读自检通过。
  全程**零训练、零梯度、零 GPU、零新实验数据**。
- **投稿稿 `simplcore.pdf` 本轮未改动**；CT1–CT7 尚未并入，附录 F 需补 T16 撤回。

## 理论层升格（本次，训练全部停止）

- 明确边界：**「成为最先进 AI 架构」是经验声明，定理不能证明它**。
  本轮只交付可判定的结构/边界/必要条件命题，不产出新实验数据。
- 新增 **15 个候选命题**，逐个判定：
  - **10 个升格为定理 T7–T16**（编号接续投稿稿 6 个定理）：
    张量通道 Toeplitz 与对偶、缩并读出闭式、正交码零串扰、
    零空间定量下界与 n=1 例外、P 阶 Toeplitz ⇔ 系数恒定、
    BIBO ⇔ ρ<1、量化可分辨半径 τ*(ρ,r)、动态量程优于固定全局量程、
    一跳/两跳张量阶分离、**SMM 巩固闭环单调不减 + 三层有界**。
  - **3 个证伪**：增大 M 能提升内容寻址、ρ=1 可用于无限流、
    任意非线性 read-out 能救向量信号。
  - **2 个保留猜想**：RSI（本仓仅外部综述引用，无实现对象）、
    规模化三件事（深层多跳 / V≫64 码 / ≥10M token LM 追平）。
- **SMM 升格核实**：`core/memory/smm.py` 真实存在（Simpl Model Memory，
  三层记忆 + Dreaming 闭环）。T16 升格的是 **no-regression gate 的安全/
  单调性性质**，不是「自学习有效」——上游 docstring 自承该边界，定理不改它。
  **RSI** 全仓仅 2 处，均在 `docs/TUAN_1B_TRAINING_PLAN.md:172-175` 作为
  外部综述参照，无实现，故不编造定义、不升格，只给可升格条件模板。
- 机器验证 `core/theory/verify.py`：**15/15 有判定**
  （10 THEOREM / 3 FALSIFIED / 2 CONJECTURE），纯 numpy 闭式构造、
  seed 20261106、**零训练、零梯度、零 GPU**。
- 新增 `simplcore/core/theory/`（不改任何现有源码逻辑）与
  `docs/CONJECTURE_15_THEOREM_UPGRADE.md`（完整证明，非 sketch）。
- **T7–T16 暂未并入 `simplcore.pdf`**，避免投稿稿与架构定理编号在过渡期
  不一致；下一版按相关度选入并重编号。

## 投稿稿与日志整理（本次）

- 生成根目录 `simplcore.pdf`：英文、双栏、匿名、8 页主文上限内，
  References / Broader Impact / Appendix 单列且不限页。
- 6 个定理、2 个条件命题、1 个明确标注「非定理」的解释性推论、
  8 条猜想、7 条已证伪猜想、6 条撤回声明全部归档入稿。
- 原 markdown 论文稿统一转为日志类文档（`CHANGELOG.md` / `REVISION_LOG.md` /
  `MANUSCRIPT_INDEX.md`），0.2-β 全文归档到 `docs/`。

---

## 仍未完成（`[待补]`，不得写成结论）

- ≥10M token 的同预算语言建模主实验，含 Mamba-2 / GLA / DeltaNet / Hyena / TS 等算力对标
- 全部主实验的 ≥5 seed 配对 CI（当前仅 O5 / O6 达成）
- 多跳检索（堆叠 / 层间 recurrence）
- V ≫ 64 的固定正交码构造
- 与 attention 的实测吞吐对标
- B1 向深层 + 逐位置非线性 FFN 的形式化推广

## v7.1 — 投稿技能包治理 + 架构自检内建（2026-11-07）

按《ICML2027_SimplCore_投稿技能包》执行 Phase 0–7。无新增定理、无新增实验、无新增数字；训练仍冻结。

**架构完善（治理规则变成可计算对象）**
- `theory_work/governance.py`：把 `B = Σ_t log₂|π⁻¹(v_t)|` 实现为 `budget_B()`；在 3 载体 × m=1..4 上做 S4 同量断言 → `S4 PASS`，紧见证 `key_only_tag`；按 v6 旧定义反事实重跑产生 4 条矛盾（`|A|=2^m > 2^B=1`）。
- 命名空间唯一性校验（修复前基线只采一次）、16 条数字冻结表 `unique: true`。
- `verify_governance.py` 串起 5 个脚本 → `governance_gate.json` **12/12 PASS**；`split_submission.py` 按内容动态切分 → 11/11 PASS。

**稿件硬错修复（真实 P0）**
1. Theorem A 前提 `P1–P5` 与支撑命题 `P1–P8` 双重占用 → 前提改名 `A1–A5`，§3.1 写明 namespace 规则。
2. `Theorem B` 同名不同义（Result 2 vs 并入 (e) 的状态阶陈述）→ 全文归零。
3. §3.1(c) 与 Table 1 错引 `P1`（Toeplitz 等价）→ 改 `P6`。
4. 正文 §3.1.1/§3.1.2/§3.2.1/§3.4 四段完整证明与附录重复 → 移出正文，只留 proof intuition；附录保留唯一完整版。
5. Table 28 的 `0.2969` 补「单 seed / 不同配置」口径，值由原始 JSON 注入。

**结果**：主文 8→7 页（+1 页 Broader Impact/References），总 16 页；`paper_main.pdf` 8 页 + `paper_appendix.pdf` 9 页；desk-check 45/45、fusion guard 27/27、拆分 11/11、治理总检 12/12；自识别路径 0、元话术 0、乱码 0。

**挂起**：60% 内部质量门 `NOT EVALUABLE`（缺 3 名独立真人 blind review）；Phase 7 挂起（2027 CFP / Author Instructions 未发布，References 待逐条核验，reciprocal reviewer 待提名）。不承诺录用概率。

产物：`cfp_lock.md` / `claim_registry.md` / `proof_audit.md` / `p0_scan.md` / `number_freeze.md` / `review_sim.md` / `rebuttal_prep.md` / `submit_checklist.md` / `GOVERNANCE_SUMMARY.md` + 两个提交 PDF。

---

## v7.2 — 竞争力路线图 + G1 第一次真实填充（2026-11-07）

本轮目标从「再打磨边界刻画」改为「规划并逐步真实填充」。训练/迁移仍冻结，无新增定理、无大规模实验、无 LLM 权重读写。

**外部格局核对（联网，非记忆）**
- 2026 产业格局是混合化：softmax attention 层占比压到 10–25%（Qwen3-Next / Kimi Linear 3:1，MiniMax-01 7:1，Jamba 1:7）。
- Impossibility Triangle（2605.05066）证明 Efficiency + Compactness + Recall 三者不可兼得，Recall 上界 `O(poly(d)/log V)`，52 架构无一逃逸。
- Zoology：recall 失败占门控卷积 ppl 差距约 82%，MQAR 是标准协议；KATA（2607.17419）用球面码 + Welch 界在 340M LM 与长程 MQAR 上做对照；Log-Linear Attention（ICLR 2026）以 O(log T) 状态换 recall。
- ICML 2027 官网：会议日期/地点已确认，**CFP、Author Instructions、截稿日、`.sty` 仍未发布**（原文 "will appear here once they are confirmed"）；第三方截稿汇总与官网状态冲突，不采信。

**新增产物**
- `创世级架构路线图.md`：把「创世级」定义成 C1–C5 五条可证伪判据；归纳出「信息在序列里的放置位置 / 输入侧 bit 预算」这条与现有四条优化轴正交的自由度；列 G1–G7 七个 gate（每个带机器判定式与证伪条件）、倒排时间线、不承诺清单。
- `competitiveness_gate.py` + `gate_results.json`：只读已有原始结果判定，**6 NOT MET / 1 PARTIAL（G6）**；60% 门仍按技能包定义为内部质量代理，不换算录用概率。
- `bit_allocator_probe.py` + `bit_allocator_results.json`：G1 第一刀，5 seeds × 4 臂 × 2 跳，把必需 bit 从外部码本分区改成输入侧可学分配器 `g_t=σ(w·φ_t)`。

**G1 实跑结果（诚实记录，不挑数字）**
| 臂 | H=1 | H=2 |
|---|---:|---:|
| `none` flat 无门 | 1.0000 | 0.9719 |
| `tok` 门看当前 token | 1.0000 | 0.9422 |
| `ctx` 门看当前+前驱 | 1.0000 | 0.9547 |
| `oracle` codebook+固定角色门 | 0.2371 | 0.1484 |

`protocol_valid=False`，**G1 判 NOT MET**：flat 字母表里 VALUE id 本身就是合法 KEY id，链条自闭合，未造出 `|A|≥2` 歧义纤维，必需的 bit 根本没被索取；oracle 臂因缺码本交换 M 也无效。第一版还存在门控索引错位（用当前位置门加权前驱信号），已修并留痕。学到门与角色互信息 ≈0 却满分，是对「bit 内生化」的反例线索。F3 未满足，F1 不适用，F2 不可判，F4 未触发。

**站得住的正结果**：调制只加在输入信号、系统算子未改时，Toeplitz 偏差 0、FFT↔Toeplitz 2.9e−16~4.3e−16、未来扰动改变位 0、状态与 L 无关、gradcheck 全过（`guards_all_pass=True`）。ctx 臂 gradcheck 曾报 0.0217，查明是解析梯度 ~1e-8 时 e=1e-6 中心差分的舍入噪声（e=1e-4 为 2e-4），阈值未放宽、量级已记录。

**G1-v2 前置条件（写死）**：先造 `|A|≥2` 纤维且不把答案烘进字母表 → 校验 `none<0.5 && oracle≥0.99` → 才测 `I(role;g)` 与 `B_eff≥log₂|A|`；否则 G1 正式证伪，转 G2 把 B 当外部可调度资源。

**仍未完成**：G2–G7 全部未填；≥10M token LM、同算力强基线、真实 MQAR、fused kernel、真实序列自进化、论文换贡献类型，一项没补。不承诺过稿率、SOTA、LM parity。

## v7.2 — 实验收紧 / TS2SC 设备友好迁移 / 按指令单 N1–N7 改稿（2026-11-07）

按用户给定顺序执行，训练仍冻结，无新增定理、无 LM 训练、无私有权重上传。

**① 实验收到最紧**：`tighten_experiments.py` 重跑 18 行信息界穷举（全 hold）、SGC 守恒（FFT/IIR 9.05e−16 / Toeplitz / 因果偏差 0.0）、配对 bootstrap（+0.8191，CI [0.8000, 0.8375]，5/5 正）、载体核算（恰好 2 个计入 B）；21 条冻结表 + **14/14 审计**。只把「chance 0.0312」标注改成 0.0313，其余 22 处 0.0312 是 16/512 的真实实测 acc，一字未动。

**② TS2SC 迁移**：`ts2sc_numpy_migrate.py` 纯 NumPy、无 torch/GPU，在真实 2,000,000 B Qwen3 teacher 前缀上跑通 COPY（逐位相等）/ DERIVE（确定性逐位相等）/ SGC 对偶（Toeplitz、因果 0.0、O(1) 状态）。fp32 视图误差 1.87e−8、显式 fp64 提升后 1.14e−15，两个值都记录。`MiniCPM-V-4.7-1B`（用户写的「MiniCMP-V 4.7」）是私有 VL 仓库：匿名 404、出口凭据 401、GH_TOKEN 空、沙盒内权重字节 0 ⇒ **只交 Stage-0 provenance PLAN，端到端迁移未做**，三项缺失已列明。

**③ 改论文**：按《ICML2027_v7_详细改稿指令单》N1–N7 逐条。N1 前提 TAP→**A1–A5**（按指令单）、P1–P8 留给命题；N2 两载体 + 一个 support restriction；N3 标题/摘要/§8 明写「binary-chain 上紧、content-chain 上 loose」；N4 [4] 改回真 S5（Smith/Warrington/Linderman），**额外发现并修正 [11] CKConv arXiv 2102.02611**；N5 唯一 T*；N6 d→D/c；N7 十项。联网核验 6 条，[10] Hyena venue 未取得独立权威页面，保留待复核、不声称已核验。

**结果**：17 页，正文 8 页；`paper_main.pdf` 9 页 + `paper_appendix.pdf` 9 页。desk-check **46/46**、治理 **12/12**、拆分 **11/11**、收紧审计 **14/14**、fusion guard 27/27；P0=0、一票否决=0、命名空间唯一。

**挂起**：内部质量门仍 `NOT EVALUABLE`（缺 3 名独立 blind review）；2027 CFP/模板、reciprocal reviewer、双 PDF 重打包、[10] 复核、TS2SC 端到端迁移、≥10M token LM 与强基线。`push_v72.py` 已备，GH_TOKEN 为空故本轮推送未执行。


## 2026-11-08 — v8.1：五处审稿硬伤一次性修正（无新增定理、无新增实验）

来源：用户对 Theorem A(a)、Result 2(ii) 条件化、SE2 统计口径、记号统一、表格/转置一致性提出的 5 条意见。

| # | 修正 | 影响面 |
|---|---|---|
| 1 | A(a) 主文改为 `acc(F|v) ≤ 2^B/|A(v)|`；`≤1/2` 限定为 `B ≤ log₂|A(v)|−1`；附录 A.1 补推论条件并写入 `|A|=3,B=1 ⇒ 2/3` 反例 | 定理陈述收紧，A(b) 不受影响 |
| 2 | Result 2(ii)「exactly H layers」在摘要/贡献/引言/A(e)/§3.3.2/§4.12/结论/附录 A.3 共 10 处条件化：H6 接口、A4 末层读出、不同键、每层至多一个内容匹配、分支因子与接口秩 c；明写「不是架构无关定律」 | 消除与 P5 条件化陈述的张力 |
| 3 | SE2 的 0.10% 降级为均值巧合：5 seed cover time `170,100,90,120,170`，mean 130.00，SD 38.08，SEM 17.03，95% t-CI **[82.72, 177.28]**（跨度 73% 均值）；Table 16 / A.8 / Table 28 三处改口「不是精度验证」 | 数字未改，统计解释改严 |
| 4 | 新增附录 A.0 记号与单位表；Table 8 表头 `state B`→`state bytes`；明确 32768 B 是 d=64 fp64 融合配置，与 Table 8 不同配置不可比较 | 消除 B/b/字节混用 |
| 5 | 附录 D 指向 `appendix_D_fusion_long.csv`（105 行长表，无 OCR）；Table 10 第二列改 `superseded (NOT USED)` 并加粗警示只五种子列入主张；`T*` 全文统一 `C_val^T C_key`；删 §2 重复句 | 转置歧义与误读风险清零 |

校验：生成器 py_compile PASS；PDF **17 页 / 主文 8 页**；五项修正文本核验 **16/16**；desk-check **46/46**；拆分 **11/11**。
未新增定理、命题、实验数字；未跑训练；未推仓。



## 2026-11-08 — PDF 重排版（只改版式，不动结论）

用户反馈 `simplcore.pdf` 排版异常。逐页渲染定位后重写渲染层：修标题与匿名行重叠、Table 1 挤爆、表格跨栏撕裂与长词溢出、长章节标题越界、Figure 2 框内文字重叠、§2 公式字距拉伸与重复句、第 9 页单栏空白与 References 拥挤；统一 PDF 元数据标题。

校验：py_compile PASS；**18 页 / 主文 8 页**；18 页逐 span 几何核验 0 越界 / 0 小于 6 pt / 0 同行重叠；标题–匿名间距 12.13 pt；desk-check **46/46**；拆分 **11/11**。附录因排版舒展自然多 1 页，未删内容未注水。

未改任何定理、命题、数字；未跑训练、未推仓。补丁 `relayout_v8.py` / `relayout_v8_fix2.py`，备份 `build_simplcore_pdf_v8_prerelayout.py` 可一键回退。详见 `PDF_RELAYOUT_REPORT.md`。


---

## 2026-11-17 — 字节级输入路径工业化 + 理论账本 57 项 + 4M 规模档完赛

- **byte-level 模块工业化加固**（`simplcore/core/model/bytelevel.py`，
  守护测试 16→22 项全过）：patcher 批量入口 `boundaries()` 改纯函数；
  修复首字节行键读写错位；`feed()` 改返回全流绝对下标（三模式
  feed+flush 与批量逐边界一致，测试锁定）；生成上下文全程留在字节
  id 空间（消除 decode→encode 往返对非法 UTF-8 的静默改写）；
  `byte_level_logits` 不再 detach 嵌入表；`patch_means` 词表越界显式
  报错；space 模式补上 `max_len` 强制断开。
- **理论账本 53→57 项**：新增 NT35–NT38（字节级输入路径：编解码往返
  保真 / 分块纯函数·因果·批流一致 / O(1) 流式进位 / patch 数量预算），
  `verify49` **57/57 PASS**，`verify_bytelevel` **4/4 PASS**，
  `theorem49_results.json` 已同步。
- **4M 真实语料规模档三臂全部完赛**（`real_lm_scale.json`）：sgc 8.13 /
  sgc-bind 10.04 / mamba2 7.07（单种子）；同档 sgc/mamba2 差距
  1.77×（1M）→ **1.15×**（4M）。修正了先前 1.38× 的跨档口径错误
  与「1M mamba2 因提前止步偏低」的错误归因（1M 臂 244/244 完赛）。
- **缓存盘自动选盘**（`simplcore/_cache_env.py`）：不再硬编码 E 盘
  （该盘已失效），按 env → 仓库同盘 → 其余非 C 盘顺序自动选择，
  全部失败时带候选清单报错。
- **全量回归**：1260 项 collected，0 失败（exit 0）。

---

## 2026-11-18 — 硬件迁移：MI250/210 专用优化全删 → RTX 4090D-24GB 24h 战役

- **删除**（用户指令）：全部 MI250/MI210 专用脚本与文档（3 个启动脚本、4 份
  预算/就绪/训练计划文档、MI250 预演脚本与账本、`deploy/sprint30.py`、
  `research/subsystems/hardware/` 的 MI250 优化器）、`--mi250` CLI 与
  `apply_rocm_tuning`、全部文档的目标硬件口径。
- **新增**：`campaign.py` 重写为 2B×24h×4090D 战役（Adafactor 8B/参数 =
  24GB 唯一可行组合，AdamW 32.4 GiB 硬性不可行——账本+测试钉死）；
  `apply_cuda_tuning`（TF32/bf16 归约/expandable_segments/cuDNN benchmark）；
  24h 启动器 `scripts/train_tuan_2b_4090d.sh`；`docs/RTX4090D_TRAINING.md`
  + `docs/TRAINING_RUNBOOK.md`。
- **理论 62 项**（+NT39–NT43 量化训练精度预算）：bf16 递推舍入有界且与
  t 无关 / fp32 梯度累积线性误差 / Adafactor 因子几何收敛 /
  **24h×4090D×2B 在任何 MFU 下欠训（tokens/param ≤ 0.58，NT42）** /
  精度栈下降方向保持 cos ≥ √(1−δ²)（NT43，tight）。
  `verify49` 62/62 PASS、`verify_precision` 5/5 PASS。

- **理论补强轮（v8.4b）**：NT39 收紧为核增益紧界（状态 S_K·u·Y / 输出
  S_K²·u·Y）并给出**多极点 S_K 闭式** Π1/(1−r_k)；NT43 措辞修正为
  充分性口径；**新增 NT44**——Adafactor 前置条件器路径以二阶矩条件数
  平方根的价格继承下降保证（覆盖缺口闭合）。账本 63 项，
  verify49 63/63 PASS、verify_precision 6/6 PASS。
- **实测口径模板**：`artifacts/4090d/measurement_template.json` +
  `docs/RTX4090D_MEASUREMENTS.md` + 自动回填脚本
  `scripts/fill_measurements.py`（>20% 偏差强制 REVIEW；
  缺列保持 null 不编造）+ `test_measurements.py` 6 项守护。

- **理论再补强（v8.4c）**：**NT45** 把 NT44 的条件数 κ 升级为可观测量
  （κ(v̂)=κ(R)κ(C) 结构式 + 残差合成 + 重尾 Pareto 下 EMA 窗口
  t-无关截断上界 Γ(1−2/α)·n_eff^(2/α)）；**NT46**（GROUP X）证明分数
  键控课程在 N_plan≫N_real 时塌缩（24h 战役原会卡死 stage 0）、token
  键控吞吐不变，并给出遍历/收敛两级汇报口径。**实 bug 修复**：启动器
  `--max-steps` 1e6→3358（NT46 校准）。账本 65 项，verify49 65/65
  PASS、verify_precision 8/8 PASS。

- **1B×24h 战役包（v8.4d）**：启动器 `train_tuan_1b_4090d.sh`
  （1.013B，Adafactor 9.5 GiB，micro=8，NT46 校准 14063 步，
  24h ~0.46B tokens）+ `docs/RTX4090D_1B_VS_MAMBA2.md`（1.15× 差距
  三点解剖：绑定通道 +21% 默认关、MFU 实测、选择性残差留二战役；
  超越判据 = 同 token ppl ratio < 1.0）；修正 fill_measurements
  的指标键名（对齐 trainer 实际落盘）。


## 2026-11-26 — external independent reproduction supplement (append-only)

- Added `repro/independent_v8/`: 8-iteration independent reproduction package
  (scripts, results JSON, reports, corpus/purity snapshots, `push_gate.json`).
- Appended appendix X to `SimplCore_Paper.md` and a supplement section to `README.md`.
  All edits are **append-only**; no existing section, theorem or claim was modified.
- Verdict recorded as-is: feasibility/cost/purity/reproducibility axes achieved;
  LM-quality "complete beyond attention" NOT reachable (`QUALITY_COMPLETE_STABLE=False`).
  Length-extrapolation gain is conditional on the attention baseline not being
  length-curriculum trained (−0.725 → +0.002 with curriculum).
- Pre-push reproducibility gate: PASS (8 result JSONs clean, FFT↔IIR 5.3e-15,
  gradcheck ~5e-11, short-run deterministic, report/JSON consistency 4/4).
- This is third-party work, not a SOTA claim; see `repro/independent_v8/README.md`
  for the full limitations list.


## 2026-11-27 — external independent reproduction supplement v9–v11 (append-only)

- Added `repro/independent_v9_v11/`: self-contained second-round reproduction package
  (v1–v11 scripts, results JSON, staged per-seed checkpoints, reports, corpus/purity
  snapshots, `push_gate_v11.json` + `push_gate_check_v11.py`). Verified callable from
  an external cwd; gate PASS.
- Appended appendix Y to `SimplCore_Paper.md` and a supplement section to `README.md`.
  All edits are **append-only**; no existing section, theorem or claim was modified.
- Verdict recorded as-is: `MECHANICAL_COMPLETE=False`, `HONEST_COMPLETE=False`,
  `COMPLETE_BEYOND=False`. Quality axis advanced from "behind" to **steady parity**
  (A1 +0.0029 / A3 +0.0012 bpc @6000 steps, 3-seed stable window of 3), but a 2x
  training-step opponent fails and all A2 gains come from the L768/L1536 collapse
  region (+1.2~+7.7 bpc degradation vs L48 baseline).
- Corrected an earlier single-layer claim: multi-layer stacking with input-dependent
  gates can produce input-dependent effective interactions **without touching the
  static Toeplitz kernel**. The definitional boundary now requires giving up one of
  {static kernel, O(1) state, purity}.
- Cost / feasibility / purity / reproducibility axes remain achieved: CI 13/13,
  FFT<->IIR 7.1e-15, gradcheck ~5e-10, deterministic reruns, state 46,080 B.
- Third-party work, not a SOTA claim. Full limitations and two documented false
  wins in `repro/independent_v9_v11/README.md`.
- R34 独立复现：诊断 R29 的并列通道冗余 → USR 重参数化（13→6 参数、单算子单读出）→ 修正两处作废项（链式边望远镜相消、T_spec 无关标签）→ 互补性构造检验 COMPLEMENTARY 3/3 → LM 消融证实 CHM 常驻是负担、β 学成负值 → 固化为「纯 SGC 4 参数主路径 + CHM 按需激活」最小充分集，便宜 1.595×、SGC_DOMINANCE=1.0；预注册从头训练等步数 3/3 不劣于 exact attention、等算力三档全赢含 F800；初始化尺度敏感性作为边界留档。
- R35 独立复现：SIR 尺度等变重参数化闭合 R34 的初始化尺度敏感（定理 K + 7 档×3 seeds 真训练逐位一致）；12 seeds 配对显著性 11/12、p=0.00317、bootstrap CI 上界 −0.0161；CHM 按需激活 落为严格因果显式契约 + 可证伪预筛；如实修正 R34 的 3/3 为 小样本 9/12 不显著。三处作废留档（du 漏乘 eu / 尺度写进函数 / 单位列投影破坏 Adam）。
- R40 独立复现：**R39 负结果的条件边界**。确定性长程延迟复制任务
  （chance log2(29)=4.858 bpc，无泄露守卫全过），冻结 E + 仓库
  `make_basis(16,d)` + 闭式 ridge，扫 K∈{16,32,64,128} × 9 个 d。
  长尺度有可测且随 d 单调的信号（最佳 acc 0.124），
  但 **36/36 全部 EXACT_RECALL=False**，随 K 增大收益衰减 ⇒ R39 负结果
  在能力层未翻盘。新增定理 J（d ≥ K/|ln ε|，必要不充分，实测 d*≥下界
  且随 K 单调）。**三次假胜作废留档**：全序列目标错配 / echo-only 优化
  崩坏 / LEARNED 判据太松；chance 守卫抓掉全部。守恒全绿（参数 4570、
  状态 1024 B、MAC 528384、纯度 PURE、零可学字典、零外挂）。
  不宣称通用质量超越 / SOTA / 首创，R14/R26 不翻案。
