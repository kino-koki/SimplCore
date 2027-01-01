# -*- coding: utf-8 -*-
"""补充块：键 = 节号（= PAGES 的 0-based 下标，封面占 0）。
只放正文尚未写到的材料，避免重复灌水：
子包逐项、CT7、0.1-α 归档编号、命名降调全表、SIR 公式、
16 内核与 9 项验收、SimplUnity 组件、效率轴原话等。
"""
EXTRA = {}

EXTRA[2] = [
    dict(t="sub", s="docs/SGC_CORE.md 里核内还写了什么"),
    dict(t="p", s="核的完整文档把十件事分开记：振荡基字典、FFT↔IIR 对偶、内容门控、局部路径、四层闸门、流式状态、误差与重同步、长度无关性、路由分组、与 selective SSM 的边界。其中<strong>四层闸门 L1–L4</strong> 结构完整、可消融、流式 == 整段，是「不猜错」这条契约在 mixer 内部的落点。"),
    dict(t="p", s="<strong>numerical_stability.py</strong> 给出含 ρ/θ/L 显式依赖的二阶 IIR 误差界、误差感知基网格，以及由误差预算反解的 <strong>resync_period</strong>（多久该把状态重新同步一次）。fp32 实测 <4e−5 只适用于 L≲512，超出后按这个周期重同步。同步的是状态数值，不是规则——系数仍冻结，Toeplitz 与双形式等价不动。"),
    dict(t="p", s="流式侧还有 checkpoint_stream / restore_stream 持久化，与 L 无关；无词表模式（字符 / 字节 / BPE 可插拔）与 HF 权重迁移桥（只搬 embedding / FFN / norms）也都接在这条数据流上，不引入位置表。"),
]

EXTRA[4] = [
    dict(t="sub", s="把「非注意力」变成可执行断言"),
    dict(t="p", s="eval/claims_audit.py 把 docs/THEORETICAL_EDGE.md 的每条机制层主张变成 <strong>34 项断言</strong>，由 test_claims_audit.py 守护；eval/mathproof.py 另有 13 项符号 + fp64 数值证明。0.1-α 非沙箱环境复核 <strong>1110 通过 / 6 环境跳过 / 0 失败（504 s）</strong>，跳过项是融合热路径未编译与慢探针环境开关。"),
    dict(t="p", s="对照臂要显式写 purity: allow-attention-reference 才允许出现参考实现，其余路径一律拦下。后端侧的一致性跑批器还带<strong>负向变异测试</strong>：故意注入一个已知缺陷，检查器必须抓到，否则说明检查器本身坏了——守卫也要被守卫。"),
    dict(t="table", head=["0.1-α 命名降调（旧名 → 新名）", "实际是什么"],
         rows=[["native_intelligence.py → conditions_ledger.py", "五项智能条件的可执行断言 + 规模阈值账本"],
               ["bio_computation.py → bio_enhance.py", "生物启发的训练增强（混合计算耦合 + 代谢预算）"],
               ["eval/theory.py → eval/claims_audit.py", "把文档主张变成可运行断言的主张审计器"],
               ["DeepReasoner → IterativeRefiner", "迭代式文本精化循环 + 早停"],
               ["NonlinearThinker → LatentRefiner", "latent 迭代精化 + ACT 停止头"],
               ["ThinkAccelerator → AdaptiveDepth", "逐 token 自适应计算深度"],
               ["DreamingLoop → ReflectionLoop", "离线反思巩固循环（HARVEST→…→VERIFY）"]],
         cap="表 4-2　旧名全保留为兼容别名，pickle 与历史脚本不受影响；dream/ 目录名与 mathproof.py、purity.py 不改名"),
]

EXTRA[6] = [
    dict(t="sub", s="四层各自管什么，落在哪个文件"),
    dict(t="table", head=["层", "管的问题", "落在哪儿"],
         rows=[["L1 选择门", "这一段值不值得看", "arch/gates.py"],
               ["L2 证据门", "有没有证据支持", "arch/grounding.py"],
               ["L3 不确定门", "模型自己确不确定", "arch/gates.py"],
               ["L4 拒答头", "要不要直接回「不答」", "arch/abstain.py，Linear(dim→1) 标量头"]],
         cap="表 6-2　四层都与流式状态共用，不新增随长度增长的缓存"),
    dict(t="p", s="PointerHead（≈2·dim² 参数、与 N 无关）与 L4 拒答头是两件事：前者决定「去哪几处取」，后者决定「这题要不要答」。多模态前缀、物理门、JitRL 的 bias_fn 都从 generate(logit_bias_fn=…) 这一个一等入口接入，不另开旁路。"),
]

EXTRA[8] = [
    dict(t="sub", s="CT7 三条自进化前提，与 0.1-α 归档编号"),
    dict(t="p", s="融合理论里 CT7 写得很克制：<strong>(a)</strong> 登记是零阶的（不能让梯度穿过检索）；<strong>(b)</strong> T 轮注入权重的信息 ≤ T·w·b bit，与 L、C 无关，瞬时带宽 ≤ k·b；<strong>(c)</strong> 「改进」最初并未被证明。SE2 在有限过程内把 (c) 证成单调改进与闭式覆盖时间，(b) 的上界一毫未动，(a) 由正交部分等距按构造满足。"),
    dict(t="p", s="0.1-α 原稿逐字节归档在 docs/SimplCore_Paper_v0.1alpha.md：<strong>定理 1–4 / 命题 5–7 / §7 分轴等效参数推测</strong>，以及旧章节号。0.2-β 主稿改为四条核心结果 A / B / C / E 与 [R]/[E]/[A]/[C] 四级证据分级，两套编号靠归档版对照，不互相覆盖。"),
    dict(t="p", s="docs/ 侧还有逐模块索引 MODULES.md、总体设计 ARCHITECTURE.md、字节级主路径 BYTELEVEL.md、真实架构优势 THEORETICAL_EDGE.md、证据链 EVIDENCE_CHAIN.md、绑定记忆 BINDING_MEMORY_MIXER.md、投稿条件 CONDITIONS_LEDGER.md，以及 SimplUnity 必读文档 SIMPLUNITY.md。"),
]

EXTRA[9] = [
    dict(t="sub", s="dialogue/ 与 training/ 子包逐项"),
    dict(t="table", head=["子包", "文件 / 职责"],
         rows=[["dialogue/", "chat · dialogue_runtime · dialogue_eval · reasoning（迭代精化与 tool 钩子）"],
               ["training/", "data/ · train/ · trainer · phase1_train · sft · gate2 · envlearn"],
               ["eval/", "eval · probes · scaling · longctx_eval · theory · mathproof · paper_audit"],
               ["backend/", "backend_contract · backend_bridge · conformance_runner"],
               ["deploy/", "campaign（硬停闸门 + 显存账本） · deploy_budget"],
               ["lab/", "jitrl · pilot · conditions_ledger（core 不得反向依赖）"]],
         cap="表 9-2　与第 1 节八个子包合起来就是完整目录树"),
    dict(t="p", s="训练吞吐侧 scripts/bench_train_throughput.py 记 tokens/s 稳态中位数 + p90、fp32/bf16 对照、序列长度缩放健康检查（超线性即提示有 O(L²) 隐患混入）、显存峰值单列。世界模型探针 eval/world_probe.py 用 fp64 闭式岭回归从 O(1) 递推状态读 t+Δ 未来 token 桶，三基线对照，lift>0 才支持「状态携带可预测未来」的弱主张。"),
]

EXTRA[14] = [
    dict(t="sub", s="A1–A5 逐条展开"),
    dict(t="steps", items=[
         "A1 键互不相同：否则同一 key 可对应多个值，兼容答案集的定义要重写。",
         "A2 绑定紧挨着出现：键与值之间不留其他可能形成新绑定的空隙。",
         "A3 只有一个外部提问：多个提问会引入额外查询位，B 的口径要跟着变。",
         "A4 答案从最后一层读出：中途读出等于允许更多状态参与，前提不同。",
         "A5 机器是确定性的：随机化机器可以用采样撞对，逐情形最坏保证不成立。",
     ]),
    dict(t="p", s="<strong>分布无关</strong>指不靠「多数情况下答案碰巧是那个」取巧，是逐情形的最坏保证；<strong>深度无关</strong>指证明里压根没出现层数、状态阶、ρ、θ、学习率。任何叠在这串输入之上的改动，都改不了「输入函数相同」这件事。"),
]

EXTRA[17] = [
    dict(t="sub", s="SIR 的写法"),
    dict(t="code", lang="重参数化", s="原写法： W（每列自带音量）\nSIR：    W = u · diag(v) · Ŵ ，  Ŵ 每列单位长度\n任给 W 都能拆出 (u, v, Ŵ) ⇒ 表达力不变（双向构造）\nu ← u + c ， v_j ← v_j − c  ⇒ 乘积不变 ⇒ 函数不变\n中间矩阵的单位列约束是写法自带的，不靠软惩罚维持"),
    dict(t="p", s="七个初始化尺度 × 三个随机起点，训练轨迹逐位一致。这条性质是纯代数的，不依赖任何质量对照的显著性：同一函数类、同一梯度，因此同一优化轨迹。它解释的是「为什么以前看起来像 seed 玄学」，而不是「换写法质量更高」。"),
]

EXTRA[18] = [
    dict(t="sub", s="硬门槛与三层判定"),
    dict(t="p", s="三十六格扫描的硬门槛是「精确召回 ≥0.90」，不是「比瞎猜高一点」。取 ε=1/2 时下界化为 1.4427×K；长尺度首个越过瞎猜基线的 d 分别是 32 / 128 / 512 / >4096，全部不低于下界且随延迟单调变长，但延迟 128 时最好准确率只剩 0.048。"),
    dict(t="table", head=["层", "判定", "意思"],
         rows=[["信号层", "条件性成立", "调长衰减确实听见了回声"],
               ["能力层", "36/36 否定", "说不出第三声喊的是哪个字"],
               ["质量层", "未宣称", "不推到语言模型、困惑度、吞吐"]],
         cap="表 18-2　三层分开判，不互相顶替"),
]

EXTRA[19] = [
    dict(t="sub", s="主协议的三条判据先写死"),
    dict(t="p", s="比什么、多少算赢、跑几个随机起点，都在开跑前定好；任何准确率都得和「随机蒙」的基线摆在一起；还要故意改后一个字，看此前所有中间结果有没有跟着变。主协议把<strong>错误答案 = 0</strong> 作为硬门槛，而不是把准确率最大化。"),
    dict(t="p", s="弃答率与准确率是一对不可同时最大化的量：想多答就得放宽「候选值唯一」这条规则，而一旦放宽，错答恒为 0 的证明就不成立。所以规则不是可调阈值的工程 trick，是契约本身——这正是「分数更高不等于系统更好」在这套架构里的具体形状。"),
]

EXTRA[23] = [
    dict(t="sub", s="16 内核契约与 9 项一致性验收"),
    dict(t="p", s="自研 CUDA·HIP/C++ 后端的算子契约是 <strong>16 个内核 + 逐位一致性硬检查</strong>；fp32 CPU 参考后端（csrc/sc_ref_backend.c）已可执行 9 项验收，生产 HIP 后端待移植。BackendAdapter 接口把这 9 项串成跑批器，并用负向变异测试证明每项检查真能抓缺陷；纯算子重组模型与原生模型三重等价，契约完备性已证。"),
    dict(t="p", s="深度折叠那支还有三处口径要带：固定跑满 64 轮时浮点运算是参照的 21.3 倍，并不便宜，只有自适应平均约三轮才同量级，且知识容量不随轮数增长；折叠版与真实 64 轮在 1–128 轮、40 次试验上差 <10⁻¹⁰；噪声下闭式与逐步不等价，因此等价性只在限定算术电路里成立。"),
]

EXTRA[25] = [
    dict(t="sub", s="效率轴原话：engineering trade-off"),
    dict(t="p", s="0.1-α 独立复现的实测定位写得很直白：逐字精确指向是 O(1) 状态的<strong>结构性劣势、信息论上限，不是调参问题</strong>（SGC 0.398 vs attention 1.000 vs chance 0.125，甚至低于局部卷积 0.427）；聚合任务未复现通过率优势（0.875 vs 0.938）；SGC 的赢面在效率轴——常驻状态 <strong>36,868 B 恒定</strong> vs 1M KV ~120 GiB，训练缩放斜率 <strong>1.09 vs 2.35</strong>，流式零泄漏。"),
    dict(t="p", s="架构响应已落地：精确引用走 memory/sidecar.py 三层旁路，O(1) 状态被定位为<strong>选择性寻址器</strong>。所以「轻」和「不记名字」不是两个待办，是同一张纸的两面；把正面买下来，背面就一并签收。"),
]

EXTRA[26] = [
    dict(t="sub", s="SimplUnity：冻结主干 + 路由 + 多专家"),
    dict(t="p", s="<strong>SimplUnity（simplcore/unity/）</strong> 是模块化那一层的名字，必读文档 docs/SIMPLUNITY.md 写全了八组件、ExpertRouter 的 top-k / load-balancing / z-loss 数学、index_add 梯度工程、GATE-3 无回归门、WeightBudget 三层账、五场景使用指南与端到端 API。ModuleBundle 用 base_fingerprint 做专家级拆分与跨主干拼接，UnitySelfEvolution(num_workers=N) 后台并行训候选，ExperienceLoader 把域经验转 next-token batch，UnityModel.generate() 走 O(1) 流式 prefill + MoE 路由采样。"),
    dict(t="p", s="还有几处独立的机制层证据：scripts/bench_train_throughput.py 记 tokens/s 稳态中位数 + p90 与序列长度缩放健康检查；docs/EDGE_TRAINING_REPORT.md 的端侧 2 GB 实证里 O(1) 状态字节全程恒定（定理 3 的工程级证据）；docs/REF_BACKEND.md 收 16-op 的 fp32 CPU 参考后端验收。它们都不引入注意力，也不随长度增长。"),
]
