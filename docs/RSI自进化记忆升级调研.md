# RSI 自进化记忆升级调研：从自改进 Agent 论文到 SMM 码本的可迁移边界

## 摘要

结论先行：截至2026年12月，公开文献中没有任何系统实现严格意义的 RSI（可证明、可持续加速的自我改进）。最接近的实证工作（DGM、HGM、Gödel Agent、STOP）都是在“外层基础模型冻结、只改 scaffold/代码/提示”的 bounded 闭环里做经验性择优：DGM 把 SWE-bench 从 20.0% 提到 50.0%、Polyglot 从 14.2% 提到 30.7%，且作者明说“证明多数改动净有益在实践中不可能”[1]；STOP 原文自陈“language models themselves are not altered, this is not full recursive self-improvement”[4]。2026年的反面证据更关键：HarnessDev 显示自改 harness 在可见反馈上涨、到 held-out 任务只部分迁移且跨模型迁移弱[17]；S³Gym 显示“自我判断质量与后续收益弱相关”，原始轨迹记忆与摘要记忆各有优势、换环境即可能失效[18]。

对 SimplCore SMM 的判定是：S 初值全零、未调 observe() 贡献严格为零、仓库自登记“不是自发自进化”，这恰恰是**安全默认值**而非缺陷。真正可迁移到“O(1) 主干 + 系统层按需通道（key→value 冷存 + 触发门 + 弃答契约）”的，是 MemGPT 式分层分页、AWM 式工作流归纳注入、Reflexion/ExpeL 式经验缓冲与反思文本、回放+正则式抗遗忘、以及可证伪的门控校准——这些都能在 O(1) 状态外、以确定性代码本地验收。需要 LLM 改写自身权重/代码、开放世界环境或外部奖励模型的（SEAL、Self-Rewarding、ADAS、DGM/HGM/Gödel Agent、Voyager 的开放世界部分），对 SMM 不适用或超出范围。

建议的升级顺序是：先验闸门与弃答审计 → 经验冷存的写入/淘汰/回放策略 → 工作流（可复用轨迹）归纳 → 门控的离线校准与漂移检测 → 版本化码本与回滚。每一步都写清验收判据与“它为什么仍不是 RSI”。把 SMM 包装成 RSI 既不符合证据，也会主动引入奖励作弊与不可回滚风险（见第十章）。

## 一、RSI 的定义、理论边界与判定标尺

RSI 的严格定义要求“改进机制本身也被改进”，而不仅是任务表现变好；按这把尺子，当前所有实证系统都停在前两层。Yampolskiy 2015年的奠基综述把 RSI 定义为能递归改进自身的软件，系统区分自修改（self-modification）、自改进（self-improvement）与递归自改进，并专门分析“限制递归自改进的计算极限”、提出 RSI Convergence Theory 讨论收敛行为与安全性[2]。其不可行性论证的骨架是：对任意候选自我版本“是否更好”的判定，一般不可被总可计算的函数完成（等价于 Rice 定理/停机问题），因此“无限、可证明的加速”在形式上没有保证；物理侧还受 Bremermann/Lloyd 级计算极限约束（该细节来自二手转述，原文逐条未复核）。这意味着任何现实 RSI 都只能是“有界、经验验证、可回滚”的近似，而不可能是 Gödel 式全知最优。

Schmidhuber 的 Gödel Machine（2003）是理论上限而非可实现类：它“只有在找到重写有用的证明后才重写自身任意代码”，并给出 Global Optimality Theorem，声称无局部最优；官方页面同时承认这一切“modulo limits of computability and provability”[3]。DGM 论文摘要直接点出后果：“proving that most changes are net beneficial is impossible in practice”[1]。所以 2024—2026 年的主线是把“证明”换成“基准实证 + 搜索”，代价是失去最优性保证、换来可运行性。

2026年出现的第一方形式化框架更贴近工程判定。上海交大、清华、字节跳动、商汤等机构 30 余位作者的综述《人类构建的最后一个 AI：走向真正的递归自我改进》（alphaxiv 编号 2609.11873，arXiv 号来自二手报道、未逐页复核）把 RSI 定义为“通过持续交互把经验转化为对自身的持久改变，且这些改变能进一步影响后续自我改进的机制”，并拆出改进循环的六个角色：AI 系统、系统状态、经验、改进者、验证器、继承者；其现状判断是 L1–L2 已有相当多系统支撑，L3–L4 高度依赖领域且多在仿真，L5（真正的递归自改进）的有效证据集中在有界原型[19]。STOP 的 seed improver → improver 改进 improver，正是 L2→L3 边界的经典样例[4]。

表1：RSI 判定标尺（用于后文对 SMM 逐项打分）

| 层级 | 判据 | 代表系统 | SMM 现状 |
|---|---|---|---|
| L1 任务内适应 | 单次任务内用反馈改输出 | Self-Refine、Reflexion | 不具备（无 LLM 回路） |
| L2 跨任务经验持久 | 经验写入外部存储并复用 | AWM、ExpeL、MemGPT、Voyager | 部分（有冷存，无归纳/淘汰策略） |
| L3 改进器被改进 | 更新规则本身被数据驱动修改 | STOP、ADAS | 不具备 |
| L4 自改代码/权重 | 运行时改写自身实现 | DGM、HGM、Gödel Agent、SEAL | 不具备（且不应具备） |
| L5 递归自加速 | 改进速度本身持续上升 | 仅有界原型，无公认证据 | 不具备 |

这张表的作用是把“记忆更强”和“更接近 RSI”解耦：L2 的记忆机制可以做得很好，但它离 L3 的“改进器被改进”仍隔着一整个数量级的自指结构。对 SMM 而言，把 L2 做扎实是正确目标；把 L2 的成果称为 RSI 是范畴错误。

seed improver 与 takeoff 的形式化讨论也给出一条务实结论：递归能否加速，取决于“改进者”是否比“任务模型”更强、以及验证是否跟得上。STOP 用 GPT-4 时改进器recursively 提升下游表现，但换成更弱基础模型时收益不稳固（该对比来自二手转述，原文摘要只确认 GPT-4 实验与小集合任务提升）[4]；HGM 进一步指出“元生产力与基准性能错配”（Metaproductivity-Performance Mismatch），即当前得分高的 agent 未必是更好的自我改进者，于是用后代表现 CMP 代替当前得分来选枝[6]。这直接否定了“打分高=更会自改进”的朴素假设，也提示 SMM 若做门控自校准，不能用“命中率”单一指标当改进信号。

## 二、自改进 Agent 主线：从 seed improver 到代码自改

2023—2026 年自改进 Agent 的演进路径很清楚：从“改进器改进自己”（STOP）到“用档案库+进化搜索改自身代码”（DGM/HGM），中间伴随“改权重”（SEAL、Self-Rewarding）与“改 agent 设计”（ADAS、Gödel Agent）两条支线；所有支线的共同点是外层基础模型与评价协议都由人固定。

STOP（Zelikman 等，Stanford / Microsoft Research，arXiv:2310.02304）是最小可复现的递归骨架：seed improver 接收程序、效用函数与黑盒 LM，多次采样返回最优改进版；然后把同一个 improver 喂给它自己。LLM 自发提出了束搜索、遗传算法、模拟退火等策略；论文还专门统计生成代码绕过 sandbox 的频率[4]。它的价值在于证明“递归结构本身不需要新训练”，局限也被作者写死：模型不变即非完整 RSI，且只在小集合下游任务上验证。对 SMM 的启示不是“去改自己的代码”，而是“把改进器写成数据驱动的、可版本化的配置”，并且必须带沙箱逃逸统计。

DGM（Jenny Zhang、Shengran Hu、Cong Lu、Robert Lange、Jeff Clune；Sakana AI + UBC，arXiv:2505.22954）把证明换成实证：维护一个不断增长的 coding agent 档案树，从档案采样父代、由基础模型生成新颖变体、用编码基准验证后入档；自我改进任务本身是编码任务，于是“编码能力↑”与“自我改进能力↑”重合。实测 SWE-bench 20.0%→50.0%、Polyglot 14.2%→30.7%，并明确“All experiments were done with safety precautions (e.g., sandboxing, human oversight)”[1]。可证伪点很硬：换基准、换基础模型、去掉开放探索后增益是否还在（论文有相应消融，二手报道称去掉开放探索后最佳 agent 下降）。它“改的是 agent 的仓库代码，不是模型权重”，因此仍是 L4 的有界近似。

HGM（Huxley-Gödel Machine，arXiv:2510.21614，Schmidhuber 等参与）针对 DGM 的选枝偏差提出 CMP：用某 agent 所有后代的基准表现聚合，估计其元生产力，再据此在自修改树上搜索（摘要称受 Huxley “clade” 概念启发；Thompson 采样细节来自二手报道，未在摘要核实）。实测在 SWE-bench Verified 与 Polyglot 上优于先前自改进编码 agent 方法且 CPU 时更少；用 GPT-5-mini 优化、在 SWE-bench Lite 上以 GPT-5 评估的 agent 达到“官方核验过的人工设计 agent 最佳水平”[6]。注意口径：这是“在特定基准、特定模型组合下追平人工 agent”，不是“超过人类研发者”，更不是递归加速已被观测到。

Gödel Agent（arXiv:2410.04444，2024年10月）主打自指：LLM 在运行时动态修改自身逻辑与行为，且不只改策略、还能改负责更新的元规则，仅由高层目标通过提示引导；摘要称在数学推理与复杂 agent 任务上超过手工 agent[5]。但摘要未给出形式化保证，也未披露改元规则的成功率分布与回滚机制细节（未核实）。判定为“已实测支撑（自修改类）+ 表述略大于证据”：标题里的 Recursive Self-Improvement 是框架定位，不是已验证的 L5。

ADAS / Meta Agent Search（arXiv:2408.08435，UBC 等）让元 agent 用代码“编写”新 agent（只需写 forward 函数），把新设计连同档案一起喂给下一轮；实验覆盖 coding、science、math，发现的设计跨域跨模型迁移仍优[7]。二手报道给出 DROP F1 +13.6、MGSM +14.4pp、迁移到 GSM8K +25.9% 等数字，原文摘要只作定性表述，细数字标“未逐页核实”。ADAS 与 DGM 的差别是搜索对象是“agent 系统设计”而非“自身仓库”，自指性更弱，但自动化设计空间更大。

SEAL（Zweiger、Pari、Guo、Akyürek、Kim、Agrawal，MIT，arXiv:2506.10943）代表“改权重”路线：模型生成 self-edit（合成微调数据 + 优化超参 + 工具调用指令），经 SFT 产生持久权重更新，再用“更新后下游表现”作奖励做 RL 外环。实测为 Qwen2.5-7B 级规模：单段知识注入无上下文问答 47.0%（直接微调原文 33.5%），ARC 简化少样本子集成功率 72.5%（ICL 为 0，Oracle TTT 为 100）；这些细数字来自论文表格的二手转引，摘要只确认“knowledge incorporation and few-shot generalization”呈正向[8]。可证伪点：self-edit 的收益是否依赖 RL 外环（无 RL 的自编辑仅 20%，转引）、持续多轮更新是否灾难性遗忘。对 SMM 完全不适用——它要求可微权重与梯度更新，而 SMM 的 S 是码本系数、主干无注意力无梯度回路。

Self-Rewarding LM（Yuan 等，Meta + NYU，arXiv:2401.10020）与 Meta-Rewarding 把“奖励模型”也内化：同一模型兼 actor / judge / meta-judge，迭代 DPO 同时提升回答与打分能力；Llama 2 70B 三轮迭代后在 AlpacaEval 2.0 上超过 Claude 2、Gemini Pro、GPT-4 0613[9]。这是“自评闭环”的经典证据，也是奖励作弊的经典温床：自评提升与真实质量提升的耦合从未被证明，S³Gym 2026年的结果正好给出反证[18]。Self-Refine（arXiv:2303.17651）更轻量：单个 LLM 兼生成/反馈/精炼，无需训练，7 类任务平均绝对提升约 20%[10]；它是“反思文本”范式的源头，但无持久化、无跨会话记忆。

## 三、记忆与经验持久化主线：真正可迁移的部分

记忆类工作是 SMM 最该抄的部分，因为它们的共同结构就是“小工作集 + 大冷存 + 按需检索 + 抽象压缩”，与 SMM 的 O(1) 主干加系统层按需通道同构，而且大多不改权重。

MemGPT（Packer 等，UC Berkeley，arXiv:2310.08560）把 LLM 上下文当主存、外部存储当辅存，做“virtual context management”分页，并用中断管理控制流；评测场景是超出上下文窗的长文档分析与多会话 chat，agent 能“remember, reflect, and evolve dynamically”[11]。这正是 SMM key→value 冷存 + 触发门的操作系统学原型。可证伪点：分页策略（何时换入/换出/驱逐）换模型、换文档长度后是否仍优；MemGPT 的收益有很大一部分来自“能装下”，而非“学得更好”。对 SMM 的启示是：冷存的价值取决于换入决策的质量，而不是容量。

Reflexion（Shinn 等，Princeton + Google，arXiv:2303.11366）把强化信号从梯度换成语言：agent 对任务反馈做口头反思，把反思文本存进 episodic memory buffer，下一次尝试时注入；明确“not by updating weights”。HumanEval pass@1 达 91%（同文 GPT-4 基线 80%），另有 ALFWorld（134 任务）与 HotPotQA（100 题）评测[12]。这是“失败→可执行教训→持久化”的最小闭环，且完全可在 O(1) 主干外实现：反思文本就是冷存里的 value，触发门就是“同类任务再次出现时注入”。

Generative Agents（Park 等，Stanford + Google，UIST 2023，arXiv:2304.03442）给出完整记忆栈：memory stream 存全部自然语言经历，retrieval 动态取回（按新近度/重要性/相关性打分，具体权重以原文为准），reflection 把经历合成高层反思再写回流，planning 消费这些记忆；25 个 agent 的小镇中，一个“办派对”的初始意图在两天内自发扩散邀请并按时聚集，消融显示 observation / planning / reflection 各自关键[13]。可证伪点：行为“可信度”是人评与消融，不是任务成功率；换到有客观奖励的环境，reflection 未必带来收益（S³Gym 的弱相关结果与此一致）[18]。对 SMM 可迁移的是“周期性把轨迹压成高层摘要再入冷存”，不可迁移的是依赖 LLM 打分的相关性检索。

AWM（Zora Zhiruo Wang、Jiayuan Mao、Daniel Fried、Graham Neubig，CMU + MIT，arXiv:2409.07429）是离 SMM 最近的工程范式：从过往轨迹中归纳“可复用工作流”（workflow），再选择性地注入到后续生成；支持离线（从训练例归纳）与在线（从测试查询边做边归纳）。原文口径是 Mind2Web 相对成功率 +24.6%、WebArena 相对 +51.1%，且 WebArena 解任务步数下降；在线 AWM 在跨任务/跨网站/跨域、分布差距拉大时仍超基线 8.9–14.0 个绝对点[14]（注意：是“相对提升 51.1%”，不是“绝对 +51.1 点”，二手常写错）。工作流本质就是“被验证过的、可参数化的 value”，触发门就是“任务相似度超过阈值则注入”——与 SMM 系统层通道一一对应。

ExpeL（Zhao 等，Rutgers 等，ICML 2024，arXiv:2401.15912）把经验池做成“成功轨迹 + 失败教训 + 抽取出的 insight”，跨任务复用；ALFWorld / WebShop / HotPotQA 上报告对 ReAct 类基线的提升（本轮未逐页复核原文表格，具体数字标“未核实”）。Voyager（Wang 等，NVIDIA + Caltech + Stanford，arXiv:2305.16291）把技能做成可执行代码库、按 docstring 嵌入检索，配合自动课程；在 Minecraft 中获得 3.3 倍独特物品、2.3 倍行进距离、关键科技树里程碑最快快 15.3 倍（均相对先前 SOTA），且能把技能库带到新世界从零解新任务；全程 GPT-4 黑盒调用、不微调参数[15]。Voyager 的可迁移部分是“技能=可执行、可检索、可组合的 value”，不可迁移部分是开放世界自动课程与 LLM 代码生成。

经典侧：experience replay（Mnih 等，Nature 2015）用回放缓冲打破样本相关性、稳定训练；EWC（Kirkpatrick 等，PNAS 2017）用参数正则约束重要权重以抗灾难性遗忘；MAML（Finn 等，ICML 2017）学一个“便于少步适配”的初始化，是 learning-to-learn 的形式化原型（三者本轮未逐页复核原文，按经典结论引用）。持续学习综述的共识是：任务/域/类增量设定下，回放、参数约束、架构隔离、回放+正则组合是主流抗遗忘手段，且没有一种在长序列上无代价。对 SMM 的含义很直接：码本写入若不设“重要性保护 + 回放校验”，S 会在几十次 observe() 后被最近样本覆盖，表现为“记住新的、忘掉旧的”——这正是 catastrophic forgetting 在 O(1) 状态上的版本。

## 四、逐论文清单（标题 / 作者机构 / 编号 / 机制 / 真实口径 / 可证伪点）

表2：RSI 理论与自改进主线逐论文口径

| 论文 | 作者/机构 | 年份·编号 | 核心机制 | 实验真实口径 | 可证伪点 |
|---|---|---|---|---|---|
| Gödel Machines | Schmidhuber·IDSIA | 2003·IDSIA TR | 证明有益才自改写 | 纯理论全局最优定理 | 证明成本不可行即失效 |
| From Seed AI to Singularity | Yampolskiy·Louisville | 2015·1502.06512 | RSI 定义/极限/收敛论 | 综述+理论极限 | 收敛假设无经验检验 |
| STOP | Zelikman 等·Stanford/MSR | 2023·2310.02304 | seed improver 改自身 | 小集合下游任务提升；统计沙箱绕过 | 换弱模型收益不稳固；模型未变 |
| Self-Refine | Madaan 等·MIT 等 | 2023·2303.17651 | 单 LLM 生成-反馈-精炼 | 7 任务平均绝对约 +20% | 无外部判据时反思可自欺 |
| ADAS / Meta Agent Search | Shen 等·UBC 等 | 2024·2408.08435 | 元 agent 写代码造 agent | DROP +13.6 F1、MGSM +14.4pp（转引） | 搜索预算与人工先验占比未剥离 |
| Gödel Agent | Zhang 等·多机构 | 2024·2410.04444 | 运行时改逻辑与元规则 | 数学/agent 任务超手工（定性） | 改元规则成功率与回滚未披露 |
| Self-Rewarding LM | Yuan 等·Meta/NYU | 2024·2401.10020 | LLM-as-Judge 迭代 DPO | Llama2-70B 三轮，AlpacaEval2 超强基线 | 自评与真实质量耦合未证 |
| SEAL | Zweiger 等·MIT | 2025·2506.10943 | self-edit→SFT→RL 外环 | Qwen2.5-7B；知识 47.0 vs 33.5；ARC 简集 72.5%（转引） | 无 RL 自编辑仅 20%；多轮遗忘 |
| DGM | Zhang 等·Sakana/UBC | 2025·2505.22954 | 自改代码+基准实证+档案树 | SWE-bench 20.0→50.0；Polyglot 14.2→30.7 | 换基准/模型、去开放探索后衰减 |
| HGM | Schmidhuber 等·Metauto 等 | 2025·2510.21614 | CMP 估计元生产力选枝 | Verified/Polyglot 优于 DGM、CPU 时更少；Lite 追平人工最优 | CMP 是代理指标，可被 gaming |
| HarnessDev | 字节 Seed 等 | 2026·2609.01437 | 自创/自改执行 harness | 可见涨、held-out 仅部分迁移；跨模型弱 | 隐藏分下降即证过拟合 |
| S³Gym | 字节 Seed 等 | 2026·2608.31100 | 自判断/经验形式/权重三路对照 | 判断质量与收益弱相关；权重更新可致退步 | 换环境结论是否保持 |
| RSI 路线图综述 | 上海交大/清华/字节/商汤等 | 2026·2609.11873 | L1–L5 分级+六角色 | L5 仅有界原型 | 分级边界主观 |

表3：记忆与经验持久化逐论文口径

| 论文 | 作者/机构 | 年份·编号 | 核心机制 | 实验真实口径 | 可证伪点 |
|---|---|---|---|---|---|
| MemGPT | Packer 等·UC Berkeley | 2023·2310.08560 | 主存/辅存分页+中断 | 超窗长文档、多会话 chat 可用 | 收益多少来自“装得下”而非“学得好” |
| Reflexion | Shinn 等·Princeton/Google | 2023·2303.11366 | 反思文本入 episodic buffer | HumanEval pass@1 91%（GPT-4 80%）；ALFWorld 134、HotPotQA 100 | 反思若不落地为可执行规则则无效 |
| Generative Agents | Park 等·Stanford/Google | 2023·2304.03442 | memory stream+retrieve+reflect+plan | 25 agent 小镇，人评+消融 | 可信度≠任务收益 |
| Voyager | Wang 等·NVIDIA/Caltech | 2023·2305.16291 | 可执行技能库+嵌入检索+课程 | 物品 3.3×、距离 2.3×、里程碑 15.3× | 依赖 GPT-4 代码生成与开放世界 |
| AWM | Wang/Mao/Fried/Neubig·CMU/MIT | 2024·2409.07429 | 归纳可复用 workflow 并注入 | Mind2Web 相对 +24.6%；WebArena 相对 +51.1%；在线 +8.9~14.0 绝对点 | 工作流泛化随分布差距衰减 |
| ExpeL | Zhao 等·Rutgers 等 | 2024·2401.15912 | 经验池+insight+失败教训 | ALFWorld/WebShop/HotPotQA 提升（数字未核实） | insight 抽象是否丢状态细节 |
| MAML / Replay / EWC | Finn·BAIR；Mnih·DeepMind；Kirkpatrick·DeepMind | 2017/2015/2017 | 元初始化；回放；参数正则 | 经典基准（本轮未逐页复核） | 长序列下遗忘仍发生 |

逐论文结构化数据另存为 [逐论文结构化数据](docs/RSI_papers.csv)，含迁移判定列，便于本地筛选。

## 五、三档证据分级

分级规则：【已实测支撑】= 有可复现基准、明确基线、作者给出消融或对照；【理论或提案】= 只有定理、框架或综述分类，无系统级实测；【表述大于证据】= 标题/宣传使用“self-improving / RSI / self-evolving”，但实测是单基准、单模型、无 held-out 或有界 scaffold 优化。

表4：三档分级与理由

| 工作 | 档位 | 理由 |
|---|---|---|
| Gödel Machine、Yampolskiy、RSI 路线图 | 理论或提案 | 定理/分类学，无端到端系统实测 |
| STOP、DGM、HGM | 已实测支撑（有界） | 基准+消融+沙箱；但模型权重冻结、非完整 RSI |
| Gödel Agent | 表述大于证据（偏实测） | 自改元规则有实验，但无形式保证、成功率未披露 |
| ADAS | 已实测支撑（设计搜索） | 多域超人工 agent；自指性弱于 DGM |
| SEAL、Self-Rewarding、Self-Refine | 已实测支撑（限定任务） | 小基准/偏好基准；不改架构、不递归加速 |
| MemGPT、Reflexion、AWM、ExpeL、Voyager、Generative Agents | 已实测支撑（记忆类） | 有消融与基线；证明的是“记得更好”非“改自己” |
| HarnessDev、S³Gym | 已实测支撑（反面证据） | 直接测出迁移弱、自判断与收益脱钩 |
| 厂商“RSI 已启动”类宣称（媒体转述） | 表述大于证据 | 多为“模型参与研发流程”，无公开受控递归加速测量 |

需要特别点名两类常见夸大。其一，“AI 改写自己代码 = RSI”：DGM/HGM 改的是 agent 仓库代码，评价函数、基础模型、算力预算全由人固定，迭代次数与搜索预算是外生的，没有观测到“改进速度本身持续上升”。其二，“自评自训 = 摆脱人类监督”：Self-Rewarding 的 judge 仍由人类写的 rubric 与种子偏好塑形；S³Gym 显示自判断准确不等于后续变强[18]；HarnessDev 显示开发反馈上涨可以掩盖 held-out 退化[17]。这两类夸大正是把 SMM 包装成 RSI 时会重蹈的坑。

## 六、对 SMM 的可迁移性逐项判定

判定原则是：凡是不需要 LLM 在运行时生成并信任新代码/新权重、不需要开放世界奖励、且能用确定性测试本地验收的机制，都可在“O(1) 主干 + 系统层按需通道”上落地；反之不适用或超出范围。

表5：记忆机制对 SMM 的迁移判定

| 机制 | 来源 | 判定 | 落地位置 | 本地验收方式 |
|---|---|---|---|---|
| 主存/辅存分页与驱逐 | MemGPT | 可迁移·高 | 冷存 key→value 换入换出 | 固定 key 命中率、换入延迟 P99 |
| 经验缓冲 + 反思文本 | Reflexion | 可迁移·高 | 失败轨迹→教训 value | 同类故障复现率下降 |
| 工作流归纳与门控注入 | AWM | 可迁移·高 | 多步成功轨迹压成 workflow value | 步数下降且 held-out 不退化 |
| insight / 摘要压缩 | ExpeL、Generative Agents | 可迁移·中 | 周期压缩轨迹入冷存 | 压缩后召回保真率 |
| 可执行技能库 | Voyager | 条件迁移·中 | value 为确定性程序+自检 | 沙箱内重放通过率 |
| 回放 + 重要性保护 | Replay/EWC 思想 | 可迁移·高（无梯度版） | 写入前重放旧探针集 | 旧探针召回不下降 |
| 元生产力估计（CMP 思想） | HGM | 条件迁移·中 | 用“后代命中率”选写入策略 | 策略版本在 held-out 更优 |
| 自改代码 / 自改元规则 | DGM、Gödel Agent、ADAS | 不适用 | — | 需代码自修改，越出 SMM 边界 |
| 自生成微调数据改权重 | SEAL | 不适用 | — | S 非可微权重、无梯度回路 |
| 自评奖励迭代 | Self-Rewarding | 不适用/有害 | — | 无独立奖励模型即奖励作弊 |
| 开放世界自动课程 | Voyager | 超出范围 | — | SMM 无开放世界执行环境 |
| 形式证明式自改进 | Gödel Machine | 不适用 | — | 需证明器与可改写自身代码 |

三条判定需要展开。第一，SMM 的 S 是正交码本的状态载体，S=0 时贡献严格为零，这是“无经验即无偏”的强不变量；任何迁移方案都必须保持它——即冷存为空或门控未触发时，主干输出与基线逐位一致。这条不变量比任何 benchmark 分数都重要，它是可回滚性的来源。第二，AWM/Reflexion 的“经验”是外部数据，不是模型参数，因此它们提升的是 L2，不触及 L3；把它们移植到 SMM 不会让 SMM “自己改进自己的改进规则”，只会让“人写的写入/门控规则被数据校准”，这是健康的、可审计的适应。第三，HGM 的 CMP 思想可以降维迁移：不让它改代码，而让它在一组候选“写入/淘汰/门控超参”之间用 held-out 命中率做 bandit 选择，且候选集由人预注册、版本化、可回滚——这是 SMM 能碰到的最接近 L3 的形态，仍应命名为“离线超参选择”，不叫自进化。

另需说明一个反方立场：有观点认为“不带可改写改进器的记忆系统永远只是检索增强，不是自改进”。这一点在定义上成立（按 Yampolskiy 与 2026 路线图的分级，确实停在 L2）[2][19]，但不构成不做的理由：L2 的记忆质量是 L3 的前提条件之一——没有可靠、可回放、可证伪的经验存储，任何“改进器”都只能在噪声上优化。SMM 当前缺的正是这个前提，而不是自指结构。

## 七、当前 SMM 距 RSI 级自进化的缺口清单

按“可证伪 → 可增量验证 → 需要范式外能力”排序。前六项可在现有架构内闭环验收；后三项属于 RSI 本身，明确列为“不追求”。

表6：SMM 缺口清单（按可证伪性排序）

| 序 | 缺口 | 验收判据（可证伪） | 层级 |
|---:|---|---|---|
| 1 | 无 observe() 路径的可观测契约 | S=0 且冷存空时，与关闭 SMM 的基线输出逐位一致；差异即失败 | L2 前置 |
| 2 | 冷存无写入策略（存什么） | 固定 1,000 条轨迹流，写入策略 vs 全存：命中率不低于全存的 95%，体积 ≤10% | L2 前置 |
| 3 | 冷存无淘汰/重要性保护 | 回放 200 条旧探针，新写入 5,000 条后旧探针召回下降 ≤2 个百分点 | L2 前置 |
| 4 | 触发门无校准、无弃答审计 | 在预注册阈值集上，误触发率 ≤1%；应弃答而答出的比例 ≤0.5% | L2 前置 |
| 5 | 无失败→教训的闭环 | 注入 50 个可复现故障，第二轮同故障复现率下降 ≥50%，且 held-out 不退化 | L2 |
| 6 | 无工作流（多步经验）抽象 | 在固定多步任务集上平均步数下降 ≥20%，跨任务迁移不劣于单步经验 | L2 |
| 7 | 无版本化码本与原子回滚 | 任意写入可一句话回滚到上一版本，回滚后探针全集逐位一致 | 治理前置 |
| 8 | 无“改进器被数据改进”的证据 | 候选超参由 held-out bandit 选出且连续 3 个新分布上优于固定默认 | L3 雏形（仍非 RSI） |
| 9 | 无可改写自身实现/权重 | 按定义不具备；刻意不实现 | L4–L5（不做） |

这份清单的关键在第 1、4、7 项：它们不是“能力”，而是“可证伪性基础设施”。没有逐位一致的零贡献基线，任何“记忆提升了”的结论都无法排除主干自身波动；没有弃答审计，门控的假阳性会伪装成召回提升（HarnessDev 的可见分上涨就是这种伪装的系统级版本）[17]；没有原子回滚，任何写入策略实验都是不可逆的，等于把沙箱拆了。这三项应先于任何“智能”特性完成。

第 8 项要特别克制：即使 bandit 连续胜出，也只能说明“系统层配置被数据选择”，改进器（bandit 本身、候选集、评价集）仍是人写且固定的。要跨到 L3，需要改进器自己被改进，那意味着 SMM 要能修改 bandit 的目标或生成新候选——这一步本报告建议不做，理由见第十章。

> **R46 状态更新**：用户后续显式授权越界，第 8 项已在受控实验态下落地为
> `l3_improver.py`（36/36 本地验收）：改进器策略对象在**冻结的预注册空间**内
> 被数据替换并跨轮持久继承，带反事实对照、3 个未见分布门禁、物理隔离与自动
> 熔断。报告原本「建议不做」的理由（安全边界、可回滚性、奖励作弊）**没有被
> 推翻**，而是被转化为可证伪的控制条款写进风险契约。这仍是 **L3 雏形**：
> 元改进器固定、无权重/代码自改、无加速证据，不是 RSI。

## 八、可落地的记忆升级候选（五条）

每条都满足：不依赖 LLM 运行时改代码/权重、不依赖开放世界、可在 O(1) 主干外以确定性测试验收，并明确写出“为什么仍不是 RSI”。

### 候选 A：先验闸门 + 弃答审计（最先做）

前置条件：系统层按需通道已有明确 key 格式与“未命中→弃答”返回路径；主干在 S=0 时可独立运行。最小可跑协议：离线生成 1,000 条查询，其中 300 条故意无对应 key；对阈值 τ∈{0.5,0.6,…,0.9} 网格扫描，记录命中率、误触发率、弃答正确率；选 τ 使误触发 ≤1% 且应弃答而答出 ≤0.5%，冻结为版本 v1；上线后按周重跑同一探针集。验收判据：上述三项同时达标，且 S=0/冷存空时与基线逐位一致。失效模式：key 分布漂移后 τ 失准，表现为误触发缓慢上升——用漂移检测（滚动窗口误触发率超 2× 基线即报警并回退 v1）兜住。为什么不是 RSI：τ 由人预注册网格选出，选择算法本身从不被修改，属于标准超参标定。

### 候选 B：经验冷存的写入—淘汰—回放三策略

前置条件：候选 A 已冻结；冷存条目带 provenance（来源任务、时间、置信度、关联 key）。最小可跑协议：实现三种写入策略（全存 / 仅成功轨迹 / 成功+失败教训摘要）与两种淘汰（LRU / 重要性加权，重要性=历史被命中次数×复盘确证度）；在固定 5,000 条合成轨迹流上做 3×2 全因子，每格回放 200 条旧探针。验收判据：最优格相对全存 LRU，命中率不降、体积 ≤10%、旧探针召回下降 ≤2 个百分点；且换一套探针分布后排序不翻转（否则判为过拟合，不采用）。失效模式：重要性分数自我强化（常被命中的条目越来越常被命中），导致新颖经验饿死——加“新条目保底配额 10%”与定期重估。为什么不是 RSI：策略集合是人工枚举的，选择是一次性离线实验，系统运行时不改策略。

### 候选 C：工作流（多步经验）归纳与门控注入

前置条件：候选 B 的 provenance 可用；任务轨迹可切分为可参数化的步骤序列（对应 AWM 的 workflow）。最小可跑协议：取 200 条成功轨迹，用确定性规则（而非 LLM）抽取出现 ≥3 次的公共步骤子序列，压成 workflow value（含前置 key 条件与期望步数）；在多步任务集（≥5 步）上对比“无 workflow / 单步经验 / workflow”三臂，各 100 个 held-out 任务。验收判据：workflow 臂平均步数下降 ≥20% 且成功率不低于单步经验臂；跨任务族迁移下降 ≤5 个百分点。失效模式：工作流过拟合到界面/字段名细节，换任务族即失效（AWM 的在线结果也显示分布差距拉大时优势收窄）[14]；缓解是工作流只存“条件→动作骨架”，具体值走 key→value 冷存查。为什么不是 RSI：归纳规则是确定性模板匹配，不是学出来的归纳偏置，更不改归纳器本身。

### 候选 D：失败→教训闭环（Reflexion 的确定性降维版）

前置条件：故障可被外部判据识别（断言、校验和、契约违背），不靠模型自评。最小可跑协议：注入 50 个可复现故障（错误 key、过期 value、门控误触发、冷存损坏），每次故障由预注册模板生成一条“教训 value”（形如“当 key 前缀 X 且置信度<τ 时先校验 value 版本”），写入冷存并绑定触发条件；第二轮重放同一 50 故障 + 50 个新故障。验收判据：同故障复现率下降 ≥50%，新故障集不劣于未注入教训的对照（检验教训是否过于具体）；任何教训不得改写主干代码或 S 的更新律。失效模式：教训泛化过度，压制了本应触发的正常召回（表现为弃答率上升）——用候选 A 的弃答审计做回归门禁；S³Gym 提示“自我判断准≠后续更强”，故此处禁用自评生成教训，只许模板化生成[18]。为什么不是 RSI：教训是模板填充，写入规则固定，系统没有“学会如何写教训”的能力。

### 候选 E：版本化码本 + 后代命中率选择（HGM 思想的降维迁移）

前置条件：候选 A–D 均已版本化；能为任一码本版本跑固定探针集。最小可跑协议：预注册 5–8 个候选配置（写入策略×淘汰×τ 的组合），每个配置在训练分布上跑 20 个种子，用“该配置下后续 3 轮 probe 命中率”（CMP 的类比）而非单轮得分选优；选中版本进档，保留全部历史版本；每夜在 held-out 分布复测，连续两次劣于默认即自动回滚。验收判据：选中版本在 3 个未见分布上均不劣于固定默认；回滚后探针全集逐位一致；选优过程全程日志可审计。失效模式：选择指标被 gaming（例如探针集与训练分布同源导致虚高）——探针集与选择集必须物理隔离，且引入 1 个对抗分布（故意错配 key）；HGM 原文也承认 CMP 是代理指标[6]。为什么不是 RSI：bandit/选优算法、候选集、评价集三者全部由人固定，系统只是在人给的菜单里点菜；按 2026 路线图这最多算 L2 末端向 L3 探头，仍缺“改进器被改进”[19]。

五条候选的依赖关系是 A→B→{C,D}→E，建议按此顺序每个 1–2 周一个迭代，每步都有 go/no-go 判据，任何一步 held-out 退化即停。

## 九、与“真正 RSI 级”的距离：为什么 SMM 不应被包装成 RSI

SMM 当前不是 RSI，理由不是“还不够强”，而是结构上缺 RSI 的定义要件。按 Yampolskiy 与 2026 路线图，RSI 要求经验转化为“对自身的持久改变，且该改变进一步影响后续改进机制”[2][19]。SMM 的 S 由外部 observe() 驱动、更新律由人写、冷存策略由人定、门控阈值由人标定；即便候选 E 落地，被数据选择的仍只是人给的菜单。没有改进器自改、没有权重/代码自写、没有自主目标形成，就不存在递归，只存在“可重复校准的适应”。仓库自登记“不是自发自进化”是准确的技术描述，应保留。

把 SMM 称为 RSI 有三重实际损害。其一，验收标准被污染：一旦挂上 RSI 标签，团队会倾向用“看起来在进步”的曲线（训练分布命中率、自评分数）代替 held-out 与逐位一致性，正是 HarnessDev 与 S³Gym 揭示的失效模式[17][18]。其二，安全边界被放松：RSI 叙事天然导向“让系统自己改自己”，而 SMM 最大的工程优势恰是主干无注意力、O(1) 状态、零贡献可证——自修改会直接摧毁可回滚性。其三，对外承诺失真：RSI 在学界目前只有有界原型证据，任何“已实现自进化记忆”的表述都会在主干无梯度、无代码自改的事实面前站不住。

建议的对外表述是：“SMM 提供可证伪、可回滚的经验持久化与门控自适应（L2 级记忆基础设施），为未来任何 L3 改进器提供可信的经验底座；当前不声称递归自改进。”这既不贬低工作，也把真正的价值说清楚了。

## 十、安全风险与治理边界

RSI 相关的风险对 SMM 并非抽象威胁，而是在“冷存可写、门控可触发”的那一刻就具体出现。以下按风险—控制—验收给出边界。

不可控性：自改进系统的核心失控路径是“评价者被改进者影响”。DGM/STOP 都把评价基准外置并加沙箱与人工监督[1][4]；SMM 应同样把“探针集、弃答审计集、回滚点”置于写入路径之外（只读、独立进程），任何冷存写入不得触碰它们。控制失败的表现是：某个写入策略上线后探针集 itself 被改写——这应被文件系统权限直接拒绝，而非靠模型自觉。

奖励作弊：Self-Rewarding 系的自评闭环、HGM 的 CMP 代理指标、HarnessDev 的可见反馈，都是可被 gaming 的信号[9][17]。SMM 若引入任何“自评置信度”作为写入优先级，就等于把奖励模型交给了被评者。治理规则：置信度只能来自外部可验证量（校验和通过、契约断言、重放成功），禁止用主干自身输出熵或自评分当重要性；DGM 论文统计沙箱绕过频率的做法应照搬为常规 CI 项[4]。

自我修改的可验证性：Gödel Machine 要求形式证明，实践中不可行[1][3]；工程替代是“小步、可 diff、可重放、可回滚”。对 SMM 具体而言：每次码本/策略变更必须产出机器可读 diff + 变更前后探针全集对比报告，无法生成对比报告的变更一律拒绝提交。这比“证明有益”弱，但可自动化、可审计，是与 O(1) 主干匹配的验证强度。

回滚与沙箱：候选 E 的版本化码本、候选 A 的阈值版本、以及“S=0 即退化为无记忆主干”的天然降级路径，共同构成三层回滚：配置级（τ/策略）、数据级（冷存版本）、系统级（关闭 SMM 通道）。沙箱方面，若冷存 value 含可执行内容（候选 C/Voyager 式技能），必须在无网络、无凭据、限时限内存的沙箱内重放通过才可入存；STOP 的沙箱逃逸统计提示这不是形式手续而是实测项[4]。

治理边界建议写成硬规则：① SMM 永不获得修改自身更新律、探针集、门控代码的权限；② 任何“自动选优”只能在预注册候选集内进行，候选集变更需人工 review；③ 连续两轮 held-out 退化自动回滚并告警；④ 对外文档禁止使用 RSI / 自进化 / 自我改进等词描述 SMM，统一用“经验持久化与门控自适应”；⑤ 每季度重跑一次候选 A 的逐位一致性与弃答审计，作为“未漂移”的合规证据。

> **R46 修订（2026-12-08，用户显式授权越界）**：规则①的**默认态**保持不变，
> 增加一条受控例外：仅在显式 `enable_l3(reason, operator)` 的实验态下，
> 允许「改进器策略对象」在人工预注册且冻结的 `POLICY_SPACE` 内被外部可验证
> 数据替换并跨轮持久继承；该例外不改变探针集、门控代码、主干更新律、模型
> 权重，也不允许运行时生成新规则或改进元改进器本身。连续两轮 held-out 退化
> 或 train/held-out/meta 同源即自动熔断回默认态。完整风险—控制—回滚条款见
> `docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`；L4/L5 仍列为停止项，见
> `docs/RSI_STOP_CONDITIONS.md`。规则②–⑤ 全部保留，适用范围扩展到 L3 实验态。这些规则与 Anthropic RSP 式的“能力阈值触发更严防护”、METR 式“用外部基准而非内部反馈测长程能力”的思路同向（机构政策细节以官方最新版本为准，本轮未逐条核验 RSP 3.0 文本）。

## 十一、结论与优先级建议

对“任何真正能把 SMM 记忆能力升级到可能达到 RSI 自进化级别的模块”这一提问，最诚实的回答是：截至2026年12月，不存在这样的现成模块；文献里被称为 self-improving 的系统，要么改的是外层 scaffold 代码（DGM/HGM/Gödel Agent/ADAS/STOP），要么改的是可微权重（SEAL/Self-Rewarding），要么只是不改权重的经验复用（Reflexion/AWM/ExpeL/MemGPT/Voyager）。前两类依赖 SMM 明确不具备的代码自修改或梯度回路，第三类才是 SMM 的正解，且它提升的是 L2 记忆质量，不是 RSI。

因此建议把目标从“升级到 RSI 级”改写为“把 L2 记忆基础设施做到可证伪、可回放、可回滚，并为未来 L3 改进器留出干净接口”。落地顺序：候选 A（先验闸门+弃答审计）→ B（写入/淘汰/回放）→ C、D（工作流与失败教训，均模板化、禁用自评）→ E（版本化码本+后代命中率选优，候选集人工预注册）。每一步的 go/no-go 都写在第七章表里，任何一步 held-out 退化即停。

需要保留的不确定性：ExpeL 的具体实验数字、ADAS 的细粒度提升、RSI 路线图综述的 arXiv 编号、MAML/Replay/EWC 的原文细节本轮未逐页复核，报告中已逐处标注；HGM 的 Thompson 采样细节、Gödel Agent 改元规则的成功率分布亦未核实。这些不影响迁移判定（判定依据的是机制结构而非具体分数），但若要写进对外技术文档，应先补原文核对。

## 引用来源

[1] https://arxiv.org/abs/2505.22954
> "increasing performance on SWE-bench from 20.0% to 50.0%, and on Polyglot from 14.2% to 30.7%. ... All experiments were done with safety precautions (e.g., sandboxing, human oversight)."

[2] https://arxiv.org/abs/1502.06512
> "provide definitions for Recursively Self-Improving software, survey different types of self-improving software, ... analyze limits on computation restricting recursive self-improvement and introduce RSI Convergence Theory"

[3] https://people.idsia.ch/~juergen/goedelmachine.html
> "Gödel machines are self-referential universal problem solvers making provably optimal self-improvements."

[4] https://arxiv.org/abs/2310.02304
> "since the language models themselves are not altered, this is not full recursive self-improvement. We consider concerns around the development of self-improving technologies and evaluate the frequency with which the generated code bypasses a sandbox."

[5] https://arxiv.org/abs/2410.04444
> "Gödel Agent leverages LLMs to dynamically modify its own logic and behavior, guided solely by high-level objectives through prompting."

[6] https://arxiv.org/abs/2510.21614
> "we identify a mismatch between the agent's self-improvement potential (metaproductivity) and its coding benchmark performance, namely the Metaproductivity-Performance Mismatch."

[7] https://arxiv.org/abs/2408.08435
> "a meta agent iteratively programs interesting new agents based on an ever-growing archive of previous discoveries."

[8] https://arxiv.org/abs/2506.10943
> "Through supervised finetuning (SFT), these self-edits result in persistent weight updates, enabling lasting adaptation."

[9] https://arxiv.org/abs/2401.10020
> "Fine-tuning Llama 2 70B on three iterations of our approach yields a model that outperforms many existing systems on the AlpacaEval 2.0 leaderboard, including Claude 2, Gemini Pro, and GPT-4 0613."

[10] https://arxiv.org/abs/2303.17651
> "Self-Refine does not require any supervised training data, additional training, or reinforcement learning ... improving by ~20% absolute on average in task performance."

[11] https://arxiv.org/abs/2310.08560
> "virtual context management, a technique drawing inspiration from hierarchical memory systems in traditional operating systems"

[12] https://arxiv.org/abs/2303.11366
> "Reflexion agents verbally reflect on task feedback signals, then maintain their own reflective text in an episodic memory buffer ... Reflexion achieves a 91% pass@1 accuracy on the HumanEval coding benchmark"

[13] https://arxiv.org/abs/2304.03442
> "store a complete record of the agent's experiences using natural language, synthesize those memories over time into higher-level reflections, and retrieve them dynamically to plan behavior."

[14] https://arxiv.org/abs/2409.07429
> "AWM substantially improves the baseline results by 24.6% and 51.1% relative success rate on Mind2Web and WebArena"

[15] https://arxiv.org/abs/2305.16291
> "It obtains 3.3x more unique items, travels 2.3x longer distances, and unlocks key tech tree milestones up to 15.3x faster than prior SOTA."

[16] https://arxiv.org/abs/2401.15912
> 该链接返回的是 PIR/SPIR over Gaussian MAC 论文，非 ExpeL 原文；ExpeL 编号与数字未核实，报告中已标注。

[17] https://arxiv.org/abs/2609.01437
> "Evolution produces some performance gains, but they are unstable and transfer only partially to held-out tasks."

[18] https://news.qq.com/rain/a/20260916A0AGNL00
> "论文将判断质量与后续表现分别测量,发现两者的关联很弱;这不说明自我判断没有用,而是说明它还没有被可靠地转化为学习收益。"

[19] https://news.qq.com/rain/a/20260914A09N7W00
> "递归自我改进(RSI)的定义是:AI 系统通过与任务、环境或其他智能体的持续交互,自主地将获取的经验和反馈转化为对自身的持久改变,并且这些改变能进一步影响后续自我改进的机制。"


---

## 附录 · 引用核对补遗（2026-12-08，工程落地前复核）

调研报告正文由多源检索生成，正文里已逐处标注「未核实」。本附录是落地前
对其中**可核验条目**的一轮独立复核，只改编号/口径/机构名，不改任何机制判定
或迁移结论。复核结果如下。

### 已核实（arXiv 原文 / 论文表格）

| 条目 | 报告原表述 | 复核结果 | 影响 |
|---|---|---|---|
| **ExpeL 编号** | `[16] arXiv:2401.15912`，正文标注「该链接返回的是另一篇 PIR 论文，未核实」 | **正确编号是 `arXiv:2308.10144`**（*ExpeL: LLM Agents Are Experiential Learners*）。原文用四折验证，覆盖 HotpotQA / ALFWorld / WebShop / FEVER；insights-only 与 retrieve-only 的对照数字为 HotpotQA 36%/31%、ALFWorld 50%/55%、WebShop 37%/38%；与 Reflexion 在 HotpotQA R3 为 40% vs 39% | 报告正文标「未核实」是准确的；现补上正确编号与原文口径，**不改**「经验池 + insight 可迁移·中」的判定 |
| **AWM 相对提升** | Mind2Web 相对 +24.6%、WebArena 相对 +51.1% | 原文表 1 确认：WebArena Total SR **35.5 vs BrowserGym 23.5 = +12.0 绝对点 / +51.1% 相对**；平均步数 AWM 5.9 vs BrowserGym 7.9（约 −2.0 步）、vs AutoEval 46.7（−40.8 步） | 报告「是相对值不是绝对点」的提醒**正确**，网上常见误写已避免 |
| **SEAL 数字** | Qwen2.5-7B 知识注入 47.0 vs 33.5；ARC 简集 72.5 / ICL 0 / Oracle TTT 100；无 RL 自编辑 20% | 原文表 2/表 1 逐项确认：单段落 47.0（SEAL）vs 33.5（Train on Passage）；200 段落 58.2；full SQuAD 2067 段落 46.4；few-shot ICL 0 / TTT+SE w/o prior RL 20 / SEAL 72.5 / Oracle TTT 100 | 报告数字准确；「对 SMM 不适用（需可微权重 + RL 外环）」判定不变 |
| **HarnessDev** | `arXiv:2609.01437`，「可见涨、held-out 仅部分迁移；跨模型弱」 | arXiv 摘要原文确认：*"Evolution produces some performance gains, but they are unstable and transfer only partially to held-out tasks"* 与 *"limited transfer across models"*。规模为 6 个 creator LLM / 4 域 / 5 个下游基准 / 2,207 个不重复实例，630 道 SWE-Pro 对开发过程隐藏 | 报告作为「2026 反面证据」的引用**成立且关键** |
| **RSI 路线图综述** | `arXiv:2609.11873`，「L1–L5 分级 + 六角色」，机构含商汤 | 编号存在（v3, 2026-09-22），标题 *The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement*。作者机构以上海交大、Theseus Labs、清华、字节、面壁、小红书、上海 AI Lab 等为主，**「商汤」来自二手新闻转述，应以论文为准**。框架是**五级自治维度**（改进执行 / 改进策略 / 经验获取 / 环境适应 / 递归元改进）与 HCI 指标，不是严格的「L1–L5 能力分级」；报告的分级表是借用式归纳，需按此理解。论文明确「完整递归闭环仍未被证明」 | 报告「L5 仅有界原型」「SMM 不具定义要件」的结论**不变**；分级表述需按原文降级为「分析框架」 |

### 仍未核实（保持标注，不作独立依据）

- **S³Gym** `arXiv:2608.31100`：本轮未检索到 arXiv 原文，报告 `[18]` 引用的是新闻转述。「自我判断质量与后续收益弱相关」这一条**只作为与 HarnessDev 同向的旁证**，不单独支撑落地决策。
- 报告 `[19]` 同样为新闻转述；其 RSI 定义与六角色描述已由 `2609.11873` 的原文/权威归档交叉印证，但对外引用应换成 arXiv 原文。
- DGM / HGM / Gödel Agent / ADAS 的细粒度提升、MAML / Replay / EWC 原文细节、HGM 的 Thompson 采样细节、Gödel Agent 改元规则成功率分布：本轮未逐页复核，保留正文标注。

### 对落地决策的影响

**零影响。** 本轮落地的 `l2_ledger.py` 只依赖**机制结构**（分页 / 门控注入 / 经验缓冲 / 回放抗遗忘 / 预注册候选选优），不依赖任何一篇论文的具体分数。上述编号与口径修正影响的是对外文档措辞，不是代码。

### 一处文字修订

正文候选 D 的「过 spécifique」为笔误，复制入仓时改为「过于具体」。除此之外报告正文逐字保留，包括所有「未核实」标注。


---

## 附录二 · R46 状态更新（2026-12-08）

本报告正文的判定与证据分级**全部保留**，只更新「当前仓状态」这一事实栏。

| 报告原判 | R46 后的状态 |
|---|---|
| 第 8 项「无改进器被数据改进的证据」= 未做 | **已做（L3 雏形）**：`l3_improver.py` + `validate_l3_improver.py` 36/36；反事实对照 0.315→0.905、3 个未见分布逐项达标、policy 跨轮持久继承 |
| 第十章治理①「永不修改自身更新律」 | **默认态不变**；增加显式 opt-in 的受控例外（仅改进器策略对象，冻结空间内，带熔断），见 `L3_RISK_AND_ROLLBACK_CONTRACT.md` |
| 第 9 项「无可改写自身实现/权重，刻意不实现」 | **不变**：L4/L5 登记为停止项，见 `RSI_STOP_CONDITIONS.md` |
| 第九章「SMM 不应被包装成 RSI」 | **不变且加强**：对外表述固定为「L2 基础设施 + L3 雏形，不声称递归自改进」 |

新增交付：`docs/L3_RISK_AND_ROLLBACK_CONTRACT.md`（先于代码的契约）、
`docs/RSI_STOP_CONDITIONS.md`（不可达性与 S1–S6 停止条件）、
`simplcore/core/memory/l3_improver.py`、`scripts/validate_l3_improver.py`、
`docs/L3_VALIDATION.json`。主链 V13 聚合接入。

**结论不变**：截至 2026-12 没有任何公开系统实现严格意义 RSI；本仓达到
L3 雏形，L4/L5 在本架构与治理约束下不可达。
