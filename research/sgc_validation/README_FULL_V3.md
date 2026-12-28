# README 完整渲染正文 v3 对账输入（用户 2026-12-28 提供）

来源：https://github.com/kino-koki/SimplCore 仓库首页 README 完整渲染正文。
与 `README_SNAPSHOT.md`（v1 摘录）、`README_PAGE_V2.md`（v2 页面新增项）合用。
治理不变：`<truncated>` 处不猜、不补，SKIP 不记 FAIL；v1/v2 已登记结论不改写。

## §1 架构一句话（原文）
每层序列混合 = 内容门控输入 ⊙ M 个阻尼振荡基的全局核（FFT 并行 / IIR 流式）
短程深度因果卷积 + 逐通道瞬时项，残差输出。
无 Q/K/V、无内容寻址 softmax、无兼容性打分矩阵、无 RoPE、无位置嵌入表
（输出采样层的 softmax 与架构无关，见 §9）；
流式常驻状态与序列长度无关（M=64, D=1024 时每层 ≈ 524 KiB）；
sgc-h 另有 (S+1)(code_dim+tag_dim)·4 B 的哈希定容表旁路（S=128、c=t=16 时
每层 16,512 B），同样与 L 无关，不是随 L 增长的 KV cache；
数值上整段前向与流式递推是同一算子（fp32 下 L ≤ 512 误差 < 4e-5）。
细节见 docs/SGC_CORE.md、docs/NUMERICAL_STABILITY.md、docs/MIXER_STREAM.md。

## §1.1 唯一主名 sgc：长上下文本干融入（2026-12-16）— 五项机制（v3 核心）
三分支归一；mixer 只保留 sgc 一个主名，哈希定容表作为 sgc_h_long_enabled
开关原地融入 _build_sgc；开启时复用 simplcore/core/arch/sgc_h_long.py 的同一份
LongContextHashSGC 实现，关闭时逐位回到原 SpectralGlobalConv / sgc_u_* 统一档。

机制（五项，全部 SGC 原生）

1. 严格逐槽校验门：tag 单位化后 sigmoid(gain·(dot/√t − 0.5/√t))，
   gain=12，压住云端默认 bias=0 时碰撞槽约 0.64 的半幅放行。
2. 高频碰撞槽选择性淘汰：每槽一个 freq 标量（与 L 无关），仅在校验门
   判定为不同 key 碰撞、且 freq ≥ θ 时替换（高频 ⇒ 疑似 filler 绑定）；
   同 key 复现只加固、稀有精确绑定 freq=1 永不淘汰，表永远可写，
   破除 insert-if-absent 的表满饱和。与云端预注册证伪的
   「last-occurrence 无差别覆写」是不同机制。
3. SGC 原生短程深度因果卷积读出（local_read_*）：固定小窗口、确定性加权，
   状态 K·D 与 L 无关，把局部统计补进读出，不引入任何打分。
4. 谱态融合（sgc_blend）：SGC 阻尼振荡基二阶 IIR 的读出与哈希读出相加，
   未命中时平滑退回谱态；沿用 _content_residual 注入通路，不是新算子。
5. 固定实极点基组读出（pole_bank_gain）：POLE_BANK=(0, 0.5, 0.9, 0.99)，
   ρ=0 是逐通道瞬时项、其余是阻尼振荡基 θ=0 的实极点退化；
   pb_i = ρ_i·pb_i + (1−ρ_i)·x，ρ 全部常数 ⇒ LTI，与 mamba 的输入依赖
   状态转移（LTV）有本质区别。状态只多 512 B，O(1) 每步、与 L 无关。

纯度：保持 SGC 自身，不是 attention 变体。无 Q/K/V 三投影、无 softmax
成对打分矩阵、无跨槽归一化权重、无 RoPE / 位置表、无随 L 增长的 KV。
哈希读出始终是一个固定维向量直接注入，不是「对历史 token 动态生成权重
再加权求和」；核仍时不变，状态仍是确定性 IIR / LTI，无输入依赖状态转移。

## §1.1 旋钮两台与诚实边界（原文）
任务相关旋钮，两台各自成立、不得互相冲抵或挑一张报：
旋钮 / 真实语料建模台 / 联想召回台：
 sgc_blend 0.1 / 0；
 local_read_k / local_read_gain 4 / 4 与 0 / 0；
 pole_bank_gain 24 / 0。
谱态融合在召回台取 0.1 会使相对 sgc-h 的差从 +0.056 掉到 −0.090（已证伪）；
局部卷积在召回台启用会掉到 −0.35、实极点基组启用掉到 −0.389（均已证伪）。
失败配置全部登记在 docs/SGC_H_LONGCONTEXT_SEARCH.md，不删不藏。
没有做到的：质量结论只成立于「冻结混合器 + 闭式 ridge 读出头」机制对照，
不是端到端梯度真训；350m/1b/3b 未真训、FLORES/XTREME/MMLU 空白；
固定状态负载超 O(d) 饱和与 1M token 单层精确检索 SNR<1 仍是定理级边界。
本环境无 torch / 无 GPU，validate_imports.py、全量 pytest、
verify_pipeline.py 未运行，torch 侧改动只经语法编译、AST 纯度标识符
与注册表一致性静态核对。

## §6 内容寻址召回：X-mqar 协议（sgc-h）
SGC 的三条通路是时不变卷积，结构上没有成对打分，所以"按内容取址"必须
另加一条通路。冻结 LSH 随机投影把压缩码打成位码 → 确定性桶号 → 单槽
gather 读出；冲突用多探针与逐槽校验门消解；写入取 insert-if-absent
（最早一次写入），避免干扰 token 覆写真绑定。
这条通路不是注意力谱系：无 softmax、无 Q/K/V 三投影、无跨槽归一化权重、
无 Σ kᵀv 关联矩阵、无随 L 增长的表。借鉴来源是经典数据结构
（SimHash / LSH 位码、开放寻址定容表、多探针冲突消解），算子为
scatter_ + cummin + gather，整段训练与流式递推逐位一致
（fp32 实测 < 6e-7），且长序列训练无 Python 逐步循环。
淘汰规则对照（预注册证伪，2026-12-16）：受 Ledger 启发，对定容表做过
「最早写入 vs 最近一次出现覆写」的 3-seed 预注册对照，唯一差异是
sgc_h_first_write。高负载档（pairs=8 / filler=128 / vocab=128）覆写档三 seed
全崩到 0.0189（first 0.9655），触发 kill criteria ⇒ 默认仍是 insert-if-absent。
原因：Ledger 靠跨层中继让被删条目绕道存活，定容表没有中继，同桶 filler
覆写会直接冲掉真绑定。--hash-last-write 默认关，历史读数逐位可复现。
此对照只涉及淘汰规则，没有引入任何 attention 算子或 KV cache，
状态仍是 (S+1)(code_dim+tag_dim) 定容表。

## §7 等预算对照（原文）
对照口径：同参数量（非嵌入权重，±5%）、同 token 预算、配对验证窗、
多 seed 配对 bootstrap CI；synthetic 报告带 claim_eligible_real_corpus=false。
一句话：在合格的小规模口径下优于同预算 RoPE Transformer（当前主干
sgc + sgc_u_* 统一档），但优势有明确边界：128k 预算档显著劣于、
独立 paper 语料档方向偏输且统计不可分；sgc-h 单召回通路未追平；
规模化质量与定理级能力仍有明确差距；主干仍然叫 SGC，是因为 sgc-h 只是
SGC 的一个子类，不是另一套架构。
首张过全部闸门的真实语料等预算表见 docs/FIRST_FULL_GATE_TABLE.md：
「6 语种 UD 树库 char 词表、3 seeds、64k ...」<truncated> —— 表体截断，SKIP。
