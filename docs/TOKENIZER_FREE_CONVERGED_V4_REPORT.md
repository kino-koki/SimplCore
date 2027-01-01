# 「删除 tokenize」单变量消融报告（equal_symbol 口径）

> 由 `scripts/tokenizer_free_bench.py` 生成。唯一变量：**是否存在拟合字符词表 + OOV 折叠**。
> 两臂 `V=256`、`make_params` 逐位一致，同文本/同切分/同 seeds/同优化器；评估统一 **bits per byte (bpb)**。
> 预算口径：**equal_symbol** — 两臂同 seq / 同 eval_len（等 FLOP；char 臂覆盖更多原始字节）。

## 预注册判据结果（不挑档）

| 语料档 | char bpb | 无 tokenize bpb | 差 (no−char) | CI95 | 配对窗赢 | 判定 |
|---|---|---|---|---|---|---|
| ascii | 3.5585 | 3.5774 | +0.0188 | [+0.0035, +0.0350] | 33/72 | 删 tokenize 更差 |
| unicode | 1.0671 | 1.5930 | +0.5259 | [+0.4667, +0.5862] | 1/72 | 删 tokenize 更差 |

- `ascii`：闭合 ASCII（bytes_per_char=1.0），检验删除 tokenize 的**纯代价**，不体现多语种收益。
- `unicode`：ASCII + 中文 + 全角 + emoji 压力档；char codec 拟合 train 后 val 出现大量新码点
  → OOV 折叠，无 tokenizer 的字节词表闭合、任意 Unicode 可逆。**不宣称所有 tokenizer 都这么差**。

## 口径陷阱与可逆性硬判据

**bpb 直接比较有偏差**：char 臂评估的是「OOV 折叠后」的文本，熵更低，
再除以原始字节数会虚低其 bpb；无 tokenizer 臂评估的是完整原始字节流。
因此加回「区分被折叠码点所需的最小信息量」作为 char 臂**乐观下界**（非精确值）：

| 语料档 | char OOV 率 | 不同 OOV 码点 | char bpb | 乐观下界 | 无 tok bpb | byte 低于下界 |
|---|---|---|---|---|---|---|
| ascii | 0.0000 | 0 | 3.5585 | 3.5585 | 3.5774 | 否 |
| unicode | 0.0427 | 22 | 1.0671 | 1.2069 | 1.5930 | 否 |

- `ascii`：char 往返精确=True，无 tokenizer 往返精确=True。闭合档两者都可逆；
- `unicode`：char 往返精确=False，无 tokenizer 往返精确=True。压力档 char 因 OOV 折叠**不可逆**，丢失码点区分度；

**硬判据结论**：删除 tokenize 在闭合性（256 字节词表、零拟合）、
零 OOV、任意 Unicode 严格可逆上**严格更优**——这是数据结构层的确定性性质，
与 bpb 质量读数各自成立、不得冲抵。SGC 的 O(1) 状态与 FFT 训练使它比
attention（O(L²)、需 tokenizer 压缩 L）更能承受字节流变长，这是
「有可能更强」的结构性理由；本台规模下**尚未兑现为质量胜利**（见上表），
需等算力 200M 真机同预算对照与 SGC 原生活跃字节掩码等后续优化。

## 公平与纯度

| 项 | 值 |
|---|---|
| 两臂 V | 256（嵌入/非嵌入/输出头形状与初值逐位一致） |
| 非嵌入参数偏差 | 0% |
| 优化器/预算 | Adam lr=0.003 / steps=250 / seq(基准)=64 / seeds=[0, 1, 2] |
| 预算口径 | equal_symbol：两臂同 seq / 同 eval_len（等 FLOP；char 臂覆盖更多原始字节） |
| 评估 | bits per UTF-8 byte；相对位置分位数配对窗（非逐字节对齐） |
| 架构 | sgc 臂 v3 稳态增益归一；LTI / O(1) 状态 / 无 attention 算子 |

- `ascii`：val 4800 字节；char 拟合 59 符号、OOV 率 0.0000、1.000 字节/符号；no_tokenize 拟合 0（256 闭合）、OOV 0.0000、1.000 字节/符号。
- `unicode`：val 2808 字节；char 拟合 96 符号、OOV 率 0.0427、1.363 字节/符号；no_tokenize 拟合 0（256 闭合）、OOV 0.0000、1.000 字节/符号。

## 边界（不因任何一档获胜放宽）

- 两档各自成立、不得互相冲抵或只引用有利档
- unicode 是压力档（固定小词表拟合 train 后 val 大量新码点），不宣称所有 tokenizer 都这么差
- 本台规模小于 V3 端到端真训，不进 ICML 200M 主表，不与 V1/V2/V3 冲抵
- equal_symbol 与 equal_byte 是两种预算口径，各自成立、不得冲抵
- bpb 与 bpc 不同口径，不得混报；char 臂 bpb 评估的是 OOV 折叠后文本，存在虚低偏差，已量化乐观信息损失下界
- 可逆性是硬判据（闭合 256 字节词表 / 零 OOV / 严格往返），与 bpb 质量读数各自成立、不得冲抵
- 无 tokenizer 路径仍受固定状态饱和与 1M token SNR<1 定理级边界约束

§9 诚实边界不撤销；本台是机制消融，不是规模化质量实证。
