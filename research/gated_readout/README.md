# gated_readout — query 条件对角读出门（附加研究模块）

> **基线（本次交付）**：`research/gated-readout-round18` **直接基于云端最新
> `main@722af41c`** 构造，树 = 最新 main 全量 + 本目录叠加，是「本次开发 ×
> 云端最新版本」的融合产物。历史分支 `research/gated-readout-round14`
> （`ce4138f`，基于 `0df6be6`）**原样保留不动**，也同步追加了第十六～十八轮产物。
> 两侧改动零路径重叠，无文件冲突；语义是否重叠见
> `INTEGRATION_SPEC.md` §6（**未核实**）。
> **改动范围**：始终只增改 `research/gated_readout/` 一个目录，
> **不修改 `simplcore/`、不改默认预设、不参与 `scripts/validate_imports.py` 的 8 项自检**。
> 模块**默认关闭**，需显式运行本目录脚本才会执行。纯 NumPy / CPU，无新依赖。
> ⚠️ **尚未提供 PyTorch 运行时实现**（沙盒无 torch），见 `INTEGRATION_SPEC.md`。

---

## 1. 与主架构口径对齐

沿用主 README 的定义，不另造名词：

- **SimplCore** 是架构名，**SGC（SpectralGlobalConv）** 是序列 mixer，不是架构名；
- 无 Q/K/V、无 softmax、无 RoPE、无位置嵌入表、无 KV cache；
- 训练走 FFT、推理走 O(1) 二阶 IIR 递推，整段前向与流式递推是同一算子；
- 纯度由 `simplcore/core/arch/purity.py` 三层断言守护；
- **主 README 的默认状态口径不变**：`M=64, D=1024` 每层约 524 KiB。
  本模块里的 `M=1, D=32` 是**研究性压缩配置**，只用于机制对照，
  **不是生产预设，不覆盖主默认值**。

## 2. 与云端已有门控的区别（最容易被误读）

主 README 已有两种「门」，本模块是第三种，别混：

| 位置 | 门 | 作用 |
|---|---|---|
| 主 README §1 | **内容门控输入** | 写入侧，调制送进谱卷积的输入 |
| 主 README §5 `sgc_multi_scale` | **按尺度分组读出门** | G 段时间尺度之间的混合，默认关 |
| **本模块** | **query 条件逐通道对角读出门** | 门由当前 query 决定，作用在谱卷积输出 `c` 上 |

第十五轮最终形式（**递推一行不改**）：

```
递推（不变）  c = Σ_s k_s(ρ,θ,φ,β) · v_s     固定谱核，LTI，状态 2·M·D
k_u ∝ ρ^u · (β + sin(θ(u+1)+φ))               β=0 逐位等价于第十三轮原核
归一（新）    ĉ = c / rms(c)
门强度（新）  α ∈ R^D 可训练，初值 1；α=0 严格退回常数读出
读出（新）    h = s · ĉ ⊙ [0.5 + α ⊙ (σ(Wg q) − 0.5)]
logits        = h · Wout + b                   b 所有臂共享
```

门与核参数都**不进递推** ⇒ LTI / 训练侧 FFT 对偶 / O(1) 状态 / 严格因果 /
纯度三层全部原样保住；被破掉的只有「query 无关的线性读出」与「输出尺度不稳」。

> 云端 `v48` 已做过「与全序列 softmax attention 公平对照」并补齐 FLOPs 轴。
> 本模块**不替代、不修改**那个结论：这里是**等参 toy 配对**，用来隔离
> 「读出门」这一个变量，不是 1B 规模的训练对照。

## 3. 公平性设计（第十五轮修正过一次）

- 所有臂**参数集合严格相等**（`E/Wq/Wk/Wv/Wg/Wout/alpha/ks/kr/kt/kp/kb/b`），
  同初值、同批次、同 held-out，手写解析梯度 + Adam，有限差分校验。
- 主基线是**原始无门 softmax attention**（`attention_const`），
  每个 `(语料, seed, L, steps, lr)` **独立训练一次**并跨核复用。
- ⚠️ 初版曾让 attention 复用 sgc 训练出的 `Wout`，会虚假放大 Δ，已修正；
  这个坑写在这里是为了可审计。
- 第十六轮 MQAR 里 attention 用固定温度 8（标准 softmax temperature，
  所有 attention 变体一致）；one-hot 内积若除 √V 会压成近似均匀，
  任务就无效。SGC 系不用 scores，不受影响。

---

## 4. ⚠️ 两条轴必须分开报（第十六轮口径修正）

此前报告把两件事都写成「主干赢 attention」，**有过度承诺风险，已修正**：

| 轴 | 任务 | 主干表现 | 靠什么赢 |
|---|---|---|---|
| **LM 质量轴** | bigram / markov / 字符语料，顺序与二阶统计 | 第十三 / 十五轮**显著赢**原始 softmax attention | query 条件对角读出门 |
| **内容寻址轴** | MQAR `key→value` 精确指向 | 仍 **~0.36**（chance 0.125，attention 1.000），门控**零增益** | **必须靠旁路**（1.000） |

第十六轮 4 seeds 同构 MQAR 的净增益：
`sgc_const 0.3554` → `sgc_gated 0.3585` → `rmsgated_adaptive 0.3565`，
相对常数读出 **+0.0010**；`sgc_assoc_sidecar` **1.0000**。

> 这与旧版 0.1-α README「逐字精确指向是 O(1) 状态的结构性劣势……
> 精确引用走 `memory/sidecar.py` 三层旁路，O(1) 状态定位为选择性寻址器」
> **逐字一致**。**那个信息论上限从未被推翻，只是被定位**：它约束主干，
> 不约束旁路，也不约束 LM 质量轴。

### ⚠️ §38（第十八轮）收窄了上表第一行的适用范围

上表判定成立的前提是**「只改读出端、递推不动」**。第十八轮**改了递推本身**：
把 rank-1 标量累加器换成 `(r+1)·D` 个谱指纹桶的关联状态
`C ← ρC + φ̃_t⊗v_t`，读出 `h = λ·c1 + (1−λ)·φ_qᵀC[1:]` ——
核权重被 query-key 指纹内积调制，**信息源随 query 改变**，
不再是「对单一固定摘要做对角重加权」。

| 证据 | r=0 纯 SGC 对照 | r=16 |
|---|---|---|
| 同历史异 query joint EM | **0.000** | **0.958** |
| key 置换后 EM | 0.020→0.005（不受影响） | 1.000→0.040 |

⇒ **主干获得了软 / 低秩内容寻址，旁路可删，架构回到单一 O(1) 状态**。
但 **信息论下界本身没破**（EM 由 `n/r` 决定），且纯 assoc 主干在 900 步
充分训练后三语料全部显著输 attention，**必须叠第十五轮读出才不退化**。
要 EM>0.95 需 r≥16 ⇒ 状态 `17·D`，反超 RWKV-4 4.25×。
所以「两轴必须分开报」的纪律不变：**能寻址 ≠ 质量打平**。
详见 `复测结论_十八轮.md` / `总报告_十八轮.md` §38。

**对外口径（替换此前所有版本）**：

> 「把选择性寻址器并入谱卷积递推：主干按 query-key 指纹内积调制核权重，
> 同一段历史对不同 query 读出不同关联摘要，架构回到单一 O(1) 状态、旁路可删；
> 在 toy 等参配对的 LM 质量轴上仍稳健优于原始 softmax attention
> （顺序结构被破坏时收敛到统计打平）。精确召回仍受 `n/r` 信息下界约束，
> 且端到端质量需要第十五轮的读出机制托底。真实规模验证一项未补，
> 不写优于 Transformer。」

## 5. 结果

| 轮次 | 产物 | 结论 |
|---|---|---|
| 十三 | `results_main_gated.json` / `main_gated.png` | 只改读出门即可让主干在 LM 轴打平/赢 attention |
| 十四 | `results_main_gated_stress.json` / `main_gated_stress.png` / `复测结论.md` | 规模加压后**稳健真赢**；但打乱语料优势归零、核拟合误差反直觉 |
| 十五 | `results_round15.json` / `round15.png` / `复测结论_十五轮.md` | 两条边界冲破，18 项核验全 OK，状态仍 `0.617×` RWKV-4 |
| **十六** | `results_round16.json` / `round16.png` / `复测结论_十六轮.md` | **两轴分离 + 四轴等预算审计**，15 项核验全 OK |
| **十七** | `results_round17.json` / `round17.png` / `复测结论_十七轮.md` | **逐件归因推翻第十五轮结论**（学核主导 real、四件协同守 shuffled），11 项全 OK |
| **十八** | `results_round18.json` / `round18.png` / `复测结论_十八轮.md` | **寻址器并入递推、旁路可删**，四条可证伪预测全命中，14 项全 OK |

第十六轮还补上了报告里反复欠的 **FLOPs / 参数 / 状态 / 耗时四轴**：
SGC 主干 `0.50×` attention 算力、状态 128 B 且与 L 无关；
门划算条件 `L > D`（D=2048/L=8192 时 sgc+gate 为 attention 的 `0.62×`）；
关联旁路 `5.33×` 算力且 `V²` 不可扩展，**如实登记为贵**。
第十七轮补参数账（真实宽度 +0.023%）、FLOPs 粗账、L=256/V=128 proxy。
第十八轮把定容旁路并入主干，状态回到**单一** `(r+1)·D` 对象。

完整 append-only 记录：`总报告_十四轮.md` / `十五轮` / `十六轮`（均保留供对照）、
`总报告_十八轮.md`（含 §35–§38）。接口对齐规范：`INTEGRATION.md` /
`INTEGRATION_SPEC.md`。

## 6. 必须随结果一起报的边界

1. **两轴分开**（见 §4）。第十六轮判定「主干不能内容寻址」只在**递推不动**时成立；
   第十八轮改递推后主干获得**软 / 低秩内容寻址**，但精确召回仍受 `n/r` 下界，
   且纯 assoc 主干三语料全输，必须叠第十五轮读出。**能寻址 ≠ 质量打平**。
2. `Wg`、`α`、`b`、核参数都是**参数，不是常驻状态**；第十五轮状态总账
   `2·D + 960`，第十八轮最小配置为 `2·D`（r=1）。
3. shuffled 上是**打平不是赢** —— unigram 理论上限就是打平。
4. 字符级 toy（real 61 类 / markov 32 类 / MQAR V=8，D≤64，L≤128，≤1500 步）；
   真实语料 `equal_budget` 闸门、1B 规模、GPU 吞吐轴**一项未补**。
5. 关联矩阵旁路 `V×V` 在 `V=32000` 时 `1.024e9` 元素不可行；
   定容哈希槽方案见前几轮。
6. 单核下 `M=1` 可精确复原；K 个独立振荡分量需 `M≈K`，状态 `2K·D`。
7. toy `D=64` 状态仍 4.25× RWKV-4（常数旁路地板），赢只在 `D>480`。
8. 相关分析是描述性统计；第十六轮是**同构任务**，不是旧版探针逐位重放
   （recency 下 0.422 与旧版 0.427 接近属巧合）。
9. **沙盒无 torch，没有 PyTorch 运行时实现，也没跑主仓库 8 项自检。**
10. **不写「优于 Transformer」**。

## 7. 复现

```bash
cd research/gated_readout
python3 gated_readout.py --quick       # 第十三轮自包含模块冒烟，约 20 秒
python3 gated_readout.py --full        # 默认配置复测，约 2 分钟
python3 main_gated.py                 # 第十三轮五臂 + 5 条契约
python3 main_gated_stress.py          # 第十四轮 10 配置压力复测，约 17 分钟
python3 round15.py --quick             # 第十五轮冒烟，约 15 秒
python3 round15.py --full              # 第十五轮完整复测，约 10 分钟
python3 finalize_round15.py            # 补 8-seed 专项 + 重算判据 + 重绘
python3 round16.py --quick             # 第十六轮冒烟，约 5 秒
python3 round16.py --full              # 第十六轮完整，约 25 秒
python3 round17.py --quick             # 第十七轮逐件归因冒烟
python3 round17.py --full              # 第十七轮完整 ≈8 分钟
python3 round18.py --quick             # 第十八轮冒烟 ≈10 秒
python3 round18.py --probe             # 只跑机制探针
python3 round18.py --full              # 第十八轮完整 ≈4.5 分钟
python3 finalize_round18.py            # 重算判据 + 重绘
python3 redraw_stress.py               # 从 json 重绘第十四轮总图
```

`real` 语料从仓库根 `corpus.txt` 读取；`markov` / `markov_shuffled` /
MQAR 由脚本生成，不依赖外部文件。

## 8. 目录

| 文件 | 说明 |
|---|---|
| `gated_readout.py` | **自包含可运行模块**（无 simplcore 依赖），含 5 条契约 |
| `round15.py` / `finalize_round15.py` | 第十五轮自包含复测与 8-seed 汇总重绘 |
| `round16.py` | **第十六轮两轴复核 + 四轴审计**（纯 NumPy） |
| `round17.py` | 第十七轮逐件归因 + 参数/算力账 |
| `round18.py` / `finalize_round18.py` | **第十八轮主干内容寻址**与判据汇总 |
| `main_gated.py` | 第十三轮五臂端到端实验 |
| `main_gated_stress.py` / `redraw_stress.py` | 第十四轮规模压力复测及重绘 |
| `results_*.json` | 全部原始读数、配对 bootstrap 与核验清单 |
| `*.png` | 配对 ΔNLL、状态总账、核容量边界、三至十八轮总图 |
| `总报告_十四/十五/十六/十八轮.md` | append-only 完整记录（保留旧版供对照） |
| `复测结论*.md` | 第十四 / 十五 / 十六 / 十七 / 十八轮裁决与边界清单 |
| `INTEGRATION.md` / `INTEGRATION_SPEC.md` | 与主架构接口对齐规范（含未做事项清单） |
| `PUSH_NOTE.md` | 改动范围、提交链与凭证处置说明 |

## 9. 许可证

沿用仓库根 Apache-2.0。
