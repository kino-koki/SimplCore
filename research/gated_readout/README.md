# gated_readout — query 条件对角读出门（附加研究模块）

> **基线**：本分支初次从 `main@0df6be6`（2026-12-11，`audit(attention): v48 ...`）切出，
> 第十五轮追加提交时云端 `main` 已前进到 `149f174`（`research(compat): R62 G9 ...`，
> 改动集中在 `docs/` 与 `scripts/`，与本目录**零路径重叠**，合并无冲突）。
> **改动范围**：始终只增改 `research/gated_readout/` 一个目录，
> **不修改 `simplcore/`、不改默认预设、不参与 `scripts/validate_imports.py` 的 8 项自检**。
> 模块**默认关闭**，需显式运行本目录脚本才会执行。纯 NumPy / CPU，无新依赖。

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

## 2. 与云端已有门控的区别（这一点最容易被误读）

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
> 本模块**不替代、不修改**那个结论：这里是**等参 toy 配对**（D=32、字符级、
> 600–1500 步），用来隔离「读出门」这一个变量，不是 1B 规模的训练对照。

## 3. 公平性设计（第十五轮修正过一次）

- 所有臂**参数集合严格相等**（`E/Wq/Wk/Wv/Wg/Wout/alpha/ks/kr/kt/kp/kb/b`），
  同初值、同批次、同 held-out，手写解析梯度 + Adam，有限差分校验。
- 主基线是**原始无门 softmax attention**（`attention_const`），
  每个 `(语料, seed, L, steps, lr)` **独立训练一次**并跨核复用。
- ⚠️ 初版曾让 attention 复用 sgc 训练出的 `Wout`，会虚假放大 Δ，
  已修正；这个坑写在这里是为了可审计。
- 单列 `attention_const` 是为了回答「是不是把基线削弱了」。

| 臂 | c 的产生 | 门 |
|---|---|---|
| `attention_const` | `softmax(Kh·q/√D) @ Vh` | 恒 1 → **原始无门 softmax attention** |
| `attention` | 同上 | `σ(Wg q)` |
| `sgc_const` | `kk @ Vh`（固定核） | 恒 1 → 常数门消融 |
| `sgc_gated` | `kk @ Vh` | `σ(Wg q)`（第十三轮） |
| `rmsgated_adaptive` | `kk @ Vh` | RMS + 可学习 α（**第十五轮**） |

## 4. 结果

| 轮次 | 产物 | 结论 |
|---|---|---|
| 十三 | `results_main_gated.json` / `main_gated.png` | 只改读出门即可让主干打平/赢 attention |
| 十四 | `results_main_gated_stress.json` / `main_gated_stress.png` / `复测结论.md` | 规模加压后**稳健真赢**；但打乱语料优势归零、核拟合误差反直觉 |
| **十五** | `results_round15.json` / `round15.png` / `复测结论_十五轮.md` | **两条边界同时冲破**，18 项核验全 OK |

第十五轮要点：

- **(B2) 打乱归零 → 统计打平**：8 seeds 同样本量复核，
  第十三轮机制 `+0.00196 [+0.00013,+0.00346]` 显著输 →
  第十五轮 `+0.00119 [−0.00080,+0.00320]` **打平**。
  改善主要来自共享 `b` 让 unigram 最优解可表达，不是靠减样本量。
- **(B1) 反直觉 → 度量错配**：拟合随机目标核的误差与下游相关性
  Pearson **+0.019**（无预测力），真变量是核记忆重心
  （Spearman **+0.936**）。任务驱动可学习核直接删掉伪度量。
- **全部优势保留**：real −0.2263 / markov −0.1157 显著赢；
  8seeds / L=128 / LR 三档复测全显著赢；状态仍 `0.617×` RWKV-4。

完整 append-only 记录：`总报告_十四轮.md`（保留供对照）与
`总报告_十五轮.md`（含 §35）。状态压缩与核容量边界见
`results_beat_rwkv4_v2.json`、`results_basis_capacity.json`。

## 5. 必须随结果一起报的边界

1. `Wg`、`α`、`b`、核参数都是**参数，不是常驻状态**；赢的是状态，
   不是参数量。状态总账仍是 `2·D + 960`。
2. `c` 仍与 query 无关 ⇒ **破的是线性读出与尺度不稳，不是获得内容寻址**；
   精确引用仍走 `memory/sidecar.py` 那类定容旁路。
3. shuffled 上是**打平不是赢** —— unigram 任务的理论上限就是打平。
4. 字符级 toy（real 61 类 / markov 32 类、D≤64、L≤128、≤1500 步）；
   真实语料 `equal_budget` 闸门、1B 规模、吞吐/FLOPs 轴**一项未补**。
5. 单核下 `M=1` 可精确复原；K 个独立振荡分量需 `M≈K`，状态 `2K·D`，
   K≥8 时不再优于 RWKV-4。见 `basis_capacity.png`。
6. toy `D=64` 状态仍 4.25× RWKV-4（常数旁路地板），赢只在 `D>480`。
7. 相关分析是描述性统计，不是因果证明；β 扫描是受控复现，
   不是第十四轮原核逐位重放。
8. **不写「优于 Transformer」**，只写「toy 等参配对下打平/赢，真实规模未验证」。

## 6. 复现

```bash
cd research/gated_readout
python3 gated_readout.py --quick       # 第十三轮自包含模块冒烟，约 20 秒
python3 gated_readout.py --full        # 默认配置复测，约 2 分钟
python3 main_gated.py                 # 第十三轮五臂 + 5 条契约
python3 main_gated_stress.py          # 第十四轮 10 配置压力复测，约 17 分钟
python3 round15.py --quick             # 第十五轮冒烟，约 15 秒
python3 round15.py --full              # 第十五轮完整复测，约 10 分钟
python3 finalize_round15.py            # 补跑 8-seed 专项 + 重算判据 + 重绘
python3 redraw_stress.py               # 从 json 重绘第十四轮总图
```

`real` 语料从仓库根 `corpus.txt` 读取；`markov` / `markov_shuffled`
由脚本生成，不依赖外部文件。

## 7. 目录

| 文件 | 说明 |
|---|---|
| `gated_readout.py` | **自包含可运行模块**（无 simplcore 依赖），含 5 条契约 |
| `round15.py` / `finalize_round15.py` | **第十五轮自包含复测**与 8-seed 汇总重绘 |
| `main_gated.py` | 第十三轮五臂端到端实验 |
| `main_gated_stress.py` / `redraw_stress.py` | 第十四轮规模压力 / 边界打破复测及重绘 |
| `results_*.json` | 全部原始读数、配对 bootstrap 与 18 项核验 |
| `*.png` | 配对 ΔNLL、状态总账、核容量边界、两轮总图 |
| `总报告_十四轮.md` / `总报告_十五轮.md` | append-only 完整记录（保留旧版供对照） |
| `复测结论.md` / `复测结论_十五轮.md` | 第十四 / 十五轮裁决与边界清单 |
| `PUSH_NOTE.md` | 本分支改动范围、提交链与凭证处置说明 |

## 8. 许可证

沿用仓库根 Apache-2.0。
