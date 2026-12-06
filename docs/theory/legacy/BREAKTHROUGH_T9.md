# 冲线：T9 把 6ND 下界降到 4ND

> 复算：`python3 scripts/breakthrough_check.py`（纯标准库）。
> 与 `PHYSICAL_LIMITS.md` 的 v2 口径逐位自洽（6N 档 = 230.85 h / 103.88 h）。

## 0. 冲掉的是「前提」不是「定律」

v2 把 `6ND` 称为硬墙，前提是「一阶梯度 + **全局链式反向传播** + 全参稠密
+ 每 token 一次前向」。全局链式反传是**算法选择**，不是物理定律。

## 1. T9【可证定理】

设 `L` 层、`ΣN_l=N`。

```
全局 BP : fwd 2N + dgrad 2N + wgrad 2N = 6N
局部目标: fwd 2N + dgrad  0 + wgrad 2N = 4N   ← 链式项消失
```

> 在「全参稠密 + 每 token 一次前向 + 每步更新全部参数」模型类下 `C ≥ 4ND`；
> `6ND` 仅在额外要求全局链式误差传播时成立。∎

| 范式 | 系数 | 工程档(FP8/MFU.45/u1) | vs 6ND |
|---|---:|---:|---:|
| 全局 BP | 6N | 230.9 h / 1847 GPU·h | 基线 |
| **单次前向局部监督** | **4N** | **153.9 h / 1231 GPU·h** | **−33.3%** |
| 局部 + 稀疏更新 n≪N | ≈2N | 77.0 h / 616 GPU·h | −66.7%，非全参 from-scratch |
| 误开全 checkpointing | 8N | 307.8 h | +33.3% |

硬件下限：`6N→103.9 h` / **`4N→69.3 h (554 GPU·h)`** / `2N→34.6 h`。

## 2. 陷阱：Forward-Forward 不省算力

Hinton FF 需 positive + negative **两次前向**：`4N + 2N = 6N`，与 BP 同阶。
它省的是显存与 backward locking，不是 FLOPs。
冲线要用**单次前向局部监督**一支：
- LBP：逐层自编码器重构、标准输入，相对 CNN-BP 省显存 48%；
- SLL：FLOPs `O(N²L)→O(NLC)`，MNIST/CIFAR 同设置下略超 BP；
- GN-DGL：宽度分组 + stop-gradient 协调，6 组 VGG6a 89.8%→91.9%。

## 3. 代价：locality 的质量账【必须 A/B】

Cornell Tech《The Price of Locality》证明局部目标有两个结构性失效：
① 并发局部更新导致层间表示分布漂移 → error floor；
② 层表示 pairwise 核随深度指数收缩到秩一，有效容量**不随深度增长**
（BP 链式信号保留每层多样性）。故 **ppl gap 随 L 单调恶化是理论预测**。

| 判据 | 内容 |
|---|---|
| 测法 | `L∈{4,8,18,36}` 各跑 4ND vs BP，同参数同 token，配对 CI |
| 接受 | `L=36` 差 ≤5% 且 32K 外推不掉点 |
| 拒绝 | gap 随 L 单调显著增大 → 4ND 仅限浅层/端侧 |
| 额外风险 | SGC 是跨序列 FFT 全局算子，长程结构逐层累积，对层间无梯度耦合可能比 Transformer 更敏感 |

**4ND 是算力下界的突破，不是质量等价的证明。**

## 4. 显存红利

无需存全部 `L` 层激活到 backward：7B / seq4096 / bf16
`1.06 GB → 0.029 GB`，**省 36×**。
仓库 `--train-chunk` 的块间 detach 已是**时间维度局部学习**；
推广到**深度维度**就是 T9，不是从零造。

## 5. 条件乘积（严禁当预算）

| 组合 | 工期 | 成立条件 |
|---|---:|---|
| 4ND 基线 | 153.9 h | T9 + 质量 A/B 通过 |
| ×MoE r=0.15 | 42.6 h | FFN 侧条件计算，总参 7B / 激活 ~2B |
| ×MoE×Fano 状态 | 10.0 h | 再加 D→33.3B |
| ×MoE×Fano 实证 | 2.26 h | 再加 D→7.5B，**纯理论下界** |

后两行是数学对象不是排期；减 D 会直接伤 loss（T8：过训练是为泛化）。

## 6. 逼近 L1 的物理载体（已流片，非科幻）

| 载体 | 增益 | 能耗 |
|---|---:|---:|
| 数字 CMOS 现状 | 1× | 1.842e10 J |
| 模拟存内**全口径**(含ADC/DAC) | ~10× | 1.84e9 J |
| 模拟存内阵列口径(宣传值) | ~1000× | 1.84e7 J |
| 绝热可逆 CMOS 路线图 | ~4000× | 4.61e6 J |
| L1 Landauer | 1.75e19× | 1.055e−9 J |

实测依据：NSFC 1T1R 氧化铪忆阻阵列 7.58 pJ/bit（检测）/ 9.65 pJ/bit（LDPC），
较最优 ASIC 优 2.5–11.4×；Vaire Ice River 22nm CMOS 绝热谐振器能量回收因子
**1.77**（电容阵列）/ **1.41**（移位寄存器），>1 即验证；可逆计算理论上限 4000×，
路线图 10–15 年。

瓶颈：模拟阵列实际精度普遍 <8 bit，IR-drop / 器件漂移 / DAC-ADC 误差主导，
继续压能效的杠杆在 ADC 位数与分时复用。
**局部学习恰好对噪声模拟硬件友好**（无须全局梯度同步、可 in-situ 训练）——
T9 与换载体是同一条路的两半。

## 7. 在 SimplCore 上落地

1. `training/train/` 加 `local_objective` 分支：每层接轻量局部 head
   （下一 token 局部投影 / 谱重构），`stop_gradient` 阻断下游；复用 `--train-chunk` detach 语义。
2. 用 `core/eval/equal_budget.py` 的配对窗口 + bootstrap CI 跑 `4ND vs BP`，
   同参数(±5%)、同 token、多 seed，报 `unqualified_claim_permitted`。
3. 深度扫描 `L∈{4,8,18,36}` 验 §3 单调性——**这是 4ND 能否进主预算的唯一判据**。
4. 不改架构、不改 mixer、不加路由，只换训练范式，归因干净（符合 `ARCH_VERDICT.md` §5）。
5. 别做：不要开 `grad_checkpoint`(6N→8N)；不要拿 FF 双前向宣称省算力；
   不要把 §5 条件乘积写进预算表。

## 8. 边界

`6ND→4ND` 是**放宽前提**不是推翻 T1；`2ND` 只对稀疏更新/解析训练成立，
已非全参 from-scratch；L1 仍差 `1.75e19×`。
**冲线是否成立由配对 A/B 判定，不由公式判定。**
