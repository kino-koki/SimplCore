# 物理极限阶梯 L0–L7（v2，修正 v1 的热力学口径）

> 复算：`python3 scripts/limits_ladder.py`（纯标准库，不依赖 torch / GPU）。
> v1 见 `docs/PHYSICAL_BOUNDS.md`。本稿**不新增任何质量主张**，全部为解析推导。

## 0. v2 相对 v1 的三处实质修正

1. **Landauer 用错**：v1 假设「每 FLOP ≥1 bit 不可逆」得 `E_min=17 J`。
   Bennett (1982) 证明逻辑可逆计算不在 FLOP 处耗能，只惩罚**净擦除的信息量**。
   正确值 `≈1.06 nJ`，小 **1.61×10¹⁰ 倍**。
2. 补 **L0 量子层**（Margolus-Levitin / Bremermann / Lloyd）与 **L2 信息论层**。
3. 损耗清单改为**严格连乘恒等式**：`2.000×2.857×1.538=8.796` 精确还原
   `103.9h→913.7h`，脚本断言 PASS。

## 1. 阶梯总表（7B / 141.4B tok / 8×H800 SXM）

| 层 | 极限 | 数值 | 可达性 |
|---|---|---:|---|
| L0 | 量子速度 `ops ≤ 2E/(πħ)` | `6.037e33 op/(s·J)`；`t_ML=1.75e−16 s` | 不约束 |
| L1 | 热力学 `E ≥ ΔI·kTln2` | **1.06 nJ / 1.88e−13 s** | **物理不可达** |
| L2 | 信息容量 `D_max=N·b/h` | 33.3B（状态）/ 7.5B（实证记忆） | 是约束 |
| L3 | 算法 `C=6ND=5.921e21 FLOPs` | `c/(6N)=0.9876` | **当前模型硬墙** |
| L4 | 硬件下限 FP8/MFU=1/u=1 | **103.9 h = 831 GPU·h** | 渐近不可达 |
| L5 | 工程可达 FP8/MFU.45/u=1 | **230.9 h = 1847 GPU·h** | **可达目标** |
| L6 | MoE 激活比 0.15 | 63.9 h = 512 GPU·h | 可达，已非全参 7B |
| L7 | 当前基线 BF16/MFU.35/u.65 | 913.7 h = 7310 GPU·h | 现状 |

## 2. L0 · 量子极限不约束

Margolus–Levitin：`#ops/sec ≤ 2E/(πħ)`，`2/(πħ)=6.037e33 op·s⁻¹·J⁻¹`
（Seth Lloyd, *Computational capacity of the universe*，MIT）。
8 卡 5600 W → `3.381e37 ops/s` → 完成 `C` 的量子最短时间 `1.75e−16 s`。
Lloyd 1 kg 终极笔记本 `E=mc²` → `5.43e50 ops/s`；
Bremermann `c²/h = 1.356e50 bit·s⁻¹·kg⁻¹`。
**比工程极限宽松约 19 个数量级**，对排期与架构选择无信息量。

## 3. L1 · 热力学（更正）

`k_B T ln2 = 2.871e−21 J/bit`（300 K）。Bennett (1982)：计算可逻辑可逆，
耗散只发生在**初始化 / 净擦除 / 输出**。因此

```
I_in  = D·h;   I_w = N·b;   ΔI = max(0, I_in − I_w)
E_min = ΔI · k_B T ln2
```

`h` 取英文 BPE 经验区间 2.4 / 3.4 / 4.4 bit/token
（0.6–1.1 bit/char × ~4 char/token，经验估计非严格测量），`b=16`（bf16 权重状态）。

| h | I_in (bit) | ΔI (bit) | E_min (J) | @5600 W |
|---:|---:|---:|---:|---:|
| 2.4 | 3.393e11 | 2.262e11 | 6.49e−10 | 1.16e−13 s |
| **3.4** | **4.807e11** | **3.676e11** | **1.055e−9** | **1.88e−13 s** |
| 4.4 | 6.220e11 | 5.089e11 | 1.461e−9 | 2.61e−13 s |

**数字 CMOS 上不可达**：Adam 非线性 / 随机舍入 / 激活覆写 / `coef` 覆写都逻辑不可逆；
Bennett 可逆化需保存全部中间态再逆计算，空间 `O(T)`；绝热准静态驱动与训练时间尺度冲突。

## 4. L2 · T8 容量瓶颈【条件命题】

若权重信息容量 `I_w` bit、语料每 token 固有信息 `h` bit，则无损记忆最多处理
`D_max = I_w/h` 个 token；`D > D_max` 时训练**必为有损压缩/泛化**。

| 口径 | I_w | D_max(h=3.4) | 实际 D | 过训练比 |
|---|---:|---:|---:|---:|
| 状态 `N·16bit` | 1.131e11 bit (14.1 GB) | 33.3B | 141.4B | 4.25× |
| 实证 `N·3.6 bit/param` | 2.545e10 bit (3.18 GB) | 7.5B | 141.4B | 18.9× |

按 20 tok/param、3.6 bit/param，**每 token 记忆预算 = 0.18 bit**，
而语料固有 2.4–4.4 bit → 差 13–24 倍。

推论：① 不可约损失 `E` 就是这个差额的物理表现；
② 过训练（Llama3 214 tok/param、BitNet 2000 tok/param）不是浪费，是信息瓶颈下用有损压缩换泛化；
③ 数据质量杠杆提高的是**每 token 有效 `h`**，不是堆 token。

⚠️ `h` 与 3.6 bit/param 均为外部经验值，T8 不能升级为定理。

## 5. 逐项归零损耗账本

L4→L7 只有三项，连乘恒等（脚本断言 PASS）：

| 项 | 因子 | 能否归零 | 物理原因 |
|---|---:|---|---|
| 精度 BF16→FP8 | 2.000× | 可（T3：须 FP32 master + 细粒度量化的 DeepSeek-V3 式方案） | 989→1979 TFLOPS |
| MFU 1.00→0.35 | 2.857× | 部分 | T5 roofline + T7 通信 + 非矩阵乘算子；Llama3 405B 实测 38–43% |
| u 1.00→0.65 | 1.538× | 可 | 断点/评测/数据管线，纯工程 |

`103.9 × 8.796 = 913.7 h` ✔

**不参与连乘、处理不当会额外叠加**：fp32 FFT 常数税 1.057×（IIR 状态须 fp32）、
通信暴露 1.11×（T7 下界 0.0618 s/step，`B_global≥36,800 tok` 压到 10%）、
**误开全 checkpointing 1.333×（T1：6ND→8ND，不要开）**、6ND 参数项 1.000×（硬墙）。

MFU=1 渐近不可达：roofline（FFT 算术强度 `0.625log₂n` ≪ ridge 295.2）+ 通信下界 +
RMSNorm/门控/路由共同吃掉至少 55–62%。`0.45` 是诚实上限。

## 6. 「真正达到物理极限」的严格回答

- **字面极限（L0/L1）** = 1.06 nJ / 0.2 ps，数学可定义、**工程不可达**；逼近需换计算范式
  （可逆训练算法 + 绝热/可逆硬件 + 存内计算 + 光互连），不是优化问题。
- **当前计算模型的真正极限（L3/L4）** = `5.921e21 FLOPs` / **831 GPU·h / 103.9 h**，
  由 T1 的 6ND、T5 roofline、T7 通信下界三条硬墙夹住。
- **工程可交付最深处（L5）** = **1847 GPU·h / 230.9 h**。

**正确表述**：已把当前计算模型内的损耗逐项归零，并证明剩余每一项都有明确物理原因；
**不能**写「已到物理极限」。

## 7. 可落地归零清单（映射仓库）

| 动作 | 位置 | 预期 | 约束 |
|---|---|---|---|
| BF16→FP8 + 细粒度量化 + FP32 累加 | `training/train/` | 2× | T3；FFT 核单独保高精度 |
| `fft_dtype:float32` → 混合精度 | `tuan-*.json` 预设 | ~5.4% | IIR 递推状态恒 fp32（`scaling.py` 注释） |
| `logfreq`→`hybrid`/`error_aware` | `arch/sgc.py`、`NUMERICAL_STABILITY.md` §4 | 消除 cond≈1.2e16 空转 | 需 A/B |
| **不要**开 `grad_checkpoint` | 预设 `false` | 避免 +33% | T1：6ND→8ND |
| `--train-chunk` 块间 detach | 训练主路径 | 显存 O(chunk) | 不改 FLOPs，改有效 D |
| Adafactor 8B/参数 | `training/train/optim.py` | 显存减半 | 不改 FLOPs |
| global batch ≥36,800 tok | 启动参数 | 通信 ≤10% | T7 |
| Muon（权重衰减 + RMS 对齐） | `training/train/optim.py` | ~2× 样本效率（Kimi Moonlight 经验） | 不可与 FP8/MoE 连乘 |
| 去重/质量过滤/OTR 20–50 | `scripts/pack_text_corpus.py` 上游 | 提高有效 `h` | T8，不改 6ND |
| FFN 侧 MoE（r=0.15） | `simplcore/unity/` | 512 GPU·h | ⚠️ 现有 `sgc-r` 只作用 mixer 注入端，**对 6ND 零影响** |

## 8. 升级为实证定理所缺

与 `docs/ARCH_VERDICT.md` §5 一致：① GPU 吞吐基线（L∈{2k,8k,32k}）；
② 真实语料等预算对照（参数偏差 ≤5%、≥1B tok、多 seed、配对 CI）；
③ 跨 30M/100M/1B 拟合 `L(N,D)`；④ needle @128k/1M 验 T4；
⑤ FP8/MoE/Muon 逐级实测，禁止经验倍率连乘。
**新增**：`h` 与 3.6 bit/param 必须在本架构上自测一次，T8 才成立。
