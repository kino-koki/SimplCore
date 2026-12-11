# gated_readout — query 条件对角读出门（附加研究模块）

> **基线**：本分支从 `main@0df6be6`（2026-12-11，`audit(attention): v48 ...`）切出。
> **改动范围**：只新增 `research/gated_readout/` 一个目录，**其余 1854 个文件字节不变**，
> 不修改 `simplcore/`、不改默认预设、不参与 `scripts/validate_imports.py` 的 8 项自检。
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
| **本模块** | **query 条件逐通道对角读出门** | `h = c ⊙ σ(Wg q)`，门由当前 query 决定 |

```
递推（不变）  c = Σ_s k_{L-s} · v_s     固定阻尼振荡核，LTI，FFT/IIR 双形式
读出（新）    h = c ⊙ σ(Wg q)
```

门**不进递推** ⇒ LTI / 训练侧 FFT 对偶 / O(1) 状态 / 严格因果 / 纯度三层
全部原样保住；被破掉的只有「query 无关的线性读出」这一条。

> 云端 `v48` 已做过「与全序列 softmax attention 公平对照」并补齐 FLOPs 轴。
> 本模块**不替代、不修改**那个结论：这里是**等参 toy 配对**（D=32、字符级、
> 1000–1500 步），用来隔离「读出门」这一个变量，不是 1B 规模的训练对照。

## 3. 公平性设计

四臂**参数严格相等**（`E/Wq/Wk/Wv/Wg/Wout` 全同），同初值、同批次、
同 held-out，唯一变量是 `c` 怎么产生。手写解析梯度 + Adam，有限差分校验。

| 臂 | c 的产生 | 门 |
|---|---|---|
| `attention_const` | `softmax(Kh·q/√D) @ Vh` | 恒 1 → **原始无门 softmax attention** |
| `attention` | 同上 | `σ(Wg q)` |
| `sgc_gated` | `kk @ Vh`（固定核） | `σ(Wg q)` ★ |
| `sgc_const` | `kk @ Vh` | 恒 1 → 常数门消融 |

单列 `attention_const` 是为了回答「是不是把基线削弱了」。

## 4. 结果

- 第十三轮默认配置：`results_main_gated.json` / `main_gated.png`
- 第十四轮规模压力与边界打破：`results_main_gated_stress.json` /
  `main_gated_stress.png` / `复测结论.md`
- 状态压缩与适用边界：`results_beat_rwkv4_v2.json`、`results_basis_capacity.json`
- 完整 append-only 记录：`总报告_十四轮.md`

**一句话结论**：主干在 toy 等参配对下**稳健优于原始 softmax attention**
（8 seeds / L≤128 / D≤64 / LR 三档 / 核分量 K≤4 全部显著赢），
同时状态账仍优于 RWKV-4；但优势依赖序列顺序结构（打乱即归零），
且这是机制可行性，**不是系统级质量结论**。详见 `复测结论.md`。

## 5. 必须随结果一起报的边界

1. `Wg` 引入 **D² 个参数，不是常驻状态**；赢的是状态，不是参数量。
2. `c` 仍与 query 无关，门只是对角调制 ⇒ **破的是线性读出，不是获得内容寻址**；
   精确引用仍走 `memory/sidecar.py` 那类定容旁路。
3. 字符级 toy（61/32 类词表、D=32、L=32–128、4–8 seeds、1000–1500 步）；
   真实语料 `equal_budget` 闸门、1B 规模、吞吐/FLOPs 轴**一项未补**。
4. 单核下 `M=1` 可精确复原；K 个独立振荡分量需 `M≈K`，状态系数 `2K·D`，
   K≥8 时不再优于 RWKV-4。见 `basis_capacity.png`。
5. toy `D=64` 状态仍 4.25× RWKV-4（常数旁路地板），赢只在 `D>480`。
6. **不写「优于 Transformer」**，只写「toy 等参配对下打平/赢，真实规模未验证」。

## 6. 复现

```bash
cd research/gated_readout
python3 gated_readout.py --quick     # 冒烟，约 20 秒，纯 NumPy
python3 gated_readout.py --full      # 默认配置复测，约 2 分钟
python3 main_gated.py               # 第十三轮五臂 + 5 条契约
python3 main_gated_stress.py        # 第十四轮 10 配置压力复测，约 17 分钟
python3 redraw_stress.py            # 从 json 重绘复测总图
```

`--full` 的 `real` 语料从仓库根 `corpus.txt` 读取；`markov` / `markov_shuffled`
由脚本生成，不依赖外部文件。

## 7. 目录

| 文件 | 说明 |
|---|---|
| `gated_readout.py` | **自包含可运行模块**（无 simplcore 依赖），含 5 条契约 |
| `main_gated.py` | 第十三轮五臂端到端实验 |
| `main_gated_stress.py` / `redraw_stress.py` | 第十四轮规模压力 / 边界打破复测及重绘 |
| `results_*.json` | 全部原始读数与配对 bootstrap |
| `*.png` | 配对 ΔNLL、状态总账、核容量边界、复测总图 |
| `总报告_十四轮.md` | 十四轮 append-only 完整记录 |
| `复测结论.md` | 第十四轮复测裁决与边界清单 |
| `PUSH_NOTE.md` | 本分支的改动范围与凭证处置说明 |

## 8. 许可证

沿用仓库根 Apache-2.0。
