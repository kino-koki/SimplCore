# 接回云端主实现：最小改动与真实限制

> 这份文档回答「研究模块怎么并进 `simplcore/core/arch/sgc.py` 的默认配置」。
> 基线：`main@6fc3953`（`R63 跨 5 seed 稳健 + 发布方差量化`，主链 210/210）。
> **本目录里的实验全部是 M=1 / D=32 的 toy，不是生产预设**；
> 下面把「能直接照搬的」和「需要重新设计的」分开写，不假装即插即用。

---

## 1. 云端已有的三种门（别重复造）

| 位置 | 已有机制 | 本模块关系 |
|---|---|---|
| 主 README §1 | **内容门控输入**（写入侧） | 不动 |
| 主 README §5 `sgc_multi_scale` | **按尺度分组读出门**（G 段混合，默认关） | 不动 |
| 本模块 | **query 条件逐通道对角读出门** | 新增，第三种 |

云端 `R62 G9` 还加了「影子门 / router 训练对照」、`R63` 加了回滚可逆性契约，
都在 `docs/` 与 `scripts/`，**与本目录零路径重叠**。

## 2. 能直接照搬的（纯读出端，递推一行不改）

以 mixer 输出 `c`（已完成谱卷积 + 短卷积 + 瞬时项 + 残差）为界：

```python
# --- 新增，默认关闭 ---
if cfg.sgc_gated_readout:
    chat = c / (c.pow(2).mean(-1, keepdim=True).sqrt() + eps)   # RMS 归一
    g    = torch.sigmoid(q @ Wg.T)                              # q 复用现有 query 投影
    mix  = 0.5 + alpha * (g - 0.5)                              # alpha: (D,), 初值 1
    h    = ks * chat * mix                                       # ks: 标量, 初值 1
else:
    h    = c                                                     # 零回归：逐位等价历史路径
logits = h @ Wout + b                                            # b 在 lm head，不在 mixer
```

对应到第十七轮的统一框架：

| 开关 | 参数 | 初值 | 关闭时的行为 |
|---|---|---|---|
| RMS 归一 | 无 | — | `chat = c` |
| 门强度 | `alpha (D,)` | 1 | `α≡1` ⇒ `mix = g` |
| 输出尺度 | `ks (1,)` | 1 | `ks=1` |
| 共享 bias | `b (V,)` | 0 | `logits = h@Wout` |
| 可学习核 | `ρ,θ,φ,β` | 现有点 | 核冻结 |

**总开关 `sgc_gated_readout=False` 时必须 `h = c`**（连门都不加），
这才与云端 `sgc_multi_scale` 的「关闭时与历史路径逐位等价」同口径。

## 3. 不能直接照搬的（如实写，别硬套）

1. **M=64 的多极点核 ≠ toy 的 M=1 单核**
   toy 里核是 `k_u ∝ ρ^u·(β+sin(θ(u+1)+φ))`，只有 4 个可学习标量。
   云端默认是 **M=64 组阻尼振荡极点**（`M=64, D=1024` 每层约 524 KiB 状态）。
   把 `β` 直流偏置套回去，需要决定：给每组极点各一个 β，还是只对主极点加、
   其余保持原值。这两种在 1B 规模上的行为**本目录完全没验证过**。
2. **`Wg` 的 D² 参数**
   toy D=32 时是 1024 个，占比可忽略；D=2048 时是 4M 个，
   相对 1B 模型仍小，但**这是参数不是状态**，不能记进「O(1) 状态」的功劳。
   可复用云端已有的内容门投影，避免新增一份 D²。
3. **`b` 属于 lm head，不属于 mixer**
   第十七轮证明 shuffled 的改善主要来自所有臂共享这个 bias。
   如果云端 lm head 本来就有 bias，那这一项**已经存在**，无需新增，
   第十五轮「加 b 才打平」的结论在云端配置下可能自动成立 —— 需先查
   `simplcore/core/model` 的输出头再下结论。
4. **训练侧 FFT 对偶**
   门与 RMS 都在读出端、核仍不随输入/时间变 ⇒ LTI 未破，对偶成立。
   但若按第 1 条给每组极点加可学习 β，**训练中核在变**，
   FFT 卷积核就需要按 step 重算；缓存策略要重新设计。
5. **算力轴**
   第十七轮只给了每 token 的粗量级 FLOPs 账（`O(D+V)`，与 L 无关），
   **不是实测吞吐**。云端 `v48` 的 FLOPs 轴（L=8192 贵 44.86×）是另一套口径，
   两者不互相销账，合并前必须实测。

## 4. 合并路径（零冲突）

```
本分支:  0df6be6 → 0ff6e90 → ce4138f → (第十七轮提交)
main:    0df6be6 → 445061c → 149f174 → 6fc3953
```

`main` 三次新提交改动全在 `CHANGELOG.md` / `docs/` / `scripts/`，
**与 `research/gated_readout/` 零路径重叠**，`git merge main` 不会产生冲突。

```bash
git fetch origin
git checkout research/gated-readout-round14
git merge origin/main            # 预计零冲突
git diff --stat 0df6be6..HEAD    # 应只有 research/gated_readout/
```

若要把研究模块提升为运行时代码，应另开分支、另做 `scripts/validate_imports.py`
8 项自检 + 等预算真实语料闸门，**不要在本研究分支直接改 `simplcore/`**。

## 5. 接回前必须补的三项（本目录一项没做）

1. 真实语料 `equal_budget`：同参 ±5%、同 token、配对验证窗、多 seed、吞吐一起过
2. 1B 规模 / 0.2M→1B scaling 曲线
3. M=64 多极点 + 可学习 β 的 FFT 核重算与吞吐实测

**红线**：在完成这三项之前，本目录所有结论只写
「toy 等参配对下打平/赢」，不写「优于 Transformer」，不写「已可上线」。
