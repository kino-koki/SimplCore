# 语言模型「是否真的学到内容」实测报告

> 由 `scripts/lm_learnability_bench.py` 生成。同语料、同参数账、同优化器、
> 同 200 步 × 3 seeds 口径；唯一差别是 `arch_v4` 结构修复开关。

## 用户报告的问题被实测复现

「现在的架构实测语言模型根本学不到任何内容」——**成立**，但表现比
「loss 不降」更隐蔽：

| 指标 | 修复前 | 修复后 (arch_v4) |
|---|---|---|
| held-out bpc | 4.0000 | **3.3938** |
| 相对 unigram 熵 (4.7627) | −0.7627 | **−1.3689** |
| 教师强制 top-1 | 0.2539 | **0.3394** |
| 采样 distinct-3 (t=0.8,k=20) | 0.8467（不塌缩） | 0.7663 |
| 采样 unigram TV (t=1.0) | 0.1012（不偏离） | 0.1319 |
| **采样 top-3gram 命中 (t=1.0)** | **0.1281（判据 FAIL）** | **0.2739** |
| 采样 top-3gram 命中 (t=0.8,k20) | 0.2312 | 0.4523 |
| **学到内容（5 项硬判据）** | **False** | **True** |

修复前 loss 从 5.9524 降到 3.9115 bpc，**看起来在学**；但贪心生成立刻
塌成固定循环：

```
'I:\n\nARUS:\nThe and ot hea nte ha teh at hea nto urte ha teh at hea nto urte ...'
```

贪心最长重复子串 351/400、distinct-3 仅 0.108。更隐蔽的是**采样**看
着像英文（`'S::

oot hete.

MAcRSIec,
SA: dwee fan smon ...'`），
unigram 分布与 distinct-3 都正常，但落到语料真实 top-200 3-gram 的命中率
只有 **0.1281**（判据 <0.20 判负），修复后是 0.2739。也就是说模型只学到
浅层 unigram 统计 + 拼凑式伪词，**没有可用的逐 token 表征与真实模式绑定**；
只看 loss 或只看 distinct-3 都会漏掉这一点。

## 根因（三条，均可复现）

1. **输出近似常数**：修复前 logits std ≈ 0.019（62 类 softmax 几乎均匀），
   tied 输出头 `E.T` 主要在学习 unigram 先验，序列混合几乎不影响输出。
2. **无残差、无逐位置非线性**：`h = out`（`residual=False` 默认）让 mixer
   输出完全替换输入，token identity 丢失；整条路径除 sigmoid 门外近似线性。
   梯度范数里 `theta` 恒为 0（按设计是架构常数、不进计算图），
   `E` 与 `W` 有梯度但表达力不足。
3. **贪心解码固有退化**：即使修复后，贪心仍会锁死在最高频模式
   （`'the the the...'`，最长重复 385）。这是**解码策略**问题，不是模型能力；
   生产服务默认 `temperature=1.0` 采样，本来就不用贪心。

## 修复：arch_v4（零新增参数，三臂公平）

在 `production_train_bench.py` 加 `arch_v4=True` 开关，对三臂**同等地**套用：

- pre-RMSNorm（无参）→ mixer → 残差
- 逐位置 GLU FFN（**复用 W1..W3，零新增参数**）→ 残差
- final RMSNorm（无参）→ tied 输出头

参数账逐位不变（仍是 32800 非嵌入）；`arch_v4=False` 时逐位回到原行为，
V1/V2/V3 历史读数不受影响。logits std 从 0.019 升到 0.279。

## 修复后的采样生成（t=0.8, top-k=20）

```
"NIUS: thand:\nVhar the wor nad to he an this the the\nane nod sher'd han
 mom helathas ade coll ing akse, word at ghe the sot id haen wini wis pour,\nGon "
```

（t=1.0）
```
"TNoo wis meterd mathe wor jairsugee an; hou the sad\nenot macledend han
 hof ghirse: a bre mare', dadvincuspecath enatis, noan me apathar you meteh fio "
```

已有戏剧人名前缀、换行、标点、大小写、词边界与空格分布；unigram TV
0.13~0.18 接近语料，3-gram 落在语料 top-200 的命中率 0.27~0.45。
这是 32K 非嵌入参数 / 字符级 / 200 步能得到的合理上限，**不是**「会写英文」。

## 硬判据与边界

`learns_content` = 五项同时成立：低于 unigram 0.5 bpc 以上、两种采样都不塌缩、
采样 unigram TV < 0.35、学到真实 n-gram（t=1.0 3-gram 命中 > 0.20）、
教师强制优于 unigram 1.1 倍。修复前**在「学到真实 n-gram」一项判负**
（其余四项本来就过），修复后五项全过；由第 62 项门禁锁死，防止回归。

- 贪心最长重复 385 **如实登记**，不隐藏、不拿采样结论冲抵；
- `theta` 梯度恒 0 按设计登记为架构常数，不冒充可训练参数；
- 本台是 tiny 单变量机制诊断，**不进 ICML 200M 主表**，不与 V1/V2/V3
  端到端真训表、机制对照台、条件计算算力台冲抵；
- §9 诚实边界不撤销，工程断言 100% ≠ 整体生产可用度 100%。
