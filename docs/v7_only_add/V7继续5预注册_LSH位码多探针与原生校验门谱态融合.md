# V7 继续·5 预注册：冻结 LSH 位码 + 多探针（§6） / 原生校验门 + 谱态融合（§1.1 第一、四项）

日期：2026-12-25。承接《V7继续4收口_三路分离与高频碰撞淘汰》与用户贴来的
SimplCore README 全文（GitHub kino-koki/SimplCore）。

## 0. 为什么还能继续：两条 README 明确登记、V7 支线从未测过的机制

上一轮 G 档（+2 参数、θ=2 高频碰撞选择性淘汰）拿到八档最优单档：
bpt 5.1433、贪心 rep3 0.0986、3gram 0.1537、timing 0.917×。
但 G 的桶号仍是 `tok % S` 的直接取模，校验门仍是 `cos(E)` 近似。

**F1 README §6 原话**：「冻结 LSH 随机投影把压缩码打成位码 → 确定性桶号 →
单槽 gather 读出；冲突用**多探针与逐槽校验门**消解；算子为
`scatter_ + cummin + gather`，整段训练与流式递推逐位一致，
且长序列训练无 Python 逐步循环」。
V7 支线的 D/F/G 全部用 `tok % S` 单探针，**冻结 LSH 位码与多探针从未测过**。

**F2 README §1.1 第一/四项原话**：
第一项「**严格逐槽校验门**：tag 单位化后 `sigmoid(gain·(dot/√t − 0.5/√t))`，
gain=12，压住云端默认 bias=0 时碰撞槽约 0.64 的半幅放行」；
第四项「**谱态融合（sgc_blend）**：SGC 阻尼振荡基二阶 IIR 的读出与哈希读出相加，
**未命中时平滑退回谱态**；沿用 `_content_residual` 注入通路，不是新算子」。
G 的 `cos(E[jq],E[vq])` 是近似形式，且没有未命中退回谱态的显式项。

两档都是「另加一条通路 / 原地融入 / 缺省逐位不变」，**零新增可训参数**
（LSH 投影由固定 seed 生成、不训练；gain/√t/sgc_blend 全常数）。

## 1. 四条不变量（与前三轮逐字相同，跑前写死）

```
I1 仅仅是新增：不改原有任何参数/算子/超参/语料/采样/判据；
   新增权重取零时 prob/loss/梯度/生成与 FixedV7 逐位相同（max_abs=0.0）
I2 不破纯度：新增核系数全常数 ⇒ LTI/Toeplitz；无 Q/K/V 三投影、
   softmax 成对打分、跨槽归一化权重、RoPE/位置表、随 L 增长 KV、
   输入依赖状态转移；读出是固定维向量直接注入
I3 保持便宜：状态与 L 无关、O(1) 流式递推、训练侧无新增 Python 逐步循环、
   us/step 不显著恶化
I4 能力等一切：原 Toeplitz 对偶 / 输入依赖写入门 / SwiGLU / tied head /
   局部卷积 / gradcheck / 两台旋钮 / 既有全部结论一字不动
```

「解决所有问题」仍拆 6 格，**门槛逐字沿用 v7_style，不因 G 变好而改判据**：
```
Q1 val bpt 优于 5.2344
Q2 3gram 优于 0.1399
Q3 L5 按前 6 档逐字相同标准（语义连贯）
Q4 n_new=640 的词率/3gram 相对 160 不劣化（阈值 −0.02）
Q5 等算力：us/step 不显著恶化
Q6 贪心稳健：贪心 rep3 相对 0.6949 改善（不用解码侧修复）
```
额外**只作描述性报告**的对照：相对 G 档（bpt 5.1433 / rep3 0.0986 /
3gram 0.1537 / timing 0.917×）的差，不升级为判据。

## 2. 两档设计（唯一变量 = 新增通路，跑前写死，不按结果加档）

### 档 H：G + 冻结 LSH 位码 + 多探针冲突消解（零新增可训参数）

```
R: (d_code, n_bits) 由固定 seed=20261225 生成一次，冻结不训练
code  = E[tok][:, :, :d_code]          压缩码（对 E stop-gradient）
bits  = sign(code @ R) ∈ {−1,+1}       冻结 LSH 位码，n_bits=8
base  = Σ_j (bits_j>0)·2^j            确定性位码 → 桶号
jq_p  = (base + PROBE[p]) % S          P=4 多探针，PROBE 为固定常数偏移
对每个 p 独立做 G 档的高频碰撞前缀表（scatter_+cummin/maximum.accumulate+gather）
read  = (1/P)·Σ_p [ chk_p · E[vq_p]/√(cnt_p+1) ]   固定维向量直接注入
x3    = x3 + h_g · read
```

- **新增可训参数：0**（仍只有 G 的每层 1 个 `h_g`，共 2 个）；
  R / PROBE / n_bits / d_code / gain / θ 全为常数，不训练、不网格搜。
- chk 沿用 G 的 `sigmoid(12·(cos−0.5)) × tag 匹配门`，不引入打分矩阵；
  多探针是**多个固定维读出向量的确定性平均**，仍是「固定维向量直接注入」，
  不是「对历史 token 动态生成权重再加权求和」。
- 训练侧全向量化，**无 Python 逐步循环**；状态 `(S,)`×2 与 L 无关
  （探针共享同一张定容表，不复制表）。
- 与 README §6「多探针与逐槽校验门消解冲突」逐条对应。

### 档 I：G + 原生严格校验门 + 未命中平滑退回谱态（零新增可训参数）

```
t = tag_dim = d_code
tag = E[tok][:, :, :t] / (||E[tok][:, :, :t]|| + eps)   tag 单位化
chk = sigmoid(12·( dot(tag_query, tag_slot)/√t − 0.5/√t ))
      × tag 匹配门（G 的常数因子）
read_hash = chk · E[vq]/√(cnt+1)
read = read_hash + (1−chk)[:, :, None] · (0.1 · ys_flat)
       ↑ sgc_blend=0.1 常数；未命中时平滑退回谱态
x3 = x3 + h_g · read
```

- **新增可训参数：0**；gain=12、√t、sgc_blend=0.1 全常数。
- `ys_flat` 是**本层已有的 SGC 阻尼振荡基二阶 IIR 读出**（`ys_gated` 前的
  谱态读出），复用现有通路，不是新算子；`(1−chk)` 是逐槽标量门，
  不构成跨槽归一化权重或成对打分矩阵。
- 与 §1.1 第一项「tag 单位化后 sigmoid(gain·(dot/√t − 0.5/√t))」和
  第四项「未命中时平滑退回谱态」逐条对应。

### 公共契约
与 A–G、`v7_style` 逐项一致：`FixedV7`（梯度已修）/ d=48 / R=2 / K=3 /
2 层 / rho=0.90 / seed=11 / BPECorpus(corpus.txt,1024) /
语料 sha `21ad1ad6d6ebdf46`（236,283 token）/ val 11,686 token /
B=4 / L=32 / steps=24000 / Adam lr=3e-3 / token 预算 3,072,000 /
生成 n_new=160, temp=0.9, top_k=12, rep_penalty=1.15, seeds=(7,11,23,41) /
quality 正确顺序 / checkpoint 最终 step24000 / L5 判据不动。

## 3. 每档必报（E0–E8）与总判定规则（与前三轮逐字相同）

```
E0 缺省逐位不变   E1 gradcheck(3 seeds×3)   E2 纯度(源码级+行为级)
E3 便宜(状态与 L 无关 / 对偶 / 因果性扰动 / 无 Python 逐步循环 / us per step)
E4 训练曲线与终点   E5 生成(4 seeds 原文 + quality + 结构)
E6 长程扫描 640   E7 贪心稳健   E8 L5 同标准判定
```
```
「新增有效且不破约束」 ⇔ E0–E3 全过 且 Q1/Q2 至少一格改善
                         且 Q3–Q6 无显著恶化
「解决所有问题」       ⇔ Q1–Q6 六格全过（含 L5 PASS）
```

## 4. 明确不做

- 不改原有任何参数/算子/超参/语料/采样/判据/GATES/词表/val/门槛
- 不新增矩阵/投影可训参数/打分/归一化权重/位置表/KV cache；
  不引入输入依赖状态转移
- 不网格搜、不按结果调 n_bits / P / PROBE / gain / θ / sgc_blend / steps、
  不新增第三档
- 不按 val 挑 checkpoint、不早停、不拼档、不挑 seed
- 不把 V7 历史支线冒充当前主干 `sgc`、不回写 README / CLAIM_STATUS
- 不冲抵或删除既有全部结论与边界
- 不宣称 ≥10M token / 350m/1b/3b，不冒充 torch 主干实测

## 5. 结果登记

落盘 `v7_cont5_H.json` / `v7_cont5_I.json` + 权重 + 日志 + ckpt；
报告 I1–I4、E0–E8、Q1–Q6 逐格数值与 PASS/FAIL、
**「解决所有问题」直答**、不成立时剩余缺口精确清单（不包装、不硬凑）。
