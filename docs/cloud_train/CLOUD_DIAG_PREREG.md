# 云端真训负向结果排查预注册（2026-12-26）

## 0. 用户质疑与排查目标

用户问「看看是不是哪些地方不对劲，应该会是正向结果啊？」。本轮**不改判据、
不改仓库源码、不改语料**，只做源码核验 + 跑前写死的消融/等算力档，
定位负向读数里哪些是**实验设计问题**、哪些是**真实机制结论**。

基准：`CLOUD_TRAIN_REPORT.md`（HEAD 6f30157、tiny 夹具、200 步、
3-seed 配对 `main−base` val_loss +0.5418 CI [0.5339,0.5464]、慢 12.29×）。

## 1. 源码核验已发现的三处「不对劲」（先静态确认，再用消融量化）

1. **`sgc_blend` 不是「加 0.1 份谱态」，而是把谱态主输出整体乘 0.1。**
   `sgc_h_long.py:288-293`：`base_scale.fill_(sgc_blend)`、`content_scale.fill_(1.0)`；
   `sgc.py:724` `y = self._scale_base(y)` ⇒ `hsgc.py:416` `y * base_scale`。
   建模台表 `sgc_blend=0.1` ⇒ 谱卷积混合输出被压到 1/10，哈希读出全幅进残差。
   冻结+ridge 口径下 ridge 头可重新标定；端到端真训下无此标定。
2. **两臂不止差开关，还差初始化与核归一化。**
   `registry.py:233 _build_sgc_h_long` 硬编码 `init_mode="linear"`、
   `kernel_norm="analytic_l2"`；基础 `_build_sgc` 用 config 的
   `sgc_init_mode=logfreq` / `sgc_kernel_norm=none`。
   ⇒ 报告里「唯一变量是 §1.1 开关」不严谨，**须纠正为「CLI 唯一变量，
   构建器另有两处固定差异」**。这是 NAMING_POLICY 的「原地融入」实现选择，
   README §5 恰好推荐 linear+analytic_l2，不是代码 bug，但影响对照归因。
3. **`warmup=200 == max_steps=200`**：两臂全程处于 warmup，lr 从 1.5e-6
   线性升到 3e-4，从未进入稳态 lr。200 步 / 102.4k token 对 50 万参数
   极不充分；开关档还多一条要学的通路。⇒ 等步数可能系统性不利于新通路。

链路复核（确认非误读）：`registry._build_sgc_h_long → LongContextHashSGC`
继承 `HashAddressedSGC._content_branch`（`hsgc.py:422` 调 `self.mem.forward`），
`LongContextHashSGC.__init__` 把 `self.mem` 覆盖为 `LongContextHashMemory`，
其 `forward` 是 `for t in range(L): step()` ⇒ 12.3× 训练侧退化有源码依据。

## 2. 消融档（唯一变量逐项分离，均 seed=1337，其余契约不变）

```
COMMON = --config configs/ci/tiny.yaml --data-dir data/processed/demo
         --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20
```

| 档 | override | 目的 |
|---|---|---|
| **D1** | `enabled=true sgc_blend=1.0`（其余表全 0） | 检验 `base_scale=0.1` 是否质量负向主因 |
| **D2** | `enabled=true`（全表 0，`base_scale=0`，纯哈希主干） | 检验哈希通路本身 |
| **D3** | `enabled=true sgc_blend=0.1`（其余表全 0） | 分离 local_read 4/4 的贡献 |
| **D4** | `sgc_init_mode=linear sgc_kernel_norm=analytic_l2`（不开开关） | 量化构建器两处固定差异对基础档的影响 |
| **D5** | 不开开关，`--max-steps 2460`、`--warmup 200` | **等算力对照**：main 档 206s ≈ base 档 2460 步 |

判据（跑前写死，描述性）：
- `A` 若 D1 显著优于 main 档 ⇒ 谱态被压到 0.1 是主因；
- `B` 若 D4 与基础档有明显差 ⇒ 初始化/核归一化差异需从归因中扣除；
- `C` 若 D5 的 val_loss 优于/接近 main 档 ⇒ 负向结论受等步数口径限制；
- `D` **等算力下 main 档仍差** ⇒ 负向是真实机制结论，不是实验设计造成。
- 不因某档好看就宣布「正向结果成立」；tiny 夹具任何数字不得升级为质量宣称。

## 3. 明确不做

- 不改 configs / 主干源码 / README / CLAIM_STATUS / NAMING_POLICY
- 不改判据、不调 lr / seq / 语料 / seed 来「做出正向」（D5 只改 steps，
  是预算对等，不是调参；warmup 保持 200 不动）
- 不用 tiny 夹具数字声称质量、追平、超越、可用 LM
- 不冲抵 README 云端两条实证线、两台旋钮表、冻结+ridge 口径与定理级边界
