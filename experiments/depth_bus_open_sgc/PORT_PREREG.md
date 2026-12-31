# P1 端口化预注册：把 gain=12 换成 Loom 形状端口 + MNorm（低风险）

> 本文件在**任何读数产出之前写定**。承接用户文档「四、值得融入什么」的
> **P1 端口化（低风险）** 档与上一轮 `WIRING_RANK_REPORT.md` 给出的出口
> （原语必须是按槽的向量端口而非标量门）。判据由 `port_check.py` 原样复算，
> 不按结果改判据、不挑档、不删失败记录。

## 0. 要验证的替换（产物前写死形状）

现状：`sgc_h_long` / `longctx_sgc_bench.Codec.chk` 的逐槽校验门是

```python
sigmoid(gain * (dot(a,b)/sqrt(TD) - 0.5/sqrt(TD))),  gain = 12.0   # 魔法常数
```

替换成 Loom MRead/MWrite 的 port 形状（文档 §二 3）：

```
x^r    = GELU(x W_1)                     # 冻结低秩特征，Dr=TD=8
dir    = unit(x^r W_2)                   # 归一化管方向（TD 维）
gv     = σ((x W_{g1}) W_{g2})            # 共享低秩**向量**门（TD 维，冻结）
port   = dir ⊙ gv + q̄ ⊙ gv               # 门管幅度 + 静态 port（冻结）
chk_port(slot_tag, port) = clip(0.5 + 0.5·(port · slot_tag), 0, 1)
```

门必须是**按槽的向量门**（P0 布线秩诊断已关闭"再加标量旋钮"路线），
不是标量 σ(w_g·x)；这与文档「原语必须是按槽的向量端口而非标量门」一致。

- **无 QKV、无 softmax、无跨槽归一化权重、无 (L×L) 打分矩阵、无 RoPE、
  无随 L 增长的 KV**；`purity.py` 三条守卫不动。
- **MNorm**：读出前对整张槽值表 `st["v"]` 做**一次** RMSNorm（不是每次读都归一），
  只界幅度、不改槽号与校验门；这是"稳住幅度漂移"的兑现点。
- 去掉 `gain=12` 这个 magic number；`gain=12` **只保留在对照臂**
  （`CollisionAwareHashArm(gain=12.0, theta=2.0)`，历史臂不删、不改写）。
- 冻结端口投影 W_1/W_2/W_{g1}/W_{g2}/q̄ 由全局种子派生，与 `Codec.probe`
  的冻结 LSH 同族、不可训练 ⇒ **可训练参数 0 增加**；共享低秩门生成器
  正是文档 §五「白拿的省钱手法」之一。

> **代次说明（产物前修订，发生在任何正式读数产出之前）**：初稿用标量
> `amp = σ(w_g·x)` 乘 `unit(dir+q̄)`。冒烟发现该标量门使 port 幅度恒
> ≈0.25、校验门恒 <0.5（结构性偏差），且**标量门与 P0 布线秩诊断
> "关闭标量旋钮路线"自相矛盾**。故改为文档原形的低秩**向量**门
> `gv=σ((xW_{g1})W_{g2})`，判据 H1–H6 一字未动；修订时
> `PORT_RESULTS.json` 尚不存在（仅有单次冒烟，未产出正式读数）。

### 无 torch 的诚实边界（必须随结论读）

本环境 `import torch` 失败 ⇒ **不改 `simplcore/core/arch/sgc_h_long.py` 的
torch 算子、不实例化 `GateCache`、不跑 97 个 torch 测试**。本轮是在
`longctx_sgc_bench` / `real_corpus_sgc_bench` 的**纯 numpy 机制对照台**上做
逐位同构的替换实验（复用它们的 `Codec` / `evaluate` / `Corpus` /
`fit_readout` / `eval_window` / `boot_ci` / `ARMS` 口径）。
"算子级落地"仍标 `NOT_EXECUTED`，只有本轮 H1–H6 全过才在报告里讨论下一步，
**不冒充已落地、不写入 mixer 白名单/注册表、不改 main**。

## 1. 臂与同预算

| 臂 | 说明 |
|---|---|
| `sgc-h-long`（基线） | `B.CollisionAwareHashArm(gain=12.0, theta=2.0, …)`，原样 |
| `sgc-h-long-port`（端口臂） | 继承上式全部旋钮，仅把 `codec.chk` 换成 `port_chk` + 读前 MNorm |

两台各自用**现成 bench 的产物前写定档位**（不挑档、全列出）：

- **① longctx 召回台**：`B.evaluate`，`Ls=[256,1024,4096]`、
  `pairs=[4,16]`、`seeds=3`（即 bench `--quick` 档参数；
  `n_train=24, n_eval=12`），`Codec(1000+sd)`。
- **② real_corpus 真实语料台**：`Corpus(corpus.txt, V=96)`，
  `Ls=[128,512]`、`n_train=12, n_eval=8`、`seeds=3`、`lam=1e-2`（即 bench
  `--quick` 档）；`Codec(3000+sd)` 且 `codec.E=unitvec(rng(9000+sd), V, D)`，
  与 bench 完全一致；`sgc-h-long` 的 `BLEND=0.1 / LOCAL_K=4 /
  LOCAL_GAIN=4.0 / POLE_GAIN=0.0` 两臂**逐项相同**。

## 2. 产物前固定的六条闸门

- **H1 纯度守卫**：`purity.py` 的 `scan_source_attention_free(simplcore/core)`
  0 命中；台内 AST 扫描端口臂无 `softmax` / `q_proj` / `k_proj` / `v_proj` /
  `RoPE` / `(L,L)` 打分矩阵 / 跨槽归一化权重；端口臂状态与 L 无关（P1 档）。
- **H2 参数量级不变**：可训练参数 **0 增加**；冻结端口标量 ≤
  `codec.probe` 冻结 LSH 探针标量（4×8×CD=512）；`state_bytes` 与基线
  **逐位相同**（O(1) 状态不变）。具体数字如实登记。
- **H3 去掉 magic number**：端口臂的 `port_chk`/`step` 源码不含
  `gain=12` / `12.0` / `check_gain` / `self.gain`；基线臂仍保留 `gain=12.0`
  （历史臂不删）。MNorm 每 token 恰好一次（代码扫描确认）。
- **H4 幅度漂移（MNorm 兑现）**：在 ② 的真实语料特征上，逐窗读出范数
  的变异系数 `cv = std/mean`；端口臂 cv ≤ 基线 cv（不放大漂移），
  且端口臂 `max/mean` 范数比 ≤ 基线。逐档全列出。
- **H5 现成 bench ① 召回不劣化**：端口臂 EM − 基线 EM 的**汇总逐窗配对
  bootstrap CI95 下界 ≥ −0.02**；逐档差全列出（不挑档）。
  是否"更高"如实登记，不作硬闸。
- **H6 现成 bench ② 真实语料不劣化 + 便宜**：端口臂 bpc − 基线 bpc 的
  **汇总逐窗配对 CI95 上界 ≤ +0.02**；`us_per_token` 比 ≤ 2.0×；
  `state_bytes` 逐位相同。逐档差全列出。

任一不满足 ⇒ 该闸判负并如实登记，不按结果改判据、不挑档、不删失败记录。

## 3. 边界（不可冲抵）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 规模化结论（文档「下一关」仍空白）。
- 2 vCPU / 无 torch / 无 GPU；`us_per_token` 是台内相对成本，
  绝对 wall-clock 不外推；L 档到 4096，远小于 32k / 128k / 1M。
- 不改 `registry.mixer_kinds` / `SimplCoreConfig` / `EXPECTED_GATES` /
  `.gitignore` / 任何 torch 算子 / 判据 / 主干 `main`；§9 不撤销，
  历史 `DENIED` / `NOT_EXECUTED` / `CLAIMS.md` 原表行不回填。
- 与 `purity_budget` 台、本轮深度轴七闸（G1–G7 5 PASS / 2 FAIL）、
  P0 布线秩诊断（TRIGGER）、`longctx_sgc_bench` / `real_corpus_sgc_bench`
  既有各台**并列登记、不冲抵**；G1–G7 结论不变。
- Loom 3.19–3.25× 是等价算力、同尺寸吞吐只有基线 85–95%；
  本台不宣称任何算力/吞吐倍率。
