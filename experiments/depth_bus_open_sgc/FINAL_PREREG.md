# 最终迭代预注册：端口化的两处判负修复与归因分解

> 本文件在**任何正式读数产出之前写定**。承接 `PORT_REPORT.md` 给出的两个
> 具体修法，作为本分支**最后一轮迭代**：把"MNorm 只对占用槽归一"与
> "port 校验门解析校准"拆成可归因的多臂，用比上一轮更严的判据
> I0–I8 一次性钉死结论。判据由 `final_port_check.py` 原样复算，
> 不按结果改判据、不挑档、不删失败记录、不冲抵既有台。

## 0. 要修什么（上一轮已证，不是猜测）

`PORT_REPORT.md` 的 4 PASS / 2 FAIL 中，两处判负有明确机制：

1. **H4 幅度漂移**：`MNorm` 照搬 Loom 稠密矩阵版的"对整张 M 做 RMSNorm"，
   但 `st['v']` 是 S=128 槽稀疏哈希表、空槽恒 0 ⇒ 全表 RMS 随占用槽数变化，
   把占用槽幅值放大约 √(S·CD/占用数)，实测读出范数 cv 0.018→0.39。
   **修法 M**：只对占用槽归一 `st['v'][occ] /= RMS(st['v'][occ])`，
   放大因子与占用数无关。
2. **H5 召回下降**：上一轮 `chk = clip(0.5+0.5·(port·slot_tag))` 把向量门
   `gv` 的幅度混进校验分数、判别边界贴在 0.5，门统计偏离原
   `σ(12·(sim−bias))`。
   **修法 C**：对 `unit(port)` 与 `unit(slot_tag)` 的余弦用解析软化门
   `chk = σ(κ·(cos − 0.5))`，其中

   ```
   κ = 1.5 · √TD                       # TD=8 ⇒ 4.2426，纯维度派生量
   ```

   **推导（产物前）**：原门 `σ(12·(dot/√TD − 0.5/√TD))`
   = `σ((12/√TD)·(cos − 0.5))`；当 TD=8 时 `12/√8 = 3√2 = 1.5√8`，
   即 `12/√TD ≡ 1.5·√TD` **仅在此维度成立**。
   ⇒ gain=12 这个"魔法常数"其实是维度派生斜率 `1.5·√TD` 在 TD=8 的特例；
   用 κ 重写后**代码里不含 12.0 字面量**，且匹配值 σ(κ·0.5)=0.893、
   非匹配值 σ(−κ·0.5)=0.107、判别边界 cos>0.5 与原门**解析同构**。
   这是把 magic number 换成可解释结构量，不是按结果调参、不是换皮放宽。

## 1. 五臂分解（同预算、同 codec、同 seed、同冻结投影）

单一真源 `final_port_probe.py` 参数化 `mnorm_scope ∈ {full, occupied}`、
`chk_mode ∈ {clip, cosine}`；`__init__` 的冻结投影生成顺序与上一轮
`port_probe.py` **逐位相同**（W1→W2→Wg1→Wg2→qbar，RNG_PORT 不变），
保证 v1 臂逐位复现上一轮读数。

| 臂 | MNorm | 校验门 | 角色 |
|---|---|---|---|
| `sgc-h-long` | 无 | `codec.chk`（gain=12） | 历史基线，不删不改 |
| `sgc-h-long-port-v1` | full | clip | 上一轮失败形状复现对照 |
| `sgc-h-long-port-occ` | **occupied** | clip | 隔离修法 M 的贡献 |
| `sgc-h-long-port-cal` | full | **cosine** | 隔离修法 C 的贡献 |
| **`sgc-h-long-port-occ-cal`** | **occupied** | **cosine** | **最终候选**（两处都修） |

两处修法都只作用于**读出/校验原语**：无 QKV、无 softmax、无跨槽归一化
权重、无 (L×L) 打分矩阵、无 RoPE、无跨 token 矩阵递推；
`purity.py` 三条守卫不动，可训练参数 0 增加，`state_bytes` 与基线逐位相同。

### 无 torch 的诚实边界

本环境 `import torch` 失败 ⇒ **不改 `simplcore/core/arch/sgc_h_long.py`、
不实例化 `GateCache`、不跑 97 个 torch 测试**（`NOT_EXECUTED`）；
本轮是 `longctx_sgc_bench` / `real_corpus_sgc_bench` 纯 numpy 机制对照台上
的逐位同构替换实验。**算子级落地与规模化真训仍不在本轮范围**。

## 2. 产物前写定的档位（扩展档，全列出不挑档）

- **① longctx 召回台**：`B.evaluate`，`Ls=[256,1024,4096]`、
  `pairs=[4,8,16]`、`seeds=3`、quick 档 `n_train=24, n_eval=12`，
  `Codec(1000+sd)`。相比上一轮多 `pairs=8` 三档（9 cells）。
- **② real_corpus 真实语料台**：`Corpus(corpus.txt, V=96)`，
  `Ls=[128,512,1024]`、`n_train=12, n_eval=8`、`seeds=3`、`lam=1e-2`；
  `Codec(3000+sd)` 且 `codec.E=unitvec(rng(9000+sd), V, D)`，与 bench
  完全一致；`BLEND=0.1 / LOCAL_K=4 / LOCAL_GAIN=4.0 / POLE_GAIN=0.0`
  五臂逐项相同。相比上一轮多 `L=1024` 一档。

## 3. 产物前固定的九条闸门

- **I0 台架一致性**：`port-v1` 在与上一轮 `PORT_RESULTS.json` **共同档位**
  （6 个 recall 档、2 个 quality 档）上的 EM / bpc 与上一轮
  `sgc-h-long-port` **逐位相同**（4 位小数）。证明新台架没有偷偷改口径、
  没有按结果重写 v1。
- **I1 纯度守卫**：`purity.py` 的 `scan_source_attention_free(simplcore/core)`
  0 命中；最终候选类 AST 无 softmax/QKV/RoPE/`(L,L)` 打分/跨槽归一化权重；
  P1 档、状态与 L 无关。
- **I2 参数与状态配平**：可训练参数 0 增加；冻结端口标量 ≤
  `codec.probe` 标量（512）；**逐台逐档** `state_bytes` 与同台基线相同。
- **I3 去 magic number + MNorm 每 token 一次**：最终候选类代码不含
  `gain=12` / `12.0` / `check_gain` / `self.gain`（字符串常量与注释不参与，
  与 `purity.py` 源码守卫同口径）；基线臂 `gain=12.0` 保留；
  MNorm 调用次数 == step 次数。
- **I4 幅度漂移（修法 M 兑现）**：② 的每档，最终候选读出范数 cv ≤ 基线 cv
  且 max/mean ≤ 基线；`port-occ`、两处单修臂的 cv 全列出（归因用）。
- **I5 召回不劣化（修法 C 兑现）**：① 的汇总逐 seed 配对差
  最终候选 − 基线，bootstrap CI95 下界 ≥ **−0.02**；9 个档的逐档差全列出；
  是否"更高"如实登记，不作硬闸。
- **I6 真实语料 + 便宜**：② 的汇总逐窗配对 bpc 差 CI95 上界 ≤ **+0.02**；
  每档 `us_per_token` 比 ≤ 2.0×；`state_bytes` 逐位相同。
- **I7 归因与不挑档**：五臂在 ①9 档、②3 档的读数全列出；最终候选在
  ①每一档的 EM 差 ≥ −0.05、②每一档的 bpc 差 ≤ +0.05（逐档上限比汇总
  更宽，专防"靠某几档赢"）；`port-occ` 与 `port-cal` 各自的 I4/I5
  贡献如实登记，不按结果挑最优臂。
- **I8 纪律核验**：`docs/CLAIMS.md`、`MANIFEST.sha256`、`deploy/ci/ci.yml`、
  `EXPECTED_GATES`、`.gitignore`、`simplcore/` 下任何算子、以及 `main`
  分支均未被本轮改动（只读 `git status` / HEAD 核验并登记）；
  `FINAL_REPORT.md` 明确「即便全过也不视为 SGC、不等于规模化真训」。

任一不满足 ⇒ 该闸判负并如实登记，不按结果改判据、不挑档、不删失败记录。

## 4. 门槛的准确含义（产物前声明）

用户门槛是「直到真正验证这个抛弃了部分纯度的、仍然便宜且性能更高的
**全新架构**更好，再将它视为 SGC」。本轮验证的是**已有 P1 端口化形状的
两处修复**，且仍是冻结混合器 + 闭式 ridge 的机制对照，
⇒ **即便 I0–I8 全过，也只登记"该形状在机制对照台上成立"**，
不宣布视为 SGC、不写入 `SimplCoreConfig` mixer 白名单、
不改 `registry.mixer_kinds`、不改主名、不产生质量宣称。
SGC 是开放性主干这一判断不变；规模化那关仍 `NOT_EXECUTED`。

## 5. 边界（不可冲抵）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 规模化结论（文档「下一关」仍空白）。
- 2 vCPU / 无 torch / 无 GPU；`us_per_token` 是台内相对成本，
  绝对 wall-clock 不外推；L 档到 4096，远小于 32k / 128k / 1M。
- 与本分支 `purity_budget` 台、深度轴七闸（G1–G7 5 PASS / 2 FAIL）、
  P0 布线秩诊断（TRIGGER）、上一轮 P1 端口化（H1–H6 4 PASS / 2 FAIL）、
  `longctx_sgc_bench` / `real_corpus_sgc_bench` 既有各台
  **并列登记、不冲抵**；G1–G7、H1–H6 结论不变，§9 不撤销。
- Loom 3.19–3.25× 是等价算力、同尺寸吞吐只有基线 85–95%；
  本台不宣称任何算力/吞吐倍率。
