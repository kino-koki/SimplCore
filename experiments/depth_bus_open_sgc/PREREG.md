# 开放性主干预注册：深度轴槽总线 × 纯度预算合同

> 本文件在**任何读数产出之前写定**。依据用户给出的 Loom 诊断文档与上一轮
> `experiments/purity_budget/` 的纯度预算合同，把「放弃一部分纯度」与
> 「把火力从 token 轴挪到从未碰过的深度轴」合并成一次可证伪实验。
> 判据由 `check.py` 原样复算，不按结果改判据、不挑档、不冲抵既有台。

## 0. 命名纪律（澄清「何时才视为 SGC」）

SGC 不是锁死的算子禁令，而是**开放性主干**；上一轮的纯度执念是实验阶段为
保持实验性质而设的可证伪边界，不是架构定义。本轮新架构在验证通过前一律以
**实验臂名 `sgc-depth-open`** 登记，不写入 `SimplCoreConfig` 的 mixer 白名单、
不改 `registry.mixer_kinds`、不冒充主名 `sgc`、不产生质量宣称。
**只有 G1–G7 全过、且结果如实归档之后**，才在报告中讨论「作为开放性主干的
一名成员」；即便如此也不改仓库 CLI/主名——那是规模化真训之后的事。

## 1. 从文档带走的、明确不带的

带走（诊断 + 接口设计）：
- 「纵向（深度轴）连接可以按 token 重布，且原语必须是**按槽的向量端口**
  而非标量门」；
- 把矩阵记忆翻译成 **per-token 暂存表 M ∈ R^{S×d}（S=16, d=D/4=8）沿层传递**，
  x 流只当控制面；静态版每层固定读写槽（纯线性混合），动态版由 LSH 位码
  定桶、**单槽 gather**、无跨槽归一化权重。

明确不带（红线）：
1. **LoomMHA 横向注意力**（Q/K/V、RoPE、随 L 增长的 KV cache）；
2. **dense 软 port**（跨槽 softmax/归一化权重）；
3. **MShift 跨 token 矩阵递推**（把 sgc-d 谱系换名字请回来）。

## 2. 臂（同一 Codec、同一 4 层预算、同一冻结投影、同一 ridge 读出预算、同 seed）

| 臂 | 纯度档 | 深度总线 | 说明 |
|---|---|---|---|
| `p0-sgc` | P0 | 无 | 上一轮基线：4 层 SGC |
| `p1-addr` | P1 | 无 | 上一轮「只抛弃纯度」：3 层 SGC + 1 层 token 轴可寻址 |
| `depth-static` | P0 | 静态 | 4 层 SGC + 固定端口槽总线（纯线性、零内容依赖） |
| `depth-dyn` | P1 | 动态 | 4 层 SGC + LSH 位码单槽总线（深度轴上的内容定址） |
| **`sgc-depth-open`** | **P1** | **动态** | **合并候选：p1-addr + 动态深度总线** |
| `p3-softmax` | P3 | 无 | 参考上界（KV 随 L 增长） |

总线表 M 每个 token 重置、只沿 4 层传递，**不跨 token 携带** ⇒ 不是序列状态；
静态版端口由层号固定、动态版端口由 `codec.codes(x)` 的首探针位码给出。
总线注入形状（**产物前写定**，不按读数挑选）：
`feat = unit(base_feat + λ_t·bus_feat)`，`λ_t = σ(w_g·x)·0.1`、`w_g` 冻结，
即 Loom port 的「归一化管方向、门管幅度」+ 仓内 `_content_residual` 惯例
（`sgc_h_long.py` 的 `sgc_blend=0.1` / `out_proj=0.02`：内容读出尺度 1.0、
旁路小尺度、不与内容读出抢尺度）。`base_feat` 与上一轮 `StackArm` 判定同源。

## 3. 产物前固定的七条闸门

- **G1 缺省不变**：关掉总线（`bus=False`）⇒ 逐位回到对应无总线臂的读数
  （同一 Codec/seed 逐元素对拍，最大绝对差 = 0）。
- **G2 序列状态 0 字节增加**：**带总线臂与其同主干的无总线臂逐位相同**——
  `depth-static` / `depth-dyn` == `p0-sgc`，`sgc-depth-open` == `p1-addr`；
  且各臂 `state_bytes` 在多 L 档恒定（O(1)）。总线表作为 **per-token 工作缓冲**
  `S*d*4=512` 字节如实登记、与 L 无关，不计入常驻序列状态。
  `p3-softmax` 随 L 增长如实登记、不计入 O(1) 档。
- **G3 参数账配平**：所有臂共享同一套冻结投影（不新增可训练参数、不新增
  参数键）；总线低秩端口生成器由冻结投影派生，标量与端口形状如实登记。
- **G4 前缀敏感度 excess**：复刻 `longctx_lm_bench.context_sensitivity` 口径
  （前缀替换 → 目标区 NLL 变化 − bigram 基线变化，逐窗配对 bootstrap）。
  合并臂 `sgc-depth-open` 的 **excess CI95 下界 > 0**，且 excess ≥ `p0-sgc`。
  这是「学没学会内容地址」的直接测量，不是 bpc 下降的替身。
- **G5 纯度守卫**：`simplcore/core/arch/purity.py` 的
  `assert_architecture_pure` 源码 AST 层（本环境无 torch ⇒ 跑
  `scan_source_attention_free`）通过；台内 AST 扫描确认总线/端口层无
  `softmax`、无 (L×L) 打分矩阵、无跨槽归一化权重、无跨 token 矩阵递推；
  分档台账正确（P0/P1/P3、成对打分层数、softmax 层数）。
- **G6 性能更高**：召回 EM(`sgc-depth-open`) − EM(`p1-addr`) 的配对 bootstrap
  **CI95 下界 > 0**；且 bpc(`sgc-depth-open`) − bpc(`p0-sgc`) 的 CI95 上界
  ≤ +0.05（不显著劣化）。
- **G7 便宜**：台内 `us_per_token`(`sgc-depth-open`) ≤ 3 × `us_per_token`(`p0-sgc`)；
  状态见 G2。成本拐点 S=16（文档：16 时 2D 总状态已胜过 DHC 的 4D）。

任一不满足 ⇒ 该闸判负并如实登记，不按结果改判据、不挑档、不删失败记录。

> **代次说明（产物前修订，发生在任何读数产出之前）**：G2 初稿写「所有臂与
> `p0-sgc` 逐位相同」，但 `p1-addr` 上一轮已按纯度预算合同付了定容槽表的钱
> （19552 B = 2.387×A），合并臂含该层，故改为「相对各自同主干的无总线基线
> 逐位相同」——这才是文档「streaming_state_bytes 逐位不变」的准确翻译。
> 修订时 `RESULTS.json` 尚不存在。
>
> **第二处产物前修订（同一时点）**：总线 `step` 初稿用「逐层输出
> `unit(r_l + inj_l)`、取最后一层」当特征，等于替换了主干的门控判定；改为
> **主干特征（与上一轮 `StackArm` 判定同源）+ 沿深度累积的总线注入做残差叠加**，
> 才符合文档「深度轴与 O(1) 序列状态正交、可叠加」。判据 G1–G7 一字未动，
> 修订时正式读数仍未产出（半成品运行已中止、`RESULTS.json` 不存在）。

## 4. 口径与边界（不可冲抵）

- 冻结混合器 + 闭式 ridge 读出头是**机制对照**，不是端到端梯度真训；
  不等于 30–100M / 1B token 或 350M / 5B 的规模化结论（文档「下一关」仍空白）。
- 本环境 2 vCPU / 无 torch / 无 GPU；`us_per_token` 是台内相对成本，
  绝对 wall-clock 不外推；L 档 256–2048，远小于 32k / 128k / 1M。
- 不改 `EXPECTED_GATES`、不改 `.gitignore`、不改既有算子/主干 `main` 的
  任何判负轴；历史 `DENIED` / `NOT_EXECUTED` / README §9 保留不撤销、不回填。
- 与上一轮 `purity_budget` 台、`longctx_sgc_bench` / `real_corpus_sgc_bench`
  各台**并列登记、不冲抵**；Loom 的 3.19–3.25× 是**等价算力**、同尺寸吞吐
  只有基线 85–95%，本台不宣称任何吞吐/算力倍率。
- 文档首屏数字的两个修正（算力倍率口径、代码已开源 Apache-2.0）属背景校订，
  不进本台任何判据、不产生质量宣称。
