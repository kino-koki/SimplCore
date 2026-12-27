# 收口后实现的真训复现：预注册验证契约（交接用，未执行）

> **口径更正（第七阶段 E33，重要）**：本文件早期版本及前六阶段多处把「等预算闸门未过」与「端到端梯度真训未执行」绑定陈述，属误读。README 原文明确：`mixer="sgc"` 在 `docs/ALL_GATES_UNIFIED.md` 承载的是 **`sgc_u_*` 统一档的真训读数**，「首张过全部闸门的真实语料等预算表见 `docs/FIRST_FULL_GATE_TABLE.md`」，且 §7 结论是「在合格的小规模口径下优于同预算 RoPE Transformer（当前主干 sgc + sgc_u_* 统一档）」。即**端到端梯度真训在云端已经跑过，等预算闸门已过**；未执行的只是 **2026-12-16 收口后的 `mixer=sgc` + `sgc_h_long_enabled=true` 这份实现**的真训。本契约的目标因此从「第一次真训」更正为「**在收口后实现上复现云端真训口径的结论**」。
>
> 本文件是**预注册**，不是结果。当前沙盒 `torch_available=false / cuda_available=false`，`train_real.py` 未运行；`sgc_torch.py` 只经 `py_compile` + AST 纯度标识符静态核对（E27）与数学对拍（E29）。
>
> 目的：把「必须换环境」四个字，变成一份**到 GPU 环境后立刻可执行、且不能事后改口径**的契约。先写死判据再跑，避免重演项目里那些「失败配置不删不藏」的教训反过来变成选择性报数。

---

## 0. 交接清单

| 文件 | 作用 | 本环境状态 |
|---|---|---|
| `sgc_torch.py` | 唯一主名 `sgc` 的 PyTorch 最小可训实现（FFT 训练 / IIR 流式 / 分组读出 / 定容旁路） | py_compile PASS，AST 纯度 PASS，E29 数学对拍 6/6 PASS，**未执行** |
| `train_real.py` | 真训入口：打包语料 → AdamW → held-out bpc → 3 seeds 配对 CI | py_compile PASS，**未执行** |
| 本文件 | 预注册判据、通过/失败阈值、口径隔离规则 | 已写死 |

外部条件：torch + CUDA GPU、README §3 的打包语料（`scripts/pack_text_corpus.py`）、`configs/pretrain/general-350m.yaml`、以及同预算 Transformer++ 参考臂。

---

## 1. 执行命令（不得改口径）

```bash
# A. 云端基准（已存在，不是本契约产出）：README §7 完整复现命令
python -m simplcore.core.eval.equal_budget \
  --preset small --baseline transformer --mode equal_token \
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \
  --sc-override mixer=sgc --sc-override vocab_size=64 \
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 --param-align \
  --seeds 1234 1235 1236 --out runs/eq_real_unified_3seeds.json

# B. 收口后实现（本契约产出）：仅多一个融入开关，其余逐字不变
python -m simplcore.core.eval.equal_budget \
  --preset small --baseline transformer --mode equal_token \
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \
  --sc-override mixer=sgc --sc-override vocab_size=64 \
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \
  --sc-override sgc_u_mimo_rank=4 \
  --sc-override sgc_h_long_enabled=true --sc-override sgc_h_long_sgc_blend=0.1 \
  --param-align --seeds 1234 1235 1236 --out runs/eq_real_fused_3seeds.json

# C. 交接包自检（可选，非云端口径；本沙盒未执行）
python train_real.py --data-dir data/processed/demo \
  --config configs/pretrain/general-350m.yaml \
  --sgc-h-long-enabled --seeds 1234 1235 1236 --seq-len 128 --steps 2000 \
  --out runs/realtrain_fused.json
```

**口径更正（第八阶段 E40）**：预注册早期版本把 `--seq-len` 写成 512（README §7 原文为 **128**），
且漏掉 `vocab_size=64` / `sgc_init_mode=linear` / `sgc_kernel_norm=analytic_l2` /
`sgc_u_trapezoid=true` / `sgc_u_phase=true` / `sgc_u_mimo_rank=4` 六个 `--sc-override`，
还把 `equal_budget` 与 `train_real` 两条命令混成一组。按 README §7，
`equal_budget` 的 CLI **没有 `--config`**（早期文档写法会报 unrecognized arguments），
规模由 `--preset` 与 `--sc-override` 决定。A 是云端已跑过的统一档基准（关闭融入 ⇒ 逐位回到
原 SpectralGlobalConv / `sgc_u_*`），B 只多 `sgc_h_long_enabled=true` 与 `sgc_h_long_sgc_blend=0.1`，
正是 P3 要判的收口后实现。

**预注册的固定项**：3 seeds（1234/1235/1236）、**seq-len 128**、token 预算 64000、
配对验证窗、配对 bootstrap 2000 次、参数对齐 ±5%。任何一项中途调整都必须登记为新实验，
不得与本次读数合并。

---

## 2. 判据（先写死，再看数）

### P1 内核纯度（必要条件，任一失败即整体判负）

用 `purity_guard.py` 的同一套 C1–C6 检查 `sgc_torch.py`：

- `p` 由 (ρ,θ) 常量给出，不引用输入 → LTI；
- 状态声明不含 L 维，`2·M·D` 与 L 无关（M=64,D=1024 时 524,288 B = 512 KiB；README 写「≈524 KiB」是把十进制 524.288 KB 配了二进制单位名，E47 已更正）；
- 无 QKV 三投影、无 softmax 成对打分矩阵、无跨槽归一化权重；
- `init_state()` 返回完整 O(1) 状态 dict（谱态 / `local_hist` / `read_hist` / `pole_bank`），谱态 fp32/complex64，输入可 bf16（E25 数值约束）；
- 融合系数是训练后冻结标量，推理时不是 `x` 的函数；
- `step()` 覆盖 `forward()` 的全部项（谱核 IIR、短程深度卷积、逐通道瞬时项、哈希注入、local_read、POLE_BANK、LayerNorm），且 `forward()` 在融入时先 `write_batch` 再 `read`。

E29 已用 numpy 按交接包公式重算并与已验证算子对拍（6/6 PASS：分层极点、解析能量、linear init cond=1.040 秩满、同构核、FFT forward、step 递推相对误差 2.2e-8），并修掉三处口径偏差：局部卷积权重归一化、`inst` 从 D² 稠密投影改回逐通道标量、`kernel_recursive` 与 `step` 统一用 `readout_coeff()`。

第九阶段 E43 又修掉两处真缺口：`step()` 原先只实现谱核 IIR（连关闭融入时都不等于 `forward`）、`forward()` 从不调用 `write_batch`（bank 恒空，融入路径等于没生效）。补完后完整 forward vs 逐步 step 五档配置相对误差 **8.0e-8 ~ 1.0e-7**，全部 < 2e-5。**这仍是静态数学等价性验证，不是执行 torch**；P1 在真机上需重跑。

### P2 训练健康（必要条件）

- `final_train_loss` 有限且相对首个 log 点下降；
- 无 NaN/Inf；梯度裁剪 1.0 生效；
- 3 seeds 全部跑完，无 SKIP 冒充 PASS。

### P3 收口后实现在**真训口径**下复现云端结论（主判据）

前四阶段在冻结混合器口径下的稳定结论是：分组融合 + 读出头微调相对原口径 **−0.556 bits**、3 seeds CI95 全负、胜窗 43/45。**这一口径与云端 `ALL_GATES_UNIFIED.md` 的 `sgc_u_*` 统一档真训读数不同，不得冲抵。**

基准（已存在，不是本契约产出）：云端 `FIRST_FULL_GATE_TABLE.md` 的过全部闸门真实语料等预算表、`ALL_GATES_UNIFIED.md` 的 3 seeds 配对 CI。本契约要判的是：**把 `sgc_h_long_enabled` 原地融入后，同一真训口径下的结论是否仍成立**。

对应判据：

> **3 seeds 的 `held_out_bpc(SGC) − held_out_bpc(同预算 Transformer++)` 配对差，CI95 上界 < 0，且胜窗 ≥ 60%。**

- 满足 → 项目从「优雅的机制对照」进入「可用主干」；
- 不满足但方向为负且 CI 跨零 → 登记为「统计不可分」，与 README 独立 paper 语料档同档处理，**不得表述为赢**；
- 方向为正 → 与 README 128k 预算档显著劣于一致，如实登记。

### P4 数值约束复核（E25 解析界的实机验证）

- 记录 `state_bytes`，确认与 L 无关；
- 用 `step()` 与 `forward()` 在 L=512/2048 下比对相对误差，预期 `≈ u/sqrt(1−ρ²)` 量级且不随 L 线性增长（同构核消除 `L·u` 项）；
- 若 bf16 谱态下误差显著劣化，即证实 E25 的「谱态必须 fp32」约束。

**E44 新增的成立条件（重要）**：§1.1 的「高频碰撞槽选择性淘汰」是顺序依赖的，§6 的 `scatter_ + cummin` 只表达「每桶最早写入胜出」，无法向量化表达累计碰撞后的替换。numpy 影子实测 θ=2 时 17 次替换 / 10 处胜者不一致，θ=4 时 1 / 1，θ≥8 时 0 / 0。故 **P4 的对偶判据只在「不触发 freq 淘汰」时成立**（θ 足够大或负载低，与 E35/E43 同条件）；一旦淘汰触发，训练整段视图与流式逐步视图属不同口径，按 P5 隔离，不得互相冲抵。真机上需显式记录 θ 与每桶碰撞计数。

### P5 口径隔离（防冲抵规则）

沿用 README 的治理规则，**以下读数不得互相冲抵**：

| 口径 | 来源 | 允许的用途 |
|---|---|---|
| 冻结混合器 + 闭式 ridge | 前四阶段 results*.json | 机制对照、容量律、纯度判定 |
| 端到端梯度真训 | 本契约产出 | 质量结论、规模化判断 |
| 云端统一档 sgc_u_* 真训读数 | `ALL_GATES_UNIFIED.md` | 既有证据链 |
| 定容旁路召回台 | X-mqar 协议 | 仅联想召回，不说明语言建模质量 |

---

## 3. 已登记的失败预期（不得事后删除）

1. **128k 预算档**：README 已登记显著劣于；本契约先在 64k 档判，128k 单独报，不合并。
2. **容量规格**：`K*=1+1.5936·S≈205`、`recall≈0.797·S/K`（E24 用 1200 配对样本证伪「便宜扩容」后成立）。真训若出现超长上下文精确检索失败，先对照容量律，不要归因到优化器。
3. **等预算闸门（已更正）**：README 原文的闸门**已过**（`FIRST_FULL_GATE_TABLE.md` 首张过全部闸门的真实语料等预算表，云端 `sgc_u_*` 统一档真训读数）。E12 曾报的方向性对照 SGC +0.063 bpc 是**本台自建的窗口 attention 参考臂**，不是 README 的闸门；第五阶段 E26/E28 把读出头训练段数 400→798/799 并扫窗口 W、参数比、主题周期后，该偏差翻为 −0.417~−0.462 bpc（严格参数对齐档 −0.422）、5 个 period 档 CI95 全负、胜窗 5–7/7，归因到**样本量不足与对齐口径**。这条只说明本台方向性对照的偏差来源，**不改变闸门已过的事实**。真训仍须用 `--param-align` 严格档与真实语料 Transformer++ 参考臂按 P3 判「收口后实现能否复现」。README 的 128k 预算档显著劣于、独立 paper 语料档方向偏输且统计不可分仍然成立。
4. **早停**：E13 显示读出头 100–300 步是最优点、900 步起过拟合；本契约的 2000 步是主干真训步数，不适用该早停结论，但需登记 loss 曲线供核对。
5. **训练/流式口径张力（E44，结构性）**：§1.1 的 freq 淘汰顺序依赖，§6 的向量化 `scatter_/cummin` 无法表达；若真训中触发淘汰，训练整段与流式逐步是不同口径，按 P4 条件与 P5 隔离处理，不得报「逐位一致」。此项不是代码回归，是两套机制的设计张力，需项目方定夺（流式禁用淘汰 / 训练改逐步，二选一各有代价）。

---

## 4. 交付后的判定表（跑完再填，现在留空）

```bash
# A/B 跑完后由判定器机械填表，不人工挑数；模拟数据自检仅验证逻辑
python judge_realtrain.py --self-test
python judge_realtrain.py --a runs/eq_real_unified_3seeds.json \
  --b runs/eq_real_fused_3seeds.json \
  --out runs/JUDGEMENT.md --json runs/JUDGEMENT.json
```

判据规则见 `judge_realtrain.py:judge_p3()` 与本文 P1–P5；缺料记 SKIP 不记 FAIL，
`freq_replacements>0` 触发 E44 条件分支按 P5 隔离。三档自检（PASS / 统计不可分 /
方向为正）与条件分支均已通过，**模拟数据不是结果**。

机械填表前，人工判定表留空待填：

| 判据 | 结果 | 备注 |
|---|---|---|
| P1 内核纯度 | 待执行 | — |
| P2 训练健康 | 待执行 | — |
| P3 收口后实现真训口径配对差 CI95 | 待执行 | 基准为云端 FIRST_FULL_GATE_TABLE / ALL_GATES_UNIFIED |
| P4 数值约束复核 | 待执行 | — |
| P5 口径隔离 | 待执行 | — |

**总判定规则**：P1/P2/P5 全过且 P3 满足 → 可以改口说「行」；否则维持「一份把假设、反例、失败配置、口径边界和容量上限全部留痕的架构研究实现」的定位。

---

## 5. 本环境已经做到的（不重复、不冒充）

- 十阶段全部实验可复现：`run_lab.py` … `run_lab10.py` / `judge_realtrain.py` / `purity_guard.py`；
- `sgc_torch.py` 与 `train_real.py` 只做静态核对（E27 / E29 / E38 / E43 / E46），明确 `not_executed_here`；
- 预注册本文在前，读数在后。
