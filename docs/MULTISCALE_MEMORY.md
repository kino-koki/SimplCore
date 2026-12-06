# 多尺度分层记忆（`sgc_multi_scale`）

**一句话**：把 SGC 的 M 个极点按时间尺度分成 G 段，段内共享同一套递推、
段间用**逐 token 的读出门**混合；写入门保持原来的内容门。默认关，关闭时
与历史路径**逐位等价**；开启时流式状态仍是 O(1)，且**字节数与单尺度完全相同**。

```
h = norm(x)
u = in_proj(h) * sigmoid(gate_proj(h))          # 写入门（原有）
long_g = fft_causal_conv(u, K_g)                # 每段一条核（共享递推，按段切片）
alpha  = softmax(scale_route(h))                # 读出门（新增，逐 token、逐段）
long   = Σ_g alpha_g · long_g
out    = out_proj(long + local + inst)
```

## 1. 它修的是哪三个真缺陷

| 缺陷（实测） | 旧路径的后果 | 本改动的处理 |
|---|---|---|
| `logfreq` 把最慢基周期配到 `decay_max`，`θ_min≈π/decay_max`，`1/\|sinθ\|` 发散 | 字典塌缩：M=32 时数值秩 24/32、cond≈1.9e16（仓库守护口径） | 多尺度网格的 θ **不分段**，一律用全局线性正交栅格（实测 cond 1.02–1.08、秩满）。分段只作用于 λ 与 readout |
| 单一混合核：`y[t]=Σ_τ K[τ]u[t-τ]`，K 与输入无关，逐元素门控只能缩放、不能"选尺度" | 同一 token 无法"这一步该看近处还是远处"；这是跨句/跨段信息用不上的结构性原因 | 逐 token 逐段读门 `α_g(h_t)`：核变成 `K_t=Σ_g α_g(t)K_g`，是**输入相关**的核混合，但仍在卷积族内（非 token-token 打分） |
| 读写不分：写入门（乘在 `u` 上）与读出幅度共享同一套参数 | 想"少写多读"或"多写少读"只能靠 out_scale 全局缩放 | 读门是独立参数 `scale_route`；写入门仍是 `content_gate`。两者互不绑定 |

**为什么不做**：时变 forget 进递推内部（`s_t=f_t s_{t-1}+…` 是时变线性系统，
FFT 无法表达，会破对偶）；token 间两两打分（那就是注意力，纯度扫描会拒绝）；
槽位写回全部历史（状态不再是 O(1)）。

## 2. 守恒契约（测试锁定，破一条就是事故）

1. **默认关逐位等价**：不开启时不创建任何参数，`state_dict` 键集合一致，输出 `torch.equal`。
2. **三形式同算子**：`forward`（FFT 并行）/ `forward_chunk`（分块）/ `step`（IIR 流式）
   在 fp32 误差内一致（实测 1–2e-7）。
3. **O(1) 状态**：`streaming_state_bytes(batch)` 与单尺度**逐字节相同**，分组不新增状态张量。
4. **严格因果**：改动未来 token 不改变过去输出。
5. **保守热启动**：单尺度 checkpoint 可以 `strict=True` 载入多尺度模块（读门补全零 → 均匀 1/G，
   属**近似**热启动，长程注入会小 G 倍，训练会立即学出各段权重）。
6. **纯度**：参数名不含 `attn/softmax/q_proj/k_proj/rotary` 等符号，`assert_attention_free` 通过。

对应测试：`simplcore/core/tests/test_sgc_multiscale.py`（23 条）。

## 3. 与 SenseNova Loop-9B 四个优势的对照（诚实版）

| 教师的优势 | 纯 SGC 靠什么回答 | 现状 |
|---|---|---|
| full attention 的精确检索 / 全局锚点 | 长段极点（λ 接近 `decay_max`）+ 读门选择"远处" | **部分回答**：可做"慢漂移"，做不了精确 key→value 检索（`docs/RETRIEVAL_BOUND.md` 的容量界仍然成立） |
| 逐层 loop（第 4–27 层共享权重跑两遍） | 不复制；用"参数效率"换深度不现实，只能靠更宽的核+更长记忆 | **未回答**：需要独立的显存/算力账，loop 不是免费的 |
| 双流 mHC + Sinkhorn 路由 | 单流残差 + 逐段读门（无 token 两两亲和、无迭代归一） | **换机制回答**：路由粒度是"尺度"而非"token 对"，表达力更弱但成本 O(1) |
| 4 层一组 3 线性 + 1 full 的混合 | 纯 SGC，不出现 attention | **接受上限损失**：recall 密集型任务天然吃亏 |

结论：这套改动**把"纯 SGC 学生能不能学出可读语言"的概率显著抬高**（多尺度+读写分离
+ 正交网格），但**不能**把"精确检索"补上。要八成把握，必须靠下面第 4 节的分阶段闸门，
不是靠再堆模块。

## 4. 八成把握的定义：L0–L4 闸门

| 级别 | 内容 | 通过判据（硬性） |
|---|---|---|
| L0 数值/纯度 | 无 attention、FFT↔IIR 误差、严格因果、状态稳定性、成本可测 | 全部测试绿 + `assert_attention_free` |
| L1 机制消融 | 等参数、等 token，一次只改一件事（`ms` / `single` / `legacy`） | 多尺度相对单尺度在 held-out ppl 与可读率上**不劣化且至少一项显著更好** |
| L2 小尺度追平 | 同预算对照 Transformer/hybrid | recall 型任务差距 ≤2% 或明确承认差距来源 |
| L3 冻结教师蒸馏 | 教师只出 logits，学生纯 SGC | 学生 top-1 与教师一致率显著高于随机初始化基线 |
| L4 BW1000 实测 | tokens/s、MFU、峰值显存、长上下文稳定性 | 成本账与吞吐可复现，无隐性 attention 回退 |

只有 L0–L4 全过，"迁移成功后会说话"才配说 8 成；任何一级没过，就按实测数字说
"到底是哪一级没过"。

## 5. 用法

```bash
# 训练（CLI 开关，等预算 A/B 用同一 seed）
python -m simplcore.core.train --preset debug --data-dir data/processed/demo \
  --seq-len 128 --max-steps 4000 --micro-batch 8 --seed 1337 --out-dir runs/ab/ms \
  --override sgc_multi_scale=true sgc_scale_groups=2 sgc_init_mode=linear sgc_kernel_norm=analytic_l2

# 冻结教师 → 纯 SGC 学生（多尺度）
python scripts/distill.py --teacher-ckpt runs/ab/single/best.pt \
  --data-dir data/processed/demo --seq-len 128 --steps 2000 --multi-scale \
  --out runs/distill_ms

# 会说话闸门（ppl / top1 / unk / 重复 / 整词有效率）
python scripts/speech_gate.py --ckpt runs/distill_ms/student.pt \
  --vocab data/processed/demo/vocab.json --data-dir data/processed/demo --split test
```

## 6. 成本

* 训练（并行 FFT）：每层 G 条核 ⇒ G 次卷积，`O(G·L log L·D)`。G=2 时训练吞吐约降
  三成（实测同机 24–25k tok/s → 见 `runs/ab/*.log`）。
* 解码（IIR 流式）：**不变**。读门只是把 M 个基的读出按段分组求和，总 einsum 规模
  仍是 `M·D`，只多一个 `G·D` 的门计算；状态字节不变。
