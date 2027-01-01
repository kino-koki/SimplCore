# 继续：把「16 段续跑」推到 4M 非均匀分段与状态可持久化

> 上一轮用 `sgc_quality_resume` 证明了 **1M 窗口切 16 段**与一次连续处理
> 逐位相同，得到「O(1) 常驻状态 ⇒ 可流式」。本轮「继续」把它推到极限，
> 主动问三个更严的问题，且**中途抓到并修正了一次测试设计错误**（§4，如实留痕）。
>
> 台架：[`streaming_infinity.py`](streaming_infinity.py)；
> 合并证据：[`STREAMING_INFINITY_EVIDENCE.json`](STREAMING_INFINITY_EVIDENCE.json)。
> **11/11 判定全过**，`STREAMING_INFINITY_CONFIRMED`。

## 0. 三条问题与答案

| 问题 | 实验 | 结果 |
|---|---|---|
| Q1 与切分方式是否无关 | 4M 序列，**64 块 × 65536** 粗段 vs 块内 **931 个确定性非均匀细段**（1024~8192） | 逐 token `max_abs = 0.0` |
| Q2 状态能否落盘/跨进程恢复 | 第 32 块边界把 **16040 B** 状态序列化成 bytes、从 bytes 恢复继续；再在 4M 累计状态上快照恢复续跑 8192 | 两处均 `0.0` |
| Q3 误差是否随累计步数放大 | 已有累计对偶读数 32768→1M（长度 ×32，误差 ×1.0714）；局部短窗对偶 5.96e-06；累计状态续跑数值健康 | 饱和，非线性放大 |

**结论**：分段数、段长、是否跨序列化边界都不改变任何一位输出，常驻状态恒为
16040 B。⇒ 不依赖单进程内存、不依赖固定切分，**段数可任意增加**：
这是「状态 O(1) ⇒ 可流式无限长」的构造性证明，不是计时外推。

## 1. Q1 分段方案无关性

同一 `L=4,194,304` 序列，两条独立状态链同时推进、逐块对齐比对：

- 参考链 B：每块一次 `resume`，段长固定 65536，共 64 段；
- 对照链 A：每块内用 `seg_plan(seed=20261230+bi)` 生成确定性非均匀段长
  （1024~8192），每块 11~19 段，合计 **931 段**。

逐块 `np.abs(out_A - out_B).max()` 全为 **0.0**（汇总 `max_abs_vs_reference = 0.0`），
64 块无一例外。特征 `max|r|` 落在 **10.4461 ~ 11.0213**，全程 finite。

## 2. Q2 状态可持久化（本轮最关键的新证据）

`sgc_quality_state_size()` 返回 **16040 B**，与 L、与已处理 token 数无关。

- **中途恢复**：在第 32 块边界把链 A 的状态 `bytes(st_A.raw)` 落盘式序列化，
  用该 bytes 新建缓冲继续跑剩余 32 块，`max_abs_after_restore = 0.0`；
- **累计状态恢复**：4M 跑完后，先快照链 B 状态，再分别用原状态与从 bytes
  恢复的状态续跑同一 8192-token 尾段，`persist_max_abs = 0.0`；
- 累计状态续跑的 `max|r| = 10.146`，与前面各块 10.45~11.02 同量级，
  无发散、无 NaN。

⇒ 状态只是定长字节块，**保存/恢复无损**，无限长不必困在单个进程里。
第十一轮已把这里的「落盘/跨进程」从同进程 bytes 补成**真 subprocess +
磁盘文件**实测（3 进程、2 次边界，逐位 0.0），见
[`CONVERGENCE.md`](CONVERGENCE.md)。
`no_new_mechanism`：只调用既有 `sgc_quality_resume`，同一 State 布局、
同一算子、同一循环，内核循环体本轮未改一行。

## 3. Q3 误差饱和（不拿局部对偶冒充累计外推）

已有累计逐位对偶读数（[`EXTRAPOLATION_PROOF.md`](EXTRAPOLATION_PROOF.md) /
[`ULTIMATE_SCALE.md`](ULTIMATE_SCALE.md)）：

| L | 累计对偶 `max\|F_cpp−F_py\|` |
|---:|---:|
| 32768 | 1.0014e-05 |
| 1048576 | 1.0729e-05 |

长度 **×32**，误差只 **×1.0714**（远小于线性 ×32）⇒ **饱和**。
本轮零状态短窗局部对偶 **5.96e-06 < 4e-5**，登记为**局部**对偶；
**不**把它当作 4M 累计对偶读数，也不据此宣称 4M 累计误差外推。

## 4. 抓到并修正的一次测试设计错误（如实留痕）

首次跑 quick 档时 `persist_on_accumulated_state` **FAIL**，
`persist_max_abs = 0.00351721`。诊断：代码**先用参考状态续跑了 tail 段**，
**再**序列化该状态——拿到的是已被推进过的状态，两条分支起点本就不同，
对偶自然不成立。**这是台架设计错误，不是内核数值问题**。

修法：先 `raw_before_tail = bytes(st_B.raw)` 快照，再分别推进 `st_B` 与
从 raw 恢复的 `st_B2`。修正后 quick 档与正式 4M 档均为 **0.0**。
内核循环体未因此改动；错误读数、成因、修法全部写入
`STREAMING_INFINITY_EVIDENCE.json` 的 `falsification_log`，不删不藏。

## 5. 精确边界

1. L=4M 用**确定性周期平铺**（语料仅 240000 tokens），`tiled=true` 登记；
   不作"4M 真实语料多样性"宣称。
2. **wall-clock 绝对时间不外推**：`stream_us_per_token = 2.464` 是本机同口径
   相对成本（两条状态链并行使单 token 成本高于单次 1M 的 1.283），
   受 §24 共模负载影响；`cost_law` 的 `good=0` 判负**不改写**；
   L=1G 仍只作闭式性质外推。
3. **状态轴仍 16040 / 15968 B**，大于 `sgc` 2048 B / `mamba` 1024 B，
   **不宣称状态轴最优**；支配的仍是质量-时间平面。
4. attention 在 L=4M 的 O(L²) 打分矩阵需 **7.037e13 B**，不可执行，
   仅闭式登记；每 token 2496 运算 / O(1) 状态照旧。
5. 机制对照台（冻结混合器 + 闭式 ridge）**非端到端梯度真训 LM**；
   `DENIED` / `NOT_ALL_GATES` / `DIAGNOSTIC_NOT_ALL_GATES` / §35 U6 /
   README §9 全不撤销，不作超越 Mamba 的真训质量宣称。
6. 既有仓库路径字节零改动，`.so` 编译到仓库外不入库；
   历史证据文件里的 `cpp_sha256` 按**不回填历史快照**纪律原样保留。
7. quick guard 档把 `length_beyond_1M` 列入 `deferred_checks`
   （短档只有 262144），**不伪判、不记 PASS**。

## 6. 固化与复现

```bash
python INTEGRATION/streaming_infinity.py            # 正式 4M（约 13s）
python INTEGRATION/streaming_infinity.py --quick    # guard（约 3s）
python INTEGRATION/run_optimal_checks.py            # 默认已纳入 quick guard
python INTEGRATION/verify_integration.py --tree <tree.json>
```

自检新增「流式无限长证据」核验：L≥4194304、分段无关逐位 0、
中途与累计状态持久化双 0、累计误差饱和比、数值健康、
`deferred_checks` 如实登记。推送后照例由 `--tree` 全量比对背书。
