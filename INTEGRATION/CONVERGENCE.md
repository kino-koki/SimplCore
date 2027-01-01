# 继续：证据链可信度收敛（把"措辞超前"与"工程纪律缺口"补成实测）

> 前十轮把结论推到了 `REVOLUTION_CONFIRMED_STREAMABLE_INFINITE_LENGTH`，
> 但有两处自己留下的缝隙：
> ① `STREAMING_INFINITY.md` 写"状态**落盘/跨进程**恢复无损"，实际只做了
> **同进程 bytes** 恢复；② 新内核一直只按 `-O3 -ffp-contract=off` 一档编译，
> 缺少既有 `sgc_fast.cpp` 的 P90 纪律（多优化档 + 并发逐位）。
> 本轮「继续」不做新宣称，只把这两处补实，并顺手解释对偶误差的来源。
>
> 台架：[`robustness_convergence.py`](robustness_convergence.py)；
> 合并证据：[`CONVERGENCE_EVIDENCE.json`](CONVERGENCE_EVIDENCE.json)。
> **17/17 判定全过**，`CONVERGENCE_CONFIRMED`。

## 1. 落盘跨进程（补措辞超前）

L=262144 序列、`split=131072`、block 65536：

- 主进程跑前半，把 **16040 B** 状态写成磁盘文件；
- **新 subprocess** 读该文件、从该状态续跑后半；
- 再做一次边界：B 的状态再落盘，**第三个进程**续跑最后 8192 token。

对照"单进程一次连续"参考：

```
cross_process_max_abs      = 0.0
two_boundaries_max_abs     = 0.0
state_bytes_on_disk        = 16040   # 恒等于 sgc_quality_state_size()
```

⇒ 上一轮"落盘/跨进程恢复无损"从措辞变成**实测**；**3 个进程、2 次
进程边界**，输出逐位完全相同。`tiled=true` 如实登记（语料仅 240000 tokens）。

## 2. 编译档 / 并发（补新内核缺的 P90 纪律）

同一窗口、同一初始状态，`g++` 五档分别编译并跑：

| 档 | `max\|F_cpp−F_py\|` | 输出 sha256 | finite |
|---|---:|---|:---:|
| -O0 | 5.782e-06 | `505152c3a90b942d` | ✓ |
| -O1 | 5.782e-06 | `505152c3a90b942d` | ✓ |
| -O2 | 5.782e-06 | `505152c3a90b942d` | ✓ |
| **-O3（交付档）** | 5.782e-06 | `505152c3a90b942d` | ✓ |
| -O3 -ffast-math（负对照） | 1.907e-06 | `f516d0c353f22a32` | ✓ |

**四档交付编译逐位相同**，状态大小跨档一致；**并发**：3 个独立进程、
各自独立零状态，与顺序调用逐段比对 `max_abs_vs_serial = 0.0`
⇒ 内核无共享可变全局状态。

**负对照如实说**：`-ffast-math` 这一档的 Python 对偶读数反而**更小**
（1.907e-06），但输出字节与交付档**不同**；只能说它改变了逐位结果，
**不能宣称它"更差"**，因此不交付该档，也不拿它冲抵任何判据。

## 3. 对偶误差诊断（只读，不改内核）

L=32768 逐分量比对 C++ 与 Python 质量臂：

| 项 | 读数 |
|---|---|
| `max_abs` | 7.689e-06 |
| `mean_abs` | 5.690e-07 |
| `fp_rms` | 2.5715 |
| `max_abs / rms` | **2.99e-06** |
| 8 个等长位置段各自 max | 3.34e-06 ~ 7.69e-06（**无位置放大**） |
| 非零元素占比 | 0.822 |
| 最大误差位置 | token 20168 / dim 3 |

结合既有累计读数 32768→1M（长度 ×32、误差 ×1.0714）⇒ 误差是
**float32 舍入/同构累加顺序差异**量级、饱和不放大，**不是数值方法缺陷**，
也不是随 L 线性累积的漂移。本轮**不**把它"修成逐位 0"，也不包装成
数值方法改进；`kernel_unchanged: true`。

## 4. 两次台架设计错误（如实留痕）

| 事件 | 成因 | 修法 |
|---|---|---|
| worker 状态断言失败 | `create_string_buffer(raw)` 额外加 1 个 NUL 终止字节 | `create_string_buffer(raw, n)` 精确 n 字节 |
| 并发对照首次 FAIL | 串行参考用单一连续状态、并发各进程却从零状态起跑 | 顺序参考改为每段独立零状态，比对「并发 ≡ 顺序」 |

两次都是**台架设计错误、非内核数值问题**，内核未改一行；错误读数、
成因、修法写入 `CONVERGENCE_EVIDENCE.json` 的 `falsification_log`，不删不藏。
这与前几轮抓到的覆盖事件、共模误判同属一条纪律：先证伪自己的台架，
再信它的读数。

## 5. 精确边界

1. L=262144 用确定性周期平铺（语料 240000 tokens），`tiled=true` 登记；
   不作真实语料多样性宣称。
2. **wall-clock 绝对时间不外推**：各编译档秒数是本机同口径相对量，
   受 §24 共模负载影响；`cost_law` 的 `good=0` 判负**不改写**；
   L=1G 仍只作闭式性质外推。
3. **状态轴仍 16040 / 15968 B**，不宣称状态轴最优；支配的仍是质量-时间平面。
4. 机制对照台（冻结混合器 + 闭式 ridge）**非端到端梯度真训 LM**；
   `DENIED` / `NOT_ALL_GATES` / `DIAGNOSTIC_NOT_ALL_GATES` / §35 U6 /
   README §9 全不撤销。
5. `no_new_mechanism`：只调用既有 `sgc_quality_resume`，内核循环体本轮未改；
   既有路径字节零改动，`.so` 编译到仓库外，历史 `cpp_sha256` 不回填。
6. `--guard` 短档把长度与编译窗口缩小，正式数据由合并证据背书，
   **不伪判、不记 PASS**。

## 6. 固化与复现

```bash
python INTEGRATION/robustness_convergence.py             # 正式全档（约 19s）
python INTEGRATION/robustness_convergence.py --phase guard  # 验收台短档（约 12s）
python INTEGRATION/run_optimal_checks.py                 # 默认已纳入 guard
python INTEGRATION/verify_integration.py --tree <tree.json>
```

自检新增「证据链收敛」核验：跨进程与双边界双 0、4 档逐位一致、
负对照如实登记但不交付、并发逐位 0、误差相对 RMS <1e-5 且位置无放大、
`falsification_log` 齐备。推送后照例由 `--tree` 全量比对背书。

最终口径：`REVOLUTION_CONFIRMED_DEPLOYABLE_EVIDENCE_CONVERGED`——
**结论不依赖单进程、不依赖特定优化档、误差来源已知且有界**。
