# 继续：把「闭式外推」变成 1M 实测，把单 seed 变成 3 seeds CI

> 上一轮以主动证伪 → 新路 `EXTREME_VALUE_ROUTE` 得到
> `REVOLUTION_CONFIRMED_EXTRAPOLABLE_TO_EXTREME`，但报告 §3/§4 自己标注了
> 两处缺口：**「闭式外推 1M/1G 非实测」** 与 **单 seed 统计力度不足**
> （`--smoke` 明确 `statistical_power_insufficient`）。
> 本轮「继续」就是把这两处补实，不新增宣称、不改算子。
>
> 台架：[`ultimate_scale.py`](ultimate_scale.py)；
> 合并证据：[`ULTIMATE_SCALE_EVIDENCE.json`](ULTIMATE_SCALE_EVIDENCE.json)。
> 判定 **11/11 PASS**，`ULTIMATE_SCALE_CONFIRMED`。

## 1. L=1,048,576 单窗口实跑（此前只有闭式外推）

| 项 | 读数 |
|---|---|
| C++ 质量臂一次连续处理 1M token | **1.345 s**，1.2827 us/token |
| Python 质量臂同窗口（逐 token 循环） | **130.771 s** |
| 加速 | **97.2×** |
| 特征矩阵逐位对偶 `max\|F_cpp−F_py\|` | **1.073e-05**（< 4e-5 的 FFT≡IIR 对偶阈值） |
| 常驻状态（C++ `sizeof(State)`） | **16040 B**，与 L 无关 |
| Python 逻辑状态读数 | 15968 B（差 72 B 为布局/计数口径，如实登记） |
| attention O(L²) 打分矩阵 | **4.398e12 B**，不可执行 |
| attention KV 状态 | 268435456 B（O(L)） |

⇒ `EXTRAPOLATION_PROOF.md` 里那句"闭式性质外推，不是实测"在 **L=1M 这一档已被实测取代**；
`L=1G` 仍只作闭式性质外推（不外推 wall-clock 绝对时间），不夸大。

## 2. 流式续跑：O(1) 常驻状态的最强机械证据

给 C++ 内核加 `sgc_quality_resume` / `sgc_quality_state_size` 两个导出：
**同一 `State` 布局、同一算子、同一循环**，只是把状态所有权交给调用方
（`no_new_mechanism`，无新算子/状态/参数/门控/路由）。

把 1M 窗口切成 **16 段 × 65536**，用同一个状态缓冲连续续跑，
逐段与「一次连续处理」的对应切片比对：

```
resume_max_abs = 0.0       # 逐位完全相同
cpp_resume_seconds = 1.325 # 与一次调用 1.345s 同量级
```

⇒ 「一次 1M」≡「分 16 段续跑」**逐位一致**。这不是计时外推，而是
**状态 O(1) ⇒ 可流式无限长**的直接构造性证据：段数可以任意增加，
常驻状态永远是那 16040 B。

## 3. 3 seeds 共模校正 + bootstrap CI（补统计力度）

3 个独立 codec 种子（3000/3001/3002）、5 个长度档、
`n_train=12 / n_eval=2`，每档用逐窗配对 bootstrap 给优势做 CI：

| L | 优势均值（3 seeds） | 最小/最大 | CI 下界全正 | 赢窗 |
|---:|---:|---:|:---:|---:|
| 256 | 0.14053 | 0.1368 / 0.1462 | ✓ | 6/6 |
| 1024 | 0.11651 | 0.1138 / 0.1194 | ✓ | 6/6 |
| 4096 | 0.11253 | 0.1098 / 0.1157 | ✓ | 6/6 |
| 16384 | 0.10458 | 0.1008 / 0.1077 | ✓ | 6/6 |
| 32768 | 0.10574 | 0.1019 / 0.1085 | ✓ | 6/6 |

**L≥8192 饱和宽度 0.00116**，跨 seed 稳定；所有档 CI 下界 >0、
优势从不转负。⇒ 上一轮"共模 + 相对优势饱和"的诊断**不是单 seed 偶然**，
`--smoke` 标注的统计力度缺口由完整证据背书。

## 4. 边界（随结论一起引用）

1. **L=1M 用确定性周期平铺**（语料仅 240000 tokens），`tiled=true` 如实登记；
   统计力度弱于短档，不作"1M 真实语料多样性"宣称。
2. **wall-clock 绝对时间不外推**：1.2827 us/token 是本机同口径相对成本，
   受 §24 共模负载影响；`cost_law` holdout `good=0` 判负**不改写**；
   L=1G 仍只作闭式性质外推。
3. **状态轴仍 16040 / 15968 B**，大于 `sgc` 2048 B / `mamba` 1024 B，
   **不宣称状态轴最优**；支配的仍是质量-时间平面。
4. 机制对照台（冻结混合器 + 闭式 ridge）**非端到端梯度真训 LM**；
   `DENIED` / `NOT_ALL_GATES` / `DIAGNOSTIC_NOT_ALL_GATES` / §35 U6 /
   README §9 全不撤销，不作超越 Mamba 的真训质量宣称。
5. `resume` 只是实现层翻译延伸（窗口内核循环体逐行未改，仅把状态所有权
   参数化），既有仓库路径字节零改动；`.so` 编译到仓库外，属平台产物不入库。
   内核新增两个导出后 `cpp_sha256` 自然变化，历史证据文件里的 sha 按
   **不回填历史快照**纪律原样保留；`sequence`/`batch` 的对偶结论已由本轮
   1M 实跑与 3 seeds 实跑重新验证。
6. guard 模式（`--no-python-dual`，约 5s）明确把 Python 逐位对偶与加速比
   两项 `deferred_checks` 延迟到完整证据背书，**不伪判、不记 PASS**。

## 5. 固化与复现

```bash
python INTEGRATION/ultimate_scale.py                        # 完整（约 140s，含 1M Python 对偶）
python INTEGRATION/ultimate_scale.py --phase million --no-python-dual  # guard（约 5s）
python INTEGRATION/ultimate_scale.py --phase seeds         # 3 seeds（约 9s）
python INTEGRATION/run_optimal_checks.py                   # 默认已纳入两个 guard/seed 档
python INTEGRATION/verify_integration.py --tree <tree.json>
```

自检新增「1M 实测与流式续跑/3 seeds 共模证据」核验：
L≥1048576 实测档、resume 逐位 0、dual<4e-5、3 seeds CI 全正、
饱和宽度 ≤0.01、tiled 登记、状态恒定、attention 不可执行、
`cost_law` 判负未被改写。推送后照例由 `--tree` 全量比对背书。
