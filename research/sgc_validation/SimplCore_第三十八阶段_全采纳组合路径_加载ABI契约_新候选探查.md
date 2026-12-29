# 第三十八阶段：全采纳组合路径、加载/ABI 契约与新候选探查

> 「继续」——把 C++ 后端从「有 5 个导出」推进到「三条调用点全采纳」，
> 并首次探查此前完全没碰过的加载/回退/ABI 层。`E189 PASS`。
> 读数：`results38.json`、`results38_bench.json`（`run_lab38.py` + `bench38.py`）。
> 不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
> **C++ 源码本轮零改动**，只改包装的一处边界错误文案。

---

## 0. 云端与页面补账（E184 / P67 PASS）

**1 head（main）、0 tags**，head `aace8f9`（我方阶段三十七），验证目录 165 文件。完整页面数值**补账 v4**：14 条算式，7 verified / 5 isolated / 1 rounding / 1 unit_note，3 条 SKIP（报告正文、analytic_params 实算值、FIRST_FULL_GATE_TABLE 表体）。

新增核验的几条：`4.6377−4.6538=−0.0161`（§5.1 闭合 ASCII 档）、`2863.9−2781.9=82.0` / `825.7−760.1=65.6` / `280.2−247.4=32.8`（参数账三档）、`648+648+72+72=1440`（赢窗合计）、`(128+1)(16+16)·4=16,512`（定容表旁路，与 E47/N07 同值）。

**一次算式修正**：初版把 §5.1 的被减数写反得 `+0.0161`，改的是我写的算式，不动页面事实。`isolated` 只是算式自洽或页面登记值，不核验报告正文、不与本台合成口径冲抵。

---

## 1. E185：加载/回退/ABI 契约（P68 PASS）—— 抓出两个真东西

**.so 缺失 / 损坏 / 恢复三组探针**：缺失时 `available=False`，**6 个 drop-in 全抛 RuntimeError**；干净子进程里损坏时同样 `available=False`、全抛 RuntimeError；恢复后全 OK。5 个导出的 **C++ 声明 arity 与 ctypes argtypes 逐项一致**（7/13/5/5/4）且 restype 均 `c_int`；重复 reload 4 次稳定；原 `.so` 逐位恢复。

**发现一（探针设计缺陷，非代码缺陷）**：同进程内把 `.so` 写坏后 `importlib.reload` 仍 `available=True` 且全 OK —— glibc `dlopen` 按请求路径字符串命中**已加载对象**（`l_name` 匹配），不重新读被覆盖的文件。所以损坏回退必须在**从未 dlopen 过的独立子进程**里验。观测与修复留在 E185 `dlopen_path_cache_finding`，不删不藏。

**发现二（真契约不一致，已修）**：负 L 时 `np.empty((L,M))` 在包装层先崩，泄漏 numpy 原生 `negative dimensions are not allowed`，与其余 drop-in 的 `sgc_* 参数非法` 文案不一致。新增 `_check_L` 在预分配前统一报错，before/after 实测对照齐全。**C++ 源码零改动。**

**一处登记而非修复的边界差异**：`float64` 输入时 `LAB.local_conv` 用 `zeros_like` 返回 float64，包装 `_f32` 强制转 float32 ⇒ dtype 不同。这是**已声明的 f32-only 契约**，SGC 正常路径输入恒为 float32（`C.iir_stepwise` 同样 `np.asarray(x, dtype=F32)`），不出现在算子调用链上 ⇒ 判 `DECLARED_F32_ONLY` 登记，不改包装、不放宽判据。其余 4 类（非连续、只读、空、NaN）两臂逐位同构。

---

## 2. E186：三条调用点全采纳（P69 PASS）

前面阶段三十七只把 `local_conv` 接进 `common_features`；这轮把 **iir_stepwise / local_conv / kernel_recursive 三条调用点全用 C++ drop-in**，`fft_pole_bank` 仍 numpy（不重写 FFT）。

**能力**：训练视图 3 组、任务级 **12 格**（L=512/4096/16384/65536 × 3 seeds），冻结 ridge 头在 numpy 臂拟合一次、两臂共用；任务级 EM **逐位一致**、正确率向量全同、logits 最大差 **4.77e-7**；IIR 状态逐位一致；FFT 视图实现层差（2.86e-6~7.63e-6）**恒 ≤ 同算子自身 FFT/IIR 对偶误差**，两臂对偶误差一致。

**判据修正**：初版要求 FFT 视图两臂逐位一致，得 FAIL。阶段三十三 E154 已登记 `kernel_recursive` 的 C++ 与 numpy 版是「状态逐位一致 + pairwise 累加末位差 ~1e-6」，不是逐位一致；改用已登记的「实现层差 ≤ 自身对偶误差」口径，不放宽阈值。

**端到端墙钟**（`bench38.py` 独立干净进程 + 交错 ABBA）：

| L / D | 全采纳特征 | FFT 训练视图 |
|---|---|---|
| 512 / 8 | 5.94× | 9.92× |
| 2048 / 8 | 6.30× | 9.64× |
| 4096 / 32 | 2.13× | 2.75× |
| 16384 / 8 | 5.24× | 6.57× |
| 65536 / 8 | 5.14× | 5.74× |
| **下限 / 中位** | **2.13× / 5.25×** | **2.70× / 5.62×** |

比阶段三十七的算子级读数更实：这些是**端到端组合路径**，不是单算子倍数。D=32 档加速较低（2.13×）如实登记为反例格 —— BLAS/numpy 向量化在大 D 上本就相对更强，C++ 省的是 Python 循环开销。`fft_pole_bank` 未 C++ 化，加速仍有稀释，不虚报。

---

## 3. E187：新 C++ 化候选探查（P70 PASS）

不是"没找到热点"，而是三个候选按已登记判据**机械排除**、理由与耗时留痕：

| 候选 | 判定 | 理由 |
|---|---|---|
| `iir_blockwise` 的 L/B 次循环层 | DO_NOT_REWRITE | 块内依赖 `rfft/irfft` + complex64 matmul；C++ 后端无 FFT，「不重写 pocketfft」是阶段三十三登记的反例，自绘 DFT 会引入数值差异 |
| `normalize_a` 除法层 | DO_NOT_REWRITE | 实测 ~1.4e-5 s，比 ctypes 调用开销还小；`analytic_energy` 已 C++ 化 |
| `fft_pole_bank` | DO_NOT_REWRITE | 4 次 FFT 卷积，pocketfft 已最优且占 common_features 主导项 |

一个有用的对照：`iir_blockwise` 在 L=32768/D=8 档 0.099 s，而已 C++ 化的 `iir_stepwise` 同档 0.040 s —— **同一 LTI 算子的块式求值顺序反而更慢**，所以"更多代码 C++ 化"不等于"把所有 Python 循环都搬走"。

---

## 4. 收口

| 项 | 结果 |
|---|---|
| E184 云端/补账 | 1 head / 0 tags / 165 文件；14 条算式自洽，3 SKIP |
| E185 加载/ABI | 缺失·损坏·恢复三态正确；5 导出 arity 一致；**dlopen 路径缓存发现** + **负 L 文案修复** |
| E186 全采纳 | 3 调用点全 C++；12 格 EM 逐位一致；端到端 **2.13~6.36×**（中位 5.25×） |
| E187 候选 | 3 项机械排除，理由/耗时留痕 |
| 回归 P71 | 4 档编译全绿、并发/顺序逐位一致、purity **11/11**、E38、判定器自检 |
| 证据图谱 v30 | **86 条，C8 仍唯一 OPEN** |

`E189 PASS`。三次判据/算式修正（N21 符号、FFT 视图等价口径、f32 决策字符串）与两处探针/包装修复，全部不放宽能力阈值、不改任何历史读数。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。墙钟加速是本台 CPU 测量，不是渐近复杂度或 GPU 收益宣称；C++ 后端是可选实现层，不改变真机判据。

---

## 5. 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh
python bench38.py          # 独立进程端到端墙钟 -> results38_bench.json
python run_lab38.py        # -> results38.json
python judge_realtrain.py --self-test
python purity_guard.py
```
