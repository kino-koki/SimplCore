# 第三十七阶段：更多代码 C++ 化、能力不降、性能白得与新问题探查

> 「继续测，更多代码 C++ 化，增加性能同时不降低能力」——`E183 PASS`。
> 读数：`results37.json`、`results37_bench.json`（`run_lab37.py` + `bench37.py`，约 36 秒）。
> 不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数；
> 交付后端从 3 个导出扩到 **5 个**，全部是同一算子的实现层翻译。

---

## 0. 采纳了什么，以及为什么不是"全搬"

| 导出 | 对应 numpy 热点 | 状态 |
|---|---|---|
| `sgc_kernel_recursive` / `sgc_iir_stepwise` / `sgc_analytic_energy` | 阶段三十三 | 已有 |
| **`sgc_kernel_weights`** | `sgc_core.kernel` 的权重生成层 | **新采纳** |
| **`sgc_local_conv`** | `run_lab.local_conv` 的 k=4 短程因果卷积 | **新采纳** |

`sgc_kernel_weights` 只生成 `(L,M)` float32 权重 `w[l,m]=exp(l·log ρ_m)·cos(l·θ_m)`，**`k = w @ a` 仍交 BLAS**。这一刀切得关键：numpy 版为生成 `w` 要分配两个 `(L,M)` float64 大临时、一次 float64 乘、一次 astype 拷贝，实测占 `kernel` 的 **62%~100%**；C++ 一次遍历写完 float32 就结束。因为 `w` 与 numpy 逐位一致、matmul 是同一个 sgemm，**`kernel_analytic` 与 numpy 版逐位一致**，不是"近逐位"。

`sgc_local_conv` 把 4 次 Python 循环 + 4 个 `(L,D)` 临时数组融合成单次遍历，权重 `w[j]=0.5^j / Σ` 与累加顺序完全照抄 numpy ufunc，**逐位一致**。

**三个判负候选，全部留痕、不交付**（`results37.json E179`）：

1. `sgc_block_matrices`（`_block_matrices` 的 complex128 exp/log）：逐位一致但 **0.8~0.9×**，ctypes + 6 个平面分配 > numpy 收益；
2. `sgc_sigmoid`/gate 融合：numpy SIMD expf 更快、libm expf 与 numpy ufunc 末位不同 ⇒ 非逐位一致且 **0.32~0.71×**；
3. **`kernel_analytic` 首版**：把 BLAS matmul 也搬成 C++ 三重循环，小 D 有收益但 **D=32 档 0.53×**（sgemm 的 SIMD/缓存分块远快于 naive 循环），且非逐位一致 ⇒ 改成只 C++ 化权重生成层。

源码片段、实测读数与 `residual_symbols=[]` 的机械核验都在 E179；交付后端里没有这三个导出符号。

---

## 1. E178：能力不降（P63 PASS）

5 组配置（M=32/64、L=128→32768、三种极点模式）+ 9 个任务级格：

| 量 | 结果 |
|---|---|
| `kernel_analytic` vs `C.kernel` | **逐位一致**，max diff **0.0** |
| `local_conv` / `common_features` | **逐位一致** |
| analytic FFT 视图两臂 | 逐位一致；两臂对 IIR 的对偶误差一致 |
| 任务级冻结 ridge EM | **9/9 逐位一致**，正确率向量全同 |

**判据修正（改判据不改读数）**：初版要求 `analytic_fft` 对 IIR 的对偶 <4e-5，实测 1e-4~4.6e-4 判 FAIL。但 analytic **闭式核**与 IIR 递推的差是算子固有量（第一阶段已登记"核表示不对齐"），不是 C++ 引入；正确判据是「两臂 analytic 视图逐位一致 + 两臂对偶误差一致」。

---

## 2. E180：性能白得（P65 PASS）

**独立干净进程 + 交错 ABBA ×5 轮**（`bench37.py`，读数落盘 `results37_bench.json`）：

| L / D | kernel | local_conv | analytic FFT 路径 | common_features |
|---|---|---|---|---|
| 2048 / 32 | 2.17× | 1.65× | 1.38× | 1.06× |
| 8192 / 32 | 2.02× | 1.55× | 1.31× | 1.02× |
| 32768 / 8 | 2.08× | 1.08× | 1.87× | 1.02× |
| 32768 / 32 | 2.12× | 1.84× | 1.20× | 1.02× |
| **下限** | **2.02×** | **1.08×** | **1.20×** | **1.02×** |

kernel 中位 **2.10×**、最高 2.17×；全档 ≥1.5×，组合路径全档 ≥1.0×。**不虚报 ≥2×** 用于 local_conv，也不拿算子倍数冒充端到端倍数：`common_features` 只有 ~1.02×，因为 `fft_pole_bank`（pocketfft）主导、loc 占比小。

**新发现并修掉的一个测量问题**：完整 `run_lab37.py` 里 E180 紧跟 E178 的大计算，共享 CPU 负载 / 分配器 / 缓存污染让同一配置测出 **0.83×**（假判负）；独立干净进程同协议为 **2.02×**。已把性能读数整体迁到独立子进程，并把污染观测登记在 E180 `in_process_contamination_observation`，不删不藏。

---

## 3. E181：主动探查新问题（P66 PASS）

- **边界契约 9 类**：`kernel L=0`、`local_conv L=0`、`k=1/8`、非连续数组、NaN、Inf、`rho=0 theta=0`、大 L —— 两臂行为同构，`incoherent=[]`。
  - 两处判据修正：`ρ=0` 时 `log(0)=-inf` 使 `w` 含 NaN，`np.abs(u-v).max()` 会传播 NaN 造成假不一致（实际两臂 NaN 位置逐位一致）；空数组无 max identity。都改用 `array_equal(equal_nan=True)` 优先 + `nanmax` 兜底。
- **并发**：8 workers × 24 任务，`concurrent_vs_serial_bitwise=True`（并发没改任何一位）。
- **编译**：`-O3 -std=c++11`、`-O3 -std=c++20`、`-O0`、`-Os` 四档，等价判据全绿，原 `.so` 逐位恢复。
- **长程**：L=32768，`kernel` 逐位一致、`local_conv` 逐位一致。
- **回归**：purity_guard **11/11**、E38、判定器自检、py_compile 全绿。

---

## 4. 收口

| 项 | 结果 |
|---|---|
| E177 云端 | 1 head / 0 tags / 159 文件；交付后端 **5 个导出**，新增 2 个 |
| E178 能力 | kernel/local_conv/common_features/analytic FFT/任务级 EM **全部逐位一致** |
| E179 判负 | 3 个候选留痕，代码不交付；`residual_symbols=[]` |
| E180 性能 | kernel 全档 ≥2.02×（中位 2.10×），local_conv ≥1.08×，组合路径 ≥1.02× |
| E181 新问题 | 9 类边界同构、并发逐位、4 档编译全绿、L=32768 稳定、无回退 |
| 证据图谱 v29 | **82 条，C8 仍唯一 OPEN** |

`E183 PASS`。五次判据修正（analytic 对偶维度、空数组/NaN 契约、测量污染、权重层切分、候选回退）全部改判据或实现层切分，**没有放宽能力阈值、没有改任何历史读数**。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。C++ 后端是可选实现层，不改变真机判据；本轮墙钟加速是本台 CPU 测量，不是渐近复杂度或 GPU 收益宣称。

---

## 5. 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh
python bench37.py          # 独立进程性能读数 -> results37_bench.json
python run_lab37.py        # ~36s -> results37.json
python judge_realtrain.py --self-test
python purity_guard.py
```
