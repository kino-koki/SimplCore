# 继续用 C++ 重写急需补救的模块并实测：确实比从前更强

> 第四十二轮。`E220 PASS`。读数：`results_optimize_more.json`、
> `results_kernel_and_selective.json`。
> **新增产物一律语义名、零字母+数字编号**；`sgc_fast.cpp` / `sgc_fast.py`
> 仍是**原地改这一份**（`NAMING_POLICY.md` §3.2），未另存 v2 副本。

---

## 0. 候选不是拍脑袋，是实测选出来的

先用 cProfile + 分项墙钟把当前路径重新量一遍（D=32, M=64）：

| 模块 | 单次墙钟 | 现状 |
|---|---|---|
| **`run_lab11.sgc_kernels`** | **6.07 s** | `Lmax=262144` 次 Python 循环，每次 complex64 小数组操作 ⇒ **剩余最大单点** |
| `run_lab11.selective_forward` | 0.0034 s @L=1000 | numba `@njit(fastmath=True)`，Mamba 对照臂 LTV 递推关键路径 |
| `fft_cached` | 0.0023 s | pocketfft，已有 E187 `DO_NOT_REWRITE` 判负登记 |
| `fit_head` | — | BLAS `solve`，阶段三十七已登记"不重写 BLAS" |
| `make_task` | 0.0022 s | 含 numpy Generator RNG 序列，跨语言不可逐位复现 ⇒ 不重写 |

所以本轮**原地新增两个 C++ 导出**，共 8 个导出：

1. `sgc_kernel_cache` —— 一次生成 `all / fast / slow` 三组同构累乘核缓存；
2. `sgc_selective_scan` —— Mamba 对照臂 LTV 递推的 C++ 同构实现。

顺带把同构累乘核抽成公共 helper `kernel_into`，让单组导出与三组缓存共用**完全相同的浮点路径**（`make_p` / `cmul` / `pairwise_real`），单组导出读数逐位不变。

不重写清单如实登记：pocketfft、BLAS、RNG 任务生成。`fft_cached` 的"不重写 FFT"与本轮不冲突（本轮没碰 DFT）。

---

## 1. 等价性（P91/P92 PASS）

| 项 | 结果 |
|---|---|
| ABI | 8 个导出 C++ 声明 arity ↔ ctypes `argtypes` 全对齐、`restype=c_int` |
| `kernel_cache` 3 档 | 三组对偶差 **≤2.98e-7**（阈值 4e-5），`all` 组与单组导出**逐位一致** |
| `selective_scan` 4 档 | 对 numba fastmath 版差 **≤7.45e-9** |
| helper 抽出 | `kernel_recursive` 对 numpy 参照读数不变 |
| 合规 | 本轮 6 个新增文件零编号；政策 §1/§3/§3.3 原文条款在位 |

---

## 2. 独立进程实测（P93 PASS）

`selective_scan_bench.py`：独立干净进程 + 交错 **ABBA ×5**，median ratio 主读数。

| 档 | `kernel_cache` | `selective_scan` |
|---|---|---|
| L=4096 | **6.12×** (min 6.01, worst 4.84) | — |
| L=65536 | **5.44×** (min 5.51, worst 4.16) | **1.11×** (worst 0.82) |
| L=262144 | **4.13×** (min 5.60, worst 3.60) | — |
| L=512 / 4096 / 16384 | — | **1.18 / 1.21 / 1.19×** |

- `kernel_cache`：**4.13~6.12×**，中位 **5.44×**，全档 ≥2× 且中位 ≥3×；
- `selective_scan`：**1.11~1.21×**，中位 **1.18×**，全档 ≥1×（对照臂保守判据）；
- `negative_cells=[]`；但极保守交叉比 `worst_case_ratio = min(A)/max(B)` 有 **2 档 <1**（0.92、0.82），如实登记为对照臂薄加速的反例格；
- 对偶差最大 2.98e-7 / 7.45e-9，零档越界。

加速来源：`kernel_cache` 消除 262144 次 Python 循环与每次 complex64 小数组分配；`selective_scan` 用 C++ 直写 double 状态递推替代 numba 调度。**渐近复杂度不变，只降常数与内存**；不拿单档倍数冒充端到端倍数。

---

## 3. 任务级能力不降（P94 PASS）

两个对照臂特征宽度不同（SGC 3D 谱核 vs Mamba 1D 读出），各自在 numpy/numba 参照臂上**拟合一次冻结闭式 ridge 头、两版本共用**：

- 3 长度 × 3 seeds = **9 格 × 2 模块**；
- SGC 臂（`kernel_cache`）、Mamba 臂（`selective_scan`）**EM 与正确率向量全部逐位一致**；
- 最大 logits 差 **4.77e-7**（<4e-5 对偶阈值），特征非逐位（已登记末位差），阈值未放宽。

---

## 4. 真实最优版本与回归（P95/P96 PASS）

`BEST_VARIANT.json` **原地追加 2 项**（共 7 组），依据均为本轮实测读数；不删历史、不改名、不改公共 API。

回归：4 档编译（`-O3 c++11` / `-O3 c++20` / `-O0` / `-Os`）全绿（含 `kernel_cache` 与单组导出逐位校验）、原 `.so` 逐位恢复、并发/顺序逐位一致、purity **11/11**、E38、判定器自检、`py_compile`。图谱 v34 共 **103 条，C8 仍唯一 OPEN**。

`E220 PASS`（P91–P96 全绿）。

---

## 5. 云端并行提交

本轮开工后项目方推了 5 个提交（`6eca8b4` §33 渐近缩放律、`ed99b6e` 轴 AF、`b2bf16b` 融合 IIR 流式解码器补丁、`c364ea4` 统一 SGC 流式核、`cabcafa` 并发流式服务回路），**各提交的 diff 全在验证目录外**、验证目录仍 193 文件、零冲突。其中 `scripts/sgc_stream_core.py` / `scripts/sgc_concurrent_serving.py` 的流式核与并发服务同属"底层算子"主题，但属**外部证据层**：本轮未取回其内容、不与本台合成口径/读数冲抵；推送基于最新 head `cabcafa`，未 force、未覆盖。

---

## 6. 边界照旧

合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；墙钟是本台 CPU 测量，不是渐近复杂度或 GPU 收益宣称；C++ 后端是可选实现层，不改真机 P1–P5 判据；**C8（真训复现）仍唯一 OPEN**；主判据 `DENIED` 不撤销。

## 7. 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh
python selective_scan_bench.py   # -> results_kernel_and_selective.json
python optimize_more.py          # -> results_optimize_more.json
python judge_realtrain.py --self-test
python purity_guard.py
```
