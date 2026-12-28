# 第三十三阶段：C++ 同构后端 —— 能力完全相同，性能白得

> 「把部分需要高性能的用 C/C++ 重写，确保能力完全相同，但性能白得」
> 读数：`results33.json`（`run_lab33.py`，约 7 秒）。`E159 PASS`。
> 不改核形式、不加状态/参数/算子/门控/路由；`sgc_core.py` / `sgc_torch.py` /
> `judge_realtrain.py` / `PREREG_REALTRAIN.md` / `BEST_RECIPE.*` 一字未动。

---

## 0. 重写了什么，没重写什么

**重写**（三个真热点，全是 `L` 次 Python 循环 / 逐标量）：

| 函数 | numpy 版 | C++ 版 |
|---|---|---|
| `kernel_recursive` | L 次循环 + `(M,D)` 复数临时数组 | `sgc_kernel_recursive` |
| `iir_stepwise` | L 次循环 + 每步 `(M,D)` 复数乘法与求和 | `sgc_iir_stepwise` |
| `analytic_energy` | numpy 向量化（已快） | `sgc_analytic_energy`（对照用） |

**明确不重写**：FFT（`pocketfft` 已高度优化）、`lowrank_gate` / `full_gate`（走 BLAS）、`iir_blockwise` 的块内 FFT。理由写在 `results33.json` 的 `counterexamples`，不为了"全部用 C++"而制造负收益。

新增交付：`sgc_fast.cpp`（C++ 源码）、`sgc_fast.py`（ctypes drop-in 包装，同签名同 dtype 同 shape）、`build_fast.sh`（一键编译）、`run_lab33.py` / `results33.json`（验证）。编译选项 `g++ -O3 -ffp-contract=off -fPIC -shared`，**仅依赖 libstdc++/libm/libc，无 numpy / torch / BLAS / MKL / CUDA**；`libsgc_fast.so` 是平台相关的本地构建产物，**不进 git**，由脚本重建（符合 NAMING_POLICY「过程产物只留本地」）。

---

## 1. E154：能力等价的判据不是「逐位一致」那么粗（P46 PASS）

**6 组配置**，覆盖 3 种极点模式（`layered_i2` / `layered` / `random`）、`(M,D,L)` 从 `(64,4,64)` 到 `(16,8,2048)`、带/不带低秩门控、带/不带非零初态 `s0`：

| 量 | 结果 |
|---|---|
| 状态 `2·M·D` complex64 | **6/6 逐位一致**（max diff 0.0） |
| 输出 `(L,D)` float32 | max diff **9.54e-7** |
| 核生成 `(L,D)` | max diff **3.6e-7** |
| 解析能量 | **6/6 逐位一致** |
| C++ 版 FFT≡IIR 对偶误差 | max **1.67e-6**（阈值 4e-5） |
| dtype / shape | 全部一致 |

核心判据是这句：**C++ 实现引入的数值差异，不超过同一 LTI 算子「FFT 视图 vs IIR 视图」之间本来就存在的数值差**（6/6 成立，`diff_le_self_dual_all`）。也就是说，换实现层付出的数值代价，比算子自己两种视图的固有差异还小 —— 这才是"能力完全相同"的可核验含义，比空喊逐位一致更严格。

**一次关键修正（改实现层路径对齐，不换算子）**：首版 C++ 把复乘写成 `ar*br - ai*bi` 的分离乘减，输出差在 L=1024 涨到 **2.78e-5**、状态差 6e-5，会污染对偶判据。逐步定位到**首个差异出现在第 3 步**，确认 numpy 的 `complex64` ufunc 走 **FMA 融合路径**（`real = fma(ar,br,-ai*bi)`、`imag = fma(ar,bi,ai*br)`）；C++ 改为显式复现该路径后状态立即逐位一致、输出差降到 1e-6 量级。`results33.json` 里还留了"非 FMA 标量路径"作为预期不符的对照，并给出 FMA 标量路径与 C++ 逐位一致的证据。

**又一次判据修正**：初版对偶比较把带 `gate` 的 IIR 与不带门控的 FFT 视图直接比，得到 2.25 的假误差。已按"同输入、同初态"统一：门控只调制输入 ⇒ FFT 侧输入取 `x*gate`；`s0≠0` 的对偶基准取零初态；**等价性对拍仍保留原始 gate/s0**，两类判据不混。

---

## 2. E155：性能白得（P47 PASS）

| L | D | `kernel_recursive` | `iir_stepwise` |
|---|---|---|---|
| 128 | 8 | **~19×** | ~9× |
| 512 | 32 | ~5.7× | **~3.1×** |
| 2048 | 16 | ~6.8× | ~5.5× |
| 4096 | 8 | ~12.8× | ~10× |
| 8192 | 4 | ~16× | **~19.6×** |

主档（L≥128）**最低 3.1×、最高约 20×**，全部 ≥2×；墙钟基准运行间有 ±10% 抖动，精确读数以 `results33.json` 的 `E155_performance` 为准，判据取主档最低加速比。加速**全部来自省掉 L 次 Python 循环与 numpy 临时数组**，代数复杂度、`O(L log L)` 训练 / `O(1)` 推理的渐近性质、`2·M·D` 状态一概没变 —— 所以是"白得"，不是拿精度或状态换的。

**反例如实登记**：
- `analytic_energy` 只有 ~1.36×（已向量化的小算子），不作为重写目标；
- L=8 极小档受 ctypes 调用开销影响，加速不代表热点收益；
- FFT 由 pocketfft 实现，C++ 重写不会赢，保留 numpy。

**第二次实现层修正**：改用 `std::fma` 后曾出现 D=32 档只有 1.2× —— 定位为 libm `fmaf` 的函数调用开销（默认 x86-64 基线不含硬件 FMA 指令）。改成**等价的 double 单次舍入形式**（`ai*bi` 先 float 舍入一次，其余用 double 精确算、最后单次舍回 float；float 乘积 48 位 < double 53 位，与 fmaf 逐位一致但无函数调用），加速恢复到 ~3.1–20×。仍是同一算术语义，不是换方法。

---

## 3. E156 / E157：无副作用与交付（P48 / P49 PASS）

- `purity_guard` **11/11**、E38、判定器自检全过；C++ 代码行禁用标识符扫描 **0 命中**（初版 5 个命中全部来自"无 QKV / softmax / 不依赖 torch / BLAS"的契约声明注释，已把判据改为只扫去注释代码行）；
- 状态审计：L=128/512/2048 下 `state_bytes` 恒 **4096 B = 2·64·8·4**，与 L 无关；
- 14 份关键历史读数/源码哈希**零漂移**；
- 清单后缀集合扩展到 `.cpp`（144 条），`build_fast.sh` 在清单内、`libsgc_fast.so` 不在；`INDEX.md` 增「C++ 可选加速后端」节并幂等同步。

---

## 4. 收口

| 项 | 结果 |
|---|---|
| E153 编译 | g++ 11.4，`-O3 -ffp-contract=off -fPIC -shared`；无第三方依赖 |
| E154 能力 | 状态逐位一致、输出差 ≤ 算子自身对偶误差、对偶 < 4e-5、gate/s0/3 模式全覆盖 |
| E155 性能 | 主档 **3.1×–约 20×**，渐近复杂度未变 |
| E156 副作用 | purity 11/11、禁用标识符 0、状态恒定、历史读数零漂移 |
| E157 交付 | `.cpp` 入清单、INDEX 同步、`.so` 本地一键重建 |
| 回归 | py_compile、purity 11/11、E38、判定器自检 |
| 证据图谱 v24 | **67 条，C8 仍唯一 OPEN** |

`E159 PASS`。两次实现层修正（FMA 路径对齐、double 单次舍入替代 libm 调用）与两次判据修正（对偶同输入、注释不计入禁用扫描）都改的是"怎么忠实翻译/怎么判"，没有放宽任何阈值、没有改任何历史读数。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。C++ 后端是本台 numpy 机制对照的**可选实现层**，不改变交接包 `sgc_torch.py` 的真机判据，也不构成 350m/1b/3b 真训或标准评测集的证据。

---

## 5. 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh          # 重建 libsgc_fast.so（本地产物）
python run_lab33.py      # ~7s -> results33.json（编译/等价/性能/副作用/交付）
python judge_realtrain.py --self-test
python purity_guard.py
```
