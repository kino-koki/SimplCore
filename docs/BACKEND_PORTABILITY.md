# 后端可移植性：从单 CUDA 到设备无关（含海光 BW1000 DCU）

日期：2026-12-07 · 本轮起，**架构层不再绑定任何具体加速卡**。

## 一、改了什么

| 项 | 改前 | 改后 |
|---|---|---|
| 算子源码 | `mixer_stream_cuda.cu` / `srf_stream_cuda.cu`（仅 nvcc） | `mixer_stream_device.cpp` / `srf_stream_device.cpp`（nvcc 或 hipcc 同源编译） |
| 归约假设 | 硬编码 warp=32：`&31`、`>>5`、`offset=16`、`__shared__ warp_buf[8]`、`__shfl_down_sync(0xffffffff,…)` | `csrc/device_runtime.h` 的 `sc_block_reduce`，按运行时设备内建变量 `warpSize` 自适应 |
| 后端选择 | 契约头部写死「目标硬件为单张 目标加速设备」 | `core/backend/device_portability.py` 在部署期探测；契约层零型号 |
| 构建入口 | 单卡战役脚本 | `scripts/build_backend.sh BACKEND=cpu\|cuda\|hip`，arch 由工具链给出 |
| 单卡专项脚本 | `bench_train_throughput.py`、`train_tuan_local_proof.ps1`、`arm_boot.pid`、`AUDIT_CUDA_BACKEND.md` | 已删除；通用 `bench_streaming.py` 保留（测 O(1) 状态，与型号无关） |

**16-op `sc_*` ABI 一字未改**，`purity.py`、`SimplCoreConfig.validate()` 一字未改，
FFT↔IIR 双形式与因果约束不变。改动只发生在「设备适配层」，不动数学。

## 二、为什么是 HIP / DTK

海光 BW1000 属 DCU 系列，软件栈为 DTK（基于 ROCm/HIP 定制），编译器 `hipcc`，
运行时头文件 `hip/hip_runtime.h`，CUDA API 由 `hipify-perl` / `hipify-clang`
映射到 `hipMalloc` / `hipMemcpy` / `hipStreamCreate` 等；`<<<grid,block>>>`
启动语法与 CUDA 一致 [citation:3][citation:9][citation:13]。

三个必须记住的事实（写进代码注释，避免再踩）：

1. **DCU 在 DTK 的 torch fork 里以 `device.type == "cuda"` 形态暴露**，
   所以「是不是 DCU」不能靠 `torch.cuda` 判断；`probe_backend()` 改查
   `hy-smi` / `hipcc` / `DTK_HOME` / `/opt/dtk` [citation:8]。
2. **wavefront 宽度 64，NVIDIA warp 是 32**。硬编码 32 位 lane 掩码、
   `&31`、`<<5`、32 位整数移位在 64 宽束上会静默出错 [citation:6][citation:9]。
   这就是本轮把 `block_reduce` 换成 `sc_block_reduce` 的原因。
3. **DTK ≠ 社区 ROCm**：路径通常是 `/opt/dtk` 而非 `/opt/rocm`，
   直接用社区 ROCm 镜像会踩坑；`hy-smi` 只在容器内存在 [citation:7][citation:8]。

## 三、构建与验收

```bash
# CPU 参考后端（任何机器可跑，fp32 数值 oracle）
BACKEND=cpu bash scripts/build_backend.sh

# CUDA 与 HIP 由构建机工具链决定，arch 不写死在脚本里
BACKEND=cuda bash scripts/build_backend.sh
BACKEND=hip  bash scripts/build_backend.sh     # 海光 DTK / DCU
```

验收清单（与 `backend_contract.py` 的 9 项一致性检查对齐）：

- [x] `dlopen` 符号校验：**14 个 ABI 设备内核 + 1 个版本符号**全命中
  （契约 16 op 中 `evidence_uncertainty_gate` 拆 3 个 ABI 符号，
  4 个宿主簿记按设计不进 ABI；详见 `backend_contract.ABI_SYMBOL_MAP`）
- [ ] FFT↔IIR 双形式逐位一致、分块状态携带、回滚逐位恢复
- [ ] 32 宽与 64 宽束下 `sc_block_reduce` 结果一致（同 seed、容差 1e-4）
- [ ] 纯度守卫仍 `PURE`（无 Q/K/V、无 SDPA、无 KV cache、无位置表）
- [ ] 设备探测回退链：显式 override > DCU > CUDA > CPU_REF

## 四、诚实边界（本轮未做的）

- 沙盒无 `nvcc` / `hipcc` / DTK / torch，**未编译任何设备二进制、未在 DCU 上实跑**；
  本轮交付的是源码级可移植改造 + host 分支语法自检 + 探测模块的离线运行验证。
- `hipify` 自动转换不覆盖内联 PTX、NVIDIA 专有库扩展与部分 launch_bounds 语义，
  本项目 kernel 未使用这些特性，但真实工具链上的编译与性能仍需在目标机验收 [citation:10][citation:13]。
- **不承诺性能等价**：wavefront 分化、寄存器占用、arch 相关优化由部署侧处理，
  架构层只保证数学契约一致。
- 历史留档（`CHANGELOG`、`paper/reports/REVISION_LOG.md`、`atlas/`、
  `artifacts/` 证据 JSON）里仍保留当时的卡型号字样，那是**读数记录**，
  不代表现行架构支持或绑定该型号，本轮刻意不篡改证据。


---

## 五、R42 补充：本地可判定项已全部跑实（2026-12-07）

上一版的诚实边界写的是「未编译任何设备二进制、未在 DCU 实跑」。
本轮把其中**所有在无 GPU 机器上能判定**的部分补成一条命令：

```bash
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh
# 或
python3 scripts/validate_backend.py
```

`scripts/validate_backend.py` 纯标准库 + numpy，**零 torch / 零 GPU / 零 DTK**，
26 项断言分七组：

| 组 | 补实了什么 |
|---|---|
| V1 | CPU 参考后端**真编译**；修了上一版脚本漏掉的 `-ffp-contract=off`（契约 `P0-chunked-carry` 禁止 FMA 收缩的硬要求，漏了会让分块 vs 整段无法逐位一致） |
| V2 | 真 `dlopen` + `sc_abi_version()==1` + **14 个 ABI 设备符号**全命中；并显式断言 4 个宿主簿记不进 ABI |
| V3 | 5 个算子走**真 ctypes 编组**（指针 / shape / dtype / 输出回填），与 numpy 参考对照，max\|Δ\| < 1e-5 |
| V4 | `sc_block_reduce` 的 32 宽 warp 与 64 宽 wavefront **数值等价**：8 trials，`worst_rel=2.47e-07`、`worst_cross=4.93e-07`；并断言设备版与模拟版共用结构宏 |
| V5 | 后端探测：override 优先级、`hy-smi` DCU 桩、`nvcc` CUDA 桩、无工具链 CPU 回退、`warp_hint` 32/64 |
| V6 | 16-op 契约对 HEAD 逐位不变、`purity.py`/`config.py` 未改、改造层零具体卡型号 |
| V7 | 全仓零真 token / 零沙盒绝对路径 |

报告输出到 `docs/BACKEND_VALIDATION.json`。

### 两处口径修正（比新增断言更重要）

**① 「16/16 个 `sc_*` 符号全命中」是错的。** 契约的 16 个 op 里：
`evidence_uncertainty_gate` 在 ABI v1 拆成 `evidence_gate_parallel` /
`evidence_gate_chunk` / `uncertainty_gate` 三个符号；
`stream_state_init` / `stream_state_serialize` / `weight_decay_exempt` /
`shard_allreduce` 是**宿主侧簿记**，按 `backend_bridge.py` 的设计约定不进 ABI。
所以 `16 - 1 - 4 + 3 = 14` 个 ABI 键 + 1 个版本符号才是正确口径。
单一事实源已写进 `backend_contract.ABI_SYMBOL_MAP` 与 `abi_symbols()`。

**② 上一版只做了 `g++ -fsyntax-only`，没验数值。** 那版 host 分支的
`sc_shfl_down_sync` 是恒等 `(v)`，归约根本没真跑。本轮新增
`sc_block_reduce_host_sim`：按 `__shfl_down` 语义（源 lane 越界返回自身值）
逐轮双缓冲模拟，设备版与模拟版共用 `SC_NWARPS` / `SC_WARP_FIRST_OFFSET` /
`SC_WARP2_FIRST_OFFSET` 三个结构宏，改结构必须改宏，不许各改一份。

### `backend_acceptance_plan(kind)`

`backend_contract.py` 新增按探测后端生成验收清单的函数（不 import torch、
不绑定卡型号）：`cpu_ref` 全本地可验；`hip_dcu` 追加 hipcc/DTK 编译、
wavefront=64 归约一致、`hy-smi` 设备枚举；`cuda` 追加 nvcc 与 warp=32 对照。
与 `device_portability.probe_backend()` 串起来就是「部署期决定后端 → 自动生成该后端的验收表」。

### 仍未做（不因本地全绿而抹掉）

- 无 `nvcc` / `hipcc` / DTK / torch → **未编译任何设备二进制、未在 BW1000 DCU 实跑**；
  V4 是 host 数值模拟，不是设备执行。
- 9 项 `conformance_runner` 对照 torch oracle 仍须目标机跑（该模块 import torch）。
- `hipify` 不覆盖内联 PTX / NVIDIA 专有库扩展 / 部分 launch_bounds 语义；
  arch 参数、wavefront 分化、寄存器占用、RCCL 多卡扩展都在部署侧 [citation:10][citation:13]。
- **不承诺性能等价**。本地全绿只证明数学契约与可移植结构自洽。


---

## 六、R43：全 14 个 ABI 算子 + 7 条契约硬项（2026-12-07）

上一轮 V3 只冒烟了 5 个最简单的算子（emb/rmsnorm/gemm/swiglu/residual）。
本轮新增 `scripts/validate_backend_ops.py`，**把 ABI_SPEC 的 14 个设备内核
全部**走一遍真 ctypes 编组，与 numpy 数值规格逐项对照；`validate_backend.py`
以 V8 组把它接入主链，一条命令即 50 项：

```bash
BACKEND=cpu VERIFY=1 bash scripts/build_backend.sh   # 26 + 24 = 50 项
python3 scripts/validate_backend_ops.py              # 单独跑全算子套件
```

### 与上一轮的差别

| | R42 | R43 |
|---|---|---|
| ctypes 编组 | 隐式参数转换 | **14 个函数全部显式 `argtypes`/`restype`**（张量数 / double 数 / int64 数逐一对 C 声明） |
| 覆盖算子 | 5 | **14（ABI_SPEC 全量）** |
| 数值规格 | 5 个 numpy 表达式 | 14 个显式 fp32 顺序累加 oracle（不用 BLAS 并行求和） |
| 契约硬项 | host 归约模拟 | 7 条，见下 |

### 7 条硬项（此前只在目标机 / import torch 才能验）

| | 项 | 实测 |
|---|---|---|
| H1 | `P0-chunked-carry`：IIR 整段 vs 分两段带状态，**输出与终态逐位一致** | `dev = 0.0` |
| H2 | 因果性：`spectral` / `depthwise` 改未来输入不影响过去输出（各 1 项） | `dev = 0.0` / `0.0` |
| H3 | **FFT↔IIR 双形式**：二阶递推冲激响应核 `K[τ]` 与时域谱卷积一致 | `dev = 1.19e-07`（契约容差 4e-5） |
| H4 | `evidence_gate_parallel ≡ chunk` 分块携带 | `dev = 0.0` |
| H5 | AdamW 冻结位 `p/m/v` 逐位不动 | `dev = 0.0`（3 位） |
| H6 | `ce_loss` 的 `-100` 忽略 == 有效子集 mean | `dev = 0.0` |
| H7 | 参考后端零注意力算子符号（扫 9 个禁用名） | `hits=[]` |

H1 是上一轮修的 `-ffp-contract=off` 的**直接数值证据**：禁止 FMA 收缩后，
分块与整段的浮点运算序列完全相同。H3 则把契约 `C-dual-form` 从"目标机
跑 torch oracle 才知道"变成"纯 numpy + ctypes 本地可验"——构造
`K[0]=c, K[1]=ac, K[τ]=aK[τ-1]+bK[τ-2]`，单振荡器 `use_coef=1` 的 IIR
输出与 `spectral_causal_conv(u,K)` 在 1.19e-07 内一致。

### 三处口径修正

1. **`weight(D,1,K)` 是三维**：`causal_depthwise_conv` 的 C 实现读
   `wsh[2]` 取 `K`，拍平成 `(D,1,K)`；首版 oracle 误用二维 `(D,K)`，
   导致 `K` 越界读到垃圾、`new_buf_len=0`。改回三维后两臂 `dev=0.0`。
2. **`energy_sum(b)` 是标量**：`evidence_gate_chunk` 的初值须按 `es0[b,0]`
   取标量，写成 `es0[b]` 会把 `(1,)` 数组一路传播到最后赋值报错。
3. **显式签名才叫契约**：上一轮靠 ctypes 默认转换虽能过，但 int64 标量
   与 `int64_t*` 出参混用有静默风险；本轮逐函数钉死 `argtypes`。

报告：`docs/BACKEND_OPS_VALIDATION.json`（24 项逐条带 dev/tol/note）。

### 仍然不做（不因 50 项全绿而抹掉）

- 验的是 **fp32 CPU 参考后端自身的数学正确性**，不是 nvcc / hipcc 编译产物，
  也不是海光 DCU 上的执行结果。它的意义是让目标机 9 项
  `conformance_runner` 的**对照对象可信**。
- 设备二进制编译、DCU 实跑、wavefront 分化 / arch 优化 / RCCL 多卡扩展、
  性能等价 —— 全部仍须目标机，清单见 `backend_acceptance_plan(kind)`。
