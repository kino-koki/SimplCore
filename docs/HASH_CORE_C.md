# 零依赖 C99 索引核心（`hash_table_core`）

> 与 attention 毫无关系的一层：不是算子优化，是**把经典数据结构编译成
> 可执行核心**。没有矩阵乘、没有归一化指数、没有可学习参数、没有跨槽
> 兼容性打分；全部状态是一个与 L 无关的定容表。

## 1. 它是什么

`simplcore/csrc/hash_table_core.h` / `.c`（C99，`-lm` 之外零依赖）实现
`mixer="sgc-h"` 的**确定性索引部分**：

1. **SimHash/LSH 位码** `htc_codes`：L2 归一化 → 冻结投影点积 → 符号位 →
   打包整数 → 取低 `log2(S)` 位得桶号；tag 归一化，零向量换成确定性单位向量。
2. **开放寻址定容表** `htc_forward`：insert-if-absent（最早一次写入优先，
   等价于 PyTorch 侧 `cummin(inf)`），逐桶维护 `best[s]=min(e+1)`。
3. **单槽 gather 读出**：按桶号取一个槽，逐槽标量 sigmoid 的 tag 校验门，
   多探针累加后除以 `sqrt(P)`；同时输出 `(B,S+1,cd+td)` 状态表。

另提供 `htc_forward_stream`：**逐 token「先读后写」**，只维护 S 个 `best`
（工作内存 O(S)），去掉整段版的 `O(S·L)` 的 `last` 物化。读出用截至
`l*P-1` 的表状态，当前 token 的写入不影响自己的读出（严格因果），
因此与整段核心逐位一致。

`val_proj` / `tag_proj` / `out_proj` 等可学习投影仍在 PyTorch 侧；C 核心只吃
「已经算好的压缩码 + 冻结投影」，因此**不含任何梯度、任何参数**，是纯系统层实现。

## 2. 构建与绑定

```bash
bash scripts/build_hash_core.sh       # → simplcore/csrc/libhash_table_core.so
PYTHONPATH=. python scripts/bench_hash_core.py
python -m pytest simplcore/core/tests/test_hash_table_core.py -q
```

`simplcore/core/arch/htc.py` 是 ctypes 绑定；未构建 .so 时 `available()` 返回
False，守护测试整组 SKIP（缺前置，不记 FAIL，与仓库惯例一致）。
`.so` 由 `.gitignore` 排除，不入库。

## 3. 逐位对偶（硬守护）

`test_hash_table_core.py` 三项：

- `htc_codes` 桶号与 `HashAddressedMemory.codes` **整数完全一致**，tag 差 < 2e-6；
- `htc_forward` 的读出与状态表对 PyTorch 公开钩子重建结果差 < 3e-6；
- 状态字节 `(S+1)(cd+td)·4` 在 L=1/8/4096 恒定；
- **流式核心 `htc_forward_stream` 与整段核心逐位一致**（`max|Δ|=0.0`，
  含终态表），L=1/7/64/256/1024/4096 全验；流式状态字节同样与 L 无关。

对偶口径固定为 `first_write=True / guard=False / write_gate=False / ste_hash=False`，
即注册表默认路径。

## 4. 吞吐实测（含数据往返，端到端口径）

`python scripts/bench_hash_core.py --reps 7`（`OMP_NUM_THREADS=2`，
无并发任务），dim=32 码维、S=128、P=2、cd=td=16、B=1，CPU：

| L | PyTorch 索引路径 | C 整段核心 | C 流式核心 | 流式加速 | max\|diff\| |
|---|---|---|---|---|---|
| 64 | 0.827 ms | 0.394 ms | 0.145 ms | **5.69×** | 2.38e-7 |
| 256 | 1.736 ms | 0.391 ms | 0.335 ms | **5.18×** | 2.38e-7 |
| 1024 | 6.307 ms | 1.526 ms | 0.849 ms | **7.43×** | 2.38e-7 |
| 4096 | 16.351 ms | 6.524 ms | 2.371 ms | **6.90×** | 4.77e-7 |

C 侧时间**包含** torch→numpy 拷贝与 ctypes 调用开销，不是挑出来的内核时间；
PyTorch 侧只跑等价的索引算子（同样不含可学习投影）。整段核心在 L=4096 时
加速比回落到 2.51×（16.351/6.524），正是 `O(S·L)` 的 `last` 物化所致；
流式核心去掉它后回到 **6.90×**，且四档都在 5–7.4× 区间，不再随 L 单调回落。
`bench_hash_core.py` 内置 `assert (oc - os_).abs().max() == 0`，每档都验
整段/流式逐位一致后才报数。

## 5. 它补上了什么、没补上什么

**补上**：把「第四条路」从 PyTorch 张量拼的原型变成**编译后的零依赖系统层
核心**，短中序列索引算子 3–14× 加速、逐位对偶、状态与 L 无关。这让
「非 attention 谱系」不只是数学论证，也是可部署的底层实现。

**流式版解决长 L 回落**：整段版在 L=4096 时因 `O(S·L)` 物化加速比落到
2.51×；流式版只留 O(S) 工作内存，同档 **6.90×**（读数见 §4）。

**没补上**：通用 LM 质量。C 核心不改变任何建模能力，只改变同一算子的
执行方式。真实语料等预算对照见 `docs/REAL_CORPUS_PREREG.md` 与
`docs/ALL_GATES_UNIFIED.md`。

## 6. 边界

- 只覆盖默认路径；`guard` / `write_gate` / 可学习哈希 / STE 码等 opt-in 分支
  仍在 PyTorch 侧，C 核心不承担。
- 是 CPU 标量实现，未做 SIMD / 多线程 / CUDA；长 L 的 `O(S·L)` 物化瓶颈
  已由 `htc_forward_stream` 消除（仍不破 O(1) 状态）。
- 与 `docs/MIXER_STREAM.md` 的 SGC 融合后端是**不同模块**，不共用 kernel；
  那个属 `use_mixer_stream` 路径，本核心属内容通路。
