# fastpath 训练加速能力层：CPU 实测与边界

> 承接 `abe4d5c` 的 `simplcore/core/arch/fastpath.py`（opt-in、默认关、
> 关闭时逐位等价）。那一节的诚实边界写「**CPU-only 沙盒未测得任何训练加速
> 数字**，1–2× 是 GPU 上的可达目标」。本文件把这个缺口补成**实测读数**，
> 同时说清它**没有**消除哪一堵墙。

## 0. 先修一个真 bug：基准脚本与当前主干 API 脱节

`scripts/bench_train_speed.py` 原来按已退役的 API 写：

- `SpectralGlobalConv(long_path="fft"|"scan")` —— 当前主干构造器**无**
  `long_path`，直接跑报
  `TypeError: unexpected keyword argument 'long_path'`；
- `fft_causal_conv(..., cK=cK)`、`mixer._cached_kernel_freq()` ——
  当前主干 `fft_causal_conv` 只有 `(u, kernel, fft_dtype)` 三个参数，
  `_cached_kernel_freq` 不存在；
- `forward_chunk()` 返回 tuple，脚本当 Tensor 用。

这些是**历史支线/已退役能力**（`long_path="scan"` 的关联-scan、`cache_kernel_freq`
频域核缓存）留下的悬空调用。已把脚本整体对齐当前主干：去掉 `long_path` 与
scan 臂，解码档改成「每次重算 (L,D) 核 vs 复用缓存核张量」的等价对照，
`forward_chunk` 取 `out[0]`，并统一用推荐配方的 `init_mode="linear"` +
`kernel_norm="analytic_l2"`（避免 logfreq 秩亏警告污染计时）。

同轮还修掉 `test_fastpath.py::test_get_forward_no_compile_is_identity` 的
**恒 FAIL 断言**：`m.get_forward() is m.forward` 对 bound method 永远为 False
（每次访问实例方法都新建对象），与实现无关。改为 `==` 并加
`__func__ is __func__` 的同一性判据，守护语义不变。

## 1. 复现命令

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=. \
  python scripts/bench_train_speed.py --mode both \
  --L 128 512 1024 --warmup 3 --iters 10 --out runs/bench_train_speed.json
```

`compile_info()` 在本环境：`torch=True`、`torch_compile=True`、**`cuda=False`**。
`--with-attn` 的 softmax 参照臂**只在评估基准内**，不进架构、不进注册表，
与 `eval/mqar.py` 参考臂协议白名单同一定位。

## 2. 单层 mixer 前向+反向壁钟（dim=256 / bases=32 / batch=4）

| L | fft | fast_proj | compile | 两者同开 | chunk | 直接全核卷积 |
|---|---|---|---|---|---|---|
| 128 | 24.099 ms | 20.193 ms | 23.029 ms | **15.983 ms** | 15.604 ms | 10.186 ms |
| 512 | 79.060 ms | 59.219 ms | 52.490 ms | **52.845 ms** | 53.565 ms | 158.952 ms |
| 1024 | 119.819 ms | 113.651 ms | 120.335 ms | **104.216 ms** | 118.735 ms | 610.857 ms |

相对基线的加速：`fast_proj` **1.05–1.34×**、`compile` **1.00–1.51×**、
**两者同开 1.15–1.51×**。解码态复用 (L,D) 核张量：L=128 **1.57×**、512 1.01×、
1024 1.14×。

**必须同时看到的降级证据**：CPU 上 inductor 明确警告
`Torchinductor does not support code generation for complex operators.
Performance may be worse than eager.` —— `compile` 档的收益不稳定
（L=1024 反而 120.335 > 119.819ms），因为 FFT 的复数算子没被融合。
所以「1–2× 是 GPU 可达目标」这一限定**继续有效**，本表只是 CPU 单机读数，
不是 GPU 结论。

## 3. 它没有消除的墙

`docs/ALL_GATES_UNIFIED.md` §4 登记的端到端真训壁钟仍是
**统一档 ≈ 基线 1.27×**（主档 66.17s vs 52.27s）。原因很直接：

- `fast_proj` / `compile_forward` 是**构造器开关**，未接进
  `SimplCoreConfig` / `registry._build_*`，`equal_budget` 的真训臂
  根本没打开它们（默认关、逐位等价是刻意设计）；
- 单层 mixer 基准 ≠ 8 层模型 + AdamW + 数据管线 + 评估的端到端壁钟；
- CPU 上 compile 对复数算子不融合。

⇒ **不能拿本表的 1.15–1.51× 去冲抵 1.27×**。要真改善端到端训练壁钟，
下一步是把两个开关接进 config 与 registry，在 `equal_budget` 里开一组
预注册的 fastpath 臂（同语料 / 同预算 / 同 seeds、报 `wall_seconds` 与
`X-heldout-ppl` 是否逐位不变），再判定 1.27× 有没有被压下去。
**本轮没做**，如实登记为下一关。

**后续补记（2026-12-27）：接线这一步已做，真跑仍未做。**
`SimplCoreConfig` 新增 `fast_proj` / `compile_forward`（默认 False），
`registry._build_sgc` 主名路径透传，`--sc-override` 无需改源码即可开臂；
`scripts/fastpath_wiring_check.py` 静态自证 8/8 PASS。命令、判据与限定见
`docs/FASTPATH_WIRING.md`。本机无 torch/GPU ⇒ **预注册臂真跑、
`wall_seconds` 与 1.27× 是否被压下去仍是 `NOT_EXECUTED`**；
§2 的 CPU 读数、`1–2× 是 GPU 可达目标`、不得冲抵 1.27× 三条全部继续有效。

## 4. 与宣称口径的关系

- fastpath 不引入任何 attention / KV / softmax 打分 / RoPE / 位置表，
  不改 O(1) 状态契约与纯度三层 —— 与 `README.md` §1 的纯 SGC 身份不冲突；
- 它**不改变任何质量结论**，`docs/ALL_GATES_UNIFIED.md` §1.5 的
  稳健性反例（96k / 128k 预算档、独立 paper 语料档）与「最终口径」照旧成立；
- 唯一被补上的是「CPU 沙盒未测得训练加速数字」这一句 —— 现在测了，
  数值见 §2，且仍带 GPU 限定。
