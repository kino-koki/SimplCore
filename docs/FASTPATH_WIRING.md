# fastpath 能力层接线：补上 `FASTPATH_BENCH` §3 登记的缺口

> 判据口径沿用仓库纪律：产物前固定、如实登记、不挑档、不冲抵既有台。
> 自证：`python3 scripts/fastpath_wiring_check.py` →
> `docs/FASTPATH_WIRING_CHECK.json`（**8/8 PASS**，纯 stdlib，不依赖 torch/GPU）。
> 本文件只登记**接线与静态自证**，不产生任何性能或质量宣称。

---

## 0. 结论

`docs/FASTPATH_BENCH.md` §3 明确登记过：

> `fast_proj` / `compile_forward` 是**构造器开关**，未接进
> `SimplCoreConfig` / `registry._build_*`，`equal_budget` 的真训臂根本没打开它们
> …… **这一步本轮没做**，如实登记为下一关。

**接线这一步本轮做了**：`SimplCoreConfig` 新增两个 opt-in 字段（默认 False），
`registry._build_sgc` 主名路径透传给 `SpectralGlobalConv`，于是
`equal_budget` 的 `--sc-override` 无需改源码即可开预注册 fastpath 臂。

**没做的是真跑**：本机无 torch/GPU，`equal_budget` 与 200M/10h 真机协议
都跑不了；`1–2× 是 GPU 可达目标` 的限定**继续有效**，1.27× 有没有被
压下去仍是 `NOT_EXECUTED`。不拿接线自证冲抵任何壁钟读数。

---

## 1. 改了什么（最小接线，零行为差异）

| 文件 | 改动 |
|---|---|
| `simplcore/core/model/config.py` | `SimplCoreConfig` 新增 `fast_proj: bool = False`、`compile_forward: bool = False`（紧邻 `use_mixer_stream`，附诚实边界注释） |
| `simplcore/core/arch/registry.py` | `_build_sgc` 的 `SpectralGlobalConv(...)` 调用新增 `fast_proj=bool(getattr(cfg,...,False))` / `compile_forward=...` |

约束：

- **只接主名 `sgc` 的 `SpectralGlobalConv` 一份**。其它旋钮分支
  (`UnifiedSGC` / `_build_sgc_expanded` / `_build_sgc_pole_expand` /
  `_build_sgc_h_long` / `_build_sgc_nogate` / …) 是不同实现，不传这两个
  参数，避免 `TypeError` 或静默忽略。
- `getattr(cfg, ..., False)` 兼容不带该字段的旧 config 对象；
  **缺省 False、缺省行为逐位不变**，与 fastpath.py「关闭时逐位等价」契约一致。
- 零新增参数 / 零新增算子 / 零新增架构改动：`FusedInGateProjection`
  对 `nn.Linear.weight` 做 `torch.cat` 视图共享，梯度照常回传，
  state_dict 与参数账不变；`maybe_compile` 只是包装可调用对象。
- 纯度三层不碰：无 attention / KV cache / softmax 打分 / RoPE / 随 L 增长状态。

`SpectralGlobalConv.__init__` 本来就有 `fast_proj` / `compile_forward`
两个形参与完整降级逻辑（`sgc.py` §438–451、§739–745），**本次没有改
sgc.py / fastpath.py 一个字** —— 缺的确实只是 config→registry 这段接线。

## 2. 静态自证（`8/8 PASS`）

`scripts/fastpath_wiring_check.py` 判据产物前固定：

| 门 | 判据 | 结果 |
|---|---|---|
| W1 | config 两字段存在、默认 `False`、类型 `bool` | PASS |
| W2 | `to_dict` / `from_dict` 往返键集合一致、显式置 True 可透传 | PASS |
| W3 | `registry._build_sgc` 主名路径把两开关透传给构造器 | PASS |
| W4 | `SpectralGlobalConv.__init__` 有同名形参；`fastpath.py` 提供两个能力类 | PASS |
| W5 | 参数账不变（开关不创建参数，融合投影只是权重视图） | PASS |
| W6 | 全默认 cfg 时透传值静态求值为 `False` | PASS |
| W7 | `maybe_compile(enabled=False)` 原样返回、`compile_info()` 不抛异常 | PASS |
| W8 | 接线不引入 attention / kv_cache / softmax_score / rope_table | PASS |

两个实现细节按仓库既有行为如实登记：

- `from __future__ import annotations` ⇒ dataclass 字段 `type` 是字符串
  `"bool"`，判据按字符串比较；
- `asdict` 会把嵌套 frozen dataclass 展平为 dict、`from_dict` 不还原，
  故不判对象相等，只判键集合与标量字段逐位一致。

`compile_info()` 本环境：`torch=False / torch_compile=False / cuda=False`
⇒ 融合投影仍可用（纯 torch 张量操作）、compile 与 CUDA plan 缓存自动降级
no-op，与 `FASTPATH_BENCH` §1 记录的一致。

## 3. 预注册 fastpath 臂：命令已就绪，真跑仍待设备

`simplcore/core/eval/equal_budget.py` 的 `_default_sc_cfg(preset, **over)`
直接 `SimplCoreConfig(**kw)`，`--sc-override K=V` 解析支持 `true`/`false`
⇒ **无需改 equal_budget 源码**，两档可直接开：

```bash
# 基线段（同语料 / 同预算 / 同 seeds）
python -m simplcore.core.eval.equal_budget --preset smoke \
  --baseline transformer --mode equal_token --seed 1234 \
  --out runs/fastpath/base.json

# 预注册 fastpath 臂：只多两个 --sc-override
python -m simplcore.core.eval.equal_budget --preset smoke \
  --baseline transformer --mode equal_token --seed 1234 \
  --sc-override fast_proj=true --sc-override compile_forward=true \
  --out runs/fastpath/fastpath.json
```

判据（`FASTPATH_BENCH` §3 产物前固定，**本轮未执行**）：同语料 / 同预算 /
同 seeds，两臂都报 `wall_seconds` 与 `X-heldout-ppl` 是否逐位不变，
再判定 `ALL_GATES_UNIFIED` §4 的端到端 `≈ 1.27×`（主档 66.17s vs 52.27s）
有没有被压下去。多 seed 用 `--seeds`，与 ICML 协议 `SEEDS=(1234,1235,1236)` 对齐。

**必须同时看到的限定**（`FASTPATH_BENCH` §2）：CPU 上 inductor 明确警告
`Torchinductor does not support code generation for complex operators`，
`compile` 档收益不稳定（L=1024 反而变慢）；单层 mixer 基准 ≠
8 层模型 + AdamW + 数据管线 + 评估的端到端壁钟。
故 `1–2× 是 GPU 可达目标`、`fastpath 不改变任何质量结论`
、`不能拿 1.15–1.51× 冲抵 1.27×` 三条**继续有效**。

## 4. 与既有台的关系

- 不改 `docs/FASTPATH_BENCH.md` §2 的 CPU 实测表与 §4 的宣称口径；
  只在 §3 把「这一步本轮没做」更新为接线已完成、预注册臂真跑仍待设备。
- 不冲抵 `TOTAL_FAIR` / `FASTPATH_ARBITRATION` / §1.1 机制对照 /
  `SPECTRAL_KERNEL_FUSION_ARBITRATION` / `AXIS_BOUNDARY_AUDIT` /
  `KERNEL_DYNAMICS_AUDIT` 各台。
- 融合轴是 numpy 参考实现的**实现级等价重写**；fastpath 接线是 torch
  主干的**构造器开关接线**，两者在不同代码路径、不同口径，互不替代。

## 5. 边界

纯静态/配置级自证：本机无 torch/GPU，**未实例化 mixer、未跑真训、
未测任何吞吐**。`docs/ICML_EXECUTION.json` 仍缺、`ICML_FINDINGS.md` 仍
`NOT_EXECUTED`；200M/10h 真机协议、GPU 内核收益、`equal_budget` fastpath
臂的配对 CI 全部未执行。
**README §9 不撤销**，门禁 100% ≠ 整体生产可用度 100%。
