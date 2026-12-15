# 兼容层 v2：修正 v7 的两处接口错误

> **v7 的 `attention_compatible_mixer.py` 作废，勿用。**
> 唯一入口：`compat/attention_compatible_mixer_v2.py`。

## v7 错在哪（本轮读仓库源码后确认）

1. **backbone 签名错**：v7 调用 `backbone(q, k, v, causal=True, ...)`。
   仓库 `simplcore/core/arch/bsgc.py::BindingSpectralConv.forward(self, x)`
   **只接受一个张量 `x [B,L,dim]`**，内部自带 `addr_key / addr_value /
   addr_query` 残差投影 + 定容槽 + `raw_read_temp`(softplus τ) + `mem_gate`。
   它是**自包含 mixer**，不是 (q,k,v) 算子。
2. **形状桥错**：v7 让 backbone 直接在 `[B,H,S,D]` 上跑。
   但 SGC 的 `dim` 是 `hidden_size`。Qwen3-1.7B：`hidden_size=2048`,
   `Hq=16`, `head_dim=128` → **Hq·D = 2048 = H**，正好可以无损展平。

## v2 正确做法

```
hidden [B,S,H]
  → q_proj/k_proj/v_proj（保留 teacher 权重与形状契约）
  → QK-Norm → RoPE（顺序不能反）
  → q.transpose(1,2).reshape(B,S,Hq·D) == [B,S,H]
  → backbone.forward(x_bb)                # 仓库真实签名
  → reshape 回 [B,Hq,S,D] → o_proj → [B,S,H]
```

断言 `Hq·D == hidden_size`；不等时必须显式登记一个 `Hq·D→H` 线性适配
（新增参数，不能静默）。

## 对齐仓库真实参数

| v7 自造 | 仓库 bsgc.py 真实 | v2 |
|---|---|---|
| `write_score` | `addr_key/addr_value/addr_query`（残差形式） | 直接用仓库实现 |
| `cache_gamma` | `raw_read_temp`（softplus 锐度 τ） | 直接用 |
| `tau` 裸参 | 同上 | 直接用 |
| 自造 `BoundedExactMemory` | `BindingSpectralConv(n_slots=128, write_mode='bound')` | `build_backbone_from_repo()` |
| — | `write_mode='soft'`（仓库已证伪的失败对照） | 保留供消融 |

## 能力边界（必须写进申请）

backbone 是**自包含**的：内部从 `x_bb` 自己派生 addr key/value/query。
所以 teacher 的 **`k_proj` / `v_proj` 权重加载但不参与主干**。
这是「接口兼容 / 可训练性」验证，**不是能力继承**。
若要继承 teacher 的 K/V 表示，需额外 `3H→H` 适配层（新增参数）。

这条正好解释为什么「迁移 demo 不能作架构有效性证据」：
能力来自 `q_proj/o_proj` + 随机初始化的 backbone，不是 teacher 全量能力。

## 自检与反假迁移

- `contract_selfcheck()`：形状 / GQA `g=Hq//Hkv` / decode `S=1` /
  因果（扰动末位，前缀逐位不变） / `delta_sidecar`
- `delta_sidecar()`：把 `mem_gate` 置 `-1e4`（σ≈0，关记忆通道）比较输出，
  **必须 > 1e-6**，否则是假迁移（对应仓库 `verify_arch.py` 的 `delta_sgc`）

依赖 torch；沙盒仅做语法检查，需在本机 `--doctor` 后跑。
