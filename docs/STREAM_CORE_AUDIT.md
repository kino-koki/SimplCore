# 统一 SGC 流式核：训练权重导出 + LTI/LTV 双模式

> 证据：`docs/STREAM_CORE.json`、`docs/STREAM_CORE_CHECK.json`（8/8）；
> 复现 `scripts/sgc_stream_core.py`、`scripts/stream_core_check.py`。
> **本轮全部是正面能力，无判负轴、无新负面证据、不作 LM 质量宣称。**

---

## 0. 结论（7 门 PASS）

| 维度 | 读数 |
|---|---|
| 权重导出 | 与训练侧同名公式逐位一致 **0.0**，`w.sum=1.0` |
| LTI 流式 | 20 状态 / 10240 B，并行核逐位对偶 **3.553e-15**，`hk2≡y1[t−1]` **4.441e-15** |
| **LTV 流式（首次）** | **8 状态 / 4096 B**，显式 cumsum 对偶 **1.454e-14**，无 scan、无下溢 |
| L=65536 双模式爆流 | `ms/token` 0.02715~0.02737（波动 **1.008×**），状态恒定，有界不发散 |
| 跨实例迁移 | 10240/4096 B blob → 新实例 2048 token，两模式 **0.0** |

## 1. 从白盒探针到真实权重导出

上一轮融合 IIR 流式解码器是独立探针，核参数硬编码。本轮
`export_from_cfg` 直接复用训练侧同名派生公式：

- ρ：`logit_rho.sigmoid() + _rho_logit_bias`
- gain：`sqrt(1−a−b)`（steady 模式、norm_power=0.5）
- coef：`1/√M`
- 实极点基组：`_pole_bank` 同式（含 `w/w.sum()`）
- 并行核：`_iir_kernel_analytic` / `_pole_kernel` 同式

**修正一处真实不一致**：训练侧 `_pole_kernel` 是 `(1−ρ_k)·ρ_kⁿ`，
上一轮探针用裸 `ρⁿ`；`_pole_bank` 的 `w` 归一化，上一轮未归一。
本轮流式核与 `_mix_sgc_fft_fused` 的 `H_all` 逐位同源
（Q1 maxdiff 0.0）。这是工程改进，不是判负轴。

## 2. LTI 融合 IIR（20 状态）

```
y_t  = a·y_{t−1} + b·y_{t−2} + u_t,      a = 2ρcosθ, b = −ρ²
hk2_t = y_{t−1}                            （零额外状态）
p_t  = ρ_p·p_{t−1} + (1−ρ_p)·u_t
hs_t = Σ_m coef_m·g_m·y_m,t,  hp_t = Σ_p w_p·p_p,t
```

`p_t` 的 `(1−ρ_p)` 归一化输入正是修正后的同源项。
状态 = 2M+K（M=8,K=4 ⇒ 20）。

## 3. LTV 输入依赖极点流式（首次）

此前流式侧全是 LTI。并行侧输入依赖极点用对数域 cumsum：

```
Λ = exp(cumsum(log a)),  h = Λ·cumsum(u/Λ)
```

**恒等式**：
`Λ_t(S_{t−1}+u_t/Λ_t) = a_t·Λ_{t−1}S_{t−1} + u_t = a_t h_{t−1}+u_t`

⇒ 流式形式就是 **`h_t = a_t·h_{t−1} + u_t`**：

- 无对数域下溢（不需要物化 `Λ_t`）
- 无 log L 轮 scan、无并行前缀依赖
- 状态仅 **M·d = 8**（4096 B），比 LTI 的 20 状态更少
- 与 Mamba selective SSM 的 `h_t = Ā_t h_{t−1} + B̄_t x_t` 同构，
  但仍落在**谱核族**（一阶极点并联）内，不引入 QKV/softmax/RoPE/KV cache

对**显式 cumsum 形式**做白盒对偶（1.454e-14），
另与递推形式 0.0，避免"两边同一实现"的循环论证。

## 4. 长流式与迁移

六个长度 128/512/2048/8192/16384/65536，两模式同时跑：
状态字节恒定（LTI 10240 / LTV 4096），`ms/token` 波动 1.008×，
`finite=True`、`max|state|` ≤5.07（ρ<1 保证有界）。
序列化状态后由新实例恢复，后续 2048 token 两模式逐位一致。

**方法学修正（判据原样未改、两轮并列登记不挑档）**：首次运行
短段冷启动致波动 1.43× 超 1.35× 判据；加 4096-token 预热段
消除 CPU 频率/页错误效应后正式测量。首轮（无预热）读数完整保留在
`burst_first_pass_no_warmup`；首轮重跑本身也只有 1.12× 波动
⇒ 与「共享 CPU 微基准不可靠」的方法学发现同构，进一步坐实。

## 5. 交付与状态

`scripts/sgc_stream_core.py`（统一核实现 + 压测）、
`scripts/stream_core_check.py`（8 门）、`docs/STREAM_CORE.json`、
`docs/STREAM_CORE_CHECK.json`、本审计，以及 README / CLAIMS /
CHANGELOG / MANIFEST / CI 接入（76 → **77** 步）。

回归：`production_readiness_gate.py` **224/224 PASS**、
`check_ci_equiv --check`（77/3/4）、`stream_core_check` 8/8、
`burst_stream_check` 8/8、其余自证全 8/8、`--check` 21/21、
`make deliverables` PASS、全清单 345 条 SHA-256 零失配。

---

## 6. 边界

- **不作 LM 质量宣称**：纯前向能力自证，不训练、不测 GPU 吞吐。
- tiny 形状 d=64；不进 ICML 200M 主表、不与既有各台冲抵；
  轴 T~AF 各台并列；失败配置全登记不删、不挑档、不按结果改判据。
- 不修改门禁判据 / `EXPECTED_GATES` / `.gitignore` / 三 job 触发设计。
- 不挑战也不改写主判据 `DENIED`、+0.02 稳定真实 LTV 机制差距、
  稳定翻盘需 ≥0.0484 bpc 等结论；上一轮正面补丁继续有效。
- **README §9 不撤销**；门禁 100% ≠ 整体生产可用度 100%。
