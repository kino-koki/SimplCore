# 容量利用（Capacity Utilization）——治"给了容量不用"

> 训练侧约束，不改架构、不加参数、不引入注意力。默认全关，关闭时逐位等价。

## 问题

SGC 每层给了 M 个阻尼振荡基（默认 64），门控 `u = in_proj(h) · σ(gate_proj(h))`
逐基加权。但实测反复出现**自由度退回均匀解**：路由熵锁在 ≈ln4、新轴零增益、
λ→0.982。含义是——每个 token 把 M 个基**等权混合**（σ≈0.5 处处），M 个基退化
成一个有效核，**容量白给**。这才是"通用性不如 Transformer"的高杠杆根因，比缺
召回/缺注意力更值得先攻。

这和 MoE 的专家坍塌/负载均衡是同一类病；但 SGC 门是逐基 sigmoid（非 softmax
路由），所以约束要自己写，不能照搬 Switch 的 softmax 辅助损失。

## 两个互补项

- **specialization（逐 token 选择性）**：`Σ_m[g·log g+(1-g)·log(1-g)]` 的伯努利熵，
  最小化 → 每 token 的门远离 0.5、变尖锐（有偏好）。坍塌时=ln2(最大)，全 0/1 时=0。
- **balance（跨 token 利用率）**：`(mean_over_batch(g) − target)²`，最小化 → 每个基
  的平均使用率贴近 target(默认0.5)，惩罚死基(→0)与常开基(→1)。

合起来：specialization 让**单 token 有偏好**，balance 让**不同 token 偏好不同基**
→ 逼出门控"分工"，把 M 维用起来。

## 用法（训练脚本）

```python
from simplcore.core.arch.capacity import (
    CapacityUtilizationLoss, attach_gate_cache, collect_and_compute)

# 构建模型后：给所有 mixer 挂门控缓存（仅训练）
attach_gate_cache(model, enabled=True)
loss_fn = CapacityUtilizationLoss(specialization=0.01, balance=0.01, balance_target=0.5)

for batch in loader:
    optim.zero_grad()
    logits = model(batch.x)
    task = ce_loss(logits, batch.y)
    cap, terms = collect_and_compute(model, loss_fn)   # 收集本步所有层门值
    loss = task + (cap if cap is not None else 0.0)
    loss.backward()
    optim.step()
    # terms: {"specialization":.., "balance":..} 记日志、校准系数
# 收尾/评估前摘下
attach_gate_cache(model, enabled=False)
```

另可在构造 mixer 时传 `gate_init_spread=0.3~0.5`：用该 std 重采 gate_proj 权重，
让各基从 step0 就分化（打破对称初始化）。默认 None=保持原行为。

## 系数怎么定

- 起点：`specialization=balance=0.01`（远小于主任务 CE，仅作"轻推"）。
- 观察 `terms`：specialization 应从 ≈ln2(0.69) 往下走、balance 应下降；若主任务
  loss 明显变差，调小系数。
- **这是待卡上验证的杠杆**：本模块只保证数学正确、方向正确、默认零影响；任何
  "提升质量/加速"的数字都要在 GPU + 真实语料上预注册实验才能下结论。

## 不变量

- 默认 `gate_cache.enabled=False` → `_project_content` 不 push，逐位等价。
- `CapacityUtilizationLoss` 无参数、纯函数；两系数=0 时返回 0 且不算图。
- 不引入 attention / QKV / softmax路由 / RoPE / KV；纯度不受影响。
- FFT/IIR 对偶、O(1) 流式状态均不受影响（只在训练 forward 读门值，不改算子）。

守护测试：`simplcore/core/tests/test_capacity.py`（无 torch 自动 SKIP）。
