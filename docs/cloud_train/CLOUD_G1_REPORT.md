# 继续：让 §1.1 转正主干本身也便宜（严格等价展平 v2）

日期：2026-12-26。仓库 `kino-koki/SimplCore` HEAD `2a90288`，
**仓库源码一字未改**。承接 `CLOUD_FAST_REPORT.md` 留下的开放项：
F2 在 §6 兼容别名路径上做到 P1–P6 全过，但 §1.1 主干
（`sgc_h_long_enabled=true`）的逐步循环退化未解决，线 B 展平 v1 不收敛。

**结论：v2 换算法后收敛，主干训练侧从 11.23× 慢降到 3.83×（较逐步版快 2.93×），
且 3-seed 质量与 D1 档逐位相同、纯度/对偶/状态/缺省全过。但 P1（≤1.5×）
对主干仍未达标 —— 主干本身便宜仍是开放项，F2 仍是唯一 P1–P6 全过解。
另附一条上轮报告的勘误。**

---

## 0. 环境侧插曲（如实登记）

本轮开始发现用户级 site-packages 被重置、torch 2.9.1 消失；重装时
`/` 10 GiB 一度用到 89%，导致 `libtorch_global_deps.so` 写入不完整，
`import torch` 报 OSError。用 `--no-deps --force-reinstall` 补齐后恢复
（`torch 2.9.1+cu128`、`cuda_available=False`），所有命令显式带
`PYTHONPATH=/var/lib/yb-home/.local/lib/python3.12/site-packages`。
这不是实验读数，但影响复现，故登记。

## 1. v2 算法：为什么 v1 不收敛、v2 收敛

`fast_long_hash.py`（v1）把 `L*P` 个写事件展平后做**全事件不动点迭代**
求 `eff`，L=16/32/64 三档均不收敛（登记在上轮）。

`fast_long_hash_v2.py`（v2）换思路：写事件的 `eff` **只依赖同槽内更早事件
的 eff**（`same` 比的是"最近一次 eff 的 tag"，`hi` 比的是"距最近 eff 的槽深"）。
⇒ 按 `(b, slot)` 分组重排成 `(B,S,K)`（K = 实际最大槽深，由 `rank.max()` 确定），
沿 k 做 K 轮 **(B,S) 张量递推**，每轮纯 torch 操作，确定性收敛，
**没有 over-L 的逐步循环**。前提不满足（write_gate / 常数增益 / ste_hash 开启
或传入 state）⇒ 返回 None 自动回退原实现，明确、不静默、不破纯度。

逐位等价核验（`flat_check_v2.py`，L=16/32/64/128，与逐步 `forward` 比）：

| L | 输出 max\|Δ\| | 梯度 max\|Δ\| | 状态 v | occ/freq |
|---:|---:|---:|---:|---|
| 16 | 7.15e-07 | 5.96e-07 | 8.34e-07 | 0.0 / 0.0 |
| 32 | 5.96e-07 | 9.54e-07 | 8.34e-07 | 0.0 / 0.0 |
| 64 | 7.15e-07 | 9.54e-07 | 8.34e-07 | 0.0 / 0.0 |
| 128 | 1.19e-06 | 1.91e-06 | 1.19e-06 | 0.0 / 0.0 |

浮点舍入级等价（不同运算顺序），非严格逐位 0；训练 200 步后是否累积，
由下面的 3-seed 实测回答。

## 2. 主干展平训练 G1（3 seeds，与 D1 同契约）

`cloud_flat_train.py` 在模型构建后调用 `fast_long_hash_v2.install(model)`，
日志打印 `[flat] installed v2 on 2 LongContextHashMemory module(s)`；
其余全部委托仓库自己的 `simplcore.core.training.train.main.main()`。
配置 `sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0`（D1 档，常数增益全关）。

| seed | D1 val_loss | **G1 val_loss** | D1 wall | **G1 wall** |
|---:|---:|---:|---:|---:|
| 1337 | 2.650885922568185 | **2.650885922568185** | 187.5 | 58.4 |
| 1234 | 2.6546931947980608 | **2.6546931947980608** | 191.5 | 70.0 |
| 1235 | 2.660014731543405 | **2.660014731543405** | 188.0 | 64.8 |

⇒ **3/3 seed 逐位完全相同**（`G1−D1` 配对 Δ=0.0、CI [0.0,0.0]），
浮点舍入差在 200 步训练后未累积成任何质量差；
`G1−base` Δ −0.0041、CI [−0.0109,+0.0001] 统计持平。

**训练侧**：平均 189.0s → **64.4s（2.93× 提速）**；相对 base 平均 16.83s
从 **11.23× 降到 3.83×**。

## 3. 判据逐项

| 判据 | 实测 | 结果 |
|---|---|---|
| **P1** 便宜 ≤1.5× | **3.83×** | **FAIL**（主干仍未达） |
| **P2** 质量无副作用 | 3/3 seed 与 D1 逐位相同 | **PASS** |
| **P3** 纯度 | 无 QKV / softmax 成对打分算子 / 跨槽归一 / RoPE 算子 / 增长 KV；核时不变、哈希读固定维向量 | **PASS** |
| **P4** 三形式对偶 | 展平 forward vs chunk / stream 均 **3.73e-08**（门槛 6e-7） | **PASS** |
| **P5** 状态 | 四长度恒 **35,392 B**；展平是 K 轮 (B,S) 递推，非 L 逐步循环 | **PASS**（含如实注记） |
| **P6** 缺省逐位不变 | 7 个源码/配置 sha 未改；重跑 base seed=1337 `2.6617856366293773` 逐位相等 | **PASS** |
| 门禁 | `validate_imports.py` 8/8；`verify_pipeline.py --quick` 5/5 + 2 SKIP | **PASS** |

⇒ **主干路径 5/6 过，P1 未过**。F2（§6 别名路径，1.39×）仍是唯一
P1–P6 全过解；两套口径各自成立、不互相冲抵。

**P5 的如实注记**：v2 是 K=实际最大槽深 轮 `(B,S)` 张量递推，
消除了 over-L 的逐步循环与 `step` 内 `for p in range(P)` 的 4× 全表 clone，
但**仍不是 README §6 意义的完全全并行**（`scatter_+cummin+gather` 一次成型）。
这正是 3.83× 残差的来源；把它压到 ≤1.5× 需要把 K 轮递推改成
倍增跳跃/associative scan（`O(log K)` 轮 gather），属下一步工程方向，本轮不做。

**核验脚本口径缺陷（已修并登记）**：`cloud_flat_guard.py` 初版用
「源码字符串含 softmax / rotary」判纯度，把 `sgc_h_long.py` 注释里
「无 softmax」「无 RoPE」的**声明文字**误判为算子 ⇒ P3 报 False。
改为只查实际算子调用（`F.softmax` / `nn.Softmax` / `rotary_emb` 等）后 PASS。
这是核验脚本问题，不是实现问题。

## 4. 勘误：撤回上轮一条「口径不一致」

`CLOUD_FAST_REPORT.md` §3③ 曾写：

> README §1.1 第一项「严格逐槽校验门」写明 `sigmoid(gain·(dot/√t − 0.5/√t))`；
> `LongContextHashSGC.__init__` 构造 `LongContextHashMemory` 时**未传
> `check_bias`** ⇒ 实际 `bias=0`（gain=12 生效）。

**这条是错的。** `sgc_h_long.py:73` 在 `LongContextHashMemory.__init__` 内
硬编码 `self.check_bias = 0.5 / math.sqrt(self.td)`，无需外部传入；
README §1.1 第一项描述**正确**，该条「README 与实现口径不一致」**撤回**。

另一条（`sgc-h` / `sgc-h-long` 别名分别指向 `HashAddressedSGC` 与
`LongContextHashSGC`，参数 514,506 vs 510,406）**仍成立**。

## 5. 不变边界

`CLOUD_TRAIN_REPORT.md` 主干两臂 3-seed 读数、
`CLOUD_DIAG_REPORT.md` 的增益幅度失配主因（+0.5114，占 94%）、
D4/D5 等算力对照、`CLOUD_FAST_REPORT.md` 的 F1/F2 与 P1–P6 全过、
V7 十四档与继续·8 统计强度复核、README 云端两条实证线、两台旋钮表、
「新主架构端到端梯度真训尚未执行」、350m/1b/3b 与 FLORES/XTREME/MMLU 空白、
O(d) 饱和与 1M token SNR<1、B1/B1.1/B4/TC^0、us/token 120.9 vs 25.4
—— **全部不变、不冲抵、不删除**。本轮 wall 是训练侧（含反向），
不是 us/token 推理口径；tiny 夹具（README §4）任何质量数字都不能用来
声称质量、追平、超越或可用 LM。

## 6. 复现

```bash
export PYTHONPATH=/var/lib/yb-home/.local/lib/python3.12/site-packages
cd /data/workspace/push_repo
python /data/workspace/flat_check_v2.py          # 逐位等价核验
python /data/workspace/cloud_flat_guard.py       # P3-P6 核验
C="--config configs/ci/tiny.yaml --data-dir data/processed/demo --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20"
for S in 1337 1234 1235; do
  python /data/workspace/cloud_flat_train.py $C --seed $S \
    --out-dir runs/cloud_G1_s$S \
    --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0
done
```

**交付物**：`flat_check_v2.py` / `flat_check_v2.json`、
`fast_long_hash_v2.py`、`cloud_flat_train.py`、`cloud_flat_guard.py` / `.json`、
`cloud_G1_s*.log`、`cloud_G1_validate.log` / `cloud_G1_verify.log` /
`cloud_G1_base_recheck.log`、`cloud_G1_results.json`、本报告。
`runs/` 在 `.gitignore`，不入库。
