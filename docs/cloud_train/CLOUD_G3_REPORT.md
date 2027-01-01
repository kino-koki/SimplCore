# 继续：主干展平 v3/v4 压薄，P1–P6 全部通过

日期：2026-12-26。仓库 `kino-koki/SimplCore` HEAD `b043594`，
**仓库源码一字未改**。承接 `CLOUD_G1_REPORT.md` 的开放项：
v2 让 §1.1 主干训练侧从 11.23× 降到 3.83×，但 P1（≤1.5×）未过。

**结论：v3/v4 是纯实现级压薄（算法与语义不变），主干 G3 档训练侧
1.3188×、质量 3-seed 与基础档统计持平、纯度/对偶/状态/缺省全过 ⇒
P1–P6 六项判据全过。主干路径第一次同时做到「便宜变正」与「无副作用」，
且 1.3188× 优于 §6 别名路径 F2 的 1.3881×。**

---

## 0. 跑前定位的开销大头

单层 `L=128, B=4, S=128, P=4, cd=16` 计时（v2）：

```
fwd step 0.1853s  fwd flat 0.0233s
bwd step 0.0933s  bwd flat 0.0585s   ← 反传占 v2 的 71%
```

⇒ 瓶颈不是前向计算量，是 **autograd 图节点与中间张量**。K=实际最大槽深≈20。

## 1. 三档递进（同契约，3 seeds）

| 档 | 做法 | wall 平均 | 相对 base | P1 |
|---|---|---:|---:|---|
| D1 | 主干逐步循环 | 189.0s | 11.2277× | FAIL |
| G1 | v2 展平（按槽递推） | 64.4s | 3.8257× | FAIL |
| **G2** | **v3**：删 K 副本 + 读路径 (B,L,S,K)→(B,L·P,K) | 25.43s | **1.5109×** | **FAIL（差 0.011）** |
| **G3** | **v4**：读路径消去 K 维 | **22.20s** | **1.3188×** | **PASS** |
| F2 | §6 别名路径（上轮全过解） | 23.37s | 1.3881× | PASS |

v3 两处改动：
1. 删掉第 4 步每轮写的 `v_after`/`t_after`/`occ_after`/`f_after` 四个
   `(B,S,K,*)` 副本；读前缀状态改由 `eff_all` + `g_val`/`g_tag` 一次
   cummax-gather 得到（数学等价：处理后状态 = 最近 eff 事件的值）。
2. 读路径不再展开 `(B,L,S,K)`，只读 P 个探针命中的槽 ⇒
   `(B,L·P,K)`，**S=128 → P=4，32× 降维**。

v4 再进一步：由 `(B,S,K)` 的 `g_idx` 取回「最近 eff 事件的**全局编号 e**」，
再对 `(B,N,*)` 的 `ev_val`/`ev_tag` 直接 gather ⇒ **消去 K 维**（K≈20 倍降维），
并去掉冗余的 `valid_sel`（`eff` 只在 valid 位置可能为真）。

## 2. 逐位等价核验（`flat_check_v3/v4.py`，L=16/32/64/128）

| 项 | 最大差 |
|---|---:|
| v3 输出 vs v2 | **0.0** |
| v4 输出 vs v3 | **0.0** |
| v4 输出 vs 逐步 forward | 4.77e-07 |
| v4 梯度 vs 逐步 forward | 9.54e-07 |
| v4 末状态 v / t / freq / occ / pj / pt | **全 0** |

⇒ 前向与状态是浮点舍入级等价，**反向梯度不是严格逐位 0**。
L=128 单层 fwd+bwd：逐步 0.3176s、v4 0.0075s（**42.47×**）。

**这一差异在训练里如实可见**：G2/G3 的 seed=1337 `val_loss=2.651034014565604`
与 D1/G1 的 `2.650885922568185` 差 **1.48e-4**（另两 seed 逐位相同）。
`G3−D1` 配对 Δ 4.94e-5、CI [0.0, 1.48e-4] **不可分**；
`G3−base` Δ −0.0040、CI [−0.0108, +0.0001] 统计持平。
不把「近似等价」说成「逐位等价」，也不把舍入差包装成质量差异。

## 3. P1–P6 判据（G3，全过）

| 判据 | 实测 | 结果 |
|---|---|---|
| **P1** 便宜 ≤1.5× | **1.3188×**（逐 seed 1.25/1.39/1.33×） | **PASS** |
| **P2** 质量无副作用 | G3−base CI 含 0、G3−D1 CI 含 0 | **PASS** |
| **P3** 纯度 | 无 QKV / softmax 成对打分算子 / 跨槽归一 / RoPE 算子 / 增长 KV；核时不变、哈希读固定维向量 | **PASS** |
| **P4** 三形式对偶 | 展平 forward vs chunk / stream 均 3.73e-08（门槛 6e-7） | **PASS** |
| **P5** 状态 | 四长度恒 35,392 B；K 轮 (B,S) 递推，非 L 逐步循环 | **PASS**（含注记） |
| **P6** 缺省逐位不变 | 7 个源码/配置 sha 未改；重跑 base seed=1337 `2.6617856366293773` 逐位相等 | **PASS** |
| 门禁 | `validate_imports.py` 8/8；`verify_pipeline.py --quick` 5/5 + 2 SKIP | **PASS** |

⇒ **`all_six = True`，且这次是 §1.1 转正主干路径本身**，不是换到 §6 别名。

**P5 如实注记**：v4 仍是 K 轮 `(B,S)` 张量递推，不是 README §6 意义的
`scatter_+cummin+gather` 一次成型全并行；K 由实际最大槽深决定，
不含 over-L 逐步循环。1.3188× 的残差来自这里与主干其余固有开销。

## 4. 实现过程中的两处 bug（已修并登记）

- **v4 变量名遮蔽**：第 5 步的 `last_e` 覆盖了第 4 步同名的 `(B,S)` 状态，
  会让第 6 步末状态 `occ` 用错张量。改名 `sel_e` 后核验全 0。
- **核验脚本由 sed 派生失败**：`flat_check_v4.py` 初版 import 被替换串污染
  （`v4prev` 未用、`v2` 未定义），重写后正常。
- G2 的 1.5109× 按跑前写死的 P1 判 FAIL，**没有放宽 1.5× 门槛**，
  而是继续做 v4 才达标。

## 5. 仍然成立的开放项

**v2/v3/v4 都是 `/data/workspace` 下的运行时注入**（`cloud_flat_train_v4.py`
在模型构建后调用 `install`，日志打印 `[flat] installed v4 on 2 ...`）。
⇒ 达成的是「**主干架构的这份算法存在严格等价的便宜实现**」，
**不是「仓库主干源码已经变快」**。要让 `python -m simplcore.core.train ...
--override sgc_h_long_enabled=true` 直接享受 1.32×，需按
`NAMING_POLICY.md` 原地改 `sgc_h_long.py` 并跑全量 pytest / 14 项门禁 —
属回写主干的工程动作，本轮明确不做。

其余全部边界不变：`CLOUD_TRAIN_REPORT.md` 主干两臂 3-seed 读数、
`CLOUD_DIAG_REPORT.md` 的增益幅度失配主因（+0.5114，占 94%）、
D4/D5 等算力对照、`CLOUD_FAST_REPORT.md` 的 F1/F2、`CLOUD_G1_REPORT.md`
的 v2 与 `check_bias` 勘误、V7 十四档与继续·8 统计强度复核、
README 云端两条实证线、两台旋钮表、「新主架构端到端梯度真训尚未执行」、
350m/1b/3b 与 FLORES/XTREME/MMLU 空白、O(d) 饱和与 1M token SNR<1、
B1/B1.1/B4/TC^0、us/token 120.9 vs 25.4 —— **一律不冲抵、不删除**。
本轮 wall 是训练侧（含反向），不是 us/token 推理口径；
tiny 夹具（README §4）任何质量数字都不能用来声称质量、追平、超越或可用 LM。

## 6. 复现

```bash
export PYTHONPATH=/var/lib/yb-home/.local/lib/python3.12/site-packages
cd /data/workspace/push_repo
python /data/workspace/flat_check_v4.py
python /data/workspace/cloud_flat_guard_v4.py
C="--config configs/ci/tiny.yaml --data-dir data/processed/demo --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20"
for S in 1337 1234 1235; do
  python /data/workspace/cloud_flat_train_v4.py $C --seed $S \
    --out-dir runs/cloud_G3_s$S \
    --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0
done
```

**交付物**：`fast_long_hash_v3.py` / `fast_long_hash_v4.py`、
`flat_check_v3.py` / `_v4.py` 与 `.json`、`cloud_flat_train_v3.py` / `_v4.py`、
`cloud_flat_guard_v4.py` / `.json`、`cloud_G{2,3}_s*.log`、
`cloud_G3_validate.log` / `cloud_G3_verify.log` / `cloud_G3_base_recheck.log`、
`cloud_G3_results.json`、本报告。`runs/` 在 `.gitignore`，不入库。
