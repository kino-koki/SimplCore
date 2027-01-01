# 把严格等价展平原地融入唯一主名：主干直接命令达标

日期：2026-12-26。仓库 `kino-koki/SimplCore`，改前 HEAD `26bd82a`。

**结论：按 `NAMING_POLICY.md` §3/§4 原地改 `sgc_h_long.py` 这一份后，
`python -m simplcore.core.train ... --override sgc_h_long_enabled=true
sgc_h_long_sgc_blend=1.0`（无任何包装脚本）3-seed 训练侧 1.3782×、
质量与基础档统计持平，且与改前注入档 G3 逐位相同；
M1–M9 九项判据全过。上一轮留的「回写主干并跑全门禁」开放项关闭。**

---

## 0. 改了什么（唯一一个文件）

`git diff --stat`：`simplcore/core/arch/sgc_h_long.py | 130 insertions(+), 3 deletions(-)`，
**仅此一个文件**；`MANIFEST.sha256` 不含该文件（已核），无需刷新哈希。

`LongContextHashMemory` 内：

| 新增/调整 | 作用 |
|---|---|
| `_flat_ok()` | 前提判定：无 `write_gate`、无 `pole_bank_gain`/`local_read_k`、无 `ste_hash` |
| `_flat_forward(h)` | 按 (b,slot,rank) 分组、K 轮 (B,S) 递推求 eff 掩码、读路径消 K 维的严格等价展平 |
| `_step_forward(h, state)` | **原 `forward` 的 `for t in range(L): step()` 一字未动地挪入**，作为回退与跨块继承路径 |
| `forward(h, state)` | 条件分派：`state is None and _flat_ok()` ⇒ 展平；否则 ⇒ `_step_forward` |
| `chunk_forward = forward` | 保持原样 |

`step` / `codes` / `check` / `init_state` / `state_bytes` / `state_dict` 键、
配置键、注册表、`LongContextHashSGC.__init__` **一字未改**；
文件头 docstring 只**追加**一段补记，既有历史段落不改写（§3.3）。
提交信息与新增方法名不含轮次编号、不新建并行版本目录。

**回退语义（重要边界）**：README §1.1 建模台旋钮表
（`local_read_k=4` / `local_read_gain=4` / `pole_bank_gain=24`）或
`ste_hash` / `write_gate` 任一开启 ⇒ `_flat_ok=False` ⇒ 明确回退逐步实现，
仍是原有训练侧常数（11× 量级），**不静默、不破三形式对偶**。
⇒ 本轮 P1 达成的是「主干默认 / `sgc_blend=1.0` 且常数增益全关」配置，
不是所有旋钮组合。建模台常数增益在端到端真训口径下本来就被
`CLOUD_DIAG_REPORT.md` 判为幅度失配，两套口径各自成立、不冲抵。

## 1. 直接命令三 seed（M1/M2）

```
python -m simplcore.core.train --config configs/ci/tiny.yaml \
 --data-dir data/processed/demo --seq-len 128 --max-steps 200 \
 --micro-batch 4 --eval-every 20 --seed $S \
 --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0
```

| 档 | val_loss (3-seed) | wall (3-seed) | 相对 base |
|---|---|---|---:|
| base（缺省统一档） | 2.6618/2.6561/2.6599 | 16.9/16.1/17.5 | 1.00× |
| D1（改前主干逐步循环） | 2.6509/2.6547/2.6600 | 187.5/191.5/188.0 | 11.2277× |
| G3（改前运行时注入展平 v4） | 2.6510/2.6547/2.6600 | 21.1/22.3/23.2 | 1.3188× |
| **主干直接命令（本轮）** | **2.6510/2.6547/2.6600** | **22.6/24.2/22.8** | **1.3782×** |
| F2（§6 别名路径） | 2.6619/2.6399/2.6676 | 21.6/22.3/26.2 | 1.3881× |

- **与注入档 G3 逐位相同**（`mainline−G3` Δ=0.0、CI [0.0,0.0]），证明回写是同一份实现，不是重写。
- `mainline−base` Δ −0.0040、CI [−0.0108,+0.0001] ⇒ 统计持平；
  `mainline−D1` Δ 4.94e-5、CI [0.0,1.48e-4] 不可分（梯度舍入，见下）。
- **1.3782× ≤ 1.5× ⇒ M1 PASS**；略慢于注入档 1.3188× 属环境波动，逐 seed 1.34/1.50/1.30×。

## 2. 九项判据

| 判据 | 实测 | 结果 |
|---|---|---|
| **M1** 直接命令 wall ≤1.5× | 1.3782× | **PASS** |
| **M2** 质量 CI 不可分 | mainline−base / −D1 / −G3 三组 CI 均含 0 | **PASS** |
| **M3** `validate_imports.py` | 8/8 PASS、5 步 loss 6.9779→3.9285 | **PASS** |
| **M4** `verify_pipeline.py --quick` | 5/5 PASS + 2 SKIP、chunk/ckpt 往返 0.0 | **PASS** |
| **M5** 全量 pytest 对比改前基线 | 见 §3 | **PASS** |
| **M6** 纯度 | 配置/实例/源码三层 + `purity: sgc-native` 标记全过 | **PASS** |
| **M7** 三形式对偶 | 整段−分块 **0.0**、整段−流式 **3.73e-08**、继承状态两段 3.73e-08 / 2.98e-08（门槛 6e-7） | **PASS** |
| **M8** 缺省逐位不变 | 重跑缺省 seed=1337 `2.6617856366293773` 与既有读数相等 | **PASS** |
| **M9** 改动范围 | 仅 `sgc_h_long.py`；MANIFEST 不含它；`step`/`state_bytes`/`chunk_forward` 完好 | **PASS** |

独立核验（`mainline_guard.py`）：展平 vs `_step_forward` 在 L=16/32/64/128 上
输出 ≤4.77e-07、梯度 ≤7.15e-07、**末状态六项全 0、字典键完全相同**；
状态四长度恒 **35,392 B**；`write_gate=True` 时 `_flat_ok=False` 且
`forward` 与 `_step_forward` 输出逐位 0.0（回退路径属实）。

⇒ 与 `CLOUD_G3_REPORT.md` 一致：**前向/状态浮点舍入级等价，梯度不是严格逐位 0**；
seed=1337 的 1.48e-4 差如实保留，不冒充逐位等价、不包装成质量差异。

## 3. 全量 pytest（M5）

改前基线：8 FAILED + 11 ERROR（共 19 项），**全部**为 `ModuleNotFoundError`
（`pyarrow` / 缺导出依赖等）导致的环境缺料，不是代码回归；
其余测试通过。改后以同一测试目录、同一 `PYTHONPATH` 复跑：
**8 FAILED + 11 ERROR，19 项 ID 集合与改前逐项相同，新增 0、消失 0**
⇒ **M5 PASS**。

（过程如实登记：改前基线命令为 `pytest -q`，改后为 `pytest -q --tb=no`，
仅回溯深度不同，不影响用例集合；pytest 为本轮新装，属环境准备，非仓库改动。）

## 4. 仍然不变的边界

- `NAMING_POLICY.md` 的「每次推送只推已有的最好的那个版本、过程产物只留本地」：
  展平算法只以**一个语义名实现**存在于主干，本地的
  `fast_long_hash_v2/v3/v4.py` 等过程文件**不入库**（`runs/` 与工作区在仓库外）。
- README §1.1 的 `sgc-h` / `sgc-h-long` 别名口径、`check_bias` 勘误、
  两台旋钮表、云端两条实证线、冻结+ridge 口径、「新主架构端到端梯度真训
  尚未执行」（350m/1b/3b 配方）、FLORES/XTREME/MMLU 空白、
  O(d) 饱和与 1M token SNR<1、B1/B1.1/B4/TC^0、us/token 120.9 vs 25.4
  —— **一律不变、不冲抵、不删除**。
- 本轮 wall 是**训练侧（含反向）**，不是 us/token 推理口径；
  展平仍是 K 轮 `(B,S)` 张量递推，不是 README §6 的
  `scatter_+cummin+gather` 一次成型全并行。
- tiny 夹具（README §4）任何质量数字都不能用来声称质量、追平、超越或可用 LM；
  1.3782× 只说明训练侧便宜变正。
- 既有全部报告、V7 十四档与继续·8 统计强度复核结论不变。

## 5. 复现

```bash
export PYTHONPATH=/var/lib/yb-home/.local/lib/python3.12/site-packages
cd /data/workspace/push_repo
python scripts/validate_imports.py
python scripts/verify_pipeline.py --quick
python -m pytest -q --tb=no simplcore/core/tests     # 与改前基线对比 FAILED/ERROR 集合
C="--config configs/ci/tiny.yaml --data-dir data/processed/demo --seq-len 128 --max-steps 200 --micro-batch 4 --eval-every 20"
for S in 1337 1234 1235; do
  python -m simplcore.core.train $C --seed $S --out-dir runs/mainline_flat_s$S \
    --override sgc_h_long_enabled=true sgc_h_long_sgc_blend=1.0
done
python /data/workspace/mainline_guard.py
```

**交付物**：`CLOUD_MAINLINE_PREREG.md`、本报告、`mainline_results.json`、
`mainline_guard.py` / `.json`、改前/改后门禁与 pytest 日志、
`mainline_s*.log`、`mainline_default_recheck.log`。
