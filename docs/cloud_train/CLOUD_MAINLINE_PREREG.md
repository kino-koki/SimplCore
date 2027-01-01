# 把严格等价展平原地融入唯一主名（预注册，2026-12-26）

## 0. 目标与来龙去脉

承接 `CLOUD_G3_REPORT.md`：v3/v4 让 §1.1 主干路径达成 P1–P6 全过
（训练侧 1.3188×、质量统计持平、纯度/对偶/状态/缺省全过），但它是
`/data/workspace` 下的**运行时注入**，报告 §5 明确把「回写主干并跑全门禁」
列为开放项。

本轮按 `NAMING_POLICY.md` §3/§4 执行回写：

- **原地改 `simplcore/core/arch/sgc_h_long.py` 这一份**，不新建文件、
  不建并行版本目录、不新增带编号的名字、提交信息不带轮次；
- 既有公共 API、`state_dict()` 既有键、配置键一律保留；
- 缺省（`sgc_h_long_enabled=false`）逐位不变；
- 主干开启时，默认配置走展平；钩子开启 / 传入 state 时按条件**明确回退**
  现有逐步实现，不静默、不破三形式对偶。

## 1. 跑前写死的判据

```
M1 直接命令（无任何包装脚本）
   python -m simplcore.core.train --override sgc_h_long_enabled=true \
     sgc_h_long_sgc_blend=1.0
   3-seed wall ≤ 基础档 1.5×
M2 3-seed 质量与基础档配对 CI 不可分；与改前逐步档 D1 不可分
M3 validate_imports.py 8/8 全 PASS
M4 verify_pipeline.py --quick 5/5 PASS + 2 SKIP；chunk/stream/ckpt/状态全过
M5 全量 pytest 与改前基线同结果（不新增 FAIL/ERROR）
M6 纯度守卫（配置/实例/源码三层 + AST 标识符）不回归
M7 三形式对偶：整段(展平) / 分块 / 流式 逐位一致（fp32 < 6e-7）
M8 状态与 L 无关、缺省档逐位不变（base seed=1337 与既有读数相等）
M9 主干源码改动仅限 sgc_h_long.py 一个文件；MANIFEST.sha256 不受影响
   （已核：该清单不含 sgc_h_long.py）
```
tiny 夹具（`configs/ci/tiny.yaml`）口径，README §4 明写「任何质量数字都不能
用它声称」⇒ 禁止质量宣称、追平、超越、可用 LM。

## 2. 改动设计（严格对齐 §4「缺省行为逐位不变」）

`LongContextHashMemory` 内：
- 新增私有方法 `_flat_forward(self, h)`：按 (b,slot,rank) 分组、
  K 轮 (B,S) 张量递推求 eff 掩码，读路径消去 K 维后一次成型；
  与 v4 算法逐字同构，但**去掉所有本地编号命名**。
- 现有 `for t in range(L): step()` 挪为 `_step_forward(self, h, state)`，
  代码不变、语义不变，作为回退与跨块继承路径。
- `forward(self, h, state=None)` 条件分派：
  `_flat_ok()`（无 write_gate / 无常数增益 / 无 ste_hash）且 `state is None`
  ⇒ 展平；否则 ⇒ `_step_forward`。
- `chunk_forward = forward` 保持；`step` / `codes` / `check` /
  `init_state` / `state_bytes` 一字不动。

⇒ 不新增参数、不新增状态字典键、不新增配置键、不改注册表、
不改 `NAMING_POLICY.md` / `README.md` / `CLAIM_STATUS.md`。

## 3. 明确不做

- 不改判据、不调 lr / seq / 语料 / seed 来做「变好」
- 不把 tiny 夹具数字升级为质量宣称
- 不冲抵 README 云端两条实证线、两台旋钮表、冻结+ridge 口径、
  规模化空白、定理级边界与既有全部结论
- 不用 force push；提交 author/committer 沿用 `kino-koki`
- 不删改既有历史资产与已推送报告（§3.3「历史资产只读保留」）
