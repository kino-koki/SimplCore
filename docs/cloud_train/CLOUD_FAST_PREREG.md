# 云端真训「让便宜也变正、副作用全消除」预注册（2026-12-26）

## 0. 目标与边界

承接 `CLOUD_DIAG_REPORT.md`：D1（谱态满幅、常数增益全关）已让质量回到
基础档统计持平（Δ −0.0041，CI 含 0），但**训练侧仍慢 11.3×**。
本轮目标：把训练侧便宜也变正，且不引入任何新的质量/纯度/对偶副作用。

**判据（跑前写死）**：
```
P1 训练侧 wall ≤ 基础档同契约 wall 的 1.5×（便宜变正）
P2 质量 3-seed 配对 CI 与基础档不可分（无质量副作用）
P3 纯度守卫（validate_imports 8 项 / verify_pipeline --quick）全 PASS
P4 三形式对偶：整段 / 分块 / 流式逐位一致（fp32 < 6e-7 或更严）
P5 状态与 L 无关（O(1) 流式）、无 Python 逐步循环
P6 缺省行为逐位不变：不改变 sgc_h_long_enabled=false 路径的任一读数
```
全过才算「便宜变正且副作用全部消除」。tiny 夹具口径，禁止质量宣称。

## 1. 已核到的源码事实

- `LongContextHashMemory.forward`（`sgc_h_long.py:237-247`）是
  `for t in range(L): step()`，`step` 内 `for p in range(P)` 每轮 4 次全表
  `clone()` ⇒ 11.3× 训练侧常数。
- README §6 的历史 sgc-h 协议 `HashAddressedMemory.forward`（`hsgc.py:239`）
  是 `_events → _marks → _guard → _read_last → cummin/gather` 的**事件展平全并行**，
  「长序列训练无 Python 逐步循环」，且 `verify_pipeline.py --quick` 已实测
  chunk/stream parity < 1e-6、ckpt 往返 0.0。
- `registry._build_sgc_h`（`mixer=sgc-h` 兼容别名）硬编码
  `init_mode=linear` + `kernel_norm=analytic_l2`，与 `_build_sgc_h_long` 一致
  ⇒ 与 D4/D1 初始化口径对齐，归因干净。
- `HashAddressedSGC.base_scale` 硬编码初值 0.1、`content_scale` 1.0；
  `sgc_base_scale_init` 配置字段在 hsgc 路径**未被消费**（只定义在 config.py）
  ⇒ CLI 不能把它改成 1.0，需运行时参数设定或明确登记该残留代价。

## 2. 两条线（跑前写死，不按结果加档）

### 线 A：README §6 原生便宜路径实跑
`--override mixer=sgc-h`，3 seeds，其余契约与 D1 逐项一致。
报 wall、val_loss、3-seed 配对 CI；核验纯度/对偶/状态（P3–P5）。
预期：训练侧无逐步循环 ⇒ P1 达标；`base_scale=0.1` 的残留代价单独量化。

### 线 B：转正主干写规则的严格等价展平
在 `/data/workspace` 写独立模块（**不改仓库源码**），对
`LongContextHashMemory` 的默认配置（write_gate=false / 常数增益=0）
做 (B,S) 槽前缀扫描的事件展平 `forward`，验证：
- 与逐步 `forward` 的输出/末状态逐位差 < 1e-5
- 反向梯度逐位差 < 1e-5
- 分块/流式对偶、状态与 L 无关
- monkeypatch 注入后 3-seed 训练的 wall 与质量

若逐位等价不过 ⇒ **如实登记失败、不硬凑**，线 A 作为可行解，
并写清「回写主干需按 NAMING_POLICY 重跑全门禁」。

## 3. 明确不做

- 不改 configs / 主干源码 / README / CLAIM_STATUS / NAMING_POLICY
- 不改判据、不调 lr / seq / 语料 / seed 来做「变正」
- 不用 tiny 夹具数字声称质量、追平、超越、可用 LM
- 不冲抵 README 云端两条实证线、两台旋钮表、冻结+ridge 口径与定理级边界
- 不用「另一条实现路径」冒充「§1.1 转正主干已修好」；两者口径不同，各自成立
