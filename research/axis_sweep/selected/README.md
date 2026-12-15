# 选中的核心实现（命名清理后）

来源：`research/axis_sweep/v54_temp/`（原 `core_v54.py`）。
裁决：48 个 `vNN_*` 版本目录逐一实测 + 同 800 步预算双轴 Pareto，
本版质量最优（main_nll 0.4766 / em 0.9667）且在 em≥0.95 组内最便宜
（wall 140.1s；参数 12160、状态 16384 B）。
详见 `docs/MODULE_NAMING.md` 与 `experiments/naming_cleanup/version_select.json`。

## 文件（均为无编号语义名）

- `core.py`：`TempBlock`（A/B 双通道温度解耦；γA 软 LM、γB 锐检索；
  零参数/零状态/零 FLOPs 改动），`init_params` / `proj` / `gradfix`
- `primitives.py`：原 `v34_dual/core.py` 的辅助函数，逐字未改；
  `core.py` 改为同目录语义化 import，使选中版本自包含
- `gradcheck.py`：4 组数值梯度检查
- `results/`：22 份该版本的历史读数（保留为可核验证据）

## 复跑

```
SIMPLCORE_AXIS_ROOT=<repo>/research/axis_sweep python3 gradcheck.py
```

实测 4/4 PASS（max 误差 5.5e-10 ~ 7.2e-10）。

## 说明

原 `train.py` 依赖 `v23_free/run.py`（当前树已不存在）与
`v44_final/screen.py`，本就不可独立运行，故随其它版本一起留在 git 历史：
`git show dac4b46:research/axis_sweep/v54_temp/train.py`。
