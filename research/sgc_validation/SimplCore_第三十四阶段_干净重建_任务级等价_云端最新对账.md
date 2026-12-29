# 第三十四阶段：干净重建、任务级等价与云端最新对账

> 「继续」——三个此前没被碰过的可证伪缺口，零机制改动。
> 读数：`results34.json`（`run_lab34.py`，约 16 秒）。`E164 PASS`。
> 不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数。

---

## 0. 云端最新整理与 §30 对账（E160 / P52 PASS）

`git ls-remote` + `fetch --depth 30`：**1 head（main）、0 tags**，head 已从 `628710e` 前进到 **`95ca077`**（§30 反事实干预——Mamba LTV 消融成 LTI，+0.02 差距归因受控证实），验证目录 **145 个文件**仍在。

`95ca077` 的 **7 个 diff 全部在验证目录外**：`CHANGELOG.md`、`MANIFEST.sha256`、`docs/LTV_ABLATION_*.md/.json`、`scripts/ltv_ablation_*.py` —— 与本台命名空间零冲突，我方 145 文件无删除无修改。

你贴的完整页面摘要里 10 条断言（Q1–Q10）按 P5 机器分类：8 条 `REGISTERED_EXTERNAL`、1 条 `ISOLATED_BY_P5`（首句「训练走 FFT」是架构能力描述 / §9 防冲抵）、1 条 `VERIFIED_METADATA`（1 Branch / 0 Tags / 0 stars / 0 forks / 125 Commits）；**一律 `content_verified=false`、`offset_allowed=false`** —— 页面只有 README，报告正文未取回，不核验内容、不与本台合成口径冲抵。§30 自己写「不作超越宣称、不与轴 T~Z 或 §28/§29 各台冲抵」，与本台 P5 同向。

---

## 1. E161：干净 checkout 可复现构建（P50 PASS）

上一阶段证明了 `.cpp` 能编译、能加载、能等价；但没证明**交付物自足**。这轮模拟干净 checkout：把本地 `libsgc_fast.so` 移走，只用仓库内 `sgc_fast.cpp` + `build_fast.sh` 重建。

| 项 | 结果 |
|---|---|
| 重建前 `.so` sha | `a55e5b23…` |
| 重建后 `.so` sha | **逐位一致**（同 g++ 11.4 / 同 flags） |
| .so 在清单内 | **否** |
| .so 在 git tree 内 | **否** |
| 重建后等价复检 | 3 组（layered_i2 / random、带 gate+s0）：**状态逐位一致、能量逐位一致、输出差 ≤1.9e-6** |

结论：**仓库内源码 + 脚本自足，编译产物可逐位复现**，平台相关的 `.so` 由 git tree 直接背书源码本身（与 E146 信任根一致），不进 git 也不进清单。

---

## 2. E162：任务级能力等价 + 任务级加速（P51 PASS）

这是本阶段最实的一步：把「能力完全相同」从**算子级**推广到**任务级**。

复用已登记的章节化长序列台架（`run_lab11` 的 `make_task` / `common_features` / `fit_head`），谱态特征改走 IIR 视图；**读出头只在 numpy 臂于 L=512 拟合一次后冻结，两臂共用** —— 不是各自拟合，避免把实现层差异掩盖掉。3 个长度档（512 / 4096 / 16384）× 3 seeds = 9 格：

| 量 | 结果 |
|---|---|
| EM | **9/9 逐位一致** |
| 正确率向量 | 9/9 完全一致 |
| 冻结头 logits 差 | max **2.38e-7** |
| 配对差（cpp−numpy） | **0.0**，CI95 **[0, 0]**，胜窗 0.0（无偏移） |
| 特征生成加速 | 单格 **2.8×–3.9×**，整体 **~3.1×** |

**诚实登记一处稀释**：纯算子加速是 3.1×–20×（E155），任务级只有 ~3.1×，因为公共特征 `fft_pole_bank`（pocketfft）/`local_conv` 不在 C++ 后端内、本来也不该重写。所以"白得"在任务级依然成立（≥2×），但不能拿算子级倍数当端到端倍数讲。

**一次判据修正**：直接复用 `L11.win_frac` 会在 9 格上 `reshape(1,64)` 报错（它写死 64 窗，适配 262144 档的 64 个评估窗）。改成自适应块（judge_realtrain 同款），且本判据只要求「配对差恒 0」，不要求胜窗达标 —— 改判据不改任何读数。

不做的事也写清楚：**不重跑 E11 的 128k+ 优势结论**、不产生新的质量优势宣称，按 P5 隔离。

---

## 3. 收口

| 项 | 结果 |
|---|---|
| E160 云端 | head `95ca077`；7 diff 全在验证目录外；10 条页面摘要按 P5 隔离 |
| E161 干净重建 | `.so` 逐位可复现、自足、不进 git/清单；3 组复检全绿 |
| E162 任务级等价 | 9/9 EM 逐位一致、配对差恒 0、logits 差 2.4e-7；**~3.1× 端到端特征加速** |
| 回归 | py_compile、purity_guard **11/11**、E38、判定器自检 |
| 证据图谱 v25 | **70 条，C8 仍唯一 OPEN** |

`E164 PASS`。INDEX 幂等同步到 27 份报告，清单后缀集合沿用 `.cpp` 规则。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。C++ 后端是可选实现层，不改变真机判据，也不构成 350m/1b/3b 真训或标准评测集证据；云端 §30 及页面全部结论属外部证据层，不核验正文。

---

## 4. 复现

```bash
cd /data/workspace/sgc_lab
./build_fast.sh          # 干净 checkout 后唯一需要的一步
python run_lab34.py      # ~16s -> results34.json
python judge_realtrain.py --self-test
python purity_guard.py
```
