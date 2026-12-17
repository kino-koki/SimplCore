# 全模块命名台账（SGC 族 + simplcore 产品线）

> **【主干收敛注记 · 2026-12-15】本文是历史设计 / 证伪 / 审计台账，数值与结论逐字保留，
> 但文中所述 mixer 名、opt-in 旋钮与源码路径**均已从当前主干移除或退役**：
> 注册表只剩 `sgc` / `sgc-h`（另含 `sgc-nogate` / `sgc-nolocal` 两个消融变体）；
> `sgc-d` / `sgc-bind` / `sgc-r` / `snn-sgc` / `srf`、`sgc_multi_scale` / MoK /
> `path_gate` 与 Qwen3 形状兼容层见 `atlas/legacy_mixers/`（兼容层按要求直接删除）。
> 当前主干口径以 `README.md` 与 `CLAIM_STATUS.md` 为唯一权威；开启退役旋钮会明确报错。
> 本文所有"已落地 / 可用 / 建议开启"等表述一律按**当时状态**读，不代表当前实现。
> **【名字收口更新 · 2026-12-16】**：当前唯一主名是 `sgc`；长上下文哈希定容表已作为
> `sgc_h_long_enabled` 开关融入 `_build_sgc` 同一份实现，`sgc-h` / `sgc-h-long`
> 降为兼容别名（`SGC_FAMILY` status=`alias`），`sgc-nogate` / `sgc-nolocal` 仍为消融变体。
> 上方"注册表只剩"按当时状态读；当前口径以 `README.md` §1.1 与 `CHANGELOG.md` 顶部条目为准。


> 分支 `exp/naming-cleanup`，基于 `exp/sgc-unified`（`dac4b46`）。
> 本轮做三件事：① 统一 SGC 族模块命名口径；② 找全 X+数字迭代脚步并
> 实测裁决；③ 删掉未选中版本（留在 git 历史）。

## 1. 命名规范（单一口径）

1. **禁用 X+数字迭代脚步**：文件名/目录名不得出现 `vNN_*`、`core_vNN.py`、
   `rNN_*`、`validate_rNN.py`、`stepN`、`phaseN` 这类迭代编号。
2. **禁用实验性后缀作为正式模块名**：`_probe` / `_spec` / `_backup` /
   `_deprecated` / `wip` / `scratch` 不用于产品模块（历史归档例外见 §4）。
3. **新能力不新增 mixer 名**：统一挂 `mixer="sgc"` + `sgc_u_*` 正交旋钮
   （`config.validate()` 拒绝旋钮挂到别的 mixer）；命名表单一真源是
   `simplcore.core.arch.registry.SGC_FAMILY` / `family_legend()`。
4. **模块名 = 机制语义**：如 `purity.py`（二元防火墙）、`purity_score.py`
   （语义配额评分）、`delta.py`（delta 规则矩阵状态）、`registry.py`（注册表）。

## 2. SGC 族模块命名表（整理后的唯一口径）

| 模块文件 | 主类 | 注册名 | 机制 |
|---|---|---|---|
| `arch/sgc.py` | `SpectralGlobalConv` | `sgc`（主名） | FFT 全局核 / 二阶 IIR 流式三路混合 |
| `arch/sgc.py` | `RoutedSpectralGlobalConv` | `sgc-r` | 读出侧核路由（MoK 另一实现） |
| `arch/sgc_u.py` | `UnifiedSGC` | `mixer="sgc"` + `sgc_u_*` | 三理念原生实现（梯形/相位/rank-R） |
| `arch/content_addressed.py` | `ContentAddressedSGC` | `sgc-d` | delta 规则矩阵状态内容寻址 |
| `arch/delta.py` | `DeltaMemory` | （被 `sgc-d` 复用） | k/q/v/β 投影 + 写入擦除 |
| `arch/bsgc.py` | `BindingSpectralConv` | `sgc-bind` | 定容绑定记忆 |
| `arch/snn_sgc.py` | `SpikingSpectralGlobalConv` | `snn-sgc` | 脉冲读出实验 |
| `arch/srf.py` | `SpectralResonanceFlow` | `srf` | 谱振流（输入相关 Δ） |
| `arch/registry.py` | `SGC_FAMILY` / `MixerSpec` | — | 命名单一真源 + 分派 |
| `arch/purity.py` / `purity_score.py` | — | — | 二元守卫 / 100 分制配额 |

消融名 `sgc-nogate` / `sgc-nolocal` 不是独立模块，是 `content_gate=False`
与 `local_kernel=1` 的配置档，`family_legend()` 已标注等价旋钮；
历史名一律保留（删名会破坏 archive 配置与 checkpoint 兼容），但不再扩散。

## 3. 版本族实测裁决（用户口径：最好 + 最便宜）

### 3.1 `research/axis_sweep/vNN_*` 核心实现族

`experiments/naming_cleanup/version_select.py` 对 **48 个目录 / 34 个
core 实现**逐一实测：动态 import、`init_params` 参数账、状态字节、
可执行性与耗时；并汇总每目录历史 results 的**同 800 步预算**读数
（main_nll / em / wall），按 (质量, 成本) 双轴 Pareto 裁决。

| 项 | 结果 |
|---|---|
| 800 步候选 | 20 |
| Pareto 前沿 | v54_temp / v61_split / v62_dot / v69_known / v48_attn |
| **选中** | **`v54_temp`（`core_v54.py`）**：nll **0.4766**、em **0.9667**、wall **140.1s**、参数 12160、状态 16384 B |
| 裁决口径 | 质量最优组（em≥0.95）内 wall 最小；v66 的 1600 步档（nll 0.5962）不同预算，不参与 |
| 次优点 | v61_split（nll 0.54 / 86.9s）、v62_dot（0.6169 / 81.2s）——便宜 38~42% 但质量差 13~29% |
| 崩盘对照 | v69_known（已知高效架构基线，4.1327）、v48_attn（4.192）、v65_fair（4.1849） |

**选中版本规范名与自包含化**：`research/axis_sweep/selected/`
`core.py`（原 `core_v54.py`）、`primitives.py`（原 v34 辅助函数，逐字未改）、
`gradcheck.py`、`results/*`（22 份历史读数）。动态跨版本加载改为同目录
语义化 import，避免删掉其它版本后跑不起来。
**实测复跑**：gradcheck 4 组全部 PASS（max 误差 5.5e-10 ~ 7.2e-10）。

### 3.2 `scripts/rNN_*` / `validate_rNN.py` 验收脚步族

- 对每个 `rNN_verifier_entry.py` 实测：无参运行 + 喂 `docs/RNN_CHECK.json`、
  记录退出码、耗时、冻结断言条数；对 `validate_rNN.py` 做语法编译
  （**29/29 全部通过编译**）。
- **选中 `r84_verifier_entry.py`**：喂 check 独立跑通（verdict ACCEPT）、
  冻结断言 **68 条**（覆盖最广）、耗时约 1.7s，且不 import torch /
  checker / 任何被验证对象。规范名 → **`scripts/acceptance_verifier.py`**。
- 实测复跑：`python3 scripts/acceptance_verifier.py docs/R84_CHECK.json`
  → `{"verdict": "ACCEPT", ...}`（41 字段独立回读、5 项校准 0 违反）。

### 3.3 删除统计与恢复

| 项 | 数量 |
|---|---|
| 删除 `research/axis_sweep/vNN_*` 文件 | 1300（48 目录） |
| 删除 `scripts/rNN_*` + `validate_rNN.py` | 94 |
| 合计删除 | **1394** |
| 重命名保留 | 23 条（git 显示为 rename） |
| 清理后 X+数字残留（这两族） | **0** |

全部内容仍在 git 历史与 4 个归档 tag 中，恢复例：
`git show dac4b46:research/axis_sweep/v51_win/core_v51.py > core_v51.py`。
`CHANGELOG.md` 里指向旧版本目录的路径属**历史叙述性引用**，按仓库
append-only 证据链原则不改写，语义上即"去 git 里躺着"。

## 4. simplcore 产品线模块审计（命名完善，不盲改）

审计发现带实验性字样的**产品模块**（`*_probe.py` / `*_spec.py` /
`phase1_train.py` / `g8_cpu_ref_probe.py` 等）全部有产品链引用
（例如 `eval/probes.py` 74 处、`memory/endogenous_probe.py` 24 处），
它们是**正式模块**、不是迭代脚步；直接改名会破坏纯度守卫、自检与
后端契约，故本轮不动物理文件，统一登记为"命名语义已备案、文件名兼容保留"。

归档层例外：`atlas/`、`repro/`、`paper/reports/` 是 append-only 历史证据
链（受 `atlas/MANIFEST.sha256` 与恢复清单约束），其中 `vNN` 字样是
**历史快照名**而非活跃模块名，按既有卫生原则保留不动。

无引用、纯实验性的迭代文件（§3 两族）已按用户口径删除。

## 5. 回归验证（清理后干净导出树）

```
python scripts/validate_imports.py --quick    # 8/8
python scripts/verify_pipeline.py --quick     # 5/5 + 2 SKIP
python research/axis_sweep/selected/gradcheck.py   # 4/4 PASS
python scripts/acceptance_verifier.py docs/R84_CHECK.json  # ACCEPT
```

O(1)、纯度 100/100、二元三层守卫、三形式对偶、严格因果均未改动；
`validate_imports` / `verify_pipeline` / `pytest.ini` / `pyproject.toml`
对删除的两族脚本零引用。

## 6. 第 2 轮：名实脱离审计与语义改名

见 `docs/NAMING_SEMANTIC_AUDIT.md`：修复 `core/theory` 被兼容别名静默抢占、
theory 层 5 个数字编号过时名、`phase1_train` 阶段编号、`cad` 缩写误导与
`self_rewrite_registry_spec` 的 registry 误导，共 9 个文件整个改名 +
1 处别名机制修复。含 `sgc` 简写的文件名与注册名一律未动。

## 6. 入口

- 裁决脚本：`experiments/naming_cleanup/version_select.py`
- 裁决读数：`experiments/naming_cleanup/version_select.json`
- 删除清单：`experiments/naming_cleanup/cleanup_manifest.json`
- 选中核心说明：`research/axis_sweep/selected/README.md`

## 7. 第 3 轮：包内冗余后缀简化

见 `docs/NAMING_SIMPLIFIED.md`：13 个模块与对应守护测试去掉包内冗余后缀、
统一内部产物/协议串、`theory/__init__.py` 文档更新为 46/65 当前状态。
含 `sgc` 简写的文件名与注册名仍未改动。
