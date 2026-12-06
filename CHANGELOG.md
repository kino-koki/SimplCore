## 2026-12-06 — 两版合并：云端多尺度 + 本地公平性审计/理论收敛

**合并方式**：先 `ff-only` 到云端 `5cb6cfd`（12 个新文件零改动），
本地内容全部为新增文件；唯一共享文件本 CHANGELOG 采用顶部追加，
云端 21 行原文完整保留。详见 `docs/retrieval/MERGE_NOTE.md`。

**新增（本地补充版 v5→v8）**
* `docs/theory/THEORY_CONSOLIDATED.md`：训练成本理论单一权威入口
  （T1–T9 + Ω + Ω′，含 §6 作废口径表）；v1–v4 移入 `docs/theory/legacy/` 仅溯源。
* `APPLICATION.md` + `docs/retrieval/APPLICATION.patch.md`：申请骨架与口径补丁。
* `docs/retrieval/`：公平性审计（旧「0.398 vs 1.000」确认为任务定义不同 /
  单 seed / 预算不对称）、定容绑定旁路方案、训练式 8-seed 复现、
  Qwen3 兼容层说明、v2–v8 材料总索引、README 口径补丁（**未自动套用**）。
* `scripts/analysis/`：11 个纯标准库复算脚本 + 10 份结果 JSON +
  `verify_all.py` 一键自检（语法 / JSON / 全链数值 / 作废口径 / 凭证泄漏 /
  云端文件完整性）。
* `compat/attention_compatible_mixer_v2.py`：对齐仓库真实
  `BindingSpectralConv.forward(x)` 签名与 `Hq·D→hidden_size` 形状桥；
  v7 初版作废并移入 `compat/legacy/`（附 README 说明）。

**核心结论**：云端多尺度修「尺度选择 / 字典塌缩 / 读写耦合」，
本地定容绑定旁路修「key→value 精确检索」——两者在主干内外互补、不冲突。
仓库 `mixer="sgc-bind"` 3 seeds 0.785 vs TS 0.325
（Δ=+0.460 CI95 [+0.390,+0.505]）；训练式 8 seeds 从 L=64 外推到 L=4096
不掉点（+0.007），同预算 attention 衰减 −0.087，配对
Δ=+0.333 CI95 [+0.314,+0.350]。

**边界**：云端多尺度 0.5M/4M token 等预算持平、不宣称质量提升；
本地训练式为 toy 规模，attention 臂 0.210 是同配置未训好，
不得解读为「attention 弱」；下一关仍是 340M from-scratch 多 seed A/B。
引理 A / 定理 Ω / Ω′ 不变，被推翻的是「把 Ω(L) 误用到任务条件化检索」。

## 2026-12-06 — 多尺度分层记忆（纯 SGC）

**新增（全部 opt-in，默认关 ⇒ 与历史路径逐位等价）**

* `SpectralGlobalConv(multi_scale=True, scale_groups=G)`：极点按时间尺度几何分段，
  每段独立 readout + 逐 token 读门 `alpha=softmax(scale_route(h))`；
  写入门（`content_gate`）不变 ⇒ 读写分离。
* `_init_multiscale_grid`：λ 分段、θ 用全局线性正交栅格（避开 `logfreq` 在
  `θ→0` 的 1/|sinθ| 塌缩，实测 cond 1.02–1.08、秩满）。
* `SimplCoreConfig.sgc_multi_scale / sgc_scale_groups` + validate 守卫
  （G≥2、`num_bases≥G`、与 `num_kernels>1` 互斥、仅限基础 SGC mixer）。
* `scripts/distill.py`（冻结教师 → 纯 SGC 学生，KD+CE，保存前纯度断言）。
* `scripts/speech_gate.py`（会说话闸门：ppl / top1 / unk / 重复 4-gram / 整词有效率）。
* 测试 `test_sgc_multiscale.py`（23 条：默认关逐位等价、FFT↔IIR 对偶、
  chunk 一致、严格因果、状态字节不变、全参数梯度、旧 ckpt strict 热启动、网格条件数）。

**修复**

* `--override` 原先用 `store + nargs="*"`，多个 `--override` 互相覆盖（只剩最后一个）
  → 改为 `action="extend"`。这曾导致 A/B 实验静默没开开关。

# 变更日志

只记录当前仓库的状态，不保留投稿过程与历史战役流水。更早的逐条记录在 git
历史里（`git log -- CHANGELOG.md`）。

## 2026-12-06 · 口径与文档修正

- `docs/ARCH_VERDICT.md`：修正语料描述。随包 `corpus.txt` 是 240,000 字符
  英文戏剧文本（62 个唯一字符，中文字符 0），不是「1716 篇中文」；词表 64
  为字符表加 EOS 哨兵后的 size。
- `simplcore/core/model/config.py`：预设注释里「128 GB HBM2e」与同段
  「RTX 4090D (24 GB)」自相矛盾，改为「24 GB GDDR6X, bf16 autocast」。
- `simplcore/core/deploy/campaign.py` / `core/tests/test_campaign.py`：把
  「无人可忽视 / 轰动」等营销措辞换成中性表述；模块 docstring 标注
  24h·4090D·2B 为历史解析账本口径，非当前训练目标。
- `requirements.txt`：移除对已删除 `research/` 目录的悬空引用。
- `docs/THEORETICAL_EDGE.md`：把指向已删除文档的链接改到
  `simplcore/core/deploy/campaign.py`。
- `docs/BOUNDARY_UPDATE_NOTE.md`：补注所引历史文档已移出、可从 git 历史取回。

全部为注释 / 文档级改动，不涉及算子、参数、训练逻辑或数值常量。

## 2026-12-06 · 仓库收敛到主架构

**移除（git 历史可取回）**

- 第三方模型专项：`migration/`（Qwen4 / Nanbeige 迁移流水线）、`scripts/migration/`、
  `scripts/boot_nb43.sh`、`scripts/q4_2h.sh`、`scripts/distill_*`、`scripts/model_smoke.py`、
  `docs/TS2SC_*`、`docs/AMD680M_migration_feasibility.md`；
  以及与它们绑定的 `simplcore/runtime/`、`simplcore/swarm/`、`simplcore/moa/`、
  `simplcore/pipeline/`、`simplcore/identity/gpu_watch.py`。
- 历史/营销/投稿产物：`paper/`、`repro/`、`artifacts/`、`train/`、`Simpl-Cloud/`、
  `modelzoo/`、`tools/`、`configs/`、`plan/`、`theory_work/`、`realtrain/`、`research/`、
  `tensor-engine-status/`、`weights/`、`.archive/`、`.loop_frames/`、`.learnings/`、
  `docs/SimplCore_Paper_v0.2beta.*`、`docs/PATENT_REAL.md` 等。
- 根目录一次性脚本（`numpy_lm.py`、`train_simplcore.py`、`verify_*.py`、`run_*.ps1` 等）。
- `simplcore/_cache_env.py`：Windows 专有的缓存劫持，在 Linux 上把临时文件塞进
  仓库里的 `E:\SimplCore\cache`（非法路径）。`cache_root()` 改为平台默认目录，
  可用 `SIMPLCORE_CACHE_ROOT` 覆盖。

**修复**

- `simplcore/core/arch/registry.py`：SNN mixer 不再传它不接受的 `num_kernels`
  （此前 26 条 snn 测试与"每个注册 mixer 都能 build + stream"全红）。
- 悬空文档引用 15 处；`paper_audit` 三处出口（core 导出 / 兼容别名 / console script）。

**新增**

- `scripts/validate_imports.py`：8 项独立架构自检（导入 / 预设 / 梯度 / 因果 /
  纯度 / FFT-IIR 对偶 / 5 步训练），这是"删完之后还能用"的唯一判据。
- `scripts/pack_text_corpus.py`：文本 → packed 训练目录（`.txt/.jsonl/.json/目录`）。

**验证**

- 全量 pytest：`simplcore` 全绿（少量 skip 为平台相关）。
- 自检：loss 6.9779 → 3.9285（5 步，debug 预设）。
