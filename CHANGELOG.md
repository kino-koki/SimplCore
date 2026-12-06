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
