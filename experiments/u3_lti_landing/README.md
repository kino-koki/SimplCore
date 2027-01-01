# `exp/u3-lti-landing` 独立实验分支：被埋没候选的打捞可行性

> 本目录只做一件事：把 `exp/depth-bus-open-sgc` 上被登记为「可视为 SGC」
> 但从未进入 `main` 的候选 **`u3-lti`**，原样移植到独立分支，做成自包含
> 可复跑台架，并在新环境实跑一遍，检验读数能否跨环境逐位复现。
>
> **不改 `main`、不改 `registry.mixer_kinds`、不改 `SimplCoreConfig` 白名单、
> 不改主名、不落地 torch 算子、不改 `EXPECTED_GATES`、不改 §9 / CLAIMS 原表行。**
> 署名恒 `kino-koki`。

## 为什么独立开分支

`PURITY_RECLAIM_REPORT.md` 的预注册 §3 触发条件在 `exp/depth-bus-open-sgc`
上 J0–J8 全过，但报告「诚实边界」明令：该结论**不写入 mixer 白名单、不改
注册表/主名/torch 算子、不改 main**。后续 `FINAL_OPT`（K0–K8 7/9）与
`DECOUPLE`（L0–L8 7/9）两轮都未找到帕累托改进，报告称在纯度 `(0,0)`
原语集合里 `R=W=2` 已是该台甜蜜点。

因此本分支的定位是**打捞前的独立复核**，不是落地 PR：先把证据链搬到
一条干净分支上验证可复现性，再谈是否值得动主线的受保护路径。

## 目录

| 文件 | 来源 / 性质 |
|---|---|
| `purity_budget_bench.py` | 原样移植（**零改动**），单一真源台架 PB |
| `purity_reclaim_probe.py` | 原样移植 + 3 处路径/标识适配（见下） |
| `purity_reclaim_check.py` | 原样判据 J0–J7 + J8 标 `NOT_APPLICABLE` |
| `PURITY_RECLAIM_PREREG.md` | 产物前固定判据，原样（sha 参与核对） |
| `PREREG.md` | purity_budget 台原 PREREG，供 PB 自检使用 |
| `compare.py` | 新增：本轮实跑读数 vs 原读数逐位比对 |
| `RESULTS.json` / `CHECK.json` / `REPRO.json` | 复现轮真实产物 |
| `RUNLOG.txt` / `REPORT.md` | 实跑日志 / 复现轮实验报告 |
| `CONFIDENCE_PREREG.md` / `confidence_probe.py` / `confidence_check.py` | 新原语轮 1（M0–M6，产物前固定） |
| `CONFIDENCE_RESULTS.json` / `CONFIDENCE_CHECK.json` / `CONFIDENCE_RUNLOG.txt` | 轮 1 真实读数 / 复算 / 日志 |
| `NEWBIND_PREREG.md` / `newbind_probe.py` / `newbind_check.py` | 新原语轮 2（N0–N6，产物前固定） |
| `NEWBIND_RESULTS.json` / `NEWBIND_CHECK.json` / `NEWBIND_RUNLOG.txt` | 轮 2 真实读数 / 复算 / 日志 |
| `REVGATE_PREREG.md` / `revgate_probe.py` / `revgate_check.py` | 新原语轮 4（R0–R7，产物前固定） |
| `REVGATE_RESULTS.json` / `REVGATE_CHECK.json` / `REVGATE_RUNLOG.txt` | 轮 4 真实读数 / 复算 / 日志 |
| `ITERATION_REPORT.md` | 四轮新原语迭代总账（并列登记、不冲抵） |
| `CI_AUDIT.md` | 云端 CI 从 failure 到全绿的迭代修复实证链 |
| `vendor/` | 原读数与原报告快照，仅作比对基线，不参与台架运行 |

`corpus.txt`、`scripts/longctx_sgc_bench.py`、`simplcore/core/arch/purity.py`
沿用仓库根已有原件，**不复制、不改写**；PB 与 check 的 `ROOT = HERE.parents[1]`
正好指向仓库根，故台架主体与守卫逻辑逐字保持原样。

## 最小适配清单（透明登记）

1. `purity_reclaim_probe.py`
   - PB 加载路径 `HERE.parent/purity_budget/purity_budget_bench.py` → `HERE/purity_budget_bench.py`
   - 默认输出 `PURITY_RECLAIM_RESULTS.json` → `RESULTS.json`
   - `generated_by` 改为本目录路径
2. `purity_reclaim_check.py`
   - 读数输入 → `RESULTS.json`；J0 对照基线 → `vendor/purity_budget_results.json`
   - 输出 → `CHECK.json`；`generated_by` 改为本目录路径
   - **J8 改为 `NOT_APPLICABLE`**：原闸要求 `branch == 'exp/depth-bus-open-sgc'`
     且四处补登 + CLAIMS 行 + 索引自检，属仓库纪律闸而非读数判据。本独立
     分支不承接原分支的索引/总账/CLAIMS 补登，故不计入 `gates`、不伪造
     PASS，在 `detail.J8` 与 `not_applicable` 字段如实登记。
   - **J0–J7 的判据数值、参量、候选 `CAND='u3-lti'` 一字未改**（候选由
     PREREG §1 偏序顶端指定，不是按结果挑臂）。

## 一键复跑

```bash
cd experiments/u3_lti_landing
python3 purity_reclaim_probe.py --out RESULTS.json   # 正式档，约十余分钟
python3 purity_reclaim_check.py                      # J0-J7 原样复算
python3 compare.py                                   # 跨环境逐位比对
python3 confidence_probe.py --out CONFIDENCE_RESULTS.json && python3 confidence_check.py || true
python3 newbind_probe.py --out NEWBIND_RESULTS.json && python3 newbind_check.py || true
python3 gated_probe.py --out GATED_RESULTS.json && python3 gated_check.py || true
python3 revgate_probe.py --out REVGATE_RESULTS.json && python3 revgate_check.py || true
```

`|| true` 表示判负是预期结果、不是脚本出错；两轮各自产物前预注册、
各自原样复算，详见 `ITERATION_REPORT.md`。

`compare.py` 只比对读数类字段（EM/bpc/state_bytes/per_item/per_window/
purity_account/meta）；`us_per_token` 是台内计时量，按原台纪律不参与逐位
判定，只登记跨环境比值。

## 边界（必须随任何结论一起读）

- **冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；2 vCPU / 无 torch /
  无 GPU；L ≤ 2048，`us_per_token` 台内相对成本，绝对 wall-clock 不外推。
- 与 `purity_budget` 台、深度轴七闸、布线秩诊断、端口化、最终迭代、
  `PURITY_RECLAIM` / `FINAL_OPT` / `DECOUPLE` 各台**并列登记、不冲抵**；
  既有判据结论一字不改，§9 不撤销。
- **规模化真训（30–100M / 1B token、官方基线内核、预注册五闸门）仍是唯一
  未关的判定场，状态 `NOT_EXECUTED`**。逐位复现不等于 LM 质量结论，也不等于
  该候选可以进主线。
