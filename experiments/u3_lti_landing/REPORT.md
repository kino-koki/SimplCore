# 打捞可行性实验报告：`u3-lti` 独立分支复跑

> 分支 `exp/u3-lti-landing`，基底 `main@609e37af`。署名恒 `kino-koki`。
> 判据产物前固定在 `PURITY_RECLAIM_PREREG.md`，由 `purity_reclaim_check.py`
> 原样复算（`CHECK.json`）；跨环境比对见 `REPRO.json`，实跑日志见 `RUNLOG.txt`。
> 本文件不产生新证据、不改写任何既有结论、不冲抵既有各台。

## 一句话结论

**被埋没的候选在独立分支上完整复现了：4021 个读数类字段逐位一致、0 差异，
J0–J7 全 PASS，产物前判据与候选 `u3-lti` 一字未改。** 但复现只证明证据链可搬运、
机制对照台结论稳健；**规模化真训仍 `NOT_EXECUTED`，本轮不构成「可以进主线」的结论**。

## 1 实验设计

| 项 | 内容 |
|---|---|
| 目的 | 检验 `u3-lti` 证据链能否从 `exp/depth-bus-open-sgc` 原样搬到干净独立分支并跨环境重跑 |
| 基底 | `main@609e37afff40c20030510dae2b9a3ab6b00d54b5`（不含原 exp 分支的实验目录） |
| 台架 | `purity_budget_bench.py` **零改动**；`purity_reclaim_probe.py` 仅 3 处路径/标识适配 |
| 判据 | `PURITY_RECLAIM_PREREG.md` 原样，sha 参与核对；J0–J7 判据数值/参量/`CAND` 未改 |
| 纪律闸 | J8 标 `NOT_APPLICABLE`（详见 `README.md`「最小适配清单」），不计入 gates、不伪造 PASS |
| 新增 | `compare.py`：本轮读数 vs 原读数逐位比对；`us_per_token` 只登记、不判定 |

依赖 `corpus.txt`、`scripts/longctx_sgc_bench.py`、`simplcore/core/arch/purity.py`
沿用仓库根原件，不复制不改写；`ROOT = HERE.parents[1]` 正好指向仓库根，
因此台架主体与 `scan_source_attention_free` 守卫逻辑逐字保持原样。

## 2 实跑环境

| 项 | 本轮 | 原台（报告口径） |
|---|---|---|
| Python | 3.12.12 | 未登记 |
| NumPy | 2.5.5 | 未登记 |
| 起点 / 终点 | 2027-01-01 15:40:46 / 15:58:56 CST | 2026-12-31 |
| 墙钟 | ≈18 分钟 | 未登记 |

`RUNLOG.txt` 完整保留 9 个 recall 档 + 3 个 quality 档的逐档打印与
`=== PURITY ===` 台账，未挑档、未删失败 run。

## 3 判据复算：J0–J7 全 PASS

| 闸 | 判定 | 本轮实测 | 原报告 |
|---|---|---|---|
| J0 台架一致性 | PASS | 24 项逐位相同（9+3 档 × 2 臂 EM/bpc） | 24 项逐位相同 |
| J1 纯度更大 + 守卫 | PASS | U3 `(0,0)` vs U0 `(4,2)`，回收 100%，守卫 0 命中 | 同 |
| J2 更强 | PASS | 配对差 **+0.3364**，CI95 **[0.2978, 0.3765]**（648 对） | +0.3364 |
| J3 保持状态 | PASS | 12 档全 **19552 B**，恒定，**2.387×** p0 | 19552 B 逐位不变 |
| J4 便宜 | PASS | ≤ **1.773×** p0（门槛 3×）、≤ **0.931×** U0（门槛 1.1×） | ≤1.465× / ≤0.942× |
| J5 质量不劣化 | PASS | bpc 差 **+0.0139**，CI95 **[0.0127, 0.015]**（≤0.05） | +0.0139 |
| J6 前沿与负对照 | PASS | 阶梯单调、U3=(0,0)，证伪「必须有内容成对打分才能召回」 | 同 |
| J7 不挑档 | PASS | 9 档 EM 差 −0.0139 ~ +0.1528（门槛 −0.05） | 同 |
| J8 齐全与纪律 | **NOT_APPLICABLE** | 绑定原分支的仓库纪律闸，本独立分支不适用 | 原分支 PASS |

`trigger` 字段按原复算脚本保留「可视为 SGC：自身纯度更大、同时更强、
保持状态与便宜」原句，**仅为机制对照口径的登记，不等于 LM 质量宣称**。

## 4 跨环境逐位复现

`compare.py` 比对 `meta` / `purity_account` / `recall` / `quality` 中的
EM、bpc、state_bytes、per_item、per_window、PREREG sha：

- **checked_fields = 4021，n_diffs = 0，verdict = `BITWISE_REPRODUCED`**
- 汇总：`u3-lti` EM **0.3688**（原台 0.3688），`p0-sgc` 0.0324，
  `p1-delta` 0.2747；相对 p0 **11.38×**、相对 U0 **+34.3%**
- U3 纯度台账 `(0,0)`、`reclaim_pct=100.0`、`state_bytes=19552`

**计时量单独登记，不与读数混为一谈**：`us_per_token` 跨环境比值
**1.475 ~ 2.299×**。本沙盒 CPU 与原台不同，这正是原报告「`us_per_token`
是台内相对成本，绝对 wall-clock 不外推」的实证。J4 用的是**台内**
比值（≤1.773× p0、≤0.931× U0），不受跨环境绝对计时影响，结论不动。

## 5 结论与下一步

1. **证据链可搬运**：原样移植 + 最小路径适配后，在 Python 3.12 / NumPy 2.5.5
   上逐位复现，说明该候选的读数不依赖特定环境或原分支的索引/总账文件。
2. **仍不落地**：本分支不改 `main`、不改 `registry.mixer_kinds`、
   不改 `SimplCoreConfig` 白名单、不改主名、不落地 `sgc_h_long.py` 的
   torch 算子、不改 `EXPECTED_GATES`、不改 §9 / `CLAIMS.md` 原表行。
   若要真正打捞，最小形态是把 `PurityReclaimLayer(mode='lti')` 做成
   `sgc_u_*` 旋钮下的 opt-in 实现（单一主名 `sgc`、默认 OFF、逐位不变）。
3. **唯一未关的判定场**：规模化真训（30–100M / 1B token、官方基线内核、
   预注册五闸门）仍 `NOT_EXECUTED`。在它跑完之前，本轮结果只能支持
   「机制对照台上 `u3-lti` 是已证最优形态」，不能支持「进主线更好」。

## 6 诚实边界

- **冻结混合器 + 闭式 ridge 机制对照**，非端到端梯度真训；2 vCPU /
  无 torch / 无 GPU；L ≤ 2048（部分台 ≤8192），远小于 32k/128k/1M。
- 与 `purity_budget` 台、深度轴七闸（5 PASS / 2 FAIL）、布线秩诊断
  （TRIGGER）、端口化（4 PASS / 2 FAIL）、最终迭代（6 PASS / 3 FAIL）、
  `PURITY_RECLAIM`（J0–J8 全过）、`FINAL_OPT`（K0–K8 7/9）、
  `DECOUPLE`（L0–L8 7/9）及既有各台**并列登记、不冲抵**；
  既有判据结论一字不改，README §9 不撤销。
- J8 的 `NOT_APPLICABLE` 是**口径收窄**，不是把原分支的 PASS 搬过来或改判；
  本分支的 `verdict=PASS` 仅覆盖 J0–J7。
- Loom 3.19–3.25× 是**等价算力**、同尺寸吞吐只有基线 85–95%，
  本台不宣称任何算力/吞吐倍率。

## 7 复跑

```bash
cd experiments/u3_lti_landing
python3 purity_reclaim_probe.py --out RESULTS.json   # 正式档，约 18 分钟
python3 purity_reclaim_check.py                      # J0-J7 原样复算
python3 compare.py                                   # 4021 字段逐位比对
```
