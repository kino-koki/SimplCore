# 第三十五阶段：页面数值审计、编译稳健性、图谱闭合与快照时效

> 「继续完善」——四个此前没被碰过的可证伪缺口，零机制改动。
> 读数：`results35.json`（`run_lab35.py`，约 18 秒）、`EVIDENCE_MAP_V26.json`、
> `HEAD_SNAPSHOT.json`。`E170 PASS`。
> 不改核形式、判定器、预注册、BEST_RECIPE 与任何历史读数。

---

## 0. 云端整理 + 完整页面摘要数值审计 v3（E165 / P53 PASS）

**1 head（main）、0 tags**，head 仍是 `2238662`，验证目录 **149 个文件**。把你本次贴出的完整页面摘要做机械算式核验，**20 条**：14 条 `verified`、2 条 `rounding`（`-0.0335 vs -0.0336`、`0.027 vs +0.0272`）、1 条 `unit_note`（`2·64·1024·4=524,288 B = 512 KiB`，页面「≈524 KiB」是十进制数配二进制单位名）、3 条 `isolated`（§30 消融与轴 Z 的 CI 含点值、消融差自洽）。

几条最有信息量的：

| 算式 | 结果 | 页面 |
|---|---|---|
| `1−0.0931/0.6565` | 0.8582 | 累计收窄 85.8% |
| `1−0.0215/0.6565` | 0.9672 | 轴 X/Y 累计收窄 96.7% |
| `1−1.08/2.13` | 0.4930 | 每步成本压缩约 49% |
| `85.3/21.4` | 3.986 | 4× 长度 / 3.986× ⇒ 每 token ~O(L)、总 O(L²) |
| `109.9/108.7` | 1.011 | SGC us/token 随 L 恒定 |
| `14 = 5+5+4` | ✓ | verify_pipeline 项数拆分 |

**3 条 SKIP**：`FIRST_FULL_GATE_TABLE` 表体、`docs/LTV_ABLATION_*.json` 报告正文（页面只有 README）、224/224 与 345/345 的底层清单 —— 按治理规则 SKIP 不记 FAIL、不猜数。`isolated` 项只是**算式自洽**，不核验报告正文、不与本台合成口径冲抵。

**一次判据修正**：初版照抄 E160 的「diff 全在验证目录外」，但当前 head 是**我方**阶段三十四提交，7 个 diff 本来就在验证目录内，套错对象造成假 FAIL。改成两条线各自落点单一：我方 head 的 diff 全在内、云端 §30 提交 `95ca077` 的 diff 全在外。20 条算式与 3 条 SKIP 一条未改。

---

## 1. E166：编译稳健性 —— 给「逐位可复现」加限定（P54 PASS）

E161 证明了干净 checkout 下 `.so` 逐位可复现，但那只在**同编译器 + 同 flags**下成立。这轮用 `-O0/-O1/-O2/-O3/-Os` 五档（均带 `-ffp-contract=off -fPIC -shared`）分别编译，每档做 3 组等价对拍（覆盖 gate/s0/两种极点模式）：

| 优化档 | 状态逐位 | 能量逐位 | 输出差 | 等价判据 |
|---|---|---|---|---|
| -O0 | ✓ | ✓ | <4e-5 | PASS |
| -O1 | ✓ | ✓ | <4e-5 | PASS |
| -O2 | ✓ | ✓ | <4e-5 | PASS |
| -O3 | ✓ | ✓ | <4e-5 | PASS |
| -Os | ✓ | ✓ | <4e-5 | PASS |

**5 档产出 5 个不同的 `.so` sha**，但等价判据全绿。于是把结论写准：**可复现的是「能力」，不是跨优化级别的二进制字节**；E161 的逐位可复现仅限同 g++ 11.4 + 同 flags，不冒充跨平台/跨编译器。跑完恢复原 `.so` 且 sha 逐位一致、重新加载可用，本地状态零漂移。这条已作为 `C72 BOUNDARY_REGISTERED` 进图谱。

---

## 2. E167：图谱 v26 闭合（P55 PASS）

**抓出 7 条历史 claim 缺 `status` 字段**（C1–C7，早期机制对照条目）—— 字段不完备，不是结论错误。只补机器可读字段（按图谱语义标 `CLOSED_SYNTHETIC`），**claim 文本 / evidence / regime / seeds / ci 一字未改**，落盘 `EVIDENCE_MAP_V26.json`。

70 条全面核验：id 唯一、**status 11 种全在历史白名单内**（不擅自归一化掉旧值）、`C8` 唯一 OPEN、4 条 `EXTERNAL_EVIDENCE`（C9/C36/C56/C70）不核验正文、无「真训口径优于」类越界宣称。

**两处判据修正**：
- 正则 alternation 最左优先，原版 `\.sh` 把 `MANIFEST.sha256` 截成 `MANIFEST.sh` 假引用 ⇒ 长后缀前置；
- evidence 引用分「本地交付文件」与「云端 docs/ 外部文档」，后者（5 个，如 `ALL_GATES_UNIFIED.md`、`SEMANTIC_ASSOC_AUDIT.md`）本就不在本台目录，按 P5 登记为 `external_ref` SKIP，不计入本地缺失。

修正后本地引用缺失 **0**。

---

## 3. E168：交付快照时效性（P56 PASS）

`DELIVERY_CHECK.json` 的 `remote_head`/`as_of_head` 分别停在 `fe3e963`/`64c78df`，`manifest_entries_final` 是 144 —— 这些**历史快照字段容易被误读成当前状态**。本轮：

- 给 `DELIVERY_CHECK.json` 明确标 `historical_snapshot: true`（P39 与 126/126 结论属该历史口径，不随 head 前进自动失效，也不冒充当前口径）；**旧字段不回填**，避免写循环；
- 新增 `HEAD_SNAPSHOT.json`，由当前 git tree 机械生成，含 head、文件数、双轨背书链、稳定/M/A 三类分账与逐位一致结果，可随时重算。

**一次分类修正 + 一次记账恒等式精确化**：本阶段运行中 `DELIVERY_CHECK` / `INDEX` / `MANIFEST` 是被改的**待推送 M 类**，远程旧、本地新属预期；清单还含 4 个远程尚无的 A 类。初版把三者混进「149/149」分母造成假 FAIL。改为与 E141/E146 同款的机械分账：**稳定 146/149 全一致、3 个 pending_M、4 个 new_A**，清单排除自身参与恒等式。推送后再做全量复核（149→153 档）。

---

## 4. 收口

| 项 | 结果 |
|---|---|
| E165 云端/数值 | 1 head / 0 tags / 149 文件；20 条算式自洽；3 SKIP；两条提交线落点分开 |
| E166 编译 | 5 档等价全绿、5 个不同 sha、原 `.so` 逐位恢复；边界登记 |
| E167 图谱 | 70 条，补齐 7 个 status，本地引用缺失 0，C8 唯一 OPEN |
| E168 快照 | 稳定 146/146 一致、3 M + 4 A 分账、历史快照明确标注 |
| 回归 | py_compile、purity_guard **11/11**、E38、判定器自检 |
| 证据图谱 v27 | **74 条，C8 仍唯一 OPEN** |

`E170 PASS`。三次判据修正（提交线落点、正则与外部引用、稳定/M/A 分账）全部改判据不改任何算式/哈希/读数；判定器、预注册、BEST_RECIPE、`sgc_core.py` 一字未动。

**边界照旧**：合成任务 + 冻结混合器 + 闭式 ridge，按 P5 不与 §7 真训 / 等预算闸门冲抵；**C8 仍唯一 OPEN**，由 `judge_realtrain.py` 按预注册 P1–P5 机械判定。C++ 后端是可选实现层，不改变真机判据；云端 §30 与页面全部结论属外部证据层，不核验报告正文。

---

## 5. 复现

```bash
cd /data/workspace/sgc_lab
python run_lab35.py      # ~18s -> results35.json + EVIDENCE_MAP_V26.json + HEAD_SNAPSHOT.json
python judge_realtrain.py --self-test
python purity_guard.py
```
