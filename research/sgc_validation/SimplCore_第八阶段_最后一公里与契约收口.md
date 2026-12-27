# 第八阶段：把「换环境」前的最后一公里补实，并做契约一致性收口

> 数字来自 `results8.json`，由 `run_lab8.py` 复现（约 31 秒）。本阶段**仍未执行 torch**；做的是静态 AST、numpy 公式对拍、契约文本核对与复现总检。

---

## 0. 这轮抓到的是「交接包根本跑不出 P3 要判的实现」

第七阶段更正了结论骨架：缺口不是「第一次真训」，而是「**收口后 `sgc + sgc_h_long_enabled` 能否复现云端 `sgc_u_*` 统一档真训口径**」。回头一看交接包，问题很实在：

- `sgc_torch.py` 里 `SGCModel` 挂着 `self.bank`，但 `forward` **从没调用过它**；
- `sgc_blend` / `local_read_*` / `pole_bank_gain` / `sgc_h_long_enabled` 五个键**全部不存在**；
- `train_real.py` 也不读这些开关。

也就是说，把交接包拿到 GPU 上跑，`--sgc-h-long-enabled` 这个参数都不存在，**P3 判的对象压根没法产生**。前七阶段把预注册、判据、口径隔离写得再细，这一环缺了就全是空转。这轮补的就是这一环，外加契约文本的一致性。

---

## 1. E38：融入路径补完后，11/11 对拍全过

交接包改动（全部落在**读出侧/注入侧**，状态转移 `s ← p·s + x` 一行没动）：

| 补入 | README 依据 |
|---|---|
| `sgc_h_long_enabled` 缺省 **False** | §1.1「关闭时逐位回到原 SpectralGlobalConv / sgc_u_* 统一档」 |
| bank 下沉到**每层 mixer**（移除 model 级重复持有） | §1.1「每层 16,512 B」 |
| `code_proj` 冻结 buffer + 向量化 `read` gather | §6「冻结 LSH 随机投影」「无 Python 逐步循环」 |
| `write_batch` 用 `scatter_reduce(amin)` | §6 `scatter_ + cummin + gather`（E35 已验等价） |
| `POLE_BANK` 用 **4 次常数 FFT 卷积**求值，无 `range(L)` 循环 | §1.1「ρ 全常数 ⇒ LTI，O(1) 每步」 |
| `sgc_blend` 常数、`local_read_*` / `pole_bank_gain` 旋钮 | §1.1 五项机制 + 两台旋钮表 |
| `train_real.py` 支持开关与旋钮，并写进读数 | P3 口径可核 |

对拍结果：

| 检查 | 结果 |
|---|---|
| 开关缺省 False | PASS |
| bank 每层持有、model 不重复 | PASS |
| blend 是 cfg 常数、无 softmax 归一化权重 | PASS |
| code_proj 是冻结 buffer 非 Parameter | PASS |
| forward 中 `range(L)` 循环 **0 处** | PASS |
| POLE_BANK 常数 ⇒ LTI | PASS |
| read 向量化无逐步循环 | PASS |
| `scatter_reduce(amin)` == cummin 语义 | PASS |
| **关闭/全旋钮为 0 时与原 sgc 逐位差 0.0** | PASS |
| **未命中 h=0 时 out==spec 逐位差 0.0**（命中注入范数 0.4851） | PASS |
| 状态账与 L 无关 | PASS |

状态账（D=32 台架）：每层 bank 25,600 B + 谱态 16,384 B + POLE_BANK 512 B = 42,496 B，全部 O(1)。README 的 `(S+1)(c+t)·4 = 16,512 B` 是 `c=t=16` 的 code+tag 双表口径，本台 `val` 存 `D` 维隐向量，属设计差异（E33 已登记）。

**两条 README 硬要求现在有了数值证据**：关闭逐位回到原 sgc、未命中平滑退回谱态，都是 0.0 逐位差，不是"差不多"。

---

## 2. E39：override 治理从静态查名字升级为可执行补检

E36b 只静态扫了退役旋钮名有没有"静默接受"风险。这轮写了最小 override 解析器，按 README §2/§5 跑三档：

| case | 结果 |
|---|---|
| 7 个合法 override 全部生效 | PASS |
| **8 个退役旋钮全部明确拒绝** | PASS |
| 未知键明确报错 | PASS |
| 缺省逐位不变（`NAMING_POLICY` §3/§4） | PASS |
| `equal_budget` CLI 无 `--config` | PASS |

途中修了一处判据：退役列表里 `mixer=sgc-r` 这类是**完整 token**，先拆 `=` 再比对会把 `k='mixer'` 当成合法键放行；改成先按完整 token 判退役再拆 `key=value`，8/8 拒绝。**这是第八次修正自己的判据**，且修的是真会静默放行的漏洞。

---

## 3. E40：预注册命令与 README §7 逐参数核对，发现并更正口径偏差

拿 README §7 完整复现命令当唯一真源，逐参数比预注册早期版本：

| 项 | README §7 | 预注册早期 | 处置 |
|---|---|---|---|
| `--seq-len` | **128** | 512 | **已改 128**（固定项同步） |
| `--sc-override vocab_size=64` | 有 | 缺 | 补 |
| `--sc-override sgc_init_mode=linear` | 有 | 缺 | 补 |
| `--sc-override sgc_kernel_norm=analytic_l2` | 有 | 缺 | 补 |
| `--sc-override sgc_u_trapezoid=true` | 有 | 缺 | 补 |
| `--sc-override sgc_u_phase=true` | 有 | 缺 | 补 |
| `--sc-override sgc_u_mimo_rank=4` | 有 | 缺 | 补 |
| 命令组织 | 单条 equal_budget | train_real 与 equal_budget 混在一个 bash 块 | 拆 A/B/C |

**这个偏差很致命**：`seq-len 512` 与云端基准 `128` 不一致，且统一档六开关全缺，P3 复现出来根本对不上 `FIRST_FULL_GATE_TABLE.md`。另外 README 明确 `equal_budget` 的 CLI **没有 `--config`**（早期文档写法会报 `unrecognized arguments`），规模只由 `--preset` 与 `--sc-override` 决定。

修订后的命令段：

- **A 云端基准**：README §7 逐字复现命令（已存在，不是本契约产出），关闭融入 ⇒ 逐位回到原 `sgc_u_*` 统一档；
- **B 收口后实现**：只多 `--sc-override sgc_h_long_enabled=true --sc-override sgc_h_long_sgc_blend=0.1`，其余逐字不变 —— **这正是 P3 要判的对象**；
- **C 交接包自选**：`train_real.py --sgc-h-long-enabled`，仅用于自检，非云端口径。

`config` / `data-dir` / `steps` / `out` 四项差异来自早期把两条命令塞进同一 bash 块的**混合解析产物**，已在结果里单独标注，避免误读成参数错误。

---

## 4. E41：证据图谱 v2，把第七阶段更正传播回机器可读层

前六阶段的 `results6.json` E32 图谱里，C8 还写着「真训口径下优于同预算 Transformer++ / 未执行 / OPEN」——与第七阶段的重大更正**自相矛盾**。这轮出 v2：

- **C8 重述**：「收口后 `sgc + sgc_h_long_enabled` 能否复现云端 `sgc_u_*` 统一档真训口径结论」，仍 OPEN；
- **新增 C9**：「云端 `sgc_u_*` 统一档已有端到端梯度真训读数，真实语料等预算闸门已过」，`status=EXTERNAL_EVIDENCE`、`seeds=3`，附 `FIRST_FULL_GATE_TABLE.md` / `ALL_GATES_UNIFIED.md` 出处，并注明不解除 128k 档显著劣于、独立 paper 语料档偏输的边界。

**`results6.json` 的历史快照不改动**（沿用 README「失败配置不删不藏」的治理精神），v2 作为本轮新读数并存。机器可读层现在与报告口径一致。

---

## 5. E42：全量总检，含一次真实的复现性缺陷修正

| 项 | 结果 |
|---|---|
| 13 个实验台/交接文件 `py_compile` | 全 PASS |
| `purity_guard` 回归 | **11/11**，`SGC (LTI 谱卷积, 无 KV cache)` |
| 连续两次重跑 `run_lab7` 的核心 JSON（剔除 meta） | **一致** |
| canonical manifest 一致 | **一致** |
| `MANIFEST.sha256.local` | 29 文件已重算 |

**发现的真缺陷**：E37 的逐字节清单把 `results*.json` 的 `meta.seconds`（墙钟）哈希进去，导致**清单本身每次重跑都变**——看起来像复现失败。修法是双轨：逐字节清单保留（与 README `MANIFEST.sha256` 同口径），另加 `manifest_canonical_sha256`（json 剔除 meta 后 `sort_keys` 规范化；源码/文档仍逐字节），复现判据改用 canonical。同时 E42 的 core 比对也剔除逐字节清单项，并把「源码改动后 E27 审计含行数/行号会自然变化」写进 note，不把预期变化误报成回归。

---

## 6. 八阶段收口

| 维度 | 状态 |
|---|---|
| 内核 | C1–C6 未动；purity_guard 11/11（E42 回归）；E27 5/5；E29 6/6 |
| **交接包** | **语法 / AST 纯度 / 数学等价 / 收口后融入路径 四层全过**，能表达 P3 判的对象 |
| README 对账 | 32 条：13 verified / 5 by_design / 4 divergent / 4 not_tested / 5 补齐 |
| 重大更正 | 云端 `sgc_u_*` 真训已过闸门；缺口只是收口后实现的复现 |
| 契约 | 预注册命令已按 README §7 逐字对齐，拆 A/B/C，固定项 seq-len 128 |
| override 治理 | 可执行补检 5/5，8 个退役旋钮明确拒绝 |
| 五项机制 / §6 算子 / 自检覆盖 | 全覆盖，写入与读出均无 Python 逐步循环 |
| 证据图谱 | v2：C8 重述 OPEN + C9 EXTERNAL_EVIDENCE，历史快照保留 |
| 可复现 | canonical 清单 + 核心 JSON 逐位一致 |

八轮八次自我修正：命中率解析式、freq 斜率噪声、初版纯度审计、核误差上界、闸门归因、数值秩容差、结论骨架（重大更正）、退役 token 判据与清单口径。没有一次靠放水让结果变好看。

**这一轮之后，沙盒侧确实没有可做的事了**：交接包能表达收口后实现、命令与云端基准逐字对齐、判据先写死、纯度与复现全绿、证据图谱与报告一致。剩下的唯一动作在真机上：

1. 跑 `PREREG_REALTRAIN.md` 的 **A**（确认云端基准可复现）与 **B**（收口后实现），填 P1–P5 判定表；
2. P3 判定「`sgc_h_long_enabled` 原地融入后，统一档真训口径结论是否仍成立」；
3. 128k 预算档翻盘、独立 paper 语料档统计可分、350m/1b/3b 与标准评测集，仍是 README 自己登记的空白。

在那之前，定位保持：**一份把假设、反例、失败配置、口径边界与容量上限全部留痕的架构研究实现**。

---

## 7. 复现

```bash
cd /data/workspace/sgc_lab
python purity_guard.py                # 11/11
python run_lab7.py                    # README 对账 + 双轨清单
python run_lab8.py                    # 第八阶段 ~31s -> results8.json
```

新增：`run_lab8.py`、`results8.json`、本报告；`sgc_torch.py` / `train_real.py` 补入融入路径，`PREREG_REALTRAIN.md` 按 E40 修订命令段，`MANIFEST.sha256.local` 重算。

> 清单口径说明：E42 运行时的快照是 29 文件；本报告写完后最终 `MANIFEST.sha256.local` 重算为 **31 文件**（多出本报告与 `results8.json` 等本阶段尾产物），属正常演进，不是复现失败。
