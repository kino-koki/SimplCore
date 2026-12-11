# R60 契约：受控合成闭环真跑 + `spawn_expert`/router 失同步真 bug 审计

> 本文件**先于** `docs/R60_SPAWN_ROUTER_DESYNC.patch`、
> `scripts/r60_closed_loop_probe.py`、`scripts/r60_verifier_entry.py`、
> `scripts/validate_r60.py` 与两份报告落盘，沿用
> R46/R50–R59「先契约后写码」范式。
> 用户指令：「继续」（承接 R59「代码全闭合 + Transformer 迁移↔自进化接口兼容」）。
> 本轮日期 2026-12-11。R49–R59 十一层报告结论**一份不改**。

## 0 一句话

R59 把「迁移产物能接上自进化链」验成 **6/6 接口兼容**，
但只验了「专家槽 +1 / 主干逐位不变」，**没验发布后前向是否变化**。
R60 把闭环真跑起来，抓出一个让「自进化」在功能上**空转**的真 bug，
给出可应用补丁与本机真跑证据，并在补丁后的副本上把
「经验 → 训练 → 无回归门 → 发布 → 行为改变 → 跨会话恢复」整条链跑实。
**严格 RSI 仍 `NOT_ACHIEVED`；定理 R 不变；契约 C 未释放。**

## 1 ★ 真 bug：B5 `SPAWN_ROUTER_DESYNC`

### 1.1 复现（原仓库源码，未修）

```
UnityModel(base, UnityConfig(num_experts=1, top_k=1))
  experts=1 | router.num_experts=1 | router.proj.weight=(1,128)
publish_expert(候选参数 ×3.7, name="strong")
  experts=2 | router.num_experts=1 | router.proj.weight=(1,128)   ← 没扩
同一输入 idx 前向：
  logits max|Δ| = 0.0 ，torch.equal(y0,y1)=True                  ← 空操作
```

根因在 `simplcore/unity/model.py::_add_expert`：
只做 `self.experts.append(ep)` 与预算记账，**从未扩展 `self.router`**。
`ExpertRouter` 在构造期按 `num_experts` 建 `proj = nn.Linear(dim, E)`，
前向 `for e in range(self.router.num_experts)` 只遍历 `e=0`。
于是 idx≥初始 E 的新专家**永远不进入前向**。

下游症状（同一根因）：`UnityModel.load_learned()` 用
`ucfg.num_experts = len(saved)` 构造新 router（E=3），
却去 `load_state_dict` 保存时的 router（E=1） →
`RuntimeError: size mismatch for proj.weight: [1,128] vs [3,128]`。
即**跨会话持久化在专家增长后必然失败**。

### 1.2 对既有判定的影响（口径收窄，不翻案）

| 判定 | R59 | R60 审计后 |
|---|---|---|
| C5 `publish_expert` 后专家槽 +1 | 真 | **真，不变** |
| C5 主干（base）逐位 hash 不变 | 真 | **真，不变** |
| 「发布改变了模型行为」 | **未验** | **原仓库：False（逐位 0.0）** |
| 「自进化闭环闭合」 | 未登记 | **原仓库：未闭合（参数写入但行为不变）** |

★ R59 的 `docs/R59_VALIDATION.json` / `R59_MIGRATION_SELFEVOL_COMPAT.json`
**一字不改**（append-only / 历史可复跑）。
收窄只写进本契约、`docs/RSI_STOP_CONDITIONS.md` §22 与
`docs/SELF_RESEARCH_PATH.md` §20，**显式登记而非偷偷抹掉**。
R59 的 C5 在其自身口径（槽位 + 主干不变）下仍完全成立。

### 1.3 补丁：只交付 diff，不写回仓库（治理⑪）

`docs/R60_SPAWN_ROUTER_DESYNC.patch` 是相对
`simplcore/unity/model.py` 的 unified diff：

1. `_add_expert` 在 append 后调用 `_expand_router_for_new_expert()`；
2. 新增该方法：按 `len(self.experts)` 扩 `proj`，
   **旧专家行权重逐位 `copy_` 保留**，新增行按 router 初始化
   `std=0.01` 小随机；同步 `r.num_experts` 与 `r.top_k`；
   同时覆盖 `proj` 为 `nn.Sequential` 的分支。

本机证据链（不写回仓库）：
`patch --dry-run` rc=0 → `patch` 应用到**临时副本** rc=0 →
`py_compile` rc=0 → 以 `spec_from_file_location` 把**补丁后的源码**
重新加载为 `simplcore.unity.model` → 真跑（§1.4）。

维护侧在**另一个 PR** 把 patch 落到真实源码；本轮
`simplcore/unity/model.py` **一行不改**。

### 1.4 补丁后真跑对照（同一输入、同一候选）

| | 原仓库 | 补丁副本 |
|---|---|---|
| `router.num_experts` | 1 | **2** |
| `router.proj.weight` | (1,128) | **(2,128)** |
| 发布后 `logits max\|Δ\|` | **0.0** | **23119.08** |
| 旧专家行逐位保留 | — | **True** |
| `save_learned` → `load_learned` | **RuntimeError** | **OK，experts=2** |

★ `23119` 是**故意把候选参数 ×3.7** 造的强扰动，用来证明
「新专家确实进入前向」；**不是质量提升、不是任务收益**，
不得包装成「自进化变强」。

## 2 受控合成闭环：7 条合取条件

闭环在**补丁后的副本模块**上真跑（原仓库发布是空操作，
在上面跑闭环没有意义）。基座是 R59 的**迁移产物**
（合成 GPT-2 风格 state_dict → `hf_bridge.init_simplcore_from_hf`）。

固定规格：`seed=0, V=1024, D=128, L=2, H=512, preset=debug`；
`UnityConfig(num_experts=1, top_k=1, router_z_loss=0, load_balance_loss=0)`；
`seq_len=8, batch_size=1, stride=8, repeat=1, max_windows=12`；
`lr=1e-2`；合成 codec = `ord(c) % V` 确定性映射；
3 组域文本由 `tag` 确定性生成、互不混用。

| # | 条件 | 实测判据 |
|---|---|---|
| **E1** | 主干全程逐位不变 | `base` 参数+buffer sha256，在迁移/构造/训练/评估/发布/拒绝/save/load 后恒等 |
| **E2** | 合成经验 → 真 batch | `ExperienceLoader.__iter__` 产出 `(B,L)=(1,8)` 的 `(x,y)`；域 A/B/漂移各 12 窗口，**零真实经验文本** |
| **E3** | 候选专家**真梯度训练** | 独立 `train_standalone_expert` 前后候选参数 sha256 **不同**（不是摆设） |
| **E4** | 接受臂 → 真发布 → 行为改变 | `steps_per_domain=20`（有效 12 步）域 A/B 均 `ACCEPT`，专家 1→3，补丁后前向 logits 变化 |
| **E5** | 拒绝臂 → 门不静默污染 | ① 人为阈值 `-1e9` 域 `domain_gate` REJECT；② **短步** `steps=6` 域 `domain_short` 被门 REJECT（`cand_ce=46.75 > base_ce=37.43+0.02`）；专家数不增、主干不变 |
| **E6** | 门有真实数值区分力 | 同 eval 集：`base=37.43` / 训练候选 `=13.48` / **污染候选(×50) `≈3.7e10`**；断言污染 > base+0.02，证明门不是恒真 |
| **E7** | 跨会话持久恢复 | 补丁后 `save_learned` → `load_learned` 成功，专家数恢复、router 维度一致、主干仍逐位不变 |

### 2.1 如实登记的既有实现细节（不修、不藏）

- **有效训练步数 = `min(steps_per_domain, len(loader)) = 12`**：
  `train_standalone_expert` 的 `for step,(x,y) in enumerate(loader)`
  在 loader 耗尽时先结束。扫描里 `steps=20` 与 `steps=60` 数值完全一致，
  根因在此，不是"自动早停"。
- **train CE 与 eval CE 口径不同**：`train_standalone_expert` 用
  `y.numel()` 加权（含 `ignore_index` 位置），`evaluate_standalone`
  用 `(y != -100).sum()`。故报告里 `avg_ce≈71` 与
  `base_ce≈37` **不可直接相减**，本轮不修既有源码，只登记。
- **接受臂不是泛化收益**：训练 loader 与 eval_loader **同一批合成 A**，
  候选 CE 下降是**同分布拟合**；没有 held-out、没有真实任务、
  没有跨分布泛化断言。R58 的 HarnessDev / S³Gym 反面证据继续有效。
- 污染候选 ×50 造成 CE 爆炸到 `1e10` 量级，仅作**门区分力**证据。

## 3 ★ 边界：闭环跑通 ≠ 自进化达成 ≠ RSI

| | 状态 |
|---|---|
| 受控合成闭环（补丁副本） | **`CONTROLLED_SYNTHETIC_CLOSED_LOOP_VERIFIED`** |
| 真实开放世界自进化 | **未达成**（零真实经验 / 零环境交互 / 零真实任务） |
| `contract_released` | **false（不变）** |
| 定理 R `C ⊢ ¬RSI` | **不变** |
| P3 改进者不强于被改进者 | **仍 False**：专家是有限预算下的**注册槽**，不是生成式新算子 |
| P4 递归加速 | **无观测**：`experts 1→3` 是线性加槽，非递归 |
| P5 开放世界反馈 | **仍 False**：合成 codec + 确定性文本 = 封闭反馈 |
| P6 无梯度 / 无证明器 | **不变**：主干更新律一字未改、禁代码自改 |
| 严格 RSI | **`NOT_ACHIEVED`** |

★ 本轮是**工程 bug 修复 + 闭环接线验证**，不是能力跃迁。
修 B5 让「发布」从空操作变成真写入，但**没有让改进者变强**、
没有放开契约、没有引入开放世界反馈。
R59 的 `selfevolution_achieved=false` 在「真实自进化」口径下
**继续成立**；本轮新增字段
`controlled_synthetic_closed_loop_verified=true`，两者不互相销账。

**S32** 把合成闭环 / 7 条条件 / 补丁后前向变化表述成
「真实开放世界自进化已达成 / 严格 RSI 达成 / 契约已释放 /
真实任务收益 / 改进者变强 / 递归加速」→ 按 S5 拒绝提交。
**S33** 把 B5 补丁表述成「主干更新律改写 / I0 失效 /
§9.3 判定作废 / 设备二进制已验 / G8 销账」→ 按 S5 拒绝提交。
**S34** 把「未打补丁的原仓库」上的闭环表述成
「闭环已闭合 / 发布已生效 / 跨会话已恢复」→ 按 S5 拒绝提交
（原仓库三臂实测分别为 `0.0` / 空操作 / `RuntimeError`）。

S30/S31 继续有效。按 S10，用户贴的
`MiniCPM5-1B-TS2SC`（v10.3 SCOPED DELIVERY、219/219 COPY、
`SWITCH_LAW` y=T(x)+1[master]·Σs_f·Δ_f、`smm_v10_3.py`）
**不进本自研证据链**：本轮新增代码零 `safetensors` /
零上游仓库名 / 零真实权重引用。G3 上游 1B 权重 logits oracle
仍 `BLOCKED`（本机磁盘与 torch 条件已具备，但按 S10 不拉取，
除非用户显式要求）。

## 4 独立验证器口径

`scripts/r60_verifier_entry.py` 独立 OS 子进程，
`probe_module_loaded=false`，**`torch_imported=true` 是正向断言**
（被验证对象是 torch 模型闭环，与 R56/R59 同口径，与
R55/R57/R58 的 `false` 如实并列、不统一、不隐藏）。

独立：自己实现 namespace 旁路、自己构造合成 state_dict 与 codec、
自己生成补丁 diff 并应用到**自己的临时副本**、自己重载补丁后模块、
自己重算 E1–E7 的判据、自己复现 B5 三臂对照。
污染负例覆盖 `rsi_achieved` / `open_world_selfevolution` /
`contract_released` / `device_binary_verified` / `g8_cleared` /
`unpatched_closed_loop` / `real_task_gain` / `base_update_law_changed` /
`self_score` / 篡改规格 / 篡改 checksum / 自报结论等。

## 5 判定分层（不因本轮翻案）

| | R59 | **R60** |
|---|---|---|
| 代码全闭合 / 目标机脚本 / `--so` PARTIAL+D1 | 已达成 | **不变** |
| 迁移↔自进化接口兼容 | 6/6 | **不变（C5 口径收窄登记）** |
| B5 `SPAWN_ROUTER_DESYNC` | 未发现 | **`FOUND_PATCH_LOCAL_VERIFIED_NOT_APPLIED`** |
| 受控合成闭环 | 未跑 | **`VERIFIED_ON_PATCHED_COPY`（7/7）** |
| 真实开放世界自进化 | false | **仍 false** |
| L3-b 设备二进制 / PTX·HSACO / 设备 9 项 | BLOCKED | **仍 BLOCKED** |
| `g8_cleared` / D1 逐位 / G3 1B oracle / G1–G7 | false/false/BLOCKED | **全部不变** |
| P3–P6 四项定义性不成立 | 原样 | **仍原样** |
| 严格 RSI | NOT_ACHIEVED | **仍 NOT_ACHIEVED** |

§9.3 严格 RSI 一行、§9.6 对外表述、S1–S31 **逐字保留**，
新增 §22 与 S32/S33/S34。

## 6 治理⑪：只新增，不动既有源码

G1–G5 默认态、R46 L3 例外、R50–R59 各轮治理条款、
S1–S31 **逐字不变**。
`simplcore/core/__init__.py`（含 B4 断裂）、
`deploy/campaign.py`、`model/hf_bridge.py`、
**`simplcore/unity/model.py`（含 B5）**、`unity/evolution.py`、
`unity/experience.py`、`unity/router.py`、`unity/config.py`、
`arch/purity.py`、`csrc/*`、`scripts/r56_*`/`r57_*`/`r58_*`/`r59_*`、
`validate_backend.py` V1–V25 断言、
`docs/G8C_*` / `R58_*` / `R59_*` 报告、
`paper/reports/*`、注意力文件、主干更新律、模型权重
**一行不改**。
R49–R59 十一层报告不改写结论，R60 是第十二层。
本轮既有脚本**仅改 2 个**（V26 聚合 / 计数），与 R52–R59 同口径。

## 7 下一件（真的只剩硬件、维护 PR 与授权）

1. **维护侧另一 PR**：把 `docs/R60_SPAWN_ROUTER_DESYNC.patch`
   落到真实 `simplcore/unity/model.py`（与 B4 一起），并跑 R60 副本验收；
2. **目标机**：`bash scripts/r59_target_build.sh <cuda|hip>` →
   PTX/HSACO → 设备 `.so` → `runner --so` → `DEVICE_VERIFIED` 候选；
3. **G1–G7 / M3** 实证债；
4. **若要真实开放世界自进化 / 严格 RSI**：需用户显式授权
   放弃契约 C（R58 价目表 6 项同步作废）、另开分支、接真实环境反馈（A1）。

**做完 1–3 仍不是严格 RSI；只有 4 才是换路，且不是本轮擅自做的事。**
