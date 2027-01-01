# G3 · logits 逐位 oracle：可复跑协议与沙盒失败记录

> **状态：`protocol_delivered / logits_unverified`。**
> 本文件**不声称**零贡献不变量已在 1B 权重上验证。它交付的是目标机复跑
> 协议、沙盒物理失败的机器可读记录、以及三层证据的隔离表。对应
> `docs/RSI_STOP_CONDITIONS.md` §9.5 第 3 条实证债。

## 0 为什么这轮没有「跑通」

| 项 | 沙盒实测 | 后果 |
|---|---|---|
| `torch` / `transformers` / `safetensors` / `huggingface_hub` | **四项全缺**（`find_spec` 实测） | 无法加载模型、无法算 logits |
| 磁盘可用（沿挂载点祖先链 `df -B1` 取最保守值） | **约 0.42 GiB** | 装不下权重 **2.013 GiB** |
| 上游 `model.safetensors.index.json` `metadata.total_size` | **2,161,265,664 B** | 单 shard，约 2 GiB |
| `weights_v10/` 实际内容 | 43.7 MiB（2 个 `student_branch` 分片） | 只是外挂分支，不是 2 GiB 主干 |

**探测陷阱（真修复）**：容器里 `shutil.disk_usage` / `os.statvfs` / `df` 对
clone 子目录 **一致地谎报 1 PiB**，而工作区根
工作区根是 500 MiB 配额挂载。首版只探脚本目录，得出
`disk_can_hold_weights=True`，`--run` 少一条硬闸门理由 —— 又一处「环境谎报
造成的平凡通过」。现改为沿 `ROOT` 祖先链逐层 `df`，取所有样本最小值，
并把全部样本与 `disk_sources_disagree` 写进报告。复测：`≈0.42 GiB < 2.013 GiB`
被正确抓到（数值随运行微幅波动，审计以实时探测为准），`--run` 退出码 2、状态 `BLOCKED`、三条理由齐全。

`python3 scripts/oracle_logits_bitwise.py --run ...` 在沙盒必然 `BLOCKED`，
写 `docs/G3_LOGITS_ORACLE_RESULT.json` 后**非零退出**，绝不降级成模拟数据报绿。

## 1 三层证据隔离（最容易出范畴错误的地方）

**三级标签固定为：E1 权重字节级 COPY / E2 结构律 early-return / E3 实测 logits。**

| | 证据 | 谁给的 | 是不是 logits |
|---|---|---|---|
| **E1** | 219/219 全量 COPY 权重字节一致 | 上游 `V10_DEEP_AUDIT_REPORT.md` | **不是**。是权重文件的字节 |
| **E2** | `all_off()` ⇒ `y ≡ T(x)` 逐位（结构性 early-return） | 上游 `SWITCH_LAW.md` | **不是实测**。是代码结构律 |
| **E3** | 真实前向 `logits` 逐位比较 | `scripts/oracle_logits_bitwise.py --run` | **是**。当前 **UNVERIFIED** |

上游 `SWITCH_LAW.md` 自己也把口径写死了：

> 「**不等于**定理在 LM 上复现，**不等于**能力变强」「全关态走与 β=0
> 完全同一条 early-return，**不是**靠数值撞出来的」

所以 **E1+E2 不能推出 E3**。本轮不把 219/219 挪过来冒充 logits oracle。

## 2 架构错配（必须先说清，否则整个 G3 就跑偏了）

匿名读取上游 `model.safetensors.index.json`（blob `cf879b05899b…`，
content sha256 `162add042e75abc3…`，见 `docs/G3_UPSTREAM_MANIFEST.json`），
219 个张量的真实分类：

| 类别 | 数量 |
|---|---:|
| `self_attn.*` | **96** |
| `mlp.*` | 72 |
| `norm.*` | 49 |
| `embed_tokens` / `lm_head` | 2 |
| **SGC / SMM / adapter / delta** | **0** |

也就是说：**这 2.013 GiB 是 attention-based teacher 主干权重**，外挂的
SGC_CORE / SIDECARS / SMM 分支在 `weights_v10` 分片与 Python 代码里，
**不在 safetensors index 中**。

而 SimplCore 是**无注意力**主干（`purity.py` 双重断言、
`SimplCoreConfig.validate()` 只允许非注意力 mixer）。结论：

- 用这个 1B 做 oracle，验的是「**TS2SC 融合臂零贡献**」
  （`y_off ≡ T(x)`，T 是 attention teacher）；
- **不能**冒充「**SimplCore 主干零贡献**」的 logits oracle；
- SimplCore 的 I0 目前仍只在 `backbone_digest()` 这个**确定性纯函数**上
  100% 可验（`l2_ledger.py` 头部逐字写明「不等于 LM 主干 logits 逐位一致」）。

目标机要补 SimplCore 自己的 logits oracle，得用 SimplCore 的 PyTorch 主干
（`simplcore/core/model/model.py`）另跑一臂，与本协议**并列**，不能合并记功。

## 3 上游自己写的 RSI 否定证据（一手，不是我方推断）

用户给的 `MiniCPM5-1B-TS2SC` 仓库 `V10_3_SCOPED_DELIVERY.md` 原文：

> 「**SMM 是显式门禁，不是自发自进化**：`S` 初值全零，未调用 `observe()`
> 时贡献严格为零。本轮巩固用的是结构化强共现演示数据，**不是训练结果、
> 不是模型自己学会了记忆**。」

`SWITCH_LAW.md` 另有「2 项 DEFERRED 明确未继承，不假装」「不等于能力变强」。
这与 `docs/RSI_STOP_CONDITIONS.md` §9 的终版判定**一致且独立**：连用户自己的
1B 模型仓库都把「不是自进化」写进交付文档了。R47 的结论不靠我方推断成立。

## 4 目标机复跑（唯一能产生 E3 的路径）

```bash
# 1) 取上游权重（2.013 GiB，需 >=3 GiB 空闲）
git lfs install
git clone https://github.com/kino-koki/MiniCPM5-1B-TS2SC.git /mnt/ts2sc
#    锚定 index blob sha cf879b05899b…；219 tensors / total_size 2161265664

# 2) 依赖
pip install torch transformers safetensors huggingface_hub

# 3) 真跑（退出 0 = PASS，1 = 逐位不一致，2 = BLOCKED）
python3 scripts/oracle_logits_bitwise.py --run \
    --weights /mnt/ts2sc --device cuda:0 \
    --out docs/G3_LOGITS_ORACLE_RESULT.json
```

判据（每条 prompt 都要满足）：

```
bitwise(y_off, T(x))     == True     # tobytes() 逐位，含 -0.0 / NaN 位模式
torch.equal(y_off, T(x)) == True     # 另算；NaN 场景与 bitwise 会分歧
且当 Δ_f ≠ 0 时 NOT bitwise(y_off, y_on)   # 防止「两臂其实压根没开」的假绿
```

`compare_logits()` 用 `ndarray.tobytes()` 而非 `np.array_equal`：后者把
`-0.0 == +0.0` 放过，逐位比较必须拒绝。`--self-test` 的 5 个用例
（1 正例 + 1 ULP / -0.0 / shape / dtype 四负例）验的**只是判定器本身**，
输出 `verifies_model: false`，不得计入 E3。

失败语义：`PASS` → `logits_verified`；`FAIL` → `logits_mismatch`（I0 在 LM 上
被证伪，需回查 early-return）；`BLOCKED` → 状态不变，仍是 `logits_unverified`。
**三种结果都不改变 RSI 终版判定。**

## 5 本轮交付清单与状态

| 交付 | 状态 |
|---|---|
| `scripts/oracle_logits_bitwise.py`（`--status` / `--self-test` / `--run`） | 已交付，自检 5/5 |
| `docs/G3_UPSTREAM_MANIFEST.json`（带 blob sha 与 content sha256） | 已交付，离线可核对 |
| `docs/G3_LOGITS_ORACLE_RESULT.json`（沙盒 `BLOCKED` 失败记录） | 已交付，机器可读 |
| `scripts/audit_g3_oracle.py` + `docs/G3_ORACLE_AUDIT.json` | 静态契约审计，沙盒真跑 |
| **E3 真实 logits 逐位** | **未做，须目标机 `--run`** |

## 6 诚实边界

全部数字（219 / 96 / 2.013 GiB / 0.426 GiB）来自匿名 API 与沙盒实测，
不是估计。判定器自检用的是 numpy 合成数组，**不是 1B 模型 logits**。
本轮全绿只表示「边界守住、失败如实」，**不表示 G3 完成**。
做完 E3 也只是补一条投稿证据，仍不是 RSI —— §9.6 对外表述一个字不改。
